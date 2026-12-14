//! The host supplies monotonic body timestamps. Only validated network transfers
//! contribute bytes or time, even when cached responses overlap on the same pool.
use std::collections::BTreeMap;

use crate::{NetworkCost, Transport};
use rg_core::{FetchId, SourceId};

/// Hard ceiling on dead unread-gap bytes a late-joining query may bridge on an
/// inherited in-flight Range GET for measured adaptive links (`Schedule::CostBased`).
/// Even on high-BDP links (e.g. 200 Mbps / 80 ms S3 where BDP = 2 MB), bridging
/// megabytes of unwanted bytes wastes bandwidth and risks head-of-line stalling
/// behind an older stream. Manual `Schedule::Fixed` policies and unregistered
/// origins respect their explicitly configured gap instead.
pub const MAX_LATE_JOIN_GAP_BYTES: u64 = 256 * 1024;

/// A link parameter: the cold-start prior until a validated transfer measures it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Estimate {
    Prior(u64),
    Learned(u64),
}

impl Estimate {
    fn value(self) -> u64 {
        match self {
            Self::Prior(v) | Self::Learned(v) => v,
        }
    }

    fn is_learned(self) -> bool {
        matches!(self, Self::Learned(_))
    }

    /// The first sample may move far from the prior; later ones are smoothed.
    fn observe(self, sample: u64) -> Self {
        let prior = self.value();
        Self::Learned(match self {
            Self::Prior(_) => sample.clamp(prior / 8, prior * 8),
            Self::Learned(_) => (3 * prior + sample.clamp(prior / 2, prior * 2)) / 4,
        })
    }
}

/// Concurrent response bodies on one pool, measured together. Invariant:
/// `active_bodies == 0` implies `bytes == 0` and no intervals.
#[derive(Default)]
struct Epoch {
    active_bodies: usize,
    bytes: u64,
    // Disjoint intervals of measured body transfer in this group of concurrent responses.
    intervals: BTreeMap<u64, u64>,
}

impl Epoch {
    fn begin(&mut self) {
        self.active_bodies += 1;
    }

    fn record(&mut self, bytes: u64, mut start: u64, mut end: u64) {
        self.bytes = self.bytes.saturating_add(bytes);
        while let Some((&lo, &hi)) = self.intervals.range(..=end).next_back() {
            if hi < start {
                break;
            }
            self.intervals.remove(&lo);
            start = start.min(lo);
            end = end.max(hi);
        }
        self.intervals.insert(start, end);
    }

    /// Finish one body. When the last one ends, close the epoch and return its
    /// `(bytes, union of transfer ms)` if anything was measured.
    fn finish_body(&mut self) -> Option<(u64, u64)> {
        self.active_bodies -= 1;
        if self.active_bodies > 0 {
            return None;
        }
        let measured = (self.bytes > 0).then(|| {
            (
                self.bytes,
                self.intervals.iter().map(|(lo, hi)| hi - lo).sum(),
            )
        });
        self.bytes = 0;
        self.intervals.clear();
        measured
    }
}

struct Pool {
    transport: Transport,
    rtt_us: Estimate,
    throughput_bps: Estimate,
    epoch: Epoch,
}

impl Pool {
    fn new(transport: Transport) -> Self {
        let prior = NetworkCost::default();
        Self {
            transport,
            rtt_us: Estimate::Prior(prior.rtt_us),
            throughput_bps: Estimate::Prior(prior.throughput_bps),
            epoch: Epoch::default(),
        }
    }

    fn cost(&self) -> NetworkCost {
        NetworkCost {
            transport: self.transport,
            rtt_us: self.rtt_us.value(),
            throughput_bps: self.throughput_bps.value(),
            ..NetworkCost::default()
        }
    }

    fn record(&mut self, bytes: u64, (rtt_ms, start, end): (u32, u64, u64)) {
        if bytes < 16 * 1024 || rtt_ms == 0 || end <= start {
            return;
        }
        let rtt = u64::from(rtt_ms.min(3000)) * 1000;
        self.rtt_us = self.rtt_us.observe(rtt);
        self.epoch.record(bytes, start, end);
    }

    fn finish_body(&mut self) {
        if let Some((bytes, ms)) = self.epoch.finish_body() {
            let rate = (u128::from(bytes) * 8000 / u128::from(ms)).clamp(64_000, 10_000_000_000);
            self.throughput_bps = self.throughput_bps.observe(rate as u64);
        }
    }
}

struct Body {
    origin: u32,
    bytes: u64,
    timing: Option<(u32, u64, u64)>,
}

#[derive(Default)]
pub struct Network {
    origins: BTreeMap<SourceId, u32>,
    pools: BTreeMap<u32, Pool>,
    bodies: BTreeMap<FetchId, Body>,
}

impl Network {
    pub fn configure(&mut self, source: SourceId, origin: u32, transport: Transport) {
        self.origins.insert(source, origin);
        self.pools
            .entry(origin)
            .or_insert_with(|| Pool::new(transport))
            .transport = transport;
    }

    pub fn origin(&self, source: SourceId) -> Option<u32> {
        self.origins.get(&source).copied()
    }

    /// The origin's cost model, or the cold multiplexed prior if it is not configured.
    pub fn estimate(&self, origin: u32) -> NetworkCost {
        self.pools
            .get(&origin)
            .map_or_else(|| Pool::new(Transport::Multiplexed).cost(), Pool::cost)
    }

    pub(crate) fn transports(&self) -> impl Iterator<Item = (u32, Transport)> + '_ {
        self.pools.iter().map(|(&o, p)| (o, p.transport))
    }

    pub fn is_learned(&self, origin: u32) -> bool {
        self.pools
            .get(&origin)
            .is_some_and(|p| p.throughput_bps.is_learned())
    }

    pub fn underlay_tail_bytes(&self, source: SourceId) -> Option<u64> {
        let pool = self.pools.get(&self.origin(source)?)?;
        // Until a transfer measures the link, limit speculative overlap to 64 KiB.
        // The optimistic cold throughput prior is used for ordinary range planning.
        Some(if pool.throughput_bps.is_learned() {
            pool.rtt_us.value() * pool.throughput_bps.value() / 8_000_000
        } else {
            64 * 1024
        })
    }

    /// Maximum extra unread gap bytes a late-joiner may bridge on an inherited
    /// in-flight GET for `source`. Uses half the measured BDP (so streaming the
    /// gap stays well below one fresh RTT), capped at [`MAX_LATE_JOIN_GAP_BYTES`],
    /// and a conservative 64 KiB before the link is measured.
    pub fn late_join_gap_bytes(&self, source: SourceId) -> Option<u64> {
        let pool = self.pools.get(&self.origin(source)?)?;
        Some(if pool.throughput_bps.is_learned() {
            let half_bdp = u128::from(pool.rtt_us.value())
                .saturating_mul(u128::from(pool.throughput_bps.value()))
                / 16_000_000;
            u64::try_from(half_bdp)
                .unwrap_or(u64::MAX)
                .min(MAX_LATE_JOIN_GAP_BYTES)
        } else {
            64 * 1024
        })
    }

    pub fn begin(&mut self, id: FetchId, source: SourceId) {
        if let Some(origin) = self.origin(source) {
            if let std::collections::btree_map::Entry::Vacant(entry) = self.bodies.entry(id) {
                entry.insert(Body {
                    origin,
                    bytes: 0,
                    timing: None,
                });
                self.pools.get_mut(&origin).unwrap().epoch.begin();
            }
        }
    }

    pub fn ingest(&mut self, id: FetchId, bytes: usize) {
        self.ingest_count(id, bytes as u64);
    }

    /// Compressed bytes acknowledged by a remote worker. Absolute cursor
    /// deltas can exceed the planner WASM instance's pointer width.
    pub fn ingest_count(&mut self, id: FetchId, bytes: u64) {
        if let Some(body) = self.bodies.get_mut(&id) {
            body.bytes += bytes;
        }
    }

    pub fn observe(&mut self, id: FetchId, rtt_ms: u32, start_ms: u64, end_ms: u64) {
        if let Some(body) = self.bodies.get_mut(&id) {
            body.timing = Some((rtt_ms, start_ms, end_ms));
        }
    }

    pub fn end(&mut self, id: FetchId, success: bool) {
        if let Some(body) = self.bodies.remove(&id) {
            let pool = self.pools.get_mut(&body.origin).unwrap();
            if let Some(timing) = body.timing.filter(|_| success) {
                pool.record(body.bytes, timing);
            }
            pool.finish_body();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_of_an_unconfigured_origin_is_the_cold_prior() {
        let net = Network::default();
        let cost = net.estimate(7);
        assert_eq!(cost.transport, Transport::Multiplexed);
        assert_eq!((cost.rtt_us, cost.throughput_bps), (60_000, 40_000_000));
    }

    #[test]
    fn first_sample_replaces_the_prior_then_smooths() {
        let e = Estimate::Prior(1000).observe(100_000);
        assert_eq!(e, Estimate::Learned(8000));
        assert_eq!(e.observe(0), Estimate::Learned((3 * 8000 + 4000) / 4));
    }

    #[test]
    fn epoch_resets_when_the_last_body_ends() {
        let mut epoch = Epoch::default();
        epoch.begin();
        epoch.begin();
        epoch.record(100, 0, 10);
        epoch.record(50, 5, 20);
        assert_eq!(epoch.finish_body(), None);
        assert_eq!(epoch.finish_body(), Some((150, 20)));
        assert!(epoch.bytes == 0 && epoch.intervals.is_empty());
    }

    #[test]
    fn measured_transfers_teach_the_pool() {
        let mut net = Network::default();
        net.configure(SourceId(1), 0, Transport::Multiplexed);
        net.begin(FetchId(1), SourceId(1));
        net.ingest(FetchId(1), 1_000_000);
        net.observe(FetchId(1), 20, 0, 1000);
        assert_eq!(net.underlay_tail_bytes(SourceId(1)), Some(64 * 1024));
        net.end(FetchId(1), true);
        assert_ne!(net.underlay_tail_bytes(SourceId(1)), Some(64 * 1024));
    }

    #[test]
    fn late_join_gap_bytes_scales_with_half_bdp_and_clamps_to_cap() {
        let mut net = Network::default();
        net.configure(SourceId(1), 0, Transport::Http1 { connections: 6 });
        // Before any measurement, fall back to conservative 64 KiB.
        assert_eq!(net.late_join_gap_bytes(SourceId(1)), Some(64 * 1024));

        // 200 Mbps / 80 ms S3: raw BDP is 2 MB, half BDP is 1 MB -> clamped to MAX_LATE_JOIN_GAP_BYTES.
        net.begin(FetchId(1), SourceId(1));
        net.ingest(FetchId(1), 25_000_000);
        net.observe(FetchId(1), 80, 0, 1000);
        net.end(FetchId(1), true);
        assert_eq!(
            net.late_join_gap_bytes(SourceId(1)),
            Some(MAX_LATE_JOIN_GAP_BYTES)
        );

        // 5 Mbps / 100 ms Cellular: half BDP is 31,250 bytes (well below MAX_LATE_JOIN_GAP_BYTES).
        net.configure(SourceId(2), 1, Transport::Http1 { connections: 6 });
        net.begin(FetchId(2), SourceId(2));
        net.ingest(FetchId(2), 625_000);
        net.observe(FetchId(2), 100, 0, 1000);
        net.end(FetchId(2), true);
        let cellular = net.late_join_gap_bytes(SourceId(2)).unwrap();
        assert!(
            cellular < 64 * 1024,
            "cellular cap {cellular} should stay below 64 KiB"
        );
        assert!(
            cellular >= 20_000,
            "cellular cap {cellular} should still allow small gaps"
        );
    }
}
