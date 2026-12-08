//! The host supplies monotonic body timestamps. Only validated network transfers
//! contribute bytes or time, even when cached responses overlap on the same pool.
use std::collections::BTreeMap;

use rg_core::{FetchId, SourceId};
use rg_plan::{NetworkCost, Transport};

struct Pool {
    cost: NetworkCost,
    sampled_rtt: bool,
    sampled_rate: bool,
    active_bodies: usize,
    bytes: u64,
    // Disjoint intervals of measured body transfer in this group of concurrent responses.
    intervals: BTreeMap<u64, u64>,
}

fn ewma(prior: u64, sample: u64, sampled: &mut bool) -> u64 {
    if std::mem::replace(sampled, true) {
        (3 * prior + sample.clamp(prior / 2, prior * 2)) / 4
    } else {
        sample.clamp(prior / 8, prior * 8)
    }
}

impl Pool {
    fn new(transport: Transport) -> Self {
        Self {
            cost: NetworkCost {
                transport,
                rtt_us: 60_000,
                throughput_bps: 40_000_000,
            },
            sampled_rtt: false,
            sampled_rate: false,
            active_bodies: 0,
            bytes: 0,
            intervals: BTreeMap::new(),
        }
    }

    fn record(&mut self, bytes: u64, (rtt_ms, mut start, mut end): (u32, u64, u64)) {
        if bytes < 16 * 1024 || rtt_ms == 0 || end <= start {
            return;
        }
        let rtt = u64::from(rtt_ms.min(3000)) * 1000;
        self.cost.rtt_us = ewma(self.cost.rtt_us, rtt, &mut self.sampled_rtt);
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

    fn finish_body(&mut self) {
        self.active_bodies -= 1;
        if self.active_bodies == 0 && self.bytes > 0 {
            let ms: u64 = self.intervals.iter().map(|(lo, hi)| hi - lo).sum();
            let rate =
                (u128::from(self.bytes) * 8000 / u128::from(ms)).clamp(64_000, 10_000_000_000);
            self.cost.throughput_bps = ewma(
                self.cost.throughput_bps,
                rate as u64,
                &mut self.sampled_rate,
            );
            self.intervals.clear();
            self.bytes = 0;
        }
    }
}

struct Body {
    origin: u32,
    bytes: u64,
    timing: Option<(u32, u64, u64)>,
}

#[derive(Default)]
pub(super) struct Network {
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
            .cost
            .transport = transport;
    }

    pub fn origin(&self, source: SourceId) -> Option<u32> {
        self.origins.get(&source).copied()
    }

    pub fn estimate(&self, origin: u32) -> NetworkCost {
        self.pools[&origin].cost
    }

    pub fn underlay_tail_bytes(&self, source: SourceId) -> Option<u64> {
        let pool = self.pools.get(&self.origin(source)?)?;
        // Until a transfer measures the link, limit speculative overlap to 64 KiB.
        // The optimistic cold throughput prior is used for ordinary range planning.
        Some(if pool.sampled_rate {
            pool.cost.rtt_us * pool.cost.throughput_bps / 8_000_000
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
                self.pools.get_mut(&origin).unwrap().active_bodies += 1;
            }
        }
    }

    pub fn ingest(&mut self, id: FetchId, bytes: usize) {
        if let Some(body) = self.bodies.get_mut(&id) {
            body.bytes += bytes as u64;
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
