//! Cost of a batch of ranges sharing a transport and a scheduling priority.
use super::{CoalescedBlock, CoalescedRange, coalesce_block_ranges};
use rg_core::SourceId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Http1 { connections: usize },
    Multiplexed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetworkCost {
    pub transport: Transport,
    pub rtt_us: u64,
    pub throughput_bps: u64,
    pub decode_lanes: usize,
    /// Effective compressed input bytes decoded per second by one lane (D / rho).
    pub decode_bps: u64,
}

impl Default for NetworkCost {
    fn default() -> Self {
        Self {
            transport: Transport::Multiplexed,
            rtt_us: 60_000,
            throughput_bps: 40_000_000,
            decode_lanes: 1,
            decode_bps: 0,
        }
    }
}

impl NetworkCost {
    /// If the first body can occupy the link for an RTT, opening the remaining
    /// requests at its headers gives it a head start without adding a queue wave.
    pub fn can_stagger(self, first_bytes: u64, spans: usize) -> bool {
        if spans <= 1 {
            return false;
        }
        let bytes = u128::from(first_bytes) * 8_000_000;
        let bdp = u128::from(self.rtt_us) * u128::from(self.throughput_bps);
        match self.transport {
            Transport::Http1 { connections } => spans <= connections.max(1) && bytes >= bdp,
            // Leave room for estimation error: short multiplexed responses should
            // start together, otherwise staggering adds an extra RTT to the tail.
            Transport::Multiplexed => bytes >= bdp.saturating_mul(2),
        }
    }

    // Compare times in units of microseconds * bits/second. The useful payload
    // and RTTs already paid by inflight requests are constant across candidates.
    fn cost(self, count: usize, inflight: usize, pending_bytes: u64, extra_bytes: u128) -> u128 {
        let waves = match self.transport {
            Transport::Http1 { connections } => {
                inflight.saturating_add(count).div_ceil(connections.max(1))
            }
            Transport::Multiplexed => 1,
        };
        // Allow 1 ms of per-request setup/processing even on multiplexed streams.
        let rate = u128::from(self.throughput_bps);
        // Outstanding bodies can hide new queue latency. Only charge RTT waves
        // that extend past their drain time. Price gap bytes even at high rates.
        let wait = (waves as u128 * u128::from(self.rtt_us))
            .saturating_mul(rate)
            .saturating_sub(u128::from(pending_bytes) * 8_000_000);
        wait.saturating_add((count as u128 * 1000).saturating_mul(rate))
            .saturating_add(extra_bytes * 10_000_000)
    }
}

/// Min-gap greedy search across one priority class and connection pool. Evaluate
/// *every prefix* of feasible joins: two individually unprofitable joins can
/// together eliminate a whole H1 RTT wave. No span can cross a source boundary.
pub fn optimize_block_ranges(
    blocks: Vec<CoalescedBlock>,
    network: NetworkCost,
    inflight: usize,
    pending_bytes: u64,
    max_span_bytes: u64,
    crosses_priority: impl Fn(SourceId, rg_core::ObjectId, u64, u64) -> bool,
) -> Vec<CoalescedRange> {
    let cap = if network.transport == Transport::Multiplexed
        && network.decode_lanes > 1
        && network.decode_bps != 0
    {
        let largest = blocks.iter().map(|b| u64::from(b.len)).max().unwrap_or(0);
        let per_rtt = u128::from(network.decode_bps) * u128::from(network.rtt_us) / 1_000_000;
        max_span_bytes.min(largest.max(u64::try_from(per_rtt).unwrap_or(u64::MAX)))
    } else {
        max_span_bytes
    };
    // Fold contained aliases into their outer range before pricing optional joins,
    // including when that indivisible outer block already exceeds the span cap.
    let runs = coalesce_block_ranges(blocks, 0, cap);
    let mut gaps: Vec<_> = runs
        .windows(2)
        .enumerate()
        .filter_map(|(i, pair)| {
            let (a, b) = (&pair[0], &pair[1]);
            (a.source == b.source
                && a.object == b.object
                && (a.end >= b.start || !crosses_priority(a.source, a.object, a.end, b.start)))
            .then(|| (b.start.saturating_sub(a.end), i))
        })
        .collect();
    // H1 gap transfer times indistinguishable at the sampling clock's 1 ms
    // resolution tie in physical order. Adjacent joins then give the leading
    // request enough body to occupy the link while siblings pay their RTT.
    let bucket_bytes = match network.transport {
        Transport::Http1 { .. } => (network.throughput_bps / 8000).max(1),
        Transport::Multiplexed => 1,
    };
    gaps.sort_unstable_by_key(|&(gap, index)| (gap / bucket_bytes, index));

    // For any unjoined boundary i, left[i] and right[i+1] are the
    // outermost run indices of its two components. O(n log n) time, O(n) space.
    let mut left: Vec<_> = (0..runs.len()).collect();
    let mut right = left.clone();
    let mut joins = Vec::new();
    let mut best_len = 0;
    let mut best_cost = network.cost(runs.len(), inflight, pending_bytes, 0);
    let mut extra = 0u128;
    for (gap, i) in gaps {
        let (lo, hi) = (left[i], right[i + 1]);
        if runs[lo].end.max(runs[hi].end) - runs[lo].start > cap {
            continue;
        }
        left[hi] = lo;
        right[lo] = hi;
        joins.push(i);
        extra += u128::from(gap);
        let cost = network.cost(runs.len() - joins.len(), inflight, pending_bytes, extra);
        if cost < best_cost {
            best_cost = cost;
            best_len = joins.len();
        }
    }
    let mut joined = vec![false; runs.len()];
    for &i in &joins[..best_len] {
        joined[i + 1] = true;
    }
    let mut spans: Vec<CoalescedRange> = Vec::with_capacity(runs.len() - best_len);
    for (i, mut run) in runs.into_iter().enumerate() {
        if joined[i] {
            let span = spans.last_mut().unwrap();
            span.end = run.end.max(span.end);
            span.blocks.append(&mut run.blocks);
        } else {
            spans.push(run);
        }
    }
    spans
}
