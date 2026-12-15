//! Sans-IO HTTP range transport: byte-range coalescing, the network cost model, and
//! per-origin RTT/throughput estimation.

use rg_core::{BlockKey, SourceId};

mod coalescing;
pub use coalescing::{NetworkCost, Transport, optimize_block_ranges};
mod network;
pub use network::{MAX_LATE_JOIN_GAP_BYTES, Network};
mod link;
pub use link::{ConnectionBudget, FixedLimits, LinkPolicy, Schedule};
mod slots;
pub use slots::SceneSlots;
mod fetch;
pub use fetch::{
    Advance, BlockShare, BlockSlice, BlocksBody, DrainPolicy, Fetch, FetchBody, FetchClass,
    FetchOwner, FetchPhase, FetchTable, Ingest, OwnerChange, RangeContract, ResponseMeta,
    ShareSink, ShareState, demux,
};

#[cfg(test)]
mod coalescing_tests;

/// One physical block slice inside a coalesced HTTP byte-range fetch.
#[derive(Debug, Clone, Copy)]
pub struct CoalescedBlock {
    pub object: rg_core::ObjectId,
    pub key: BlockKey,
    pub offset: u64,
    pub len: u32,
}

/// A merged contiguous HTTP byte range `[start, end)` covering 1 or more nearby blocks
/// from the same source. Gap bytes between blocks are streamed through and discarded in O(1).
#[derive(Debug, Clone)]
pub struct CoalescedRange {
    pub object: rg_core::ObjectId,
    pub source: SourceId,
    pub start: u64,
    pub end: u64,
    pub blocks: Vec<CoalescedBlock>,
}

/// Coalesce nearby byte ranges per source (mirrored from `cogzilla-io::coalesce_ranges`
/// without async/`wasm-bindgen` dependencies). A compressed block is indivisible, so a
/// block larger than the cap can serve contained blocks without extending the range.
pub fn coalesce_block_ranges(
    reqs: Vec<CoalescedBlock>,
    gap_threshold: u64,
    max_span_bytes: u64,
) -> Vec<CoalescedRange> {
    coalesce_block_ranges_where(
        reqs,
        gap_threshold,
        max_span_bytes,
        u64::MAX,
        |_, _, _, _| true,
    )
}

/// Also bound total discarded gap bytes per coalesced response and let the
/// caller fence off byte ranges belonging to undecided tiles.
pub fn coalesce_block_ranges_where(
    mut reqs: Vec<CoalescedBlock>,
    gap_threshold: u64,
    max_span_bytes: u64,
    max_gap_bytes_per_span: u64,
    allow_gap: impl Fn(SourceId, rg_core::ObjectId, u64, u64) -> bool,
) -> Vec<CoalescedRange> {
    if reqs.is_empty() {
        return Vec::new();
    }
    // Process the outer block first even when a shorter alias has the smaller key.
    reqs.sort_unstable_by_key(|r| {
        (
            r.key.source,
            r.object,
            r.offset,
            std::cmp::Reverse(r.len),
            r.key,
        )
    });

    let mut spans: Vec<CoalescedRange> = Vec::with_capacity(reqs.len());
    let mut gap_bytes: u64 = 0;
    for r in reqs {
        let r_end = r.offset.saturating_add(r.len as u64);
        if let Some(last) = spans.last_mut() {
            if last.source == r.key.source && last.object == r.object {
                let new_end = last.end.max(r_end);
                let contained = r.offset >= last.start && r_end <= last.end;
                let total_gap = gap_bytes.saturating_add(r.offset.saturating_sub(last.end));
                let extends_within_cap = r.offset <= last.end.saturating_add(gap_threshold)
                    && new_end.saturating_sub(last.start) <= max_span_bytes
                    && total_gap <= max_gap_bytes_per_span
                    && (last.end >= r.offset
                        || allow_gap(r.key.source, r.object, last.end, r.offset));
                if contained || extends_within_cap {
                    if !contained {
                        gap_bytes = total_gap;
                    }
                    last.end = new_end;
                    last.blocks.push(r);
                    continue;
                }
            }
        }
        gap_bytes = 0;
        spans.push(CoalescedRange {
            source: r.key.source,
            object: r.object,
            start: r.offset,
            end: r_end,
            blocks: vec![r],
        });
    }
    spans
}
