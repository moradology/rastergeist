//! In-flight HTTP range fetches: lifecycle phase, body, and ownership, plus the pure
//! response-begin contract checks and the chunk demultiplexer.

use std::collections::BTreeMap;
use std::ops::{Index, Range};

use rg_core::{BlockKey, FetchId, SourceId};

use crate::CoalescedBlock;

/// HTTP response header metadata checked by [`FetchTable::response_begin`].
#[derive(Debug, Clone)]
pub struct ResponseMeta {
    pub status: u16,
    pub content_range_start: Option<u64>,
    pub content_range_end_inclusive: Option<u64>,
    pub content_length: Option<u64>,
    pub validator: Option<String>,
}

/// A response violated the strict range contract. The message is user-facing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeContract(pub String);

impl std::fmt::Display for RangeContract {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A detached GET may finish if it has delivered data, its unpaid tail fits the
/// byte cap, and that tail is tiny or sufficiently small relative to progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrainPolicy {
    pub max_drain_bytes: u64,
    pub tiny_tail_bytes: u64,
    /// Minimum received bytes per remaining byte for a non-tiny tail.
    pub progress_ratio: u64,
}

impl Default for DrainPolicy {
    /// HTTP/1.1 cancellation can cost a connection, so allow a 75%-complete GET to drain.
    fn default() -> Self {
        Self {
            max_drain_bytes: 64 * 1024,
            tiny_tail_bytes: 8 * 1024,
            progress_ratio: 3,
        }
    }
}

impl DrainPolicy {
    /// HTTP/2 and HTTP/3 can reset a stream independently of its connection.
    pub const MULTIPLEXED: Self = Self {
        max_drain_bytes: 16 * 1024,
        tiny_tail_bytes: 1024,
        progress_ratio: 7,
    };
}

/// Where a fetch is in its request lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchPhase {
    /// Issued to the host; no response bytes yet.
    Queued,
    /// Issued and gating sibling dispatch: `Some(n)` lets `n` more siblings
    /// dispatch before the next waits for this fetch's headers.
    AwaitingHeaders { head_start: Option<usize> },
    /// Headers or body bytes have arrived.
    Streaming,
}

/// One block's share of a coalesced GET.
#[derive(Debug, Clone, Copy)]
pub struct BlockShare {
    pub block: CoalescedBlock,
    /// This GET has delivered every byte of the block it was asked for.
    pub done: bool,
}

/// Who still wants a fetch's bytes. At most one fetch is `Draining`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchOwner {
    Foreground,
    /// A replacement only needs the prefix ending at this absolute file offset.
    SharedUntil(u64),
    /// Unclaimed while planning, or finishing solely for the warm cache.
    Detached,
    /// The single detached GET elected to run to completion.
    Draining,
}

#[derive(Debug, Clone)]
pub enum FetchBody {
    Metadata {
        buf: Vec<u8>,
    },
    /// A single HTTP range covering 1 or more coalesced blocks from the same source.
    /// Chunks are demuxed into per-block slices; gap bytes are discarded without buffering.
    Blocks {
        shares: Vec<BlockShare>,
        owner: FetchOwner,
        policy: DrainPolicy,
    },
}

#[derive(Debug, Clone)]
pub struct Fetch {
    pub source: SourceId,
    pub range: Range<u64>,
    /// Absolute offset of the next byte expected.
    pub cursor: u64,
    pub phase: FetchPhase,
    pub body: FetchBody,
}

impl Fetch {
    pub fn metadata(source: SourceId, range: Range<u64>) -> Self {
        let cap = (range.end - range.start) as usize;
        Self {
            source,
            cursor: range.start,
            range,
            phase: FetchPhase::Queued,
            body: FetchBody::Metadata {
                buf: Vec::with_capacity(cap),
            },
        }
    }

    pub fn blocks(
        source: SourceId,
        range: Range<u64>,
        blocks: Vec<CoalescedBlock>,
        owner: FetchOwner,
        policy: DrainPolicy,
    ) -> Self {
        Self {
            source,
            cursor: range.start,
            range,
            phase: FetchPhase::Queued,
            body: FetchBody::Blocks {
                shares: blocks
                    .into_iter()
                    .map(|block| BlockShare { block, done: false })
                    .collect(),
                owner,
                policy,
            },
        }
    }

    pub fn source(&self) -> SourceId {
        self.source
    }

    pub fn is_metadata(&self) -> bool {
        matches!(self.body, FetchBody::Metadata { .. })
    }

    pub fn owner(&self) -> Option<FetchOwner> {
        match &self.body {
            FetchBody::Blocks { owner, .. } => Some(*owner),
            FetchBody::Metadata { .. } => None,
        }
    }

    pub fn shares(&self) -> &[BlockShare] {
        match &self.body {
            FetchBody::Blocks { shares, .. } => shares,
            FetchBody::Metadata { .. } => &[],
        }
    }

    pub fn remaining_bytes(&self) -> u64 {
        self.range.end.saturating_sub(self.cursor)
    }

    /// Detached or draining: nobody in the active query needs these bytes.
    pub fn is_background(&self) -> bool {
        matches!(
            self.owner(),
            Some(FetchOwner::Detached | FetchOwner::Draining)
        )
    }

    /// Bytes still needed to finish a background GET if it may be left to drain.
    pub fn drain_cost(&self) -> Option<u64> {
        let FetchBody::Blocks { policy, .. } = &self.body else {
            return None;
        };
        if !self.is_background() {
            return None;
        }
        let left = self.remaining_bytes();
        let received = self.cursor.saturating_sub(self.range.start);
        (received > 0
            && left <= policy.max_drain_bytes
            && (left <= policy.tiny_tail_bytes
                || left
                    .checked_mul(policy.progress_ratio)
                    .is_some_and(|min| received >= min)))
        .then_some(left)
    }

    /// Why a successfully ended response is still unusable, if it is.
    pub fn end_error(&self) -> Option<String> {
        let FetchBody::Blocks { shares, .. } = &self.body else {
            return None;
        };
        if self.cursor < self.range.end {
            return Some(format!(
                "truncated 206 body: got {}/{} bytes",
                self.cursor.saturating_sub(self.range.start),
                self.range.end.saturating_sub(self.range.start)
            ));
        }
        shares
            .iter()
            .any(|s| !s.done)
            .then(|| "range ended with unfinished blocks".to_owned())
    }
}

/// The part of one network chunk destined for one block decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSlice {
    /// Index into the fetch's shares.
    pub share: usize,
    pub key: BlockKey,
    /// Absolute file offset of the slice's first byte.
    pub offset: u64,
    /// Byte range within the chunk.
    pub range: Range<usize>,
    /// The chunk reaches the end of the whole block.
    pub completes_block: bool,
    /// The chunk reaches the end of this GET's share of the block. A first-paint
    /// prefix GET owns only part of its block, so this can precede `completes_block`.
    pub finishes_share: bool,
}

/// Overlap of a chunk covering `[chunk_start, chunk_start + len)` with every unfinished
/// share, in share order. Pure.
pub fn demux(
    shares: &[BlockShare],
    chunk_start: u64,
    len: usize,
    range_end: u64,
) -> Vec<BlockSlice> {
    let chunk_end = chunk_start.saturating_add(len as u64);
    let mut out = Vec::new();
    for (share, s) in shares.iter().enumerate() {
        if s.done {
            continue;
        }
        let blk_start = s.block.offset;
        let blk_end = blk_start + u64::from(s.block.len);
        let ov_start = chunk_start.max(blk_start);
        let ov_end = chunk_end.min(blk_end);
        if ov_start < ov_end {
            out.push(BlockSlice {
                share,
                key: s.block.key,
                offset: ov_start,
                range: (ov_start - chunk_start) as usize..(ov_end - chunk_start) as usize,
                completes_block: chunk_end >= blk_end,
                finishes_share: chunk_end >= blk_end.min(range_end),
            });
        }
    }
    out
}

/// Result of feeding one chunk to a fetch.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Ingest {
    pub slices: Vec<BlockSlice>,
    /// Block bytes to charge to a live query (zero for background fetches).
    pub block_bytes: u64,
    /// Metadata bytes to charge to a live query.
    pub metadata_bytes: u64,
}

#[derive(Debug, Default)]
pub struct FetchTable {
    fetches: BTreeMap<FetchId, Fetch>,
}

impl Index<&FetchId> for FetchTable {
    type Output = Fetch;
    fn index(&self, id: &FetchId) -> &Fetch {
        &self.fetches[id]
    }
}

impl FetchTable {
    pub fn insert(&mut self, id: FetchId, fetch: Fetch) {
        debug_assert!(
            fetch.owner() != Some(FetchOwner::Draining) || self.draining().is_none_or(|d| d == id),
            "at most one draining fetch"
        );
        self.fetches.insert(id, fetch);
    }
    pub fn get(&self, id: &FetchId) -> Option<&Fetch> {
        self.fetches.get(id)
    }
    pub fn get_mut(&mut self, id: &FetchId) -> Option<&mut Fetch> {
        self.fetches.get_mut(id)
    }
    pub fn remove(&mut self, id: &FetchId) -> Option<Fetch> {
        self.fetches.remove(id)
    }
    pub fn contains_key(&self, id: &FetchId) -> bool {
        self.fetches.contains_key(id)
    }
    pub fn len(&self) -> usize {
        self.fetches.len()
    }
    pub fn is_empty(&self) -> bool {
        self.fetches.is_empty()
    }
    pub fn keys(&self) -> impl Iterator<Item = &FetchId> {
        self.fetches.keys()
    }
    pub fn values(&self) -> impl Iterator<Item = &Fetch> {
        self.fetches.values()
    }
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Fetch> {
        self.fetches.values_mut()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&FetchId, &Fetch)> {
        self.fetches.iter()
    }
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&FetchId, &mut Fetch)> {
        self.fetches.iter_mut()
    }

    /// The single fetch elected to drain, if any.
    pub fn draining(&self) -> Option<FetchId> {
        self.fetches
            .iter()
            .find(|(_, f)| f.owner() == Some(FetchOwner::Draining))
            .map(|(&id, _)| id)
    }

    /// The background GET cheapest to finish, ties broken by id, among those `eligible`.
    pub fn best_drain_candidate(&self, eligible: impl Fn(FetchId) -> bool) -> Option<FetchId> {
        self.fetches
            .iter()
            .filter_map(|(&id, f)| Some((f.drain_cost()?, id)))
            .filter(|&(_, id)| eligible(id))
            .min()
            .map(|(_, id)| id)
    }

    /// Make `winner` the only `Draining` fetch; every other former drain reverts to
    /// `Detached`. `None` demotes the drain entirely.
    pub fn elect_drain(&mut self, winner: Option<FetchId>) {
        for (&id, f) in &mut self.fetches {
            if let FetchBody::Blocks { owner, .. } = &mut f.body {
                if Some(id) == winner {
                    debug_assert!(matches!(owner, FetchOwner::Detached | FetchOwner::Draining));
                    *owner = FetchOwner::Draining;
                } else if *owner == FetchOwner::Draining {
                    *owner = FetchOwner::Detached;
                }
            }
        }
    }

    /// Bytes of the next `len` that still belong to the active query. A read may
    /// straddle a shared prefix.
    pub fn foreground_bytes(&self, id: FetchId, len: usize) -> usize {
        let Some(f) = self.fetches.get(&id) else {
            return 0;
        };
        match f.owner() {
            Some(FetchOwner::Detached | FetchOwner::Draining) => 0,
            Some(FetchOwner::SharedUntil(end)) => {
                end.saturating_sub(f.cursor).min(len as u64) as usize
            }
            _ => len,
        }
    }

    /// A shared prefix has been fully read: the rest is speculative. Returns whether it
    /// was released.
    pub fn release_shared_if_reached(&mut self, id: FetchId) -> bool {
        if let Some(f) = self.fetches.get_mut(&id) {
            let cursor = f.cursor;
            if let FetchBody::Blocks { owner, .. } = &mut f.body
                && matches!(owner, FetchOwner::SharedUntil(end) if cursor >= *end)
            {
                *owner = FetchOwner::Detached;
                return true;
            }
        }
        false
    }

    pub fn mark_share_done(&mut self, id: FetchId, share: usize) {
        if let Some(Fetch {
            body: FetchBody::Blocks { shares, .. },
            ..
        }) = self.fetches.get_mut(&id)
        {
            shares[share].done = true;
        }
    }

    /// Whether dispatch of sibling GETs must wait for a gated fetch's headers.
    pub fn dispatch_gated(&self) -> bool {
        self.fetches.values().any(|f| {
            f.phase
                == FetchPhase::AwaitingHeaders {
                    head_start: Some(0),
                }
        })
    }

    /// A sibling dispatched without its own head start spends one of the gate's slots.
    pub fn spend_head_start(&mut self) {
        for f in self.fetches.values_mut() {
            if let FetchPhase::AwaitingHeaders {
                head_start: Some(n),
            } = &mut f.phase
            {
                *n -= 1;
            }
        }
    }

    /// Drop every dispatch gate (new gates, a fixed-coalescing switch, a superseded query).
    pub fn clear_head_start(&mut self) {
        for f in self.fetches.values_mut() {
            if matches!(f.phase, FetchPhase::AwaitingHeaders { .. }) {
                f.phase = FetchPhase::Queued;
            }
        }
    }

    pub fn mark_streaming(&mut self, id: FetchId) {
        if let Some(f) = self.fetches.get_mut(&id) {
            f.phase = FetchPhase::Streaming;
        }
    }

    /// Validate response headers against the range and validator-pinning contract.
    /// `pin` records or checks the source validator, returning the pinned one on mismatch.
    /// `Ok(None)` for an unknown fetch; otherwise the fetch's source, now `Streaming`.
    pub fn response_begin(
        &mut self,
        id: FetchId,
        meta: &ResponseMeta,
        pin: impl FnOnce(SourceId, &str) -> Result<(), String>,
    ) -> Result<Option<SourceId>, RangeContract> {
        let Some(f) = self.fetches.get_mut(&id) else {
            return Ok(None);
        };
        if meta.status != 206 {
            return Err(RangeContract(format!(
                "expected HTTP 206 Partial Content, got {}",
                meta.status
            )));
        }
        if let Some(v) = &meta.validator
            && let Err(pinned) = pin(f.source, v)
        {
            return Err(RangeContract(format!(
                "source validator changed: pinned={pinned}, got={v}"
            )));
        }
        if let Some(rs) = meta.content_range_start
            && rs != f.range.start
        {
            return Err(RangeContract(format!(
                "Content-Range start {rs} != requested {}",
                f.range.start
            )));
        }
        f.phase = FetchPhase::Streaming;
        Ok(Some(f.source))
    }

    /// Feed a chunk to a fetch: advance its cursor and compute each block's slice.
    /// Shares are marked done by the caller via [`Self::mark_share_done`] once the
    /// decoder has accepted the slice, so a failed decode leaves the block unfinished.
    /// `is_live` says a query is active to be charged for the bytes.
    pub fn ingest(
        &mut self,
        id: FetchId,
        chunk: &[u8],
        is_live: bool,
    ) -> Result<Ingest, RangeContract> {
        let Some(f) = self.fetches.get_mut(&id) else {
            return Ok(Ingest::default());
        };
        f.phase = FetchPhase::Streaming;
        let chunk_start = f.cursor;
        let chunk_end = chunk_start.saturating_add(chunk.len() as u64);
        match &f.body {
            FetchBody::Metadata { .. } => {
                let FetchBody::Metadata { buf } = &mut f.body else {
                    unreachable!()
                };
                buf.extend_from_slice(chunk);
                f.cursor = chunk_end;
                Ok(Ingest {
                    metadata_bytes: if is_live { chunk.len() as u64 } else { 0 },
                    ..Ingest::default()
                })
            }
            FetchBody::Blocks { shares, owner, .. } => {
                if chunk_end > f.range.end {
                    return Err(RangeContract("body exceeds requested range".into()));
                }
                let slices = demux(shares, chunk_start, chunk.len(), f.range.end);
                let live = is_live && !matches!(owner, FetchOwner::Detached | FetchOwner::Draining);
                f.cursor = chunk_end;
                Ok(Ingest {
                    slices,
                    block_bytes: if live { chunk.len() as u64 } else { 0 },
                    metadata_bytes: 0,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: SourceId = SourceId(1);

    fn blk(idx: u32, offset: u64, len: u32) -> CoalescedBlock {
        CoalescedBlock {
            key: BlockKey {
                source: S,
                ifd: 0,
                block_idx: idx,
            },
            offset,
            len,
        }
    }

    fn meta(status: u16) -> ResponseMeta {
        ResponseMeta {
            status,
            content_range_start: None,
            content_range_end_inclusive: None,
            content_length: None,
            validator: None,
        }
    }

    fn table_with(id: u64, f: Fetch) -> FetchTable {
        let mut t = FetchTable::default();
        t.insert(FetchId(id), f);
        t
    }

    fn two_block_fetch(owner: FetchOwner) -> Fetch {
        // blocks at 100..110 and 120..130, 10-byte gap between.
        Fetch::blocks(
            S,
            100..130,
            vec![blk(0, 100, 10), blk(1, 120, 10)],
            owner,
            DrainPolicy::default(),
        )
    }

    // --- demux ---

    #[test]
    fn demux_discards_gap_and_splits_across_blocks() {
        let f = two_block_fetch(FetchOwner::Foreground);
        let s = demux(f.shares(), 105, 20, 130);
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].offset, s[0].range.clone()), (105, 0..5));
        assert!(s[0].completes_block && s[0].finishes_share);
        assert_eq!((s[1].offset, s[1].range.clone()), (120, 15..20));
        assert!(!s[1].completes_block && !s[1].finishes_share);
    }

    #[test]
    fn demux_chunk_entirely_in_gap_or_empty_yields_nothing() {
        let f = two_block_fetch(FetchOwner::Foreground);
        assert!(demux(f.shares(), 110, 10, 130).is_empty());
        assert!(demux(f.shares(), 100, 0, 130).is_empty());
    }

    #[test]
    fn demux_block_ending_exactly_at_chunk_end_completes() {
        let f = two_block_fetch(FetchOwner::Foreground);
        let s = demux(f.shares(), 100, 10, 130);
        assert_eq!(s.len(), 1);
        assert!(s[0].completes_block);
        // One byte short does not complete.
        let s = demux(f.shares(), 100, 9, 130);
        assert!(!s[0].completes_block && !s[0].finishes_share);
    }

    #[test]
    fn demux_prefix_get_finishes_share_before_block_completes() {
        // A first-paint prefix GET [100, 106) of block 100..110.
        let f = Fetch::blocks(
            S,
            100..106,
            vec![blk(0, 100, 10)],
            FetchOwner::Foreground,
            DrainPolicy::default(),
        );
        let s = demux(f.shares(), 100, 6, 106);
        assert!(s[0].finishes_share && !s[0].completes_block);
    }

    #[test]
    fn demux_skips_done_shares_and_feeds_nested_aliases() {
        let mut f = Fetch::blocks(
            S,
            100..130,
            vec![blk(0, 100, 30), blk(1, 110, 10), blk(2, 100, 10)],
            FetchOwner::Foreground,
            DrainPolicy::default(),
        );
        let s = demux(f.shares(), 100, 15, 130);
        assert_eq!(s.iter().map(|x| x.share).collect::<Vec<_>>(), [0, 1, 2]);
        assert_eq!(s[1].range, 10..15);
        if let FetchBody::Blocks { shares, .. } = &mut f.body {
            shares[2].done = true;
        }
        let s = demux(f.shares(), 100, 15, 130);
        assert_eq!(s.iter().map(|x| x.share).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn ingest_advances_cursor_and_defers_share_completion() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let id = FetchId(1);
        let out = t.ingest(id, &[0; 10], true).unwrap();
        assert_eq!((out.slices.len(), out.block_bytes), (1, 10));
        assert_eq!(t[&id].cursor, 110);
        assert!(t[&id].shares().iter().all(|s| !s.done));
        t.mark_share_done(id, 0);
        assert!(t[&id].shares()[0].done);
        assert_eq!(t[&id].phase, FetchPhase::Streaming);
    }

    #[test]
    fn ingest_rejects_overrun_without_advancing() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let err = t.ingest(FetchId(1), &[0; 31], true).unwrap_err();
        assert_eq!(err.0, "body exceeds requested range");
        assert_eq!(t[&FetchId(1)].cursor, 100);
    }

    #[test]
    fn ingest_charges_only_live_foreground_blocks() {
        for (owner, live, want) in [
            (FetchOwner::Foreground, true, 5),
            (FetchOwner::SharedUntil(120), true, 5),
            (FetchOwner::Detached, true, 0),
            (FetchOwner::Draining, true, 0),
            (FetchOwner::Foreground, false, 0),
        ] {
            let mut t = table_with(1, two_block_fetch(owner));
            assert_eq!(
                t.ingest(FetchId(1), &[0; 5], live).unwrap().block_bytes,
                want
            );
        }
    }

    #[test]
    fn ingest_buffers_metadata() {
        let mut t = table_with(1, Fetch::metadata(S, 0..8));
        let out = t.ingest(FetchId(1), &[1, 2, 3], true).unwrap();
        assert_eq!((out.metadata_bytes, out.slices.len()), (3, 0));
        let f = &t[&FetchId(1)];
        assert_eq!((f.cursor, f.remaining_bytes()), (3, 5));
        assert!(matches!(&f.body, FetchBody::Metadata { buf } if buf == &[1, 2, 3]));
    }

    #[test]
    fn ingest_unknown_fetch_is_a_noop() {
        let mut t = FetchTable::default();
        assert_eq!(
            t.ingest(FetchId(9), &[0; 4], true).unwrap(),
            Ingest::default()
        );
    }

    #[test]
    fn shared_prefix_is_released_once_the_cursor_reaches_it() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::SharedUntil(110)));
        let id = FetchId(1);
        assert_eq!(t.foreground_bytes(id, 25), 10);
        t.ingest(id, &[0; 9], true).unwrap();
        assert!(!t.release_shared_if_reached(id));
        assert_eq!(t.foreground_bytes(id, 25), 1);
        t.ingest(id, &[0; 1], true).unwrap();
        assert!(t.release_shared_if_reached(id));
        assert_eq!(t[&id].owner(), Some(FetchOwner::Detached));
        assert_eq!(t.foreground_bytes(id, 25), 0);
    }

    // --- response_begin ---

    fn begin(t: &mut FetchTable, m: &ResponseMeta) -> Result<Option<SourceId>, RangeContract> {
        t.response_begin(FetchId(1), m, |_, _| Ok(()))
    }

    #[test]
    fn response_begin_requires_partial_content() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let err = begin(&mut t, &meta(200)).unwrap_err();
        assert_eq!(err.0, "expected HTTP 206 Partial Content, got 200");
        assert_eq!(t[&FetchId(1)].phase, FetchPhase::Queued);
        assert_eq!(begin(&mut t, &meta(206)).unwrap(), Some(S));
        assert_eq!(t[&FetchId(1)].phase, FetchPhase::Streaming);
    }

    #[test]
    fn response_begin_checks_content_range_start() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let mut m = meta(206);
        m.content_range_start = Some(99);
        assert_eq!(
            begin(&mut t, &m).unwrap_err().0,
            "Content-Range start 99 != requested 100"
        );
        m.content_range_start = Some(100);
        assert!(begin(&mut t, &m).is_ok());
    }

    #[test]
    fn response_begin_pins_the_validator_per_source() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let mut pinned: Option<String> = None;
        let mut pin = |v: &str| match &pinned {
            Some(p) if p != v => Err(p.clone()),
            Some(_) => Ok(()),
            None => {
                pinned = Some(v.to_owned());
                Ok(())
            }
        };
        let mut m = meta(206);
        m.validator = Some("\"a\"".into());
        assert!(t.response_begin(FetchId(1), &m, |_, v| pin(v)).is_ok());
        assert!(t.response_begin(FetchId(1), &m, |_, v| pin(v)).is_ok());
        m.validator = Some("\"b\"".into());
        let err = t.response_begin(FetchId(1), &m, |_, v| pin(v)).unwrap_err();
        assert_eq!(err.0, "source validator changed: pinned=\"a\", got=\"b\"");
        // No validator header: nothing to pin.
        m.validator = None;
        assert!(
            t.response_begin(FetchId(1), &m, |_, _| unreachable!())
                .is_ok()
        );
    }

    #[test]
    fn response_begin_for_an_unknown_fetch_is_ignored() {
        let mut t = FetchTable::default();
        assert_eq!(begin(&mut t, &meta(500)).unwrap(), None);
    }

    // --- phase / gating ---

    #[test]
    fn head_start_gate_counts_down_and_releases_on_first_byte() {
        let mut t = FetchTable::default();
        let mut gated = two_block_fetch(FetchOwner::Foreground);
        gated.phase = FetchPhase::AwaitingHeaders {
            head_start: Some(1),
        };
        t.insert(FetchId(1), gated);
        assert!(!t.dispatch_gated());
        t.spend_head_start();
        assert!(t.dispatch_gated());
        t.ingest(FetchId(1), &[0; 1], true).unwrap();
        assert!(!t.dispatch_gated());
    }

    #[test]
    fn clearing_head_start_reverts_to_queued() {
        let mut t = FetchTable::default();
        let mut gated = two_block_fetch(FetchOwner::Foreground);
        gated.phase = FetchPhase::AwaitingHeaders {
            head_start: Some(0),
        };
        t.insert(FetchId(1), gated);
        t.clear_head_start();
        assert_eq!(t[&FetchId(1)].phase, FetchPhase::Queued);
    }

    // --- end / drain ---

    #[test]
    fn end_error_reports_truncation_then_unfinished_shares() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let id = FetchId(1);
        assert_eq!(
            t[&id].end_error().unwrap(),
            "truncated 206 body: got 0/30 bytes"
        );
        t.ingest(id, &[0; 30], true).unwrap();
        assert_eq!(
            t[&id].end_error().unwrap(),
            "range ended with unfinished blocks"
        );
        t.mark_share_done(id, 0);
        t.mark_share_done(id, 1);
        assert_eq!(t[&id].end_error(), None);
    }

    fn detached(received: u64, remaining: u64) -> Fetch {
        let mut f = Fetch::blocks(
            S,
            100..100 + received + remaining,
            Vec::new(),
            FetchOwner::Detached,
            DrainPolicy::default(),
        );
        f.cursor = 100 + received;
        f
    }

    #[test]
    fn drain_requires_progress_and_a_bounded_tail() {
        let policy = DrainPolicy::default();
        let (tiny, max) = (policy.tiny_tail_bytes, policy.max_drain_bytes);
        let cost = |received, left| detached(received, left).drain_cost();
        assert_eq!(cost(0, 1), None);
        assert_eq!(cost(1, tiny), Some(tiny));
        assert_eq!(cost(1, tiny + 1), None);
        assert_eq!(cost(3 * max, max), Some(max));
        assert_eq!(cost(3 * max - 1, max), None);
        assert_eq!(cost(4 * max, max + 1), None);
        // Foreground and metadata fetches never drain.
        let mut fg = detached(100, 1);
        if let FetchBody::Blocks { owner, .. } = &mut fg.body {
            *owner = FetchOwner::Foreground;
        }
        assert_eq!(fg.drain_cost(), None);
        assert_eq!(Fetch::metadata(S, 0..4).drain_cost(), None);
    }

    fn draining_ids(t: &FetchTable) -> Vec<FetchId> {
        t.iter()
            .filter(|(_, f)| f.owner() == Some(FetchOwner::Draining))
            .map(|(&id, _)| id)
            .collect()
    }

    #[test]
    fn elect_drain_keeps_at_most_one_draining_fetch() {
        let mut t = FetchTable::default();
        for id in [1, 2, 3] {
            t.insert(FetchId(id), detached(100, id));
        }
        assert_eq!(t.draining(), None);
        t.elect_drain(Some(FetchId(2)));
        assert_eq!(draining_ids(&t), [FetchId(2)]);
        t.elect_drain(Some(FetchId(3)));
        assert_eq!(draining_ids(&t), [FetchId(3)]);
        assert_eq!(t[&FetchId(2)].owner(), Some(FetchOwner::Detached));
        t.elect_drain(None);
        assert!(draining_ids(&t).is_empty());
    }

    #[test]
    fn best_drain_candidate_prefers_shortest_tail_then_lowest_id() {
        let mut t = FetchTable::default();
        t.insert(FetchId(5), detached(100, 1));
        t.insert(FetchId(4), detached(100, 1));
        t.insert(FetchId(3), detached(100, 3));
        t.insert(FetchId(2), detached(0, 1)); // no progress: ineligible
        assert_eq!(t.best_drain_candidate(|_| true), Some(FetchId(4)));
        assert_eq!(
            t.best_drain_candidate(|id| id != FetchId(4)),
            Some(FetchId(5))
        );
        // An already-draining fetch stays a candidate so it can be re-elected.
        t.elect_drain(Some(FetchId(3)));
        assert_eq!(
            t.best_drain_candidate(|id| id == FetchId(3)),
            Some(FetchId(3))
        );
        assert_eq!(
            t.values().filter(|f| f.is_background()).count(),
            4,
            "Draining counts as background"
        );
    }
}
