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
    /// Complete object size from Content-Range (independent of this response body).
    pub complete_length: Option<u64>,
    pub validator: Option<String>,
}

impl ResponseMeta {
    /// A complete 206 for an in-memory range (exclusive end).
    pub fn partial(range: Range<u64>, total: u64) -> Self {
        Self {
            status: 206,
            content_range_start: Some(range.start),
            content_range_end_inclusive: range.end.checked_sub(1),
            content_length: range.end.checked_sub(range.start),
            complete_length: Some(total),
            validator: None,
        }
    }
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
    /// The engine owns the request, possibly behind a preemption in its queue.
    Prepared,
    /// Staged by poll_held, still invisible to the host.
    Held,
    /// Delivered to the host, with no response yet.
    AwaitingHeaders,
    /// Headers or body bytes have arrived.
    Streaming,
}

impl FetchPhase {
    pub fn is_issued(self) -> bool {
        matches!(self, Self::AwaitingHeaders | Self::Streaming)
    }
}

/// What became of one block's share of a coalesced GET.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShareState {
    /// The GET still owes this share bytes.
    Pending,
    /// This GET delivered every byte of the block it was asked for.
    Delivered,
    /// The block's decoder stopped (or was replaced); the rest of its bytes are unwanted.
    Abandoned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShareSink {
    Decoder(u32),
    Compressed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchClass {
    Foreground,
    Speculative,
}

/// One block's share of a coalesced GET.
#[derive(Debug, Clone, Copy)]
pub struct BlockShare {
    pub block: CoalescedBlock,
    pub state: ShareState,
    /// Generation of the decoder this share feeds, stamped at dispatch. A share whose
    /// block now has a different generation is stale and never fed.
    pub sink: ShareSink,
}

impl BlockShare {
    #[inline]
    pub fn is_pending(&self) -> bool {
        self.state == ShareState::Pending
    }

    /// Absolute file offset one past the share's block.
    #[inline]
    pub fn end(&self) -> u64 {
        self.block.offset + u64::from(self.block.len)
    }
}

/// Who still wants a fetch's bytes. At most one fetch is `Draining`.
///
/// Read through [`Fetch::owner`]; only [`FetchTable`] transitions it, so
/// `SharedUntil(e)` always satisfies `cursor < e < range.end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchOwner {
    Speculative,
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
        // In-memory producers can supply bytes without an HTTP response.
        response_end: Option<u64>,
    },
    /// A single HTTP range covering 1 or more coalesced blocks from the same source.
    /// Chunks are demuxed into per-block slices; gap bytes are discarded without buffering.
    Blocks(BlocksBody),
}

/// Monotone sweep over stable share indices. The prefix holds intervals
/// spanning the last chunk boundary, the suffix holds unseen starts. Reuse
/// the space between them to compact survivors without per-chunk allocation.
#[derive(Debug, Clone)]
struct ShareSweep {
    order: Vec<usize>,
    active: usize,
    next: usize,
    reordered: bool,
}

impl ShareSweep {
    fn new(blocks: &[CoalescedBlock]) -> Self {
        let mut order: Vec<_> = (0..blocks.len()).collect();
        let reordered = !blocks.is_sorted_by_key(|b| b.offset);
        if reordered {
            order.sort_unstable_by_key(|&i| (blocks[i].offset, i));
        }
        Self {
            order,
            active: 0,
            next: 0,
            reordered,
        }
    }

    /// Append a stable descriptor index, inserting only into the unseen suffix.
    /// Starts at the cursor have not entered the active set yet.
    fn subscribe(&mut self, shares: &[BlockShare], offset: u64) {
        let pos = self.next
            + self.order[self.next..].partition_point(|&i| shares[i].block.offset <= offset);
        self.reordered |= pos < self.order.len();
        self.order.insert(pos, shares.len());
    }

    fn candidates<'a>(
        &'a self,
        shares: &'a [BlockShare],
        end: u64,
    ) -> impl Iterator<Item = usize> + 'a {
        self.order[..self.active]
            .iter()
            .chain(
                self.order[self.next..]
                    .iter()
                    .take_while(move |&&i| shares[i].block.offset < end),
            )
            .copied()
    }

    fn slices(
        &mut self,
        shares: &[BlockShare],
        start: u64,
        end: u64,
        range_end: u64,
    ) -> Vec<BlockSlice> {
        let mut count = self.active;
        while let Some(&i) = self.order.get(self.next) {
            if shares[i].block.offset >= end {
                break;
            }
            self.order[count] = i;
            count += 1;
            self.next += 1;
        }
        // Only out-of-order descriptors need a merge back into caller
        // order, and only when additional intervals enter the active set.
        if self.reordered && count > self.active {
            self.order[..count].sort_unstable();
        }

        let mut out = Vec::new();
        self.active = 0;
        for pos in 0..count {
            let i = self.order[pos];
            let s = &shares[i];
            if !s.is_pending() {
                continue;
            }
            if s.end() > end {
                self.order[self.active] = i;
                self.active += 1;
            }
            if let Some(slice) = block_slice(i, s, start, end, range_end) {
                out.push(slice);
            }
        }
        out
    }
}

/// The block-carrying half of a fetch. Ownership and shares change only through
/// [`FetchTable`] transitions.
#[derive(Debug, Clone)]
pub struct BlocksBody {
    // Only original speculative descriptors have a compressed-store reservation.
    compressed_count: usize,
    shares: Vec<BlockShare>,
    sweep: Option<ShareSweep>,
    checked_generation: Option<u32>,
    owner: FetchOwner,
    policy: DrainPolicy,
    /// Cumulative extra unread gap bytes bridged by late-joiners during the
    /// active query's ownership of this fetch.
    late_join_gap_bytes: u64,
}

impl BlocksBody {
    fn claim(&mut self, end: u64, cursor: u64, range_end: u64) {
        let end = match self.owner {
            FetchOwner::Foreground => return,
            FetchOwner::SharedUntil(old) => old.max(end),
            _ => end,
        };
        self.owner = match Fetch::normalized(FetchOwner::SharedUntil(end), cursor, range_end) {
            FetchOwner::Detached => self.idle_owner(cursor),
            other => other,
        };
    }

    /// The background owner of a GET no live consumer claims past `cursor`.
    ///
    /// The single idle-ownership rule behind [`FetchTable::detach_all`],
    /// [`FetchTable::reassign`], [`FetchTable::unpromote`] and
    /// [`FetchTable::release_shared_if_reached`]: a speculative GET stays
    /// `Speculative` (governed by the prefetch budget) while the compressed
    /// store is still owed bytes past the cursor; anything else is a
    /// `Detached` tail that the drain election either finishes or cancels.
    fn idle_owner(&self, cursor: u64) -> FetchOwner {
        let feeds_store = self.compressed_count != 0
            && self
                .shares
                .iter()
                .any(|s| s.is_pending() && s.sink == ShareSink::Compressed && s.end() > cursor);
        if feeds_store {
            FetchOwner::Speculative
        } else {
            FetchOwner::Detached
        }
    }

    pub fn shares(&self) -> &[BlockShare] {
        &self.shares
    }
    pub fn owner(&self) -> FetchOwner {
        self.owner
    }
    pub fn policy(&self) -> DrainPolicy {
        self.policy
    }
}

/// What [`FetchTable::reassign`] did to a fetch's owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnerChange {
    Unchanged,
    /// Foreground, shared or reclaimed with a new bound.
    Updated,
    /// A live fetch lost its last consumer and is now a background tail.
    Detached,
}

#[derive(Debug, Clone)]
pub struct Fetch {
    pub mode: rg_core::FetchMode,
    pub object: rg_core::ObjectId,
    pub source: SourceId,
    pub range: Range<u64>,
    /// Absolute offset of the next byte expected.
    pub cursor: u64,
    pub phase: FetchPhase,
    /// Siblings allowed before dispatch waits for headers, reserved at planning.
    pub head_start: Option<usize>,
    pub body: FetchBody,
}

impl Fetch {
    pub fn metadata(source: SourceId, range: Range<u64>) -> Self {
        // A probe may be clipped at EOF. Allocate only for bytes actually received.
        Self {
            mode: if range.is_empty() {
                rg_core::FetchMode::Head
            } else {
                rg_core::FetchMode::Range
            },
            object: rg_core::ObjectId::ROOT,
            source,
            cursor: range.start,
            range,
            phase: FetchPhase::Prepared,
            head_start: None,
            body: FetchBody::Metadata {
                buf: Vec::new(),
                response_end: None,
            },
        }
    }

    pub fn object_metadata(source: SourceId, object: rg_core::ObjectId, range: Range<u64>) -> Self {
        let mut fetch = Self::metadata(source, range);
        fetch.object = object;
        fetch
    }

    pub fn request(source: SourceId, r: rg_core::ReadRequest) -> Self {
        let mut f = Self::object_metadata(source, r.object, r.offset..r.offset + r.len);
        f.mode = r.mode;
        f
    }
    pub fn blocks(
        source: SourceId,
        range: Range<u64>,
        blocks: Vec<CoalescedBlock>,
        owner: FetchOwner,
        policy: DrainPolicy,
    ) -> Self {
        let owner = Self::normalized(owner, range.start, range.end);
        Self {
            mode: rg_core::FetchMode::Range,
            object: blocks.first().map_or(rg_core::ObjectId::ROOT, |b| b.object),
            source,
            cursor: range.start,
            range,
            phase: FetchPhase::Prepared,
            head_start: None,
            body: FetchBody::Blocks(BlocksBody {
                compressed_count: if owner == FetchOwner::Speculative {
                    blocks.len()
                } else {
                    0
                },
                sweep: (blocks.len() > 1).then(|| ShareSweep::new(&blocks)),
                checked_generation: None,
                shares: blocks
                    .into_iter()
                    .map(|block| BlockShare {
                        block,
                        state: ShareState::Pending,
                        sink: if owner == FetchOwner::Speculative {
                            ShareSink::Compressed
                        } else {
                            ShareSink::Decoder(0)
                        },
                    })
                    .collect(),
                owner,
                policy,
                late_join_gap_bytes: 0,
            }),
        }
    }

    /// Stamp each share with the generation of the decoder it feeds.
    pub fn with_generations(mut self, generation: impl Fn(&BlockKey) -> u32) -> Self {
        if let FetchBody::Blocks(b) = &mut self.body {
            b.checked_generation = None;
            for s in &mut b.shares {
                s.sink = ShareSink::Decoder(generation(&s.block.key));
            }
        }
        self
    }

    /// Mark the fetch as already handed to the host.
    pub fn issued(mut self) -> Self {
        self.phase = FetchPhase::AwaitingHeaders;
        self
    }

    /// `SharedUntil(e)` is only representable for `cursor < e < end`.
    fn normalized(owner: FetchOwner, cursor: u64, end: u64) -> FetchOwner {
        match owner {
            FetchOwner::SharedUntil(e) if e <= cursor => FetchOwner::Detached,
            FetchOwner::SharedUntil(e) if e >= end => FetchOwner::Foreground,
            other => other,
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
            FetchBody::Blocks(b) => Some(b.owner),
            FetchBody::Metadata { .. } => None,
        }
    }

    pub fn shares(&self) -> &[BlockShare] {
        match &self.body {
            FetchBody::Blocks(b) => &b.shares,
            FetchBody::Metadata { .. } => &[],
        }
    }

    /// Traffic class at dispatch, independent of later promotion or detachment.
    pub fn started_speculative(&self) -> bool {
        matches!(&self.body, FetchBody::Blocks(b) if b.compressed_count != 0)
    }

    /// A codec header may have temporarily raised this producer's priority.
    /// A failed response still has no query-owned decoder to fail.
    pub fn compressed_only(&self) -> bool {
        matches!(&self.body, FetchBody::Blocks(b) if b.compressed_count != 0
            && b.shares.iter().all(|s| !s.is_pending() || s.sink == ShareSink::Compressed))
    }

    /// Furthest offset already claimed by the active foreground query.
    fn foreground_claimed_end(&self) -> u64 {
        match self.owner() {
            Some(FetchOwner::Foreground) => self.range.end,
            Some(FetchOwner::SharedUntil(live_end)) => live_end.max(self.cursor),
            _ => self.cursor,
        }
    }

    /// Extra unread gap bytes that subscribing `block` would force the active
    /// foreground query to stream before `block` begins, or `None` if `block`
    /// cannot subscribe to this fetch.
    pub fn subscribe_gap_bytes(&self, block: CoalescedBlock) -> Option<u64> {
        let FetchBody::Blocks(b) = &self.body else {
            return None;
        };
        let eligible = self.phase.is_issued()
            && self.source == block.key.source
            && self.object == block.object
            && self.cursor <= block.offset
            && block.len != 0
            && block
                .offset
                .checked_add(u64::from(block.len))
                .is_some_and(|end| end <= self.range.end)
            && b.shares.len() > 1
            && !self.pending_shares().any(|s| s.block.key == block.key);
        eligible.then(|| block.offset.saturating_sub(self.foreground_claimed_end()))
    }

    /// Single-pass eligibility check returning the extra unread gap bytes that
    /// subscribing `block` would add, or `None` if `block` is ineligible or
    /// would exceed `max_gap_bytes`.
    ///
    /// A block that adds zero extra gap bytes (already inside the claimed
    /// foreground prefix) is always eligible; otherwise the fetch's cumulative
    /// bridged late-join gap must stay within `max_gap_bytes`.
    pub fn eligible_subscribe_gap(&self, block: CoalescedBlock, max_gap_bytes: u64) -> Option<u64> {
        let extra = self.subscribe_gap_bytes(block)?;
        let FetchBody::Blocks(b) = &self.body else {
            return None;
        };
        (extra == 0 || b.late_join_gap_bytes.saturating_add(extra) <= max_gap_bytes)
            .then_some(extra)
    }

    /// Only coalesced requests can have gaps. Single-block requests may
    /// instead be segments of a split or row-window decoder.
    pub fn can_subscribe(&self, block: CoalescedBlock, max_gap_bytes: u64) -> bool {
        self.eligible_subscribe_gap(block, max_gap_bytes).is_some()
    }

    /// Shares still owed bytes.
    pub fn pending_shares(&self) -> impl Iterator<Item = &BlockShare> {
        self.shares().iter().filter(|s| s.is_pending())
    }

    /// Read-only admission check for the next chunk. A refused chunk can
    /// be retried with a different length without moving the sweep.
    pub fn any_pending_until(&self, end: u64, test: impl Fn(&BlockShare) -> bool) -> bool {
        let FetchBody::Blocks(b) = &self.body else {
            return false;
        };
        let blocked = |s: &BlockShare| {
            s.is_pending() && s.block.offset < end && self.cursor < s.end() && test(s)
        };
        match &b.sweep {
            Some(sweep) => sweep
                .candidates(&b.shares, end)
                .any(|i| blocked(&b.shares[i])),
            None => b.shares.iter().any(blocked),
        }
    }

    /// End of the furthest pending share whose block `is_live` says a consumer wants.
    pub fn live_end(&self, is_live: impl Fn(&BlockKey) -> bool) -> Option<u64> {
        self.pending_shares()
            .filter(|s| matches!(s.sink, ShareSink::Decoder(_)) && is_live(&s.block.key))
            .map(BlockShare::end)
            .max()
    }

    pub fn remaining_bytes(&self) -> u64 {
        self.range.end.saturating_sub(self.cursor)
    }

    /// Remaining bytes owed to the active foreground query on this fetch.
    /// A `SharedUntil(live_end)` fetch contributes only its foreground prefix
    /// up to `live_end`, excluding any speculative or detached suffix beyond it.
    pub fn foreground_remaining_bytes(&self) -> u64 {
        match self.owner() {
            Some(FetchOwner::Speculative) => 0,
            Some(FetchOwner::SharedUntil(live_end)) => live_end.saturating_sub(self.cursor),
            _ => self.remaining_bytes(),
        }
    }

    /// Detached or draining: nobody in the active query needs these bytes.
    pub fn is_background(&self) -> bool {
        matches!(
            self.owner(),
            Some(FetchOwner::Detached | FetchOwner::Draining | FetchOwner::Speculative)
        )
    }

    /// Bytes still needed to finish a background GET if it may be left to drain.
    pub fn drain_cost(&self) -> Option<u64> {
        let FetchBody::Blocks(BlocksBody { policy, .. }) = &self.body else {
            return None;
        };
        if !matches!(
            self.owner(),
            Some(FetchOwner::Detached | FetchOwner::Draining)
        ) {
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
        if self.mode == rg_core::FetchMode::Head && self.phase != FetchPhase::Streaming {
            return Some("missing HEAD response headers".into());
        }
        if self.mode == rg_core::FetchMode::Whole {
            if self.phase != FetchPhase::Streaming {
                return Some("missing whole response headers".into());
            }
            if let FetchBody::Metadata { response_end, .. } = &self.body
                && response_end.is_some_and(|end| end != self.cursor)
            {
                return Some("truncated whole body".into());
            }
            return None;
        }
        let end = match &self.body {
            FetchBody::Metadata { response_end, .. } => (*response_end)?,
            FetchBody::Blocks(_) => self.range.end,
        };
        if self.cursor < end {
            return Some(format!(
                "truncated 206 body: got {}/{} bytes",
                self.cursor.saturating_sub(self.range.start),
                end.saturating_sub(self.range.start)
            ));
        }
        self.pending_shares()
            .next()
            .map(|_| "range ended with unfinished blocks".to_owned())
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

/// Whether `share` feeds the decoder `current` reports for its block. A block with no
/// decoder is not stale: its slices are dropped downstream.
fn is_current(share: &BlockShare, current: &impl Fn(&BlockKey) -> Option<u32>) -> bool {
    match share.sink {
        ShareSink::Compressed => true,
        ShareSink::Decoder(generation) => current(&share.block.key).is_none_or(|g| g == generation),
    }
}

/// Overlap of a chunk covering `[chunk_start, chunk_start + len)` with every pending,
/// current-generation share, in share order. `current` is each block's live decoder
/// generation. Pure.
pub fn demux(
    shares: &[BlockShare],
    chunk_start: u64,
    len: usize,
    range_end: u64,
    current: impl Fn(&BlockKey) -> Option<u32>,
) -> Vec<BlockSlice> {
    let chunk_end = chunk_start.saturating_add(len as u64);
    let mut out = Vec::new();
    for (share, s) in shares.iter().enumerate() {
        if !s.is_pending() || !is_current(s, &current) {
            continue;
        }
        if let Some(slice) = block_slice(share, s, chunk_start, chunk_end, range_end) {
            out.push(slice);
        }
    }
    out
}

fn block_slice(
    share: usize,
    s: &BlockShare,
    chunk_start: u64,
    chunk_end: u64,
    range_end: u64,
) -> Option<BlockSlice> {
    let ov_start = chunk_start.max(s.block.offset);
    let blk_end = s.end();
    let ov_end = chunk_end.min(blk_end);
    (ov_start < ov_end).then(|| BlockSlice {
        share,
        key: s.block.key,
        offset: ov_start,
        range: (ov_start - chunk_start) as usize..(ov_end - chunk_start) as usize,
        completes_block: chunk_end >= blk_end,
        finishes_share: chunk_end >= blk_end.min(range_end),
    })
}

/// Cursor movement shared by local byte ingestion and remote progress reports.
/// A progress acknowledgement covers transport bytes. Decoder completion is
/// acknowledged separately so a failing final slice cannot settle a block.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Advance {
    pub received: u64,
    pub foreground: u64,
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

    fn blocks_mut(&mut self, id: FetchId) -> Option<(&mut BlocksBody, u64, u64)> {
        let f = self.fetches.get_mut(&id)?;
        let (cursor, end) = (f.cursor, f.range.end);
        match &mut f.body {
            FetchBody::Blocks(b) => Some((b, cursor, end)),
            FetchBody::Metadata { .. } => None,
        }
    }

    /// Make `winner` the only `Draining` fetch; every other former drain reverts to
    /// `Detached`. `None` demotes the drain entirely.
    pub fn elect_drain(&mut self, winner: Option<FetchId>) {
        for (&id, f) in &mut self.fetches {
            if let FetchBody::Blocks(b) = &mut f.body {
                if Some(id) == winner {
                    debug_assert!(matches!(
                        b.owner,
                        FetchOwner::Detached | FetchOwner::Draining
                    ));
                    b.owner = FetchOwner::Draining;
                } else if b.owner == FetchOwner::Draining {
                    b.owner = FetchOwner::Detached;
                }
            }
        }
    }

    /// Reset per-fetch late-join unread-gap accounting at a new query boundary,
    /// including fetches that survived a clean completion as `Draining` or `Speculative`.
    pub fn reset_late_join_gaps(&mut self) {
        for f in self.fetches.values_mut() {
            if let FetchBody::Blocks(b) = &mut f.body {
                b.late_join_gap_bytes = 0;
            }
        }
    }

    /// Every block fetch becomes a `Detached` tail, a draining one included.
    pub fn detach_all(&mut self) {
        self.reset_late_join_gaps();
        for f in self.fetches.values_mut() {
            if let FetchBody::Blocks(b) = &mut f.body
                && b.owner != FetchOwner::Speculative
            {
                b.owner = b.idle_owner(f.cursor);
            }
        }
    }

    /// The only owner transition driven by a consumer's interest. `live_end` is the
    /// absolute offset the furthest still-wanted block ends at (`None`: no consumer).
    ///
    /// * A live fetch keeps its bytes only up to `live_end`: `Foreground` when that
    ///   reaches the range end, else `SharedUntil`, never widening an earlier bound.
    ///   With no consumer, or one already behind the cursor, it detaches.
    /// * A background fetch is reclaimed by a consumer that still needs bytes past its
    ///   cursor, otherwise left alone. Reclaiming drops a drain election.
    ///
    /// `SharedUntil(e <= cursor)` and `SharedUntil(range.end)` are never produced.
    pub fn reassign(&mut self, id: FetchId, live_end: Option<u64>) -> OwnerChange {
        let Some((b, cursor, end)) = self.blocks_mut(id) else {
            return OwnerChange::Unchanged;
        };
        let claim = |e: u64| Fetch::normalized(FetchOwner::SharedUntil(e), cursor, end);
        let wanted = live_end.filter(|&e| e > cursor);
        let new = match (b.owner, wanted) {
            (FetchOwner::Detached | FetchOwner::Draining | FetchOwner::Speculative, None) => {
                return OwnerChange::Unchanged;
            }
            (FetchOwner::Detached | FetchOwner::Draining | FetchOwner::Speculative, Some(e)) => {
                claim(e)
            }
            (_, None) => b.idle_owner(cursor),
            (FetchOwner::SharedUntil(old), Some(e)) => claim(e.min(old)),
            (FetchOwner::Foreground, Some(e)) => claim(e),
        };
        if new == b.owner {
            return OwnerChange::Unchanged;
        }
        b.owner = new;
        if new == FetchOwner::Detached {
            OwnerChange::Detached
        } else {
            OwnerChange::Updated
        }
    }

    /// Attach an admitted local decoder without changing existing share indices.
    pub fn subscribe(
        &mut self,
        id: FetchId,
        block: CoalescedBlock,
        generation: u32,
        max_gap_bytes: u64,
    ) -> bool {
        let Some(f) = self.fetches.get_mut(&id) else {
            return false;
        };
        let Some(extra) = f.eligible_subscribe_gap(block, max_gap_bytes) else {
            return false;
        };
        let FetchBody::Blocks(body) = &mut f.body else {
            return false;
        };
        let Some(sweep) = &mut body.sweep else {
            return false;
        };
        sweep.subscribe(&body.shares, block.offset);
        body.shares.push(BlockShare {
            block,
            state: ShareState::Pending,
            sink: ShareSink::Decoder(generation),
        });
        body.checked_generation = None;
        body.late_join_gap_bytes = body.late_join_gap_bytes.saturating_add(extra);
        body.claim(block.offset + u64::from(block.len), f.cursor, f.range.end);
        true
    }

    /// Bind a compressed share to a newly admitted decoder. Other shares retain
    /// their sinks. A second subscriber can extend an existing shared prefix.
    pub fn promote(&mut self, id: FetchId, key: BlockKey, generation: u32) -> bool {
        let Some((body, cursor, range_end)) = self.blocks_mut(id) else {
            return false;
        };
        let Some(share) = body.shares[..body.compressed_count]
            .iter_mut()
            .find(|s| s.block.key == key && s.is_pending())
        else {
            return false;
        };
        body.checked_generation = None;
        share.sink = ShareSink::Decoder(generation);
        let end = share.end();
        body.claim(end, cursor, range_end);
        true
    }

    /// Return a foreground subscription's unread suffix to the compressed
    /// store. The physical GET survives a partial-row decode or query exit.
    pub fn unpromote(&mut self, id: FetchId, key: BlockKey, generation: u32) -> bool {
        let Some((body, cursor, end)) = self.blocks_mut(id) else {
            return false;
        };
        if body.compressed_count == 0 {
            return false;
        }
        let Some(share) = body.shares[..body.compressed_count].iter_mut().find(|s| {
            s.is_pending() && s.block.key == key && s.sink == ShareSink::Decoder(generation)
        }) else {
            return false;
        };
        share.sink = ShareSink::Compressed;
        let live_end = body
            .shares
            .iter()
            .filter(|s| s.is_pending() && matches!(s.sink, ShareSink::Decoder(_)))
            .map(BlockShare::end)
            .filter(|&e| e > cursor)
            .max();
        body.owner = live_end.map_or_else(
            || body.idle_owner(cursor),
            |e| Fetch::normalized(FetchOwner::SharedUntil(e), cursor, end),
        );
        true
    }

    /// The network cursor of a remote fetch can pass a live block while its
    /// row slabs are still queued. Reclaim that GET until decode acknowledges
    /// delivery; treating it as a speculative tail could cancel pinned rows.
    pub fn reassign_remote(&mut self, id: FetchId, live_end: Option<u64>) -> OwnerChange {
        if let Some((body, cursor, _)) = self.blocks_mut(id)
            && live_end.is_some_and(|end| end <= cursor)
        {
            if body.owner == FetchOwner::Foreground {
                return OwnerChange::Unchanged;
            }
            body.owner = FetchOwner::Foreground;
            return OwnerChange::Updated;
        }
        self.reassign(id, live_end)
    }

    /// The decoder `(key, generation)` stopped: no fetch owes it bytes any more. Returns
    /// the fetches whose pending share was abandoned.
    pub fn abandon(&mut self, key: BlockKey, generation: u32) -> Vec<FetchId> {
        let mut touched = Vec::new();
        for (&id, f) in &mut self.fetches {
            let FetchBody::Blocks(b) = &mut f.body else {
                continue;
            };
            let mut any = false;
            for (i, s) in b.shares.iter_mut().enumerate() {
                if s.is_pending() && s.block.key == key && s.sink == ShareSink::Decoder(generation)
                {
                    if i < b.compressed_count {
                        s.sink = ShareSink::Compressed;
                    } else {
                        s.state = ShareState::Abandoned;
                    }
                    any = true;
                }
            }
            if any {
                touched.push(id);
            }
        }
        touched
    }

    /// Replace a fetch's drain policy. Returns whether the fetch is a background tail
    /// whose drain eligibility may have changed, so the caller must re-elect.
    pub fn set_drain_policy(&mut self, id: FetchId, policy: DrainPolicy) -> bool {
        let Some(f) = self.fetches.get_mut(&id) else {
            return false;
        };
        let background = f.is_background();
        match &mut f.body {
            FetchBody::Blocks(b) if b.policy != policy => {
                b.policy = policy;
                background
            }
            _ => false,
        }
    }

    /// The host consumed the request, directly or after staging.
    pub fn mark_issued(&mut self, id: FetchId) {
        if let Some(f) = self.fetches.get_mut(&id)
            && !f.phase.is_issued()
        {
            f.phase = FetchPhase::AwaitingHeaders;
        }
    }

    /// Bytes of the next `len` that still belong to the active query. A read may
    /// straddle a shared prefix.
    pub fn foreground_bytes(&self, id: FetchId, len: usize) -> usize {
        let Some(f) = self.fetches.get(&id) else {
            return 0;
        };
        match f.owner() {
            Some(FetchOwner::Detached | FetchOwner::Draining | FetchOwner::Speculative) => 0,
            Some(FetchOwner::SharedUntil(end)) => {
                end.saturating_sub(f.cursor).min(len as u64) as usize
            }
            _ => len,
        }
    }

    /// A shared prefix has been fully read: the rest is speculative. Returns whether it
    /// was released.
    pub fn release_shared_if_reached(&mut self, id: FetchId) -> bool {
        let Some((b, cursor, _)) = self.blocks_mut(id) else {
            return false;
        };
        if matches!(b.owner, FetchOwner::SharedUntil(end) if cursor >= end) {
            b.owner = b.idle_owner(cursor);
            return true;
        }
        false
    }

    /// The decoder accepted every byte this GET owes `share`. An abandoned share stays so.
    pub fn mark_share_delivered(&mut self, id: FetchId, share: usize) {
        if let Some((b, ..)) = self.blocks_mut(id)
            && b.shares[share].is_pending()
        {
            b.shares[share].state = ShareState::Delivered;
        }
    }

    /// Whether dispatch of sibling GETs must wait for a gated fetch's headers.
    pub fn dispatch_gated(&self) -> bool {
        self.fetches.values().any(|f| f.head_start == Some(0))
    }

    /// A sibling dispatched without its own head start spends one of the gate's slots.
    pub fn spend_head_start(&mut self) {
        for f in self.fetches.values_mut() {
            if let Some(n) = &mut f.head_start {
                *n -= 1;
            }
        }
    }

    /// Drop every dispatch gate without changing delivery ownership.
    pub fn clear_head_start(&mut self) {
        for f in self.fetches.values_mut() {
            f.head_start = None;
        }
    }

    pub fn mark_streaming(&mut self, id: FetchId) {
        if let Some(f) = self.fetches.get_mut(&id) {
            f.phase = FetchPhase::Streaming;
            f.head_start = None;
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
        if f.cursor != f.range.start {
            return Err(RangeContract("response already has body bytes".into()));
        }
        if f.mode != rg_core::FetchMode::Range {
            let head = f.mode == rg_core::FetchMode::Head;
            if f.phase == FetchPhase::Streaming
                || meta.status != 200
                || meta.content_range_start.is_some()
                || meta.content_range_end_inclusive.is_some()
                || if head {
                    meta.content_length.or(meta.complete_length).is_none()
                } else {
                    meta.content_length.is_some_and(|n| n > f.range.end)
                }
            {
                return Err(RangeContract(
                    "invalid HTTP 200 response or excessive body".into(),
                ));
            }
            if let Some(v) = &meta.validator {
                pin(f.source, v).map_err(RangeContract)?;
            }
            if let FetchBody::Metadata { response_end, .. } = &mut f.body {
                *response_end = if head { Some(0) } else { meta.content_length };
            }
            f.phase = FetchPhase::Streaming;
            return Ok(Some(f.source));
        }
        if meta.status != 206 {
            return Err(RangeContract(format!(
                "expected HTTP 206 Partial Content, got {}",
                meta.status
            )));
        }
        let (Some(start), Some(end)) = (meta.content_range_start, meta.content_range_end_inclusive)
        else {
            return Err(RangeContract("missing or invalid Content-Range".into()));
        };
        if start != f.range.start {
            return Err(RangeContract(format!(
                "Content-Range start {start} != requested {}",
                f.range.start
            )));
        }
        // A metadata probe may be clipped only at the object's EOF.
        let expected = if f.is_metadata() {
            meta.complete_length
                .map_or(f.range.end, |total| f.range.end.min(total))
        } else {
            f.range.end
        };
        if end < start
            || meta.complete_length.is_some_and(|total| end >= total)
            || end.checked_add(1) != Some(expected)
            || meta
                .content_length
                .is_some_and(|len| len != expected - start)
        {
            return Err(RangeContract(
                "invalid Content-Range extent or Content-Length".into(),
            ));
        }
        if let Some(v) = &meta.validator
            && let Err(pinned) = pin(f.source, v)
        {
            return Err(RangeContract(format!(
                "source validator changed: pinned={pinned}, got={v}"
            )));
        }
        f.phase = FetchPhase::Streaming;
        f.head_start = None;
        if let FetchBody::Metadata { response_end, .. } = &mut f.body {
            *response_end = Some(expected);
        }
        Ok(Some(f.source))
    }

    /// Advance a block GET to an absolute file offset. Duplicate progress is idempotent.
    pub fn advance(&mut self, id: FetchId, cursor: u64) -> Result<Advance, RangeContract> {
        let Some(f) = self.get_mut(&id) else {
            return Ok(Advance::default());
        };
        if f.is_metadata() || cursor < f.cursor || cursor > f.range.end {
            return Err(RangeContract("invalid block response cursor".into()));
        }
        let received = cursor - f.cursor;
        let foreground = match f.owner() {
            Some(FetchOwner::SharedUntil(end)) => received.min(end.saturating_sub(f.cursor)),
            Some(FetchOwner::Detached | FetchOwner::Draining | FetchOwner::Speculative) => 0,
            _ => received,
        };
        f.cursor = cursor;
        f.phase = FetchPhase::Streaming;
        f.head_start = None;
        Ok(Advance {
            received,
            foreground,
        })
    }

    /// Feed a chunk to a fetch: advance its cursor and compute each block's slice.
    /// Shares are marked delivered by the caller via [`Self::mark_share_delivered`] once
    /// the decoder has accepted the slice, so a failed decode leaves the block unfinished.
    /// Shares feeding a replaced decoder (`current` reports another generation) are
    /// abandoned. `is_live` says a query is active to be charged for the bytes.
    pub fn ingest(
        &mut self,
        id: FetchId,
        chunk: &[u8],
        is_live: bool,
        current: impl Fn(&BlockKey) -> Option<u32>,
    ) -> Result<Ingest, RangeContract> {
        self.ingest_inner(id, chunk, is_live, None, current)
    }

    /// Like [Self::ingest], with a decoder registry revision. Change it
    /// whenever a key can acquire a different generation. Removing a decoder
    /// alone cannot make a current share stale. Recheck *all* pending shares
    /// on revision changes, including future intervals and gap-only reads.
    pub fn ingest_at_generation(
        &mut self,
        id: FetchId,
        chunk: &[u8],
        is_live: bool,
        revision: u32,
        current: impl Fn(&BlockKey) -> Option<u32>,
    ) -> Result<Ingest, RangeContract> {
        self.ingest_inner(id, chunk, is_live, Some(revision), current)
    }

    fn ingest_inner(
        &mut self,
        id: FetchId,
        chunk: &[u8],
        is_live: bool,
        revision: Option<u32>,
        current: impl Fn(&BlockKey) -> Option<u32>,
    ) -> Result<Ingest, RangeContract> {
        let Some(f) = self.fetches.get_mut(&id) else {
            return Ok(Ingest::default());
        };
        let chunk_start = f.cursor;
        let chunk_end = chunk_start
            .checked_add(chunk.len() as u64)
            .ok_or_else(|| RangeContract("body exceeds requested range".into()))?;
        match &mut f.body {
            FetchBody::Metadata { buf, response_end } => {
                if (f.mode != rg_core::FetchMode::Range && f.phase != FetchPhase::Streaming)
                    || chunk_end > response_end.unwrap_or(f.range.end)
                {
                    return Err(RangeContract("body exceeds metadata range".into()));
                }
                f.phase = FetchPhase::Streaming;
                f.head_start = None;
                buf.extend_from_slice(chunk);
                f.cursor = chunk_end;
                Ok(Ingest {
                    metadata_bytes: if is_live { chunk.len() as u64 } else { 0 },
                    ..Ingest::default()
                })
            }
            FetchBody::Blocks(BlocksBody {
                shares,
                compressed_count,
                sweep,
                checked_generation,
                ..
            }) => {
                if chunk_end > f.range.end {
                    return Err(RangeContract("body exceeds requested range".into()));
                }
                if revision.is_none() || revision != *checked_generation {
                    for (i, s) in shares.iter_mut().enumerate() {
                        if s.is_pending() && !is_current(s, &current) {
                            if i < *compressed_count {
                                s.sink = ShareSink::Compressed;
                            } else {
                                s.state = ShareState::Abandoned;
                            }
                        }
                    }
                    *checked_generation = revision;
                }
                let slices = match sweep {
                    Some(sweep) => sweep.slices(shares, chunk_start, chunk_end, f.range.end),
                    None => demux(shares, chunk_start, chunk.len(), f.range.end, |_| None),
                };
                let advance = self.advance(id, chunk_end)?;
                Ok(Ingest {
                    slices,
                    block_bytes: if is_live { advance.foreground } else { 0 },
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
            object: rg_core::ObjectId::ROOT,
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
            content_range_start: Some(100),
            content_range_end_inclusive: Some(129),
            content_length: None,
            complete_length: Some(130),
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

    #[test]
    fn late_shares_keep_indices_preflight_and_exact_ownership() {
        let id = FetchId(1);
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let gap = blk(2, 110, 10);
        assert!(!t.subscribe(id, gap, 7, u64::MAX));
        t.mark_issued(id);
        t.ingest_at_generation(id, &[0; 5], true, 7, |_| None)
            .unwrap();
        t.reassign(id, Some(110));
        for mut bad in [blk(3, 104, 1), blk(3, 129, 2), blk(3, u64::MAX, 1)] {
            assert!(!t.subscribe(id, bad, 7, u64::MAX));
            bad.offset = 110;
            bad.object = rg_core::ObjectId(1);
            assert!(!t.subscribe(id, bad, 7, u64::MAX));
            bad.object = gap.object;
            bad.key.source = SourceId(2);
            assert!(!t.subscribe(id, bad, 7, u64::MAX));
        }
        assert!(t.subscribe(id, gap, 7, u64::MAX));
        assert!(!t.subscribe(id, gap, 7, u64::MAX));
        assert_eq!(t[&id].owner(), Some(FetchOwner::SharedUntil(120)));
        assert!(t.subscribe(id, blk(3, 108, 15), 8, u64::MAX));
        assert_eq!(t[&id].owner(), Some(FetchOwner::SharedUntil(123)));
        assert!(!t[&id].any_pending_until(110, |s| s.block.key == gap.key));
        assert!(t[&id].any_pending_until(111, |s| s.block.key == gap.key));
        for len in [6, 11, 8] {
            let f = &t[&id];
            let expected = demux(f.shares(), f.cursor, len, 130, |_| None);
            let out = t
                .ingest_at_generation(id, &[0; 11][..len], true, 7, |_| None)
                .unwrap();
            assert_eq!(out.slices, expected);
        }
    }

    #[test]
    fn late_share_has_no_speculative_reservation_and_rechecks_generation() {
        let id = FetchId(1);
        let mut t = table_with(1, two_block_fetch(FetchOwner::Speculative).issued());
        t.ingest_at_generation(id, &[0; 10], true, 5, |_| None)
            .unwrap();
        let gap = blk(2, 110, 10);
        assert!(t.subscribe(id, gap, 4, u64::MAX));
        let out = t
            .ingest_at_generation(id, &[0; 1], true, 5, |_| Some(5))
            .unwrap();
        assert!(out.slices.is_empty());
        assert_eq!(t[&id].shares()[2].state, ShareState::Abandoned);
        t.reassign(id, None);
        assert_eq!(t[&id].owner(), Some(FetchOwner::Speculative));
        let suffix = blk(3, 111, 9);
        assert!(t.subscribe(id, suffix, 6, u64::MAX));
        assert!(t.abandon(suffix.key, 5).is_empty());
        assert_eq!(t.abandon(suffix.key, 6), [id]);
        assert_eq!(t[&id].shares()[3].state, ShareState::Abandoned);
        assert!(!t.promote(id, suffix.key, 7));
    }

    #[test]
    fn late_join_gap_cap_bounds_dead_bytes_but_allows_zero_extra_gap() {
        let id = FetchId(1);
        let fetch = Fetch::blocks(
            S,
            0..2_000_000,
            vec![blk(0, 0, 1000), blk(1, 1_999_000, 1000)],
            FetchOwner::Detached,
            DrainPolicy::default(),
        )
        .issued();
        let mut t = table_with(1, fetch);

        // Oversized unread gap (1 MiB) on a detached fetch is rejected under a 256 KiB cap.
        let far = blk(2, 1_000_000, 65_536);
        assert_eq!(t[&id].subscribe_gap_bytes(far), Some(1_000_000));
        assert!(!t.subscribe(id, far, 1, 256 * 1024));
        assert_eq!(t[&id].owner(), Some(FetchOwner::Detached));

        // Small unread gap (128 KiB) fits the 256 KiB cap and claims through block end.
        let near = blk(3, 128 * 1024, 32 * 1024);
        assert_eq!(t[&id].subscribe_gap_bytes(near), Some(128 * 1024));
        assert!(t.subscribe(id, near, 1, 256 * 1024));
        assert_eq!(t[&id].owner(), Some(FetchOwner::SharedUntil(160 * 1024)));

        // A second gap of 128 KiB brings cumulative bridged gap to 256 KiB (allowed).
        let mid = blk(4, 288 * 1024, 32 * 1024);
        assert_eq!(t[&id].subscribe_gap_bytes(mid), Some(128 * 1024));
        assert!(t.subscribe(id, mid, 1, 256 * 1024));
        assert_eq!(t[&id].owner(), Some(FetchOwner::SharedUntil(320 * 1024)));

        // A third non-zero gap exceeds the cumulative 256 KiB cap and is rejected.
        let chained = blk(5, 320 * 1024 + 1, 32 * 1024);
        assert_eq!(t[&id].subscribe_gap_bytes(chained), Some(1));
        assert!(!t.subscribe(id, chained, 1, 256 * 1024));

        // A block inside the already-claimed prefix adds 0 extra gap bytes and is
        // still allowed even when the gap budget is exhausted (or cap is 0).
        let free = blk(6, 200 * 1024, 32 * 1024);
        assert_eq!(t[&id].subscribe_gap_bytes(free), Some(0));
        assert!(t.subscribe(id, free, 1, 0));

        // Detaching for a subsequent query resets the cumulative gap budget.
        t.detach_all();
        assert_eq!(t[&id].owner(), Some(FetchOwner::Detached));
        assert!(t.subscribe(id, blk(7, 256 * 1024, 16 * 1024), 2, 256 * 1024));
    }

    #[test]
    fn sweep_preserves_descriptor_order_through_aliases_and_gaps() {
        let id = FetchId(1);
        let mut t = table_with(
            1,
            Fetch::blocks(
                S,
                100..140,
                vec![
                    blk(0, 110, 8),
                    blk(1, 100, 20),
                    blk(2, 110, 4),
                    blk(3, 110, 8),
                    blk(4, 130, 10),
                ],
                FetchOwner::Foreground,
                DrainPolicy::default(),
            ),
        );
        for (len, expected) in [
            (10, vec![1]),
            (4, vec![0, 1, 2, 3]),
            (6, vec![0, 1, 3]),
            (10, vec![]),
            (10, vec![4]),
        ] {
            let f = &t[&id];
            let end = f.cursor + len as u64;
            assert_eq!(f.any_pending_until(end, |_| true), !expected.is_empty());
            let linear = demux(f.shares(), f.cursor, len, 140, |_| None);
            let out = t
                .ingest_at_generation(id, &[0; 10][..len], true, 0, |_| None)
                .unwrap();
            assert_eq!(out.slices, linear);
            assert_eq!(
                out.slices.iter().map(|s| s.share).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn revision_settles_future_shares_even_in_a_gap_and_promotion_forces_recheck() {
        let id = FetchId(1);
        for owner in [FetchOwner::Foreground, FetchOwner::Speculative] {
            let mut t = table_with(1, two_block_fetch(owner).with_generations(|_| 1));
            t.ingest_at_generation(id, &[0; 10], true, 1, |_| Some(1))
                .unwrap();
            t.mark_share_delivered(id, 0);
            t.ingest_at_generation(id, &[0; 3], true, 1, |_| panic!("unchanged revision"))
                .unwrap();
            assert!(
                t.ingest_at_generation(id, &[0; 3], true, 2, |_| Some(2))
                    .unwrap()
                    .slices
                    .is_empty()
            );
            assert_eq!(t[&id].shares()[0].state, ShareState::Delivered);
            if owner == FetchOwner::Speculative {
                assert_eq!(t[&id].shares()[1].sink, ShareSink::Compressed);
                assert!(t.promote(id, blk(1, 120, 10).key, 1));
                t.ingest_at_generation(id, &[0; 4], true, 2, |_| Some(2))
                    .unwrap();
                assert_eq!(t[&id].shares()[1].sink, ShareSink::Compressed);
                t.detach_all();
                assert_eq!(t[&id].owner(), Some(FetchOwner::Speculative));
                let out = t
                    .ingest_at_generation(id, &[0; 10], true, 2, |_| Some(2))
                    .unwrap();
                assert_eq!(out.slices[0].share, 1);
                let FetchBody::Blocks(body) = &t[&id].body else {
                    unreachable!()
                };
                assert_eq!(body.idle_owner(t[&id].cursor), FetchOwner::Detached);
            } else {
                assert_eq!(t[&id].shares()[1].state, ShareState::Abandoned);
                assert!(
                    t.ingest_at_generation(id, &[0; 14], true, 3, |_| None)
                        .unwrap()
                        .slices
                        .is_empty()
                );
            }
        }
    }

    #[test]
    fn randomized_sweep_matches_linear_scan_and_pending_preflight() {
        let mut seed = 91u32;
        let mut random = |limit| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) % limit
        };
        let id = FetchId(1);
        for case in 0..256 {
            let count = 1 + random(80);
            let mut blocks: Vec<_> = (0..count)
                .map(|i| blk(i, u64::from(random(48)) * 4, 1 + random(60)))
                .collect();
            if case % 2 == 0 {
                blocks.sort_by_key(|b| b.offset);
            }
            let speculative = case % 3 == 0;
            let owner = if speculative {
                FetchOwner::Speculative
            } else {
                FetchOwner::Foreground
            };
            // Both a prefix and a suffix may be clipped by this GET.
            let mut t = table_with(
                1,
                Fetch::blocks(S, 8..200, blocks, owner, DrainPolicy::default()),
            );
            let mut reference = t[&id].shares().to_vec();
            let mut generations = vec![0; count as usize];
            let mut revision = 0;
            let mut cursor = 8;
            while cursor < 200 {
                if random(4) == 0 {
                    revision += 1;
                    generations[random(count) as usize] = revision;
                }
                let current = |k: &BlockKey| Some(generations[k.block_idx as usize]);
                let len = u64::from(random(18)).min(200 - cursor);
                let end = cursor + len;
                let key = random(count);
                let test = |s: &BlockShare| s.block.key.block_idx == key;
                assert_eq!(
                    t[&id].any_pending_until(end, test),
                    reference.iter().any(|s| s.is_pending()
                        && s.block.offset < end
                        && cursor < s.end()
                        && test(s))
                );
                for s in &mut reference {
                    if s.is_pending() && !is_current(s, &current) {
                        if speculative {
                            s.sink = ShareSink::Compressed;
                        } else {
                            s.state = ShareState::Abandoned;
                        }
                    }
                }
                let expected = demux(&reference, cursor, len as usize, 200, current);
                let out = t
                    .ingest_at_generation(id, &[0; 18][..len as usize], true, revision, current)
                    .unwrap();
                assert_eq!(out.slices, expected, "case {case} at {cursor}");
                for (s, r) in t[&id].shares().iter().zip(&reference) {
                    assert_eq!((s.state, s.sink), (r.state, r.sink));
                }
                for s in expected {
                    if s.finishes_share {
                        t.mark_share_delivered(id, s.share);
                        reference[s.share].state = ShareState::Delivered;
                    }
                }
                cursor = end;
            }
        }
    }

    // --- demux ---

    #[test]
    fn demux_discards_gap_and_splits_across_blocks() {
        let f = two_block_fetch(FetchOwner::Foreground);
        let s = demux(f.shares(), 105, 20, 130, |_| None);
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].offset, s[0].range.clone()), (105, 0..5));
        assert!(s[0].completes_block && s[0].finishes_share);
        assert_eq!((s[1].offset, s[1].range.clone()), (120, 15..20));
        assert!(!s[1].completes_block && !s[1].finishes_share);
    }

    #[test]
    fn demux_chunk_entirely_in_gap_or_empty_yields_nothing() {
        let f = two_block_fetch(FetchOwner::Foreground);
        assert!(demux(f.shares(), 110, 10, 130, |_| None).is_empty());
        assert!(demux(f.shares(), 100, 0, 130, |_| None).is_empty());
    }

    #[test]
    fn demux_block_ending_exactly_at_chunk_end_completes() {
        let f = two_block_fetch(FetchOwner::Foreground);
        let s = demux(f.shares(), 100, 10, 130, |_| None);
        assert_eq!(s.len(), 1);
        assert!(s[0].completes_block);
        // One byte short does not complete.
        let s = demux(f.shares(), 100, 9, 130, |_| None);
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
        let s = demux(f.shares(), 100, 6, 106, |_| None);
        assert!(s[0].finishes_share && !s[0].completes_block);
    }

    #[test]
    fn demux_skips_done_shares_and_feeds_nested_aliases() {
        let mut t = table_with(
            1,
            Fetch::blocks(
                S,
                100..130,
                vec![blk(0, 100, 30), blk(1, 110, 10), blk(2, 100, 10)],
                FetchOwner::Foreground,
                DrainPolicy::default(),
            ),
        );
        let id = FetchId(1);
        let f = &t[&id];
        let s = demux(f.shares(), 100, 15, 130, |_| None);
        assert_eq!(s.iter().map(|x| x.share).collect::<Vec<_>>(), [0, 1, 2]);
        assert_eq!(s[1].range, 10..15);
        t.mark_share_delivered(id, 2);
        let s = demux(t[&id].shares(), 100, 15, 130, |_| None);
        assert_eq!(s.iter().map(|x| x.share).collect::<Vec<_>>(), [0, 1]);
        // A share feeding a replaced decoder is skipped too.
        let s = demux(t[&id].shares(), 100, 15, 130, |k| {
            Some(u32::from(k.block_idx == 0))
        });
        assert_eq!(s.iter().map(|x| x.share).collect::<Vec<_>>(), [1]);
    }

    #[test]
    fn ingest_advances_cursor_and_defers_share_completion() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let id = FetchId(1);
        let out = t.ingest(id, &[0; 10], true, |_| None).unwrap();
        assert_eq!((out.slices.len(), out.block_bytes), (1, 10));
        assert_eq!(t[&id].cursor, 110);
        assert!(t[&id].shares().iter().all(BlockShare::is_pending));
        t.mark_share_delivered(id, 0);
        assert_eq!(t[&id].shares()[0].state, ShareState::Delivered);
        assert_eq!(t[&id].phase, FetchPhase::Streaming);
    }

    #[test]
    fn ingest_rejects_overrun_without_advancing() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let id = FetchId(1);
        let err = t.ingest(id, &[0; 31], true, |_| Some(1)).unwrap_err();
        assert_eq!(err.0, "body exceeds requested range");
        assert_eq!(t[&id].cursor, 100);
        assert_eq!(t[&id].phase, FetchPhase::Prepared);
        assert_eq!(t[&id].pending_shares().count(), 2);

        let start = u64::MAX - 1;
        let f = Fetch::blocks(
            S,
            start..u64::MAX,
            vec![blk(0, start, 1)],
            FetchOwner::Foreground,
            DrainPolicy::default(),
        );
        let mut t = table_with(1, f);
        assert!(t.ingest(id, &[0; 2], true, |_| Some(1)).is_err());
        assert_eq!(t[&id].cursor, start);
        assert_eq!(t[&id].phase, FetchPhase::Prepared);
        assert_eq!(t[&id].pending_shares().count(), 1);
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
                t.ingest(FetchId(1), &[0; 5], live, |_| None)
                    .unwrap()
                    .block_bytes,
                want
            );
        }
    }

    #[test]
    fn ingest_buffers_metadata() {
        let mut t = table_with(1, Fetch::metadata(S, 0..8));
        let out = t.ingest(FetchId(1), &[1, 2, 3], true, |_| None).unwrap();
        assert_eq!((out.metadata_bytes, out.slices.len()), (3, 0));
        let f = &t[&FetchId(1)];
        assert_eq!((f.cursor, f.remaining_bytes()), (3, 5));
        assert!(matches!(&f.body, FetchBody::Metadata { buf, .. } if buf == &[1, 2, 3]));
    }

    #[test]
    fn ingest_unknown_fetch_is_a_noop() {
        let mut t = FetchTable::default();
        assert_eq!(
            t.ingest(FetchId(9), &[0; 4], true, |_| None).unwrap(),
            Ingest::default()
        );
    }

    #[test]
    fn remote_progress_crossing_a_shared_boundary_is_idempotent() {
        let id = FetchId(1);
        let mut t = table_with(1, two_block_fetch(FetchOwner::SharedUntil(110)));
        assert!(t.advance(id, 99).is_err());
        assert!(t.advance(id, 131).is_err());
        assert_eq!(t[&id].cursor, 100);
        assert_eq!(
            t.advance(id, 118).unwrap(),
            Advance {
                received: 18,
                foreground: 10
            }
        );
        assert!(t.release_shared_if_reached(id));
        assert_eq!(t.advance(id, 118).unwrap(), Advance::default());
        assert_eq!(
            t.advance(id, 130).unwrap(),
            Advance {
                received: 12,
                foreground: 0
            }
        );
    }

    #[test]
    fn shared_prefix_is_released_once_the_cursor_reaches_it() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::SharedUntil(110)));
        let id = FetchId(1);
        assert_eq!(t.foreground_bytes(id, 25), 10);
        t.ingest(id, &[0; 9], true, |_| None).unwrap();
        assert!(!t.release_shared_if_reached(id));
        assert_eq!(t.foreground_bytes(id, 25), 1);
        t.ingest(id, &[0; 1], true, |_| None).unwrap();
        assert!(t.release_shared_if_reached(id));
        assert_eq!(t[&id].owner(), Some(FetchOwner::Detached));
        assert_eq!(t.foreground_bytes(id, 25), 0);
    }

    // --- response_begin ---

    fn begin(t: &mut FetchTable, m: &ResponseMeta) -> Result<Option<SourceId>, RangeContract> {
        t.response_begin(FetchId(1), m, |_, _| Ok(()))
    }

    #[test]
    fn head_cannot_finish_before_headers() {
        let head = Fetch::metadata(S, 0..0).issued();
        assert_eq!(
            head.end_error().as_deref(),
            Some("missing HEAD response headers")
        );
    }

    #[test]
    fn metadata_does_not_preallocate_the_requested_extent() {
        let f = Fetch::metadata(S, 0..u64::MAX);
        let FetchBody::Metadata { buf, .. } = f.body else {
            unreachable!()
        };
        assert_eq!(buf.capacity(), 0);
    }

    #[test]
    fn whole_requires_200_and_enforces_both_limits_before_buffering() {
        use rg_core::{FetchMode, ObjectId, ReadRequest};
        let id = FetchId(1);
        let make = || {
            table_with(
                1,
                Fetch::request(
                    S,
                    ReadRequest {
                        object: ObjectId(3),
                        mode: FetchMode::Whole,
                        offset: 0,
                        len: 4,
                    },
                ),
            )
        };
        let response = |len| ResponseMeta {
            status: 200,
            content_range_start: None,
            content_range_end_inclusive: None,
            content_length: len,
            complete_length: None,
            validator: None,
        };
        let mut t = make();
        assert!(t.ingest(id, &[1], true, |_| None).is_err());
        assert!(begin(&mut t, &meta(206)).is_err());
        assert!(begin(&mut t, &response(Some(5))).is_err());
        begin(&mut t, &response(Some(3))).unwrap();
        assert!(begin(&mut t, &response(Some(3))).is_err());
        t.ingest(id, &[1, 2], true, |_| None).unwrap();
        assert!(t[&id].end_error().is_some());
        assert!(t.ingest(id, &[3, 4], true, |_| None).is_err());
        assert_eq!(t[&id].cursor, 2);
        t.ingest(id, &[3], true, |_| None).unwrap();
        assert!(t[&id].end_error().is_none());
        t.remove(&id);
        assert!(begin(&mut t, &response(None)).unwrap().is_none());
        let mut t = make();
        begin(&mut t, &response(None)).unwrap();
        t.ingest(id, &[1, 2], true, |_| None).unwrap();
        assert!(t[&id].end_error().is_none());
        assert!(t.ingest(id, &[3, 4, 5], true, |_| None).is_err());
        let mut t = table_with(1, Fetch::metadata(S, 0..0));
        assert!(begin(&mut t, &response(None)).is_err());
        begin(&mut t, &response(Some(42))).unwrap();
        assert!(t.ingest(id, &[1], true, |_| None).is_err());
        assert!(t[&id].end_error().is_none());
    }

    #[test]
    fn response_begin_requires_partial_content() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let err = begin(&mut t, &meta(200)).unwrap_err();
        assert_eq!(err.0, "expected HTTP 206 Partial Content, got 200");
        assert_eq!(t[&FetchId(1)].phase, FetchPhase::Prepared);
        assert_eq!(begin(&mut t, &meta(206)).unwrap(), Some(S));
        assert_eq!(t[&FetchId(1)].phase, FetchPhase::Streaming);
    }

    #[test]
    fn partial_content_requires_the_entire_requested_extent() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let valid = ResponseMeta::partial(100..130, 150);
        for invalid in [
            ResponseMeta {
                content_range_start: None,
                ..valid.clone()
            },
            ResponseMeta {
                content_range_end_inclusive: None,
                ..valid.clone()
            },
            ResponseMeta {
                complete_length: None,
                ..ResponseMeta::partial(100..129, 150)
            },
            ResponseMeta {
                complete_length: None,
                ..ResponseMeta::partial(100..131, 150)
            },
            ResponseMeta {
                content_length: Some(29),
                ..valid.clone()
            },
            ResponseMeta::partial(100..130, 129),
            ResponseMeta::partial(100..129, 129),
            ResponseMeta::partial(100..131, 150),
            ResponseMeta {
                content_range_end_inclusive: Some(u64::MAX),
                ..valid.clone()
            },
        ] {
            assert!(begin(&mut t, &invalid).is_err());
            assert_eq!(t[&FetchId(1)].phase, FetchPhase::Prepared);
        }
        begin(
            &mut t,
            &ResponseMeta {
                complete_length: None,
                ..valid
            },
        )
        .unwrap();
    }

    #[test]
    fn metadata_clips_only_at_eof_and_never_rewinds_or_buffers_an_overrun() {
        let id = FetchId(1);
        let mut t = table_with(1, Fetch::metadata(S, 100..130).issued());
        for invalid in [
            ResponseMeta::partial(100..120, 121),
            ResponseMeta::partial(100..131, 150),
            ResponseMeta::partial(100..120, 119),
            ResponseMeta {
                content_length: Some(21),
                ..ResponseMeta::partial(100..120, 120)
            },
        ] {
            assert!(begin(&mut t, &invalid).is_err());
            assert_eq!(t[&id].phase, FetchPhase::AwaitingHeaders);
        }
        let mut clipped = ResponseMeta::partial(100..120, 120);
        clipped.content_length = None;
        begin(&mut t, &clipped).unwrap();
        t.ingest(id, &[1; 12], true, |_| None).unwrap();
        assert_eq!(
            t[&id].end_error().unwrap(),
            "truncated 206 body: got 12/20 bytes"
        );
        assert!(begin(&mut t, &clipped).is_err());
        assert!(t.ingest(id, &[2; 9], true, |_| None).is_err());
        assert_eq!(t[&id].cursor, 112);
        t.ingest(id, &[3; 8], true, |_| None).unwrap();
        assert_eq!(t[&id].end_error(), None);
        assert!(matches!(&t[&id].body, FetchBody::Metadata {buf,..}
            if buf == &[&[1;12][..], &[3;8]].concat()));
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
        gated.head_start = Some(1);
        t.insert(FetchId(1), gated);
        assert!(!t.dispatch_gated());
        t.spend_head_start();
        assert!(t.dispatch_gated());
        t.mark_issued(FetchId(1));
        assert!(t.dispatch_gated());
        t.ingest(FetchId(1), &[0; 1], true, |_| None).unwrap();
        assert!(!t.dispatch_gated());
    }

    #[test]
    fn clearing_head_start_does_not_issue() {
        let mut t = FetchTable::default();
        let mut gated = two_block_fetch(FetchOwner::Foreground);
        gated.head_start = Some(0);
        t.insert(FetchId(1), gated);
        t.clear_head_start();
        assert!(!t.dispatch_gated());
        assert_eq!(t[&FetchId(1)].phase, FetchPhase::Prepared);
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
        t.ingest(id, &[0; 30], true, |_| None).unwrap();
        assert_eq!(
            t[&id].end_error().unwrap(),
            "range ended with unfinished blocks"
        );
        t.mark_share_delivered(id, 0);
        t.mark_share_delivered(id, 1);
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
        let mut fg = Fetch::blocks(
            S,
            100..201,
            Vec::new(),
            FetchOwner::Foreground,
            DrainPolicy::default(),
        );
        fg.cursor = 200;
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

    // --- owner transitions ---

    #[test]
    fn reassign_normalizes_to_foreground_shared_or_detached() {
        let id = FetchId(1);
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        // Reaches the range end: stays Foreground.
        assert_eq!(t.reassign(id, Some(130)), OwnerChange::Unchanged);
        assert_eq!(t[&id].owner(), Some(FetchOwner::Foreground));
        assert_eq!(t.reassign(id, Some(110)), OwnerChange::Updated);
        assert_eq!(t[&id].owner(), Some(FetchOwner::SharedUntil(110)));
        // Never widened.
        assert_eq!(t.reassign(id, Some(125)), OwnerChange::Unchanged);
        assert_eq!(t[&id].owner(), Some(FetchOwner::SharedUntil(110)));
        // A bound at or behind the cursor detaches.
        t.ingest(id, &[0; 10], true, |_| None).unwrap();
        assert_eq!(t.reassign(id, Some(110)), OwnerChange::Detached);
        assert_eq!(t[&id].owner(), Some(FetchOwner::Detached));
        // A background tail is reclaimed only by a consumer ahead of the cursor.
        assert_eq!(t.reassign(id, None), OwnerChange::Unchanged);
        assert_eq!(t.reassign(id, Some(110)), OwnerChange::Unchanged);
        assert_eq!(t.reassign(id, Some(125)), OwnerChange::Updated);
        assert_eq!(t[&id].owner(), Some(FetchOwner::SharedUntil(125)));
        assert_eq!(t.reassign(id, None), OwnerChange::Detached);
    }

    #[test]
    fn unrepresentable_shared_bounds_are_normalized_at_construction() {
        for (until, want) in [
            (100, FetchOwner::Detached),
            (130, FetchOwner::Foreground),
            (110, FetchOwner::SharedUntil(110)),
        ] {
            assert_eq!(
                two_block_fetch(FetchOwner::SharedUntil(until)).owner(),
                Some(want)
            );
        }
    }

    #[test]
    fn reclaiming_a_drain_leaves_at_most_one_draining() {
        let mut t = FetchTable::default();
        for id in [1, 2] {
            t.insert(FetchId(id), detached(100, id));
        }
        t.elect_drain(Some(FetchId(1)));
        assert_eq!(t.reassign(FetchId(1), None), OwnerChange::Unchanged);
        t.detach_all();
        assert_eq!(t.draining(), None);
    }

    #[test]
    fn abandon_retires_only_the_matching_decoder_generation() {
        let mut t = table_with(
            1,
            two_block_fetch(FetchOwner::Foreground).with_generations(|k| k.block_idx + 7),
        );
        let id = FetchId(1);
        assert!(t.abandon(blk(0, 100, 10).key, 3).is_empty());
        assert_eq!(t.abandon(blk(0, 100, 10).key, 7), [id]);
        assert_eq!(t[&id].shares()[0].state, ShareState::Abandoned);
        assert!(t[&id].shares()[1].is_pending());
        // Abandoned stays abandoned even if the decoder later "accepts" the slice.
        t.mark_share_delivered(id, 0);
        assert_eq!(t[&id].shares()[0].state, ShareState::Abandoned);
    }

    #[test]
    fn ingest_abandons_stale_generation_shares() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        let id = FetchId(1);
        let out = t
            .ingest(id, &[0; 30], true, |k| Some(u32::from(k.block_idx == 0)))
            .unwrap();
        assert_eq!(out.slices.len(), 1);
        assert_eq!(t[&id].shares()[0].state, ShareState::Abandoned);
    }

    #[test]
    fn drain_policy_change_asks_background_fetches_to_reelect() {
        let mut t = FetchTable::default();
        t.insert(FetchId(1), detached(100, 1));
        t.insert(FetchId(2), two_block_fetch(FetchOwner::Foreground));
        assert!(!t.set_drain_policy(FetchId(1), DrainPolicy::default()));
        assert!(t.set_drain_policy(FetchId(1), DrainPolicy::MULTIPLEXED));
        assert!(!t.set_drain_policy(FetchId(2), DrainPolicy::MULTIPLEXED));
        assert!(!t.set_drain_policy(FetchId(9), DrainPolicy::MULTIPLEXED));
    }

    #[test]
    fn issuing_ends_the_unissued_phase_once() {
        let mut t = table_with(1, two_block_fetch(FetchOwner::Foreground));
        t.mark_issued(FetchId(1));
        assert_eq!(t[&FetchId(1)].phase, FetchPhase::AwaitingHeaders);
        t.mark_streaming(FetchId(1));
        t.mark_issued(FetchId(1));
        assert_eq!(t[&FetchId(1)].phase, FetchPhase::Streaming);
    }

    #[test]
    fn shared_until_foreground_remaining_excludes_compressed_suffix() {
        let prefix = 4 * 1024;
        let suffix = 200 * 1024;
        let b0 = blk(0, 0, prefix);
        let b1 = blk(1, u64::from(prefix), suffix);
        let mut t = FetchTable::default();
        let id = FetchId(1);
        t.insert(
            id,
            Fetch::blocks(
                SourceId(1),
                0..u64::from(prefix + suffix),
                vec![b0, b1],
                FetchOwner::Speculative,
                DrainPolicy::default(),
            )
            .issued(),
        );
        assert_eq!(t[&id].foreground_remaining_bytes(), 0);
        assert!(t.promote(id, b0.key, 1));
        assert_eq!(
            t[&id].owner(),
            Some(FetchOwner::SharedUntil(u64::from(prefix)))
        );
        assert_eq!(t[&id].foreground_remaining_bytes(), u64::from(prefix));

        let mid = vec![0u8; 1024];
        t.ingest(id, &mid, false, |k| (*k == b0.key).then_some(1))
            .unwrap();
        assert_eq!(
            t[&id].owner(),
            Some(FetchOwner::SharedUntil(u64::from(prefix)))
        );
        assert_eq!(
            t[&id].foreground_remaining_bytes(),
            u64::from(prefix) - 1024
        );

        let rest_of_prefix = vec![0u8; (prefix - 1024) as usize];
        t.ingest(id, &rest_of_prefix, false, |k| (*k == b0.key).then_some(1))
            .unwrap();
        assert_eq!(t[&id].foreground_remaining_bytes(), 0);
        t.reassign(id, None);
        assert_eq!(t[&id].owner(), Some(FetchOwner::Speculative));
        assert_eq!(t[&id].foreground_remaining_bytes(), 0);
        assert_eq!(t[&id].remaining_bytes(), u64::from(suffix));
    }

    // --- idle ownership ---

    fn spec(range: Range<u64>, blocks: Vec<CoalescedBlock>) -> Fetch {
        Fetch::blocks(
            S,
            range,
            blocks,
            FetchOwner::Speculative,
            DrainPolicy::default(),
        )
        .issued()
    }

    fn body(f: &Fetch) -> &BlocksBody {
        match &f.body {
            FetchBody::Blocks(b) => b,
            FetchBody::Metadata { .. } => unreachable!(),
        }
    }

    #[test]
    fn idle_owner_is_speculative_only_while_the_store_is_owed_bytes() {
        let f = spec(100..130, vec![blk(0, 100, 10), blk(1, 120, 10)]);
        assert_eq!(body(&f).idle_owner(100), FetchOwner::Speculative);
        // The last compressed share ends at 130: owed until the cursor gets there.
        assert_eq!(body(&f).idle_owner(129), FetchOwner::Speculative);
        assert_eq!(body(&f).idle_owner(130), FetchOwner::Detached);

        let mut t = table_with(1, f);
        t.mark_share_delivered(FetchId(1), 0);
        t.mark_share_delivered(FetchId(1), 1);
        assert_eq!(body(&t[&FetchId(1)]).idle_owner(100), FetchOwner::Detached);

        // A foreground GET has no compressed sink: its idle tail is always Detached.
        let fg = two_block_fetch(FetchOwner::Foreground);
        assert_eq!(body(&fg).idle_owner(100), FetchOwner::Detached);
    }

    /// A promoted speculative GET with a compressed suffix: `detach_all` used to
    /// demote it to `Detached` (so `limit_detached` cancelled the prefetched
    /// suffix) while `reassign(None)` kept it `Speculative`. Both now agree.
    #[test]
    fn detach_all_and_reassign_agree_on_a_promoted_speculative_get() {
        let (b0, b1) = (blk(0, 100, 10), blk(1, 120, 10));
        let mut a = table_with(1, spec(100..130, vec![b0, b1]));
        assert!(a.promote(FetchId(1), b0.key, 1));
        assert_eq!(a[&FetchId(1)].owner(), Some(FetchOwner::SharedUntil(110)));
        let mut b = table_with(1, a[&FetchId(1)].clone());

        a.detach_all();
        b.reassign(FetchId(1), None);
        assert_eq!(a[&FetchId(1)].owner(), Some(FetchOwner::Speculative));
        assert_eq!(b[&FetchId(1)].owner(), Some(FetchOwner::Speculative));
    }

    /// A speculative GET whose shares are all delivered only has gap/trailing
    /// bytes left: `detach_all` used to keep it `Speculative` (vacuously) where
    /// `release_shared_if_reached` made it `Detached`. Both now detach it.
    #[test]
    fn detach_all_and_release_agree_on_a_spent_speculative_get() {
        let (b0, b1) = (blk(0, 100, 10), blk(1, 120, 10));
        let mut a = table_with(1, spec(100..130, vec![b0, b1]));
        assert!(a.promote(FetchId(1), b0.key, 1));
        a.ingest(FetchId(1), &[0u8; 12], true, |k| {
            (*k == b0.key).then_some(1)
        })
        .unwrap();
        a.mark_share_delivered(FetchId(1), 0);
        a.mark_share_delivered(FetchId(1), 1);
        let mut b = table_with(1, a[&FetchId(1)].clone());

        a.detach_all();
        assert!(b.release_shared_if_reached(FetchId(1)));
        assert_eq!(a[&FetchId(1)].owner(), Some(FetchOwner::Detached));
        assert_eq!(b[&FetchId(1)].owner(), Some(FetchOwner::Detached));
    }

    /// Unpromoting a share the cursor already passed returns nothing to the
    /// store; the GET used to stay `Speculative` regardless.
    #[test]
    fn unpromote_behind_the_cursor_detaches() {
        let b0 = blk(0, 100, 10);
        let mut t = table_with(1, spec(100..130, vec![b0]));
        assert!(t.promote(FetchId(1), b0.key, 1));
        t.ingest(FetchId(1), &[0u8; 15], true, |k| {
            (*k == b0.key).then_some(1)
        })
        .unwrap();
        assert!(t.unpromote(FetchId(1), b0.key, 1));
        assert_eq!(t[&FetchId(1)].owner(), Some(FetchOwner::Detached));

        // Unpromoted ahead of the cursor, the suffix still feeds the store.
        let mut t = table_with(1, spec(100..130, vec![b0]));
        assert!(t.promote(FetchId(1), b0.key, 1));
        t.ingest(FetchId(1), &[0u8; 4], true, |k| (*k == b0.key).then_some(1))
            .unwrap();
        assert!(t.unpromote(FetchId(1), b0.key, 1));
        assert_eq!(t[&FetchId(1)].owner(), Some(FetchOwner::Speculative));
    }
}
