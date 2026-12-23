//! Moved verbatim from `lib.rs`.

use super::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Warm eviction candidates as a min-heap of `(score bucket, last touch, key)`.
pub(super) type WarmVictims = BinaryHeap<Reverse<(i8, u64, BlockKey)>>;

/// Engine-wide arena ledger: live bytes, the hard budget, and peaks. Every
/// `charge` records the peak itself, so call sites never track it by hand.
/// `peak` is engine-lifetime; `query_peak` restarts at the live level when a
/// query begins and is what `QueryStats::peak_arena_bytes` snapshots at `Done`.
#[derive(Debug, Default)]
pub(crate) struct Arena {
    used: usize,
    peak: usize,
    query_peak: usize,
    budget: usize,
}

impl Arena {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            budget,
            ..Self::default()
        }
    }

    pub(crate) fn used(&self) -> usize {
        self.used
    }

    pub(crate) fn peak(&self) -> usize {
        self.peak
    }

    pub(crate) fn query_peak(&self) -> usize {
        self.query_peak
    }

    pub(crate) fn budget(&self) -> usize {
        self.budget
    }

    pub(crate) fn set_budget(&mut self, budget: usize) {
        self.budget = budget;
    }

    /// Bytes still available under the budget.
    pub(crate) fn free(&self) -> usize {
        self.budget.saturating_sub(self.used)
    }

    pub(crate) fn charge(&mut self, bytes: usize) {
        self.used += bytes;
        self.peak = self.peak.max(self.used);
        self.query_peak = self.query_peak.max(self.used);
    }

    pub(crate) fn release(&mut self, bytes: usize) {
        debug_assert!(self.used >= bytes);
        self.used = self.used.saturating_sub(bytes);
    }

    pub(crate) fn begin_query(&mut self) {
        self.query_peak = self.used;
    }
}

/// How bytes reach a decoding block. Only the first visible block can have two
/// concurrent readers; its suffix is buffered (and charged to the arena through
/// `BlockState::allocated_bytes`) until the prefix has been decoded.
pub(crate) enum Feed {
    Single,
    /// Retry a stream whose declared codec window exceeded worker credit.
    LocalOnly,
    /// Query-local, bounded decode destination and one credited compressed suffix.
    Window(RowFeed),
    Split {
        middle: u64,
        end: u64,
        tail: Vec<u8>,
    },
}

pub(crate) struct RowFeed {
    pub(super) pending: Vec<u8>,
    /// Absolute source row below which no remaining unit reads.
    floor: u32,
    eof: bool,
    validated: bool,
}

impl RowFeed {
    pub(crate) fn new(lookahead: u32, floor: u32) -> Self {
        Self {
            pending: Vec::with_capacity(lookahead as usize),
            floor,
            eof: false,
            validated: false,
        }
    }

    /// Drain both the pending input and any already-inflated codec output, releasing
    /// skipped source rows on the way to the first outstanding dependency.
    fn advance(&mut self, decoder: &mut StreamBlockDecoder) -> Result<(), FormatError> {
        if self.validated {
            return Ok(());
        }
        let mut used = 0;
        loop {
            decoder.ack_rows(self.floor.min(decoder.watermark()));
            if decoder.window_full() {
                break;
            }
            let before = decoder.watermark();
            let n = decoder.push_partial(&self.pending[used..])?;
            used += n;
            if decoder.is_stopped() || (n == 0 && before == decoder.watermark()) {
                break;
            }
        }
        self.pending.drain(..used);
        if self.eof && self.pending.is_empty() && !decoder.window_full() {
            decoder.finish_in_place()?;
            self.validated = true;
        }
        Ok(())
    }
}

pub(crate) enum BlockState {
    Decoding {
        decoder: StreamBlockDecoder,
        allocated_bytes: usize,
        feed: Feed,
    },
    Remote {
        native_jpeg: bool,
        worker: u8,
        fetch: FetchId,
        dest: DecodedBlock,
        stop_row: u32,
    },
    External {
        dest: DecodedBlock,
        compressed: Vec<u8>,
        ready: bool,
        extra: usize,
    },
    /// Settled: no more bytes will be decoded. For a [`BlockExtent::Prefix`] block, rows
    /// at or past its length are undefined and never readable, so a later query that
    /// needs them re-fetches the block (see `admit_units`).
    Settled {
        block: DecodedBlock,
        extent: BlockExtent,
        allocated_bytes: usize,
    },
}

/// How much of a settled block was decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockExtent {
    /// Every row.
    Full,
    /// Stopped at its row horizon: only the first `n < height` rows exist.
    Prefix(u32),
}

impl BlockExtent {
    pub(super) fn of(block: &DecodedBlock) -> Self {
        if block.rows < block.height {
            Self::Prefix(block.rows)
        } else {
            Self::Full
        }
    }
}

impl BlockState {
    #[inline]
    pub(crate) fn watermark(&self) -> u32 {
        match self {
            Self::Decoding { decoder, .. } => decoder.watermark(),
            // JPEG decodes as a whole tile. Transferring it in several slabs
            // must preserve the local 0 -> height publication boundary.
            Self::Remote { dest, .. } | Self::External { dest, .. }
                if dest.spec.encoding.is_jpeg() && dest.rows < dest.height =>
            {
                0
            }
            Self::Remote { dest, .. } | Self::External { dest, .. } => dest.rows,
            Self::Settled { block, .. } => block.rows,
        }
    }

    /// Whether this block can still provide `rows` rows. A settled block stopped short
    /// of them, or a decoder that already stopped short, never can.
    pub(crate) fn row_window(&self) -> Option<(&RowFeed, &StreamBlockDecoder)> {
        match self {
            Self::Decoding {
                decoder,
                feed: Feed::Window(r),
                ..
            } => Some((r, decoder)),
            _ => None,
        }
    }

    pub(crate) fn retained_rows(&self) -> std::ops::Range<u32> {
        self.row_window()
            .map_or_else(|| 0..self.watermark(), |(_, d)| d.exportable_rows())
    }

    #[inline]
    pub(crate) fn can_reach(&self, rows: u32) -> bool {
        match self {
            Self::Decoding { decoder, .. } => decoder.stop_row() >= rows || !decoder.is_stopped(),
            Self::Remote { stop_row, .. } => rows <= *stop_row,
            Self::External { dest, .. } => rows <= dest.height,
            Self::Settled { extent, .. } => match extent {
                BlockExtent::Full => true,
                BlockExtent::Prefix(have) => *have >= rows,
            },
        }
    }

    #[inline]
    pub(crate) fn allocated_bytes(&self) -> usize {
        match self {
            Self::Decoding {
                allocated_bytes,
                feed,
                ..
            } => {
                *allocated_bytes
                    + match feed {
                        Feed::Single | Feed::LocalOnly | Feed::Window(_) => 0,
                        Feed::Split { tail, .. } => tail.capacity(),
                    }
            }
            Self::Remote { dest, .. } => dest.buf.len(),
            Self::External { dest, extra, .. } => dest.buf.len() + extra,
            Self::Settled {
                allocated_bytes, ..
            } => *allocated_bytes,
        }
    }

    #[inline]
    pub(crate) fn plane_rows_bytes(&self, plane: u16, rows: std::ops::Range<u32>) -> &[u8] {
        match self {
            Self::Decoding { decoder, .. } => decoder.plane_rows_bytes(plane, rows),
            Self::Remote { dest, .. } | Self::External { dest, .. } => {
                dest.plane_rows_bytes(plane, rows)
            }
            Self::Settled { block, .. } => block.plane_rows_bytes(plane, rows),
        }
    }

    #[inline]
    pub(crate) fn spec(&self) -> rg_format::BlockSpec {
        match self {
            Self::Decoding { decoder, .. } => decoder.spec(),
            Self::Remote { dest, .. } | Self::External { dest, .. } => dest.spec,
            Self::Settled { block, .. } => block.spec,
        }
    }

    /// Validate the end of a decoding block's stream.
    /// On error the decoder is gone, so the caller must release its arena charge.
    pub(crate) fn finish_decoding(self) -> Result<Self, FormatError> {
        // A settled block is unchanged.
        Ok(match self {
            Self::Decoding {
                decoder,
                allocated_bytes,
                feed,
            } => {
                debug_assert!(
                    !matches!(feed, Feed::Split { .. }),
                    "split tail outlived its block"
                );
                let block = decoder.finish()?;
                Self::Settled {
                    extent: BlockExtent::of(&block),
                    block,
                    allocated_bytes,
                }
            }
            complete => complete,
        })
    }
}

/// Why a cached block is (or is not) droppable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Residency {
    /// Still decoding; never droppable.
    Streaming,
    /// A native-JPEG tile whose compressed bytes all arrived (`External { ready:
    /// true }`) and that waits only on the host decoder. No fetch feeds it any
    /// more, but it is not orphaned: a supersede keeps it for the successor.
    AwaitingHost,
    /// Complete but depended on by an admitted unit.
    Pinned,
    /// Complete and unpinned, with remaining uses in the active plan.
    Live,
    /// Complete, unpinned, no remaining uses; first in line for LRU eviction.
    Warm,
}

pub(crate) struct CachedBlock {
    pub(crate) bytes_seen: u64,
    pub(crate) last_ingest: u64,
    pub(crate) state: BlockState,
    /// Identity of this block's decoder: strictly increases across decoders, so a fetch
    /// share stamped with an older value can never feed the current one.
    pub(crate) generation: u32,
    /// Monotonic tick for warm LRU eviction when the block has no remaining
    /// uses and no pins (see [`Liveness`]).
    pub(crate) last_touch: u64,
}

impl CachedBlock {
    /// `remaining_uses` and `pins` come from the active query's [`Liveness`] ledger.
    pub(crate) fn residency(&self, remaining_uses: u32, pins: u32) -> Residency {
        if matches!(self.state, BlockState::External { ready: true, .. }) {
            Residency::AwaitingHost
        } else if !matches!(self.state, BlockState::Settled { .. }) {
            Residency::Streaming
        } else if pins > 0 {
            Residency::Pinned
        } else if remaining_uses > 0 {
            Residency::Live
        } else {
            Residency::Warm
        }
    }
}

impl Engine {
    /// Remaining planned uses of `key` in the active query.
    pub(crate) fn remaining_uses(&self, key: &BlockKey) -> u32 {
        self.query
            .as_ref()
            .and_then(|q| q.phase.run())
            .map_or(0, |run| run.units.liveness().remaining(key))
    }

    /// Admitted, not yet executed units of the active query depending on `key`.
    pub(crate) fn pins(&self, key: &BlockKey) -> u32 {
        self.query
            .as_ref()
            .and_then(|q| q.phase.run())
            .map_or(0, |run| run.units.liveness().pins(key))
    }

    /// Residency of a cached block under the active query's liveness.
    pub(crate) fn residency(&self, key: &BlockKey) -> Option<Residency> {
        Some(
            self.blocks
                .get(key)?
                .residency(self.remaining_uses(key), self.pins(key)),
        )
    }

    /// Remove `key` and release its arena charge if its residency satisfies `pred`.
    pub(crate) fn drop_if(
        &mut self,
        key: &BlockKey,
        pred: impl FnOnce(Residency) -> bool,
    ) -> Option<CachedBlock> {
        if !pred(self.residency(key)?) {
            return None;
        }
        let cb = self.blocks.remove(key)?;
        if matches!(cb.state, BlockState::External { .. }) {
            self.pending_actions.retain(|a| !matches!(a,Action::ExternalDecode {key:k,generation,..} if k==key && *generation==cb.generation));
        }
        self.arena.release(cb.state.allocated_bytes());
        Some(cb)
    }

    pub(crate) fn assert_arena_accounting(&self) {
        debug_assert_eq!(
            self.arena.used(),
            self.blocks
                .values()
                .map(|b| b.state.allocated_bytes())
                .sum::<usize>()
                + self.unreleased_frags.values().sum::<usize>()
                + self.pool_bytes
                + self.readout_cache.bytes
                + self.query.as_ref().map_or(0, ActiveQuery::charged),
        );
    }

    /// Maximum bytes that the host can presently deliver. A successful read reserves
    /// only the undecoded suffix in the ring's prepaid lookahead. All other unread
    /// response bytes stay outside engine memory.
    pub fn read_credit(&self, id: FetchId, limit: usize) -> usize {
        let Some(fetch) = self.fetches.get(&id) else {
            return limit;
        };
        let mut credit = limit;
        for share in fetch.pending_shares() {
            let Some((ring, decoder)) = self
                .blocks
                .get(&share.block.key)
                .and_then(|cb| cb.state.row_window())
            else {
                continue;
            };
            let capacity = ring.pending.capacity();
            if decoder.window_full() && fetch.range.end - fetch.range.start > capacity as u64 {
                return 0;
            }
            credit = credit.min(capacity - ring.pending.len());
        }
        credit
    }

    pub(crate) fn release_ring_rows(&mut self, key: BlockKey) -> Result<(), FormatError> {
        let Some(cb) = self.blocks.get_mut(&key) else {
            return Ok(());
        };
        let BlockState::Decoding {
            decoder,
            feed: Feed::Window(ring),
            ..
        } = &mut cb.state
        else {
            return Ok(());
        };
        ring.floor = self
            .query
            .as_ref()
            .and_then(|q| q.phase.run())
            .and_then(|run| run.units.liveness().row_floor(&key))
            .unwrap_or(u32::MAX);
        let before = decoder.watermark();
        ring.advance(decoder)?;
        if ring.floor == u32::MAX && ring.validated {
            self.drop_if(&key, |_| true);
        } else if before != decoder.watermark() {
            self.notify_watermark_advanced(key);
        }
        Ok(())
    }

    /// Demux one chunk of a coalesced GET into each overlapping block decoder.
    /// Gap bytes are discarded in O(1).
    pub(crate) fn ingest_blocks(&mut self, id: FetchId, chunk: &[u8]) -> Result<(), ExecError> {
        let background = self.fetches.get(&id).is_some_and(Fetch::is_background);
        let blocks = &self.blocks;
        let ingest = self
            .fetches
            .ingest_at_generation(
                id,
                chunk,
                self.query.is_some(),
                self.decoder_generation,
                |key| blocks.get(key).map(|cb| cb.generation),
            )
            .map_err(|e| ExecError::RangeContract(id, e.0))?;
        if let Some(q) = self.query.as_mut() {
            q.stats.bytes_ingested_blocks += ingest.block_bytes;
        }

        let mut advanced_keys = Vec::new();
        self.demuxing = Some((id, false));
        for slice in ingest.slices {
            if self.append_compressed(id, &slice, chunk) {
                if slice.finishes_share {
                    self.fetches.mark_share_delivered(id, slice.share);
                }
                continue;
            }
            let advanced = match self.ingest_block_slice(
                slice.key,
                slice.offset,
                &chunk[slice.range.clone()],
                slice.completes_block,
            ) {
                Ok(advanced) => advanced,
                Err(err) => {
                    self.demuxing = None;
                    if !background && let Some(q) = self.query.as_mut() {
                        q.fail(ExecError::FetchFailed(id, err.to_string()));
                    }
                    self.discard_fetch(id, true);
                    return Err(ExecError::Format(err));
                }
            };
            if slice.finishes_share {
                self.fetches.mark_share_delivered(id, slice.share);
            }
            if advanced {
                advanced_keys.push(slice.key);
            }
        }
        if let Some((_, true)) = self.demuxing.take()
            && self.settle_stopped_fetch(id)
        {
            self.limit_detached();
        }

        for key in advanced_keys {
            self.notify_watermark_advanced(key);
        }
        // Once the last shared block has arrived, the rest of its coalesced GET is
        // speculative. Apply the same drain limits as at a query boundary.
        if self.fetches.release_shared_if_reached(id) {
            self.reconcile_ranges();
        }
        Ok(())
    }

    pub(crate) fn decode_block_chunk(
        &mut self,
        key: BlockKey,
        data: &[u8],
        completes_now: bool,
    ) -> Result<bool, FormatError> {
        let mut wm_advanced = false;
        let mut stopped = false;
        let mut generation = 0;
        if let Some(cb) = self.blocks.get_mut(&key) {
            cb.bytes_seen += data.len() as u64;
            self.tick += 1;
            cb.last_ingest = self.tick;
            generation = cb.generation;
            if let BlockState::External {
                compressed,
                dest,
                ready,
                ..
            } = &mut cb.state
            {
                compressed.extend_from_slice(data);
                if completes_now {
                    *ready = true;
                    let tables = self
                        .sources
                        .index(key.source)
                        .and_then(|i| i.jpeg_tables(key.ifd));
                    let bytes =
                        rg_format::splice_jpeg_tables(tables, compressed, dest.spec.interpretation)
                            .into_owned();
                    self.pending_actions.push_back(Action::ExternalDecode {
                        epoch: self.epoch,
                        key,
                        generation,
                        spec: dest.spec,
                        bytes,
                    });
                }
                return Ok(false);
            }
            let prev_wm = cb.state.watermark();
            if let BlockState::Decoding {
                decoder,
                feed: Feed::Window(ring),
                ..
            } = &mut cb.state
            {
                if data.len() > ring.pending.capacity() - ring.pending.len() {
                    return Err(FormatError::InvalidWindow);
                }
                ring.pending.extend_from_slice(data);
                ring.eof |= completes_now;
                ring.advance(decoder)?;
                let advanced = decoder.watermark() != prev_wm;
                if ring.validated && ring.floor == u32::MAX {
                    self.drop_if(&key, |_| true);
                }
                return Ok(advanced);
            }
            if let BlockState::Decoding { decoder, .. } = &mut cb.state {
                wm_advanced = decoder.push_bytes(data)? > prev_wm;
                stopped = decoder.is_stopped();
            }
        }
        // A decoder at its row horizon will never read another byte: a buffered split
        // tail is no longer needed.
        if stopped && self.is_split_block(key) {
            self.clear_split_block();
        }
        // Finishing consumes the decoder, so take the entry out of the map. A stopped
        // decoder settles now (freeing its codec state) and its ranges drop the rest.
        if (completes_now || stopped)
            && let Some(mut cb) = self.blocks.remove(&key)
        {
            let allocated_bytes = cb.state.allocated_bytes();
            cb.state = cb.state.finish_decoding().inspect_err(|_| {
                self.arena.release(allocated_bytes);
            })?;
            if let BlockState::Settled { block, extent, .. } = &cb.state {
                if block.spec.encoding.is_jpeg()
                    && let Some(q) = self.query.as_mut()
                {
                    q.stats.decode_paths.zune_jpeg += 1;
                }
                self.record_block_extent(key, block, *extent);
            }
            self.blocks.insert(key, cb);
            if stopped {
                self.retire_stopped_block(key, generation);
            }
        }
        Ok(wm_advanced || completes_now)
    }

    pub(super) fn record_block_extent(
        &mut self,
        key: BlockKey,
        block: &DecodedBlock,
        extent: BlockExtent,
    ) {
        if let Some(q) = self.query.as_mut()
            && q.plan().is_some_and(|p| p.blocks.contains_key(&key))
        {
            let es = &mut q.stats.early_stop;
            es.rows_decoded += u64::from(block.rows);
            if let BlockExtent::Prefix(rows) = extent {
                es.early_stop_blocks += 1;
                es.rows_saved += u64::from(block.height - rows);
            }
        }
    }
    /// The decoder `(key, generation)` reached its row horizon: drop the rest of its bytes
    /// from every range carrying it, and cancel each range none of whose blocks still
    /// needs a byte. A coalesced range with any block still short of its horizon keeps
    /// streaming (the stopped block's slices are skipped in O(1)).
    pub(crate) fn retire_stopped_block(&mut self, key: BlockKey, generation: u32) {
        // An unissued range (e.g. a first-paint suffix) never requests a stopped block.
        for span in &mut self.planned_ranges {
            span.blocks.retain(|b| b.key != key);
            if let (Some(start), Some(end)) = (
                span.blocks.iter().map(|b| b.offset).min(),
                span.blocks
                    .iter()
                    .map(|b| b.offset + u64::from(b.len))
                    .max(),
            ) {
                span.start = span.start.max(start);
                span.end = span.end.min(end);
            }
        }
        self.planned_ranges.retain(|s| !s.blocks.is_empty());

        let mut detached = false;
        for id in self.fetches.abandon(key, generation) {
            match &mut self.demuxing {
                Some((demuxing, stopped)) if *demuxing == id => *stopped = true,
                _ => detached |= self.settle_stopped_fetch(id),
            }
        }
        if detached {
            self.limit_detached();
        }
    }

    /// A block of `id` stopped: cancel the GET when no block on it needs another byte,
    /// else narrow it to the wanted ones. Returns whether it detached. The cursor covers
    /// a whole chunk before its slices are decoded, so `ingest_blocks` settles the GET it
    /// is demuxing only after the last slice.
    fn settle_stopped_fetch(&mut self, id: FetchId) -> bool {
        let Some(fetch) = self.fetches.get(&id) else {
            return false;
        };
        let (cursor, end) = (fetch.cursor, fetch.range.end);
        if cursor >= end {
            return false;
        }
        let background = fetch.is_background();
        if fetch.pending_shares().next().is_none() {
            if !background && let Some(q) = self.query.as_mut() {
                q.stats.early_stop.fetches_cancelled += 1;
                q.stats.early_stop.bytes_cancelled += end - cursor;
            }
            self.discard_fetch(id, true);
            return false;
        }
        // The rest only serves blocks of an earlier query: stop counting it as
        // this query's work, and let the drain policy decide whether it may finish.
        !background && self.has_run() && self.reassign_fetch(id) == OwnerChange::Detached
    }

    fn has_run(&self) -> bool {
        self.query.as_ref().is_some_and(|q| q.phase.run().is_some())
    }

    /// Narrow (or release) fetch `id` to the blocks the active query still wants.
    pub(crate) fn reassign_fetch(&mut self, id: FetchId) -> OwnerChange {
        let run = self.query.as_ref().and_then(|q| q.phase.run());
        let live_end = self
            .fetches
            .get(&id)
            .and_then(|f| f.live_end(|key| share_is_live(run, key)));
        if self.decode_pool.is_active(id) {
            self.fetches.reassign_remote(id, live_end)
        } else {
            self.fetches.reassign(id, live_end)
        }
    }

    /// Replace a cached block settled short of the active plan's row horizon. No unit of
    /// the active query holds it. Every range that still carries the key is detached from
    /// it first, so stale bytes can never feed the fresh decoder, which starts again from
    /// the block's first byte.
    pub(crate) fn drop_partial_block(&mut self, key: BlockKey) {
        if let Some(cb) = self.blocks.get(&key) {
            self.retire_stopped_block(key, cb.generation);
        }
        debug_assert_eq!(
            self.pins(&key),
            0,
            "a pinned block always reaches its horizon"
        );
        if let Some(removed) = self.drop_if(&key, |_| true) {
            if let BlockState::Settled { block, .. } = removed.state {
                self.recycle_block_buf(block.buf, 0);
            }
            if let Some(q) = self.query.as_mut() {
                q.stats.early_stop.partial_refetches += 1;
            }
        }
        self.assert_arena_accounting();
    }

    /// Keep an evicted block's buffer in the reuse pool when the arena has room for it
    /// beyond `reserve` bytes.
    pub(super) fn recycle_block_buf(&mut self, mut buf: Vec<u8>, reserve: usize) {
        let cap = buf.capacity();
        if cap > 0
            && self.block_buf_pool.len() < 4
            && cap <= self.arena.free().saturating_sub(reserve)
        {
            buf.clear();
            self.pool_bytes += cap;
            self.arena.charge(cap);
            self.block_buf_pool.push(buf);
        }
    }

    pub(crate) fn take_block_buf(&mut self, size: usize) -> Vec<u8> {
        if let Some(pos) = self
            .block_buf_pool
            .iter()
            .position(|b| b.capacity() == size)
        {
            let mut buf = self.block_buf_pool.swap_remove(pos);
            let cap = buf.capacity();
            self.pool_bytes = self.pool_bytes.saturating_sub(cap);
            self.arena.release(cap);
            buf.resize(size, 0);
            buf
        } else {
            vec![0u8; size]
        }
    }

    pub(crate) fn take_frag_buf(&mut self, size: usize) -> Vec<u8> {
        if let Some(pos) = self.frag_buf_pool.iter().position(|b| b.capacity() == size) {
            let mut buf = self.frag_buf_pool.swap_remove(pos);
            let cap = buf.capacity();
            self.pool_bytes = self.pool_bytes.saturating_sub(cap);
            self.arena.release(cap);
            buf.resize(size, 0);
            buf
        } else {
            vec![0u8; size]
        }
    }

    pub(crate) fn take_strip_buf_from(
        pool: &mut Vec<Vec<u32>>,
        pool_bytes: &mut usize,
        arena: &mut Arena,
        byte_len: usize,
    ) -> StripData {
        let words = byte_len.div_ceil(4);
        if let Some(pos) = pool.iter().position(|b| b.len() == words) {
            let mut buf = pool.swap_remove(pos);
            let cap = buf.capacity() * size_of::<u32>();
            *pool_bytes = pool_bytes.saturating_sub(cap);
            arena.release(cap);
            if !byte_len.is_multiple_of(4)
                && let Some(last) = buf.last_mut()
            {
                *last = 0;
            }
            StripData::from_words(buf, byte_len)
        } else {
            StripData::new(byte_len)
        }
    }

    pub(crate) fn take_strip_buf(&mut self, byte_len: usize) -> StripData {
        Self::take_strip_buf_from(
            &mut self.strip_buf_pool,
            &mut self.pool_bytes,
            &mut self.arena,
            byte_len,
        )
    }

    pub(crate) fn trim_pools_for(&mut self, needed: usize) {
        while self.arena.used() > self.arena.budget().saturating_sub(needed)
            || needed > self.arena.budget()
        {
            if let Some(buf) = self.block_buf_pool.pop() {
                let cap = buf.capacity();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena.release(cap);
            } else if let Some(buf) = self.frag_buf_pool.pop() {
                let cap = buf.capacity();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena.release(cap);
            } else if let Some(buf) = self.strip_buf_pool.pop() {
                let cap = buf.capacity() * size_of::<u32>();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena.release(cap);
            } else {
                break;
            }
        }
    }

    /// Stop reading bytes no remaining unit needs. Unissued ranges drop them.
    /// A GET is released to the speculative drain policy at the end of its
    /// last live block, exactly like a superseded query's range.
    pub(crate) fn release_dead_blocks(&mut self, dead: &BTreeSet<BlockKey>) {
        if dead.is_empty() {
            return;
        }
        let mut forget = Vec::new();
        for span in &mut self.planned_ranges {
            span.blocks.retain(|b| {
                let live = !dead.contains(&b.key);
                if !live {
                    forget.push(b.key);
                }
                live
            });
            // Shrink only. A first-paint split shares one block descriptor
            // between its prefix and suffix GETs.
            if let Some(start) = span.blocks.iter().map(|b| b.offset).min() {
                span.start = span.start.max(start);
                span.end = span.end.min(
                    span.blocks
                        .iter()
                        .map(|b| b.offset + u64::from(b.len))
                        .max()
                        .unwrap(),
                );
            }
        }
        self.planned_ranges.retain(|s| !s.blocks.is_empty());
        for key in forget {
            self.forget_block(key);
        }
        let mut changed = false;
        let mut unissued = Vec::new();
        let touched: Vec<FetchId> = self
            .fetches
            .iter()
            .filter(|(_, f)| {
                !f.is_background() && f.pending_shares().any(|s| dead.contains(&s.block.key))
            })
            .map(|(&id, _)| id)
            .collect();
        for id in touched {
            if self.reassign_fetch(id) == OwnerChange::Detached {
                changed = true;
                if !self.fetches[&id].phase.is_issued() {
                    unissued.push(id);
                }
            }
        }
        // A GET still queued for the host has no network progress to keep.
        for id in unissued {
            self.discard_fetch(id, false);
        }
        if changed {
            self.limit_detached();
        }
        if !self.cfg.retain_warm {
            for key in dead {
                self.drop_if(key, |r| matches!(r, Residency::Live | Residency::Warm));
            }
        }
    }

    /// Every warm block outside `protected`, ranked for eviction: lowest score
    /// bucket first, then least recently touched, then key. Keys are unique,
    /// so popping yields exactly the sequence of repeated minimum scans.
    ///
    /// Evicting a ranked block changes neither the score nor the residency
    /// of the others (both depend only on the forecast, the compressed store
    /// and the active query's liveness), so one ranking serves a whole
    /// reclaim. Building the heap is linear, and each victim costs one pop.
    pub(super) fn warm_victims(&self, protected: &BTreeSet<BlockKey>) -> WarmVictims {
        self.blocks
            .iter()
            .filter(|(k, cb)| {
                cb.residency(self.remaining_uses(k), self.pins(k)) == Residency::Warm
                    && !protected.contains(k)
            })
            .map(|(key, cb)| {
                Reverse((
                    self.score_bucket(key, cb.state.allocated_bytes(), true),
                    cb.last_touch,
                    *key,
                ))
            })
            .collect::<Vec<_>>()
            .into()
    }

    pub(super) fn evictable_block(&self, key: &BlockKey) -> bool {
        match self.residency(key) {
            Some(Residency::Warm) => true,
            // Composite admission assumes a block survives from first to last use.
            Some(Residency::Live) => !self.query.as_ref().and_then(|q| q.plan()).is_some_and(|p| {
                !p.accumulators.is_empty()
                    && p.blocks
                        .get(key)
                        .is_some_and(|b| self.remaining_uses(key) < b.total_uses)
            }),
            _ => false,
        }
    }

    /// Bytes evict_for can release with no protected keys during a budget resize.
    pub(super) fn reclaimable_bytes(&self) -> usize {
        let draining = self.draining_blocks();
        self.blocks
            .iter()
            .filter(|(k, _)| draining.contains(k) || self.evictable_block(k))
            .fold(
                self.pool_bytes.saturating_add(self.readout_cache.bytes),
                |bytes, (_, cb)| bytes.saturating_add(cb.state.allocated_bytes()),
            )
    }

    pub(crate) fn evict_for(
        &mut self,
        needed: usize,
        current_order_idx: usize,
        protected: &BTreeSet<BlockKey>,
    ) -> bool {
        #[cfg(test)]
        if self.reference_scans {
            return self.evict_for_reference(needed, current_order_idx, protected);
        }
        // First reclaim any idle pooled buffers before evicting live cached blocks.
        self.trim_pools_for(needed);
        let reclaim = self
            .arena
            .used()
            .saturating_sub(self.arena.budget().saturating_sub(needed));
        self.readout_cache.trim(
            &mut self.arena,
            self.readout_cache.bytes.saturating_sub(reclaim),
        );
        // Warm victims are ranked once and reused for as long as nothing but
        // the evictions themselves changes the engine.
        let mut warm: Option<WarmVictims> = None;
        while self.arena.used() > self.arena.budget().saturating_sub(needed)
            || needed > self.arena.budget()
        {
            // Reclaim the single speculative reservation before useful cached blocks.
            if let Some(id) = self.fetches.draining() {
                self.discard_fetch(id, true);
                // Tearing down a fetch can drop blocks and compressed entries.
                warm = None;
                continue;
            }
            // Restrict eviction strictly to Complete blocks (never evict a live Decoding stream!).
            let victim = warm
                .get_or_insert_with(|| self.warm_victims(protected))
                .pop()
                .map(|Reverse((_, _, key))| key)
                .or_else(|| {
                    let plan = self.query.as_ref().and_then(|q| q.plan());
                    self.blocks
                        .iter()
                        .filter(|(k, _)| !protected.contains(k) && self.evictable_block(k))
                        .max_by_key(|(k, _)| {
                            (
                                plan.map_or(usize::MAX, |p| {
                                    p.next_use_after(**k, current_order_idx)
                                }),
                                **k,
                            )
                        })
                        .map(|(k, _)| *k)
                });
            let Some(v) = victim else {
                return false;
            };
            if let Some(removed) = self.drop_if(&v, |_| true) {
                if let BlockState::Settled { block, .. } = removed.state {
                    self.recycle_block_buf(block.buf, needed);
                }
                if let Some(q) = self.query.as_mut() {
                    q.stats.blocks_evicted += 1;
                }
            }
        }
        true
    }

    /// Reclaim only disposable memory (idle pooled buffers, readout cache, and
    /// `Residency::Warm` blocks with no remaining uses) until
    /// `arena.used() + headroom <= limit`. Never mutates if the target is
    /// unreachable, and never evicts `Residency::Live` blocks.
    pub(crate) fn reclaim_warm_for(&mut self, limit: usize, headroom: usize) -> bool {
        #[cfg(test)]
        if self.reference_scans {
            return self.reclaim_warm_for_reference(limit, headroom);
        }
        if headroom > limit {
            return false;
        }
        let target = limit - headroom;
        if self.arena.used() <= target {
            return true;
        }
        let warm_bytes: usize = self
            .blocks
            .iter()
            .filter(|(k, _)| self.residency(k) == Some(Residency::Warm))
            .map(|(_, cb)| cb.state.allocated_bytes())
            .sum();
        let reclaimable = self
            .pool_bytes
            .saturating_add(self.readout_cache.bytes)
            .saturating_add(warm_bytes);
        if self.arena.used().saturating_sub(target) > reclaimable {
            return false;
        }
        while self.arena.used() > target {
            if let Some(buf) = self.block_buf_pool.pop() {
                let cap = buf.capacity();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena.release(cap);
            } else if let Some(buf) = self.frag_buf_pool.pop() {
                let cap = buf.capacity();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena.release(cap);
            } else if let Some(buf) = self.strip_buf_pool.pop() {
                let cap = buf.capacity() * size_of::<u32>();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena.release(cap);
            } else {
                break;
            }
        }
        if self.arena.used() > target {
            let excess = self.arena.used() - target;
            self.readout_cache.trim(
                &mut self.arena,
                self.readout_cache.bytes.saturating_sub(excess),
            );
        }
        if self.arena.used() <= target {
            return true;
        }
        let mut warm = self.warm_victims(&BTreeSet::new());
        while self.arena.used() > target {
            let Some(Reverse((_, _, victim))) = warm.pop() else {
                break;
            };
            if self.drop_if(&victim, |_| true).is_some()
                && let Some(q) = self.query.as_mut()
            {
                q.stats.blocks_evicted += 1;
            }
        }
        self.arena.used() <= target
    }
}

/// Whether the active run still wants the bytes of `key`: it is planned and not every
/// consumer was cancelled. The single liveness predicate for fetch ownership.
pub(crate) fn share_is_live(run: Option<&RunState>, key: &BlockKey) -> bool {
    run.is_some_and(|run| run.plan.blocks.contains_key(key) && !run.units.liveness().cancelled(key))
}

/// Decoded block store keyed by block.
pub(crate) type BlockStore = BTreeMap<BlockKey, CachedBlock>;

/// Read access to decoded block rows, shared by the evaluator (`eval.rs`) and
/// point inspection (`inspect.rs`). Keys must be resident.
pub(crate) trait BlockRows {
    /// Rows decoded so far, or `None` when the block is not cached.
    fn retained_rows(&self, key: &BlockKey) -> Option<std::ops::Range<u32>>;
    fn spec(&self, key: &BlockKey) -> rg_format::BlockSpec;
    fn plane_rows_bytes(&self, key: &BlockKey, plane: u16, rows: std::ops::Range<u32>) -> &[u8];
    fn plane_rows(
        &self,
        key: &BlockKey,
        rows: std::ops::Range<u32>,
        plane: u16,
        spec: rg_format::BlockSpec,
    ) -> rg_kernel::load::BandSamples<'_> {
        use rg_format::SampleLayout;
        use rg_kernel::load::BandSamples;
        let (stride, offset) = match spec.layout {
            SampleLayout::Interleaved { spp } => (spp, plane),
            SampleLayout::PlaneSequential { .. } => (1, 0),
        };
        BandSamples {
            bytes: self.plane_rows_bytes(key, plane, rows),
            stride,
            plane: offset,
        }
    }
}

impl BlockRows for BlockStore {
    fn retained_rows(&self, key: &BlockKey) -> Option<std::ops::Range<u32>> {
        self.get(key).map(|cb| cb.state.retained_rows())
    }
    fn spec(&self, key: &BlockKey) -> rg_format::BlockSpec {
        self[key].state.spec()
    }
    fn plane_rows_bytes(&self, key: &BlockKey, plane: u16, rows: std::ops::Range<u32>) -> &[u8] {
        self[key].state.plane_rows_bytes(plane, rows)
    }
}

impl BlockRows for Engine {
    fn retained_rows(&self, key: &BlockKey) -> Option<std::ops::Range<u32>> {
        self.blocks.retained_rows(key)
    }
    fn spec(&self, key: &BlockKey) -> rg_format::BlockSpec {
        self.blocks.spec(key)
    }
    fn plane_rows_bytes(&self, key: &BlockKey, plane: u16, rows: std::ops::Range<u32>) -> &[u8] {
        self.blocks.plane_rows_bytes(key, plane, rows)
    }
}

impl Engine {
    /// Release an emitted fragment buffer after the host has uploaded/consumed it.
    pub fn release(&mut self, token: FragToken) {
        if let Some(bytes) = self.unreleased_frags.remove(&token) {
            self.arena.release(bytes);
        }
    }

    /// Release an emitted fragment AND recycle its backing `Vec<u8>` into the engine's fragment pool
    /// (zero-alloc reuse on subsequent units).
    pub fn release_with_buf(&mut self, token: FragToken, mut buf: Vec<u8>) {
        self.release(token);
        let cap = buf.capacity();
        if cap > 0 && self.frag_buf_pool.len() < 8 && cap <= self.arena.free() {
            buf.clear();
            self.pool_bytes += cap;
            self.arena.charge(cap);
            self.frag_buf_pool.push(buf);
        }
    }

    /// Release an emitted native strip AND recycle its aligned `Vec<u32>` into the strip pool.
    pub fn release_with_strip(&mut self, token: FragToken, data: StripData) {
        self.release(token);
        self.recycle_strip(data);
    }
    pub(crate) fn recycle_strip(&mut self, data: StripData) {
        let words = data.into_words();
        let cap = words.capacity() * size_of::<u32>();
        if cap > 0 && self.strip_buf_pool.len() < 8 && cap <= self.arena.free() {
            self.pool_bytes += cap;
            self.arena.charge(cap);
            self.strip_buf_pool.push(words);
        }
    }
}

#[cfg(test)]
mod strip_pool_tests {
    use super::*;

    #[test]
    fn strip_buf_pool_reuses_buffers_and_trims_under_arena_pressure() {
        let mut engine = Engine::new(Config {
            arena_bytes: 16 * 1024,
            ..Default::default()
        });
        let strip_bytes = 4096;
        let mut first = engine.take_strip_buf(strip_bytes);
        let ptr = first.as_ptr();
        first.bytes_mut().fill(0xAB);

        let tok1 = FragToken(1);
        engine.unreleased_frags.insert(tok1, strip_bytes);
        engine.arena.charge(strip_bytes);
        engine.release_with_strip(tok1, first);
        assert_eq!(engine.strip_buf_pool.len(), 1);
        assert_eq!(engine.pool_bytes, strip_bytes);
        assert_eq!(engine.arena.used(), strip_bytes);

        // Reuse returns the exact same backing allocation and clears tail padding
        // when byte_len is not a multiple of 4.
        let reused = engine.take_strip_buf(strip_bytes - 1);
        assert_eq!(reused.as_ptr(), ptr);
        assert_eq!(reused.len(), strip_bytes - 1);
        assert_eq!(engine.pool_bytes, 0);
        assert_eq!(engine.arena.used(), 0);

        // Re-pool and verify arena pressure trims the strip pool cleanly.
        let tok2 = FragToken(2);
        engine.unreleased_frags.insert(tok2, strip_bytes);
        engine.arena.charge(strip_bytes);
        engine.release_with_strip(tok2, reused);
        assert_eq!(engine.strip_buf_pool.len(), 1);
        assert_eq!(engine.arena.used(), strip_bytes);

        engine.trim_pools_for(engine.arena.budget());
        assert!(engine.strip_buf_pool.is_empty());
        assert_eq!(engine.pool_bytes, 0);
        assert_eq!(engine.arena.used(), 0);
    }
}

pub(super) fn filled_block(
    spec: rg_format::BlockSpec,
    mut buf: Vec<u8>,
    value: f64,
) -> Result<DecodedBlock, FormatError> {
    use rg_core::{ByteOrder, SampleType};
    let bits = match spec.sample_type {
        SampleType::Uint8 => u64::from(value as u8),
        SampleType::Int8 => u64::from(value as i8 as u8),
        SampleType::Uint16 => u64::from(value as u16),
        SampleType::Int16 => u64::from(value as i16 as u16),
        SampleType::Uint32 => u64::from(value as u32),
        SampleType::Int32 => u64::from(value as i32 as u32),
        SampleType::Float32 => u64::from((value as f32).to_bits()),
        SampleType::Float64 => value.to_bits(),
        _ => return Err(FormatError::FailedBlock),
    };
    let n = spec.bytes_per_sample();
    let mut sample = bits.to_le_bytes();
    if spec.byte_order == ByteOrder::Big {
        sample[..n].reverse();
    }
    buf.resize(spec.total_decoded_bytes()?, 0);
    for dest in buf.chunks_exact_mut(n) {
        dest.copy_from_slice(&sample[..n]);
    }
    Ok(DecodedBlock {
        spec,
        buf,
        stride: spec.row_stride_bytes()?,
        height: spec.height,
        rows: spec.height,
    })
}
