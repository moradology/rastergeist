//! Moved verbatim from `lib.rs`.

use super::*;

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
    Split {
        middle: u64,
        end: u64,
        tail: Vec<u8>,
    },
}

pub(crate) enum BlockState {
    Decoding {
        decoder: StreamBlockDecoder,
        allocated_bytes: usize,
        feed: Feed,
    },
    /// Settled: no more bytes will be decoded. `block.rows < block.height` for a block
    /// stopped at its row horizon. Rows at or past `block.rows` are undefined and never
    /// readable, so a later query that needs them re-fetches the block (see `admit_units`).
    Complete {
        block: DecodedBlock,
        allocated_bytes: usize,
    },
}

impl BlockState {
    #[inline]
    pub(crate) fn watermark(&self) -> u32 {
        match self {
            Self::Decoding { decoder, .. } => decoder.watermark(),
            Self::Complete { block, .. } => block.rows,
        }
    }

    /// Whether this block can still provide `rows` rows. A settled block stopped short
    /// of them, or a decoder that already stopped short, never can.
    #[inline]
    pub(crate) fn can_reach(&self, rows: u32) -> bool {
        match self {
            Self::Decoding { decoder, .. } => decoder.stop_row() >= rows || !decoder.is_stopped(),
            Self::Complete { block, .. } => block.rows >= rows,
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
                        Feed::Single => 0,
                        Feed::Split { tail, .. } => tail.capacity(),
                    }
            }
            Self::Complete {
                allocated_bytes, ..
            } => *allocated_bytes,
        }
    }

    #[inline]
    pub(crate) fn rows_bytes(&self, rows: std::ops::Range<u32>) -> &[u8] {
        match self {
            Self::Decoding { decoder, .. } => decoder.rows_bytes(rows),
            Self::Complete { block, .. } => block.rows_bytes(rows),
        }
    }

    #[inline]
    pub(crate) fn spec(&self) -> rg_format::BlockSpec {
        match self {
            Self::Decoding { decoder, .. } => decoder.spec(),
            Self::Complete { block, .. } => block.spec,
        }
    }

    /// Validate the end of a decoding block's stream; a complete block is unchanged.
    /// On error the decoder is gone, so the caller must release its arena charge.
    pub(crate) fn finish_decoding(self) -> Result<Self, FormatError> {
        Ok(match self {
            Self::Decoding {
                decoder,
                allocated_bytes,
                feed,
            } => {
                debug_assert!(
                    matches!(feed, Feed::Single),
                    "split tail outlived its block"
                );
                Self::Complete {
                    block: decoder.finish()?,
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
    /// Dynamic pins: number of admitted (not yet executed) units depending on this block.
    pub(crate) pins: u32,
    /// Monotonic tick for warm LRU eviction when the block has no remaining
    /// uses (see [`Liveness`]) and `pins == 0`.
    pub(crate) last_touch: u64,
}

impl CachedBlock {
    /// `remaining_uses` comes from the active query's [`Liveness`] ledger.
    pub(crate) fn residency(&self, remaining_uses: u32) -> Residency {
        if matches!(self.state, BlockState::Decoding { .. }) {
            Residency::Streaming
        } else if self.pins > 0 {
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

    /// Residency of a cached block under the active query's liveness.
    pub(crate) fn residency(&self, key: &BlockKey) -> Option<Residency> {
        Some(self.blocks.get(key)?.residency(self.remaining_uses(key)))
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
                + self.pool_bytes,
        );
    }

    /// Demux one chunk of a coalesced GET into each overlapping block decoder.
    /// Gap bytes are discarded in O(1).
    pub(crate) fn ingest_blocks(&mut self, id: FetchId, chunk: &[u8]) -> Result<(), ExecError> {
        let ingest = self
            .fetches
            .ingest(id, chunk, self.query.is_some())
            .map_err(|e| ExecError::RangeContract(id, e.0))?;
        let background = self.fetches.get(&id).is_some_and(Fetch::is_background);
        if let Some(q) = self.query.as_mut() {
            q.stats.bytes_ingested_blocks += ingest.block_bytes;
        }

        let mut advanced_keys = Vec::new();
        for slice in ingest.slices {
            let advanced = match self.ingest_block_slice(
                slice.key,
                slice.offset,
                &chunk[slice.range.clone()],
                slice.completes_block,
            ) {
                Ok(advanced) => advanced,
                Err(err) => {
                    if !background && let Some(q) = self.query.as_mut() {
                        q.fail(ExecError::FetchFailed(id, err.to_string()));
                    }
                    // Settle blocks that stopped earlier in this chunk first, so their
                    // keys never linger to detach a later decoder of the same block.
                    self.retire_stopped_blocks();
                    self.discard_fetch(id, true);
                    return Err(ExecError::Format(err));
                }
            };
            if slice.finishes_share {
                self.fetches.mark_share_done(id, slice.share);
            }
            if advanced {
                advanced_keys.push(slice.key);
            }
        }

        for key in advanced_keys {
            self.notify_watermark_advanced(key);
        }
        self.retire_stopped_blocks();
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
        if let Some(cb) = self.blocks.get_mut(&key) {
            cb.bytes_seen += data.len() as u64;
            self.tick += 1;
            cb.last_ingest = self.tick;
            let prev_wm = cb.state.watermark();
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
            if let BlockState::Complete { block, .. } = &cb.state
                && let Some(q) = self.query.as_mut()
                && q.plan().is_some_and(|p| p.blocks.contains_key(&key))
            {
                let es = &mut q.stats.early_stop;
                es.rows_decoded += u64::from(block.rows);
                if block.rows < block.height {
                    es.early_stop_blocks += 1;
                    es.rows_saved += u64::from(block.height - block.rows);
                }
            }
            self.blocks.insert(key, cb);
            if stopped {
                self.stopped_blocks.push(key);
            }
        }
        Ok(wm_advanced || completes_now)
    }

    /// Drop the remaining bytes of blocks that reached their row horizon from every range
    /// carrying them, and cancel each range none of whose blocks still needs a byte. A
    /// coalesced range with any block still short of its horizon keeps streaming (the
    /// stopped block's slices are skipped in O(1)).
    pub(crate) fn retire_stopped_blocks(&mut self) {
        if self.stopped_blocks.is_empty() {
            return;
        }
        let stopped = std::mem::take(&mut self.stopped_blocks);
        // An unissued range (e.g. a first-paint suffix) never requests a stopped block.
        for span in &mut self.planned_ranges {
            span.blocks.retain(|b| !stopped.contains(&b.key));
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

        let run = self.query.as_ref().and_then(|q| q.phase.run());
        let mut cancel = Vec::new();
        let mut detached = false;
        for (&id, fetch) in self.fetches.iter_mut() {
            let (cursor, end) = (fetch.cursor, fetch.range.end);
            let FetchBody::Blocks { shares, owner, .. } = &mut fetch.body else {
                continue;
            };
            let mut touched = false;
            for share in shares.iter_mut() {
                if !share.done && stopped.contains(&share.block.key) {
                    share.done = true;
                    touched = true;
                }
            }
            if !touched || cursor >= end {
                continue;
            }
            let background = matches!(owner, FetchOwner::Detached | FetchOwner::Draining);
            if shares.iter().all(|s| s.done) {
                cancel.push((id, end - cursor, background));
                continue;
            }
            // The rest only serves blocks of an earlier query: stop counting it as this
            // query's work, and let the drain policy decide whether it may finish.
            if let Some(run) = run
                && !background
            {
                let live_end = shares
                    .iter()
                    .filter(|s| {
                        !s.done
                            && run.plan.blocks.contains_key(&s.block.key)
                            && !run.units.liveness().cancelled(&s.block.key)
                    })
                    .map(|s| s.block.offset + u64::from(s.block.len))
                    .max();
                match live_end {
                    Some(live) if live > cursor => {
                        let until = match owner {
                            FetchOwner::SharedUntil(old) => live.min(*old),
                            _ => live,
                        };
                        if until < end {
                            *owner = FetchOwner::SharedUntil(until);
                        }
                    }
                    _ => {
                        *owner = FetchOwner::Detached;
                        detached = true;
                    }
                }
            }
        }
        for (id, tail, background) in cancel {
            if !background && let Some(q) = self.query.as_mut() {
                q.stats.early_stop.fetches_cancelled += 1;
                q.stats.early_stop.bytes_cancelled += tail;
            }
            self.discard_fetch(id, true);
        }
        if detached {
            self.limit_detached();
        }
    }

    /// Replace a cached block settled short of the active plan's row horizon. No unit of
    /// the active query holds it. Every range that still carries the key is detached from
    /// it first, so stale bytes can never feed the fresh decoder, which starts again from
    /// the block's first byte.
    pub(crate) fn drop_partial_block(&mut self, key: BlockKey) {
        self.stopped_blocks.push(key);
        self.retire_stopped_blocks();
        debug_assert_eq!(
            self.blocks.get(&key).map(|cb| cb.pins),
            Some(0),
            "a pinned block always reaches its horizon"
        );
        if let Some(removed) = self.drop_if(&key, |_| true) {
            if let BlockState::Complete { block, .. } = removed.state {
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
    fn recycle_block_buf(&mut self, mut buf: Vec<u8>, reserve: usize) {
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
        let query = self.query.as_ref();
        let liveness = query
            .and_then(|q| q.phase.run())
            .map(|run| run.units.liveness());
        for (&id, fetch) in self.fetches.iter_mut() {
            let cursor = fetch.cursor;
            let FetchBody::Blocks { shares, owner, .. } = &mut fetch.body else {
                continue;
            };
            if matches!(owner, FetchOwner::Detached | FetchOwner::Draining)
                || !shares
                    .iter()
                    .any(|s| !s.done && dead.contains(&s.block.key))
            {
                continue;
            }
            let live_end = shares
                .iter()
                .filter(|s| !s.done && liveness.is_none_or(|l| !l.cancelled(&s.block.key)))
                .map(|s| s.block.offset + u64::from(s.block.len))
                .max();
            let end = match owner {
                FetchOwner::SharedUntil(end) => *end,
                _ => u64::MAX,
            };
            match live_end {
                Some(live) if live > cursor => {
                    if live < end {
                        *owner = FetchOwner::SharedUntil(live);
                    }
                }
                _ => {
                    *owner = FetchOwner::Detached;
                    changed = true;
                    if self
                        .pending_actions
                        .iter()
                        .any(|a| matches!(a, Action::Fetch { id: fid, .. } if *fid == id))
                    {
                        unissued.push(id);
                    }
                }
            }
        }
        // A GET still queued for the host has no network progress to keep.
        for id in unissued {
            self.pending_actions
                .retain(|a| !matches!(a, Action::Fetch { id: fid, .. } if *fid == id));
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

    pub(crate) fn evict_for(
        &mut self,
        needed: usize,
        current_order_idx: usize,
        protected: &BTreeSet<BlockKey>,
    ) -> bool {
        // First reclaim any idle pooled buffers before evicting live cached blocks.
        self.trim_pools_for(needed);
        while self.arena.used() > self.arena.budget().saturating_sub(needed)
            || needed > self.arena.budget()
        {
            // Reclaim the single speculative reservation before useful cached blocks.
            if let Some(id) = self.fetches.draining() {
                self.discard_fetch(id, true);
                continue;
            }
            let victim = {
                let plan = self.query.as_ref().and_then(|q| q.plan());
                // Restrict eviction strictly to Complete blocks (never evict a live Decoding stream!).
                let warm = self
                    .blocks
                    .iter()
                    .filter(|(k, cb)| {
                        cb.residency(self.remaining_uses(k)) == Residency::Warm
                            && !protected.contains(k)
                    })
                    .min_by_key(|(key, cb)| (cb.last_touch, **key))
                    .map(|(k, _)| *k);
                if warm.is_some() {
                    warm
                } else {
                    self.blocks
                        .iter()
                        .filter(|(k, cb)| {
                            matches!(
                                cb.residency(self.remaining_uses(k)),
                                Residency::Live | Residency::Warm
                            ) && !protected.contains(k)
                        })
                        .max_by_key(|(k, _)| {
                            (
                                plan.map_or(usize::MAX, |p| {
                                    p.next_use_after(**k, current_order_idx)
                                }),
                                **k,
                            )
                        })
                        .map(|(k, _)| *k)
                }
            };
            let Some(v) = victim else {
                return false;
            };
            if let Some(removed) = self.drop_if(&v, |_| true) {
                if let BlockState::Complete { block, .. } = removed.state {
                    self.recycle_block_buf(block.buf, needed);
                }
                if let Some(q) = self.query.as_mut() {
                    q.stats.blocks_evicted += 1;
                }
            }
        }
        true
    }
}

/// Decoded block store keyed by block.
pub(crate) type BlockStore = BTreeMap<BlockKey, CachedBlock>;

/// Read access to decoded block rows, shared by the evaluator (`eval.rs`) and
/// point inspection (`inspect.rs`). Keys must be resident.
pub(crate) trait BlockRows {
    /// Rows decoded so far, or `None` when the block is not cached.
    fn watermark(&self, key: &BlockKey) -> Option<u32>;
    fn spec(&self, key: &BlockKey) -> rg_format::BlockSpec;
    fn rows_bytes(&self, key: &BlockKey, rows: std::ops::Range<u32>) -> &[u8];
    fn row_bytes(&self, key: &BlockKey, row: u32) -> &[u8] {
        self.rows_bytes(key, row..row + 1)
    }
}

impl BlockRows for BlockStore {
    fn watermark(&self, key: &BlockKey) -> Option<u32> {
        self.get(key).map(|cb| cb.state.watermark())
    }
    fn spec(&self, key: &BlockKey) -> rg_format::BlockSpec {
        self[key].state.spec()
    }
    fn rows_bytes(&self, key: &BlockKey, rows: std::ops::Range<u32>) -> &[u8] {
        self[key].state.rows_bytes(rows)
    }
}

impl BlockRows for Engine {
    fn watermark(&self, key: &BlockKey) -> Option<u32> {
        self.blocks.watermark(key)
    }
    fn spec(&self, key: &BlockKey) -> rg_format::BlockSpec {
        self.blocks.spec(key)
    }
    fn rows_bytes(&self, key: &BlockKey, rows: std::ops::Range<u32>) -> &[u8] {
        self.blocks.rows_bytes(key, rows)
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
}
