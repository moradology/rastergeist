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
            Self::Complete { block, .. } => block.height,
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
        if let Some(cb) = self.blocks.get_mut(&key) {
            cb.bytes_seen += data.len() as u64;
            self.tick += 1;
            cb.last_ingest = self.tick;
            let prev_wm = cb.state.watermark();
            if let BlockState::Decoding { decoder, .. } = &mut cb.state {
                wm_advanced = decoder.push_bytes(data)? > prev_wm;
            }
        }
        // Finishing consumes the decoder, so take the entry out of the map.
        if completes_now && let Some(mut cb) = self.blocks.remove(&key) {
            let allocated_bytes = cb.state.allocated_bytes();
            cb.state = cb.state.finish_decoding().inspect_err(|_| {
                self.arena.release(allocated_bytes);
            })?;
            self.blocks.insert(key, cb);
        }
        Ok(wm_advanced || completes_now)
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
                    let mut buf = block.buf;
                    let cap = buf.capacity();
                    if cap > 0
                        && self.block_buf_pool.len() < 4
                        && cap <= self.arena.free().saturating_sub(needed)
                    {
                        buf.clear();
                        self.pool_bytes += cap;
                        self.arena.charge(cap);
                        self.block_buf_pool.push(buf);
                    }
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
