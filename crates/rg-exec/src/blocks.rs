//! Moved verbatim from `lib.rs`.

use super::*;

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
    pub(crate) fn row_bytes(&self, row: u32) -> &[u8] {
        self.rows_bytes(row..row + 1)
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

pub(crate) enum FetchKind {
    Metadata {
        source: SourceId,
        offset: u64,
        buf: Vec<u8>,
        len: u64,
    },
    /// A single HTTP range covering 1 or more coalesced blocks from the same source.
    /// Incoming chunks are demuxed directly into each block's streaming decoder; gap bytes
    /// are discarded in O(1) without ever being buffered.
    CoalescedBlocks {
        source: SourceId,
        start: u64,
        cursor: u64,
        expected_end: u64,
        blocks: Vec<CoalescedBlock>,
        finished: Vec<bool>,
        usage: RangeUse,
        drain_policy: DrainPolicy,
    },
}

impl FetchKind {
    pub(crate) fn source(&self) -> SourceId {
        match self {
            Self::Metadata { source, .. } | Self::CoalescedBlocks { source, .. } => *source,
        }
    }

    pub(crate) fn remaining_bytes(&self) -> u64 {
        match self {
            Self::Metadata { len, buf, .. } => len.saturating_sub(buf.len() as u64),
            Self::CoalescedBlocks {
                expected_end,
                cursor,
                ..
            } => expected_end.saturating_sub(*cursor),
        }
    }

    pub(crate) fn is_background(&self) -> bool {
        matches!(
            self,
            Self::CoalescedBlocks {
                usage: RangeUse::Detached,
                ..
            }
        )
    }
}
impl Engine {
    /// Remaining planned uses of `key` in the active query.
    pub(crate) fn remaining_uses(&self, key: &BlockKey) -> u32 {
        self.query
            .as_ref()
            .map_or(0, |q| q.units.liveness().remaining(key))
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
        Self::release_arena_bytes(&mut self.arena_used, cb.state.allocated_bytes());
        Some(cb)
    }

    // Take just the counter so block-map retain closures can release charges in place.
    pub(crate) fn release_arena_bytes(used: &mut usize, bytes: usize) {
        debug_assert!(*used >= bytes);
        *used = used.saturating_sub(bytes);
    }

    pub(crate) fn assert_arena_accounting(&self) {
        debug_assert_eq!(
            self.arena_used,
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
        let (chunk_start, overlaps, background) = {
            let Some(FetchKind::CoalescedBlocks {
                cursor,
                expected_end,
                blocks,
                finished,
                usage,
                ..
            }) = self.fetches.get_mut(&id)
            else {
                return Ok(());
            };
            let chunk_start = *cursor;
            let chunk_end = chunk_start.saturating_add(chunk.len() as u64);
            if chunk_end > *expected_end {
                return Err(ExecError::RangeContract(
                    id,
                    "body exceeds requested range".into(),
                ));
            }
            *cursor = chunk_end;

            // (index, key, slice start, slice end, finishes block, finishes this GET's share)
            let mut overlaps: Vec<(usize, BlockKey, usize, usize, bool, bool)> = Vec::new();
            for (idx, blk) in blocks.iter().enumerate() {
                if finished[idx] {
                    continue;
                }
                let blk_start = blk.offset;
                let blk_end = blk.offset + (blk.len as u64);
                let ov_start = chunk_start.max(blk_start);
                let ov_end = chunk_end.min(blk_end);
                if ov_start < ov_end {
                    let s = (ov_start - chunk_start) as usize;
                    let e = (ov_end - chunk_start) as usize;
                    let completes_now = chunk_end >= blk_end;
                    // A first-paint prefix GET owns only part of its block.
                    let share_done = chunk_end >= blk_end.min(*expected_end);
                    overlaps.push((idx, blk.key, s, e, completes_now, share_done));
                }
            }
            (chunk_start, overlaps, matches!(usage, RangeUse::Detached))
        };

        if !background && let Some(q) = self.query.as_mut() {
            q.stats.bytes_ingested_blocks += chunk.len() as u64;
        }

        let mut advanced_keys = Vec::new();
        for (idx, key, s, e, completes_now, share_done) in overlaps {
            let advanced = match self.ingest_block_slice(
                key,
                chunk_start + s as u64,
                &chunk[s..e],
                completes_now,
            ) {
                Ok(advanced) => advanced,
                Err(err) => {
                    if !background && let Some(q) = self.query.as_mut() {
                        q.failed = Some(ExecError::FetchFailed(id, err.to_string()));
                    }
                    self.discard_fetch(id, true);
                    return Err(ExecError::Format(err));
                }
            };
            if share_done
                && let Some(FetchKind::CoalescedBlocks { finished, .. }) = self.fetches.get_mut(&id)
            {
                finished[idx] = true;
            }
            if advanced {
                advanced_keys.push(key);
            }
        }

        for key in advanced_keys {
            self.notify_watermark_advanced(key);
        }
        // Once the last shared block has arrived, the rest of its coalesced GET is
        // speculative. Apply the same drain limits as at a query boundary.
        if let Some(FetchKind::CoalescedBlocks { cursor, usage, .. }) = self.fetches.get_mut(&id)
            && matches!(usage, RangeUse::SharedUntil(end) if *cursor >= *end)
        {
            *usage = RangeUse::Detached;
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
                Self::release_arena_bytes(&mut self.arena_used, allocated_bytes);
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
            Self::release_arena_bytes(&mut self.arena_used, cap);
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
            Self::release_arena_bytes(&mut self.arena_used, cap);
            buf.resize(size, 0);
            buf
        } else {
            vec![0u8; size]
        }
    }

    pub(crate) fn trim_pools_for(&mut self, needed: usize) {
        while self.arena_used > self.cfg.arena_bytes.saturating_sub(needed)
            || needed > self.cfg.arena_bytes
        {
            if let Some(buf) = self.block_buf_pool.pop() {
                let cap = buf.capacity();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                Self::release_arena_bytes(&mut self.arena_used, cap);
            } else if let Some(buf) = self.frag_buf_pool.pop() {
                let cap = buf.capacity();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                Self::release_arena_bytes(&mut self.arena_used, cap);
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
        let liveness = query.map(|q| q.units.liveness());
        for (&id, fetch) in &mut self.fetches {
            let FetchKind::CoalescedBlocks {
                blocks,
                finished,
                cursor,
                usage,
                ..
            } = fetch
            else {
                continue;
            };
            if matches!(usage, RangeUse::Detached)
                || !blocks
                    .iter()
                    .zip(finished.iter())
                    .any(|(b, done)| !done && dead.contains(&b.key))
            {
                continue;
            }
            let live_end = blocks
                .iter()
                .zip(finished.iter())
                .filter(|(b, done)| {
                    !**done && liveness.is_none_or(|l| !l.cancelled(&b.key))
                })
                .map(|(b, _)| b.offset + u64::from(b.len))
                .max();
            let end = match usage {
                RangeUse::SharedUntil(end) => *end,
                _ => u64::MAX,
            };
            match live_end {
                Some(live) if live > *cursor => {
                    if live < end {
                        *usage = RangeUse::SharedUntil(live);
                    }
                }
                _ => {
                    *usage = RangeUse::Detached;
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
        while self.arena_used > self.cfg.arena_bytes.saturating_sub(needed)
            || needed > self.cfg.arena_bytes
        {
            // Reclaim the single speculative reservation before useful cached blocks.
            if let Some(id) = self.drain {
                self.discard_fetch(id, true);
                continue;
            }
            let victim = {
                let plan = self.query.as_ref().and_then(|q| q.plan.as_ref());
                // Restrict eviction strictly to Complete blocks (never evict a live Decoding stream!).
                let warm = self
                    .blocks
                    .iter()
                    .filter(|(k, cb)| cb.residency(self.remaining_uses(k)) == Residency::Warm && !protected.contains(k))
                    .min_by_key(|(key, cb)| (cb.last_touch, **key))
                    .map(|(k, _)| *k);
                if warm.is_some() {
                    warm
                } else {
                    self.blocks
                        .iter()
                        .filter(|(k, cb)| {
                            matches!(cb.residency(self.remaining_uses(k)), Residency::Live | Residency::Warm)
                                && !protected.contains(k)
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
                        && cap
                            <= self
                                .cfg
                                .arena_bytes
                                .saturating_sub(self.arena_used)
                                .saturating_sub(needed)
                    {
                        buf.clear();
                        self.pool_bytes += cap;
                        self.arena_used += cap;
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
