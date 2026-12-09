//! Decoded block storage, arena accounting, buffer pools and eviction.
use std::collections::BTreeSet;

use super::{Action, Engine, FetchKind, RangeUse};
use rg_core::{BlockKey, FragToken};
use rg_format::StreamBlockDecoder;

pub(super) enum BlockState {
    Decoding {
        decoder: StreamBlockDecoder,
        allocated_bytes: usize,
    },
    /// Settled: no more bytes will be decoded. `rows < spec.total_rows()` for a block stopped at
    /// its row horizon. Rows at or past `rows` are undefined and never readable, so a later
    /// query that needs them re-fetches the block (see `admit_units`).
    Complete {
        spec: rg_format::BlockSpec,
        buf: Vec<u8>,
        allocated_bytes: usize,
        rows: u32,
    },
}

impl BlockState {
    #[inline]
    pub(super) fn watermark(&self) -> u32 {
        match self {
            Self::Decoding { decoder, .. } => decoder.watermark(),
            Self::Complete { rows, .. } => *rows,
        }
    }

    /// Whether this block can still provide `rows` rows. A settled block stopped short
    /// of them, or a decoder that already stopped short, never can.
    #[inline]
    pub(super) fn can_reach(&self, rows: u32) -> bool {
        match self {
            Self::Decoding { decoder, .. } => decoder.stop_row() >= rows || !decoder.is_stopped(),
            Self::Complete { rows: have, .. } => *have >= rows,
        }
    }

    #[inline]
    fn dep_row_base(&self, dep: &rg_plan::BlockDep) -> Option<u32> {
        dep.slice.checked_mul(self.spec().height)
    }

    #[inline]
    pub(super) fn dep_ready(&self, dep: &rg_plan::BlockDep) -> bool {
        self.dep_row_base(dep)
            .and_then(|base| base.checked_add(dep.row_end))
            .is_some_and(|needed| self.watermark() >= needed)
    }

    #[inline]
    pub(super) fn allocated_bytes(&self) -> usize {
        match self {
            Self::Decoding {
                allocated_bytes, ..
            }
            | Self::Complete {
                allocated_bytes, ..
            } => *allocated_bytes,
        }
    }

    #[inline]
    pub(super) fn row_bytes(&self, row: u32) -> &[u8] {
        self.rows_bytes(row..row + 1)
    }

    #[inline]
    fn rows_bytes(&self, rows: std::ops::Range<u32>) -> &[u8] {
        match self {
            Self::Decoding { decoder, .. } => decoder.rows_bytes(rows),
            Self::Complete {
                spec,
                buf,
                rows: have,
                ..
            } => {
                assert!(rows.end <= *have, "read past a settled block's horizon");
                let stride = spec.row_stride_bytes().unwrap_or(0);
                &buf[rows.start as usize * stride..rows.end as usize * stride]
            }
        }
    }

    #[inline]
    pub(super) fn dep_rows_bytes(
        &self,
        dep: &rg_plan::BlockDep,
        rows: std::ops::Range<u32>,
    ) -> &[u8] {
        let base = self.dep_row_base(dep).expect("dep slice overflow");
        self.rows_bytes((base + rows.start)..(base + rows.end))
    }

    #[inline]
    pub(super) fn spec(&self) -> rg_format::BlockSpec {
        match self {
            Self::Decoding { decoder, .. } => decoder.spec(),
            Self::Complete { spec, .. } => *spec,
        }
    }
}

pub(super) struct CachedBlock {
    pub(super) bytes_seen: u64,
    pub(super) last_ingest: u64,
    pub(super) state: BlockState,
    /// Dynamic pins: number of admitted (not yet executed) units depending on this block.
    pub(super) pins: u32,
    /// Static remaining uses in the active query plan.
    pub(super) remaining_uses: u32,
    /// Monotonic tick for warm LRU eviction when `remaining_uses == 0 && pins == 0`.
    pub(super) last_touch: u64,
}

impl Engine {
    // Take just the counter so block-map retain closures can release charges in place.
    pub(super) fn release_arena_bytes(used: &mut usize, bytes: usize) {
        debug_assert!(*used >= bytes);
        *used = used.saturating_sub(bytes);
    }

    pub(super) fn assert_arena_accounting(&self) {
        debug_assert_eq!(
            self.arena_used,
            self.blocks
                .values()
                .map(|b| b.state.allocated_bytes())
                .sum::<usize>()
                + self.unreleased_frags.values().sum::<usize>()
                + self.pool_bytes
                + self.split_block_bytes(),
        );
    }

    /// Release an emitted fragment buffer after the host has uploaded/consumed it.
    pub fn release(&mut self, token: FragToken) {
        if let Some(bytes) = self.unreleased_frags.remove(&token) {
            Self::release_arena_bytes(&mut self.arena_used, bytes);
        }
    }

    /// Release an emitted fragment AND recycle its backing `Vec<u8>` into the engine's fragment pool
    /// (zero-alloc reuse on subsequent units).
    pub fn release_with_buf(&mut self, token: FragToken, mut buf: Vec<u8>) {
        self.release(token);
        let cap = buf.capacity();
        if cap > 0
            && self.frag_buf_pool.len() < 8
            && cap <= self.cfg.arena_bytes.saturating_sub(self.arena_used)
        {
            buf.clear();
            self.pool_bytes += cap;
            self.arena_used += cap;
            self.frag_buf_pool.push(buf);
        }
    }

    pub(super) fn take_block_buf(&mut self, size: usize) -> Vec<u8> {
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

    pub(super) fn take_frag_buf(&mut self, size: usize) -> Vec<u8> {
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

    fn trim_pools_for(&mut self, needed: usize) {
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
    pub(super) fn release_dead_blocks(&mut self, dead: &BTreeSet<BlockKey>) {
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
        let frontier = query.and_then(|q| q.frontier.as_ref().zip(q.plan.as_ref()));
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
                    !**done && frontier.is_none_or(|(f, plan)| !f.cancelled(plan, &b.key))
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
        let retain_warm = self.cfg.retain_warm;
        for key in dead {
            if self.blocks.get(key).is_some_and(|cb| {
                cb.pins == 0 && !retain_warm && matches!(cb.state, BlockState::Complete { .. })
            }) {
                let cb = self.blocks.remove(key).unwrap();
                Self::release_arena_bytes(&mut self.arena_used, cb.state.allocated_bytes());
            }
        }
    }

    /// Replace a cached block settled short of the active plan's row horizon. No unit of
    /// the active query holds it (it was never admitted at this horizon). Every range that
    /// still carries the key is detached from it first, so stale bytes can never feed the
    /// fresh decoder, which starts again from the block's first byte.
    pub(super) fn drop_partial_block(&mut self, key: BlockKey) {
        self.stopped_blocks.push(key);
        self.retire_stopped_blocks();
        let Some(cb) = self.blocks.remove(&key) else {
            return;
        };
        debug_assert_eq!(cb.pins, 0, "a pinned block always reaches its horizon");
        Self::release_arena_bytes(&mut self.arena_used, cb.state.allocated_bytes());
        if let BlockState::Complete { mut buf, .. } = cb.state {
            let cap = buf.capacity();
            if cap > 0
                && self.block_buf_pool.len() < 4
                && cap <= self.cfg.arena_bytes.saturating_sub(self.arena_used)
            {
                buf.clear();
                self.pool_bytes += cap;
                self.arena_used += cap;
                self.block_buf_pool.push(buf);
            }
        }
        if let Some(q) = self.query.as_mut() {
            q.stats.early_stop.partial_refetches += 1;
        }
        self.assert_arena_accounting();
    }

    pub(super) fn evict_for(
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
                    .filter(|(k, cb)| {
                        matches!(cb.state, BlockState::Complete { .. })
                            && cb.pins == 0
                            && cb.remaining_uses == 0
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
                            matches!(cb.state, BlockState::Complete { .. })
                                && cb.pins == 0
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
            if let Some(removed) = self.blocks.remove(&v) {
                Self::release_arena_bytes(&mut self.arena_used, removed.state.allocated_bytes());
                if let BlockState::Complete { mut buf, .. } = removed.state {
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
