//! Atomic consumer-side admission, range scheduling and unit cancellation.
use std::collections::{BTreeMap, BTreeSet};

use super::{BlockState, CachedBlock, Engine, ExecError, enqueue_ready};
use rg_core::{BlockKey, ObjectId};
use rg_format::{FormatError, StreamBlockDecoder};
use rg_plan::{CoalescedBlock, CoalescedRange, coalesce_block_ranges_where, optimize_block_ranges};

impl Engine {
    pub(super) fn admit_units(&mut self) -> Result<(), ExecError> {
        let mut batches: Vec<(Option<u16>, Vec<CoalescedBlock>)> = Vec::new();
        let mut block_count = 0;
        // A speculative drain never blocks admission. dispatch_range preempts it
        // when its connection is needed.
        let foreground = self
            .fetches
            .len()
            .saturating_sub(usize::from(self.drain.is_some()));
        let max_new_fetches = self
            .cfg
            .max_inflight_fetches
            .saturating_sub(foreground + self.planned_ranges.len());

        // Let fine handshakes overlap the last coarse body only after first paint
        // and after admitting every dependency of the underlay.
        if self.query.as_ref().is_some_and(|q| {
            q.underlay_units > 0 && q.next_admit_idx == q.underlay_units && q.resolved_units() > 0
        }) && self.can_pipeline_underlay_tail()
        {
            self.query.as_mut().unwrap().underlay_units = 0;
        }

        // Admit units atomically while arena has room, collecting newly needed blocks for coalescing.
        let max_blocks_this_wave = max_new_fetches.saturating_mul(8);
        'admit: loop {
            let (index, unit_id, order_idx, level, missing, headroom, all_deps) = {
                let Some(q) = self.query.as_mut() else { break };
                let Some(plan) = q.plan.as_ref() else { break };
                let limit = if q.resolved_coarse() < q.underlay_units {
                    q.underlay_units
                } else {
                    plan.units.len()
                };
                if q.next_admit_idx >= limit {
                    break;
                }
                let next = &plan.units[q.next_admit_idx];
                // With a frontier this is a low watermark: every earlier unit
                // was admitted, executed or cancelled.
                if q.admitted_units.contains(&next.id)
                    || q.completed_units.contains(&next.id)
                    || q.skipped(q.next_admit_idx)
                {
                    q.next_admit_idx += 1;
                    continue;
                }
                // A cold dependency at the admission frontier must not hide a
                // later cached tile while physical reads are queued. A frontier
                // admits only tiles whose coverage predecessors have resolved.
                // So a ready resident fine unit may run ahead of coarse units
                // released by the frontier while ranges are queued; every
                // non-resident fine unit still waits behind them (lowest
                // ready position first).
                let runnable =
                    |index: &usize| q.frontier.as_ref().is_none_or(|f| f.ready.contains(index));
                let candidate = q
                    .resident_candidates
                    .iter()
                    .copied()
                    .find(|index| runnable(index))
                    .filter(|&index| !self.planned_ranges.is_empty() && index < limit);
                let index = match (candidate, &q.frontier) {
                    (Some(index), _) => index,
                    (None, None) => q.next_admit_idx,
                    (None, Some(f)) => match f.ready.range(q.next_admit_idx..limit).next() {
                        Some(&index) => index,
                        None => break,
                    },
                };
                let unit = &plan.units[index];
                if candidate.is_some()
                    && !unit.deps.iter().all(|dep| {
                        self.blocks
                            .get(&dep.block)
                            .is_some_and(|cb| cb.state.dep_ready(dep))
                    })
                {
                    q.resident_candidates.remove(&index);
                    continue;
                }
                let all_deps = unit.block_keys();
                let mut missing = Vec::new();
                // A cached block settled short of this plan's horizon (an early stop by an
                // earlier, shallower query) can never serve the deeper rows: decode it
                // again from its first byte. Its partial rows are never read here. A
                // pinned block was admitted by this query at this plan's horizon.
                let usable = |key: &BlockKey| {
                    self.blocks.get(key).is_some_and(|cb| {
                        cb.pins > 0 || cb.state.can_reach(plan.blocks[key].needed_rows)
                    })
                };
                for key in all_deps.iter().filter(|key| !usable(key)) {
                    if block_count >= max_blocks_this_wave {
                        break 'admit;
                    }
                    let pb = &plan.blocks[key];
                    let pos = pb
                        .use_positions
                        .partition_point(|&idx| idx < unit.order_idx);
                    let remaining = &pb.use_positions[pos..];
                    // Out-of-order admission: count every unexecuted, uncancelled use.
                    let uses = if let Some(f) = &q.frontier {
                        f.uses[key] as usize
                    } else if q.completed_units.is_empty() {
                        remaining.len()
                    } else {
                        remaining
                            .iter()
                            .filter(|&&i| !q.completed_units.contains(&plan.units[i].id))
                            .count()
                    } as u32;
                    let stop_row = self.cfg.early_stop.then_some(pb.needed_rows);
                    missing.push((
                        CoalescedBlock {
                            key: *key,
                            object: ObjectId(key.source.0),
                            offset: pb.offset,
                            len: pb.compressed_len,
                        },
                        pb.spec,
                        uses,
                        stop_row,
                    ));
                }
                let frag_bytes = unit.output_bytes(q.output.format);
                (
                    index,
                    unit.id,
                    unit.order_idx,
                    unit.native_tile
                        .filter(|_| q.prioritize_levels)
                        .map(|t| t.primary_ifd),
                    missing,
                    frag_bytes.max(q.largest_admitted_output),
                    all_deps,
                )
            };

            let needed_block_bytes = missing.iter().try_fold(0usize, |sum, (_, spec, ..)| {
                sum.checked_add(spec.total_decoded_bytes()?)
                    .ok_or(FormatError::BlockTooLarge)
            })?;
            let total_needed = needed_block_bytes.saturating_add(headroom);
            // Stale partial blocks among `missing` are replaced, so their bytes come back.
            let reclaimed: usize = missing
                .iter()
                .filter_map(|(block, ..)| self.blocks.get(&block.key))
                .map(|cb| cb.state.allocated_bytes())
                .sum();
            let net_needed = total_needed.saturating_sub(reclaimed);

            // Protect this unit's already-resident deps so eviction never drops a block we
            // assume is present. Admission must be feasible before a partial block is dropped.
            if net_needed > self.cfg.arena_bytes.saturating_sub(self.arena_used)
                && !self.evict_for(net_needed, order_idx, &all_deps)
            {
                break;
            }
            for (block, ..) in &missing {
                if self.blocks.contains_key(&block.key) {
                    self.drop_partial_block(block.key);
                }
            }

            for (block, pb_spec, remaining_from_here, stop_row) in missing {
                let alloc_bytes = pb_spec.total_decoded_bytes()?;
                let buf = self.take_block_buf(alloc_bytes);
                let jpeg_tables = self
                    .sources
                    .get(&block.key.source)
                    .and_then(|cog| cog.ifds.get(block.key.level as usize))
                    .and_then(|ifd| ifd.jpeg_tables.as_deref());
                let decoder =
                    StreamBlockDecoder::with_buffer_and_jpeg_tables(pb_spec, buf, jpeg_tables)?
                        .with_stop_row(stop_row);
                self.tick += 1;
                self.blocks.insert(
                    block.key,
                    CachedBlock {
                        bytes_seen: 0,
                        last_ingest: 0,
                        state: BlockState::Decoding {
                            decoder,
                            allocated_bytes: alloc_bytes,
                        },
                        pins: 0,
                        remaining_uses: remaining_from_here,
                        last_touch: self.tick,
                    },
                );
                self.arena_used += alloc_bytes;
                self.arena_peak = self.arena_peak.max(self.arena_used);
                if let Some((_, batch)) = batches.last_mut().filter(|(class, _)| *class == level) {
                    batch.push(block);
                } else {
                    batches.push((level, vec![block]));
                }
                block_count += 1;
                if let Some(q) = self.query.as_mut() {
                    q.stats.blocks_fetched += 1;
                    q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
                }
            }

            for key in all_deps {
                if let Some(cb) = self.blocks.get_mut(&key) {
                    cb.pins += 1;
                    self.tick += 1;
                    cb.last_touch = self.tick;
                }
            }

            let Some(q) = self.query.as_mut() else { break };
            let Some(plan) = q.plan.as_ref() else { break };
            q.largest_admitted_output = headroom;
            if index == q.next_admit_idx {
                q.next_admit_idx += 1;
            }
            q.resident_candidates.remove(&index);
            if let Some(f) = &mut q.frontier {
                f.ready.remove(&index);
            }
            q.admitted_units.insert(unit_id);
            if plan.units[index].deps.iter().all(|dep| {
                self.blocks
                    .get(&dep.block)
                    .is_some_and(|cb| cb.state.dep_ready(dep))
            }) {
                enqueue_ready(&mut q.ready_queue, unit_id, &q.target);
            }
        }

        // Each batch is a single primary level in coarse-first admission order.
        for (_, blocks) in batches {
            let mut spans = self.schedule_ranges(blocks);
            if let Some(plan) = self
                .query
                .as_ref()
                .filter(|q| q.prioritize_levels)
                .and_then(|q| q.plan.as_ref())
            {
                let blocks = &plan.blocks;
                spans.sort_by_key(|s| {
                    s.blocks
                        .iter()
                        .map(|b| blocks[&b.key].use_positions[0])
                        .min()
                });
            }
            self.planned_ranges.extend(spans);
        }
        Ok(())
    }

    fn schedule_ranges(&self, blocks: Vec<CoalescedBlock>) -> Vec<CoalescedRange> {
        let cap = self.cfg.coalesce_max_span_bytes;
        // A gap between eastern-margin blocks can contain the very columns
        // already painted. On a resident delta, merge only contiguous ranges.
        if self.native_stats.resident_tiles_skipped != 0 {
            return coalesce_block_ranges_where(blocks, 0, cap, 0, |_, s, e| s == e);
        }
        // Never bridge bytes of a tile whose coverage is undecided: they may be
        // cancelled. A frontier also bounds the discarded gap bytes per GET.
        let frontier = self.query.as_ref().and_then(|q| q.frontier.as_ref());
        let fenced =
            |source, start, end| frontier.is_some_and(|f| !f.allows_gap(source, start, end));
        let fixed = |blocks| {
            let gap = self.cfg.coalesce_max_gap_bytes;
            let max_gap = if frontier.is_some() { gap } else { u64::MAX };
            coalesce_block_ranges_where(blocks, gap, cap, max_gap, |source, start, end| {
                !fenced(source, start, end)
            })
        };
        if self.fixed_coalescing {
            return fixed(blocks);
        }
        let mut pools = BTreeMap::<_, Vec<_>>::new();
        for block in blocks {
            pools
                .entry(self.network.origin(block.key.source))
                .or_default()
                .push(block);
        }
        let mut spans = Vec::new();
        for (origin, blocks) in pools {
            spans.extend(if let Some(origin) = origin {
                let pending = self
                    .fetches
                    .values()
                    .map(|f| (f.source(), f.remaining_bytes()))
                    .chain(
                        self.planned_ranges
                            .iter()
                            .map(|s| (s.source, s.end - s.start)),
                    )
                    .filter(|(source, _)| self.network.origin(*source) == Some(origin));
                let (count, bytes) =
                    pending.fold((0, 0u64), |(n, b), (_, len)| (n + 1, b.saturating_add(len)));
                optimize_block_ranges(
                    blocks,
                    self.network.estimate(origin),
                    count,
                    bytes,
                    cap,
                    |source, start, end| {
                        let planned = &self.query.as_ref().unwrap().physical_offsets;
                        fenced(source, start, end)
                            || planned
                                .range((source, start)..(source, end))
                                .next()
                                .is_some()
                            || self.level_boundaries.get(&source).is_some_and(|bounds| {
                                bounds
                                    .get(bounds.partition_point(|&off| off < start))
                                    .is_some_and(|&off| off < end)
                            })
                    },
                )
            } else {
                fixed(blocks)
            });
        }
        spans
    }

    /// Retire units whose tile is now provably hidden. None of them has been
    /// admitted, pinned a block, or reached the ready queue.
    pub(super) fn skip_units(&mut self, ranges: Vec<std::ops::Range<usize>>) {
        let Some(q) = self.query.as_mut() else { return };
        let (Some(plan), Some(f)) = (&q.plan, &mut q.frontier) else {
            return;
        };
        let mut dead = BTreeSet::new();
        let mut coarse = 0;
        for pos in ranges.into_iter().flatten() {
            let unit = &plan.units[pos];
            debug_assert!(!f.ready.contains(&pos) && !q.admitted_units.contains(&unit.id));
            q.resident_candidates.remove(&pos);
            f.skipped.insert(pos);
            coarse += usize::from(pos < q.coarse_units);
            for key in unit.block_keys() {
                let entry = f.uses.get_mut(&key).unwrap();
                *entry = entry.saturating_sub(1);
                let uses = *entry;
                if uses == 0 && f.cancelled(plan, &key) {
                    dead.insert(key);
                }
                if let Some(cb) = self.blocks.get_mut(&key) {
                    cb.remaining_uses = uses;
                }
            }
        }
        q.resolve_coarse(coarse, self.clock_ms);
        self.release_dead_blocks(&dead);
    }
}
