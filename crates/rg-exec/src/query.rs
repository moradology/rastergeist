//! Moved verbatim from `lib.rs`.

use super::*;

pub(crate) enum Target {
    /// Painter-ordered scenes, each binding the expression slots independently.
    Mosaic {
        analytics: bool,
        camera: Camera3857,
        scenes: Vec<MosaicScene>,
        have: MosaicResidency,
    },
    Camera {
        analytics: bool,
        camera: Camera3857,
        have: Vec<TileCoord>,
    },
    Window {
        window: Rect,
        reproj: Option<ReprojTarget>,
    },
    Native {
        tiles: Vec<NativeTileSpec>,
        have: Vec<TileCoord>,
        band_rows: u32,
    },
    /// Header-only metadata probe: plans zero units and completes once every source is parsed.
    Probe,
}

#[derive(Clone)]
pub(crate) enum QueryProgram {
    Scalar(Program),
    Rgb {
        programs: [Program; 3],
        stretch: RgbStretch,
    },
}

impl QueryProgram {
    /// Histograms are scalar-only; RGB queries never configure one.
    pub(crate) fn scalar(&self) -> Option<&Program> {
        match self {
            Self::Scalar(p) => Some(p),
            Self::Rgb { .. } => None,
        }
    }

    pub(crate) fn max_inputs(&self) -> usize {
        match self {
            Self::Scalar(p) => p.num_inputs() as usize,
            Self::Rgb { programs, .. } => programs
                .iter()
                .map(|p| p.num_inputs() as usize)
                .max()
                .unwrap_or(0),
        }
    }
}

/// Staged planning for analytics queries. Phase one plans the visible
/// geometry and publishes its manifest, so the host can start drawing and
/// fetching coverage; phase two, on the next poll, derives exact viewport
/// analytics masks from that same geometry and schedules execution. First
/// paint therefore never waits on mask construction, and analytics stay exact
/// because the masks are built from the identical published layout.
///
/// Mosaic planning is additionally incremental: each poll performs at most
/// one scene fit ([`rg_plan::MosaicFit`]) or a couple of tiles of masks
/// ([`rg_plan::MosaicMasks`]), returning `Action::Yield` in between, so no
/// single poll grows with the number of overlapping scenes.
pub(crate) enum StagedView {
    Mosaic(rg_plan::MosaicPlanner),
    Camera(rg_plan::NativeView),
}

pub(crate) struct ActiveQuery {
    pub(crate) id: QueryId,
    pub(crate) inputs: Vec<InputBinding>,
    pub(crate) program: QueryProgram,
    pub(crate) output: OutputSpec,
    pub(crate) target: Target,
    /// Fair HTTP slots across the scenes of a mosaic query.
    pub(crate) mosaic_slots: Option<SceneSlots>,
    /// Partial-order mosaic admission with dynamic coverage early-cancellation.
    pub(crate) frontier: Option<MosaicFrontier>,
    pub(crate) resample: ResampleMode,
    /// Keep room for one runnable output while admitting physical blocks. Reset when this
    /// group drains. Tokens held by the caller are charged separately in arena_used.
    pub(crate) largest_admitted_output: usize,
    pub(crate) plan: Option<Plan>,
    pub(crate) pending_view: Option<Vec<u8>>,
    /// Geometry already published as `NativeView` whose analytics masks and
    /// schedule are built on the following poll (two-phase planning).
    pub(crate) staged: Option<StagedView>,
    pub(crate) next_admit_idx: usize,
    pub(crate) resident_candidates: BTreeSet<usize>,
    pub(crate) prioritize_levels: bool,
    pub(crate) admitted_units: BTreeSet<UnitId>,
    pub(crate) physical_offsets: BTreeSet<(SourceId, u64)>,
    /// Exclusive coarse admission limit. Zero opens admission to fine units.
    pub(crate) underlay_units: usize,
    pub(crate) awaiting_first_headers: Option<(FetchId, usize)>,
    pub(crate) completed_units: BTreeSet<UnitId>,
    pub(crate) ready_queue: VecDeque<UnitId>,
    pub(crate) native_hist: Option<NativeHistogram>,
    pub(crate) hist_partials: BTreeMap<UnitId, Histogram>,
    pub(crate) stats: QueryStats,
    pub(crate) failed: Option<ExecError>,
}

impl ActiveQuery {
    /// Executed plus dynamically cancelled units.
    pub(crate) fn resolved_units(&self) -> usize {
        self.completed_units.len() + self.frontier.as_ref().map_or(0, |f| f.skipped.len())
    }

    /// Executed or cancelled units of the coarse prefix.
    pub(crate) fn resolved_coarse(&self) -> usize {
        let executed = self
            .completed_units
            .iter()
            .filter(|u| (u.0 as usize) < self.underlay_units)
            .count();
        executed
            + self
                .frontier
                .as_ref()
                .map_or(0, |f| f.skipped.range(..self.underlay_units).count())
    }

    pub(crate) fn skipped(&self, index: usize) -> bool {
        self.frontier
            .as_ref()
            .is_some_and(|f| f.skipped.contains(&index))
    }
}

/// Several tiles may become ready in one coalesced ingest, and a frontier tile
/// can be admitted behind an already queued, higher unit ID. Camera and mosaic
/// unit IDs follow the manifest's center-out order, independent of TIFF byte offsets.
pub(crate) fn enqueue_ready(queue: &mut VecDeque<UnitId>, id: UnitId, target: &Target) {
    if matches!(target, Target::Camera { .. } | Target::Mosaic { .. })
        && queue.back().is_some_and(|&last| last > id)
    {
        let pos = queue.partition_point(|&queued| queued < id);
        queue.insert(pos, id);
    } else {
        queue.push_back(id);
    }
}
impl Engine {
    pub(crate) fn start_query(
        &mut self,
        inputs: Vec<InputBinding>,
        program: QueryProgram,
        output: OutputSpec,
        resample: ResampleMode,
        target: Target,
    ) -> QueryId {
        self.detach_query();

        let id = QueryId(self.next_query_id);
        self.next_query_id += 1;

        // A complete residency hit needs neither TIFF metadata nor physical block bytes.
        let needs_sources = match &target {
            Target::Window { .. } | Target::Camera { .. } | Target::Mosaic { .. } | Target::Probe => {
                true
            }
            Target::Native { tiles, have, .. } => {
                let resident: BTreeSet<_> = have.iter().copied().collect();
                tiles
                    .iter()
                    .any(|t| !resident.contains(&t.coord()))
            }
        };
        if needs_sources {
            for inp in &inputs {
                if !self.sources.contains_key(&inp.source) {
                    self.meta_parsers.entry(inp.source).or_default();
                    self.pending_meta_sources.insert(inp.source);
                }
            }
        }
        if !matches!(target, Target::Probe) {
            let groups = match &target {
                Target::Mosaic { scenes, .. } => scenes.iter().map(|s| s.inputs.clone()).collect(),
                _ => vec![inputs.clone()],
            };
            self.inspect_ctx = Some((groups, program.clone()));
        }
        let mut stats = QueryStats::default();
        stats.peak_arena_bytes = self.arena_used;

        self.native_stats = NativeStats::default();
        let invalid = match &target {
            Target::Mosaic { scenes, .. } => scenes.iter().any(|s| {
                s.inputs.is_empty() || s.inputs.len() > 256 || s.inputs.len() < program.max_inputs()
            }),
            _ => inputs.len() < program.max_inputs() || inputs.len() > 256,
        };
        let failed = invalid.then_some(ExecError::InvalidInputs);
        let mosaic_slots = match &target {
            Target::Mosaic { scenes, camera, .. } => Some(
                SceneSlots::new(
                    scenes
                        .iter()
                        .filter(|scene| scene.intersects(*camera).unwrap_or(true)),
                )
                .with_probe_shares(scenes, *camera),
            ),
            _ => None,
        };
        self.query = Some(ActiveQuery {
            id,
            inputs,
            program,
            output,
            resample,
            target,
            mosaic_slots,
            frontier: None,
            largest_admitted_output: 0,
            plan: None,
            pending_view: None,
            staged: None,
            next_admit_idx: 0,
            resident_candidates: BTreeSet::new(),
            prioritize_levels: false,
            admitted_units: BTreeSet::new(),
            physical_offsets: BTreeSet::new(),
            underlay_units: 0,
            awaiting_first_headers: None,
            completed_units: BTreeSet::new(),
            ready_queue: VecDeque::new(),
            native_hist: None,
            hist_partials: BTreeMap::new(),
            stats,
            failed,
        });
        if self.fetches.values().any(FetchKind::is_background) {
            if self.pending_meta_sources.is_empty()
                && self.query.as_ref().is_some_and(|q| q.failed.is_none())
            {
                self.prepare_plan(1);
            }
            // A staged (geometry-only) query adopts in-flight ranges once its
            // plan exists, on the poll after its manifest.
            if self
                .query
                .as_ref()
                .is_none_or(|q| q.plan.is_some() || q.staged.is_none())
            {
                self.reconcile_ranges();
            }
        }
        id
    }

    pub(crate) fn admit_units(&mut self) -> Result<(), ExecError> {
        let mut batches: Vec<(Option<u16>, Vec<CoalescedBlock>)> = Vec::new();
        let mut block_count = 0;
        // A speculative drain never blocks admission. dispatch_range preempts it
        // when its connection is needed.
        let foreground = self.fetches.len().saturating_sub(usize::from(self.drain.is_some()));
        let max_new_fetches = self
            .cfg
            .max_inflight_fetches
            .saturating_sub(foreground + self.planned_ranges.len());

        // Let fine handshakes overlap the last coarse body only after first paint
        // and after admitting every dependency of the underlay.
        if self.query.as_ref().is_some_and(|q| {
            q.underlay_units > 0
                && q.next_admit_idx == q.underlay_units
                && q.resolved_units() > 0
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
                let runnable = |index: &usize| q.frontier.as_ref().is_none_or(|f| f.ready.contains(index));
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
                            .is_some_and(|cb| cb.state.watermark() >= dep.row_end)
                    })
                {
                    q.resident_candidates.remove(&index);
                    continue;
                }
                let all_deps = unit.block_keys();
                let mut missing = Vec::new();
                for key in all_deps.iter().filter(|key| !self.blocks.contains_key(key)) {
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
                    missing.push((
                        CoalescedBlock {
                            key: *key,
                            offset: pb.offset,
                            len: pb.compressed_len,
                        },
                        pb.spec,
                        uses,
                    ));
                }
                let frag_bytes = unit.output_bytes(q.output.format);
                (
                    index,
                    unit.id,
                    unit.order_idx,
                    unit.native_tile()
                        .filter(|_| q.prioritize_levels)
                        .map(|t| t.primary_ifd),
                    missing,
                    frag_bytes.max(q.largest_admitted_output),
                    all_deps,
                )
            };

            let needed_block_bytes = missing.iter().try_fold(0usize, |sum, (_, spec, _)| {
                sum.checked_add(spec.total_decoded_bytes()?)
                    .ok_or(FormatError::BlockTooLarge)
            })?;
            let total_needed = needed_block_bytes.saturating_add(headroom);

            // Protect this unit's already-resident deps so eviction never drops a block we assume is present!
            if total_needed > self.cfg.arena_bytes.saturating_sub(self.arena_used) {
                if !self.evict_for(total_needed, order_idx, &all_deps) {
                    break;
                }
            }

            for (block, pb_spec, remaining_from_here) in missing {
                let alloc_bytes = pb_spec.total_decoded_bytes()?;
                let buf = self.take_block_buf(alloc_bytes);
                let jpeg_tables = self
                    .sources
                    .get(&block.key.source)
                    .and_then(|cog| cog.ifds.get(block.key.ifd as usize))
                    .and_then(|ifd| ifd.jpeg_tables.as_deref());
                let decoder =
                    StreamBlockDecoder::with_buffer_and_jpeg_tables(pb_spec, buf, jpeg_tables)?;
                self.tick += 1;
                self.blocks.insert(
                    block.key,
                    CachedBlock {
                        bytes_seen: 0,
                        last_ingest: 0,
                        state: BlockState::Decoding {
                            decoder,
                            allocated_bytes: alloc_bytes,
                            feed: Feed::Single,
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
                    .is_some_and(|cb| cb.state.watermark() >= dep.row_end)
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

    pub(crate) fn can_pipeline_underlay_tail(&self) -> bool {
        if self.fixed_coalescing || !self.planned_ranges.is_empty() {
            return false;
        }
        // A speculative drain is preempted by the next dispatch, so only the
        // query's own GETs decide whether the coarse tail is the last one.
        let mut foreground = self.fetches.values().filter(|f| !f.is_background());
        let (Some(FetchKind::CoalescedBlocks {
            source,
            start,
            cursor,
            expected_end,
            ..
        }), None) = (foreground.next(), foreground.next())
        else {
            return false;
        };
        cursor > start
            && self.can_dispatch(*source)
            && self
                .network
                .underlay_tail_bytes(*source)
                .is_some_and(|limit| expected_end - cursor <= limit)
    }

    pub(crate) fn notify_watermark_advanced(&mut self, key: BlockKey) {
        let Some(q) = self.query.as_mut() else {
            return;
        };
        let Some(plan) = q.plan.as_ref() else {
            return;
        };
        let Some(block) = plan.blocks.get(&key) else {
            return;
        };
        for &index in &block.use_positions {
            let unit = &plan.units[index];
            let uid = unit.id;
            if q.completed_units.contains(&uid) || q.ready_queue.contains(&uid) {
                continue;
            }
            let all_ready = unit.deps.iter().all(|dep| {
                self.blocks
                    .get(&dep.block)
                    .is_some_and(|cb| cb.state.watermark() >= dep.row_end)
            });
            if all_ready {
                if !q.admitted_units.contains(&uid) {
                    q.resident_candidates.insert(index);
                    continue;
                }
                enqueue_ready(&mut q.ready_queue, uid, &q.target);
            }
        }
    }

    /// Retire units whose tile is now provably hidden. None of them has been
    /// admitted, pinned a block, or reached the ready queue.
    pub(crate) fn skip_units(&mut self, ranges: Vec<std::ops::Range<usize>>) {
        let Some(q) = self.query.as_mut() else { return };
        let (Some(plan), Some(f)) = (&q.plan, &mut q.frontier) else {
            return;
        };
        let mut dead = BTreeSet::new();
        for pos in ranges.into_iter().flatten() {
            let unit = &plan.units[pos];
            debug_assert!(!f.ready.contains(&pos) && !q.admitted_units.contains(&unit.id));
            q.resident_candidates.remove(&pos);
            f.skipped.insert(pos);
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
        self.release_dead_blocks(&dead);
    }
}
