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
    pub(crate) units: UnitTable,
    pub(crate) prioritize_levels: bool,
    pub(crate) physical_offsets: BTreeSet<(SourceId, u64)>,
    /// Exclusive coarse admission limit. Zero opens admission to fine units.
    pub(crate) underlay_units: usize,
    pub(crate) awaiting_first_headers: Option<(FetchId, usize)>,
    pub(crate) native_hist: Option<NativeHistogram>,
    pub(crate) hist_partials: BTreeMap<UnitId, Histogram>,
    pub(crate) stats: QueryStats,
    pub(crate) failed: Option<ExecError>,
}

impl ActiveQuery {
    /// Executed plus dynamically cancelled units.
    pub(crate) fn resolved_units(&self) -> usize {
        self.units.resolved
    }

    /// Executed or cancelled units of the coarse prefix.
    pub(crate) fn resolved_coarse(&self) -> usize {
        if self.underlay_units == 0 {
            0
        } else {
            self.units.resolved_coarse
        }
    }

    /// Install the plan and build its unit table. Units start `Eligible`
    /// unless a frontier gates them; the frontier's initial releases are
    /// drained here.
    pub(crate) fn install_plan(&mut self, plan: Plan) {
        debug_assert!(
            plan.units.iter().enumerate().all(|(i, u)| u.id.0 as usize == i),
            "unit ids are plan positions"
        );
        let ordered = matches!(self.target, Target::Camera { .. } | Target::Mosaic { .. });
        let mut units = UnitTable::for_plan(&plan, ordered, self.underlay_units);
        match &mut self.frontier {
            Some(f) => {
                for pos in f.take_released() {
                    units.transition(pos, UnitState::Eligible);
                }
            }
            None => {
                for pos in 0..plan.units.len() {
                    units.transition(pos, UnitState::Eligible);
                }
            }
        }
        self.units = units;
        self.plan = Some(plan);
    }

    #[cfg(test)]
    pub(crate) fn is_resident(&self, pos: usize) -> bool {
        self.units.resident.contains(&pos)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnitState {
    /// Waiting on coverage evidence from the frontier.
    Gated,
    /// May be admitted.
    Eligible,
    /// Pinned its blocks; waiting for rows.
    Admitted,
    /// All rows resident; queued for execution.
    Ready,
    Done,
    /// Cancelled: provably hidden.
    Skipped,
}

/// Every unit's lifecycle in one place, indexed by plan position
/// (`UnitId(i) == i`). `transition` is the only mutator.
pub(crate) struct UnitTable {
    state: Vec<UnitState>,
    /// Units that may be admitted (not gated, admitted, done or skipped).
    eligible: BTreeSet<usize>,
    /// Subset of `eligible` whose dependencies are already resident.
    resident: BTreeSet<usize>,
    /// FIFO of ready units (position-sorted insertion when `ordered`).
    ready: VecDeque<usize>,
    ordered: bool,
    /// Low admission watermark; advanced lazily by `settle_low`.
    low: usize,
    coarse: usize,
    /// `Admitted` plus `Ready` units.
    live: usize,
    done: usize,
    resolved: usize,
    resolved_coarse: usize,
    liveness: Liveness,
    /// Native tile of each unit (histogram-only units included).
    unit_tiles: Vec<Option<u32>>,
    /// Strips of each native tile not yet `Done`. The single completion
    /// count: skipped strips never decrement it, so a tile with a skipped
    /// strip is never complete.
    strips_left: BTreeMap<u32, u32>,
}

/// Outstanding and executed uses of one block.
#[derive(Clone, Copy, Default)]
struct Uses {
    /// Planned uses neither `Done` nor `Skipped`.
    remaining: u32,
    /// Uses that executed.
    executed: u32,
}

/// Remaining uses of every planned block. Only [`UnitTable::transition`]
/// mutates it (`Done` and `Skipped` consume a use), so block residency,
/// admission and GET truncation all read one count.
#[derive(Default)]
pub(crate) struct Liveness {
    unit_keys: Vec<BTreeSet<BlockKey>>,
    uses: BTreeMap<BlockKey, Uses>,
}

impl Liveness {
    fn new(plan: &Plan) -> Self {
        Self {
            unit_keys: plan.units.iter().map(|u| u.block_keys()).collect(),
            uses: plan
                .blocks
                .iter()
                .map(|(&k, p)| {
                    (
                        k,
                        Uses {
                            remaining: p.total_uses,
                            executed: 0,
                        },
                    )
                })
                .collect(),
        }
    }

    /// Unexecuted, uncancelled uses of `key`.
    pub(crate) fn remaining(&self, key: &BlockKey) -> u32 {
        self.uses.get(key).map_or(0, |u| u.remaining)
    }

    /// Every consumer of the block was cancelled. A block that fed an executed
    /// unit stays live until its GET is validated, even at zero remaining uses.
    pub(crate) fn cancelled(&self, key: &BlockKey) -> bool {
        self.uses
            .get(key)
            .is_some_and(|u| u.remaining == 0 && u.executed == 0)
    }

    fn consume(&mut self, pos: usize, executed: bool) {
        let Some(keys) = self.unit_keys.get(pos) else {
            return;
        };
        for key in keys {
            if let Some(u) = self.uses.get_mut(key) {
                u.remaining = u.remaining.saturating_sub(1);
                u.executed += u32::from(executed);
            }
        }
    }
}

impl Default for UnitTable {
    fn default() -> Self {
        Self::new(0, false, 0)
    }
}

impl UnitTable {
    pub(crate) fn new(n: usize, ordered: bool, coarse: usize) -> Self {
        Self {
            state: vec![UnitState::Gated; n],
            eligible: BTreeSet::new(),
            resident: BTreeSet::new(),
            ready: VecDeque::new(),
            ordered,
            low: 0,
            coarse,
            live: 0,
            done: 0,
            resolved: 0,
            resolved_coarse: 0,
            liveness: Liveness::default(),
            unit_tiles: Vec::new(),
            strips_left: BTreeMap::new(),
        }
    }

    /// Size the table for `plan` and start its liveness and strip counts.
    pub(crate) fn for_plan(plan: &Plan, ordered: bool, coarse: usize) -> Self {
        let mut table = Self::new(plan.units.len(), ordered, coarse);
        table.liveness = Liveness::new(plan);
        table.unit_tiles = plan
            .units
            .iter()
            .map(|u| u.native_tile().map(|t| t.tile_id))
            .collect();
        for tile in table.unit_tiles.iter().flatten() {
            *table.strips_left.entry(*tile).or_default() += 1;
        }
        table
    }

    pub(crate) fn liveness(&self) -> &Liveness {
        &self.liveness
    }

    /// Strips of native tile `tile_id` that have not executed.
    pub(crate) fn strips_left(&self, tile_id: u32) -> u32 {
        self.strips_left.get(&tile_id).copied().unwrap_or(0)
    }

    pub(crate) fn state(&self, pos: usize) -> UnitState {
        self.state[pos]
    }

    pub(crate) fn done(&self) -> usize {
        self.done
    }

    /// No admitted unit remains (queued or executing).
    pub(crate) fn none_live(&self) -> bool {
        self.live == 0
    }

    pub(crate) fn has_ready(&self) -> bool {
        !self.ready.is_empty()
    }

    pub(crate) fn front_ready(&self) -> Option<usize> {
        self.ready.front().copied()
    }

    /// Dequeue the unit about to execute. It stays `Ready` until `Done`.
    pub(crate) fn pop_ready(&mut self) -> Option<usize> {
        self.ready.pop_front()
    }

    pub(crate) fn low(&self) -> usize {
        self.low
    }

    /// Advance the low watermark past settled units, up to `limit`.
    pub(crate) fn settle_low(&mut self, limit: usize) {
        while self.low < limit
            && !matches!(self.state[self.low], UnitState::Gated | UnitState::Eligible)
        {
            self.low += 1;
        }
    }

    pub(crate) fn eligible_positions(&self) -> Vec<usize> {
        self.eligible.iter().copied().collect()
    }

    pub(crate) fn first_resident(&self) -> Option<usize> {
        self.resident.first().copied()
    }

    pub(crate) fn first_eligible(&self, limit: usize) -> Option<usize> {
        self.eligible.range(self.low..limit).next().copied()
    }

    /// Mark an eligible unit's dependencies as resident.
    pub(crate) fn mark_resident(&mut self, pos: usize) {
        debug_assert_eq!(self.state[pos], UnitState::Eligible);
        self.resident.insert(pos);
    }

    pub(crate) fn unmark_resident(&mut self, pos: usize) {
        self.resident.remove(&pos);
    }

    /// Walk a unit through every intermediate state to `to` (tests).
    #[cfg(test)]
    pub(crate) fn force(&mut self, pos: usize, to: UnitState) {
        use UnitState::*;
        let path: &[UnitState] = match to {
            Skipped => &[Skipped],
            _ => &[Eligible, Admitted, Ready, Done],
        };
        for &step in path {
            let from = self.state[pos];
            let legal = match (from, step) {
                (Gated, Eligible) | (Eligible, Admitted) | (Admitted, Ready) | (Ready, Done) => true,
                (Gated, Skipped) => true,
                _ => false,
            };
            if legal {
                self.transition(pos, step);
            }
            if step == to {
                break;
            }
        }
    }

    /// Move one unit along a legal edge and keep every index consistent.
    pub(crate) fn transition(&mut self, pos: usize, to: UnitState) {
        use UnitState::*;
        let from = self.state[pos];
        debug_assert!(
            matches!(
                (from, to),
                (Gated, Eligible)
                    | (Gated, Skipped)
                    | (Eligible, Admitted)
                    | (Admitted, Ready)
                    | (Ready, Done)
            ),
            "illegal unit transition {from:?} -> {to:?} at {pos}"
        );
        self.state[pos] = to;
        match to {
            Gated => unreachable!("units are born gated"),
            Eligible => {
                self.eligible.insert(pos);
            }
            Admitted => {
                self.eligible.remove(&pos);
                self.resident.remove(&pos);
                self.live += 1;
                if pos == self.low {
                    self.low += 1;
                }
            }
            Ready => {
                // Several tiles may become ready in one coalesced ingest, and
                // a frontier tile can be admitted behind an already queued,
                // higher unit. Ordered targets follow the manifest's
                // center-out order, independent of TIFF byte offsets.
                if self.ordered && self.ready.back().is_some_and(|&last| last > pos) {
                    let at = self.ready.partition_point(|&queued| queued < pos);
                    self.ready.insert(at, pos);
                } else {
                    self.ready.push_back(pos);
                }
            }
            Done | Skipped => {
                if to == Done {
                    self.live -= 1;
                    self.done += 1;
                    if let Some(Some(tile)) = self.unit_tiles.get(pos) {
                        let left = self.strips_left.get_mut(tile).unwrap();
                        *left -= 1;
                    }
                }
                self.liveness.consume(pos, to == Done);
                self.resolved += 1;
                self.resolved_coarse += usize::from(pos < self.coarse);
            }
        }
    }
}

/// Every dependency has delivered its rows.
pub(crate) fn deps_ready(blocks: &BTreeMap<BlockKey, CachedBlock>, unit: &rg_plan::PlannedUnit) -> bool {
    unit.deps
        .iter()
        .all(|dep| blocks.get(&dep.block).is_some_and(|cb| cb.state.watermark() >= dep.row_end))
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
                if !self.sources.is_ready(inp.source) {
                    self.sources.want_parse(inp.source);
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
            units: UnitTable::default(),
            prioritize_levels: false,
            physical_offsets: BTreeSet::new(),
            underlay_units: 0,
            awaiting_first_headers: None,
            native_hist: None,
            hist_partials: BTreeMap::new(),
            stats,
            failed,
        });
        if self.fetches.values().any(FetchKind::is_background) {
            if !self.sources.any_poll_needed()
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
                && q.units.low() == q.underlay_units
                && q.resolved_units() > 0
        }) && self.can_pipeline_underlay_tail()
        {
            self.query.as_mut().unwrap().underlay_units = 0;
        }

        // Admit units atomically while arena has room, collecting newly needed blocks for coalescing.
        let max_blocks_this_wave = max_new_fetches.saturating_mul(8);
        'admit: loop {
            let (index, order_idx, level, missing, headroom, all_deps) = {
                let Some(q) = self.query.as_mut() else { break };
                let Some(plan) = q.plan.as_ref() else { break };
                let limit = if q.resolved_coarse() < q.underlay_units {
                    q.underlay_units
                } else {
                    plan.units.len()
                };
                q.units.settle_low(limit);
                if q.units.low() >= limit {
                    break;
                }
                // A cold dependency at the admission frontier must not hide a
                // later cached tile while physical reads are queued. Only
                // eligible units are candidates; a frontier gates the rest.
                let candidate = q
                    .units
                    .first_resident()
                    .filter(|&index| !self.planned_ranges.is_empty() && index < limit);
                let index = match candidate {
                    Some(index) => index,
                    None => match q.units.first_eligible(limit) {
                        Some(index) => index,
                        None => break,
                    },
                };
                let unit = &plan.units[index];
                if candidate.is_some() && !deps_ready(&self.blocks, unit) {
                    q.units.unmark_resident(index);
                    continue;
                }
                let all_deps = unit.block_keys();
                let mut missing = Vec::new();
                for key in all_deps.iter().filter(|key| !self.blocks.contains_key(key)) {
                    if block_count >= max_blocks_this_wave {
                        break 'admit;
                    }
                    let pb = &plan.blocks[key];
                    missing.push((
                        CoalescedBlock {
                            key: *key,
                            offset: pb.offset,
                            len: pb.compressed_len,
                        },
                        pb.spec,
                    ));
                }
                let frag_bytes = unit.output_bytes(q.output.format);
                (
                    index,
                    unit.order_idx,
                    unit.native_tile()
                        .filter(|_| q.prioritize_levels)
                        .map(|t| t.primary_ifd),
                    missing,
                    frag_bytes.max(q.largest_admitted_output),
                    all_deps,
                )
            };

            let needed_block_bytes = missing.iter().try_fold(0usize, |sum, (_, spec)| {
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

            for (block, pb_spec) in missing {
                let alloc_bytes = pb_spec.total_decoded_bytes()?;
                let buf = self.take_block_buf(alloc_bytes);
                let jpeg_tables = self
                    .sources
                    .index(block.key.source)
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
            q.units.transition(index, UnitState::Admitted);
            if deps_ready(&self.blocks, &plan.units[index]) {
                q.units.transition(index, UnitState::Ready);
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
            let state = q.units.state(index);
            if !matches!(state, UnitState::Eligible | UnitState::Admitted)
                || !deps_ready(&self.blocks, &plan.units[index])
            {
                continue;
            }
            if state == UnitState::Eligible {
                q.units.mark_resident(index);
            } else {
                q.units.transition(index, UnitState::Ready);
            }
        }
    }

    /// Open units the frontier released. Those whose rows are already
    /// resident become candidates for out-of-order admission.
    pub(crate) fn release_units(&mut self, released: Vec<usize>) {
        let Some(q) = self.query.as_mut() else { return };
        let Some(plan) = &q.plan else { return };
        for pos in released {
            q.units.transition(pos, UnitState::Eligible);
            if !self.blocks.is_empty() && deps_ready(&self.blocks, &plan.units[pos]) {
                q.units.mark_resident(pos);
            }
        }
    }

    /// Retire units whose tile is now provably hidden. None of them has been
    /// admitted, pinned a block, or reached the ready queue.
    pub(crate) fn skip_units(&mut self, ranges: Vec<std::ops::Range<usize>>) {
        let Some(q) = self.query.as_mut() else { return };
        let Some(plan) = &q.plan else {
            return;
        };
        let mut dead = BTreeSet::new();
        for pos in ranges.into_iter().flatten() {
            q.units.transition(pos, UnitState::Skipped);
            for key in plan.units[pos].block_keys() {
                if q.units.liveness().cancelled(&key) {
                    dead.insert(key);
                }
            }
        }
        self.release_dead_blocks(&dead);
    }
}
