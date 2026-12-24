//! Moved verbatim from `lib.rs`.

use super::*;
use crate::page_residency::PageCoverage;
use std::sync::Arc;

/// Aligned windows bind explicit levels, even when every tile is sparse.
pub(super) fn window_inputs(
    sources: &sources::SourceTable,
    inputs: &[InputBinding],
) -> Result<Vec<rg_plan::ResolvedBinding>, PlanError> {
    inputs
        .iter()
        .map(|input| {
            let binding = input.resolved()?;
            sources.validate_scalar_level(binding.source, binding.ifd)?;
            Ok(binding)
        })
        .collect()
}

#[derive(Clone)]
pub(crate) enum Target {
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    Analysis(Arc<analysis::AnalysisRequest>),
    Composite {
        scenes: Arc<[MosaicScene]>,
        camera: Camera3857,
        force_viewport: bool,
        analytics: bool,
    },
    PointSeries {
        scenes: Arc<[MosaicScene]>,
        x: f64,
        y: f64,
        level: SeriesLevel,
    },
    /// Painter-ordered scenes, each binding the expression slots independently.
    Mosaic {
        strategy: MosaicStrategy,
        analytics: bool,
        camera: Camera3857,
        projection: Option<rg_plan::GroundProjection>,
        scenes: Arc<[MosaicScene]>,
        have: MosaicResidency,
        /// Opacity of resident textures and the host's sampler state.
        pixels: rg_mosaic::ResidentPixels,
        /// First painter-order scene index admitted to planning (`0` = all scenes;
        /// `> 0` during progressive Wave 1 top-first admission).
        admitted_from: usize,
    },
    Camera {
        analytics: bool,
        display: rg_plan::PageCamera,
        have: Vec<TileCoord>,
    },
    #[cfg(feature = "pixel-grid")]
    Pixel {
        analytics: bool,
        camera: rg_plan::PixelCamera,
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
pub enum QueryProgram {
    /// RGB programs in canonical painter order, one triplet per scene.
    SceneRgb {
        programs: Vec<[Program; 3]>,
        stretch: RgbStretch,
    },
    Composite {
        value: Program,
        op: CompositeOp,
    },
    Scalar(Program),
    /// Scalar programs in canonical painter order, one per scene.
    SceneScalar(Vec<Program>),
    Rgb {
        programs: [Program; 3],
        stretch: RgbStretch,
    },
    #[cfg(feature = "stencils")]
    Spatial(Arc<rg_expr::SpatialProgram>),
}

impl From<Program> for QueryProgram {
    fn from(program: Program) -> Self {
        Self::Scalar(program)
    }
}

impl QueryProgram {
    pub fn programs(&self) -> &[Program] {
        match self {
            Self::Scalar(p) | Self::Composite { value: p, .. } => std::slice::from_ref(p),
            Self::SceneScalar(programs) => programs,
            Self::Rgb { programs, .. } => programs,
            Self::SceneRgb { programs, .. } => programs.as_flattened(),
            #[cfg(feature = "stencils")]
            Self::Spatial(_) => &[],
        }
    }

    /// Whether scenes evaluate programs of their own, so that equal bindings differ.
    pub(crate) fn per_scene(&self) -> bool {
        matches!(self, Self::SceneScalar(_) | Self::SceneRgb { .. })
    }

    /// Select by canonical scene, independent of visibility or scheduling order.
    pub(crate) fn rgb_at(&self, scene: usize) -> Option<&[Program; 3]> {
        match self {
            Self::Rgb { programs, .. } => Some(programs),
            Self::SceneRgb { programs, .. } => programs.get(scene),
            _ => None,
        }
    }

    /// The scalar program or RGB triplet that `scene` evaluates.
    pub(crate) fn at(&self, scene: usize) -> &[Program] {
        self.scalar(scene).map_or_else(
            || self.rgb_at(scene).map_or(&[][..], |rgb| rgb),
            std::slice::from_ref,
        )
    }

    /// Whether `scene` evaluates input `slot`. The opacity of a bound input that no
    /// expression reads never hides the result.
    pub(crate) fn reads(&self, scene: usize, slot: u8) -> bool {
        self.at(scene)
            .iter()
            .flat_map(Program::insns)
            .any(|i| matches!(i.op, rg_expr::Op::Band { input_idx, .. } if input_idx == slot))
    }

    /// The program of `scene`. Histograms are scalar-only; RGB queries never configure one.
    pub(crate) fn scalar(&self, scene: usize) -> Option<&Program> {
        match self {
            Self::SceneScalar(programs) => programs.get(scene),
            Self::Scalar(p) | Self::Composite { value: p, .. } => Some(p),
            Self::Rgb { .. } | Self::SceneRgb { .. } => None,
            #[cfg(feature = "stencils")]
            Self::Spatial(_) => None,
        }
    }

    /// True for scalar programs (including spatial stencils) eligible for native viewport analytics.
    #[cfg(feature = "stencils")]
    pub(crate) fn is_scalar_analytics(&self) -> bool {
        match self {
            Self::Scalar(_)
            | Self::SceneScalar(_)
            | Self::Composite { .. }
            | Self::Spatial(_) => true,
            Self::Rgb { .. } | Self::SceneRgb { .. } => false,
        }
    }

    pub(crate) fn max_inputs(&self, scene: usize) -> usize {
        match self {
            Self::Scalar(_) | Self::SceneScalar(_) => self
                .scalar(scene)
                .map_or(usize::MAX, |p| usize::from(p.num_inputs())),
            Self::Composite { value, op } => usize::from(value.num_inputs())
                .max(op.key().map_or(0, |k| usize::from(k.num_inputs()))),
            Self::Rgb { .. } | Self::SceneRgb { .. } => {
                self.rgb_at(scene).map_or(usize::MAX, |rgb| {
                    rgb.iter()
                        .map(|p| p.num_inputs() as usize)
                        .max()
                        .unwrap_or(0)
                })
            }
            #[cfg(feature = "stencils")]
            Self::Spatial(sp) => usize::from(sp.num_inputs()),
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
/// one scene fit ([`rg_mosaic::MosaicFit`]) or a couple of tiles of masks
/// ([`rg_mosaic::MosaicMasks`]), returning `Action::Yield` in between, so no
/// single poll grows with the number of overlapping scenes.
pub(crate) enum StagedView {
    Mosaic(rg_mosaic::MosaicPlanner),
    Camera(rg_plan::NativeView),
}

/// The tiles of a paged view as its installed manifest left them. The ledger
/// decides after planning: a view that rebuilt the pool holds none of the
/// tiles the submit-time `have` listed.
pub(crate) struct PagedTiles {
    /// Independently funded coarsest level, admitted before refinement.
    pub root_ifd: Option<u16>,
    /// Tiles streamed besides the visible ones (each shares an incomplete
    /// page with one of them), with manifest tile ids after theirs.
    pub extra: Vec<rg_plan::NativeTileSpec>,
    /// Tiles that need no display strip: complete, or with every page left unmapped.
    pub settled: BTreeSet<TileCoord>,
}

/// Everything scoped to one planning attempt: the target (with its residency
/// `have`, camera and scenes), staged geometry, and intermediate planning
/// scratch. Replaced wholesale on `restart_stale_plan()`, and dropped (with
/// deferred `pack_actions` moved into `RunState`) when the query starts running.
pub(crate) struct PlanStage {
    pub(crate) target: Target,
    /// Geometry already published as `NativeView` whose analytics masks and
    /// schedule are built on the following poll (two-phase planning).
    pub(crate) staged: Option<StagedView>,
    /// The paged scene fit of a single view or composite, between two polls.
    pub(crate) fit: rg_plan::SceneFit,
    /// Analytics masks of the first tiles of a staged single view.
    pub(crate) masks: Vec<ClipMask>,
    /// Manifest tile id -> display rows the host already holds: a partial
    /// prefix to resume, or the full height of a complete texture whose words
    /// the host supplies for viewport analytics.
    pub(crate) retained_rows: BTreeMap<u32, u32>,
    /// What the page pool asks of a paged view (Manifest v4); `None` for a
    /// non-paged view.
    pub(crate) paged: Option<PagedTiles>,
    /// Visible scenes still awaiting admission. Some(0) marks the full second wave.
    pub(crate) deferred_scenes: Option<usize>,
    pub(crate) mosaic_extra: Vec<(usize, bool, NativeTileSpec)>,
    /// Raw band work of a published mosaic, or of a single view with masks left to clip.
    pub(crate) mosaic_raw_work: Option<Vec<crate::band_pool::BandWork>>,
    pub(crate) pack_actions: VecDeque<Action>,
    pub(crate) pack_plan_error: Option<PlanError>,
}

impl PlanStage {
    pub(crate) fn new(target: Target) -> Self {
        Self {
            target,
            staged: None,
            fit: Default::default(),
            masks: Vec::new(),
            retained_rows: BTreeMap::new(),
            paged: None,
            deferred_scenes: None,
            mosaic_extra: Vec::new(),
            mosaic_raw_work: None,
            pack_actions: VecDeque::new(),
            pack_plan_error: None,
        }
    }
}

/// Reason an active query is torn down and replayed under its original `QueryId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplayCause {
    /// A packed TIFF source's validator or geometry disagreed with the server.
    StalePack { source: SourceId },
    /// A speculative or tee-replayed source's validator changed on the server.
    SpeculativeValidatorChanged { source: SourceId },
    /// A speculative stream failed to decode or terminated early; retry against fresh bytes.
    /// The server revision is unchanged: only the failed `key` (when known) and
    /// the cancelled query's in-flight blocks are dropped.
    SpeculativeStreamFailed {
        source: SourceId,
        key: Option<BlockKey>,
    },
    /// A packed Zarr shard's validator or size disagreed with the server.
    StaleZarrShard { source: SourceId },
}

impl ReplayCause {
    pub(crate) fn source(self) -> SourceId {
        match self {
            Self::StalePack { source }
            | Self::SpeculativeValidatorChanged { source }
            | Self::SpeculativeStreamFailed { source, .. }
            | Self::StaleZarrShard { source } => source,
        }
    }

    /// Revision-changed causes: the source's on-server bytes or metadata may
    /// differ, so every derived cache (remote JPEG tables, GPU residency pages,
    /// submit-time `have` / `pixels.opaque`) is invalidated for it.
    ///
    /// Same-revision causes (a transient stream failure) keep all of that and
    /// drop only the failed stream's own state.
    pub(crate) fn revision_changed(self) -> bool {
        match self {
            Self::StalePack { .. }
            | Self::SpeculativeValidatorChanged { .. }
            | Self::StaleZarrShard { .. } => true,
            Self::SpeculativeStreamFailed { .. } => false,
        }
    }
}

/// Complete snapshot of an active query captured *before* teardown so it can
/// be restarted under its original `QueryId` with preserved calibration.
pub(crate) struct ReplayRequest {
    pub(crate) id: QueryId,
    pub(crate) inputs: Vec<InputBinding>,
    pub(crate) program: QueryProgram,
    pub(crate) output: OutputSpec,
    pub(crate) resample: ResampleMode,
    pub(crate) target: Target,
    pub(crate) calibration: (Vec<Program>, Vec<Program>),
    pub(crate) missing_shards: u64,
}

impl ReplayRequest {
    /// Drop cached residency evidence for `source` uniformly across all targets.
    pub(crate) fn invalidate_source(&mut self, source: SourceId) {
        match &mut self.target {
            Target::Native { have, .. } | Target::Camera { have, .. } => have.clear(),
            #[cfg(feature = "pixel-grid")]
            Target::Pixel { have, .. } => have.clear(),
            Target::Mosaic { have, pixels, .. } => {
                have.retain(|bindings, _| !bindings.iter().any(|b| b.source == source));
                pixels
                    .opaque
                    .retain(|bindings, _| !bindings.iter().any(|b| b.source == source));
            }
            _ => {}
        }
    }
}

/// Per-run reductions. Replay creates a fresh accumulator from the target.
pub(crate) enum Analytics {
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    Analysis(Box<analysis::Analysis>),
    /// No histogram requested.
    None,
    /// Per-unit partials, merged in unit order at completion.
    Window(BTreeMap<UnitId, Histogram>),
    /// Clip-masked per-tile analytics (camera and mosaic queries).
    Native(NativeHistogram),
}

impl Analytics {
    pub(crate) fn native(&self) -> Option<&NativeHistogram> {
        match self {
            Self::Native(h) => Some(h),
            _ => None,
        }
    }

    pub(crate) fn record_partial(&mut self, unit: UnitId, hist: Histogram) {
        match self {
            Self::Window(partials) => {
                partials.insert(unit, hist);
            }
            Self::None => *self = Self::Window(BTreeMap::from([(unit, hist)])),
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            Self::Analysis(_) => unreachable!(),
            Self::Native(_) => unreachable!("native analytics record per tile strips"),
        }
    }
}

/// State that exists only once a plan is installed.
pub(crate) struct RunState {
    pub(crate) series_slots: Vec<rg_plan::SeriesSlot>,
    pub(crate) plan: Plan,
    pub(crate) peak_band_streams: usize,
    pub(crate) units: UnitTable,
    pub(crate) analytics: Analytics,
    /// Partial-order mosaic admission with dynamic coverage early-cancellation.
    pub(crate) frontier: Option<MosaicFrontier>,
    /// Mosaic scenes, kept to key the validity cache from completed tiles.
    pub(crate) scenes: Arc<[MosaicScene]>,
    /// Which units admission may currently consider.
    pub(crate) admission: Admission,
    page_waiters: BTreeMap<u32, Vec<usize>>,
    evidence_revision: u64,
    await_page_evidence: bool,
    /// This plan's own range-coalescing rules. The engine's `composite_*` copies describe
    /// the published view, which another query may be displaying.
    pub(crate) mask_only: bool,
    pub(crate) key_first: bool,
    /// Deferred manifest / stretch actions held until packed source identity is confirmed.
    pub(crate) pack_actions: VecDeque<Action>,
    #[cfg(feature = "stencils")]
    pub(crate) stencil_cursor: Option<Box<crate::stencil::StencilCursor>>,
}

/// Admission gate over the coarse underlay prefix of a plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admission {
    /// Only units before `end` (exclusive) are admitted until they resolve.
    Underlay { end: usize },
    /// The underlay is fully admitted; fine units may overlap its last body.
    #[allow(dead_code)]
    UnderlayPipelined { end: usize },
    /// No underlay gate: every unit is admissible.
    Open,
}

impl Admission {
    pub(crate) fn from_underlay(end: usize) -> Self {
        if end == 0 {
            Self::Open
        } else {
            Self::Underlay { end }
        }
    }

    /// Coarse prefix length tracked by the unit table.
    fn coarse_end(self) -> usize {
        match self {
            Self::Underlay { end } | Self::UnderlayPipelined { end } => end,
            Self::Open => 0,
        }
    }
}

/// Cold-start state of the foreground fetch schedule of one query. A first-paint
/// split is a property of the split block's feed, not of this state, and a head
/// start is the first GET's `FetchPhase::AwaitingHeaders`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warmup {
    /// No foreground GET dispatched yet.
    Cold,
    /// At least one foreground GET has been dispatched.
    Warm,
}

impl Warmup {
    /// True until the first foreground GET leaves the scheduler.
    pub(crate) fn is_cold(self) -> bool {
        self == Self::Cold
    }
}

impl RunState {
    /// Build the unit table. Units start `Eligible` unless a frontier gates
    /// them; the frontier's initial releases are drained here.
    pub(crate) fn new(
        plan: Plan,
        analytics: Analytics,
        mut frontier: Option<MosaicFrontier>,
        scenes: Arc<[MosaicScene]>,
        admission: Admission,
        ordered: bool,
    ) -> Self {
        debug_assert!(
            plan.units
                .iter()
                .enumerate()
                .all(|(i, u)| u.id.0 as usize == i),
            "unit ids are plan positions"
        );
        let mut units = UnitTable::for_plan(&plan, ordered, admission.coarse_end());
        match &mut frontier {
            Some(f) => {
                for pos in f.take_released() {
                    units.transition(pos, UnitState::Eligible);
                }
                // Coarse units the frontier holds back never gate the fine stage.
                units.deferred_coarse = (0..units.coarse)
                    .filter(|&pos| units.state(pos) == UnitState::Gated)
                    .collect();
            }
            None => {
                for pos in 0..plan.units.len() {
                    units.transition(pos, UnitState::Eligible);
                }
            }
        }
        let mut peak_band_streams = 0;
        if !units.liveness.ring_starts.is_empty() {
            // A full GET parks between bands. Only lifetimes spanning the
            // same unit demand simultaneous transport slots; a tall export
            // can recycle those slots for each disjoint set of tiles.
            let mut changes = BTreeMap::<usize, isize>::new();
            for block in plan.blocks.values() {
                if let (Some(first), Some(last)) =
                    (block.use_positions.first(), block.use_positions.last())
                {
                    *changes.entry(*first).or_default() += 1;
                    *changes.entry(last + 1).or_default() -= 1;
                }
            }
            let mut live = 0;
            for delta in changes.into_values() {
                live += delta;
                peak_band_streams = peak_band_streams.max(live as usize);
            }
        }
        Self {
            series_slots: Vec::new(),
            peak_band_streams,
            plan,
            units,
            analytics,
            frontier,
            scenes,
            admission,
            page_waiters: BTreeMap::new(),
            evidence_revision: 0,
            await_page_evidence: true,
            mask_only: false,
            key_first: false,
            pack_actions: VecDeque::new(),
            #[cfg(feature = "stencils")]
            stencil_cursor: None,
        }
    }

    /// Page discovery precedes admission. Match the graph built for a known hole.
    pub(crate) fn remove_sparse_block(&mut self, key: BlockKey) {
        let block = self.plan.blocks.remove(&key).expect("resolved block");
        self.plan.block_to_units.remove(&key);
        self.units.liveness.uses.remove(&key);
        for pos in block.use_positions {
            self.units.liveness.unit_keys[pos].remove(&key);
            let unit = &mut self.plan.units[pos];
            if let rg_plan::UnitKind::Fused { reads, .. } = &mut unit.kind {
                let mut start = 0;
                for (_, _, range) in reads {
                    let kept = unit.deps[range.clone()]
                        .iter()
                        .filter(|d| d.block != key)
                        .count();
                    *range = start..start + kept;
                    start += kept;
                }
            }
            unit.deps.retain(|d| d.block != key);
            if let Some(rg_plan::SeriesSlot::Covered(points)) = self.series_slots.get_mut(pos) {
                for point in points.iter_mut().flatten() {
                    if point.block.is_some_and(|read| read.key == key) {
                        point.block = None;
                    }
                }
            }
        }
    }

    /// Executed plus dynamically cancelled units.
    pub(crate) fn resolved_units(&self) -> usize {
        self.units.resolved
    }

    /// True once every unit of a non-empty coarse prefix executed or was cancelled.
    /// Unlike `resolved_coarse`, unaffected by tail pipelining.
    pub(crate) fn coarse_covered(&self) -> bool {
        self.units.coarse > 0 && self.units.resolved_coarse == self.units.coarse
    }

    /// Executed or cancelled units of the coarse prefix, counting those of
    /// tiles that waited on coverage evidence when the frontier was built: a
    /// coarse tile waiting on an upper coarse tile, or released when that
    /// witness fails, must not cost the fine stage a round trip. Released, it
    /// is still admitted ahead of every non-resident fine unit (lowest eligible
    /// position first); a cached (resident) fine unit that is eligible may run
    /// ahead of it while physical ranges are queued.
    pub(crate) fn resolved_coarse(&self) -> usize {
        match self.admission {
            Admission::Underlay { .. } => {
                self.units.resolved_coarse + self.units.deferred_coarse.len()
            }
            Admission::UnderlayPipelined { .. } | Admission::Open => 0,
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        #[cfg(feature = "stencils")]
        if self.stencil_cursor.is_some() {
            return false;
        }
        self.resolved_units() == self.plan.units.len()
    }
}

/// Minimum visible scene count to activate 2-wave progressive mosaic admission.
/// Small mosaics (e.g. `tahoe` with ~8–12 scenes) load all headers quickly and
/// run as a single wave without an extra manifest transition.
pub(crate) const PROGRESSIVE_MIN_SCENES: usize = 16;

/// Minimum contiguous top-most visible scenes whose headers must be ready before
/// launching Wave 1. Because Wave 1 is strictly a top suffix in painter order,
/// Wave 2 scenes can never paint on top of Wave 1 pixels.
pub(crate) const PROGRESSIVE_WAVE1_SCENES: usize = 8;

/// Explicit 2-wave progressive admission state for large cold mosaics.
pub(crate) enum ProgressiveMosaic {
    /// Wave 1 is planning or running on the contiguous ready top suffix while
    /// remaining scenes' headers continue loading in parallel. Once Wave 1
    /// drains and all remaining headers are ready, the query transitions to
    /// `full_target` (Wave 2) under the same `QueryId`.
    Wave1 { full_target: Box<Target> },
}

pub(crate) enum QueryPhase {
    /// Accepted; waiting for source metadata before planning begins.
    Discovering(Target),
    Planning(PlanStage),
    Running(Box<RunState>),
    /// Terminal: reported by the next poll, then the query is torn down.
    Failed(ExecError),
}

impl QueryPhase {
    pub(crate) fn run(&self) -> Option<&RunState> {
        match self {
            Self::Running(run) => Some(run),
            _ => None,
        }
    }

    pub(crate) fn run_mut(&mut self) -> Option<&mut RunState> {
        match self {
            Self::Running(run) => Some(run),
            _ => None,
        }
    }

    pub(crate) fn planning_mut(&mut self) -> Option<&mut PlanStage> {
        match self {
            Self::Planning(stage) => Some(stage),
            _ => None,
        }
    }

    pub(crate) fn is_planning(&self) -> bool {
        matches!(self, Self::Discovering(_) | Self::Planning(_))
    }
}

pub(crate) struct ActiveQuery {
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    pub(crate) analysis_bytes: usize,
    #[cfg(feature = "stencils")]
    pub(crate) stencil_charged: usize,
    /// Issued local spans inherited at submission. Keep this plan's own
    /// admission waves independent of the order their responses arrive in.
    inherited_spans: Vec<FetchId>,
    /// The view this query will publish (view queries only). Planning fills in
    /// its levels; [`Engine::prepare_plan`] swaps it into `last_rendered`.
    pub(crate) rendered: Option<Rendered>,
    /// A composite plan that passed pending page collection and `simulate_min`; its
    /// state installs when the plan publishes.
    pub(crate) composite_install: Option<CompositeInstall>,
    /// True after planning finishes when publishing `rendered` and
    /// `composite_install` is deferred pending packed-source identity checks.
    pub(crate) pending_publish: bool,
    /// True once this query has published its `rendered` view to `last_rendered`.
    pub(crate) published: bool,
    pub(crate) accumulators: composite::AccPool,
    pub(crate) directory: directory::PendingReads,
    pub(crate) staged_shards: zarr::StagedShards,
    pub(crate) codec_headers: crate::codec_headers::CodecHeaders,
    pub(crate) id: QueryId,
    pub(crate) inputs: Vec<InputBinding>,
    pub(crate) program: QueryProgram,
    pub(crate) output: OutputSpec,
    /// Fair HTTP slots across the scenes of a mosaic query.
    pub(crate) mosaic_slots: Option<MosaicSlots>,
    pub(crate) resample: ResampleMode,
    /// Keep room for one runnable output while admitting physical blocks. Reset when this
    /// group drains. Tokens held by the caller are charged separately in arena_used.
    pub(crate) largest_admitted_output: usize,
    pub(crate) prioritize_levels: bool,
    pub(crate) physical_offsets: BTreeSet<(SourceId, rg_core::ObjectId, u64)>,
    pub(crate) stats: QueryStats,
    /// Scheduler cold-start state; the scheduler never reads `stats`.
    pub(crate) warmup: Warmup,
    /// Host clock at submission, when the host supplies one.
    pub(crate) submitted_ms: Option<f64>,
    /// The ledger generation the submitted `have` / opaque evidence came from.
    pub(crate) residency_gen: ResidencyGeneration,
    pub(crate) retry_target: Option<Target>,
    pub(crate) retrying_pack: bool,
    pub(crate) series_programs: Vec<Program>,
    pub(crate) is_view: bool,
    pub(crate) is_probe: bool,
    pub(crate) overview: Option<overview::Cursor>,
    pub(crate) progressive: Option<ProgressiveMosaic>,
    pub(crate) phase: QueryPhase,
}

impl ActiveQuery {
    pub(crate) fn charged(&self) -> usize {
        let bytes = self.accumulators.charged() + self.codec_headers.charged;
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        let bytes = bytes + self.analysis_bytes;
        #[cfg(feature = "stencils")]
        let bytes = bytes + self.stencil_charged;
        bytes
    }

    pub(crate) fn plan(&self) -> Option<&Plan> {
        self.phase.run().map(|r| &r.plan)
    }

    pub(crate) fn is_failed(&self) -> bool {
        matches!(self.phase, QueryPhase::Failed(_))
    }

    /// Enter the terminal failed phase, dropping any planning or run state.
    pub(crate) fn fail(&mut self, err: ExecError) {
        if let Some(c) = &mut self.overview {
            c.waiting = false;
        }
        self.phase = QueryPhase::Failed(err);
    }

    #[cfg(test)]
    pub(crate) fn install_plan(&mut self, plan: Plan, frontier: Option<MosaicFrontier>) {
        let run = RunState::new(
            plan,
            Analytics::None,
            frontier,
            Arc::default(),
            Admission::Open,
            true,
        );
        self.phase = QueryPhase::Running(Box::new(run));
    }

    #[cfg(test)]
    pub(crate) fn is_resident(&self, pos: usize) -> bool {
        self.phase.run().unwrap().units.resident.contains(&pos)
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
    /// Coarse-prefix units a frontier gated at plan installation and that
    /// have not resolved since (see [`RunState::resolved_coarse`]).
    deferred_coarse: BTreeSet<usize>,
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
    /// Admitted (not yet executed) units depending on the block.
    pins: u32,
}

/// Remaining uses and pins of every planned block. Only [`UnitTable::transition`]
/// mutates it (`Admitted` pins, `Done` unpins, `Done` and `Skipped` consume a
/// use), so block residency, admission and GET truncation all read one count.
#[derive(Default)]
pub(crate) struct Liveness {
    unit_keys: Vec<BTreeSet<BlockKey>>,
    uses: BTreeMap<BlockKey, Uses>,
    /// Ordered multiset of outstanding row starts for each ring.
    ring_starts: BTreeMap<BlockKey, BTreeMap<u32, usize>>,
    unit_rows: BTreeMap<usize, Vec<(BlockKey, u32)>>,
}

impl Liveness {
    fn new(plan: &Plan) -> Self {
        let mut ring_starts = BTreeMap::<_, BTreeMap<u32, usize>>::new();
        let mut unit_rows = BTreeMap::<_, Vec<_>>::new();
        for b in plan
            .blocks
            .values()
            .filter(|b| b.storage != rg_plan::BlockStorage::Whole)
        {
            for &pos in &b.use_positions {
                let start = plan.units[pos]
                    .deps
                    .iter()
                    .filter(|d| d.block == b.key)
                    .map(|d| d.row_start)
                    .min()
                    .expect("planned use");
                *ring_starts
                    .entry(b.key)
                    .or_default()
                    .entry(start)
                    .or_default() += 1;
                unit_rows.entry(pos).or_default().push((b.key, start));
            }
        }
        Self {
            ring_starts,
            unit_rows,
            unit_keys: plan.units.iter().map(|u| u.block_keys()).collect(),
            uses: plan
                .blocks
                .iter()
                .map(|(&k, p)| {
                    (
                        k,
                        Uses {
                            remaining: p.total_uses,
                            ..Uses::default()
                        },
                    )
                })
                .collect(),
        }
    }

    pub(crate) fn row_floor(&self, key: &BlockKey) -> Option<u32> {
        self.ring_starts.get(key)?.keys().next().copied()
    }

    /// Unexecuted, uncancelled uses of `key`.
    pub(crate) fn remaining(&self, key: &BlockKey) -> u32 {
        self.uses.get(key).map_or(0, |u| u.remaining)
    }

    /// Admitted, not yet executed units depending on `key`.
    pub(crate) fn pins(&self, key: &BlockKey) -> u32 {
        self.uses.get(key).map_or(0, |u| u.pins)
    }

    /// Every consumer of the block was cancelled. A block that fed an executed
    /// unit stays live until its GET is validated, even at zero remaining uses.
    pub(crate) fn cancelled(&self, key: &BlockKey) -> bool {
        self.uses
            .get(key)
            .is_some_and(|u| u.remaining == 0 && u.executed == 0)
    }

    fn pin(&mut self, pos: usize) {
        for key in self.unit_keys.get(pos).into_iter().flatten() {
            if let Some(u) = self.uses.get_mut(key) {
                u.pins += 1;
            }
        }
    }

    fn consume(&mut self, pos: usize, executed: bool) {
        if let Some(rows) = self.unit_rows.remove(&pos) {
            for (key, row) in rows {
                let starts = self.ring_starts.get_mut(&key).unwrap();
                let n = starts.get_mut(&row).unwrap();
                *n -= 1;
                if *n == 0 {
                    starts.remove(&row);
                }
            }
        }
        let Some(keys) = self.unit_keys.get(pos) else {
            return;
        };
        for key in keys {
            if let Some(u) = self.uses.get_mut(key) {
                u.remaining = u.remaining.saturating_sub(1);
                u.executed += u32::from(executed);
                if executed {
                    debug_assert!(u.pins > 0, "an executed unit was pinned");
                    u.pins -= 1;
                }
            }
        }
    }
}

impl Default for UnitTable {
    fn default() -> Self {
        Self::new(0, false, 0)
    }
}

impl rg_mosaic::StripProgress for UnitTable {
    fn strips_left(&self, tile_id: u32) -> u32 {
        UnitTable::strips_left(self, tile_id)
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
            deferred_coarse: BTreeSet::new(),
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
            .map(|u| {
                u.native_tile()
                    .filter(|_| {
                        !matches!(
                            u.kind,
                            UnitKind::Native {
                                output: rg_plan::NativeOutput::Band { .. },
                                ..
                            }
                        )
                    })
                    .map(|t| t.tile_id)
            })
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

    /// Replaying a lost decoder invalidates queued work until its rows return.
    pub(crate) fn wait_for_replay(&mut self, pos: usize) {
        self.resident.remove(&pos);
        if self.state[pos] == UnitState::Ready {
            self.ready.retain(|&p| p != pos);
            self.state[pos] = UnitState::Admitted;
        }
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
            let legal = matches!(
                (from, step),
                (Gated, Eligible)
                    | (Eligible, Admitted)
                    | (Admitted, Ready)
                    | (Ready, Done)
                    | (Gated, Skipped)
            );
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
                    | (Eligible, Skipped)
                    | (Eligible, Gated)
                    | (Eligible, Admitted)
                    | (Admitted, Ready)
                    | (Admitted, Done) // direct bitmap upload needs no CPU ready queue
                    | (Ready, Done)
            ),
            "illegal unit transition {from:?} -> {to:?} at {pos}"
        );
        self.state[pos] = to;
        match to {
            Gated => {
                self.eligible.remove(&pos);
                self.resident.remove(&pos);
            }
            Eligible => {
                self.eligible.insert(pos);
            }
            Admitted => {
                self.eligible.remove(&pos);
                self.resident.remove(&pos);
                self.liveness.pin(pos);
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
                if from == Eligible {
                    self.eligible.remove(&pos);
                    self.resident.remove(&pos);
                }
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
                self.deferred_coarse.remove(&pos);
            }
        }
    }
}

/// Every dependency has delivered its rows.
pub(crate) fn deps_ready(
    blocks: &BTreeMap<BlockKey, CachedBlock>,
    unit: &rg_plan::PlannedUnit,
) -> bool {
    unit.deps.iter().all(|dep| {
        blocks.get(&dep.block).is_some_and(|cb| {
            let rows = cb.state.retained_rows();
            rows.start <= dep.row_start && rows.end >= dep.row_end
        })
    })
}

fn descriptor(pb: &rg_plan::PlannedBlock) -> CoalescedBlock {
    CoalescedBlock {
        object: pb.object,
        key: pb.key,
        offset: pb.offset,
        len: pb.compressed_len,
    }
}

fn late_join_gap_cap(
    link: &rg_transport::LinkPolicy,
    network: &rg_transport::Network,
    default_gap: u64,
    source: SourceId,
) -> u64 {
    match link.schedule() {
        rg_transport::Schedule::Fixed { max_gap_bytes } => max_gap_bytes,
        rg_transport::Schedule::CostBased => {
            network.late_join_gap_bytes(source).unwrap_or(default_gap)
        }
    }
}

// Source replacement invalidates its fetches and object pins. Within that
// lifetime, response_begin checks the same validator for every subscriber.
// Recheck cursor and existence at admission: the GET can finish or be
// cancelled while the plan is being built.
fn covering_fetch(
    fetches: &FetchTable,
    inherited: &[FetchId],
    pb: &rg_plan::PlannedBlock,
    max_gap_bytes: u64,
) -> Option<FetchId> {
    if pb.delivery != rg_plan::Delivery::Range
        || pb.storage != rg_plan::BlockStorage::Whole
        || pb.fill.is_some()
    {
        return None;
    }
    let block = descriptor(pb);
    inherited
        .iter()
        .copied()
        .filter_map(|id| {
            let gap = fetches
                .get(&id)?
                .eligible_subscribe_gap(block, max_gap_bytes)?;
            Some((id, gap))
        })
        .min_by_key(|&(id, gap)| (gap, id))
        .map(|(id, _)| id)
}

impl Engine {
    /// Install per-scene value and key calibrations before the submitted stack begins planning.
    /// Empty vectors retain the shared program. A malformed set fails the pending query.
    fn set_scene_programs(&mut self, values: Vec<Program>, keys: Vec<Program>) {
        let Some(q) = self.query.as_mut() else { return };
        let QueryPhase::Discovering(target) = &q.phase else {
            return;
        };
        let is_series = matches!(target, Target::PointSeries { .. });
        let scenes = match target {
            Target::PointSeries { scenes, .. }
            | Target::Composite { scenes, .. }
            | Target::Mosaic { scenes, .. } => scenes,
            _ => {
                q.fail(ExecError::InvalidInputs);
                return;
            }
        };
        let valid = |programs: &[Program]| {
            programs.is_empty()
                || programs.len() == scenes.len()
                    && programs
                        .iter()
                        .zip(scenes.iter())
                        .all(|(p, s)| usize::from(p.num_inputs()) <= s.inputs.len())
        };
        if !valid(&values)
            || !valid(&keys)
            || (!keys.is_empty()
                && !matches!(
                    q.program,
                    QueryProgram::Composite {
                        op: CompositeOp::BestByKey { .. },
                        ..
                    }
                ))
        {
            q.fail(ExecError::InvalidInputs);
            return;
        }
        if is_series {
            q.series_programs = values;
        } else if let Some(rendered) = q.rendered.as_mut() {
            rendered.scene_programs = values;
            rendered.scene_keys = keys;
        }
    }

    /// A metadata probe or point-series drill retains the preceding render's warm inspection context.
    /// Only a restarted stack takes ownership of that stack's calibration.
    pub(super) fn take_replay_calibration(
        &mut self,
        target: &Target,
    ) -> (Vec<Program>, Vec<Program>) {
        match target {
            Target::PointSeries { .. } => (
                self.query
                    .as_mut()
                    .map(|q| std::mem::take(&mut q.series_programs))
                    .unwrap_or_default(),
                Vec::new(),
            ),
            Target::Composite { .. } | Target::Mosaic { .. } => self
                .query
                .as_mut()
                .and_then(|q| q.rendered.as_mut())
                .map(|r| {
                    (
                        std::mem::take(&mut r.scene_programs),
                        std::mem::take(&mut r.scene_keys),
                    )
                })
                .unwrap_or_default(),
            _ => (Vec::new(), Vec::new()),
        }
    }

    /// Capture the active query's replay snapshot (including calibration) *before* teardown.
    fn capture_replay_request(
        &mut self,
        source: SourceId,
        consume_target: bool,
    ) -> Option<ReplayRequest> {
        let (id, inputs, program, output, resample, target, missing_shards) = {
            let q = self.query.as_mut()?;
            if !q.inputs.iter().any(|b| b.source == source) {
                return None;
            }
            let target = if consume_target {
                q.retry_target.take()?
            } else {
                q.retry_target.clone()?
            };
            (
                q.id,
                q.inputs.clone(),
                q.program.clone(),
                q.output.clone(),
                q.resample,
                target,
                q.stats.missing_shards,
            )
        };
        let calibration = self.take_replay_calibration(&target);
        Some(ReplayRequest {
            id,
            inputs,
            program,
            output,
            resample,
            target,
            calibration,
            missing_shards,
        })
    }

    /// Unified replay state transition for stale packed TIFFs, speculative
    /// validator changes / stream failures, and stale packed Zarr shards.
    ///
    /// Always captures [`ReplayRequest`] (including per-scene calibration)
    /// *before* teardown, invalidates residency uniformly across `Target`
    /// variants, tears down the active query/source cleanly, and restarts
    /// under the original [`QueryId`].
    pub(crate) fn replay_active_query(&mut self, cause: ReplayCause) -> Result<bool, ExecError> {
        let source = cause.source();
        // A pack retry verifies remaining packed participants before planning.
        // More than one stale entry can therefore fall back within the same restart.
        if matches!(cause, ReplayCause::StalePack { .. })
            && self.query.as_ref().is_some_and(|q| {
                q.retrying_pack
                    && matches!(q.phase, QueryPhase::Discovering(_))
                    && q.inputs.iter().any(|input| input.source == source)
            })
        {
            self.sources.remove(source);
            self.invalidate_source_state(source);
            self.sources.want_parse(source);
            return Ok(true);
        }

        if matches!(cause, ReplayCause::StaleZarrShard { .. })
            && !self
                .query
                .as_ref()
                .is_some_and(|q| q.inputs.iter().any(|i| i.source == source))
        {
            self.invalidate_source_state(source);
            return Ok(false);
        }

        // A claimed surface cannot be replayed, but the changed revision
        // must still be retired before the next query can reuse its state.
        if let Some(q) = &self.query
            && q.overview.as_ref().is_some_and(|c| c.delivered)
            && q.inputs.iter().any(|i| i.source == source)
        {
            // Roll back any undelivered manifest before invalidation can
            // cancel its owner and swallow the terminal failure.
            self.clear_pending_manifests();
            self.residency.rollback();
            if let ReplayCause::SpeculativeStreamFailed { key, .. } = cause {
                self.drop_failed_stream(key);
            } else {
                if !matches!(cause, ReplayCause::StaleZarrShard { .. }) {
                    self.sources.remove(source);
                }
                self.invalidate_source_state(source);
            }
            self.query
                .as_mut()
                .expect("active overview")
                .fail(ExecError::DecodeProtocol("source changed during overview"));
            return Ok(true);
        }
        let consume_target = matches!(
            cause,
            ReplayCause::StalePack { .. } | ReplayCause::StaleZarrShard { .. }
        );
        let request = self.capture_replay_request(source, consume_target);

        if matches!(cause, ReplayCause::StaleZarrShard { .. }) && request.is_none() {
            return Err(ExecError::DecodeProtocol(
                "shard changed during live replay",
            ));
        }

        let Some(mut req) = request else {
            match cause {
                ReplayCause::StalePack { .. } => {
                    self.sources.remove(source);
                    self.source_replaced(source);
                }
                ReplayCause::SpeculativeValidatorChanged { .. } => {
                    self.sources.remove(source);
                    self.invalidate_source_state(source);
                    if self
                        .query
                        .as_ref()
                        .is_some_and(|q| q.inputs.iter().any(|b| b.source == source))
                    {
                        self.sources.want_parse(source);
                    }
                }
                ReplayCause::SpeculativeStreamFailed { key, .. } => {
                    self.drop_failed_stream(key);
                }
                ReplayCause::StaleZarrShard { .. } => {}
            }
            return Ok(false);
        };

        if cause.revision_changed() {
            req.invalidate_source(source);
        }

        match cause {
            ReplayCause::StalePack { .. } => {
                self.sources.remove(source);
                self.source_replaced(source);
                self.pending_actions.retain(|a| {
                    !matches!(
                        a,
                        Action::Failed { query, .. } | Action::ProvisionalStretch { query, .. }
                            if *query == req.id
                    )
                });
            }
            ReplayCause::SpeculativeValidatorChanged { .. } => {
                self.finish_query(QueryExit::Cancelled);
                self.sources.remove(source);
                self.invalidate_source_state(source);
            }
            ReplayCause::SpeculativeStreamFailed { key, .. } => {
                // Same revision: remote JPEG tables, GPU residency pages and
                // settled blocks stay valid. The cancel tears down the query's
                // fetches and orphaned in-flight blocks.
                self.drop_failed_stream(key);
                self.finish_query(QueryExit::Cancelled);
            }
            ReplayCause::StaleZarrShard { .. } => {
                self.finish_query(QueryExit::Cancelled);
                self.invalidate_source_state(source);
            }
        }

        self.start_query_with_id(
            req.id,
            req.inputs,
            req.program,
            req.output,
            req.resample,
            req.target,
            req.calibration,
        );

        match cause {
            ReplayCause::StalePack { .. } => {
                let q = self.query.as_mut().expect("restarted query");
                q.retrying_pack = true;
                q.retry_target = None;
                for input in &q.inputs {
                    self.sources.queue_identity(input.source);
                }
                self.sources.want_parse(source);
            }
            ReplayCause::StaleZarrShard { .. } => {
                self.native_stats.missing_shards = req.missing_shards;
                if let Some(q) = &mut self.query {
                    q.stats.missing_shards = req.missing_shards;
                }
            }
            ReplayCause::SpeculativeValidatorChanged { .. }
            | ReplayCause::SpeculativeStreamFailed { .. } => {}
        }

        Ok(true)
    }

    pub(crate) fn start_query(
        &mut self,
        inputs: Vec<InputBinding>,
        program: QueryProgram,
        output: OutputSpec,
        resample: ResampleMode,
        target: Target,
    ) -> QueryId {
        self.start_stack_query(
            inputs,
            program,
            output,
            resample,
            target,
            (Vec::new(), Vec::new()),
        )
    }

    pub(crate) fn start_stack_query(
        &mut self,
        inputs: Vec<InputBinding>,
        program: QueryProgram,
        output: OutputSpec,
        resample: ResampleMode,
        target: Target,
        calibration: (Vec<Program>, Vec<Program>),
    ) -> QueryId {
        let id = QueryId(self.next_query_id);
        self.next_query_id += 1;
        self.start_query_with_id(id, inputs, program, output, resample, target, calibration)
    }

    pub(crate) fn start_query_with_id(
        &mut self,
        id: QueryId,
        inputs: Vec<InputBinding>,
        program: QueryProgram,
        output: OutputSpec,
        resample: ResampleMode,
        target: Target,
        calibration: (Vec<Program>, Vec<Program>),
    ) -> QueryId {
        // The previous query settles (and a manifest that never reached the
        // host is undone) before the new one reads the ledger. Preserve
        // in-flight metadata fetches for sources still needed by this query.
        let keep_sources: BTreeSet<SourceId> = inputs.iter().map(|i| i.source).collect();
        self.detach_query_keeping(&keep_sources);
        self.run_incarnation = self.run_incarnation.wrapping_add(1);
        if self.residency_cancellation == Some(id) {
            self.residency_cancellation = None;
        }
        let retry_target = (self.prefetch.policy.enabled
            || inputs
                .iter()
                .any(|input| self.sources.packed(input.source) || self.is_zarr(input.source)))
        .then(|| target.clone());
        let mut target = target;
        let overview = overview::Cursor::new(&mut target, program.per_scene(), None);
        if overview.is_some() {
            self.residency.clear();
        }
        self.adopt_ledger_residency(&inputs, &program, &output, &mut target);

        // A complete residency hit needs neither TIFF metadata nor physical block bytes.
        let needs_sources = match &target {
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            Target::Analysis(_) => true,
            Target::Window { .. }
            | Target::Composite { .. }
            | Target::Camera { .. }
            | Target::Mosaic { .. }
            | Target::PointSeries { .. }
            | Target::Probe => true,
            #[cfg(feature = "pixel-grid")]
            Target::Pixel { .. } => true,
            Target::Native { tiles, have, .. } => {
                let resident: BTreeSet<_> = have.iter().copied().collect();
                tiles.iter().any(|t| !resident.contains(&t.coord()))
            }
        };
        if needs_sources {
            for inp in &inputs {
                if !self.sources.is_ready(inp.source) && !self.is_zarr(inp.source) {
                    self.sources.want_parse(inp.source);
                }
            }
        }
        let is_probe = matches!(target, Target::Probe);
        let is_view = !is_probe && !matches!(target, Target::PointSeries { .. });
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        let is_view = is_view && !matches!(target, Target::Analysis(_));
        let mut rendered = None;
        if is_view {
            self.prefetch.previous_complete = std::mem::take(&mut self.prefetch.current_complete);
            self.prefetch.previous_view = std::mem::take(&mut self.prefetch.recent);
            if !self.prefetch.previous_complete {
                self.prefetch.previous_view.clear();
            }
            if self.prefetch.forecast.is_some() {
                self.refresh_tile_priority();
            }
            self.prefetch.reset_scene_predictions();
            self.prefetch.native = matches!(
                target,
                Target::Camera { .. } | Target::Mosaic { .. } | Target::Native { .. }
            );
            #[cfg(feature = "pixel-grid")]
            if matches!(target, Target::Pixel { .. }) {
                self.prefetch.native = true;
            }
            self.prefetch.combined_grid = false;
            self.prefetch.resident_delta = match &target {
                Target::Native { have, .. } | Target::Camera { have, .. } => !have.is_empty(),
                #[cfg(feature = "pixel-grid")]
                Target::Pixel { have, .. } => !have.is_empty(),
                Target::Mosaic { have, .. } => have.values().any(|s| !s.is_empty()),
                _ => false,
            };
            let groups = match &target {
                Target::Mosaic { scenes, camera, .. } => scenes
                    .iter()
                    .map(|s| {
                        if s.intersects(*camera).unwrap_or(true) {
                            s.inputs.clone()
                        } else {
                            Vec::new()
                        }
                    })
                    .collect(),
                Target::Composite { scenes, .. } => {
                    scenes.iter().map(|s| s.inputs.clone()).collect()
                }
                _ => vec![inputs.clone()],
            };
            // Layers, levels, scene calibration, and composite readout state
            // of the displayed view stay until this query publishes its own
            // (see `publish_rendered`).
            rendered = Some(Rendered {
                overview: overview.is_some(),
                groups,
                program: program.clone(),
                levels: Vec::new(),
                scene_programs: Vec::new(),
                scene_keys: Vec::new(),
            });
        }
        let stats = QueryStats::default();
        self.arena.begin_query();

        self.native_stats = NativeStats::default();
        let per_scene = match &program {
            QueryProgram::SceneRgb { programs, .. } => Some(programs.len()),
            QueryProgram::SceneScalar(programs) => Some(programs.len()),
            _ => None,
        };
        let invalid = per_scene.is_some_and(|n| !matches!(&target, Target::Mosaic { scenes, .. } if n > 0 && scenes.len() == n))
            || match &target {
                Target::Mosaic { scenes, .. }
                | Target::Composite { scenes, .. }
                | Target::PointSeries { scenes, .. } => scenes.iter().enumerate().any(|(i, s)| {
                    s.inputs.is_empty()
                        || s.inputs.len() > 256
                        || s.inputs.len() < program.max_inputs(i)
                }),
                _ => inputs.len() < program.max_inputs(0) || inputs.len() > 256,
            };
        let mosaic_slots = match &target {
            Target::PointSeries { scenes, .. } => Some(MosaicSlots::series(scenes)),
            Target::Mosaic { scenes, camera, .. } | Target::Composite { scenes, camera, .. } => {
                Some(MosaicSlots::new(scenes, *camera))
            }
            _ => None,
        };
        // A manifest published for a superseded query is never delivered.
        self.clear_pending_manifests();
        let invalid_quantile = matches!(&program, QueryProgram::Composite {
            op: CompositeOp::Percentile(q), .. } if !(0.0..=1.0).contains(q));
        let phase = if invalid_quantile {
            QueryPhase::Failed(PlanError::InvalidComposite("percentile must be in [0, 1]").into())
        } else if invalid {
            QueryPhase::Failed(ExecError::InvalidInputs)
        } else {
            QueryPhase::Discovering(target)
        };
        // Reset per-fetch late-join gap budgets on every new query boundary,
        // including Draining/Speculative fetches that survived a clean completion.
        self.fetches.reset_late_join_gaps();
        // Decode workers own their streams and immutable descriptor lists.
        // Progress messages cannot deliver gap bytes to a planner decoder.
        let inherited_spans = self
            .fetches
            .iter()
            .filter_map(|(&id, f)| {
                (f.phase.is_issued() && f.shares().len() > 1 && !self.decode_pool.is_active(id))
                    .then_some(id)
            })
            .collect();
        self.completed_probe = Vec::new();
        self.query = Some(ActiveQuery {
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            analysis_bytes: 0,
            #[cfg(feature = "stencils")]
            stencil_charged: 0,
            inherited_spans,
            rendered,
            composite_install: None,
            pending_publish: false,
            published: false,
            accumulators: Default::default(),
            directory: Default::default(),
            staged_shards: BTreeMap::new(),
            codec_headers: Default::default(),
            id,
            inputs,
            program,
            output,
            resample,
            mosaic_slots,
            largest_admitted_output: 0,
            prioritize_levels: false,
            physical_offsets: BTreeSet::new(),
            stats,
            warmup: Warmup::Cold,
            submitted_ms: self.clock_ms,
            retry_target,
            retrying_pack: false,
            series_programs: Vec::new(),
            is_view,
            is_probe,
            residency_gen: self.residency.generation(),
            overview,
            progressive: None,
            phase,
        });
        for source in keep_sources {
            self.sources.touch(source);
        }
        self.trim_source_cache();
        if !calibration.0.is_empty() || !calibration.1.is_empty() {
            self.set_scene_programs(calibration.0, calibration.1);
        }
        if self
            .fetches
            .values()
            .any(rg_transport::Fetch::is_background)
        {
            if !self.query.as_ref().is_some_and(|q| {
                q.overview.is_some()
                    || q.inputs
                        .iter()
                        .any(|i| self.sources.needs_identity(i.source))
            }) && !self.sources.any_poll_needed()
                && self
                    .query
                    .as_ref()
                    .is_some_and(|q| q.inputs.iter().all(|i| !self.zarr.discovering(i.source)))
                && self.query.as_ref().is_some_and(|q| q.phase.is_planning())
            {
                match self.prepare_plan(1) {
                    StepOutcome::Pending {
                        manifest: Some(blob),
                        ..
                    } => {
                        self.publish_rendered();
                        self.pending_actions.push_back(blob);
                    }
                    StepOutcome::Planned { manifest } => {
                        self.commit_planned();
                        if let Some(blob) = manifest {
                            self.pending_actions.push_back(blob);
                        }
                    }
                    StepOutcome::Failed(err) => self.apply_step_failure(err),
                    _ => {}
                }
            }
            // A staged (geometry-only) query adopts in-flight ranges once its
            // plan exists, on the poll after its manifest.
            if self.query.as_ref().is_none_or(|q| match &q.phase {
                QueryPhase::Planning(stage) => stage.staged.is_none(),
                _ => true,
            }) && let Err(err) = self.reconcile_planned_ranges()
            {
                self.query.as_mut().unwrap().fail(err);
            }
        }
        id
    }

    /// Give an unread gap a chance to acquire a real, arena-charged decoder
    /// before a replacement discards the last original share's GET.
    pub(super) fn reconcile_planned_ranges(&mut self) -> Result<(), ExecError> {
        self.reclaim_ranges();
        if let Some(q) = self.query.as_ref()
            && !q.inherited_spans.is_empty()
            && let Some(run) = q.phase.run()
            && run.plan.blocks.values().any(|pb| {
                !self.blocks.contains_key(&pb.key)
                    && !run.units.liveness().cancelled(&pb.key)
                    && covering_fetch(
                        &self.fetches,
                        &q.inherited_spans,
                        pb,
                        late_join_gap_cap(
                            &self.link,
                            &self.network,
                            self.cfg.coalesce_max_gap_bytes,
                            pb.key.source,
                        ),
                    )
                    .is_some()
            })
        {
            self.admit_units()?;
        }
        self.limit_detached();
        Ok(())
    }

    pub(crate) fn admit_units(&mut self) -> Result<(), ExecError> {
        let mut batches: Vec<(Option<u16>, Vec<CoalescedBlock>)> = Vec::new();
        let mut block_count = 0;
        // A speculative drain never blocks admission. dispatch_range preempts it
        // when its connection is needed.
        let max_new_fetches = self.budget().spare_streams();

        // Let fine handshakes overlap the last coarse body only after first paint
        // and after admitting every dependency of the underlay.
        if self
            .query
            .as_ref()
            .and_then(|q| q.phase.run())
            .is_some_and(|run| {
                matches!(run.admission, Admission::Underlay { end } if run.units.low() == end)
                    && run.resolved_units() > 0
            })
            && self.can_pipeline_underlay_tail()
        {
            if let Some(run) = self.query.as_mut().and_then(|q| q.phase.run_mut()) {
                if let Admission::Underlay { end } = run.admission {
                    run.admission = Admission::UnderlayPipelined { end };
                }
            }
        }

        if let Some(run) = self.query.as_mut().and_then(|q| q.phase.run_mut()) {
            let pages = self.residency.pages();
            if run.evidence_revision != pages.evidence_revision && !run.page_waiters.is_empty() {
                run.page_waiters.retain(|id, positions| {
                    if pages.coverage(*id) == PageCoverage::Pending {
                        return true;
                    }
                    for &pos in positions.iter() {
                        run.units.transition(pos, UnitState::Eligible);
                    }
                    false
                });
            }
            run.evidence_revision = pages.evidence_revision;
        }

        // Admit units atomically while arena has room, collecting newly needed blocks for coalescing.
        let max_blocks_this_wave = max_new_fetches.saturating_mul(8);
        'admit: loop {
            let (index, order_idx, level, missing, headroom, all_deps, acc_bytes) = {
                let Some(q) = self.query.as_mut() else { break };
                let Some(run) = q.phase.run_mut() else { break };
                let plan = &run.plan;
                // A vector band advances only once every patch has been evaluated.
                let limit = match (&run.analytics, run.admission) {
                    #[cfg(feature = "contours")]
                    (Analytics::Analysis(a), _) => a.admission_limit(plan.units.len()),
                    (_, Admission::Underlay { end }) if run.resolved_coarse() < end => end,
                    _ => plan.units.len(),
                };
                run.units.settle_low(limit);
                if run.units.low() >= limit {
                    break;
                }
                // A cold dependency at the admission frontier must not hide a
                // later cached tile while physical reads are queued. Only
                // eligible units are candidates; a frontier gates the rest.
                let candidate = run.units.first_resident().filter(|&index| {
                    plan.accumulators.is_empty() && !self.planned_ranges.is_empty() && index < limit
                });
                let index = match candidate {
                    Some(index) => index,
                    None => match run.units.first_eligible(limit) {
                        Some(index) => index,
                        None if run.units.none_live() && !run.page_waiters.is_empty() => {
                            // No witness can advance: release the waiters and fetch conservatively.
                            run.await_page_evidence = false;
                            for positions in std::mem::take(&mut run.page_waiters).into_values() {
                                for pos in positions {
                                    run.units.transition(pos, UnitState::Eligible);
                                }
                            }
                            continue;
                        }
                        None => break,
                    },
                };
                let unit = &plan.units[index];
                let Some(acc_bytes) = q.accumulators.admission(unit, plan) else {
                    break;
                };
                if plan.accumulators.is_empty()
                    && self.ledger_residency
                    && !run.scenes.is_empty()
                    && let Some(t) = unit.native_tile()
                    && run.analytics.native().is_none_or(|h| {
                        matches!(
                            h.masks.get(t.tile_id as usize),
                            None | Some(rg_plan::ClipMask::Empty)
                        )
                    })
                {
                    match self.residency.pages().coverage(t.tile_id) {
                        PageCoverage::Opaque => {
                            self.skip_units(vec![index..index + 1]);
                            continue;
                        }
                        PageCoverage::Pending
                            if run.await_page_evidence && limit == plan.units.len() =>
                        {
                            run.page_waiters.entry(t.tile_id).or_default().push(index);
                            run.units.transition(index, UnitState::Gated);
                            continue;
                        }
                        _ => {}
                    }
                }
                if candidate.is_some() && !deps_ready(&self.blocks, unit) {
                    run.units.unmark_resident(index);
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
                        run.units.liveness().pins(key) > 0
                            || (cb.state.can_reach(plan.blocks[key].needed_rows)
                                && (plan.blocks[key].storage == rg_plan::BlockStorage::Whole
                                    || cb.state.row_window().is_some()))
                    })
                };
                for key in all_deps.iter().filter(|key| !usable(key)) {
                    if block_count >= max_blocks_this_wave
                        && !(q.retry_target.is_some()
                            && self.prefetch.policy.enabled
                            && self.draining_enabled
                            && self.link.is_adaptive()
                            && !self.prefetch.policy.source_opt_out.contains(&key.source)
                            && self
                                .prefetch
                                .store
                                .entries()
                                .get(key)
                                .is_some_and(|e| e.can_subscribe(self.prefetch.forecast.is_some())))
                        && plan.blocks[key].storage == rg_plan::BlockStorage::Whole
                        && covering_fetch(
                            &self.fetches,
                            &q.inherited_spans,
                            &plan.blocks[key],
                            late_join_gap_cap(
                                &self.link,
                                &self.network,
                                self.cfg.coalesce_max_gap_bytes,
                                key.source,
                            ),
                        )
                        .is_none()
                    {
                        break 'admit;
                    }
                    missing.push(*key);
                }
                let frag_bytes = unit.output_bytes(q.output.format);
                #[cfg(feature = "stencils")]
                let frag_bytes = frag_bytes.saturating_add(unit.stencil_scratch_bytes());
                (
                    index,
                    unit.order_idx,
                    unit.native_tile()
                        .filter(|_| q.prioritize_levels)
                        .map(|t| t.primary_ifd),
                    missing,
                    frag_bytes.max(q.largest_admitted_output),
                    all_deps,
                    acc_bytes,
                )
            };

            let plan = self.query.as_ref().unwrap().plan().unwrap();
            let needed_block_bytes = missing.iter().try_fold(0usize, |sum, key| {
                sum.checked_add(plan.blocks[key].storage_bytes())
                    .ok_or(FormatError::BlockTooLarge)
            })?;
            let total_needed = needed_block_bytes
                .saturating_add(headroom)
                .saturating_add(acc_bytes);
            // Stale partial blocks among `missing` are replaced, so their bytes come back.
            let reclaimed: usize = missing
                .iter()
                .filter_map(|key| self.blocks.get(key))
                .map(|cb| cb.state.allocated_bytes())
                .sum();
            let net_needed = total_needed.saturating_sub(reclaimed);

            // Protect this unit's already-resident deps so eviction never drops a block we
            // assume is present. Admission must be feasible before a partial block is dropped.
            // With a moving forecast, a ready unit can release a cheaper Warm
            // victim at this same clock instant. Finish it before choosing a
            // more expensive victim just to extend the network planning wave.
            if net_needed > self.arena.free()
                && self.prefetch.forecast.is_some()
                && self
                    .query
                    .as_ref()
                    .and_then(|q| q.phase.run())
                    .is_some_and(|run| run.units.has_ready())
                && !self.prefetch.previous_view.is_empty()
                && all_deps.iter().any(|key| self.prefetch_allowed(key.source))
            {
                break;
            }
            if net_needed > self.arena.free() && !self.evict_for(net_needed, order_idx, &all_deps) {
                let no_progress = self.fetches.is_empty()
                    && self.unreleased_frags.is_empty()
                    && self.planned_ranges.is_empty()
                    && self.pending_actions.is_empty()
                    && self
                        .query
                        .as_ref()
                        .and_then(|q| q.phase.run())
                        .is_some_and(|run| !run.units.has_ready() && run.units.none_live())
                    // A superseded query's host decodes still land and free their charge.
                    && !self
                        .blocks
                        .values()
                        .any(|b| b.residency(0, 0) == Residency::AwaitingHost);
                if no_progress {
                    return Err(PlanError::BudgetInfeasible {
                        needed: self.arena.used().saturating_add(net_needed),
                        budget: self.arena.budget(),
                    }
                    .into());
                }
                break;
            }
            for &key in &missing {
                if self.blocks.contains_key(&key) {
                    self.drop_partial_block(key);
                }
            }

            if reclaimed != 0 {
                self.trim_pools_for(total_needed);
            }
            for key in missing {
                let q = self.query.as_ref().unwrap();
                let run = q.phase.run().unwrap();
                let pb = &run.plan.blocks[&key];
                let block = descriptor(pb);
                let gap_cap = late_join_gap_cap(
                    &self.link,
                    &self.network,
                    self.cfg.coalesce_max_gap_bytes,
                    key.source,
                );
                let covered = covering_fetch(&self.fetches, &q.inherited_spans, pb, gap_cap);
                let pb_spec = pb.spec;
                let stop_row = (pb.delivery == rg_plan::Delivery::Range
                    && self.cfg.early_stop
                    && pb_spec.caps().early_stop)
                    .then_some(pb.needed_rows);
                let fill = pb.fill;
                let delivery = pb.delivery;
                let alloc_bytes = pb.storage_bytes();
                let zstd_window = pb.zstd_window;
                let storage = pb.storage;
                let floor = run.units.liveness().row_floor(&key).unwrap_or(0);
                if alloc_bytes > rg_format::MAX_DECODED_TILE_BYTES {
                    return Err(FormatError::BlockTooLarge.into());
                }
                let (buf, mode, feed) = match storage {
                    rg_plan::BlockStorage::Whole => (
                        self.take_block_buf(alloc_bytes),
                        rg_format::SinkMode::Full,
                        Feed::Single,
                    ),
                    rg_plan::BlockStorage::RowRing {
                        rows, lookahead, ..
                    } => (
                        Vec::new(),
                        rg_format::SinkMode::Window { rows },
                        Feed::Window(crate::blocks::RowFeed::new(lookahead, floor)),
                    ),
                };
                if let Some(sample) = fill {
                    let dest = crate::blocks::filled_block(pb_spec, buf, sample)?;
                    self.tick += 1;
                    self.decoder_generation += 1;
                    self.blocks.insert(
                        block.key,
                        CachedBlock {
                            bytes_seen: 0,
                            last_ingest: 0,
                            last_touch: self.tick,
                            generation: self.decoder_generation,
                            state: BlockState::Settled {
                                block: dest,
                                extent: BlockExtent::Full,
                                allocated_bytes: alloc_bytes,
                            },
                        },
                    );
                    self.arena.charge(alloc_bytes);
                    continue;
                }
                let jpeg_tables = self
                    .sources
                    .index(block.key.source)
                    .and_then(|i| i.jpeg_tables(block.key.ifd));
                let mut decoder = StreamBlockDecoder::with_mode(pb_spec, buf, jpeg_tables, mode)?
                    .with_stop_row(stop_row);
                if let Some(limit) = zstd_window {
                    decoder.set_zstd_window_limit(u64::from(limit));
                }
                self.tick += 1;
                self.decoder_generation += 1;
                let generation = self.decoder_generation;
                self.blocks.insert(
                    block.key,
                    CachedBlock {
                        bytes_seen: 0,
                        last_ingest: 0,
                        state: BlockState::Decoding {
                            decoder,
                            allocated_bytes: alloc_bytes,
                            feed,
                        },
                        generation,
                        last_touch: self.tick,
                    },
                );
                self.arena.charge(alloc_bytes);
                match delivery {
                    rg_plan::Delivery::Inline => {
                        let bytes = self
                            .sources
                            .reader(key.source)
                            .and_then(|r| r.payload(rg_format::PayloadId(block.object.0)))
                            .ok_or(FormatError::FailedBlock)?;
                        self.decode_block_chunk(key, &bytes, true)?;
                        continue;
                    }
                    rg_plan::Delivery::Whole => {
                        let q = self.query.as_mut().unwrap();
                        q.stats.blocks_fetched += 1;
                        q.directory.whole.push_back(block);
                        continue;
                    }
                    rg_plan::Delivery::Range => {}
                }
                if self.subscribe_compressed(block, generation)
                    || covered
                        .is_some_and(|id| self.fetches.subscribe(id, block, generation, gap_cap))
                {
                    self.query.as_mut().unwrap().warmup = Warmup::Warm;
                    block_count += 1;
                    continue;
                }
                if let Some(prefix) = self
                    .query
                    .as_mut()
                    .and_then(|q| q.codec_headers.prefixes.remove(&block.key))
                {
                    let complete = prefix.len() == block.len as usize;
                    self.query.as_mut().unwrap().codec_headers.charged -= prefix.len();
                    self.arena.release(prefix.len());
                    self.decode_block_chunk(block.key, &prefix, complete)?;
                    if !complete {
                        self.planned_ranges.push_back(CoalescedRange {
                            source: block.key.source,
                            object: block.object,
                            start: block.offset + prefix.len() as u64,
                            end: block.offset + u64::from(block.len),
                            blocks: vec![block],
                        });
                    }
                } else if let Some((_, batch)) =
                    batches.last_mut().filter(|(class, _)| *class == level)
                {
                    batch.push(block);
                } else {
                    batches.push((level, vec![block]));
                }
                block_count += 1;
                if let Some(q) = self.query.as_mut() {
                    q.stats.blocks_fetched += 1;
                }
            }

            // The unit's pins are taken by its `Admitted` transition below.
            for key in all_deps {
                if self.prefetch.policy.enabled {
                    self.prefetch
                        .recent
                        .insert(key, self.clock_ms.unwrap_or(0.0));
                }
                if let Some(cb) = self.blocks.get_mut(&key) {
                    self.tick += 1;
                    cb.last_touch = self.tick;
                }
            }

            let Some(q) = self.query.as_mut() else { break };
            q.largest_admitted_output = headroom;
            let Some(run) = q.phase.run_mut() else { break };
            if acc_bytes != 0 {
                let QueryProgram::Composite { op, .. } = &q.program else {
                    unreachable!()
                };
                q.accumulators.open(
                    &run.plan.units[index],
                    &run.plan,
                    op.kind(),
                    &mut self.arena,
                );
            }
            run.units.transition(index, UnitState::Admitted);
            if deps_ready(&self.blocks, &run.plan.units[index]) {
                run.units.transition(index, UnitState::Ready);
            }
        }

        // Each batch is a single primary level in coarse-first admission order.
        for (_, blocks) in batches {
            let mut spans = self.schedule_ranges(blocks);
            if let Some(plan) = self
                .query
                .as_ref()
                .filter(|q| q.prioritize_levels)
                .and_then(|q| q.plan())
            {
                let blocks = &plan.blocks;
                spans.sort_by_key(|s| {
                    s.blocks
                        .iter()
                        .map(|b| blocks[&b.key].use_positions[0])
                        .min()
                });
            }
            for span in &mut spans {
                self.reuse_probe_prefix(span);
            }
            self.observe_wave(&spans);
            self.planned_ranges.extend(spans);
        }
        Ok(())
    }

    pub(crate) fn can_pipeline_underlay_tail(&self) -> bool {
        if !self.link.allows_head_start() || !self.planned_ranges.is_empty() {
            return false;
        }
        // A speculative drain is preempted by the next dispatch, so only the
        // query's own GETs decide whether the coarse tail is the last one.
        let mut foreground = self.fetches.values().filter(|f| !f.is_background());
        let (Some(fetch), None) = (foreground.next(), foreground.next()) else {
            return false;
        };
        !fetch.shares().is_empty()
            && fetch.cursor > fetch.range.start
            && self
                .budget()
                .foreground_fits(self.network.origin(fetch.source))
            && self
                .network
                .underlay_tail_bytes(fetch.source)
                .is_some_and(|limit| fetch.remaining_bytes() <= limit)
    }

    pub(crate) fn notify_watermark_advanced(&mut self, key: BlockKey) {
        let Some(q) = self.query.as_mut() else {
            return;
        };
        let Some(run) = q.phase.run_mut() else {
            return;
        };
        let plan = &run.plan;
        let Some(block) = plan.blocks.get(&key) else {
            return;
        };
        for &index in &block.use_positions {
            let state = run.units.state(index);
            if !matches!(state, UnitState::Eligible | UnitState::Admitted)
                || !deps_ready(&self.blocks, &plan.units[index])
            {
                continue;
            }
            if state == UnitState::Eligible {
                run.units.mark_resident(index);
            } else {
                run.units.transition(index, UnitState::Ready);
            }
        }
    }

    /// Open units the frontier released. Those whose rows are already
    /// resident become candidates for out-of-order admission.
    pub(crate) fn release_units(&mut self, released: Vec<usize>) {
        let Some(q) = self.query.as_mut() else { return };
        let Some(run) = q.phase.run_mut() else { return };
        for pos in released {
            run.units.transition(pos, UnitState::Eligible);
            if !self.blocks.is_empty() && deps_ready(&self.blocks, &run.plan.units[pos]) {
                run.units.mark_resident(pos);
            }
        }
    }

    /// Stamp the host clock the first time every coarse underlay unit has resolved.
    pub(crate) fn stamp_coarse_coverage(&mut self) {
        let now = self.clock_ms;
        let Some(q) = self.query.as_mut() else { return };
        if q.overview.is_none()
            && q.progressive.is_none()
            && q.stats.timeline.coarse_coverage_ms.is_none()
            && q.phase.run().is_some_and(RunState::coarse_covered)
        {
            q.stats.timeline.coarse_coverage_ms = Self::since(now, q.submitted_ms);
        }
    }

    /// Retire units whose tile is now provably hidden. None of them has been
    /// admitted, pinned a block, or reached the ready queue.
    pub(crate) fn skip_units(&mut self, ranges: Vec<std::ops::Range<usize>>) {
        self.native_stats.skip_units_calls += 1;
        let Some(q) = self.query.as_mut() else { return };
        let Some(run) = q.phase.run_mut() else { return };
        let mut dead = BTreeSet::new();
        for pos in ranges.into_iter().flatten() {
            run.units.transition(pos, UnitState::Skipped);
            for key in run.plan.units[pos].block_keys() {
                if run.units.liveness().cancelled(&key) {
                    dead.insert(key);
                }
            }
        }
        self.stamp_coarse_coverage();
        self.release_dead_blocks(&dead);
    }
}

impl Engine {
    /// Submit a query, superseding prior output and reusing its in-flight physical blocks.
    pub fn submit(&mut self, mut spec: QuerySpec) -> QueryId {
        if spec.output.ramp.as_ref().is_some_and(|r| r.discrete) {
            spec.resample = ResampleMode::Nearest;
            if let Some(reproj) = spec.reproj.as_mut() {
                reproj.resample_halo = 0;
            }
        }
        self.start_query(
            spec.inputs,
            QueryProgram::Scalar(spec.program),
            spec.output,
            spec.resample,
            Target::Window {
                window: spec.window,
                reproj: spec.reproj,
            },
        )
    }

    /// Submit a 3-channel True-Color RGB query (`PixelFormat::Rgba8`), aligned or reprojected.
    pub fn submit_rgb(
        &mut self,
        inputs: Vec<InputBinding>,
        window: Rect,
        reproj: Option<ReprojTarget>,
        resample: ResampleMode,
        programs: [Program; 3],
        stretch: RgbStretch,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Rgb { programs, stretch },
            OutputSpec {
                format: PixelFormat::Rgba8,
                ramp: None,
                histogram: None,
            },
            resample,
            Target::Window { window, reproj },
        )
    }

    pub fn submit_native(&mut self, spec: NativeQuerySpec) -> QueryId {
        self.start_query(
            spec.inputs,
            QueryProgram::Scalar(spec.program),
            OutputSpec {
                format: spec.output_format,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Native {
                tiles: spec.tiles,
                have: spec.have,
                band_rows: spec.band_rows,
            },
        )
    }

    pub fn submit_native_rgb(&mut self, spec: NativeRgbQuerySpec) -> QueryId {
        self.start_query(
            spec.inputs,
            QueryProgram::Rgb {
                programs: spec.programs,
                stretch: spec.stretch,
            },
            OutputSpec {
                format: PixelFormat::Rgba8,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Native {
                tiles: spec.tiles,
                have: spec.have,
                band_rows: spec.band_rows,
            },
        )
    }

    pub fn submit_native_camera(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: impl Into<rg_plan::PageCamera>,
        program: Program,
        have: Vec<TileCoord>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Scalar(program),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Camera {
                display: camera.into(),
                have,
                analytics: false,
            },
        )
    }

    /// Optionally count expression results at visible native pixel centers of the resolved IFD.
    /// Resident tiles contribute analytics without emitting display strips.
    pub fn submit_native_camera_with_histogram(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: impl Into<rg_plan::PageCamera>,
        program: Program,
        have: Vec<TileCoord>,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        if histogram.is_some() {
            self.submit_native_camera_with_sketch(inputs, camera, program, have, histogram)
        } else {
            self.submit_native_camera(inputs, camera, program, have)
        }
    }

    /// Enable the viewport sketch independently of optional exact fixed bins.
    pub fn submit_native_camera_with_sketch(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: impl Into<rg_plan::PageCamera>,
        program: Program,
        have: Vec<TileCoord>,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Scalar(program),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram,
            },
            ResampleMode::Nearest,
            Target::Camera {
                display: camera.into(),
                have,
                analytics: true,
            },
        )
    }

    /// Submit a spatial stencil query over a fixed-IFD aligned window.
    #[cfg(feature = "stencils")]
    pub fn submit_window_spatial(
        &mut self,
        inputs: Vec<InputBinding>,
        window: Rect,
        program: rg_expr::SpatialProgram,
        output: OutputSpec,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Spatial(Arc::new(program)),
            output,
            ResampleMode::Nearest,
            Target::Window {
                window,
                reproj: None,
            },
        )
    }

    /// Submit a spatial stencil query over explicit native source tiles.
    #[cfg(feature = "stencils")]
    pub fn submit_native_spatial(
        &mut self,
        inputs: Vec<InputBinding>,
        tiles: Vec<NativeTileSpec>,
        have: Vec<TileCoord>,
        band_rows: u32,
        output_format: PixelFormat,
        program: rg_expr::SpatialProgram,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Spatial(Arc::new(program)),
            OutputSpec {
                format: output_format,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Native {
                tiles,
                have,
                band_rows,
            },
        )
    }

    /// Submit a spatial stencil query for a single-scene native camera (CPU-derived pages).
    #[cfg(feature = "stencils")]
    pub fn submit_native_camera_spatial(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: impl Into<rg_plan::PageCamera>,
        program: rg_expr::SpatialProgram,
        have: Vec<TileCoord>,
        analytics: bool,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Spatial(Arc::new(program)),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram,
            },
            ResampleMode::Nearest,
            Target::Camera {
                display: camera.into(),
                have,
                analytics,
            },
        )
    }

    /// Native mosaic over painter-ordered scenes (bottom to top). Each scene binds
    /// the expression's input slots independently; tiles of all scenes share one
    /// GPU budget, arena and fair HTTP schedule. Resident keys are per binding group.
    pub fn submit_native_mosaic(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        program: Program,
        have: MosaicResidency,
    ) -> QueryId {
        self.submit_native_mosaic_with_sketch(scenes, camera, program, have, false, None)
    }

    /// Mosaic analytics count each visible fine pixel center once, for the
    /// topmost scene whose raster footprint contains it (see
    /// [`rg_mosaic::MosaicLayout::clip_masks`]), reduced in painter order.
    pub fn submit_native_mosaic_with_sketch(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        program: Program,
        have: MosaicResidency,
        analytics: bool,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        self.submit_native_mosaic_with_pixels(
            scenes,
            camera,
            program,
            have,
            rg_mosaic::ResidentPixels::default(),
            analytics,
            histogram,
        )
    }

    /// As [`Self::submit_native_mosaic_with_sketch`], with the opacity of
    /// resident textures and the host's sampler state. Complete valid upper
    /// textures then hide lower tiles entirely (incremental pan). With the
    /// residency ledger in charge, `pixels.opaque` comes from the ledger.
    /// Textures of bindings that scenes evaluate with different programs are drawn again.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_native_mosaic_with_pixels(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: impl Into<rg_plan::PageCamera>,
        program: impl Into<QueryProgram>,
        have: MosaicResidency,
        pixels: rg_mosaic::ResidentPixels,
        analytics: bool,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        self.submit_native_mosaic_with_strategy(
            scenes,
            camera,
            program,
            have,
            pixels,
            analytics,
            histogram,
            MosaicStrategy::Native,
        )
    }

    /// Standalone hosts may select automatic batching and handle OverviewBegin,
    /// or discard native pools up front for an explicit overview. Exact analytics
    /// and projected views stay native.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_native_mosaic_with_strategy(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: impl Into<rg_plan::PageCamera>,
        program: impl Into<QueryProgram>,
        have: MosaicResidency,
        pixels: rg_mosaic::ResidentPixels,
        analytics: bool,
        histogram: Option<(f32, f32, usize)>,
        strategy: MosaicStrategy,
    ) -> QueryId {
        let program = program.into();
        let rgba = program.scalar(0).is_none();
        let analytics = analytics && !rgba;
        let display = camera.into();
        let camera = display.camera;
        let mut seen = BTreeSet::new();
        let inputs = scenes
            .iter()
            .filter(|s| s.intersects(camera).unwrap_or(true))
            .flat_map(|s| s.inputs.iter().copied())
            .filter(|input| seen.insert(*input))
            .collect();
        self.start_query(
            inputs,
            program,
            OutputSpec {
                format: if rgba {
                    PixelFormat::Rgba8
                } else {
                    PixelFormat::R32ui
                },
                ramp: None,
                histogram: histogram.filter(|_| analytics),
            },
            ResampleMode::Nearest,
            Target::Mosaic {
                strategy,
                analytics,
                projection: display.projection,
                camera,
                scenes: scenes.into(),
                have,
                pixels,
                admitted_from: 0,
            },
        )
    }

    /// Submit a 3-channel True-Color RGB camera query emitting `PixelFormat::Rgba8` native strips.
    pub fn submit_native_camera_rgb(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: impl Into<rg_plan::PageCamera>,
        programs: [Program; 3],
        stretch: RgbStretch,
        have: Vec<TileCoord>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Rgb { programs, stretch },
            OutputSpec {
                format: PixelFormat::Rgba8,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Camera {
                display: camera.into(),
                have,
                analytics: false,
            },
        )
    }
}

/// Retained rows and resident analytics.
impl Engine {
    /// Without the residency ledger (planning-only hosts): declare that the
    /// host already holds the first `rows` display rows of manifest tile
    /// `tile` before the query is planned. A partial prefix is resumed; the
    /// full height of a complete resident texture promises its words for
    /// viewport analytics. With the ledger in charge it decides this itself.
    pub fn resume_native_rows(&mut self, query: QueryId, tile: u32, rows: u32) -> bool {
        let Some(q) = self.query.as_mut() else {
            return false;
        };
        if q.id != query || rows == 0 || u64::from(tile) >= self.native_stats.tiles_visible {
            return false;
        }
        let Some(stage) = q.phase.planning_mut() else {
            return false;
        };
        stage.retained_rows.insert(tile, rows);
        true
    }

    /// `[tile, first row, rows, width]` of the next resident R32UI strip the
    /// host must supply for viewport analytics, if any.
    pub fn resident_analytics_request(&self) -> Option<[u32; 4]> {
        self.query
            .as_ref()?
            .phase
            .run()?
            .analytics
            .native()?
            .shadow_request(self.cfg.streaming_band_rows.max(1))
    }

    /// Supply the words of [`Self::resident_analytics_request`]. False (and
    /// nothing changes) for a stale query or anything but the requested strip.
    pub fn supply_resident_analytics(
        &mut self,
        query: QueryId,
        tile: u32,
        y: u32,
        words: &[u32],
    ) -> bool {
        let band = self.cfg.streaming_band_rows.max(1);
        let Some(q) = self.query.as_mut() else {
            return false;
        };
        let bins = q.output.histogram;
        q.id == query
            && q.phase
                .run_mut()
                .is_some_and(|run| match &mut run.analytics {
                    Analytics::Native(hist) => hist.supply_shadow(band, bins, tile, y, words),
                    _ => false,
                })
    }
}

/// Residency ledger hooks.
impl Engine {
    /// Commit what the superseded (or finished) query streamed, as the host's
    /// `commit()` does: tiles whose strips all executed.
    pub(super) fn settle_residency(&mut self) {
        self.residency.commit();
    }

    /// If the active query is a large cold mosaic whose contiguous top-most
    /// visible scenes already have their headers ready while lower visible
    /// scenes are still loading, launch Wave 1 immediately on that top suffix.
    pub(crate) fn maybe_start_progressive_wave1(&mut self) {
        let Some(q) = self.query.as_ref() else {
            return;
        };
        if q.overview.is_some()
            || q.progressive.is_some()
            || (q.retrying_pack
                && q.inputs
                    .iter()
                    .any(|input| self.sources.needs_identity(input.source)))
        {
            return;
        }
        let QueryPhase::Discovering(Target::Mosaic {
            camera,
            scenes,
            admitted_from: 0,
            strategy: MosaicStrategy::Native,
            ..
        }) = &q.phase
        else {
            return;
        };
        if scenes.len() < PROGRESSIVE_MIN_SCENES {
            return;
        }
        let visible: Vec<usize> = scenes
            .iter()
            .enumerate()
            .filter(|(_, s)| s.intersects(*camera).unwrap_or(true))
            .map(|(i, _)| i)
            .collect();
        if visible.len() < PROGRESSIVE_MIN_SCENES {
            return;
        }
        let ready_top = visible
            .iter()
            .rev()
            .take_while(|&&idx| {
                scenes[idx]
                    .inputs
                    .iter()
                    .all(|b| self.sources.is_ready(b.source))
            })
            .count();
        if ready_top < PROGRESSIVE_WAVE1_SCENES || ready_top == visible.len() {
            return;
        }
        // The next visible scene below this maximal suffix is unready. Only
        // lower discovery may overlap Wave 1. Verify packed geometry up front,
        // before even a failed fit or an offscreen result can be observed.
        let deferred = visible.len() - ready_top;
        let mut verifying = false;
        for &idx in &visible[deferred..] {
            for input in &scenes[idx].inputs {
                let source = input.source;
                if self.sources.needs_identity(source) {
                    verifying = true;
                    if !self
                        .fetches
                        .values()
                        .any(|f| f.source() == source && f.is_metadata())
                    {
                        self.sources.queue_identity(source);
                    }
                }
            }
        }
        if verifying {
            return;
        }
        let split_idx = visible[deferred];
        let q = self.query.as_mut().expect("checked above");
        let QueryPhase::Discovering(full_target) =
            std::mem::replace(&mut q.phase, QueryPhase::Discovering(Target::Probe))
        else {
            unreachable!()
        };
        let Target::Mosaic {
            camera,
            projection,
            scenes,
            have,
            pixels,
            analytics,
            ..
        } = &full_target
        else {
            unreachable!()
        };
        let wave1_target = Target::Mosaic {
            strategy: MosaicStrategy::Native,
            analytics: *analytics,
            camera: *camera,
            projection: *projection,
            scenes: scenes.clone(),
            have: have.clone(),
            pixels: pixels.clone(),
            admitted_from: split_idx,
        };
        q.progressive = Some(ProgressiveMosaic::Wave1 {
            full_target: Box::new(full_target),
        });
        let mut stage = PlanStage::new(wave1_target);
        stage.deferred_scenes = Some(deferred);
        q.phase = QueryPhase::Planning(stage);
    }

    /// Transition a completed Wave 1 progressive mosaic into Wave 2 (the full
    /// scene stack with exact analytics), settling Wave 1's resident tiles into
    /// the ledger so Wave 2 reuses them without re-fetching or double-decoding.
    pub(crate) fn advance_progressive_wave2(&mut self) {
        self.settle_residency();
        // Cache per-tile reductions under their exact clip masks. Wave 2
        // merges hits in full painter order, never adding a Wave 1 subtotal.
        if let Some(q) = self.query.as_mut()
            && q.residency_gen == self.residency.generation()
            && let Some(run) = q.phase.run_mut()
            && let Analytics::Native(hist) = std::mem::replace(&mut run.analytics, Analytics::None)
        {
            hist.cache_tiles(&mut self.histogram_cache);
        }
        self.histogram_cache.release_leases();
        let Some(q) = self.query.as_mut() else {
            return;
        };
        let Some(ProgressiveMosaic::Wave1 { full_target }) = q.progressive.take() else {
            return;
        };
        let mut full_target = *full_target;
        let inputs = q.inputs.clone();
        let program = q.program.clone();
        let output = q.output.clone();
        self.adopt_ledger_residency(&inputs, &program, &output, &mut full_target);
        let mut stage = PlanStage::new(full_target);
        stage.deferred_scenes = Some(0);
        self.next_mosaic_stage(stage);
    }

    /// Bring the ledger to the submitted layer and, when it owns residency,
    /// replace the submitted `have` with the tiles it holds complete.
    fn adopt_ledger_residency(
        &mut self,
        inputs: &[InputBinding],
        program: &QueryProgram,
        output: &OutputSpec,
        target: &mut Target,
    ) {
        if !self.ledger_residency {
            return;
        }
        #[cfg(feature = "stencils")]
        if let QueryProgram::Spatial(sp) = program {
            let rgba = output.format == PixelFormat::Rgba8;
            match target {
                Target::Camera { .. } => {
                    self.residency.select_spatial_layer(inputs, sp, rgba);
                }
                _ => return,
            }
            Self::read_ledger_evidence(&mut self.residency, inputs, target);
            return;
        }
        let (programs, stretch): (&[Program], _) = match program {
            QueryProgram::Composite { .. } => return,
            QueryProgram::Scalar(_) | QueryProgram::SceneScalar(_) => (program.programs(), None),
            QueryProgram::Rgb { stretch, .. } | QueryProgram::SceneRgb { stretch, .. } => {
                (program.programs(), Some(stretch))
            }
            #[cfg(feature = "stencils")]
            QueryProgram::Spatial(_) => unreachable!(),
        };
        let rgba = output.format == PixelFormat::Rgba8;
        match target {
            Target::Camera { .. } if self.cfg.gpu_expr => {
                self.residency.prepare_band_camera();
                return;
            }
            Target::Camera { .. } => {
                self.residency
                    .select_layer(false, inputs, programs, stretch, rgba);
            }
            #[cfg(feature = "pixel-grid")]
            Target::Pixel { .. } => {
                self.residency
                    .select_layer(false, inputs, programs, stretch, rgba);
            }
            Target::Mosaic { .. } => {
                self.residency
                    .select_layer(true, inputs, programs, stretch, rgba);
            }
            _ => return,
        }
        Self::read_ledger_evidence(&mut self.residency, inputs, target);
    }

    /// Replace the target's `have` (and a mosaic's opaque set) with what the
    /// ledger holds now.
    pub(super) fn read_ledger_evidence(
        residency: &mut ResidencyLedger,
        inputs: &[InputBinding],
        target: &mut Target,
    ) {
        match target {
            Target::Camera { have, .. } => {
                let group = residency.group(inputs);
                *have = residency.have_single(group);
            }
            #[cfg(feature = "pixel-grid")]
            Target::Pixel { have, .. } => {
                let group = residency.group(inputs);
                *have = residency.have_single(group);
            }
            Target::Mosaic {
                strategy: MosaicStrategy::Overview { .. },
                have,
                pixels,
                ..
            } => {
                // No native textures survive the overview barrier.
                have.clear();
                pixels.opaque.clear();
            }
            Target::Mosaic { scenes, have, .. } => {
                let live = scenes.iter().map(|s| s.inputs.clone()).collect();
                *have = residency.have_mosaic(&live);
            }
            _ => {}
        }
    }

    /// A host event (`clear`, a budget change, a dropped manifest) invalidated
    /// what a planning query borrowed from the ledger: re-read it and restart
    /// the staged fit, so the next manifest reflects what the host really holds.
    pub(super) fn restart_stale_plan(&mut self) {
        let generation = self.residency.generation();
        let Some(q) = self.query.as_mut() else {
            return;
        };
        if q.residency_gen == generation || !self.ledger_residency {
            return;
        }
        match &mut q.phase {
            QueryPhase::Discovering(target) => {
                Self::read_ledger_evidence(&mut self.residency, &q.inputs, target);
            }
            QueryPhase::Planning(stage) => {
                let mut target = std::mem::replace(&mut stage.target, Target::Probe);
                Self::read_ledger_evidence(&mut self.residency, &q.inputs, &mut target);
                *stage = PlanStage {
                    deferred_scenes: stage.deferred_scenes,
                    ..PlanStage::new(target)
                };
            }
            _ => return,
        }
        q.residency_gen = generation;
    }

    /// Statically dispatched target camera submission.
    ///
    /// Dispatches once at the submission boundary; existing Mercator callers
    /// using [`Self::submit_native_camera`] never enter this dispatcher.
    #[inline]
    pub fn submit_target_camera(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: TargetCamera,
        program: Program,
        have: Vec<TileCoord>,
    ) -> QueryId {
        match camera.grid {
            TargetGrid::WebMercator3857 => self.submit_native_camera(
                inputs,
                rg_plan::PageCamera::from(Camera3857 {
                    bounds: camera.bounds,
                    width: camera.width,
                    height: camera.height,
                }),
                program,
                have,
            ),
            #[cfg(feature = "pixel-grid")]
            TargetGrid::PixelGrid2D => self.submit_pixel_camera(
                inputs,
                PixelCamera {
                    bounds: camera.bounds,
                    width: camera.width,
                    height: camera.height,
                },
                program,
                have,
            ),
            _ => unreachable!("unsupported TargetGrid variant"),
        }
    }

    #[cfg(feature = "pixel-grid")]
    pub fn submit_pixel_camera(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: PixelCamera,
        program: Program,
        have: Vec<TileCoord>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Scalar(program),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Pixel {
                analytics: false,
                camera,
                have,
            },
        )
    }

    #[cfg(feature = "pixel-grid")]
    pub fn submit_pixel_camera_with_sketch(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: PixelCamera,
        program: Program,
        have: Vec<TileCoord>,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Scalar(program),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram,
            },
            ResampleMode::Nearest,
            Target::Pixel {
                analytics: true,
                camera,
                have,
            },
        )
    }

    #[cfg(feature = "pixel-grid")]
    pub fn submit_pixel_camera_rgb(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: PixelCamera,
        programs: [Program; 3],
        stretch: RgbStretch,
        have: Vec<TileCoord>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Rgb { programs, stretch },
            OutputSpec {
                format: PixelFormat::Rgba8,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Pixel {
                analytics: false,
                camera,
                have,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Action, Config, Engine, WorkBudget};

    #[test]
    fn a_failed_query_reports_its_error_and_never_touches_run_state() {
        let mut engine = Engine::new(Config::default());
        let id = engine.start_query(
            Vec::new(),
            QueryProgram::Scalar(rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap()),
            OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Probe,
        );
        // A running query with an installed plan, which then fails.
        let q = engine.query.as_mut().unwrap();
        q.install_plan(Plan::empty(), None);
        assert!(q.phase.run().is_some());
        q.fail(ExecError::FetchFailed(FetchId(1), "boom".into()));
        assert!(q.phase.run().is_none(), "failing drops the run state");
        assert!(q.plan().is_none());

        // The first poll reports the error and tears the query down.
        let Action::Failed { query, err } = engine.poll(WorkBudget(1 << 20)) else {
            panic!("expected Action::Failed");
        };
        assert_eq!(query, id);
        assert!(matches!(err, ExecError::FetchFailed(FetchId(1), _)));
        assert!(engine.query.is_none());
        // Nothing was admitted, ingested or queued on the way.
        assert_eq!(engine.arena_used(), 0);
        assert!(engine.blocks.is_empty());
        assert!(engine.planned_ranges.is_empty());
        assert!(engine.fetches.is_empty());
        assert!(engine.pending_actions.is_empty());
        assert!(matches!(engine.poll(WorkBudget(1 << 20)), Action::Idle));
    }

    #[test]
    fn invalid_inputs_fail_the_query_before_planning() {
        let mut engine = Engine::new(Config::default());
        // The program reads band 0 but no inputs are bound.
        let id = engine.start_query(
            Vec::new(),
            QueryProgram::Scalar(rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap()),
            OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Window {
                window: Rect::new(0, 0, 1, 1),
                reproj: None,
            },
        );
        assert!(engine.query.as_ref().unwrap().is_failed());
        assert!(matches!(
            engine.poll(WorkBudget(1)),
            Action::Failed { query, err: ExecError::InvalidInputs } if query == id
        ));
    }

    #[test]
    fn covering_fetch_prefers_min_gap_and_breaks_ties_by_lowest_fetch_id() {
        use rg_transport::{DrainPolicy, Fetch, FetchOwner};

        let src = SourceId(1);
        let mk_blk = |idx: u32, offset: u64, len: u32| CoalescedBlock {
            object: rg_core::ObjectId::ROOT,
            key: BlockKey {
                source: src,
                ifd: 0,
                block_idx: idx,
            },
            offset,
            len,
        };
        let mk_fetch = |cursor: u64, owner: FetchOwner| {
            let mut f = Fetch::blocks(
                src,
                0..1000,
                vec![mk_blk(0, 0, 10), mk_blk(1, 990, 10)],
                owner,
                DrainPolicy::default(),
            )
            .issued();
            f.cursor = cursor;
            f
        };
        let target = rg_plan::PlannedBlock {
            delivery: rg_plan::Delivery::Range,
            object: rg_core::ObjectId::ROOT,
            key: BlockKey {
                source: src,
                ifd: 0,
                block_idx: 9,
            },
            offset: 500,
            compressed_len: 50,
            fill: None,
            sparse: false,
            spec: rg_format::BlockSpec {
                width: 1,
                height: 1,
                sample_type: rg_core::SampleType::Uint8,
                layout: rg_format::SampleLayout::Interleaved { spp: 1 },
                band_layout: rg_format::BandLayout::Together,
                encoding: rg_format::BlockEncoding::Raw,
                predictor: rg_format::SampleEncoding::None,
                byte_order: rg_core::ByteOrder::Little,
                interpretation: rg_format::SampleInterpretation::Gray,
                nodata: None,
            },
            storage: rg_plan::BlockStorage::Whole,
            needed_rows: 1,
            total_uses: 1,
            zstd_window: None,
            use_positions: Vec::new(),
        };

        let mut fetches = FetchTable::default();
        // Fetch 10: Detached at cursor 300 -> gap = 200.
        fetches.insert(FetchId(10), mk_fetch(300, FetchOwner::Detached));
        // Fetch 5: Detached at cursor 400 -> gap = 100.
        fetches.insert(FetchId(5), mk_fetch(400, FetchOwner::Detached));
        // Fetch 3: Detached at cursor 400 -> gap = 100 (ties Fetch 5, lower FetchId).
        fetches.insert(FetchId(3), mk_fetch(400, FetchOwner::Detached));
        // Fetch 20: Foreground -> gap = 0 (strictly smaller than 100).
        fetches.insert(FetchId(20), mk_fetch(100, FetchOwner::Foreground));

        // Prefers minimum gap (Fetch 20 with gap 0 over Fetches 3/5/10).
        assert_eq!(
            covering_fetch(
                &fetches,
                &[FetchId(10), FetchId(5), FetchId(3), FetchId(20)],
                &target,
                250
            ),
            Some(FetchId(20))
        );
        // Without Fetch 20, breaks gap=100 tie between Fetch 5 and Fetch 3 by lowest FetchId (3),
        // independent of slice order.
        assert_eq!(
            covering_fetch(
                &fetches,
                &[FetchId(10), FetchId(5), FetchId(3)],
                &target,
                250
            ),
            Some(FetchId(3))
        );
        // Cap below 100 rejects all detached fetches, while Fetch 20 (gap 0) still qualifies.
        assert_eq!(
            covering_fetch(
                &fetches,
                &[FetchId(10), FetchId(5), FetchId(3)],
                &target,
                50
            ),
            None
        );
        assert_eq!(
            covering_fetch(
                &fetches,
                &[FetchId(10), FetchId(5), FetchId(3), FetchId(20)],
                &target,
                50
            ),
            Some(FetchId(20))
        );
    }
}
