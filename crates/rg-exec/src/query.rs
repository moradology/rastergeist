//! Active query state: targets, programs, staged planning views and readiness.
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::{
    Engine, ExecError, MosaicFrontier, NativeHistogram, OutputSpec, QueryStats, SceneSlots,
};
use rg_core::{FetchId, QueryId, Rect, SourceId, UnitId};
use rg_expr::Program;
use rg_geo::{
    Camera3857, ClipMask, MosaicResidency, MosaicScene, OverlapDag, ReprojPlanMeta, ReprojTarget,
};
use rg_kernel::{Histogram, ResampleMode, RgbStretch};
use rg_plan::{InputBinding, NativeTileSpec, Plan};

pub(super) enum Target {
    /// Painter-ordered scenes, each binding the expression slots independently.
    Mosaic {
        analytics: bool,
        camera: Camera3857,
        scenes: Vec<MosaicScene>,
        have: MosaicResidency,
        pixels: rg_geo::ResidentPixels,
    },
    Camera {
        analytics: bool,
        camera: Camera3857,
        have: Vec<(u16, u32, u32)>,
    },
    Window {
        window: Rect,
        reproj: Option<ReprojTarget>,
    },
    Native {
        tiles: Vec<NativeTileSpec>,
        have: Vec<(u16, u32, u32)>,
        band_rows: u32,
    },
    /// Header-only metadata probe: plans zero units and completes once every source is parsed.
    Probe,
}

#[derive(Clone)]
pub(super) enum QueryProgram {
    Scalar(Program),
    Rgb {
        programs: [Program; 3],
        stretch: RgbStretch,
    },
}

impl QueryProgram {
    /// Histograms are scalar-only; RGB queries never configure one.
    pub(super) fn scalar(&self) -> Option<&Program> {
        match self {
            Self::Scalar(p) => Some(p),
            Self::Rgb { .. } => None,
        }
    }

    pub(super) fn max_inputs(&self) -> usize {
        match self {
            Self::Scalar(p) => p.num_inputs as usize,
            Self::Rgb { programs, .. } => programs
                .iter()
                .map(|p| p.num_inputs as usize)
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
/// one scene fit ([`rg_geo::MosaicFit`]) or a couple of tiles of masks
/// ([`rg_geo::MosaicMasks`]), returning `Action::Yield` in between, so no
/// single poll grows with the number of overlapping scenes.
/// A fitted mosaic layout, optional finished analytics masks, and optional overlap DAG.
pub(super) type MosaicReady = (
    rg_geo::MosaicLayout,
    Option<Vec<ClipMask>>,
    Option<OverlapDag>,
);

pub(super) enum StagedView {
    MosaicFit(rg_geo::MosaicFit),
    MosaicLayout(rg_geo::MosaicLayout),
    MosaicMasks(rg_geo::MosaicMasks),
    MosaicOverlap {
        layout: rg_geo::MosaicLayout,
        masks: Option<Vec<ClipMask>>,
        builder: rg_geo::OverlapDagBuilder,
    },
    Camera(rg_plan::NativeView),
}

pub(super) struct ActiveQuery {
    pub(super) id: QueryId,
    pub(super) inputs: Vec<InputBinding>,
    /// Logical scene slots can alias the same physical source and band.
    pub(super) input_slots: usize,
    pub(super) program: QueryProgram,
    pub(super) output: OutputSpec,
    pub(super) target: Target,
    /// Fair HTTP slots across the scenes of a mosaic query.
    pub(super) mosaic_slots: Option<SceneSlots>,
    /// Partial-order mosaic admission with dynamic coverage early-cancellation.
    pub(super) frontier: Option<MosaicFrontier>,
    /// Manifest tile IDs the host dropped from its mosaic manifest, as
    /// reported by [`Engine::drop_mosaic_tiles`] before the frontier was
    /// built (sorted, deduplicated). Never coverage witnesses. Later reports
    /// go straight to the frontier.
    pub(super) dropped_tiles: Vec<u32>,
    /// The host called [`Engine::drop_mosaic_tiles`] (possibly with no IDs)
    /// for this manifest. Until it does, silence cannot be told from "no
    /// coarse tile dropped", so no coarse tile witnesses another.
    pub(super) coarse_drop_ack: bool,
    pub(super) resample: ResampleMode,
    /// Keep room for one runnable output while admitting physical blocks. Reset when this
    /// group drains. Tokens held by the caller are charged separately in arena_used.
    pub(super) largest_admitted_output: usize,
    pub(super) plan: Option<Plan>,
    pub(super) reproj_meta: Option<ReprojPlanMeta>,
    pub(super) pending_view: Option<Vec<u8>>,
    /// Geometry already published as `NativeView` whose analytics masks and
    /// schedule are built on the following poll (two-phase planning).
    pub(super) staged: Option<StagedView>,
    pub(super) retained_rows: BTreeMap<u32, u32>,
    pub(super) next_admit_idx: usize,
    pub(super) resident_candidates: BTreeSet<usize>,
    pub(super) prioritize_levels: bool,
    pub(super) admitted_units: BTreeSet<UnitId>,
    pub(super) physical_offsets: BTreeSet<(SourceId, u64)>,
    /// Exclusive coarse admission limit. Zero opens admission to fine units.
    pub(super) underlay_units: usize,
    pub(super) awaiting_first_headers: Option<(FetchId, usize)>,
    pub(super) completed_units: BTreeSet<UnitId>,
    pub(super) ready_queue: VecDeque<UnitId>,
    pub(super) native_hist: Option<NativeHistogram>,
    pub(super) hist_partials: BTreeMap<UnitId, Histogram>,
    pub(super) stats: QueryStats,
    pub(super) failed: Option<ExecError>,
    /// Host clock at submission, when the host supplies one.
    pub(super) submitted_ms: Option<f64>,
    /// Coarse prefix units (`plan.units[..coarse_units]`) not yet executed or cancelled.
    /// Unlike `underlay_units`, never reset by tail pipelining.
    pub(super) coarse_units: usize,
    pub(super) coarse_left: usize,
}

impl ActiveQuery {
    /// Executed plus dynamically cancelled units.
    pub(super) fn resolved_units(&self) -> usize {
        self.completed_units.len() + self.frontier.as_ref().map_or(0, |f| f.skipped.len())
    }

    /// Executed or cancelled units of the coarse prefix, counting those of
    /// tiles that wait on coverage evidence (`MosaicFrontier::deferred`): a
    /// coarse tile waiting on an upper coarse tile, or released when that
    /// witness fails, must not cost the fine stage a round trip. Released, it
    /// is admitted ahead of every non-resident fine unit; a cached (resident)
    /// fine unit that is ready may still run ahead of it while physical
    /// ranges are queued (see the admission loop's resident candidates).
    pub(super) fn resolved_coarse(&self) -> usize {
        let executed = self
            .completed_units
            .iter()
            .filter(|u| (u.0 as usize) < self.underlay_units)
            .count();
        executed
            + self.frontier.as_ref().map_or(0, |f| {
                let deferred = f.deferred.range(..self.underlay_units).filter(|&&i| {
                    !f.skipped.contains(&i) && !self.completed_units.contains(&UnitId(i as u32))
                });
                f.skipped.range(..self.underlay_units).count() + deferred.count()
            })
    }

    pub(super) fn skipped(&self, index: usize) -> bool {
        self.frontier
            .as_ref()
            .is_some_and(|f| f.skipped.contains(&index))
    }

    /// Record `n` coarse prefix units as executed or cancelled. The last one stamps
    /// coarse coverage on the host clock.
    pub(super) fn resolve_coarse(&mut self, n: usize, clock: Option<f64>) {
        if n == 0 || self.coarse_left == 0 {
            return;
        }
        self.coarse_left = self.coarse_left.saturating_sub(n);
        if self.coarse_left == 0 {
            self.stats.timeline.coarse_coverage_ms = Engine::since(clock, self.submitted_ms);
        }
    }
}

/// Several tiles may become ready in one coalesced ingest, and a frontier tile
/// can be admitted behind an already queued, higher unit ID. Camera and mosaic
/// unit IDs follow the manifest's center-out order, independent of TIFF byte offsets.
pub(super) fn enqueue_ready(queue: &mut VecDeque<UnitId>, id: UnitId, target: &Target) {
    if matches!(target, Target::Camera { .. } | Target::Mosaic { .. })
        && queue.back().is_some_and(|&last| last > id)
    {
        let pos = queue.partition_point(|&queued| queued < id);
        queue.insert(pos, id);
    } else {
        queue.push_back(id);
    }
}
