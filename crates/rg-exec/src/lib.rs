//! Sans-IO deterministic streaming execution engine with fixed byte-budgeted arena,
//! atomic consumer-side admission, streaming HTTP range coalescing, Belady's MIN eviction,
//! dual output ports (display + deterministic histogram), `cogzilla-proj` reprojection,
//! and monotone row-watermark readiness.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cogzilla_proj::CrsModel;
use cogzilla_tiff::{CogIndex, SparseParseResult};
use rg_core::{
    BlockKey, FetchId, FragToken, LANES, ObjectId, ObjectRef, PixelFormat, QueryId, Rect, SourceId,
    UnitId, WorkBudget,
};
use rg_expr::{Expr, Program};
use rg_format::{FormatError, SparseCogParser, StreamBlockDecoder};
use rg_kernel::{
    ColorRamp, DdSketch, Frame, Histogram, ResampleMode, RgbStretch, RowView, SourceWindow,
    decode_sample_f64, pack_rgb_rgba8,
};
use rg_geo::{ClipMask, OverlapDag, ReprojPlanMeta, ReprojTarget};
use rg_plan::{
    CoalescedBlock, CoalescedRange, InputBinding, MinSimReport, NativeTileMode, Plan, PlanError,
    coalesce_block_ranges_where, optimize_block_ranges,
};
use thiserror::Error;

mod coverage;
use coverage::{MosaicFrontier, ValidityCache};
mod first_paint;
use first_paint::SplitBlock;

mod inspect;
pub use inspect::{
    MERCATOR_CAP, MERCATOR_MAX_LAT, PointInspection, SourceBounds3857, footprint_3857,
};

mod native;
use native::{HistogramCache, NativeHistogram, SceneSlots, TileAnalytics};
mod network;
mod retention;
pub use native::{NativeQuerySpec, NativeRgbQuerySpec, NativeStats, StripData};
pub use retention::DrainPolicy;
use retention::RangeUse;
pub use rg_geo::{Camera3857, MosaicResidency, MosaicScene};
pub use rg_plan::{NativeTileSpec, NetworkCost, Transport};

#[derive(Debug, Error)]
pub enum ExecError {
    #[error("expression input count does not match the supplied bindings")]
    InvalidInputs,
    #[error("output format {0:?} is not supported by this query path")]
    UnsupportedFormat(PixelFormat),
    #[error("source {0:?} was replaced during the query")]
    SourceReplaced(SourceId),
    #[error("format error: {0}")]
    Format(#[from] FormatError),
    #[error("plan error: {0}")]
    Plan(#[from] PlanError),
    #[error("fetch {0:?} failed: {1}")]
    FetchFailed(FetchId, String),
    #[error("HTTP range contract violation on {0:?}: {1}")]
    RangeContract(FetchId, String),
}

impl ExecError {
    /// Stable failure codes returned by the WASM poll ABI.
    pub fn poll_code(&self) -> i32 {
        match self {
            Self::Plan(PlanError::GridMismatch { .. }) => -2,
            _ => -1,
        }
    }
}

/// Engine-wide static configuration.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// Hard memory ceiling for decoded block storage + active fragments (bytes).
    pub arena_bytes: usize,
    /// Maximum concurrent fetches in flight.
    pub max_inflight_fetches: usize,
    /// Vertical subdivision of each tile into streaming row bands (e.g. 16 or 32 rows).
    pub streaming_band_rows: u32,
    /// Initial metadata header probe size (bytes).
    pub header_probe_bytes: u64,
    /// Maximum byte gap between two admitted blocks to merge into one coalesced HTTP GET.
    pub coalesce_max_gap_bytes: u64,
    /// Maximum span of a merged block GET. An indivisible larger block may also serve contained ranges.
    pub coalesce_max_span_bytes: u64,
    /// Retain completed blocks in the engine-wide warm LRU cache across queries (default: true).
    pub retain_warm: bool,
    /// Default tail budget for a GET until its transport policy is known.
    pub drain_policy: DrainPolicy,
    /// Stop decoding each block at its exact row horizon (`PlannedBlock::needed_rows`) and
    /// cancel HTTP ranges whose blocks all reached theirs (default: true). `false` decodes
    /// whole blocks, the full-tile baseline.
    pub early_stop: bool,
    /// Cancel mosaic tiles once streamed upper data provably hides them (default: true).
    pub dynamic_coverage: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            arena_bytes: 16 * 1024 * 1024, // 16 MiB default cap
            max_inflight_fetches: 6,
            streaming_band_rows: 16,
            header_probe_bytes: 64 * 1024,
            coalesce_max_gap_bytes: 64 * 1024,
            coalesce_max_span_bytes: 2 * 1024 * 1024,
            retain_warm: true,
            drain_policy: DrainPolicy::default(),
            early_stop: true,
            dynamic_coverage: true,
        }
    }
}

/// Output specification for a query (supports simultaneous display + streaming histogram ports).
#[derive(Debug, Clone)]
pub struct OutputSpec {
    pub format: PixelFormat,
    pub ramp: Option<ColorRamp>,
    /// Optional dual-port histogram accumulator `(min, max, num_bins)` evaluated in the same SIMD pass.
    pub histogram: Option<(f32, f32, usize)>,
}

/// Declarative query submitted to `Engine`.
#[derive(Debug, Clone)]
pub struct QuerySpec {
    pub inputs: Vec<InputBinding>,
    pub window: Rect,
    /// If `Some`, reprojects inputs into the target CRS & grid using `cogzilla-proj`.
    pub reproj: Option<ReprojTarget>,
    pub resample: ResampleMode,
    pub program: Program,
    pub output: OutputSpec,
}

/// Telemetry counters proving overlap, coalescing efficiency, and bounded memory.
#[derive(Debug, Clone, Default)]
pub struct QueryStats {
    pub native: NativeStats,
    pub bytes_ingested_metadata: u64,
    pub bytes_ingested_blocks: u64,
    pub total_planned_block_bytes: u64,
    /// Block bytes ingested when the *first* output fragment was emitted.
    pub first_emit_at_block_bytes: Option<u64>,
    pub units_emitted: u32,
    pub blocks_fetched: u32,
    pub http_block_fetches: u32,
    pub blocks_evicted: u32,
    pub peak_arena_bytes: usize,
    pub resolved_ifd: u16,
    pub min_sim: Option<MinSimReport>,
    /// Final histogram reduced in unit order for windows or physical tile/row order for cameras.
    pub histogram: Option<Histogram>,
    pub sketch: Option<DdSketch>,
    /// Row-horizon early stop and HTTP early-cancel counters for this query's blocks.
    pub early_stop: EarlyStopStats,
    /// Milliseconds from submission, on the host clock set by [`Engine::set_clock_ms`].
    /// `None` when the host never set a clock or the milestone does not apply.
    pub timeline: Timeline,
}

/// Decode work and network bytes saved by stopping blocks at their row horizon.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EarlyStopStats {
    /// Blocks settled short of their full height because no unit reads further rows.
    pub early_stop_blocks: u32,
    /// Rows never inflated or predictor-reversed (`height - stop_row` per stopped block).
    pub rows_saved: u64,
    /// Rows inflated and predictor-reversed across every block this query settled.
    pub rows_decoded: u64,
    /// HTTP ranges cancelled because every block they carried reached its horizon.
    pub fetches_cancelled: u32,
    /// Bytes of those ranges never delivered (requested end minus delivered cursor).
    pub bytes_cancelled: u64,
    /// Cached partial blocks re-fetched because this query needs rows past their horizon.
    pub partial_refetches: u32,
}

/// Host-clock milestones of a query, relative to its submission.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timeline {
    /// First display output (screen fragment or native strip).
    pub first_emit_ms: Option<f64>,
    /// Every coarse underlay unit resolved: the whole view has coarse coverage.
    /// Only plans with a coarse prefix (native camera, mosaic, adaptive native) set it.
    pub coarse_coverage_ms: Option<f64>,
    /// The query reported `Done`.
    pub complete_ms: Option<f64>,
}

/// Bidirectional interning table mapping logical [`ObjectRef`]s (`SourceId` + relative path)
/// to compact [`ObjectId`] handles used by coalescing and fetch scheduling.
#[derive(Debug, Clone)]
pub struct ObjectTable {
    by_ref: BTreeMap<ObjectRef, ObjectId>,
    by_id: BTreeMap<ObjectId, ObjectRef>,
    next_dynamic_id: Option<u32>,
}

const DYNAMIC_OBJECT_BASE: u32 = 0x8000_0000;

impl Default for ObjectTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectTable {
    pub fn new() -> Self {
        Self {
            by_ref: BTreeMap::new(),
            by_id: BTreeMap::new(),
            // Reserve low IDs (< 0x8000_0000) for single-file root objects (`ObjectId(source.0)`).
            next_dynamic_id: Some(DYNAMIC_OBJECT_BASE),
        }
    }

    /// Ensure the single-file root object for `source` is interned.
    /// Sources with `source.0 < 0x8000_0000` receive `ObjectId(source.0)`; higher IDs
    /// allocate from the disjoint dynamic pool so root and child handles never collide.
    pub fn intern_root(&mut self, source: SourceId) -> ObjectId {
        let obj = ObjectRef::root(source);
        if let Some(&id) = self.by_ref.get(&obj) {
            return id;
        }
        let id = if source.0 < DYNAMIC_OBJECT_BASE {
            ObjectId(source.0)
        } else {
            self.alloc_dynamic()
                .expect("ObjectTable dynamic ObjectId space exhausted")
        };
        self.by_ref.insert(obj.clone(), id);
        self.by_id.insert(id, obj);
        id
    }

    /// Intern a child object (e.g. a Zarr v2 chunk key or Zarr v3 shard key).
    /// Returns `None` only if the 2^31 dynamic ID space is exhausted.
    pub fn intern(&mut self, obj: ObjectRef) -> Option<ObjectId> {
        if let Some(&id) = self.by_ref.get(&obj) {
            return Some(id);
        }
        if obj.path.is_empty() && obj.root.0 < DYNAMIC_OBJECT_BASE {
            let id = ObjectId(obj.root.0);
            self.by_ref.insert(obj.clone(), id);
            self.by_id.insert(id, obj);
            return Some(id);
        }
        let id = self.alloc_dynamic()?;
        self.by_ref.insert(obj.clone(), id);
        self.by_id.insert(id, obj);
        Some(id)
    }

    fn alloc_dynamic(&mut self) -> Option<ObjectId> {
        let raw = self.next_dynamic_id?;
        self.next_dynamic_id = raw.checked_add(1);
        Some(ObjectId(raw))
    }

    #[inline]
    pub fn resolve(&self, id: ObjectId) -> Option<&ObjectRef> {
        self.by_id.get(&id)
    }
}

/// Action returned by `Engine::poll(budget)` to the host driver (JS Worker or native SimNet).
#[derive(Debug)]
pub enum Action {
    Fetch {
        id: FetchId,
        source: SourceId,
        offset: u64,
        len: u64,
    },
    Cancel {
        id: FetchId,
    },
    Emit {
        query: QueryId,
        rect: Rect,
        format: PixelFormat,
        data: Vec<u8>,
        token: FragToken,
    },
    NativeView(Vec<u8>),
    NativeStrip {
        query: QueryId,
        tile_id: u32,
        ifd: u16,
        tx: u32,
        ty: u32,
        row_start: u32,
        row_count: u32,
        tile_w: u32,
        tile_h: u32,
        format: PixelFormat,
        data: StripData,
        token: FragToken,
    },
    Done {
        query: QueryId,
        stats: QueryStats,
    },
    Failed {
        query: QueryId,
        err: ExecError,
    },
    Yield,
    Idle,
}

/// HTTP response header metadata checked by `Engine::response_begin` (sans-IO range contract).
#[derive(Debug, Clone)]
pub struct ResponseMeta {
    pub status: u16,
    pub content_range_start: Option<u64>,
    pub content_range_end_inclusive: Option<u64>,
    pub content_length: Option<u64>,
    pub validator: Option<String>,
}

enum BlockState {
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
    fn watermark(&self) -> u32 {
        match self {
            Self::Decoding { decoder, .. } => decoder.watermark(),
            Self::Complete { rows, .. } => *rows,
        }
    }

    /// Whether this block can still provide `rows` rows. A settled block stopped short
    /// of them, or a decoder that already stopped short, never can.
    #[inline]
    fn can_reach(&self, rows: u32) -> bool {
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
    fn dep_ready(&self, dep: &rg_plan::BlockDep) -> bool {
        self.dep_row_base(dep)
            .and_then(|base| base.checked_add(dep.row_end))
            .is_some_and(|needed| self.watermark() >= needed)
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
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
    fn row_bytes(&self, row: u32) -> &[u8] {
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
    fn dep_rows_bytes(&self, dep: &rg_plan::BlockDep, rows: std::ops::Range<u32>) -> &[u8] {
        let base = self.dep_row_base(dep).expect("dep slice overflow");
        self.rows_bytes((base + rows.start)..(base + rows.end))
    }

    #[inline]
    fn spec(&self) -> rg_format::BlockSpec {
        match self {
            Self::Decoding { decoder, .. } => decoder.spec(),
            Self::Complete { spec, .. } => *spec,
        }
    }
}

struct CachedBlock {
    bytes_seen: u64,
    last_ingest: u64,
    state: BlockState,
    /// Dynamic pins: number of admitted (not yet executed) units depending on this block.
    pins: u32,
    /// Static remaining uses in the active query plan.
    remaining_uses: u32,
    /// Monotonic tick for warm LRU eviction when `remaining_uses == 0 && pins == 0`.
    last_touch: u64,
}

enum FetchKind {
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
    fn source(&self) -> SourceId {
        match self {
            Self::Metadata { source, .. } | Self::CoalescedBlocks { source, .. } => *source,
        }
    }

    fn remaining_bytes(&self) -> u64 {
        match self {
            Self::Metadata { len, buf, .. } => len.saturating_sub(buf.len() as u64),
            Self::CoalescedBlocks {
                expected_end,
                cursor,
                ..
            } => expected_end.saturating_sub(*cursor),
        }
    }

    fn is_background(&self) -> bool {
        matches!(
            self,
            Self::CoalescedBlocks {
                usage: RangeUse::Detached,
                ..
            }
        )
    }
}

enum Target {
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
enum QueryProgram {
    Scalar(Program),
    Rgb {
        programs: [Program; 3],
        stretch: RgbStretch,
    },
}

impl QueryProgram {
    /// Histograms are scalar-only; RGB queries never configure one.
    fn scalar(&self) -> Option<&Program> {
        match self {
            Self::Scalar(p) => Some(p),
            Self::Rgb { .. } => None,
        }
    }

    fn max_inputs(&self) -> usize {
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
type MosaicReady = (
    rg_geo::MosaicLayout,
    Option<Vec<ClipMask>>,
    Option<OverlapDag>,
);

enum StagedView {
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

struct ActiveQuery {
    id: QueryId,
    inputs: Vec<InputBinding>,
    /// Logical scene slots can alias the same physical source and band.
    input_slots: usize,
    program: QueryProgram,
    output: OutputSpec,
    target: Target,
    /// Fair HTTP slots across the scenes of a mosaic query.
    mosaic_slots: Option<SceneSlots>,
    /// Partial-order mosaic admission with dynamic coverage early-cancellation.
    frontier: Option<MosaicFrontier>,
    /// Manifest tile IDs the host dropped from its mosaic manifest, as
    /// reported by [`Engine::drop_mosaic_tiles`] before the frontier was
    /// built (sorted, deduplicated). Never coverage witnesses. Later reports
    /// go straight to the frontier.
    dropped_tiles: Vec<u32>,
    /// The host called [`Engine::drop_mosaic_tiles`] (possibly with no IDs)
    /// for this manifest. Until it does, silence cannot be told from "no
    /// coarse tile dropped", so no coarse tile witnesses another.
    coarse_drop_ack: bool,
    resample: ResampleMode,
    /// Keep room for one runnable output while admitting physical blocks. Reset when this
    /// group drains. Tokens held by the caller are charged separately in arena_used.
    largest_admitted_output: usize,
    plan: Option<Plan>,
    reproj_meta: Option<ReprojPlanMeta>,
    pending_view: Option<Vec<u8>>,
    /// Geometry already published as `NativeView` whose analytics masks and
    /// schedule are built on the following poll (two-phase planning).
    staged: Option<StagedView>,
    retained_rows: BTreeMap<u32, u32>,
    next_admit_idx: usize,
    resident_candidates: BTreeSet<usize>,
    prioritize_levels: bool,
    admitted_units: BTreeSet<UnitId>,
    physical_offsets: BTreeSet<(SourceId, u64)>,
    /// Exclusive coarse admission limit. Zero opens admission to fine units.
    underlay_units: usize,
    awaiting_first_headers: Option<(FetchId, usize)>,
    completed_units: BTreeSet<UnitId>,
    ready_queue: VecDeque<UnitId>,
    native_hist: Option<NativeHistogram>,
    hist_partials: BTreeMap<UnitId, Histogram>,
    stats: QueryStats,
    failed: Option<ExecError>,
    /// Host clock at submission, when the host supplies one.
    submitted_ms: Option<f64>,
    /// Coarse prefix units (`plan.units[..coarse_units]`) not yet executed or cancelled.
    /// Unlike `underlay_units`, never reset by tail pipelining.
    coarse_units: usize,
    coarse_left: usize,
}

impl ActiveQuery {
    /// Executed plus dynamically cancelled units.
    fn resolved_units(&self) -> usize {
        self.completed_units.len() + self.frontier.as_ref().map_or(0, |f| f.skipped.len())
    }

    /// Executed or cancelled units of the coarse prefix, counting those of
    /// tiles that wait on coverage evidence (`MosaicFrontier::deferred`): a
    /// coarse tile waiting on an upper coarse tile, or released when that
    /// witness fails, must not cost the fine stage a round trip. Released, it
    /// is admitted ahead of every non-resident fine unit; a cached (resident)
    /// fine unit that is ready may still run ahead of it while physical
    /// ranges are queued (see the admission loop's resident candidates).
    fn resolved_coarse(&self) -> usize {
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

    fn skipped(&self, index: usize) -> bool {
        self.frontier
            .as_ref()
            .is_some_and(|f| f.skipped.contains(&index))
    }

    /// Record `n` coarse prefix units as executed or cancelled. The last one stamps
    /// coarse coverage on the host clock.
    fn resolve_coarse(&mut self, n: usize, clock: Option<f64>) {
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
fn enqueue_ready(queue: &mut VecDeque<UnitId>, id: UnitId, target: &Target) {
    if matches!(target, Target::Camera { .. } | Target::Mosaic { .. })
        && queue.back().is_some_and(|&last| last > id)
    {
        let pos = queue.partition_point(|&queued| queued < id);
        queue.insert(pos, id);
    } else {
        queue.push_back(id);
    }
}

fn camera_tile_mode(
    tile: &NativeTileSpec,
    complete: bool,
    retained_rows: &BTreeMap<u32, u32>,
    histogram: Option<&NativeHistogram>,
) -> NativeTileMode {
    let analytics =
        histogram.is_some_and(|h| !matches!(h.masks[tile.tile_id as usize], ClipMask::Empty));
    if complete {
        if analytics && retained_rows.get(&tile.tile_id) != Some(&tile.valid_rect.height()) {
            NativeTileMode::HistogramOnly
        } else {
            NativeTileMode::Skip
        }
    } else if let Some(&rows) = retained_rows.get(&tile.tile_id)
        && rows > 0
        && tile.valid_rect.height() > 1
    {
        NativeTileMode::Resume {
            rows,
            histogram_prefix: analytics,
        }
    } else {
        NativeTileMode::Display
    }
}

/// Deterministic, sans-IO streaming raster execution engine.
pub struct Engine {
    cfg: Config,
    network: network::Network,
    fixed_coalescing: bool,
    split_block: Option<SplitBlock>,
    native_gpu_bytes: u64,
    next_query_id: u32,
    next_fetch_id: u64,
    next_frag_token: u64,
    tick: u64,

    /// Engine-wide metadata cache & sparse parsers.
    sources: BTreeMap<SourceId, CogIndex>,
    level_boundaries: BTreeMap<SourceId, Vec<u64>>,
    validators: BTreeMap<SourceId, String>,
    meta_parsers: BTreeMap<SourceId, SparseCogParser>,
    pending_meta_sources: BTreeSet<SourceId>,

    /// Engine-wide decoded block cache + arena accounting + reusable buffer pools.
    blocks: BTreeMap<BlockKey, CachedBlock>,
    /// Blocks that reached their row horizon during the current ingest. Their remaining
    /// bytes are dropped from every range that carries them (see `retire_stopped_blocks`).
    stopped_blocks: Vec<BlockKey>,
    /// Host-supplied monotonic clock for `QueryStats::timeline`.
    clock_ms: Option<f64>,
    arena_used: usize,
    arena_peak: usize,
    unreleased_frags: BTreeMap<FragToken, usize>,
    block_buf_pool: Vec<Vec<u8>>,
    frag_buf_pool: Vec<Vec<u8>>,
    pool_bytes: usize,

    /// Active fetches & pending actions.
    fetches: BTreeMap<FetchId, FetchKind>,
    pending_meta_ranges: VecDeque<(SourceId, u64, u64)>,
    planned_ranges: VecDeque<CoalescedRange>,
    drain: Option<FetchId>,
    draining_enabled: bool,
    pending_actions: VecDeque<Action>,

    /// Active query.
    query: Option<ActiveQuery>,
    native_stats: NativeStats,
    histogram_cache: HistogramCache,
    /// Validity of fully streamed mosaic textures, for later coverage proofs.
    validity: ValidityCache,

    /// Reusable L1-resident SIMD VM frame + on-the-fly reprojection coordinate scratch.
    frame: Frame,
    warp_u_scratch: Vec<f32>,
    warp_v_scratch: Vec<f32>,

    /// Inputs + program of the last non-probe submission, kept after completion for
    /// `inspect_point_3857`, plus lazily built per-source CRS models.
    /// Painter-ordered binding groups (one for a single layer), bottom to top.
    inspect_ctx: Option<(Vec<Vec<InputBinding>>, QueryProgram)>,
    identity_program: Program,
    crs_cache: BTreeMap<SourceId, Option<CrsModel>>,
}

fn physical_level_boundaries(cog: &CogIndex) -> Vec<u64> {
    if cog.ifds.len() < 2 {
        return Vec::new();
    }
    // Most COGs store each level in a disjoint region. For those, keep only
    // one boundary per level and avoid allocating a second full tile index.
    let mut extents: Vec<_> = cog
        .ifds
        .iter()
        .filter_map(|meta| {
            let mut offsets = meta
                .tile_offsets
                .iter()
                .zip(&meta.tile_byte_counts)
                .filter(|(_, len)| **len > 0)
                .map(|(&offset, _)| offset);
            let first = offsets.next()?;
            Some(offsets.fold((first, first), |(lo, hi), off| (lo.min(off), hi.max(off))))
        })
        .collect();
    extents.sort_unstable();
    if extents.windows(2).all(|pair| pair[0].1 < pair[1].0) {
        return extents.into_iter().skip(1).map(|(lo, _)| lo).collect();
    }

    let mut offsets: Vec<_> = cog
        .ifds
        .iter()
        .enumerate()
        .flat_map(|(ifd, meta)| {
            meta.tile_offsets
                .iter()
                .zip(&meta.tile_byte_counts)
                .filter(|(_, len)| **len > 0)
                .map(move |(&offset, _)| (offset, ifd))
        })
        .collect();
    offsets.sort_unstable();
    offsets
        .windows(2)
        .filter(|pair| pair[0].1 != pair[1].1)
        .map(|pair| pair[1].0)
        .collect()
}

impl Engine {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            network: network::Network::default(),
            fixed_coalescing: false,
            split_block: None,
            native_gpu_bytes: rg_plan::DEFAULT_GPU_BYTES,
            next_query_id: 1,
            next_fetch_id: 1,
            next_frag_token: 1,
            tick: 0,
            sources: BTreeMap::new(),
            level_boundaries: BTreeMap::new(),
            validators: BTreeMap::new(),
            meta_parsers: BTreeMap::new(),
            pending_meta_sources: BTreeSet::new(),
            blocks: BTreeMap::new(),
            stopped_blocks: Vec::new(),
            clock_ms: None,
            arena_used: 0,
            arena_peak: 0,
            unreleased_frags: BTreeMap::new(),
            block_buf_pool: Vec::new(),
            frag_buf_pool: Vec::new(),
            pool_bytes: 0,
            fetches: BTreeMap::new(),
            pending_meta_ranges: VecDeque::new(),
            planned_ranges: VecDeque::new(),
            drain: None,
            draining_enabled: true,
            pending_actions: VecDeque::new(),
            query: None,
            native_stats: NativeStats::default(),
            histogram_cache: HistogramCache::default(),
            validity: ValidityCache::default(),
            frame: Frame::new(),
            warp_u_scratch: Vec::new(),
            warp_v_scratch: Vec::new(),
            inspect_ctx: None,
            identity_program: Program::compile(&Expr::band(0)).expect("b0 compiles"),
            crs_cache: BTreeMap::new(),
        }
    }

    pub fn register_source_index(&mut self, source: SourceId, index: CogIndex) {
        self.level_boundaries.remove(&source);
        self.crs_cache.remove(&source);
        if self.sources.insert(source, index).is_some() {
            if let Some(q) = &self.query
                && q.inputs.iter().any(|i| i.source == source)
            {
                let query = q.id;
                self.teardown_active_query();
                self.pending_actions.push_back(Action::Failed {
                    query,
                    err: ExecError::SourceReplaced(source),
                });
            }
            self.histogram_cache.invalidate(source);
            self.validity.invalidate(source);
            self.validators.remove(&source);
            // Retained or draining GETs for the old revision must not feed new decoders.
            let stale: Vec<_> = self
                .fetches
                .iter()
                .filter(|(_, f)| f.source() == source)
                .map(|(&id, _)| id)
                .collect();
            for id in stale {
                self.discard_fetch(id, true);
            }
            if self.split_block_key().is_some_and(|k| k.source == source) {
                self.clear_split_block();
            }
            self.blocks.retain(|key, block| {
                if key.source != source {
                    return true;
                }
                Self::release_arena_bytes(&mut self.arena_used, block.state.allocated_bytes());
                false
            });
            self.assert_arena_accounting();
        }
    }

    pub fn arena_used(&self) -> usize {
        self.arena_used
    }

    // Take just the counter so block-map retain closures can release charges in place.
    fn release_arena_bytes(used: &mut usize, bytes: usize) {
        debug_assert!(*used >= bytes);
        *used = used.saturating_sub(bytes);
    }

    fn assert_arena_accounting(&self) {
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

    pub fn arena_peak(&self) -> usize {
        self.arena_peak
    }

    pub fn set_budget(&mut self, arena_bytes: usize, streaming_band_rows: u32) {
        self.cfg.arena_bytes = arena_bytes;
        self.cfg.streaming_band_rows = streaming_band_rows.max(1);
        let empty = BTreeSet::new();
        if !self.evict_for(0, usize::MAX, &empty) {
            if let Some(q) = self.query.as_mut() {
                q.failed = Some(
                    PlanError::BudgetInfeasible {
                        needed: self.arena_used,
                        budget: arena_bytes,
                    }
                    .into(),
                );
            }
        }
    }

    pub fn set_native_gpu_budget(&mut self, bytes: u64) {
        self.native_gpu_bytes = bytes;
    }

    /// Associate a source with its host-assigned origin and update that pool's transport.
    /// All sources on the origin share its timing estimates. The current manual or
    /// adaptive coalescing policy is preserved.
    pub fn set_transport(&mut self, source: SourceId, origin: u32, transport: Transport) {
        self.network.configure(source, origin, transport);
    }

    /// Resume cost-based scheduling with the current limits and learned origin estimates.
    pub fn use_adaptive_coalescing(&mut self) {
        self.fixed_coalescing = false;
    }

    pub fn network_estimate(&self, source: SourceId) -> Option<NetworkCost> {
        self.network
            .origin(source)
            .map(|origin| self.network.estimate(origin))
    }

    /// Supply request-to-first-byte RTT and monotonic body start/end timestamps
    /// before fetch_end. Stale fetch IDs and unreliable short samples are ignored.
    pub fn observe_fetch(&mut self, id: FetchId, rtt_ms: u32, start_ms: u64, end_ms: u64) {
        self.network.observe(id, rtt_ms, start_ms, end_ms);
    }

    /// Switch all sources back to explicit gap, span, concurrency, and probe limits.
    pub fn set_coalescing(
        &mut self,
        max_gap_bytes: u64,
        max_span_bytes: u64,
        max_inflight: usize,
        header_probe_bytes: u64,
    ) {
        self.fixed_coalescing = true;
        if let Some(q) = &mut self.query {
            q.awaiting_first_headers = None;
        }
        self.cfg.coalesce_max_gap_bytes = max_gap_bytes;
        self.cfg.coalesce_max_span_bytes = max_span_bytes;
        self.cfg.max_inflight_fetches = max_inflight.max(1);
        if header_probe_bytes >= 16 * 1024 {
            self.cfg.header_probe_bytes = header_probe_bytes;
        }
    }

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
        camera: Camera3857,
        program: Program,
        have: Vec<(u16, u32, u32)>,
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
                camera,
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
        camera: Camera3857,
        program: Program,
        have: Vec<(u16, u32, u32)>,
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
        camera: Camera3857,
        program: Program,
        have: Vec<(u16, u32, u32)>,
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
                camera,
                have,
                analytics: true,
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
    /// [`rg_geo::MosaicLayout::clip_masks`]), reduced in painter order.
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
            rg_geo::ResidentPixels::default(),
            analytics,
            histogram,
        )
    }

    /// Submit a mosaic with per-texture opacity certificates from the renderer.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_native_mosaic_with_pixels(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        program: Program,
        have: MosaicResidency,
        pixels: rg_geo::ResidentPixels,
        analytics: bool,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        let mut inputs: Vec<InputBinding> = Vec::new();
        for input in scenes
            .iter()
            .filter(|s| s.intersects(camera).unwrap_or(true))
            .flat_map(|s| s.inputs.iter().copied())
        {
            if !inputs.contains(&input) {
                inputs.push(input);
            }
        }
        self.start_query(
            inputs,
            QueryProgram::Scalar(program),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram: histogram.filter(|_| analytics),
            },
            ResampleMode::Nearest,
            Target::Mosaic {
                analytics,
                camera,
                scenes,
                have,
                pixels,
            },
        )
    }

    /// Submit a 3-channel True-Color RGB camera query emitting `PixelFormat::Rgba8` native strips.
    pub fn submit_native_camera_rgb(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: Camera3857,
        programs: [Program; 3],
        stretch: RgbStretch,
        have: Vec<(u16, u32, u32)>,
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
                camera,
                have,
                analytics: false,
            },
        )
    }

    /// Fully evaluated tiles whose physical inputs have finished, even if the camera
    /// query is cancelled before other tiles finish. Only completed blocks can be evicted.
    pub fn completed_native_tiles(&self) -> impl Iterator<Item = u32> + '_ {
        self.query
            .iter()
            .filter(|q| q.failed.is_none())
            .flat_map(|q| {
                q.plan.iter().flat_map(|plan| &plan.units).filter_map(|u| {
                    let t = u.native_tile?;
                    (!u.histogram_only
                        && u.output_rect.y1 == t.valid_rect.height()
                        && q.completed_units.contains(&u.id)
                        // GPU residency needs the physically complete block. A block
                        // settled at a shorter row horizon never qualifies, whatever
                        // the plan says.
                        && u.deps.iter().all(|d| {
                            self.blocks.get(&d.block).is_none_or(|b| {
                                matches!(b.state, BlockState::Complete { rows, spec, .. }
                                    if Some(rows) == spec.total_rows())
                            })
                        }))
                    .then_some(t.tile_id)
                })
            })
    }

    /// Register an uploaded prefix in the new manifest before the next budgeted poll.
    /// For a complete resident tile the host also promises to supply its displayed
    /// R32UI values on request for viewport analytics.
    pub fn resume_native_rows(&mut self, query: QueryId, tile: u32, rows: u32) -> bool {
        let Some(q) = self.query.as_mut() else {
            return false;
        };
        if q.id != query
            || q.plan.is_some()
            || rows == 0
            || u64::from(tile) >= self.native_stats.tiles_visible
        {
            return false;
        }
        q.retained_rows.insert(tile, rows);
        true
    }

    /// The host dropped these tiles of the active query's mosaic manifest (a
    /// coarse tile over its texture size or GPU budget): they are never drawn,
    /// so never coverage witnesses. Hosts report drops when they receive the
    /// manifest, before polling again; the manifest is published before its
    /// overlap DAG, so no witness has counted yet. A report before the DAG is
    /// built is recorded for the frontier; a later one revokes the tiles'
    /// evidence at once and releases the tiles waiting on them, so their units
    /// are admitted (and fetched) on the next poll. Repeated IDs are ignored.
    /// Any accepted call, even with no IDs, acknowledges the drop protocol:
    /// only then, if it came before the DAG was built, may coarse tiles
    /// witness other coarse tiles. Returns `false` (recording nothing) for another query, a query without
    /// a published mosaic manifest, or an ID outside it.
    pub fn drop_mosaic_tiles(&mut self, query: QueryId, tiles: &[u32]) -> bool {
        let Some(q) = self.query.as_mut() else {
            return false;
        };
        let published = matches!(q.target, Target::Mosaic { .. })
            && (q.plan.is_some()
                || q.pending_view.is_some()
                || matches!(
                    q.staged,
                    Some(
                        StagedView::MosaicLayout(_)
                            | StagedView::MosaicMasks(_)
                            | StagedView::MosaicOverlap { .. }
                    )
                ));
        if q.id != query
            || !published
            || tiles
                .iter()
                .any(|&t| u64::from(t) >= self.native_stats.tiles_visible)
        {
            return false;
        }
        q.coarse_drop_ack = true;
        let skipped = match (&mut q.frontier, &q.plan) {
            // The frontier ignores repeated IDs itself.
            (Some(f), Some(plan)) => f.drop_tiles(tiles, plan),
            _ => {
                q.dropped_tiles.extend_from_slice(tiles);
                q.dropped_tiles.sort_unstable();
                q.dropped_tiles.dedup();
                Vec::new()
            }
        };
        if !skipped.is_empty() {
            self.skip_units(skipped);
        }
        true
    }

    /// Next resident R32UI strip needed for viewport analytics, if any.
    pub fn resident_analytics_request(&self) -> Option<[u32; 4]> {
        self.query
            .as_ref()?
            .native_hist
            .as_ref()?
            .shadow_request(self.cfg.streaming_band_rows.max(1))
    }

    pub fn supply_resident_analytics(
        &mut self,
        query: QueryId,
        tile: u32,
        y: u32,
        words: &[u32],
    ) -> bool {
        let Some(q) = self.query.as_mut() else {
            return false;
        };
        q.id == query
            && q.native_hist.as_mut().is_some_and(|hist| {
                hist.supply_shadow(
                    self.cfg.streaming_band_rows.max(1),
                    q.output.histogram,
                    tile,
                    y,
                    words,
                )
            })
    }

    /// Live counters, retained through completion and reset at the next submission.
    pub fn native_stats(&self) -> &NativeStats {
        &self.native_stats
    }

    fn start_query(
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
            Target::Window { .. }
            | Target::Camera { .. }
            | Target::Mosaic { .. }
            | Target::Probe => true,
            Target::Native { tiles, have, .. } => {
                let resident: BTreeSet<_> = have.iter().copied().collect();
                tiles
                    .iter()
                    .any(|t| !resident.contains(&(t.primary_ifd, t.tx, t.ty)))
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
        let failed = if invalid {
            Some(ExecError::InvalidInputs)
        } else if output.format == PixelFormat::R16ui {
            Some(ExecError::UnsupportedFormat(output.format))
        } else {
            None
        };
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
        let input_slots = match &target {
            Target::Mosaic { scenes, .. } => {
                scenes.iter().map(|s| s.inputs.len()).max().unwrap_or(0)
            }
            _ => inputs.len(),
        };
        self.query = Some(ActiveQuery {
            id,
            input_slots,
            inputs,
            program,
            output,
            resample,
            target,
            mosaic_slots,
            frontier: None,
            dropped_tiles: Vec::new(),
            coarse_drop_ack: false,
            largest_admitted_output: 0,
            plan: None,
            reproj_meta: None,
            pending_view: None,
            staged: None,
            retained_rows: BTreeMap::new(),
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
            submitted_ms: self.clock_ms,
            coarse_units: 0,
            coarse_left: 0,
        });
        if self.fetches.values().any(FetchKind::is_background) {
            if self.pending_meta_sources.is_empty()
                && self.query.as_ref().is_some_and(|q| q.failed.is_none())
            {
                self.prepare_plan();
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

    fn release_dispatch(&mut self, id: FetchId) {
        if let Some(q) = &mut self.query {
            if q.awaiting_first_headers
                .is_some_and(|(first, _)| first == id)
            {
                q.awaiting_first_headers = None;
            }
        }
    }

    /// Validate HTTP response headers against the strict range & validator-pinning contract.
    pub fn response_begin(&mut self, id: FetchId, meta: &ResponseMeta) -> Result<(), ExecError> {
        let Some(kind) = self.fetches.get(&id) else {
            return Ok(());
        };
        if meta.status != 206 {
            return Err(ExecError::RangeContract(
                id,
                format!("expected HTTP 206 Partial Content, got {}", meta.status),
            ));
        }
        let (source, expected_start) = match kind {
            FetchKind::Metadata { source, offset, .. } => (*source, *offset),
            FetchKind::CoalescedBlocks { source, start, .. } => (*source, *start),
        };
        if let Some(ref v) = meta.validator {
            if let Some(pinned) = self.validators.get(&source) {
                if pinned != v {
                    return Err(ExecError::RangeContract(
                        id,
                        format!("source validator changed: pinned={pinned}, got={v}"),
                    ));
                }
            } else {
                self.validators.insert(source, v.clone());
            }
        }
        if let Some(rs) = meta.content_range_start {
            if rs != expected_start {
                return Err(ExecError::RangeContract(
                    id,
                    format!("Content-Range start {rs} != requested {expected_start}"),
                ));
            }
        }
        self.release_dispatch(id);
        self.network.begin(id, source);
        Ok(())
    }

    /// Push an arbitrary network chunk for an in-flight fetch.
    ///
    /// For coalesced multi-block fetches, bytes are demuxed directly into each overlapping
    /// block's `StreamBlockDecoder::push_bytes` and gap bytes are discarded in O(1).
    /// Blocks complete and advance row watermarks *mid-response* while later blocks are still in flight.
    pub fn ingest_bytes(&mut self, id: FetchId, chunk: &[u8]) -> Result<(), ExecError> {
        self.release_dispatch(id);
        self.network.ingest(id, chunk.len());
        let is_meta = matches!(self.fetches.get(&id), Some(FetchKind::Metadata { .. }));
        if is_meta {
            if let Some(FetchKind::Metadata { buf, .. }) = self.fetches.get_mut(&id) {
                buf.extend_from_slice(chunk);
            }
            if let Some(q) = self.query.as_mut() {
                q.stats.bytes_ingested_metadata += chunk.len() as u64;
            }
            return Ok(());
        }

        // Classify both sides of a shared boundary even for hosts that deliver
        // an entire response in one read. Crossing it can cancel the unpaid tail.
        let (owned, tail) = chunk.split_at(self.foreground_bytes(id, chunk.len()));
        if !owned.is_empty() {
            self.ingest_blocks(id, owned)?;
        }
        if !tail.is_empty() {
            self.ingest_blocks(id, tail)?;
        }
        Ok(())
    }

    /// Demux one chunk of a coalesced GET into each overlapping block decoder.
    /// Gap bytes are discarded in O(1).
    fn ingest_blocks(&mut self, id: FetchId, chunk: &[u8]) -> Result<(), ExecError> {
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
                    // Settle blocks that stopped earlier in this chunk first, so their
                    // keys never linger to detach a later decoder of the same block.
                    self.retire_stopped_blocks();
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
        self.retire_stopped_blocks();
        Ok(())
    }

    fn decode_block_chunk(
        &mut self,
        key: BlockKey,
        data: &[u8],
        completes_now: bool,
    ) -> Result<bool, FormatError> {
        let Some(cb) = self.blocks.get_mut(&key) else {
            return Ok(completes_now);
        };
        cb.bytes_seen += data.len() as u64;
        self.tick += 1;
        cb.last_ingest = self.tick;
        let BlockState::Decoding { decoder, .. } = &mut cb.state else {
            return Ok(completes_now);
        };
        let prev_wm = decoder.watermark();
        let new_wm = decoder.push_bytes(data).and_then(|wm| {
            if completes_now {
                decoder.finish()
            } else {
                Ok(wm)
            }
        })?;
        // A decoder that reached its row horizon will never read another byte. Settle it
        // now (freeing codec state) and let the ingest drop its remaining bytes.
        let stopped = decoder.is_stopped();
        if completes_now || stopped {
            let placeholder = BlockState::Complete {
                spec: decoder.spec(),
                buf: Vec::new(),
                allocated_bytes: 0,
                rows: 0,
            };
            let BlockState::Decoding {
                decoder,
                allocated_bytes,
            } = std::mem::replace(&mut cb.state, placeholder)
            else {
                unreachable!("matched Decoding above");
            };
            let spec = decoder.spec();
            let rows = decoder.watermark();
            cb.state = BlockState::Complete {
                spec,
                buf: decoder.into_buffer(),
                allocated_bytes,
                rows,
            };
            if stopped {
                self.stopped_blocks.push(key);
            }
            if let Some(q) = self.query.as_mut()
                && q.plan.as_ref().is_some_and(|p| p.blocks.contains_key(&key))
            {
                let es = &mut q.stats.early_stop;
                es.rows_decoded += u64::from(rows);
                if spec.total_rows().is_some_and(|total| rows < total) {
                    es.early_stop_blocks += 1;
                    es.rows_saved += u64::from(spec.height - rows);
                }
            }
        }
        Ok(new_wm > prev_wm || completes_now)
    }

    /// Drop the remaining bytes of blocks that reached their row horizon from every range
    /// carrying them, and cancel each range none of whose blocks still needs a byte. A
    /// coalesced range with any block still short of its horizon keeps streaming (the
    /// stopped block's slices are skipped in O(1)).
    fn retire_stopped_blocks(&mut self) {
        // `stopped_blocks` is filled and drained within one ingest (or one replacement).
        if self.stopped_blocks.is_empty() {
            return;
        }
        let stopped = std::mem::take(&mut self.stopped_blocks);
        // A first-paint split block's buffered suffix is no longer needed.
        if self.split_block_key().is_some_and(|k| stopped.contains(&k)) {
            self.clear_split_block();
        }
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

        let plan = self.query.as_ref().and_then(|q| q.plan.as_ref());
        let mut cancel = Vec::new();
        let mut detached = false;
        for (&id, fetch) in &mut self.fetches {
            let FetchKind::CoalescedBlocks {
                blocks,
                finished,
                cursor,
                expected_end,
                usage,
                ..
            } = fetch
            else {
                continue;
            };
            let mut touched = false;
            for (block, done) in blocks.iter().zip(finished.iter_mut()) {
                if !*done && stopped.contains(&block.key) {
                    *done = true;
                    touched = true;
                }
            }
            if !touched || cursor >= expected_end {
                continue;
            }
            if finished.iter().all(|&done| done) {
                let background = matches!(usage, RangeUse::Detached);
                cancel.push((id, *expected_end - *cursor, background));
                continue;
            }
            // The rest only serves blocks of an earlier query: stop counting it as this
            // query's work, and let the drain policy decide whether it may finish.
            if let Some(plan) = plan
                && !matches!(usage, RangeUse::Detached)
            {
                let live_end = blocks
                    .iter()
                    .zip(finished.iter())
                    .filter(|(b, done)| !**done && plan.blocks.contains_key(&b.key))
                    .map(|(b, _)| b.offset + u64::from(b.len))
                    .max();
                match live_end {
                    Some(end) if end > *cursor => {
                        if end < *expected_end {
                            let shared = match usage {
                                RangeUse::SharedUntil(old) => end.min(*old),
                                _ => end,
                            };
                            *usage = RangeUse::SharedUntil(shared);
                        }
                    }
                    _ => {
                        *usage = RangeUse::Detached;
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

    /// Host monotonic clock in milliseconds. Stamps `QueryStats::timeline`; the engine
    /// itself never reads time, so scheduling stays deterministic. Non-finite values are ignored.
    pub fn set_clock_ms(&mut self, now_ms: f64) {
        if now_ms.is_finite() {
            self.clock_ms = Some(now_ms);
        }
    }

    /// Host-clock milliseconds since `start`, when the host supplies a clock.
    fn since(clock: Option<f64>, start: Option<f64>) -> Option<f64> {
        Some((clock? - start?).max(0.0))
    }

    /// Signal completion (or failure) of an in-flight fetch.
    pub fn fetch_end(&mut self, id: FetchId, result: Result<(), String>) {
        self.release_dispatch(id);
        let Some(kind) = self.fetches.get(&id) else {
            return;
        };
        let error = match (result, kind) {
            (Err(msg), _) => Some(ExecError::FetchFailed(id, msg)),
            (
                Ok(()),
                FetchKind::CoalescedBlocks {
                    start,
                    cursor,
                    expected_end,
                    ..
                },
            ) if cursor < expected_end => Some(ExecError::RangeContract(
                id,
                format!(
                    "truncated 206 body: got {}/{} bytes",
                    cursor.saturating_sub(*start),
                    expected_end.saturating_sub(*start)
                ),
            )),
            (Ok(()), FetchKind::CoalescedBlocks { finished, .. }) if finished.contains(&false) => {
                Some(ExecError::RangeContract(
                    id,
                    "range ended with unfinished blocks".into(),
                ))
            }
            _ => None,
        };
        if let Some(err) = error {
            if !kind.is_background()
                && let Some(q) = self.query.as_mut()
            {
                q.failed = Some(err);
            }
            // Also retires the network sample as unsuccessful.
            self.discard_fetch(id, false);
            return;
        }
        if self.drain == Some(id) {
            self.drain = None;
        }
        // Only complete bodies feed the per-origin bandwidth estimate.
        self.network.end(id, true);
        // ingest_bytes finalized each decoder exactly at its block boundary.
        if let Some(FetchKind::Metadata {
            source,
            offset,
            buf,
            ..
        }) = self.fetches.remove(&id)
            && let Some(parser) = self.meta_parsers.get_mut(&source)
        {
            parser.push_chunk(offset, buf);
            self.pending_meta_sources.insert(source);
        }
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

    fn take_block_buf(&mut self, size: usize) -> Vec<u8> {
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

    fn take_frag_buf(&mut self, size: usize) -> Vec<u8> {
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

    /// One planning step. Returns its work units (native pixels touched), so a
    /// poll budget bounds staged planning the way it bounds decoding.
    fn prepare_plan(&mut self) -> u64 {
        let Some(q) = self.query.as_mut() else {
            return 0;
        };
        let mut manifest = None;
        let mut step_cost = 0u64;
        let mut preloaded = Vec::new();
        let adaptive = !self.fixed_coalescing
            && q.inputs
                .iter()
                .any(|i| self.network.origin(i.source).is_some());
        q.prioritize_levels = matches!(q.target, Target::Camera { .. } | Target::Mosaic { .. })
            || adaptive && matches!(q.target, Target::Native { .. });
        // Phase one stops after publishing geometry (`Ok(None)`).
        let plan_res: Result<Option<Plan>, PlanError> = match &mut q.target {
            Target::Mosaic {
                analytics,
                camera,
                scenes,
                have,
                pixels,
            } => {
                // Opaque occlusion is exact only when validity is the input's own.
                let identity = matches!(
                    q.program.scalar().map(|p| p.insns.as_slice()),
                    Some([rg_expr::Insn::LoadBand {
                        scale: 1.,
                        add_offset: 0.,
                        ..
                    }])
                );
                // One bounded step per call: one scene fit, then (with analytics)
                // a couple of tiles of masks, then the schedule. An unfinished
                // step parks its state in `q.staged` and the poll yields.
                let ready: Result<Option<MosaicReady>, PlanError> = 'step: {
                    match q.staged.take() {
                        Some(StagedView::MosaicOverlap {
                            layout,
                            masks,
                            mut builder,
                        }) => {
                            // Charge a full poll slice so every overlap batch yields cleanly.
                            step_cost = 1_000_000;
                            if builder.advance(&layout.view) {
                                let dag = builder.finish();
                                Ok(Some((layout, masks, dag)))
                            } else {
                                q.staged = Some(StagedView::MosaicOverlap {
                                    layout,
                                    masks,
                                    builder,
                                });
                                Ok(None)
                            }
                        }
                        Some(StagedView::MosaicLayout(layout)) => Ok(Some((layout, None, None))),
                        Some(StagedView::MosaicMasks(mut job)) => {
                            let advanced = job.advance(&self.sources, scenes);
                            step_cost = job.last_step_cost();
                            match advanced {
                                Err(e) => Err(e),
                                Ok(false) => {
                                    q.staged = Some(StagedView::MosaicMasks(job));
                                    Ok(None)
                                }
                                Ok(true) => {
                                    let (layout, masks) = job.finish();
                                    if q.output.format == PixelFormat::R32ui && self.cfg.dynamic_coverage {
                                        if let Some(builder) = rg_geo::OverlapDagBuilder::new(
                                            &layout.view,
                                            &layout.scene_ids,
                                            *camera,
                                        ) {
                                            q.staged = Some(StagedView::MosaicOverlap {
                                                layout,
                                                masks: Some(masks),
                                                builder,
                                            });
                                            break 'step Ok(None);
                                        }
                                    }
                                    Ok(Some((layout, Some(masks), None)))
                                }
                            }
                        }
                        staged => {
                            let mut fit = match staged {
                                Some(StagedView::MosaicFit(fit)) => fit,
                                _ => match rg_geo::MosaicFit::new(
                                    scenes,
                                    *camera,
                                    self.native_gpu_bytes,
                                    identity,
                                ) {
                                    Ok(fit) => fit.with_analytics(*analytics),
                                    Err(e) => break 'step Err(e),
                                },
                            };
                            let advanced = fit.advance_with_resident_pixels(
                                &self.sources,
                                scenes,
                                have,
                                pixels,
                            );
                            step_cost = fit.last_step_cost();
                            match advanced {
                                Err(e) => Err(e),
                                Ok(false) => {
                                    q.staged = Some(StagedView::MosaicFit(fit));
                                    Ok(None)
                                }
                                Ok(true) => {
                                    let layout = fit.finish();
                                    self.native_stats.observe_view(&layout.view);
                                    self.native_stats.filter_donors_omitted =
                                        layout.filter_donors_omitted;
                                    let exact = layout
                                        .scene_ids
                                        .iter()
                                        .zip(&layout.view.tiles)
                                        .filter(|(id, m)| {
                                            let t = m.tile;
                                            have.get(&scenes[**id].inputs).is_some_and(|keys| {
                                                keys.contains(&(t.primary_ifd, t.tx, t.ty))
                                            })
                                        })
                                        .count();
                                    self.native_stats.resident_hidden_tiles =
                                        layout.resident_skipped as u64;
                                    self.native_stats.resident_tiles_skipped =
                                        (layout.resident_skipped + exact) as u64;
                                    manifest =
                                        Some((0, Some(layout.view.pack_scenes(&layout.scene_ids))));
                                    // Until a possible overlap DAG is built, its
                                    // screen-grid edges must be assumed.
                                    let dag_possible = q.output.format == PixelFormat::R32ui
                                        && self.cfg.dynamic_coverage
                                        && rg_geo::OverlapDagBuilder::applies(
                                            &layout.view,
                                            &layout.scene_ids,
                                            *camera,
                                        );
                                    self.native_stats.mosaic_needs_draw_floor =
                                        layout.needs_draw_floor || dag_possible;
                                    self.native_stats.mosaic_coarse_preview = layout.coarse_preview;
                                    if *analytics {
                                        // Publish the geometry now; masks follow in later polls.
                                        rg_geo::MosaicMasks::new(
                                            layout,
                                            *camera,
                                            &self.sources,
                                            scenes,
                                        )
                                        .map(|job| {
                                            q.staged = Some(StagedView::MosaicMasks(job));
                                            None
                                        })
                                    } else if q.output.format == PixelFormat::R32ui
                                        && self.cfg.dynamic_coverage
                                    {
                                        self.native_stats.tiles_scheduled =
                                            (layout.view.tiles.len() - exact) as u64;
                                        if let Some(builder) = rg_geo::OverlapDagBuilder::new(
                                            &layout.view,
                                            &layout.scene_ids,
                                            *camera,
                                        ) {
                                            q.staged = Some(StagedView::MosaicOverlap {
                                                layout,
                                                masks: None,
                                                builder,
                                            });
                                            Ok(None)
                                        } else {
                                            q.staged = Some(StagedView::MosaicLayout(layout));
                                            Ok(None)
                                        }
                                    } else {
                                        // Without analytics each nonresident tile has display work.
                                        // Publish its known count along with geometry, before the
                                        // host supplies partial frontiers for that work.
                                        self.native_stats.tiles_scheduled =
                                            (layout.view.tiles.len() - exact) as u64;
                                        q.staged = Some(StagedView::MosaicLayout(layout));
                                        Ok(None)
                                    }
                                }
                            }
                        }
                    }
                };
                ready.and_then(|ready| {
                    let Some((layout, masks, dag)) = ready else {
                        return Ok(None);
                    };
                    let program = q.program.scalar().expect("mosaics are scalar-only");
                    if let Some(masks) = masks {
                        // Clipping adds its checked projections to the view's count.
                        self.native_stats.proj_points = layout.view.proj_points;
                        let tiles: Vec<_> = layout.view.tiles.iter().map(|m| m.tile).collect();
                        let mut layers = BTreeMap::new();
                        for (mask, &id) in masks.iter().zip(&layout.scene_ids) {
                            if matches!(mask, ClipMask::Full) && !layers.contains_key(&id) {
                                let layer = self.histogram_cache.select(
                                    &scenes[id].inputs,
                                    program,
                                    q.output.histogram,
                                    self.cfg.streaming_band_rows,
                                );
                                layers.insert(id, layer);
                            }
                        }
                        let mut hist = NativeHistogram::grouped(
                            masks,
                            &tiles,
                            layout.scene_ids.clone(),
                            layers,
                            &mut self.histogram_cache,
                        );
                        hist.queue_shadows(&tiles, |t| {
                            let id = layout.scene_ids[t.tile_id as usize];
                            q.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                                && have
                                    .get(&scenes[id].inputs)
                                    .is_some_and(|keys| keys.contains(&(t.primary_ifd, t.tx, t.ty)))
                        });
                        q.native_hist = Some(hist);
                    }
                    let resident = |id: usize, t: &NativeTileSpec| {
                        have.get(&scenes[id].inputs)
                            .is_some_and(|keys| keys.contains(&(t.primary_ifd, t.tx, t.ty)))
                    };
                    let (plan, coarse_units) = layout.schedule(
                        &self.sources,
                        scenes,
                        self.cfg.arena_bytes,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        |id, t| {
                            camera_tile_mode(
                                t,
                                resident(id, t),
                                &q.retained_rows,
                                q.native_hist.as_ref(),
                            )
                        },
                    )?;
                    q.underlay_units = coarse_units;
                    // Strip validity is read from the R32UI nodata word.
                    let mut dynamic_floor = false;
                    if let Some(dag) = dag {
                        let masks = q.native_hist.as_ref().map(|h| &h.masks);
                        let validity = &self.validity;
                        let tiles = &layout.view.tiles;
                        let ids = &layout.scene_ids;
                        q.frontier = MosaicFrontier::new_with_resumed(
                            dag,
                            &plan,
                            // Footprint-precedence analytics still count
                            // these tiles. Never cancel their units.
                            |t| masks.is_some_and(|m| !matches!(m[t], ClipMask::Empty)),
                            |t| {
                                let s = tiles[t].tile;
                                resident(ids[t], &s)
                                    .then(|| {
                                        validity.get(
                                            &scenes[ids[t]].inputs,
                                            program,
                                            (s.primary_ifd, s.tx, s.ty),
                                        )
                                    })
                                    .flatten()
                            },
                            |t| {
                                let s = tiles[t].tile;
                                !resident(ids[t], &s)
                                    && s.valid_rect.height() > 1
                                    && q.retained_rows.get(&s.tile_id).is_some_and(|&r| r > 0)
                            },
                            // The host reports the coarse tiles it drops when
                            // it receives the manifest, before this poll, even
                            // when it drops none. A host that never reports
                            // gets no coarse witnesses (PR #34 behavior).
                            coverage::Host {
                                dropped: &q.dropped_tiles,
                                coarse_preview: layout.coarse_preview,
                                drops_unreported: !q.coarse_drop_ack,
                            },
                            coarse_units,
                        );
                        if let Some(f) = &mut q.frontier {
                            dynamic_floor = f.needs_draw_floor();
                            preloaded = f.preload(&plan);
                        }
                    }
                    // The DAG is final: keep the floor only for padded proofs.
                    self.native_stats.mosaic_needs_draw_floor =
                        layout.needs_draw_floor || dynamic_floor;
                    manifest.get_or_insert((0, None));
                    Ok(Some(plan))
                })
            }
            Target::Camera {
                camera,
                have,
                analytics,
            } => {
                let staged = match q.staged.take() {
                    Some(StagedView::Camera(view)) => Ok(Some(view)),
                    _ => rg_geo::plan_native_view_with_residency(
                        &self.sources,
                        &q.inputs,
                        *camera,
                        self.native_gpu_bytes,
                        have,
                    )
                    .map(|view| {
                        self.native_stats.tiles_visible = view.tiles.len() as u64;
                        self.native_stats.mesh_verts =
                            view.tiles.iter().map(|t| t.vertices.len() as u64).sum();
                        self.native_stats.mesh_tris = view
                            .tiles
                            .iter()
                            .map(|t| (t.indices.len() / 3) as u64)
                            .sum();
                        self.native_stats.max_err_micro_px = view.max_err_micro_px.into();
                        manifest = Some((view.resolved_ifd, Some(view.pack())));
                        q.staged = Some(StagedView::Camera(view));
                        None
                    }),
                };
                staged.and_then(|view| {
                    let Some(mut view) = view else {
                        return Ok(None);
                    };
                    let tiles = view.tiles.iter().map(|m| m.tile).collect::<Vec<_>>();
                    let resident: BTreeSet<_> = have.iter().copied().collect();
                    if let (true, Some(program)) = (*analytics, q.program.scalar()) {
                        // Underlay tiles get empty masks, so coarse units never count.
                        let masks = rg_geo::clip_masks(
                            &mut view,
                            *camera,
                            &self.sources[&q.inputs[0].source],
                        )?;
                        let layer = masks.iter().any(|m| matches!(m, ClipMask::Full)).then(|| {
                            self.histogram_cache.select(
                                &q.inputs,
                                program,
                                q.output.histogram,
                                self.cfg.streaming_band_rows,
                            )
                        });
                        let mut hist =
                            NativeHistogram::new(masks, &tiles, &mut self.histogram_cache, layer);
                        hist.queue_shadows(&tiles, |t| {
                            q.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                                && resident.contains(&(t.primary_ifd, t.tx, t.ty))
                        });
                        q.native_hist = Some(hist);
                    }
                    self.native_stats.proj_points = view.proj_points;
                    let plan = rg_geo::build_selected_native_rows(
                        &self.sources,
                        &q.inputs,
                        &tiles,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        self.cfg.arena_bytes,
                        |t| {
                            camera_tile_mode(
                                t,
                                resident.contains(&(t.primary_ifd, t.tx, t.ty)),
                                &q.retained_rows,
                                q.native_hist.as_ref(),
                            )
                        },
                    )?;
                    q.underlay_units = plan
                        .units
                        .iter()
                        .take_while(|u| {
                            u.native_tile
                                .is_some_and(|t| t.primary_ifd != view.resolved_ifd)
                        })
                        .count();
                    manifest.get_or_insert((view.resolved_ifd, None));
                    Ok(Some(plan))
                })
            }
            Target::Native {
                tiles,
                have,
                band_rows,
            } => {
                // Establish coarse-first admission before computing liveness. Preserve
                // caller order within each level, even when IFD indices are unordered.
                if let Some(cog) = q
                    .inputs
                    .first()
                    .filter(|_| adaptive)
                    .and_then(|i| self.sources.get(&i.source))
                {
                    tiles.sort_by_key(|tile| {
                        let area = cog
                            .ifds
                            .get(usize::from(tile.primary_ifd))
                            .map(|ifd| u64::from(ifd.width) * u64::from(ifd.height));
                        (area, tile.primary_ifd)
                    });
                }
                self.native_stats.tiles_visible = tiles.len() as u64;
                let plan = rg_geo::build_native_rows(
                    &self.sources,
                    &q.inputs,
                    tiles,
                    have,
                    *band_rows,
                    q.output.format,
                    self.cfg.arena_bytes,
                );
                if adaptive {
                    if let (Ok(plan), Some(finest)) = (&plan, tiles.last()) {
                        q.underlay_units = plan
                            .units
                            .iter()
                            .take_while(|unit| {
                                unit.native_tile
                                    .is_some_and(|t| t.primary_ifd != finest.primary_ifd)
                            })
                            .count();
                    }
                }
                plan.map(Some)
            }
            Target::Window {
                reproj: Some(target),
                ..
            } => rg_geo::build_reprojected_with_format(
                &self.sources,
                &q.inputs,
                target,
                q.output.format,
                self.cfg.arena_bytes,
            )
            .map(|(plan, meta)| {
                q.reproj_meta = Some(meta);
                Some(plan)
            }),
            Target::Probe => Ok(Some(Plan::empty())),
            Target::Window {
                window,
                reproj: None,
            } => rg_geo::validate_aligned_geo_grids(&self.sources, &q.inputs)
                .and_then(|()| {
                    Plan::build_pixel_aligned_with_format(
                        &self.sources,
                        &q.inputs,
                        *window,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        self.cfg.arena_bytes,
                    )
                })
                .map(Some),
        };
        let plan_res = plan_res.and_then(|plan| {
            plan.map(|plan| {
                let sim = plan.simulate_min(self.cfg.arena_bytes)?;
                Ok((plan, sim))
            })
            .transpose()
        });
        let (plan, sim) = match plan_res {
            Ok(Some(planned)) => planned,
            Ok(None) => {
                // Phase one: publish the geometry now, plan on the next poll.
                if let Some((ifd, Some(blob))) = manifest {
                    q.stats.resolved_ifd = ifd;
                    q.pending_view = Some(blob);
                }
                return step_cost;
            }
            Err(e) => {
                q.failed = Some(e.into());
                return step_cost;
            }
        };
        self.native_stats.tiles_scheduled = plan
            .units
            .iter()
            .filter(|u| {
                u.native_tile
                    .is_some_and(|t| u.output_rect.y1 == t.valid_rect.height())
            })
            .count() as u64;
        q.stats.total_planned_block_bytes = sim.total_compressed_bytes;
        q.stats.min_sim = Some(sim);
        q.stats.resolved_ifd = q
            .reproj_meta
            .as_ref()
            .and_then(|m| m.resolved_ifds.first().copied())
            .unwrap_or_else(|| q.inputs.first().map_or(0, |i| i.ifd));
        // GPU-resident and off-screen tiles have no plan units. Keep a
        // sparse index of physical IFD transitions for those gaps too.
        if adaptive {
            for input in &q.inputs {
                if let Some(cog) = self.sources.get(&input.source) {
                    self.level_boundaries
                        .entry(input.source)
                        .or_insert_with(|| physical_level_boundaries(cog));
                }
            }
        }
        for (key, pb) in &plan.blocks {
            if q.prioritize_levels {
                q.physical_offsets.insert((key.source, pb.offset));
            }
            if let Some(cb) = self.blocks.get_mut(key) {
                cb.remaining_uses = pb.total_uses;
                // An in-flight block adopted from an earlier query keeps decoding up to
                // max(existing, new) rows. One that already stopped short is re-fetched
                // at admission.
                if let BlockState::Decoding { decoder, .. } = &mut cb.state {
                    decoder.extend_stop_row(self.cfg.early_stop.then_some(pb.needed_rows));
                }
            }
        }
        q.coarse_units = q.underlay_units;
        q.coarse_left = q.underlay_units;
        if !self.blocks.is_empty() {
            q.resident_candidates.extend(
                plan.units
                    .iter()
                    .enumerate()
                    .filter(|(_, unit)| {
                        unit.deps.iter().all(|dep| {
                            self.blocks
                                .get(&dep.block)
                                .is_some_and(|cb| cb.state.dep_ready(dep))
                        })
                    })
                    .map(|(index, _)| index),
            );
        }
        q.plan = Some(plan);
        if let Some((ifd, blob)) = manifest {
            q.stats.resolved_ifd = ifd;
            if blob.is_some() {
                q.pending_view = blob;
            }
        }
        // Resident upper textures can already prove tiles hidden.
        if !preloaded.is_empty() {
            self.skip_units(preloaded);
        }
        step_cost
    }

    /// `poll(WorkBudget(0))`: queued actions, a built manifest and already
    /// planned ranges only. Returns `Yield` while CPU work (metadata parsing,
    /// planning steps, admission, decoding) is deferred to a budgeted poll.
    fn dispatch_only(&mut self) -> Action {
        if let Some(blob) = self.query.as_mut().and_then(|q| q.pending_view.take()) {
            return Action::NativeView(blob);
        }
        if self.query.as_ref().is_some_and(|q| q.plan.is_some()) {
            self.isolate_first_paint();
            if let Some(act) = self.dispatch_range() {
                self.pending_actions.push_back(act);
            }
            if let Some(act) = self.pending_actions.pop_front() {
                return act;
            }
        }
        Action::Yield
    }

    /// Advance the sans-IO state machine by up to `budget` deterministic work units.
    /// Planning is incremental: while a query's plan is staged, each poll
    /// performs one bounded planning step and returns `Yield` (or `NativeView`).
    pub fn poll(&mut self, budget: WorkBudget) -> Action {
        if let Some(q) = self.query.as_mut() {
            if let Some(err) = q.failed.take() {
                let qid = q.id;
                self.teardown_active_query();
                return Action::Failed { query: qid, err };
            }
        }
        if let Some(act) = self.pending_actions.pop_front() {
            return act;
        }
        if self.query.is_none() {
            return Action::Idle;
        }
        // A zero budget is a dispatch-only poll for a host whose frame slice is
        // spent: hand out a manifest that is already built or the next range
        // that admission already planned, but never parse, plan, admit or decode.
        if budget.0 == 0 {
            return self.dispatch_only();
        }

        // Phase 1: Sans-IO sparse metadata discovery.
        if !self.pending_meta_sources.is_empty() {
            let sources: Vec<SourceId> = self.pending_meta_sources.iter().copied().collect();
            for source in sources {
                if self.sources.contains_key(&source) {
                    self.pending_meta_sources.remove(&source);
                    continue;
                }
                if self.pending_meta_ranges.iter().any(|r| r.0 == source)
                    || self.fetches.values().any(|f| f.source() == source)
                {
                    continue;
                }
                let budget = self.cfg.header_probe_bytes;
                let probe = self
                    .query
                    .as_ref()
                    .and_then(|q| q.mosaic_slots.as_ref())
                    .map_or(budget, |s| s.probe_bytes(source, budget));
                let Some(parser) = self.meta_parsers.get_mut(&source) else {
                    continue;
                };
                match parser.poll_parse(probe) {
                    Ok(SparseParseResult::Complete(index)) => {
                        self.crs_cache.remove(&source);
                        self.sources.insert(source, *index);
                        self.meta_parsers.remove(&source);
                        self.pending_meta_sources.remove(&source);
                    }
                    Ok(SparseParseResult::NeedsRanges(ranges)) => {
                        self.pending_meta_sources.remove(&source);
                        for (start, end) in ranges {
                            let len = end.saturating_sub(start);
                            if len == 0 {
                                continue;
                            }
                            self.pending_meta_ranges.push_back((source, start, len));
                        }
                    }
                    Err(e) => {
                        let qid = self.query.as_ref().unwrap().id;
                        self.teardown_active_query();
                        return Action::Failed {
                            query: qid,
                            err: ExecError::Format(e),
                        };
                    }
                }
            }
        }

        if !self.pending_meta_ranges.is_empty() {
            if let Some(idx) =
                self.fair_position(self.pending_meta_ranges.iter().map(|r| r.0).collect())
            {
                let (source, offset, len) = self.pending_meta_ranges.remove(idx).unwrap();
                self.preempt_drain_for(source);
                let id = self.alloc_fetch_id();
                self.fetches.insert(
                    id,
                    FetchKind::Metadata {
                        source,
                        offset,
                        len,
                        buf: Vec::with_capacity(len as usize),
                    },
                );
                self.pending_actions.push_back(Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                });
                return self.pending_actions.pop_front().unwrap();
            }
            return Action::Idle;
        }

        if self
            .fetches
            .values()
            .any(|f| matches!(f, FetchKind::Metadata { .. }))
        {
            return Action::Idle;
        }

        // Phase 2: Build static bipartite Plan (aligned or reprojected). Staged
        // (mosaic / analytics) planning advances one bounded step at a time,
        // each charged to the budget in native pixels like decoding. A newly
        // published manifest is returned before any further planning.
        let mut remaining = budget.0;
        while self
            .query
            .as_ref()
            .is_some_and(|q| q.plan.is_none() && q.pending_view.is_none())
        {
            let cost = self.prepare_plan();
            if let Some(q) = self.query.as_mut()
                && let Some(err) = q.failed.take()
            {
                let query = q.id;
                self.teardown_active_query();
                return Action::Failed { query, err };
            }
            if self.query.as_ref().is_some_and(|q| q.plan.is_some()) {
                self.reconcile_ranges();
                break;
            }
            remaining = remaining.saturating_sub(cost.max(1));
            if remaining == 0 {
                break;
            }
        }
        if let Some(blob) = self.query.as_mut().and_then(|q| q.pending_view.take()) {
            return Action::NativeView(blob);
        }
        // The budget ran out mid-plan; the host polls again for the next step.
        if self.query.as_ref().is_some_and(|q| q.plan.is_none()) {
            return Action::Yield;
        }

        loop {
            // Phase 3: Atomic consumer-side admission + streaming range coalescing.
            if let Err(err) = self.admit_units() {
                let query = self.query.as_ref().unwrap().id;
                self.teardown_active_query();
                return Action::Failed { query, err };
            }
            self.isolate_first_paint();
            // Admission or dispatch may preempt the speculative drain. Hand its Cancel
            // to the host before the GET that needs the freed connection.
            if let Some(act) = self.dispatch_range() {
                self.pending_actions.push_back(act);
            }
            if let Some(act) = self.pending_actions.pop_front() {
                return act;
            }
            // The network is occupied or waiting for headers. Use the CPU budget now.
            if remaining == 0 {
                break;
            }
            match self.execute_next_ready_unit(&mut remaining) {
                // A histogram-only unit consumed budget without emitting an
                // output. Admission and completion still run on this poll.
                Some(Action::Yield) => continue,
                Some(action) => return action,
                None => break,
            }
        }

        let has_ready = self
            .query
            .as_ref()
            .is_some_and(|q| !q.ready_queue.is_empty());
        if remaining == 0 && has_ready {
            return Action::Yield;
        }
        if budget.0 == 0 {
            return Action::Idle;
        }

        // The host reduces its resident expression words in bounded strips when
        // physical I/O and display work yield. Full cached tile reductions bypass this.
        if self.resident_analytics_request().is_some() {
            return Action::Yield;
        }

        // Phase 4: Completion and deterministic histogram reduction.
        let is_done = self.query.as_ref().is_some_and(|q| {
            q.plan
                .as_ref()
                .is_some_and(|p| q.resolved_units() == p.units.len())
        });
        if is_done
            && self.planned_ranges.is_empty()
            && self.fetches.values().all(FetchKind::is_background)
        {
            let mut q = self.query.take().unwrap();
            q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
            let histogram = q
                .output
                .histogram
                .map(|(lo, hi, bins)| Histogram::new(lo, hi, bins));
            if let Some(native) = q.native_hist {
                let mut merged = TileAnalytics {
                    histogram,
                    ..Default::default()
                };
                native.finish(&mut self.histogram_cache, &mut merged);
                q.stats.histogram = merged.histogram;
                q.stats.sketch = Some(merged.sketch);
            } else if let Some(mut merged) = histogram {
                for partial in q.hist_partials.values() {
                    merged.merge(partial);
                }
                q.stats.histogram = Some(merged);
            }
            self.reset_block_uses();
            q.stats.native = self.native_stats;
            q.stats.timeline.complete_ms = Self::since(self.clock_ms, q.submitted_ms);
            return Action::Done {
                query: q.id,
                stats: q.stats,
            };
        }

        Action::Idle
    }

    fn alloc_fetch_id(&mut self) -> FetchId {
        let id = FetchId(self.next_fetch_id);
        self.next_fetch_id += 1;
        id
    }

    fn alloc_frag_token(&mut self) -> FragToken {
        let tok = FragToken(self.next_frag_token);
        self.next_frag_token += 1;
        tok
    }

    fn admit_units(&mut self) -> Result<(), ExecError> {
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

    fn can_pipeline_underlay_tail(&self) -> bool {
        if self.fixed_coalescing || !self.planned_ranges.is_empty() {
            return false;
        }
        // A speculative drain is preempted by the next dispatch, so only the
        // query's own GETs decide whether the coarse tail is the last one.
        let mut foreground = self.fetches.values().filter(|f| !f.is_background());
        let (
            Some(FetchKind::CoalescedBlocks {
                source,
                start,
                cursor,
                expected_end,
                ..
            }),
            None,
        ) = (foreground.next(), foreground.next())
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

    /// First dispatchable queued GET, in order. A mosaic instead gives the next
    /// slot to the scene with the fewest live GETs (round-robin on ties),
    /// preserving each scene's own order.
    fn fair_position(&mut self, sources: Vec<SourceId>) -> Option<usize> {
        let Some(slots) = self.query.as_ref().and_then(|q| q.mosaic_slots.as_ref()) else {
            return sources.iter().position(|&s| self.can_dispatch(s));
        };
        let candidates: Vec<_> = sources
            .iter()
            .enumerate()
            .filter(|(_, s)| self.can_dispatch(**s))
            .map(|(pos, s)| (pos, slots.owner(*s)))
            .collect();
        let live: Vec<_> = self
            .fetches
            .values()
            .filter(|f| !f.is_background())
            .map(|f| slots.owner(f.source()))
            .collect();
        let slots = self.query.as_mut()?.mosaic_slots.as_mut()?;
        slots.choose(candidates.into_iter(), live.into_iter())
    }

    /// Whether a new GET to `source` fits the global and per-origin limits.
    /// The speculative drain does not count: dispatch preempts it.
    fn can_dispatch(&self, source: SourceId) -> bool {
        self.has_capacity(source, self.drain)
    }

    fn has_capacity(&self, source: SourceId, ignore: Option<FetchId>) -> bool {
        let live = || {
            self.fetches
                .iter()
                .filter(move |(id, _)| Some(**id) != ignore)
        };
        if live().count() >= self.cfg.max_inflight_fetches {
            return false;
        }
        if self.fixed_coalescing {
            return true;
        }
        let Some(origin) = self.network.origin(source) else {
            return true;
        };
        match self.network.estimate(origin).transport {
            Transport::Multiplexed => true,
            Transport::Http1 { connections } => {
                live()
                    .filter(|(_, f)| self.network.origin(f.source()) == Some(origin))
                    .count()
                    < connections.max(1)
            }
        }
    }

    /// Whether keeping `drain` still leaves a connection in its origin's HTTP/1.1
    /// pool for foreground GETs. Multiplexed and unregistered origins share only
    /// the engine-wide limit.
    fn origin_has_room_for_drain(&self, drain: FetchId) -> bool {
        if self.fixed_coalescing {
            return true;
        }
        let Some(origin) = self
            .fetches
            .get(&drain)
            .and_then(|f| self.network.origin(f.source()))
        else {
            return true;
        };
        match self.network.estimate(origin).transport {
            Transport::Multiplexed => true,
            Transport::Http1 { connections } => {
                let foreground = self
                    .fetches
                    .values()
                    .filter(|f| !f.is_background())
                    .filter(|f| self.network.origin(f.source()) == Some(origin))
                    .count();
                foreground + 1 < connections.max(1)
            }
        }
    }

    /// Cancel the speculative drain if a foreground GET to `source` needs its slot.
    fn preempt_drain_for(&mut self, source: SourceId) {
        if let Some(id) = self.drain
            && !self.has_capacity(source, None)
        {
            self.discard_fetch(id, true);
        }
    }

    /// Initial tail budget for a new GET: the origin's registered transport when
    /// known. The host may still override it per response via `set_fetch_drain_policy`.
    fn initial_drain_policy(&self, source: SourceId) -> DrainPolicy {
        match self.network_estimate(source).map(|net| net.transport) {
            Some(Transport::Multiplexed) => DrainPolicy::MULTIPLEXED,
            Some(Transport::Http1 { .. }) => DrainPolicy::default(),
            None => self.cfg.drain_policy,
        }
    }

    fn dispatch_range(&mut self) -> Option<Action> {
        let q = self.query.as_ref()?;
        if q.awaiting_first_headers
            .is_some_and(|(_, immediate)| immediate == 0)
        {
            return None;
        }
        let index = self.fair_position(self.planned_ranges.iter().map(|s| s.source).collect())?;
        let q = self.query.as_ref()?;
        let span = self.planned_ranges.remove(index)?;
        let len = span.end - span.start;
        let count = self.planned_ranges.len() + 1;
        let mut head_start = None;
        if !self.fixed_coalescing
            && self.split_block.is_none()
            && q.stats.http_block_fetches == 0
            && q.ready_queue.is_empty()
            && q.inputs.len() == 1
            && count <= self.cfg.max_inflight_fetches
        {
            if let Some(net) = self.network_estimate(span.source) {
                // Keep enough body bytes in the leading group to fill the link
                // while sibling requests wait for their first byte.
                let mut bytes = len;
                for (immediate, sibling) in self.planned_ranges.iter().enumerate() {
                    if net.can_stagger(bytes, count) {
                        head_start = Some(immediate);
                        break;
                    }
                    if net.transport == Transport::Multiplexed {
                        break;
                    }
                    bytes = bytes.saturating_add(sibling.end - sibling.start);
                }
            }
        }
        self.preempt_drain_for(span.source);
        let drain_policy = self.initial_drain_policy(span.source);
        let id = self.alloc_fetch_id();
        let q = self.query.as_mut().unwrap();
        if let Some(immediate) = head_start {
            q.awaiting_first_headers = Some((id, immediate));
        } else if let Some((_, immediate)) = &mut q.awaiting_first_headers {
            *immediate -= 1;
        }
        q.stats.http_block_fetches += 1;
        self.fetches.insert(
            id,
            FetchKind::CoalescedBlocks {
                source: span.source,
                start: span.start,
                cursor: span.start,
                expected_end: span.end,
                finished: vec![false; span.blocks.len()],
                blocks: span.blocks,
                usage: RangeUse::Foreground,
                drain_policy,
            },
        );
        Some(Action::Fetch {
            id,
            source: span.source,
            offset: span.start,
            len,
        })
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
    fn skip_units(&mut self, ranges: Vec<std::ops::Range<usize>>) {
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

    /// Stop reading bytes no remaining unit needs. Unissued ranges drop them.
    /// A GET is released to the speculative drain policy at the end of its
    /// last live block, exactly like a superseded query's range.
    fn release_dead_blocks(&mut self, dead: &BTreeSet<BlockKey>) {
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
    fn drop_partial_block(&mut self, key: BlockKey) {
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

    fn evict_for(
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

    fn notify_watermark_advanced(&mut self, key: BlockKey) {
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
                    .is_some_and(|cb| cb.state.dep_ready(dep))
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

    fn execute_next_ready_unit(&mut self, remaining: &mut u64) -> Option<Action> {
        let unit_id = *self.query.as_ref()?.ready_queue.front()?;
        let out_size = {
            let q = self.query.as_ref()?;
            let plan = q.plan.as_ref()?;
            let unit = &plan.units[unit_id.0 as usize];
            unit.output_bytes(q.output.format)
        };
        // Held tokens can occupy the output headroom between polls. Keep the unit queued
        // while waiting for release, and reclaim only unpinned blocks and idle pooled buffers.
        if !self.evict_for(out_size, unit_id.0 as usize, &BTreeSet::new()) {
            return None;
        }
        let q = self.query.as_mut()?;
        q.ready_queue.pop_front();
        let unit = &q.plan.as_ref()?.units[unit_id.0 as usize];
        let tile = unit.native_tile;
        let histogram_only = unit.histogram_only;
        let mut strip = tile
            .filter(|_| !histogram_only)
            .map(|_| StripData::new(out_size));
        let mut fragment = Vec::new();
        let out = match strip.as_mut() {
            Some(data) => data.bytes_mut(),
            None if histogram_only => &mut [][..],
            None => {
                fragment = self.take_frag_buf(out_size);
                fragment.as_mut_slice()
            }
        };
        self.arena_used += out_size;
        self.arena_peak = self.arena_peak.max(self.arena_used);
        let q = self.query.as_mut()?;
        q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
        let (qid, out_rect, format, deps_keys, unit_hist, unit_sketch) = {
            let q = self.query.as_ref()?;
            let plan = q.plan.as_ref()?;
            let unit = &plan.units[unit_id.0 as usize];
            let w = unit.output_rect.width() as usize;
            let h = unit.output_rect.height() as usize;
            let bpp = q.output.format.bytes_per_pixel();

            debug_assert_eq!(out.len(), if histogram_only { 0 } else { h * w * bpp });
            let ramp = (q.output.format == PixelFormat::Rgba8).then(|| {
                q.output
                    .ramp
                    .unwrap_or_else(|| ColorRamp::grayscale(0.0, 1.0))
            });
            let clip =
                tile.and_then(|t| q.native_hist.as_ref().map(|h| &h.masks[t.tile_id as usize]));
            let mut unit_sketch = clip
                .filter(|m| !matches!(m, ClipMask::Empty))
                .map(|_| DdSketch::new());
            let mut unit_hist = q
                .output
                .histogram
                .filter(|_| !matches!(clip, Some(ClipMask::Empty)))
                .map(|(lo, hi, bins)| Histogram::new(lo, hi, bins));

            // Histogram units always run the VM so every counted lane is the value the
            // VM would display. The fused path serves display-only scalar R32UI strips.
            let r32ui_only = q.output.format == PixelFormat::R32ui
                && unit_hist.is_none()
                && unit_sketch.is_none()
                && !histogram_only;
            let fused = match &q.program {
                QueryProgram::Scalar(prog) if r32ui_only => rg_kernel::R32uiPlan::compile(prog),
                _ => None,
            };
            // A sketch exists exactly for camera units with a non-empty clip mask.
            let camera_hist = unit_sketch.is_some();
            debug_assert!(!histogram_only || camera_hist);
            let mut evaluate = |views: &[RowView<'_>], x0: usize, row: &mut [u8]| {
                if fused.as_ref().is_some_and(|p| p.write_row(views, x0, row)) {
                    return;
                }
                for (chunk, dst) in row.chunks_mut(LANES * bpp).enumerate() {
                    let len = dst.len() / bpp;
                    let cx0 = x0 + chunk * LANES;
                    match &q.program {
                        QueryProgram::Scalar(prog) => {
                            let reg = self.frame.eval_chunk(prog, views, cx0, len);
                            if let Some(hist) = &mut unit_hist {
                                self.frame.accumulate_histogram(reg, len, hist);
                            }
                            match q.output.format {
                                PixelFormat::Rgba8 => {
                                    self.frame.pack_rgba8(reg, len, ramp.as_ref().unwrap(), dst)
                                }
                                PixelFormat::R32ui => self.frame.pack_r32ui(reg, len, dst),
                                PixelFormat::F32 => self.frame.pack_f32(reg, len, dst),
                                PixelFormat::R16ui => {
                                    unreachable!("R16ui passthrough is handled outside scalar VM")
                                }
                            }
                        }
                        QueryProgram::Rgb { programs, stretch } => {
                            let reg_r = self.frame.eval_chunk(&programs[0], views, cx0, len);
                            let (r_f, r_m, r_s) = (
                                self.frame.f[reg_r],
                                self.frame.m[reg_r],
                                self.frame.s[reg_r],
                            );
                            let reg_g = self.frame.eval_chunk(&programs[1], views, cx0, len);
                            let (g_f, g_m, g_s) = (
                                self.frame.f[reg_g],
                                self.frame.m[reg_g],
                                self.frame.s[reg_g],
                            );
                            let reg_b = self.frame.eval_chunk(&programs[2], views, cx0, len);
                            let (b_f, b_m, b_s) = (
                                self.frame.f[reg_b],
                                self.frame.m[reg_b],
                                self.frame.s[reg_b],
                            );
                            pack_rgb_rgba8(
                                &r_f, &r_m, r_s, &g_f, &g_m, g_s, &b_f, &b_m, b_s, len, stretch,
                                dst,
                            );
                        }
                    }
                }
            };

            if let Some(ref warps) = unit.warps {
                // Reprojected path: assemble halo-padded SourceWindow per input, compute
                // on-the-fly adaptive (u, v) coordinates into reusable patch scratch (zero
                // viewport-sized warp arrays!), resample rows, and feed into the 256-lane SIMD VM.
                let meta = q
                    .reproj_meta
                    .as_ref()
                    .expect("reprojected plan must have reproj_meta");
                let mut windows: Vec<SourceWindow> = Vec::with_capacity(warps.len());
                for warp in warps {
                    let sw = warp.src_rect.width() as usize;
                    let sh = warp.src_rect.height() as usize;
                    let mut win = SourceWindow::new(
                        0, // fill_patch returns window-local pixel edges
                        0, sw, sh,
                    );
                    if sw > 0 && sh > 0 {
                        for dep in unit.deps.iter().filter(|d| d.input_idx == warp.input_idx) {
                            let cb = &self.blocks[&dep.block];
                            let spec = cb.state.spec();
                            let bx0 = dep.block_origin_x;
                            let by0 = dep.block_origin_y;
                            let bx1 = bx0 + spec.width;
                            let by1 = by0 + spec.height;
                            let ix0 = warp.src_rect.x0.max(bx0);
                            let iy0 = warp.src_rect.y0.max(by0);
                            let ix1 = warp.src_rect.x1.min(bx1);
                            let iy1 = warp.src_rect.y1.min(by1);
                            if ix0 >= ix1 || iy0 >= iy1 {
                                continue;
                            }
                            let spp = spec.samples_per_pixel as usize;
                            let boff = dep.band_offset as usize;
                            let bps = spec.sample_type.bytes_per_sample();
                            for sy in iy0..iy1 {
                                let row_bytes = cb.state.row_bytes(sy - by0);
                                let dst_y = (sy - warp.src_rect.y0) as usize;
                                for sx in ix0..ix1 {
                                    let sample_idx = ((sx - bx0) as usize) * spp + boff;
                                    let byte_off = sample_idx * bps;
                                    let raw = decode_sample_f64(
                                        &row_bytes[byte_off..byte_off + bps],
                                        spec.sample_type,
                                        spec.byte_order,
                                    );
                                    let is_nd = match spec.nodata {
                                        Some(nd) if nd.is_nan() => raw.is_nan(),
                                        Some(nd) => raw == nd,
                                        None => false,
                                    };
                                    let dst_idx = dst_y * sw + ((sx - warp.src_rect.x0) as usize);
                                    if !is_nd {
                                        win.values[dst_idx] = raw as f32;
                                        win.valid[dst_idx] = 0xFF;
                                    }
                                }
                            }
                        }
                    }
                    windows.push(win);
                }

                // Compute on-the-fly (u, v) grids per input for this patch (`w * h` pixels).
                let patch_px = w * h;
                let total_uv = patch_px * warps.len();
                self.warp_u_scratch.resize(total_uv, f32::NAN);
                self.warp_v_scratch.resize(total_uv, f32::NAN);

                for (i, warp) in warps.iter().enumerate() {
                    let u_slice = &mut self.warp_u_scratch[i * patch_px..(i + 1) * patch_px];
                    let v_slice = &mut self.warp_v_scratch[i * patch_px..(i + 1) * patch_px];
                    u_slice.fill(f32::NAN);
                    v_slice.fill(f32::NAN);
                    if warp.src_rect.is_empty() {
                        continue;
                    }
                    self.native_stats.warp_calls += 1;
                    self.native_stats.warp_px += patch_px as u64;
                    let (_, points) = meta.fill_patch(
                        usize::from(warp.input_idx),
                        unit.output_rect,
                        [warp.src_rect.x0, warp.src_rect.y0],
                        u_slice,
                        v_slice,
                    );
                    self.native_stats.proj_points += points;
                }

                let mut resampled_f: Vec<Vec<f32>> = vec![vec![0.0; w]; warps.len()];
                let mut resampled_m: Vec<Vec<u8>> = vec![vec![0; w]; warps.len()];

                for local_y in 0..h {
                    let row_off = local_y * w;
                    for i in 0..warps.len() {
                        let base = i * patch_px + row_off;
                        windows[i].resample_row(
                            q.resample,
                            &self.warp_u_scratch[base..base + w],
                            &self.warp_v_scratch[base..base + w],
                            &mut resampled_f[i],
                            &mut resampled_m[i],
                        );
                    }
                    let row_views: Vec<RowView<'_>> = (0..warps.len())
                        .map(|i| RowView::ResampledF32 {
                            values: &resampled_f[i],
                            valid: &resampled_m[i],
                        })
                        .collect();

                    evaluate(
                        &row_views,
                        0,
                        &mut out[local_y * w * bpp..(local_y + 1) * w * bpp],
                    );
                }
            } else if let Some(clip) = clip.filter(|_| camera_hist) {
                let sketch = unit_sketch.as_mut().expect("camera analytics unit");
                // Native camera analytics: count only the clip mask's visible pixel
                // centres, one row at a time in left-to-right order, so each strip's
                // fixed-bin f64 sum is independent of how its bytes arrived. The
                // sketch and its moments are integer accumulators and need no order.
                let tile_x = unit.deps.first().map_or(0, |dep| dep.tile_x_off as usize);
                let mut strip_hist =
                    rg_kernel::HistogramStrip::with_sketch(sketch, unit_hist.as_mut());
                let mut row_views = vec![RowView::Invalid; q.input_slots];
                for local_y in 0..h {
                    let full = [0..w as u32];
                    let mut spans = match clip {
                        ClipMask::Rows(rows) => rows.row(unit.output_rect.y0 as usize + local_y),
                        ClipMask::Empty => &[],
                        ClipMask::Full => &full[..],
                    };
                    if histogram_only && spans.is_empty() {
                        continue;
                    }
                    for dep in &unit.deps {
                        let cb = &self.blocks[&dep.block];
                        let spec = cb.state.spec();
                        let row = dep.row_start + local_y as u32;
                        row_views[dep.input_idx as usize] = RowView::Raw {
                            bytes: cb.state.dep_rows_bytes(dep, row..row + 1),
                            sample_type: spec.sample_type,
                            byte_order: spec.byte_order,
                            samples_per_pixel: spec.samples_per_pixel,
                            band_offset: dep.band_offset,
                            nodata: spec.nodata,
                        };
                    }
                    let row_out_base = local_y * w * bpp;
                    let mut x = 0usize;
                    while x < w {
                        let end = (x + LANES).min(w);
                        while spans.first().is_some_and(|s| s.end as usize <= x) {
                            spans = &spans[1..];
                        }
                        if histogram_only && spans.first().is_none_or(|s| s.start as usize >= end) {
                            x = end;
                            continue;
                        }
                        let len = end - x;
                        let program = q
                            .program
                            .scalar()
                            .expect("camera histograms are scalar-only");
                        let reg = self.frame.eval_chunk(program, &row_views, tile_x + x, len);
                        let ranges =
                            spans
                                .iter()
                                .take_while(|s| (s.start as usize) < end)
                                .map(|s| {
                                    (s.start as usize).saturating_sub(x)
                                        ..(s.end as usize).min(end) - x
                                });
                        if histogram_only {
                            for span in ranges {
                                strip_hist.accumulate(&self.frame, reg, span.start, span.end);
                            }
                            x = end;
                            continue;
                        }
                        let dst = &mut out[row_out_base + x * bpp..row_out_base + end * bpp];
                        match q.output.format {
                            PixelFormat::R32ui => {
                                strip_hist.pack_r32ui(&self.frame, reg, len, ranges, dst);
                            }
                            format => {
                                for span in ranges {
                                    strip_hist.accumulate(&self.frame, reg, span.start, span.end);
                                }
                                match format {
                                    PixelFormat::Rgba8 => {
                                        self.frame.pack_rgba8(reg, len, ramp.as_ref().unwrap(), dst)
                                    }
                                    PixelFormat::F32 => self.frame.pack_f32(reg, len, dst),
                                    PixelFormat::R32ui => unreachable!(),
                                    PixelFormat::R16ui => {
                                        unreachable!("R16ui passthrough is handled outside scalar VM")
                                    }
                                }
                            }
                        }
                        x = end;
                    }
                }
            } else {
                let tile_x = unit.deps.first().map_or(0, |dep| dep.tile_x_off as usize);
                let mut row_views = vec![RowView::Invalid; q.input_slots];
                // A full-width strip has no gaps between source rows. Bind and evaluate
                // its contiguous pixels once. Cropped tiles still advance by source stride.
                let full_width = fused.is_some()
                    && unit.deps.iter().all(|dep| {
                        dep.tile_x_off == 0
                            && self.blocks[&dep.block].state.spec().width as usize == w
                    });
                let rows = if full_width { h } else { 1 };
                for y in (0..h).step_by(rows.max(1)) {
                    let dst = &mut out[y * w * bpp..(y + rows) * w * bpp];
                    for dep in &unit.deps {
                        let cb = &self.blocks[&dep.block];
                        let spec = cb.state.spec();
                        let first = dep.row_start + y as u32;
                        let bytes = cb.state.dep_rows_bytes(dep, first..first + rows as u32);
                        row_views[dep.input_idx as usize] = RowView::Raw {
                            bytes,
                            sample_type: spec.sample_type,
                            byte_order: spec.byte_order,
                            samples_per_pixel: spec.samples_per_pixel,
                            band_offset: dep.band_offset,
                            nodata: spec.nodata,
                        };
                    }

                    evaluate(&row_views, tile_x, dst);
                }
            }

            if !histogram_only && tile.is_some() && self.native_stats.first_strip_block_len == 0 {
                if let Some(dep) = unit
                    .deps
                    .iter()
                    .max_by_key(|d| self.blocks[&d.block].last_ingest)
                {
                    self.native_stats.first_strip_bytes_seen = self.blocks[&dep.block].bytes_seen;
                    self.native_stats.first_strip_block_len =
                        plan.blocks[&dep.block].compressed_len as u64;
                }
            }

            let deps_keys = unit.block_keys();
            (
                q.id,
                unit.output_rect,
                q.output.format,
                deps_keys,
                unit_hist,
                unit_sketch,
            )
        };

        // Unpin & decrement exact liveness. Completed blocks stay warm in the engine-wide LRU
        // cache when `cfg.retain_warm == true` (evicted only under arena pressure by `evict_for`).
        for key in deps_keys {
            if let Some(f) = self.query.as_mut().and_then(|q| q.frontier.as_mut()) {
                let uses = f.uses.get_mut(&key).unwrap();
                *uses = uses.saturating_sub(1);
            }
            let mut drop_now = false;
            if let Some(cb) = self.blocks.get_mut(&key) {
                cb.pins = cb.pins.saturating_sub(1);
                cb.remaining_uses = cb.remaining_uses.saturating_sub(1);
                self.tick += 1;
                cb.last_touch = self.tick;
                if !self.cfg.retain_warm
                    && cb.pins == 0
                    && cb.remaining_uses == 0
                    && matches!(cb.state, BlockState::Complete { .. })
                {
                    drop_now = true;
                }
            }
            if drop_now {
                if let Some(removed) = self.blocks.remove(&key) {
                    Self::release_arena_bytes(
                        &mut self.arena_used,
                        removed.state.allocated_bytes(),
                    );
                }
            }
        }

        if let Some(q) = self.query.as_mut() {
            q.admitted_units.remove(&unit_id);
            if q.admitted_units.is_empty() {
                q.largest_admitted_output = 0;
            }
            q.completed_units.insert(unit_id);
            q.resolve_coarse(
                usize::from((unit_id.0 as usize) < q.coarse_units),
                self.clock_ms,
            );
            q.stats.units_emitted += u32::from(!histogram_only);
            q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
            if let (Some(native), Some(t), Some(sketch)) = (&mut q.native_hist, tile, unit_sketch) {
                native.add_strip(
                    t,
                    out_rect.y0,
                    out_rect.y1,
                    TileAnalytics {
                        histogram: unit_hist,
                        sketch,
                    },
                );
            } else if let Some(h) = unit_hist {
                q.hist_partials.insert(unit_id, h);
            }
            if !histogram_only && q.stats.first_emit_at_block_bytes.is_none() {
                q.stats.first_emit_at_block_bytes = Some(q.stats.bytes_ingested_blocks);
                q.stats.timeline.first_emit_ms = Self::since(self.clock_ms, q.submitted_ms);
            }
        }

        if histogram_only {
            *remaining = remaining.saturating_sub(out_rect.area());
            return Some(Action::Yield);
        }
        let token = self.alloc_frag_token();
        self.unreleased_frags.insert(token, out_size);
        if let (Some(tile), Some(data)) = (tile, strip) {
            let q = self.query.as_mut()?;
            if let (Some(f), Some(plan)) = (&mut q.frontier, &q.plan) {
                let t = tile.tile_id as usize;
                let skipped = f.observe(t, out_rect, &data, plan);
                if let (
                    Some((scene, spec, invalid)),
                    Target::Mosaic { scenes, .. },
                    Some(program),
                ) = (f.completed(t), &q.target, q.program.scalar())
                {
                    let key = (spec.primary_ifd, spec.tx, spec.ty);
                    self.validity
                        .insert(&scenes[scene].inputs, program, key, invalid);
                }
                if !skipped.is_empty() {
                    self.skip_units(skipped);
                }
            }
            self.native_stats.strips += 1;
            self.native_stats.rows += u64::from(out_rect.height());
            return Some(Action::NativeStrip {
                query: qid,
                tile_id: tile.tile_id,
                ifd: tile.primary_ifd,
                tx: tile.tx,
                ty: tile.ty,
                row_start: out_rect.y0,
                row_count: out_rect.height(),
                tile_w: tile.valid_rect.width(),
                tile_h: tile.valid_rect.height(),
                format,
                data,
                token,
            });
        }
        Some(Action::Emit {
            query: qid,
            rect: out_rect,
            format,
            data: fragment,
            token,
        })
    }
}

#[cfg(test)]
mod object_table_tests {
    use super::*;

    #[test]
    fn object_table_interns_root_and_distinct_children() {
        let mut table = ObjectTable::default();
        let root = table.intern_root(SourceId(3));
        assert_eq!(root, ObjectId(3));
        assert_eq!(table.intern(ObjectRef::root(SourceId(3))), Some(ObjectId(3)));
        let c0 = table.intern(ObjectRef::child(SourceId(3), "0/0/0")).unwrap();
        let c1 = table.intern(ObjectRef::child(SourceId(3), "0/0/1")).unwrap();
        let high_root = table.intern_root(SourceId(0x8000_0000));
        assert_ne!(c0, root);
        assert_ne!(c0, c1);
        assert_ne!(high_root, c0);
        assert_ne!(high_root, c1);
        assert_eq!(table.intern(ObjectRef::child(SourceId(3), "0/0/0")), Some(c0));
        assert_eq!(table.resolve(c1).unwrap().path, "0/0/1");
        assert_eq!(table.resolve(high_root).unwrap().root, SourceId(0x8000_0000));
    }
}
