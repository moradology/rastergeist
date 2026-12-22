//! Sans-IO deterministic streaming execution engine with fixed byte-budgeted arena,
//! atomic consumer-side admission, streaming HTTP range coalescing, Belady's MIN eviction,
//! dual output ports (display + deterministic histogram), `pure-proj` reprojection,
//! and monotone row-watermark readiness.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use pure_proj::CrsModel;
use rg_core::{
    BlockKey, FetchId, FragToken, LANES, PixelFormat, QueryId, Rect, SourceId, TileCoord, UnitId,
    WorkBudget,
};
use rg_expr::{Expr, Program};
use rg_format::{CogIndex, SourceIndex, SparseParseResult};
use rg_format::{DecodedBlock, FormatError, SparseCogParser, StreamBlockDecoder};
use rg_kernel::{
    ColorRamp, DdSketch, Frame, Histogram, ResampleMode, RgbStretch, RowView, SourceWindow,
    pack_rgb_rgba8,
};
use rg_plan::{
    ClipMask, InputBinding, MinSimReport, NativeTileMode, Plan, PlanError, PlanKind, ReprojTarget,
    UnitKind,
};
use thiserror::Error;

#[cfg(any(feature = "zonal-stats", feature = "contours"))]
pub mod analysis;
#[cfg(feature = "stencils")]
mod stencil;
pub mod composite;
pub use composite::{AnalyticsScope, CompositeOp};
mod blocks;
mod compressed;
mod evict_score;
mod prefetch;
#[cfg(test)]
mod prefetch_tests;
#[cfg(test)]
mod progressive_tests;
#[cfg(test)]
mod scan_bench_tests;
#[cfg(test)]
mod scan_parity_tests;
pub use compressed::{CompressedOrigin, GovernorState, PrefetchPolicy, PrefetchStats};
pub use rg_transport::FetchClass;
mod codec_headers;
pub mod decode_pool;
mod remote;
pub use remote::StripId;
#[cfg(test)]
mod remote_tests;
use blocks::{Arena, BlockExtent, BlockRows, BlockState, BlockStore, CachedBlock, Feed, Residency};
use decode_pool::DecodePool;
pub use rg_decode::BlockEnd;
mod cache;
mod eval;
mod occlusion;
mod overview;
#[cfg(feature = "pixel-grid")]
mod pixel;
mod planning;
pub use overview::MosaicStrategy;
mod query;
use planning::StepOutcome;
pub use query::QueryProgram;
use query::{
    ActiveQuery, Admission, Analytics, PagedTiles, PlanStage, QueryPhase, ReplayCause, RunState,
    StagedView, Target, UnitState, Warmup, deps_ready,
};
mod block_stats;
mod coverage;
mod directory;
mod scene_fits;
mod sources;
mod zarr;
use coverage::ValidityCache;
pub use sources::{IndexOrigin, InstallStatus, PackInstaller, PackTrust};
mod band_pool;
mod gpu_layer;
pub use gpu_layer::CursorExpression;
pub mod manifest_v4;
mod page_pool;
mod page_residency;
mod page_table;
mod pending;
mod residency;
pub use page_pool::{PageKey, PoolFormat, PoolGeometry, Slot};
pub use page_residency::PagePoolStats;
use page_residency::{LevelGeometry, PagedTile};
pub use page_table::{ENTRY_READY_SHIFT, ENTRY_VALID, PageTableGeometry};
use residency::{ResidencyGeneration, ResidencyLedger};
use rg_mosaic::MosaicFrontier;
mod first_paint;

mod inspect;
mod series;
pub use inspect::{
    MERCATOR_CAP, MERCATOR_MAX_LAT, PointInspection, SourceBounds3857, footprint_3857,
};
pub use rg_plan::SeriesLevel;
pub use series::{SeriesSample, SeriesStatus};

mod native;
use native::{HistogramCache, MosaicSlots, NativeHistogram, TileAnalytics};
mod retention;
pub use native::{NativeQuerySpec, NativeRgbQuerySpec, NativeStats, StripData};
pub use retention::DrainPolicy;
use retention::QueryExit;
pub use rg_mosaic::{MOSAIC_MIN_DRAW_FRACTION, MosaicResidency, MosaicScene, ResidentPixels};
#[cfg(feature = "pixel-grid")]
pub use rg_plan::PixelCamera;
pub use rg_plan::{Camera3857, NativeTileSpec, TargetCamera, TargetGrid};
pub use rg_transport::{
    CoalescedBlock, CoalescedRange, NetworkCost, Transport, coalesce_block_ranges,
    coalesce_block_ranges_where, optimize_block_ranges,
};
use rg_transport::{
    ConnectionBudget, Fetch, FetchBody, FetchOwner, FetchPhase, FetchTable, FixedLimits,
    LinkPolicy, OwnerChange, Schedule,
};

#[derive(Debug, Error)]
pub enum ExecError {
    #[error(transparent)]
    Sample(#[from] rg_kernel::SampleError),
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    #[error("analysis: {0}")]
    Analysis(String),
    #[cfg(feature = "stencils")]
    #[error("stencil: {0}")]
    Stencil(String),
    #[error("decode protocol: {0}")]
    DecodeProtocol(&'static str),
    #[error("expression input count does not match the supplied bindings")]
    InvalidInputs,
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
            // -3 and -4 are `rg_poll` transport errors.
            Self::Plan(PlanError::GpuBudget | PlanError::ResidencyOverflow { .. }) => -5,
            _ => -1,
        }
    }
}

/// Engine-wide static configuration.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// Evaluate smaller, disjoint quality inputs before admitting value blocks.
    pub key_first: bool,
    /// Separate ceiling for retained and in-flight compressed block data.
    pub compressed_bytes: usize,
    /// Retain foreground block bytes during active forecasts for local re-decode.
    pub demotion_tee: bool,
    /// Hard memory ceiling for decoded block storage + active fragments (bytes).
    pub arena_bytes: usize,
    /// Maximum concurrent fetches in flight.
    pub max_inflight_fetches: usize,
    /// Vertical subdivision of each tile into streaming row bands (e.g. 16 or 32 rows).
    pub streaming_band_rows: u32,
    /// Soft limits on cached COG metadata. Live sources may exceed either.
    pub source_cache_bytes: usize,
    pub source_cache_entries: usize,
    /// Initial metadata header probe size (bytes).
    pub header_probe_bytes: u64,
    /// Maximum byte gap between two admitted blocks to merge into one coalesced HTTP GET.
    pub coalesce_max_gap_bytes: u64,
    /// Maximum span of a merged block GET. An indivisible larger block may also serve contained ranges.
    pub coalesce_max_span_bytes: u64,
    /// Single worker decoded bytes/s prior. Only multi-worker adaptive H2/H3 uses it.
    pub worker_decode_bytes_per_sec: u64,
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
    /// Accept live block-statistics proofs of fully valid mosaic output.
    pub predecode_occlusion: bool,
    /// Render native camera and mosaic views from the Manifest v4 virtual page pool.
    pub paged_native: bool,
    /// Host accepts native band pools and GPU expression layer records.
    pub gpu_expr: bool,
    /// Page size of the pool in texels: a power of two in `8..=256`, or 0 to
    /// let the ledger choose (256, or 128 for small tiles or a low cap).
    pub page_size: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            key_first: true,
            compressed_bytes: 16 << 20,
            demotion_tee: false,
            arena_bytes: 16 * 1024 * 1024, // 16 MiB default cap
            max_inflight_fetches: 6,
            streaming_band_rows: 16,
            source_cache_bytes: 32 << 20,
            source_cache_entries: 256,
            header_probe_bytes: 64 * 1024,
            coalesce_max_gap_bytes: 64 * 1024,
            coalesce_max_span_bytes: 2 * 1024 * 1024,
            worker_decode_bytes_per_sec: 100_000_000,
            retain_warm: true,
            drain_policy: DrainPolicy::default(),
            early_stop: true,
            dynamic_coverage: true,
            predecode_occlusion: true,
            paged_native: true,
            gpu_expr: false,
            page_size: 0,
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
    /// If `Some`, reprojects inputs into the target CRS & grid using `pure-proj`.
    pub reproj: Option<ReprojTarget>,
    pub resample: ResampleMode,
    pub program: Program,
    pub output: OutputSpec,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodePaths {
    pub native_jpeg: u32,
    pub zune_jpeg: u32,
    pub native_fallbacks: u32,
}

/// Telemetry counters proving overlap, coalescing efficiency, and bounded memory.
#[derive(Clone, Default)]
pub struct QueryStats {
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    pub analysis: Option<Box<analysis::AnalysisResult>>,
    pub analytics_scope: Option<AnalyticsScope>,
    /// Canonically ordered terminal records of a point-series query.
    pub series: Option<Vec<SeriesSample>>,
    pub native: NativeStats,
    pub decode_paths: DecodePaths,
    pub initial_hidden_units: u64,
    pub key_first_value_blocks_skipped: u64,
    pub key_first_bytes_saved: u64,
    pub issued_block_bytes: u64,
    pub missing_shards: u64,
    pub bytes_ingested_metadata: u64,
    pub bytes_ingested_blocks: u64,
    /// Late or duplicate row transfers ignored during this query.
    pub stale_strips: u64,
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
    /// Every milestone is `None` when the host never set a clock or it does not apply.
    pub timeline: Timeline,
}

// The foreground action trace includes Debug output. Preserve its stable field
// order and append counters only when their optimization contributed work.
impl std::fmt::Debug for QueryStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut record = f.debug_struct("QueryStats");
        record
            .field("analytics_scope", &self.analytics_scope)
            .field("series", &self.series)
            .field("native", &self.native)
            .field("decode_paths", &self.decode_paths)
            .field("issued_block_bytes", &self.issued_block_bytes)
            .field("missing_shards", &self.missing_shards)
            .field("bytes_ingested_metadata", &self.bytes_ingested_metadata)
            .field("bytes_ingested_blocks", &self.bytes_ingested_blocks)
            .field("stale_strips", &self.stale_strips)
            .field("total_planned_block_bytes", &self.total_planned_block_bytes)
            .field("first_emit_at_block_bytes", &self.first_emit_at_block_bytes)
            .field("units_emitted", &self.units_emitted)
            .field("blocks_fetched", &self.blocks_fetched)
            .field("http_block_fetches", &self.http_block_fetches)
            .field("blocks_evicted", &self.blocks_evicted)
            .field("peak_arena_bytes", &self.peak_arena_bytes)
            .field("resolved_ifd", &self.resolved_ifd)
            .field("min_sim", &self.min_sim)
            .field("histogram", &self.histogram)
            .field("sketch", &self.sketch)
            .field("early_stop", &self.early_stop)
            .field("timeline", &self.timeline);
        if self.initial_hidden_units != 0 {
            record.field("initial_hidden_units", &self.initial_hidden_units);
        }
        if self.key_first_value_blocks_skipped != 0 {
            record.field(
                "key_first_value_blocks_skipped",
                &self.key_first_value_blocks_skipped,
            );
        }
        if self.key_first_bytes_saved != 0 {
            record.field("key_first_bytes_saved", &self.key_first_bytes_saved);
        }
        record.finish()
    }
}

/// Decode work and network bytes saved by stopping blocks at their row horizon.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EarlyStopStats {
    /// Blocks settled short of their full height because no unit reads further rows.
    pub early_stop_blocks: u32,
    /// Rows never inflated or predictor-reversed (`height - rows` per stopped block).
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

/// Action returned by `Engine::poll(budget)` to the host driver (JS Worker or native SimNet).
#[derive(Debug)]
pub enum Action {
    SeriesSample {
        query: QueryId,
        sample: SeriesSample,
    },
    ProvisionalStretch {
        query: QueryId,
        p02: f32,
        p98: f32,
        approx: &'static str,
    },
    DecodeFetch {
        id: FetchId,
        worker: u8,
        epoch: u32,
        desc: Vec<u8>,
        tables: Vec<(SourceId, u16, Vec<u8>)>,
    },
    ExtendDecode {
        worker: u8,
        epoch: u32,
        key: BlockKey,
        generation: u32,
        stop_row: u32,
    },
    ExternalDecode {
        epoch: u32,
        key: BlockKey,
        generation: u32,
        spec: rg_format::BlockSpec,
        bytes: Vec<u8>,
    },
    Fetch {
        class: FetchClass,
        object: rg_core::ObjectId,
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
    /// A Manifest v4 transaction for a GPU host.
    NativeView(Vec<u8>),
    /// A typed v4 transaction including the new layer's expression segments.
    GpuLayer(Vec<u8>),
    NativeBandStrip {
        query: QueryId,
        pool: u32,
        tile: NativeTileSpec,
        row_start: u32,
        row_count: u32,
        dtype: rg_expr::gpu::GpuDtype,
        data: StripData,
        token: FragToken,
    },
    /// Geometry for a planning-only host without a residency ledger.
    PlannedGeometry(Vec<(usize, rg_plan::TileMesh)>),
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

pub use rg_transport::ResponseMeta;

/// Deterministic, sans-IO streaming raster execution engine.
pub struct Engine {
    /// Route replay selection and warm eviction through the linear scans they
    /// replaced (`scan_parity_tests`), to prove the indexed paths equivalent.
    #[cfg(test)]
    reference_scans: bool,
    prefetch: prefetch::Prefetch,
    decode_pool: DecodePool,
    decoder_host_scratch: usize,
    epoch: u32,
    external_jpeg: bool,
    bitmap_upload: bool,
    jpeg_fallback: BTreeSet<(SourceId, u16)>,
    cfg: Config,
    network: rg_transport::Network,
    link: LinkPolicy,
    native_gpu_bytes: u64,
    next_query_id: u32,
    /// Bumped on every query (re)start, including a replay that reuses its `QueryId`, so
    /// drivers can tell a restarted run's output from its predecessor's.
    run_incarnation: u64,
    next_fetch_id: u64,
    next_frag_token: u64,
    tick: u64,

    /// Engine-wide metadata cache & sparse parsers.
    sources: sources::SourceTable,
    zarr: zarr::ZarrSources,

    /// Engine-wide decoded block cache + arena accounting + reusable buffer pools.
    blocks: BlockStore,
    /// Last decoder generation handed out (see `CachedBlock::generation`).
    decoder_generation: u32,
    /// Strip whose rows the host is writing between reserve and commit.
    strip_reservation: Option<(StripId, usize)>,
    /// Host-supplied monotonic clock for `QueryStats::timeline`.
    clock_ms: Option<f64>,
    arena: Arena,
    unreleased_frags: BTreeMap<FragToken, usize>,
    block_buf_pool: Vec<Vec<u8>>,
    frag_buf_pool: Vec<Vec<u8>>,
    strip_buf_pool: Vec<Vec<u32>>,
    pool_bytes: usize,

    /// Active fetches & pending actions.
    fetches: FetchTable,
    planned_ranges: VecDeque<CoalescedRange>,
    draining_enabled: bool,
    pending_actions: VecDeque<Action>,

    /// Active query.
    query: Option<ActiveQuery>,
    // The host reads bounds and metadata after receiving Done.
    completed_probe: Vec<InputBinding>,
    native_stats: NativeStats,
    histogram_cache: HistogramCache,
    scene_fits: scene_fits::SceneFits,
    mask_cache: rg_mosaic::MaskCache,
    /// Validity of fully streamed mosaic textures, for later coverage proofs.
    validity: ValidityCache,
    /// The host's native tile residency and GPU budget: every eviction decision.
    residency: ResidencyLedger,
    residency_cancellation: Option<QueryId>,
    /// Hosted by a GPU renderer: native views are emitted as Manifest v4 and
    /// planned against the ledger's resident set instead of a submitted `have`.
    ledger_residency: bool,
    stack_limit: usize,
    page_readback: bool,
    /// Reusable L1-resident SIMD VM frame + on-the-fly reprojection coordinate scratch.
    frame: Frame,
    warp_u_scratch: Vec<f32>,
    warp_v_scratch: Vec<f32>,

    /// Composite readout state of the published view, installed by
    /// [`CompositeInstall`] only once a composite plan fully succeeded.
    composite_viewport: Option<Camera3857>,
    composite_mask_only: bool,
    composite_key_first: bool,
    composite_key_first_skipped: BTreeSet<BlockKey>,
    readout_cache: composite::ReadoutCache,
    /// The last *published* view (see [`Rendered`]). Kept after completion so
    /// `inspect_point_3857` can read back the rendered texel from resident blocks.
    last_rendered: Option<Rendered>,
    identity_program: Program,
}

/// The layer stack a published view draws: painter-ordered binding groups (one
/// for a single layer, bottom to top), the program, and the levels planning
/// resolved for each group. A view query builds it as it plans; the engine
/// swaps it in whole when the plan (or its geometry) is published, so readouts
/// never pair one view's layers with another's levels.
#[derive(Clone)]
pub(crate) struct Rendered {
    /// The display has no resident page lookup. Missing upper data makes ownership unknown.
    pub(crate) overview: bool,
    pub(crate) groups: Vec<Vec<InputBinding>>,
    pub(crate) program: QueryProgram,
    /// Resolved per-group bindings; empty until planning resolves them.
    pub(crate) levels: Vec<Vec<InputBinding>>,
    /// Per-scene value calibration programs for this view.
    pub(crate) scene_programs: Vec<Program>,
    /// Per-scene key calibration programs for `BestByKey` composites.
    pub(crate) scene_keys: Vec<Program>,
}

/// Resolved levels of the published view (empty before any view published).
/// A free function so callers borrow only the `last_rendered` field.
pub(crate) fn levels_of(rendered: &Option<Rendered>) -> &[Vec<InputBinding>] {
    rendered.as_ref().map_or(&[], |r| r.levels.as_slice())
}

impl Rendered {
    pub(crate) fn references(&self, source: SourceId) -> bool {
        self.groups
            .iter()
            .chain(&self.levels)
            .flatten()
            .any(|b| b.source == source)
    }
}

/// Composite inspect/prefetch state staged during composite planning and
/// installed only after pending page collection and `simulate_min()` succeeded, so a
/// failed composite plan leaves the published state untouched.
#[derive(Default)]
pub(crate) struct CompositeInstall {
    pub(crate) viewport: Option<Camera3857>,
    /// `Some(enabled)` when key-first planning ran (clears the skipped set).
    pub(crate) key_first: Option<bool>,
    pub(crate) readout_cache: bool,
    pub(crate) mask_only: bool,
    /// Combined-grid prefetch bindings, `None` for a viewport warp.
    pub(crate) combined: Option<Vec<InputBinding>>,
}

impl Engine {
    pub fn new(cfg: Config) -> Self {
        let arena = Arena::new(cfg.arena_bytes);
        let mut residency = ResidencyLedger::default();
        residency.set_paged(cfg.paged_native, cfg.page_size);
        Self {
            #[cfg(test)]
            reference_scans: false,
            prefetch: Default::default(),
            decode_pool: DecodePool::default(),
            decoder_host_scratch: 0,
            epoch: remote::next_epoch(),
            external_jpeg: false,
            bitmap_upload: false,
            jpeg_fallback: BTreeSet::new(),
            cfg,
            network: rg_transport::Network::default(),
            link: LinkPolicy::Adaptive,
            native_gpu_bytes: rg_plan::DEFAULT_GPU_BYTES,
            next_query_id: 1,
            run_incarnation: 0,
            next_fetch_id: 1,
            next_frag_token: 1,
            tick: 0,
            sources: sources::SourceTable::default(),
            zarr: Default::default(),
            blocks: BTreeMap::new(),
            decoder_generation: 0,
            strip_reservation: None,
            clock_ms: None,
            arena,
            unreleased_frags: BTreeMap::new(),
            block_buf_pool: Vec::new(),
            frag_buf_pool: Vec::new(),
            strip_buf_pool: Vec::new(),
            pool_bytes: 0,
            fetches: FetchTable::default(),
            planned_ranges: VecDeque::new(),
            draining_enabled: true,
            pending_actions: VecDeque::new(),
            query: None,
            completed_probe: Vec::new(),
            native_stats: NativeStats::default(),
            histogram_cache: HistogramCache::default(),
            scene_fits: scene_fits::SceneFits::default(),
            mask_cache: rg_mosaic::MaskCache::default(),
            validity: ValidityCache::default(),
            residency,
            residency_cancellation: None,
            ledger_residency: cfg.gpu_expr,
            stack_limit: 0,
            page_readback: false,
            frame: Frame::new(),
            warp_u_scratch: Vec::new(),
            warp_v_scratch: Vec::new(),
            composite_viewport: None,
            composite_mask_only: false,
            composite_key_first: false,
            composite_key_first_skipped: BTreeSet::new(),
            readout_cache: Default::default(),
            last_rendered: None,
            identity_program: Program::compile(&Expr::band(0)).expect("b0 compiles"),
        }
    }

    pub fn arena_used(&self) -> usize {
        self.arena.used()
    }

    pub fn arena_peak(&self) -> usize {
        self.arena.peak()
    }

    pub fn set_budget(&mut self, arena_bytes: usize, streaming_band_rows: u32) {
        let _ = self.try_set_budget(arena_bytes, streaming_band_rows);
    }

    /// A pool resize is atomic: reject a total below the current worker
    /// partition and pinned planner bytes without changing either ledger.
    pub fn try_set_budget(
        &mut self,
        arena_bytes: usize,
        streaming_band_rows: u32,
    ) -> Result<(), ExecError> {
        let capacity = self.decode_pool.capacity();
        let planner = arena_bytes
            .checked_sub(capacity)
            .ok_or(ExecError::DecodeProtocol(
                "budget smaller than worker partition",
            ))?;
        // A reduction can have no live reservations between regions while
        // still requiring a larger non-evictable accumulator on its next admission.
        if planner < self.arena.budget()
            && let Some(plan) = self.query.as_ref().and_then(|q| q.plan())
            && !plan.accumulators.is_empty()
        {
            plan.simulate_min(planner)?;
        }
        if planner < self.arena.used()
            && (self.arena.used().saturating_sub(self.reclaimable_bytes()) > planner
                || !self.evict_for(
                    self.arena.budget().saturating_sub(planner),
                    usize::MAX,
                    &BTreeSet::new(),
                ))
        {
            return Err(ExecError::DecodeProtocol(
                "budget smaller than live reservations",
            ));
        }
        self.cfg.arena_bytes = arena_bytes;
        self.arena.set_budget(planner);
        self.cfg.streaming_band_rows = streaming_band_rows.max(1);
        let empty = BTreeSet::new();
        if !self.evict_for(0, usize::MAX, &empty) {
            if let Some(q) = self.query.as_mut() {
                q.fail(
                    PlanError::BudgetInfeasible {
                        needed: self.arena.used(),
                        budget: arena_bytes,
                    }
                    .into(),
                );
            }
        }
        Ok(())
    }

    /// Host monotonic clock in milliseconds. Stamps `QueryStats::timeline`; the engine
    /// itself never reads time, so scheduling stays deterministic. Non-finite values are
    /// ignored.
    pub fn set_clock_ms(&mut self, now_ms: f64) {
        if now_ms.is_finite() {
            self.clock_ms = Some(now_ms);
            self.expire_speculative(now_ms);
        }
    }

    /// Host-clock milliseconds since `start`, when the host supplies a clock.
    pub(crate) fn since(clock: Option<f64>, start: Option<f64>) -> Option<f64> {
        Some((clock? - start?).max(0.0))
    }

    pub fn set_native_gpu_budget(&mut self, bytes: u64) {
        self.native_gpu_bytes = bytes;
    }

    /// GPU bytes the host holds outside tiles (ramp LUT, owned drawable); the
    /// ledger charges them against the budget as `gl_native.js` accounts them.
    pub fn set_native_fixed_gpu_bytes(&mut self, bytes: u64) {
        let dropped = self.residency.set_fixed_bytes(bytes);
        self.residency_event(dropped);
    }

    /// The host renderer's real GPU budget (`byteCap`). Residency decisions are
    /// made against it; 0 falls back to the planning budget.
    pub fn set_native_residency_cap(&mut self, bytes: u64) {
        let dropped = self.residency.set_cap(bytes);
        self.residency_event(dropped);
    }

    /// The host's `MAX_TEXTURE_SIZE` (0: unbounded). The ledger skips underlay
    /// records the host cannot allocate and never records a phantom texture.
    pub fn set_native_max_texture_size(&mut self, size: u32) {
        let dropped = self.residency.set_max_texture_size(size);
        self.residency_event(dropped);
    }

    /// The host's device limits (`MAX_TEXTURE_SIZE`, `MAX_ARRAY_TEXTURE_LAYERS`;
    /// 0: unknown). They constrain the page pool and page table.
    pub fn set_gpu_limits(&mut self, max_texture_size: u32, max_array_layers: u32) {
        let dropped = self
            .residency
            .set_gpu_limits(max_texture_size, max_array_layers);
        self.residency_event(dropped);
    }

    /// Configure GPU virtual page rendering for native views
    /// (`Config::paged_native`), with pages of `page_size` texels (0: chosen
    /// by the ledger). A change drops what the ledger believes the host
    /// holds: the host starts the new path empty.
    pub fn set_paged_native(&mut self, on: bool, page_size: u32) {
        if (self.cfg.paged_native, self.cfg.page_size) == (on, page_size) {
            return;
        }
        let owner = self.residency.view_query();
        self.cfg.paged_native = on;
        self.cfg.page_size = page_size;
        let dropped = self.residency.set_paged(on, page_size);
        self.residency_wiped(owner, dropped);
    }

    /// The host could not install Manifest v4 `seq`: roll back exactly its delta.
    /// The query planned around it is cancelled. False if `seq` is no longer the
    /// latest manifest's rollback snapshot (nothing to undo).
    pub fn manifest_failed(&mut self, seq: u32) -> bool {
        let owner = self.residency.view_query();
        let undone = self.residency.failed(seq);
        if undone {
            self.clear_pending_manifests();
            if let Some(q) = &self.query
                && (q.phase.run().is_some() || Some(q.id) == owner)
            {
                self.residency_cancellation = Some(q.id);
                self.finish_query(QueryExit::Cancelled);
            }
        }
        undone
    }

    /// GPU hosts receive v4 page commands and geometry. Planning-only consumers
    /// receive typed meshes and can supply their own residency snapshot.
    pub fn set_ledger_residency(&mut self, on: bool) {
        self.ledger_residency = on;
    }

    /// Enable bounded analytics readback for a host with direct access to the page pool.
    pub fn set_page_readback(&mut self, enabled: bool) {
        self.page_readback = enabled;
    }

    /// Whether every LUT entry has `alpha == 255` (gates opacity-witness fetch skipping).
    pub fn set_lut_opaque(&mut self, opaque: bool) {
        self.residency.set_lut_opaque(opaque);
    }

    /// Group, IFD and upper-left source coordinates of the requested analytics tile.
    pub fn analytics_address(&self, id: u32) -> Option<[u32; 4]> {
        if !self.ledger_residency || !self.page_readback {
            return None;
        }
        self.residency.pages().analytics_address(id)
    }

    /// The host dropped every native tile (context loss, hidden page, forced replay).
    pub fn clear_native_residency(&mut self) {
        self.mask_cache.clear();
        let owner = self.residency.view_query();
        let dropped = self.residency.clear();
        self.residency_wiped(owner, dropped);
        self.trim_source_cache();
    }

    // A delivered view has no queued manifest to drop, but its running owner
    // still depends on the pages. A viewport composite may be replacing it.
    fn residency_wiped(&mut self, owner: Option<QueryId>, dropped: bool) {
        if dropped {
            self.clear_pending_manifests();
        }
        // Even between batches, earlier draws still own claims on the host surface.
        if self
            .query
            .as_ref()
            .is_some_and(|q| Some(q.id) == owner || q.overview.is_some())
        {
            self.cancel_residency_run();
        }
    }

    pub(crate) fn clear_pending_manifests(&mut self) {
        self.pending_actions.retain(|action| {
            !matches!(
                action,
                Action::NativeView(_)
                    | Action::GpuLayer(_)
                    | Action::PlannedGeometry(_)
                    | Action::ProvisionalStretch { .. }
            )
        });
    }

    /// A host event changed the ledger. If it dropped a manifest the host had
    /// not received, that manifest is never delivered; a query still planning
    /// restarts its fit (the ledger generation moved), and one whose plan is
    /// built around the dropped manifest is cancelled.
    pub(crate) fn residency_event(&mut self, manifest_dropped: bool) {
        if !manifest_dropped {
            return;
        }
        self.clear_pending_manifests();
        self.cancel_residency_run();
    }

    fn cancel_residency_run(&mut self) {
        if let Some(q) = &self.query
            && (q.phase.run().is_some() || q.overview.is_some())
        {
            self.residency_cancellation = Some(q.id);
            self.finish_query(QueryExit::Cancelled);
        }
    }

    /// Take the last running query cancelled by a residency change. Hosts that
    /// track terminal outcomes should drain this after each command, since
    /// cancellation produces no poll action.
    pub fn take_residency_cancellation(&mut self) -> Option<QueryId> {
        self.residency_cancellation.take()
    }

    /// What the page pool of the paged native path holds.
    pub fn strip_group(&self, query: QueryId, id: u32) -> u32 {
        (self.residency.view_query() == Some(query))
            .then(|| self.residency.pages().strip_group(id))
            .flatten()
            .unwrap_or_default()
            .raw()
    }

    pub fn eval_lane(&self, query: QueryId, samples: &[u32]) -> Option<Vec<u32>> {
        self.residency.eval_lane(query, samples)
    }

    /// Evaluate a texel from the delivered raw pages at the renderer's selected level.
    pub fn resident_lane(
        &self,
        query: QueryId,
        scene: u32,
        level: usize,
        x: u32,
        y: u32,
    ) -> Option<Vec<u32>> {
        self.residency
            .host_pools()
            .1
            .resident_lane(query, scene, level, x, y)
    }

    pub fn set_stack_limit(&mut self, k: u32) {
        self.stack_limit = k.min(16) as usize;
    }

    pub fn set_gpu_expr(&mut self, on: bool) {
        self.cfg.gpu_expr = on;
        if on {
            self.ledger_residency = true;
        }
    }
    /// Classify the live request before transport or cache lookup begins.
    pub fn fetch_mode(&self, id: FetchId) -> Option<rg_core::FetchMode> {
        self.fetches.get(&id).map(|f| f.mode)
    }
    pub fn fetch_is_metadata(&self, id: FetchId) -> bool {
        self.fetches.get(&id).is_some_and(Fetch::is_metadata)
            && !self.query.as_ref().is_some_and(|q| {
                matches!(
                    q.directory.inflight.get(&id),
                    Some(directory::Destination::Block(_))
                )
            })
    }

    pub fn band_pool_stats(&self) -> impl Iterator<Item = PagePoolStats> + '_ {
        self.residency.band_stats()
    }

    pub fn page_pool_stats(&self) -> PagePoolStats {
        self.residency.host_pools().0.stats()
    }

    /// The page-table entry of every mapped page, by `(window, page x, page y)`:
    /// what a host's page-table mirror must hold, entry for entry.
    pub fn page_table_projection(&self) -> BTreeMap<(u16, u32, u32), u32> {
        self.residency.host_pools().0.projection()
    }

    /// Check the page pool's structural invariants (unique slots, `free + owned`
    /// is the pool, mapped pages inside their windows, bounded frontiers).
    pub fn check_page_pool(&self) -> Result<(), String> {
        self.residency.pages().check()?;
        self.residency.bands().check()
    }

    /// The page pool's whole state, for exact rollback comparisons in tests.
    #[doc(hidden)]
    pub fn page_pool_fingerprint(&self) -> String {
        format!(
            "{:?} {}",
            self.residency.pages(),
            self.residency.bands().fingerprint()
        )
    }

    /// Manifests the ledger could not fit under the GPU budget.
    pub fn residency_overflows(&self) -> u64 {
        self.residency.overflows
    }

    /// Bytes the ledger says the host holds (textures, scene geometry, fixed).
    pub fn residency_gpu_bytes(&self) -> u64 {
        self.residency.gpu_bytes()
    }

    /// Associate a source with its host-assigned origin and update that pool's transport.
    /// All sources on the origin share its timing estimates. The current manual or
    /// adaptive coalescing policy is preserved.
    pub fn set_transport(&mut self, source: SourceId, origin: u32, transport: Transport) {
        self.network.configure(source, origin, transport);
    }

    /// Resume cost-based scheduling with the current limits and learned origin estimates.
    pub fn use_adaptive_coalescing(&mut self) {
        self.link = LinkPolicy::Adaptive;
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
        self.fetches.clear_head_start();
        self.link = LinkPolicy::Fixed(FixedLimits {
            max_gap_bytes,
            max_span_bytes,
            max_inflight: max_inflight.max(1),
            // Probes below the floor keep the previous value.
            header_probe_bytes: if header_probe_bytes >= 16 * 1024 {
                Some(header_probe_bytes)
            } else {
                match self.link {
                    LinkPolicy::Fixed(prev) => prev.header_probe_bytes,
                    LinkPolicy::Adaptive => None,
                }
            },
        });
    }

    /// Fully evaluated tiles whose physical inputs have finished, even if the camera
    /// query is cancelled before other tiles finish. Only completed blocks can be evicted.
    pub fn completed_native_tiles(&self) -> impl Iterator<Item = u32> + '_ {
        self.query
            .iter()
            .filter_map(|q| q.phase.run())
            .flat_map(|run| {
                run.plan.units.iter().filter_map(|u| {
                    let t = u.native_tile()?;
                    (!u.histogram_only()
                        && u.output_rect.y1 == t.valid_rect.height()
                        && run.units.strips_left(t.tile_id) == 0
                        // GPU residency needs the physically complete block. A block
                        // settled at a shorter row horizon never qualifies, whatever
                        // the plan says.
                        && u.deps.iter().all(|d| {
                            self.blocks.get(&d.block).is_none_or(|b| {
                                matches!(
                                    &b.state,
                                    BlockState::Settled {
                                        extent: BlockExtent::Full,
                                        ..
                                    }
                                )
                            })
                        }))
                    .then_some(t.tile_id)
                })
            })
    }

    /// Start this engine's `QueryId` sequence at `first` (never 0). Hosts that replace engines
    /// give each one a disjoint range so a stale message can never name a new query.
    pub fn set_first_query_id(&mut self, first: u32) {
        self.next_query_id = first.max(1);
    }

    /// The query being planned or streamed, if any. Attributes events such as
    /// `Action::NativeView`, which carry no `QueryId` of their own.
    pub fn active_query_id(&self) -> Option<QueryId> {
        self.query.as_ref().map(|q| q.id)
    }

    /// Incarnation of the active run: changes whenever a query starts or restarts, even
    /// when a replay reuses the same [`QueryId`].
    pub fn run_incarnation(&self) -> u64 {
        self.run_incarnation
    }

    /// Live counters, retained through completion and reset at the next submission.
    pub fn native_stats(&self) -> &NativeStats {
        &self.native_stats
    }

    /// Bytes allocated for the reusable per-patch (u, v) reprojection scratch. Inputs
    /// with bit-identical grids and window origins share one coordinate grid.
    pub fn warp_scratch_bytes(&self) -> usize {
        (self.warp_u_scratch.capacity() + self.warp_v_scratch.capacity()) * size_of::<f32>()
    }

    /// The current source pin for this GET, scoped to the engine's source lifetime.
    pub fn fetch_validator(&self, id: FetchId) -> Option<&str> {
        let f = self.fetches.get(&id)?;
        if self.is_zarr(f.source) {
            self.zarr_validator(f.source, f.object)
        } else if f.object != rg_core::ObjectId::ROOT {
            self.sources
                .children
                .get(&(f.source, f.object))?
                .0
                .as_deref()
        } else {
            self.sources.validator(f.source)
        }
    }

    /// Validate HTTP response headers against the strict range, validator-pinning,
    /// and manifest-specified virtual chunk validator contract.
    #[cfg(feature = "format-virtual-zarr")]
    pub fn virtual_response_begin(
        &mut self,
        id: FetchId,
        meta: &ResponseMeta,
        etag: Option<&str>,
        last_modified_secs: Option<u64>,
    ) -> Result<(), ExecError> {
        self.check_virtual_chunk_validators(id, meta, etag, last_modified_secs)?;
        self.response_begin_inner(id, meta, true)
    }

    #[cfg(feature = "format-virtual-zarr")]
    fn check_virtual_chunk_validators(
        &mut self,
        id: FetchId,
        meta: &ResponseMeta,
        etag: Option<&str>,
        last_modified_secs: Option<u64>,
    ) -> Result<(), ExecError> {
        let Some(f) = self.fetches.get(&id) else {
            return Ok(());
        };
        let source = f.source();
        let Some(reader) = self.sources.reader(source) else {
            return Ok(());
        };
        let mut required_blocks: Vec<u32> = f.shares().iter().map(|s| s.block.key.block_idx).collect();
        if let Some(directory::Destination::Block(key)) = self
            .query
            .as_ref()
            .and_then(|q| q.directory.inflight.get(&id))
        {
            required_blocks.push(key.block_idx);
        }
        if required_blocks.is_empty() {
            return Ok(());
        }
        let mut mismatch = false;
        for block_idx in required_blocks {
            let Some(validator) = reader.block_validator(block_idx) else {
                continue;
            };
            match validator {
                rg_format::VirtualValidator::Etag(expected) => {
                    let is_strong = |s: &str| s.starts_with('"') && s.ends_with('"') && s.len() >= 2;
                    let ok = etag.is_some_and(|actual| {
                        is_strong(actual)
                            && !expected.starts_with("W/")
                            && actual.trim_matches('"') == expected.trim_matches('"')
                    });
                    if !ok {
                        mismatch = true;
                        break;
                    }
                }
                rg_format::VirtualValidator::LastModified(bound) => {
                    let ok = last_modified_secs.is_some_and(|actual| actual <= bound);
                    if !ok {
                        mismatch = true;
                        break;
                    }
                }
            }
        }
        if mismatch {
            let msg = format!(
                "manifest validator mismatch (status {})",
                meta.status
            );
            if !self.fetches[&id].is_background() && self.query.is_some() {
                let failed = self.fail_query(ExecError::RangeContract(id, msg.clone()));
                self.pending_actions.push_back(failed);
            }
            return Err(ExecError::RangeContract(id, msg));
        }
        Ok(())
    }

    /// Validate HTTP response headers against the strict range & validator-pinning contract.
    pub fn response_begin(&mut self, id: FetchId, meta: &ResponseMeta) -> Result<(), ExecError> {
        #[cfg(feature = "format-virtual-zarr")]
        {
            self.response_begin_inner(id, meta, false)
        }
        #[cfg(not(feature = "format-virtual-zarr"))]
        {
            self.response_begin_inner(id, meta)
        }
    }

    fn response_begin_inner(
        &mut self,
        id: FetchId,
        meta: &ResponseMeta,
        #[cfg(feature = "format-virtual-zarr")] virtual_checked: bool,
    ) -> Result<(), ExecError> {
        let Some(source) = self.fetches.get(&id).map(Fetch::source) else {
            return Ok(());
        };
        if self.is_zarr(source) {
            return self.zarr_response_begin(id, source, meta);
        }
        #[cfg(feature = "format-virtual-zarr")]
        {
            if !virtual_checked {
                self.check_virtual_chunk_validators(id, meta, meta.validator.as_deref(), None)?;
            }
            if meta.status == 404 && self.fetches[&id].is_metadata() {
                let f = &self.fetches[&id];
                let req = rg_core::ReadRequest {
                    object: f.object,
                    mode: f.mode,
                    offset: f.range.start,
                    len: f.range.end.saturating_sub(f.range.start),
                };
                if let Some(directory::Destination::Job { page, request }) = self
                    .query
                    .as_ref()
                    .and_then(|q| q.directory.inflight.get(&id))
                    .copied()
                    && self
                        .query
                        .as_ref()
                        .and_then(|q| q.directory.jobs.get(&(source, page)))
                        .is_some_and(|active| active.job.allows_missing(request))
                {
                    let _ = self.fetches.remove(&id);
                    if let Some(q) = self.query.as_mut() {
                        q.directory.inflight.remove(&id);
                        if let Some(active) = q.directory.jobs.get_mut(&(source, page)) {
                            active.inflight = active.inflight.saturating_sub(1);
                            active.job.push_missing(request)?;
                            active.poll_needed = true;
                        }
                    }
                    return Ok(());
                }
                if self.sources.allows_missing(source, req) {
                    let _ = self.fetches.remove(&id);
                    self.sources.push_missing(source, req)?;
                    return Ok(());
                }
            }
        }
        let f = &self.fetches[&id];
        if f.object != rg_core::ObjectId::ROOT {
            let object = f.object;
            let size = if f.mode == rg_core::FetchMode::Range {
                meta.complete_length
            } else {
                meta.content_length
            };
            let (validator, length) = self.sources.children.entry((source, object)).or_default();
            if meta.status == 412
                || validator.is_some() && *validator != meta.validator
                || length.zip(size).is_some_and(|(a, b)| a != b)
            {
                self.sources.remove(source);
                self.source_replaced(source);
                return Err(ExecError::RangeContract(
                    id,
                    "object identity changed".into(),
                ));
            }
            self.fetches
                .response_begin(id, meta, |_, _| Ok(()))
                .map_err(|e| ExecError::RangeContract(id, e.0))?;
            if validator.is_none() {
                validator.clone_from(&meta.validator)
            }
            if length.is_none() {
                *length = size
            }
            self.network.begin(id, source);
            return Ok(());
        }
        match self.sources.pin_validator(source, meta) {
            sources::PinOutcome::Changed(_) | sources::PinOutcome::PackStale
                if self.fetches[&id].started_speculative() =>
            {
                self.restart_after_speculation(ReplayCause::SpeculativeValidatorChanged { source });
                return Ok(());
            }
            sources::PinOutcome::PackStale => {
                self.retry_stale_pack(source);
                return Ok(());
            }
            sources::PinOutcome::Changed(old) => {
                if self.invalidate_stale_foreground(source)
                    && self
                        .query
                        .as_ref()
                        .is_some_and(|q| q.retry_target.is_some())
                {
                    self.restart_after_speculation(ReplayCause::SpeculativeValidatorChanged {
                        source,
                    });
                    return Ok(());
                }
                let message = if meta.status == 412 {
                    "HTTP 412 Precondition Failed".to_owned()
                } else {
                    format!(
                        "source validator changed: pinned={old}, got={}",
                        meta.validator.as_deref().unwrap_or("")
                    )
                };
                if !self.fetches[&id].is_background() && self.query.is_some() {
                    let failed = self.fail_query(ExecError::RangeContract(id, message.clone()));
                    self.pending_actions.push_back(failed);
                }
                self.sources.remove(source);
                self.source_replaced(source);
                return Err(ExecError::RangeContract(id, message));
            }
            sources::PinOutcome::Accepted => {}
        }
        self.fetches
            .response_begin(id, meta, |_, _| Ok(()))
            .map_err(|e| ExecError::RangeContract(id, e.0))?;
        self.sources.observe_response(source, meta);
        // Low-priority requests (including ones promoted after dispatch) have
        // a different scheduling history. Keep them out of foreground epochs,
        // whose estimates also price coalescing and first-paint head starts.
        if !self.fetches[&id].started_speculative() {
            self.network.begin(id, source);
        }
        Ok(())
    }

    fn retry_stale_pack(&mut self, source: SourceId) {
        let _ = self.replay_active_query(ReplayCause::StalePack { source });
    }

    /// Push an arbitrary network chunk for an in-flight fetch.
    ///
    /// For coalesced multi-block fetches, bytes are demuxed directly into each overlapping
    /// block's `StreamBlockDecoder::push_bytes` and gap bytes are discarded in O(1).
    /// Blocks complete and advance row watermarks *mid-response* while later blocks are still in flight.
    pub fn ingest_bytes(&mut self, id: FetchId, chunk: &[u8]) -> Result<(), ExecError> {
        if self.decode_pool.is_active(id) {
            return Err(ExecError::DecodeProtocol(
                "compressed bytes sent to remote destination",
            ));
        }
        if self.fetches.get(&id).is_some_and(|f| {
            self.sources.packed(f.source) && f.phase != rg_transport::FetchPhase::Streaming
        }) {
            return Err(ExecError::RangeContract(
                id,
                "packed source requires response headers before bytes".into(),
            ));
        }
        if let Some(f) = self
            .fetches
            .get(&id)
            .filter(|f| f.object != rg_core::ObjectId::ROOT || self.is_zarr(f.source))
        {
            if f.phase != rg_transport::FetchPhase::Streaming {
                return Err(ExecError::RangeContract(
                    id,
                    "Zarr source requires response headers before bytes".into(),
                ));
            }
            if f.is_metadata() && f.cursor.saturating_add(chunk.len() as u64) > f.range.end {
                return Err(ExecError::RangeContract(
                    id,
                    "Zarr metadata exceeds its requested extent".into(),
                ));
            }
        }
        if chunk.len() > self.read_credit(id, chunk.len()) {
            return Err(ExecError::DecodeProtocol(
                "compressed input exceeds read credit",
            ));
        }
        if self
            .query
            .as_ref()
            .is_some_and(|q| q.codec_headers.inflight.contains_key(&id))
            && self
                .fetches
                .get(&id)
                .is_some_and(|f| chunk.len() as u64 > f.remaining_bytes())
        {
            return Err(ExecError::RangeContract(
                id,
                "oversized codec header".into(),
            ));
        }
        self.network.ingest(id, chunk.len());
        if self.fetches.get(&id).is_some_and(Fetch::is_metadata) {
            let ingest = self
                .fetches
                .ingest(id, chunk, self.query.is_some(), |_| None)
                .map_err(|e| ExecError::RangeContract(id, e.0))?;
            if let Some(q) = self.query.as_mut() {
                if q.codec_headers.inflight.contains_key(&id)
                    || matches!(
                        q.directory.inflight.get(&id),
                        Some(directory::Destination::Block(_))
                    )
                {
                    q.stats.bytes_ingested_blocks += ingest.metadata_bytes;
                } else {
                    q.stats.bytes_ingested_metadata += ingest.metadata_bytes;
                }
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

    /// Signal completion (or failure) of an in-flight fetch.
    pub fn fetch_end(&mut self, id: FetchId, result: Result<(), String>) {
        let Some(fetch) = self.fetches.get(&id) else {
            return;
        };
        let background = fetch.is_background();
        let error = match result {
            Ok(()) if self.decode_pool.unfinished(id) => Some(ExecError::DecodeProtocol(
                "remote end before block completion",
            )),
            Err(msg) => Some(ExecError::FetchFailed(id, msg)),
            Ok(()) => fetch
                .end_error()
                .map(|msg| ExecError::RangeContract(id, msg)),
        };
        if let Some(err) = error {
            if fetch.started_speculative() && !fetch.is_background() {
                let source = fetch.source;
                self.discard_fetch(id, true);
                self.restart_after_speculation(ReplayCause::SpeculativeStreamFailed {
                    source,
                    key: None,
                });
                return;
            }
            if !fetch.is_background()
                && let Some(q) = self.query.as_mut()
            {
                q.fail(err);
            }
            // An error EOF need not mean the worker disposed its decoders.
            // Keep their credit until a cancellation acknowledgement arrives.
            self.discard_fetch(id, self.decode_pool.is_active(id));
            if background {
                self.trim_source_cache();
            }
            return;
        }
        // The next slice shares the same decoder. Queue it only after the preceding
        // response has passed its EOF and range checks.
        if let [share] = fetch.shares() {
            let b = share.block;
            let end = b.offset + u64::from(b.len);
            if fetch.range.end < end
                && self
                    .blocks
                    .get(&b.key)
                    .is_some_and(|cb| cb.state.row_window().is_some())
            {
                self.planned_ranges.push_back(CoalescedRange {
                    object: b.object,
                    source: b.key.source,
                    start: fetch.range.end,
                    end,
                    blocks: vec![b],
                });
            }
        }
        self.decode_pool.finish(id);
        // Only complete bodies feed the per-origin bandwidth estimate.
        self.network.end(id, true);
        // ingest_bytes finalized each decoder exactly at its block boundary.
        let ended = self.fetches.remove(&id);
        if let Some(f) = &ended {
            self.producer_ended(id, f, true);
        }
        if let Some(Fetch {
            source,
            range,
            mode,
            body: FetchBody::Metadata { buf, .. },
            object,
            ..
        }) = ended
        {
            if let Some(q) = self.query.as_mut()
                && let Some(probe) = q.codec_headers.inflight.remove(&id)
            {
                if buf.len() as u64 != range.end - range.start {
                    q.fail(ExecError::RangeContract(
                        id,
                        "truncated codec header".into(),
                    ));
                } else {
                    if let Some(window) =
                        rg_format::zstd_frame_window(&buf, probe.decoded_len, probe.compressed_len)
                    {
                        q.codec_headers.windows.insert(probe.key, window);
                    }
                    q.codec_headers.prefixes.insert(probe.key, buf);
                }
            } else if let Some(dest) = self
                .query
                .as_mut()
                .and_then(|q| q.directory.inflight.remove(&id))
            {
                if let Err(e) = self.finish_directory_read(source, dest, &buf)
                    && let Some(q) = &mut self.query
                {
                    q.fail(e)
                }
            } else if self.is_zarr(source) {
                if let Err(e) = self.finish_zarr_metadata(source, object, range, buf)
                    && let Some(q) = &mut self.query
                {
                    q.fail(e);
                }
            } else {
                if let Err(e) = self.sources.push_chunk(
                    source,
                    rg_core::ReadRequest {
                        object,
                        mode,
                        offset: range.start,
                        len: range.end - range.start,
                    },
                    buf,
                ) && let Some(q) = &mut self.query
                {
                    q.fail(e.into());
                }
            }
        }
        if background {
            self.trim_source_cache();
        }
    }

    /// `poll(WorkBudget(0))`: queued actions, a built manifest and already
    /// planned ranges only. Returns `Yield` while CPU work (metadata parsing,
    /// planning steps, admission, decoding) is deferred to a budgeted poll.
    fn dispatch_only(&mut self) -> Action {
        // A manifest already built is delivered first.
        if let Some(i) = self.pending_actions.iter().position(|a| {
            matches!(
                a,
                Action::NativeView(_)
                    | Action::GpuLayer(_)
                    | Action::PlannedGeometry(_)
                    | Action::ProvisionalStretch { .. }
            )
        }) {
            return self.pending_actions.remove(i).unwrap();
        }
        if self.query.as_ref().is_some_and(|q| q.phase.run().is_some()) {
            self.isolate_first_paint();
            if let Some(act) = self.dispatch_range() {
                self.pending_actions.push_back(act);
            }
            if let Some(act) = self.pending_actions.pop_front() {
                return act;
            }
            if self.query.as_ref().is_some_and(|q| q.progressive.is_some())
                && let Some(act) = self.dispatch_next_header()
            {
                return act;
            }
        }
        Action::Yield
    }

    fn dispatch_next_header(&mut self) -> Option<Action> {
        let queued = self.sources.queued_sources();
        if queued.is_empty() {
            return None;
        }
        let idx = self.header_position(&queued)?;
        let (source, request) = self.sources.take_queued(idx)?;
        let rg_core::ReadRequest {
            object,
            offset,
            len,
            ..
        } = request;
        self.preempt_background_for(source);
        let id = self.alloc_fetch_id();
        self.fetches.insert(
            id,
            if object == rg_core::ObjectId::ROOT && request.mode == rg_core::FetchMode::Range {
                Fetch::metadata(source, offset..offset + len)
            } else {
                Fetch::request(source, request)
            },
        );
        self.pending_actions.push_back(Action::Fetch {
            class: crate::FetchClass::Foreground,
            object,
            id,
            source,
            offset,
            len,
        });
        self.pending_actions.pop_front()
    }

    /// Advance the sans-IO state machine by up to `budget` deterministic work units.
    /// Planning is incremental: while a query's plan is staged, each poll
    /// performs one bounded planning step and returns `Yield` (or `NativeView`).
    pub fn poll(&mut self, budget: WorkBudget) -> Action {
        let action = self.poll_inner(budget);
        match &action {
            Action::Fetch { id, .. } | Action::DecodeFetch { id, .. } => self.ack_fetch(*id),
            Action::NativeView(_) | Action::GpuLayer(_) => self.ack_manifest(),
            Action::NativeStrip {
                query,
                tile_id,
                row_start,
                row_count,
                tile_w,
                format,
                data,
                ..
            } => self.ack_native_strip(
                *query, *tile_id, *row_start, *row_count, *tile_w, *format, data,
            ),
            Action::NativeBandStrip {
                query,
                pool,
                tile,
                row_start,
                row_count,
                data,
                ..
            } => self.ack_band_strip(*query, *pool, tile.tile_id, *row_start, *row_count, data),
            _ => {}
        }
        action
    }

    /// Stage a record for a host which may resize its poll buffer. A fetch, manifest or
    /// band strip must be acknowledged when the host consumes the record.
    pub fn poll_held(&mut self, budget: WorkBudget) -> Action {
        let action = self.poll_inner(budget);
        if let Action::Fetch { id, .. } | Action::DecodeFetch { id, .. } = &action {
            self.fetches.get_mut(id).expect("live fetch action").phase = FetchPhase::Held;
        }
        action
    }

    /// Commit host delivery. Only now can a descriptor install its worker tables.
    pub fn ack_fetch(&mut self, id: FetchId) {
        self.fetches.mark_issued(id);
        self.decode_pool.issued(id);
    }

    /// Whether a staged manifest for this query is still deliverable.
    pub fn queued_manifest(&self, q: QueryId) -> bool {
        self.residency.queued_view(q)
    }
    /// Commit delivery while keeping the undo snapshot for an install failure.
    pub fn ack_manifest(&mut self) {
        if let Some(q) = &mut self.query
            && self.residency.queued_view(q.id)
            && let Some(c) = &mut q.overview
        {
            c.delivered = true;
        }
        self.residency.delivered();
    }
    pub fn queued_gpu_layer(&self, q: QueryId) -> bool {
        self.queued_manifest(q)
    }
    pub fn ack_gpu_layer(&mut self) {
        self.ack_manifest();
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ack_native_strip(
        &mut self,
        q: QueryId,
        tile_id: u32,
        start: u32,
        count: u32,
        tile_w: u32,
        format: PixelFormat,
        data: &[u8],
    ) {
        let rect = Rect::new(0, start, tile_w, start + count);
        let invalid = crate::eval::invalid_bounds(rect, data, format);
        self.residency
            .observe_strip(q, tile_id, start, start + count, invalid);
    }

    pub fn ack_band_strip(
        &mut self,
        q: QueryId,
        pool: u32,
        id: u32,
        start: u32,
        count: u32,
        data: &[u8],
    ) {
        self.residency
            .observe_band(q, pool, id, start, start + count, data);
    }

    fn poll_inner(&mut self, budget: WorkBudget) -> Action {
        if self.query.as_ref().is_some_and(ActiveQuery::is_failed)
            && let Some(failed) = self.finish_query(QueryExit::Failed)
        {
            return failed;
        }
        if self.query.is_none() {
            // A manifest for a cancelled query is never delivered.
            self.clear_pending_manifests();
            self.residency.rollback();
        }
        if let Some(act) = self.pending_actions.pop_front() {
            return act;
        }
        if self.query.is_none() {
            return self.dispatch_speculative().unwrap_or(Action::Idle);
        }
        // A zero budget is a dispatch-only poll for a host whose frame slice is
        // spent: hand out a manifest that is already built or the next range
        // that admission already planned, but never parse, plan, admit or decode.
        if budget.0 == 0 {
            return self.dispatch_only();
        }

        // A warm submit may have advanced planning before the first poll.
        // Never plan scratch until the host has received OverviewBegin.
        if self
            .query
            .as_ref()
            .and_then(|q| q.overview.as_ref())
            .is_some_and(|c| c.begin_pending)
        {
            return Action::Yield;
        }
        if let Some(action) = self.poll_codec_headers() {
            return action;
        }
        let waiting_for_zarr = match self.poll_zarr_metadata() {
            Some(Action::Idle) => true,
            Some(action) => return action,
            None => false,
        };
        // Phase 1: Sans-IO sparse metadata discovery.
        if self.sources.any_poll_needed() {
            for source in self.sources.poll_needed_ids() {
                if self.sources.has_queued(source)
                    || self.fetches.values().any(|f| f.source() == source)
                {
                    continue;
                }
                let budget = self.link.header_probe_bytes(self.cfg.header_probe_bytes);
                let probe = self
                    .query
                    .as_ref()
                    .and_then(|q| q.mosaic_slots.as_ref())
                    .map_or(budget, |s| s.probe_bytes(source, budget));
                let Some(parser) = self.sources.parser_mut(source) else {
                    continue;
                };
                match parser.poll(probe) {
                    Ok(rg_format::probe::ProbeStep::Ready(index)) => {
                        let parser = std::mem::take(parser);
                        if let SourceIndex::Tiff(cog) = index.as_ref() {
                            if !self.sources.packed_index_fits(source, cog) {
                                self.retry_stale_pack(source);
                                return Action::Yield;
                            }
                            if self.draining_enabled
                                && !self.sources.packed(source)
                                && let Some(bytes) = parser.prefix()
                            {
                                self.seed_probe(source, cog, bytes);
                            }
                        }
                        self.sources.finish_parse(source, *index);
                    }
                    Ok(rg_format::probe::ProbeStep::Need(ranges)) => {
                        if ranges.is_empty() || ranges.iter().any(|r| !directory::valid(*r)) {
                            return self.fail_query(FormatError::FailedBlock.into());
                        }
                        self.sources.queue_ranges(source, ranges);
                    }
                    Err(_) if self.sources.packed(source) => {
                        self.retry_stale_pack(source);
                        return Action::Yield;
                    }
                    Err(e) => return self.fail_query(ExecError::Format(e)),
                }
            }
        }

        if !waiting_for_zarr {
            self.maybe_start_progressive_wave1();
        }
        let in_wave1 = self.query.as_ref().is_some_and(|q| q.progressive.is_some());

        if !in_wave1 {
            if !self.sources.queued_sources().is_empty() {
                if let Some(action) = self.dispatch_next_header() {
                    return action;
                }
                return Action::Idle;
            }

            if waiting_for_zarr
                || self.fetches.iter().any(|(id, f)| {
                    f.is_metadata()
                        && !self.query.as_ref().is_some_and(|q| {
                            matches!(
                                q.directory.inflight.get(id),
                                Some(directory::Destination::Block(_))
                            )
                        })
                })
            {
                if let Some(action) = self.poll_directory_pages() {
                    return action;
                }
                return Action::Idle;
            }
        }

        if let Some(error) = self
            .query
            .as_mut()
            .and_then(|q| q.phase.planning_mut()?.pack_plan_error.take())
        {
            return self.fail_query(ExecError::Plan(error));
        }
        if self.query.as_ref().is_some_and(|q| q.pending_publish) {
            self.commit_planned();
            if let Err(err) = self.reconcile_planned_ranges() {
                return self.fail_query(err);
            }
        }
        if let Some(action) = self
            .query
            .as_mut()
            .and_then(|q| q.phase.run_mut()?.pack_actions.pop_front())
        {
            return action;
        }

        // Phase 2: Build static bipartite Plan (aligned or reprojected). Staged
        // (mosaic / analytics) planning advances one bounded step at a time,
        // each charged to the budget in native pixels like decoding. A newly
        // published manifest is returned before any further planning.
        let mut remaining = budget.0;
        let mut published = None;
        while self.query.as_ref().is_some_and(|q| q.phase.is_planning()) {
            match self.prepare_plan(remaining) {
                StepOutcome::CodecHeaders | StepOutcome::OverviewBegin => return Action::Yield,
                StepOutcome::Failed(PlanError::ResidencyOverflow { .. })
                    if self.shrink_overview() =>
                {
                    return Action::Yield;
                }
                StepOutcome::Failed(err) => {
                    let q = self.query.as_mut().unwrap();
                    let mut queued = false;
                    for input in &q.inputs {
                        queued |= self.sources.queue_identity(input.source);
                    }
                    if queued {
                        if let Some(stage) = q.phase.planning_mut() {
                            stage.pack_plan_error = Some(err);
                            return Action::Yield;
                        }
                    }
                    self.apply_step_failure(err);
                    return self
                        .finish_query(QueryExit::Failed)
                        .expect("an active query reports its failure");
                }
                StepOutcome::Planned { manifest } => {
                    let q = self.query.as_mut().unwrap();
                    let run = q.phase.run_mut().expect("installed plan");
                    let mut unconfirmed: BTreeSet<_> = q
                        .inputs
                        .iter()
                        .map(|i| i.source)
                        .filter(|&source| self.sources.needs_identity(source))
                        .collect();
                    if !unconfirmed.is_empty() {
                        // A normal cold dense plan already checks each source on
                        // its first data response. Sparse and off-screen sources
                        // can disappear entirely from the dependency graph.
                        for key in run.plan.blocks.keys() {
                            if !run.units.liveness().cancelled(key) {
                                unconfirmed.remove(&key.source);
                            }
                            if unconfirmed.is_empty() {
                                break;
                            }
                        }
                    }
                    if let Some(manifest) = manifest {
                        run.pack_actions.push_front(manifest);
                    }
                    q.pending_publish = true;
                    let mut queued = false;
                    for source in unconfirmed {
                        queued |= self.sources.queue_identity(source);
                    }
                    if queued {
                        return Action::Yield;
                    }
                    self.commit_planned();
                    if let Err(err) = self.reconcile_planned_ranges() {
                        return self.fail_query(err);
                    }
                    published = self
                        .query
                        .as_mut()
                        .and_then(|q| q.phase.run_mut()?.pack_actions.pop_front());
                    break;
                }
                StepOutcome::Pending {
                    manifest: Some(blob),
                    cost,
                } => {
                    let needs_identity = self
                        .query
                        .as_ref()
                        .unwrap()
                        .inputs
                        .iter()
                        .any(|i| self.sources.needs_identity(i.source));
                    if !needs_identity {
                        self.publish_rendered();
                        return blob;
                    }
                    // Finish deriving block dependencies before exposing a view
                    // whose only evidence may still be packed geometry.
                    if let Some(stage) = self.query.as_mut().unwrap().phase.planning_mut() {
                        stage.pack_actions.push_back(blob);
                    }
                    remaining = remaining.saturating_sub(cost.max(1));
                    if remaining == 0 {
                        break;
                    }
                }
                StepOutcome::Pending {
                    cost,
                    manifest: None,
                } => {
                    remaining = remaining.saturating_sub(cost.max(1));
                    if remaining == 0 {
                        break;
                    }
                }
            }
        }
        if let Some(blob) = published {
            return blob;
        }
        if let Some(action) = self.pending_actions.pop_front() {
            return action;
        }
        // The budget ran out mid-plan; the host polls again for the next step.
        if self.query.as_ref().is_some_and(|q| q.phase.is_planning()) {
            return Action::Yield;
        }

        if let Some(action) = self.poll_directory_pages() {
            return action;
        }
        loop {
            // Phase 3: Atomic consumer-side admission + streaming range coalescing.
            if let Err(err) = self.admit_units() {
                return self.fail_query(err);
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
            match self.replay_slab(remaining) {
                Ok(true) => return Action::Yield,
                Err(err) => return self.fail_query(err),
                Ok(false) => {}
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
            .and_then(|q| q.phase.run())
            .is_some_and(|run| {
                #[cfg(feature = "stencils")]
                if run.stencil_cursor.is_some() {
                    return true;
                }
                run.units.has_ready()
            });
        if remaining == 0 && has_ready {
            return Action::Yield;
        }
        if budget.0 == 0 {
            return Action::Idle;
        }

        if in_wave1 {
            if let Some(action) = self.dispatch_next_header() {
                return action;
            }
            let wave1_done = self
                .query
                .as_ref()
                .and_then(|q| q.phase.run())
                .is_some_and(RunState::is_done)
                && !self.decode_pool.outstanding()
                && self.planned_ranges.is_empty()
                && self.fetches.values().all(Fetch::is_background)
                && self
                    .query
                    .as_ref()
                    .is_none_or(|q| !self.residency.queued_view(q.id));
            let metadata_done = self.sources.queued_sources().is_empty()
                && !self.sources.any_poll_needed()
                && !self.fetches.values().any(Fetch::is_metadata);
            if wave1_done && metadata_done {
                self.advance_progressive_wave2();
                return Action::Yield;
            }
            return self.dispatch_speculative().unwrap_or(Action::Idle);
        }

        // The host reduces its resident texture words in bounded strips once
        // physical I/O and display work yield. Cached reductions bypass this.
        if self.resident_analytics_request().is_some() {
            return Action::Yield;
        }

        // Phase 4: Completion and deterministic histogram reduction.
        let is_done = self
            .query
            .as_ref()
            .and_then(|q| q.phase.run())
            .is_some_and(RunState::is_done);
        if is_done
            && !self.decode_pool.outstanding()
            && self.planned_ranges.is_empty()
            && self.fetches.values().all(Fetch::is_background)
        {
            // Dynamic occlusion may have retired the last intended read after
            // planning. Do not publish completion on unchecked packed evidence.
            let mut queued = false;
            for input in &self.query.as_ref().unwrap().inputs {
                queued |= self.sources.queue_identity(input.source);
            }
            if queued {
                return Action::Yield;
            }
            if let Some(c) = self.query.as_mut().and_then(|q| q.overview.as_mut()) {
                if !self.unreleased_frags.is_empty() {
                    return Action::Idle;
                }
                c.waiting = true;
                return Action::Yield;
            }
            return self
                .finish_query(QueryExit::Completed)
                .expect("a running query completes");
        }

        self.dispatch_speculative().unwrap_or(Action::Idle)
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

    /// Next queued metadata range to dispatch during Phase 1 discovery.
    /// For mosaics, dispatch top-most scenes first (descending painter index),
    /// fetching all bands of scene `i` before scene `i - 1` (preserving band
    /// order within each scene). Non-mosaic queries preserve queue order.
    fn header_position(&self, sources: &[SourceId]) -> Option<usize> {
        let budget = self.budget();
        let Some(slots) = self.query.as_ref().and_then(|q| q.mosaic_slots.as_ref()) else {
            return sources
                .iter()
                .position(|&s| budget.foreground_fits(self.network.origin(s)));
        };
        sources
            .iter()
            .enumerate()
            .filter(|(_, s)| budget.foreground_fits(self.network.origin(**s)))
            .max_by_key(|(pos, s)| {
                let rank = slots
                    .header_rank(**s)
                    .map(|(scene, band)| (scene, std::cmp::Reverse(band)));
                (rank, std::cmp::Reverse(*pos))
            })
            .map(|(pos, _)| pos)
    }

    /// First dispatchable queued GET, in order. A mosaic instead gives the next
    /// slot to the scene with the fewest live GETs (round-robin on ties),
    /// preserving each scene's own order.
    fn fair_position(&mut self, sources: Vec<SourceId>) -> Option<usize> {
        let Some(slots) = self.query.as_ref().and_then(|q| q.mosaic_slots.as_ref()) else {
            let budget = self.budget();
            return sources
                .iter()
                .position(|&s| budget.foreground_fits(self.network.origin(s)));
        };
        let budget = self.budget();
        let candidates: Vec<_> = sources
            .iter()
            .enumerate()
            .filter(|(_, s)| budget.foreground_fits(self.network.origin(**s)))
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

    /// A fresh capacity snapshot. Dispatch, preemption and admission mutate the
    /// fetch table within a poll, so each decision point takes its own.
    pub(crate) fn budget(&self) -> ConnectionBudget {
        ConnectionBudget::snapshot(
            &self.link,
            self.cfg.max_inflight_fetches,
            &self.fetches,
            &self.network,
            self.planned_ranges.len(),
        )
    }

    /// Cancel the speculative drain if a foreground GET to `source` needs its slot.
    fn preempt_background_for(&mut self, source: SourceId) {
        let origin = self.network.origin(source);
        // A parked receive window can delay completion of the coarse prefix,
        // and thereby the dispatch of its dependent fine wave. Reset an unclaimed
        // multiplexed stream before this gate begins to spend link bandwidth.
        let coarse_gate = self
            .query
            .as_ref()
            .and_then(|q| q.phase.run())
            .is_some_and(|r| matches!(r.admission, Admission::Underlay { .. }));
        if origin.is_some_and(|o| self.network.estimate(o).transport == Transport::Multiplexed) {
            let mut victims: Vec<_> = self
                .fetches
                .iter()
                .filter(|(_, f)| {
                    f.owner() == Some(FetchOwner::Speculative)
                        && self.network.origin(f.source) == origin
                })
                .map(|(&id, f)| (f.remaining_bytes(), id))
                .collect();
            // At most one parked receiver can spend its wire window beside an
            // independent foreground wave. Keep the nearest completion.
            victims.sort_unstable();
            for (_, id) in victims.into_iter().skip(usize::from(!coarse_gate)) {
                self.prefetch.governor.stats.preemptions += 1;
                self.discard_fetch(id, true);
            }
        }
        let is_h1 = origin
            .is_some_and(|o| matches!(self.network.estimate(o).transport, Transport::Http1 { .. }));
        while !self.budget().can_dispatch_beside_drain(origin) {
            let budget = self.budget();
            if let Some(id) = budget.preemptible(origin) {
                let is_tiny_tail = |fid: FetchId| {
                    self.fetches.get(&fid).is_some_and(|f| {
                        matches!(
                            &f.body,
                            FetchBody::Blocks(b) if f.remaining_bytes() <= b.policy().tiny_tail_bytes
                        )
                    })
                };
                if is_h1 && is_tiny_tail(id) {
                    // On HTTP/1.1, cancelling a tiny tail closes the connection and forces a
                    // reconnect handshake. Prefer another non-tiny speculative fetch on this
                    // pool if present; otherwise let the tiny tail finish on its warm socket.
                    let alt = self
                        .fetches
                        .iter()
                        .filter(|(fid, f)| {
                            f.owner() == Some(FetchOwner::Speculative)
                                && self.network.origin(f.source) == origin
                                && !is_tiny_tail(**fid)
                        })
                        .min_by_key(|(fid, f)| (f.cursor.saturating_sub(f.range.start), **fid))
                        .map(|(&fid, _)| fid);
                    if let Some(alt_id) = alt {
                        self.prefetch.governor.stats.preemptions += 1;
                        self.discard_fetch(alt_id, true);
                        continue;
                    }
                    break;
                }
                self.prefetch.governor.stats.preemptions += 1;
                self.discard_fetch(id, true);
            } else if let Some(id) = self.fetches.draining() {
                self.discard_fetch(id, true);
            } else {
                break;
            }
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
        self.query.as_ref()?;
        if self.fetches.dispatch_gated() {
            return None;
        }
        if let Some(b) = self.query.as_ref()?.directory.whole.front().copied()
            && self
                .budget()
                .foreground_fits(self.network.origin(b.key.source))
        {
            self.query.as_mut()?.directory.whole.pop_front();
            return Some(self.issue_directory_read(
                b.key.source,
                rg_core::ReadRequest {
                    object: b.object,
                    mode: rg_core::FetchMode::Whole,
                    offset: 0,
                    len: b.len.into(),
                },
                directory::Destination::Block(b.key),
            ));
        }
        // A segment for a parked ring must not monopolize a connection needed
        // by the other contributors. Resume it after its unread suffix drains.
        let eligible: Vec<_> = self
            .planned_ranges
            .iter()
            .enumerate()
            .filter(|(_, span)| {
                // A suffix must never overtake local replay of its prefix.
                if span.blocks.first().is_some_and(|b| {
                    b.offset < span.start
                        && self
                            .prefetch
                            .store
                            .entries()
                            .get(&b.key)
                            .is_some_and(|e| e.replay().is_some())
                }) {
                    return false;
                }
                span.blocks
                    .first()
                    .and_then(|b| self.blocks.get(&b.key))
                    .and_then(|cb| cb.state.row_window())
                    .is_none_or(|(ring, decoder)| ring.pending.is_empty() && !decoder.window_full())
            })
            .map(|(index, span)| (index, span.source))
            .collect();
        let index = eligible[self.fair_position(eligible.iter().map(|s| s.1).collect())?].0;
        let q = self.query.as_ref()?;
        let mut span = self.planned_ranges.remove(index)?;
        if let [b] = span.blocks.as_slice()
            && let Some((ring, _)) = self.blocks.get(&b.key).and_then(|cb| cb.state.row_window())
        {
            // One stream per physical tile on a sufficiently wide multiplexed
            // transport. On narrow/unknown links use disjoint, lookahead-sized
            // byte ranges so every open request can finish even when all of
            // its decoded rows are pinned. A decoder survives segment boundaries.
            let multiplexed = self
                .network_estimate(span.source)
                .is_some_and(|net| net.transport == Transport::Multiplexed);
            if !multiplexed
                || q.phase.run().is_some_and(|run| {
                    run.peak_band_streams > self.link.capacity(self.cfg.max_inflight_fetches)
                })
            {
                span.end = span.end.min(span.start + ring.pending.capacity() as u64);
            }
        }
        let len = span.end - span.start;
        let count = self.planned_ranges.len() + 1;
        let mut head_start = None;
        if self.link.allows_head_start()
            && !self.has_split_block()
            && q.warmup.is_cold()
            && !q.phase.run().is_some_and(|run| run.units.has_ready())
            && q.inputs.len() == 1
            && count <= self.link.capacity(self.cfg.max_inflight_fetches)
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
        let mosaic = q.mosaic_slots.is_some();
        self.preempt_background_for(span.source);
        let drain_policy = self.initial_drain_policy(span.source);
        let id = FetchId(self.next_fetch_id);
        let blocks = &self.blocks;
        let mut fetch = Fetch::blocks(
            span.source,
            span.start..span.end,
            span.blocks,
            FetchOwner::Foreground,
            drain_policy,
        )
        .with_generations(|key| blocks.get(key).map_or(0, |cb| cb.generation));
        let remote = match self.remote_action(id, &fetch) {
            // Keep the fair scene slot and its exact GET when all workers
            // are full. The local destination was already charged at admission.
            Some(Err(_)) if mosaic => None,
            Some(Err(_)) => {
                self.planned_ranges.insert(
                    index,
                    CoalescedRange {
                        object: fetch.object,
                        source: fetch.source,
                        start: fetch.range.start,
                        end: fetch.range.end,
                        blocks: fetch.shares().iter().map(|s| s.block).collect(),
                    },
                );
                return None;
            }
            action => action.and_then(Result::ok),
        };
        self.next_fetch_id += 1;
        let q = self.query.as_mut().unwrap();
        q.stats.http_block_fetches += 1;
        q.stats.issued_block_bytes += fetch
            .shares()
            .iter()
            .map(|s| {
                s.end()
                    .min(fetch.range.end)
                    .saturating_sub(s.block.offset.max(fetch.range.start))
            })
            .sum::<u64>();
        q.warmup = Warmup::Warm;
        if head_start.is_some() {
            self.fetches.clear_head_start();
            fetch.head_start = head_start;
        } else {
            self.fetches.spend_head_start();
        }
        if remote.is_none() {
            self.prepare_external(&fetch);
            self.reserve_foreground_tees(id, &fetch);
        }
        self.fetches.insert(id, fetch);
        remote.or(Some(Action::Fetch {
            class: crate::FetchClass::Foreground,
            object: span.object,
            id,
            source: span.source,
            offset: span.start,
            len,
        }))
    }

    fn foreground_pending(&self, origin: u32) -> (usize, u64) {
        self.fetches
            .values()
            .filter(|f| f.owner() != Some(FetchOwner::Speculative))
            .map(|f| (f.source(), f.foreground_remaining_bytes()))
            .chain(
                self.planned_ranges
                    .iter()
                    .map(|s| (s.source, s.end - s.start)),
            )
            .filter(|(source, _)| self.network.origin(*source) == Some(origin))
            .fold((0, 0u64), |(n, b), (_, len)| (n + 1, b.saturating_add(len)))
    }

    fn schedule_ranges(&self, blocks: Vec<CoalescedBlock>) -> Vec<CoalescedRange> {
        if blocks.iter().any(|b| {
            self.blocks
                .get(&b.key)
                .is_some_and(|cb| cb.state.row_window().is_some())
        }) {
            // Coalescing two ring tiles could leave the second tile's first
            // band behind the first tile's back-pressured tail.
            return blocks
                .into_iter()
                .map(|b| CoalescedRange {
                    source: b.key.source,
                    object: b.object,
                    start: b.offset,
                    end: b.offset + u64::from(b.len),
                    blocks: vec![b],
                })
                .collect();
        }
        let cap = self.link.max_span_bytes(self.cfg.coalesce_max_span_bytes);
        // On a resident delta a gap between blocks of newly exposed tiles can be
        // exactly the columns already painted. Merge only contiguous ranges.
        // Internal TIFF masks may be interleaved with much larger data tiles.
        // Only join adjacent ranges while reading masks for a validity-only Count.
        let mask_ranges = self.composite_mask_only
            && self
                .query
                .as_ref()
                .and_then(|q| q.plan())
                .is_some_and(|plan| {
                    blocks.iter().any(|b| {
                        plan.blocks
                            .get(&b.key)
                            .is_some_and(|p| p.spec.mask_mode() != rg_format::MaskMode::None)
                    })
                });
        let contiguous_only = self.native_stats.resident_tiles_skipped != 0 || mask_ranges;
        let split_for_decode = !contiguous_only && self.allow_decode_range_split(&blocks);
        if contiguous_only {
            return coalesce_block_ranges_where(blocks, 0, cap, 0, |_, _, s, e| s == e);
        }
        // Never bridge bytes of a tile whose coverage is undecided: they may be
        // cancelled. A frontier also bounds the discarded gap bytes per GET.
        let frontier = self
            .query
            .as_ref()
            .and_then(|q| q.phase.run())
            .and_then(|run| run.frontier.as_ref());
        // A planar TIFF may interleave losing value blocks between quality blocks.
        let key_first = self.composite_key_first
            && self
                .query
                .as_ref()
                .and_then(|q| q.plan())
                .is_some_and(|plan| !plan.accumulators.is_empty());
        let fenced = |source, object, start, end| {
            ((key_first || contiguous_only) && start < end)
                || frontier.is_some_and(|f| !f.allows_gap(source, object, start, end))
        };
        let fixed = |blocks, gap| {
            let max_gap = if frontier.is_some() { gap } else { u64::MAX };
            coalesce_block_ranges_where(blocks, gap, cap, max_gap, |source, object, start, end| {
                !fenced(source, object, start, end)
            })
        };
        if let Schedule::Fixed { max_gap_bytes } = self.link.schedule() {
            return fixed(blocks, max_gap_bytes);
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
                let (count, bytes) = self.foreground_pending(origin);
                let mut cost = self.network.estimate(origin);
                if split_for_decode
                    && cost.transport == Transport::Multiplexed
                    && let Some(plan) = self.query.as_ref().and_then(|q| q.plan())
                {
                    cost.decode_lanes = self.decode_pool.live_lanes().max(1);
                    cost.decode_bps = self.batch_decode_bps(plan, &blocks);
                }
                optimize_block_ranges(
                    blocks,
                    cost,
                    count,
                    bytes,
                    cap,
                    |source, object, start, end| {
                        let planned = &self.query.as_ref().unwrap().physical_offsets;
                        self.fetches.values().any(|f| {
                            f.source == source
                                && f.object == object
                                && f.shares().iter().any(|s| {
                                    s.sink == rg_transport::ShareSink::Compressed
                                        && s.block.offset < end
                                        && s.end() > start
                                })
                        }) || fenced(source, object, start, end)
                            || planned
                                .range((source, object, start)..(source, object, end))
                                .next()
                                .is_some()
                            || self
                                .sources
                                .level_boundaries(source, object)
                                .is_some_and(|bounds| {
                                    bounds
                                        .get(bounds.partition_point(|&off| off < start))
                                        .is_some_and(|&off| off < end)
                                })
                    },
                )
            } else {
                fixed(blocks, self.cfg.coalesce_max_gap_bytes)
            });
        }
        spans
    }

    fn allow_decode_range_split(&self, blocks: &[CoalescedBlock]) -> bool {
        if self.decode_pool.live_lanes() <= 1 || self.cfg.worker_decode_bytes_per_sec == 0 {
            return false;
        }
        let Some(q) = self.query.as_ref() else {
            return false;
        };
        // Multi-scene mosaics and composite stacks already schedule across
        // independent scenes/sources; keep their coalescing invariant to pool size.
        if q.mosaic_slots.is_some() {
            return false;
        }
        if let Some(first) = q.inputs.first()
            && q.inputs.iter().any(|i| i.source != first.source)
        {
            return false;
        }
        if let Some(first) = blocks.first()
            && blocks.iter().any(|b| b.key.source != first.key.source)
        {
            return false;
        }
        true
    }

    fn batch_decode_bps(&self, plan: &rg_plan::Plan, blocks: &[CoalescedBlock]) -> u64 {
        // Weight the expansion ratio by the exact compressed lengths in this batch.
        let mut encoded = 0u128;
        let mut decoded = 0u128;
        for block in blocks {
            let planned = &plan.blocks[&block.key];
            encoded += u128::from(block.len);
            decoded += planned.spec.total_decoded_bytes().unwrap_or(usize::MAX) as u128;
        }
        if encoded == 0 {
            return 0;
        }
        (u128::from(self.cfg.worker_decode_bytes_per_sec) * encoded / decoded.max(1))
            .clamp(1, u128::from(u64::MAX)) as u64
    }
}

#[cfg(test)]
mod header_order_tests {
    use super::*;

    #[test]
    fn mosaic_header_fetches_dispatch_topmost_scene_first_with_all_bands() {
        let mut cfg = Config::default();
        cfg.max_inflight_fetches = 16;
        let mut engine = Engine::new(cfg);
        let camera = rg_plan::Camera3857 {
            bounds: [0.0, 0.0, 100.0, 100.0],
            width: 256,
            height: 256,
        };
        // 3 painter-ordered scenes (0 = bottom, 1 = middle, 2 = top), 2 bands each.
        let scenes = vec![
            rg_mosaic::MosaicScene {
                inputs: vec![
                    InputBinding::auto(SourceId(10), 0),
                    InputBinding::auto(SourceId(11), 0),
                ],
                bounds: Some([0.0, 0.0, 100.0, 100.0]),
            },
            rg_mosaic::MosaicScene {
                inputs: vec![
                    InputBinding::auto(SourceId(20), 0),
                    InputBinding::auto(SourceId(21), 0),
                ],
                bounds: Some([0.0, 0.0, 100.0, 100.0]),
            },
            rg_mosaic::MosaicScene {
                inputs: vec![
                    InputBinding::auto(SourceId(30), 0),
                    InputBinding::auto(SourceId(31), 0),
                ],
                bounds: Some([0.0, 0.0, 100.0, 100.0]),
            },
        ];
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        engine.submit_native_mosaic(scenes, camera, program, std::collections::BTreeMap::new());
        let mut dispatched = Vec::new();
        for _ in 0..16 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch { source, .. } => dispatched.push(source),
                Action::Idle => break,
                other => panic!("unexpected action during header discovery: {other:?}"),
            }
        }
        assert_eq!(
            dispatched,
            vec![
                SourceId(30),
                SourceId(31),
                SourceId(20),
                SourceId(21),
                SourceId(10),
                SourceId(11),
            ],
            "top-most scene's bands must all dispatch before lower scenes"
        );
    }

    #[test]
    fn mosaic_header_fetches_rank_shared_sources_by_highest_scene_and_declared_band_order() {
        let mut cfg = Config::default();
        cfg.max_inflight_fetches = 16;
        let mut engine = Engine::new(cfg);
        let camera = rg_plan::Camera3857 {
            bounds: [0.0, 0.0, 100.0, 100.0],
            width: 256,
            height: 256,
        };
        // Non-monotonic SourceIds and a shared source `A` referenced by both bottom and top scenes.
        let (a, b, c, d) = (SourceId(50), SourceId(10), SourceId(40), SourceId(20));
        let scenes = vec![
            // bottom (scene 0): [A, B]
            rg_mosaic::MosaicScene {
                inputs: vec![InputBinding::auto(a, 0), InputBinding::auto(b, 0)],
                bounds: Some([0.0, 0.0, 100.0, 100.0]),
            },
            // middle (scene 1): [C]
            rg_mosaic::MosaicScene {
                inputs: vec![InputBinding::auto(c, 0)],
                bounds: Some([0.0, 0.0, 100.0, 100.0]),
            },
            // top (scene 2): [A, D] — A has higher numeric ID than D, but is declared band 0!
            rg_mosaic::MosaicScene {
                inputs: vec![InputBinding::auto(a, 0), InputBinding::auto(d, 0)],
                bounds: Some([0.0, 0.0, 100.0, 100.0]),
            },
        ];
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        engine.submit_native_mosaic(scenes, camera, program, std::collections::BTreeMap::new());
        let mut dispatched = Vec::new();
        for _ in 0..16 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch { source, .. } => dispatched.push(source),
                Action::Idle => break,
                other => panic!("unexpected action during header discovery: {other:?}"),
            }
        }
        assert_eq!(
            dispatched,
            vec![a, d, c, b],
            "shared source A must rank with top scene (band 0), then D (band 1), then C, then B"
        );
    }
}
