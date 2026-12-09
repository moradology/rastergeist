//! Sans-IO deterministic streaming execution engine with fixed byte-budgeted arena,
//! atomic consumer-side admission, streaming HTTP range coalescing, Belady's MIN eviction,
//! dual output ports (display + deterministic histogram), `cogzilla-proj` reprojection,
//! and monotone row-watermark readiness.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cogzilla_tiff::{CogIndex, SparseParseResult};
use rg_core::{
    BlockKey, FetchId, FragToken, LANES, PixelFormat, QueryId, Rect, SourceId, TileCoord, UnitId,
    WorkBudget,
};
use cogzilla_proj::CrsModel;
use rg_expr::{Expr, Program};
use rg_format::{DecodedBlock, FormatError, SparseCogParser, StreamBlockDecoder};
use rg_kernel::{
    ColorRamp, DdSketch, Frame, Histogram, ResampleMode, RgbStretch, RowView, SourceWindow,
    decode_sample_f64, pack_rgb_rgba8,
};
use rg_plan::{
    ClipMask, InputBinding, MinSimReport, NativeTileMode, Plan, PlanError, PlanKind,
    ReprojTarget, UnitKind,
};
use thiserror::Error;

mod blocks;
use blocks::{BlockState, CachedBlock, FetchKind};
mod cache;
mod eval;
mod planning;
mod query;
use query::{ActiveQuery, QueryProgram, StagedView, Target};
mod sources;
use sources::physical_level_boundaries;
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
mod retention;
pub use native::{NativeQuerySpec, NativeRgbQuerySpec, NativeStats, StripData};
pub use retention::DrainPolicy;
use retention::RangeUse;
pub use rg_plan::{Camera3857, MosaicResidency, MosaicScene, NativeTileSpec};
pub use rg_transport::{
    CoalescedBlock, CoalescedRange, NetworkCost, Transport, coalesce_block_ranges,
    coalesce_block_ranges_where, optimize_block_ranges,
};

#[derive(Debug, Error)]
pub enum ExecError {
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

/// Deterministic, sans-IO streaming raster execution engine.
pub struct Engine {
    cfg: Config,
    network: rg_transport::Network,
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

impl Engine {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            network: rg_transport::Network::default(),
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

    pub fn arena_used(&self) -> usize {
        self.arena_used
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
        camera: Camera3857,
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
    /// [`rg_plan::MosaicLayout::clip_masks`]), reduced in painter order.
    pub fn submit_native_mosaic_with_sketch(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        program: Program,
        have: MosaicResidency,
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
                    let t = u.native_tile()?;
                    (!u.histogram_only()
                        && u.output_rect.y1 == t.valid_rect.height()
                        && q.completed_units.contains(&u.id)
                        && u.deps.iter().all(|d| {
                            self.blocks
                                .get(&d.block)
                                .is_none_or(|b| matches!(b.state, BlockState::Complete { .. }))
                        }))
                    .then_some(t.tile_id)
                })
            })
    }

    /// The query being planned or streamed, if any. Attributes events such as
    /// `Action::NativeView`, which carry no `QueryId` of their own.
    pub fn active_query_id(&self) -> Option<QueryId> {
        self.query.as_ref().map(|q| q.id)
    }

    /// Live counters, retained through completion and reset at the next submission.
    pub fn native_stats(&self) -> &NativeStats {
        &self.native_stats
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
            let cost = self.prepare_plan(remaining);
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
            // After `finish`, which fills the leased layers.
            self.histogram_cache.release_leases();
            self.reset_block_uses();
            q.stats.native = self.native_stats;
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
        let live = || self.fetches.iter().filter(move |(id, _)| Some(**id) != ignore);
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
        // Never bridge bytes of a tile whose coverage is undecided: they may be
        // cancelled. A frontier also bounds the discarded gap bytes per GET.
        let frontier = self.query.as_ref().and_then(|q| q.frontier.as_ref());
        let fenced = |source, start, end| frontier.is_some_and(|f| !f.allows_gap(source, start, end));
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
}
