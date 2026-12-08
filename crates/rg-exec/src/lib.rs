//! Sans-IO deterministic streaming execution engine with fixed byte-budgeted arena,
//! atomic consumer-side admission, streaming HTTP range coalescing, Belady's MIN eviction,
//! dual output ports (display + deterministic histogram), `cogzilla-proj` reprojection,
//! and monotone row-watermark readiness.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cogzilla_proj::{AdaptiveGridConfig, fill_adaptive_grid};
use cogzilla_tiff::{CogIndex, SparseParseResult};
use rg_core::{
    BlockKey, FetchId, FragToken, LANES, PixelFormat, QueryId, Rect, SourceId, UnitId, WorkBudget,
};
use rg_expr::Program;
use rg_format::{FormatError, SparseCogParser, StreamBlockDecoder};
use rg_kernel::{ColorRamp, Frame, Histogram, ResampleMode, RowView, SourceWindow, decode_sample_f64};
use rg_plan::{
    ClipMask, CoalescedBlock, InputBinding, MinSimReport, NativeTileMode, Plan, PlanError,
    ReprojTarget, coalesce_block_ranges,
};
use thiserror::Error;

mod native;
use native::{HistogramCache, NativeHistogram};
pub use native::{NativeQuerySpec, NativeStats, StripData};
pub use rg_plan::{Camera3857, NativeTileSpec};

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
    /// Maximum total span length of a single coalesced HTTP GET.
    pub coalesce_max_span_bytes: u64,
    /// Retain completed blocks in the engine-wide warm LRU cache across queries (default: true).
    pub retain_warm: bool,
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
    Complete {
        spec: rg_format::BlockSpec,
        buf: Vec<u8>,
        allocated_bytes: usize,
    },
}

impl BlockState {
    #[inline]
    fn watermark(&self) -> u32 {
        match self {
            Self::Decoding { decoder, .. } => decoder.watermark(),
            Self::Complete { spec, .. } => spec.height,
        }
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        match self {
            Self::Decoding { allocated_bytes, .. } | Self::Complete { allocated_bytes, .. } => {
                *allocated_bytes
            }
        }
    }

    #[inline]
    fn row_bytes(&self, row: u32) -> &[u8] {
        match self {
            Self::Decoding { decoder, .. } => decoder.row_bytes(row),
            Self::Complete { spec, buf, .. } => {
                let stride = spec.row_stride_bytes();
                let start = (row as usize) * stride;
                &buf[start..start + stride]
            }
        }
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
    },
}

enum Target {
    Camera {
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
}

struct ActiveQuery {
    id: QueryId,
    inputs: Vec<InputBinding>,
    program: Program,
    output: OutputSpec,
    target: Target,
    resample: ResampleMode,
    /// Keep room for one runnable output while admitting physical blocks. Reset when this
    /// group drains. Tokens held by the caller are charged separately in arena_used.
    largest_admitted_output: usize,
    plan: Option<Plan>,
    next_admit_idx: usize,
    admitted_units: BTreeSet<UnitId>,
    underlay_units: usize,
    completed_units: BTreeSet<UnitId>,
    ready_queue: VecDeque<UnitId>,
    native_hist: Option<NativeHistogram>,
    hist_partials: BTreeMap<UnitId, Histogram>,
    stats: QueryStats,
    failed: Option<ExecError>,
}

/// Deterministic, sans-IO streaming raster execution engine.
pub struct Engine {
    cfg: Config,
    native_gpu_bytes: u64,
    next_query_id: u32,
    next_fetch_id: u64,
    next_frag_token: u64,
    tick: u64,

    /// Engine-wide metadata cache & sparse parsers.
    sources: BTreeMap<SourceId, CogIndex>,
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
    pending_actions: VecDeque<Action>,

    /// Active query.
    query: Option<ActiveQuery>,
    native_stats: NativeStats,
    histogram_cache: HistogramCache,

    /// Reusable L1-resident SIMD VM frame + on-the-fly reprojection coordinate scratch.
    frame: Frame,
    warp_u_scratch: Vec<f32>,
    warp_v_scratch: Vec<f32>,
}

impl Engine {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            native_gpu_bytes: rg_plan::DEFAULT_GPU_BYTES,
            next_query_id: 1,
            next_fetch_id: 1,
            next_frag_token: 1,
            tick: 0,
            sources: BTreeMap::new(),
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
            pending_actions: VecDeque::new(),
            query: None,
            native_stats: NativeStats::default(),
            histogram_cache: HistogramCache::default(),
            frame: Frame::new(),
            warp_u_scratch: Vec::new(),
            warp_v_scratch: Vec::new(),
        }
    }

    pub fn register_source_index(&mut self, source: SourceId, index: CogIndex) {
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
            self.validators.remove(&source);
            self.blocks.retain(|key, block| {
                if key.source != source {
                    return true;
                }
                self.arena_used -= block.state.allocated_bytes();
                false
            });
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

    /// Tune range coalescing, concurrency, and metadata probe size for the active transport
    /// (e.g. aggressive gap/span coalescing on HTTP/1.1 S3 vs tighter gaps on HTTP/2+ multiplexed origins).
    pub fn set_coalescing(
        &mut self,
        max_gap_bytes: u64,
        max_span_bytes: u64,
        max_inflight: usize,
        header_probe_bytes: u64,
    ) {
        self.cfg.coalesce_max_gap_bytes = max_gap_bytes;
        self.cfg.coalesce_max_span_bytes = max_span_bytes.max(64 * 1024);
        self.cfg.max_inflight_fetches = max_inflight.max(1);
        if header_probe_bytes >= 16 * 1024 {
            self.cfg.header_probe_bytes = header_probe_bytes;
        }
    }

    /// Submit a new query. Cancels any prior active query first and reconciles orphaned fetches.
    pub fn submit(&mut self, spec: QuerySpec) -> QueryId {
        self.start_query(
            spec.inputs,
            spec.program,
            spec.output,
            spec.resample,
            Target::Window {
                window: spec.window,
                reproj: spec.reproj,
            },
        )
    }

    pub fn submit_native(&mut self, spec: NativeQuerySpec) -> QueryId {
        self.start_query(
            spec.inputs,
            spec.program,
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

    pub fn submit_native_camera(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: Camera3857,
        program: Program,
        have: Vec<(u16, u32, u32)>,
    ) -> QueryId {
        self.submit_native_camera_with_histogram(inputs, camera, program, have, None)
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
        self.start_query(
            inputs,
            program,
            OutputSpec {
                format: PixelFormat::Rg32f,
                ramp: None,
                histogram,
            },
            ResampleMode::Nearest,
            Target::Camera { camera, have },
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
                        && u.deps.iter().all(|d| {
                            self.blocks
                                .get(&d.block)
                                .is_none_or(|b| matches!(b.state, BlockState::Complete { .. }))
                        }))
                    .then_some(t.tile_id)
                })
            })
    }

    /// Live counters, retained through completion and reset at the next submission.
    pub fn native_stats(&self) -> &NativeStats {
        &self.native_stats
    }

    fn start_query(
        &mut self,
        inputs: Vec<InputBinding>,
        program: Program,
        output: OutputSpec,
        resample: ResampleMode,
        target: Target,
    ) -> QueryId {
        if let Some(prev) = self.query.as_ref().map(|q| q.id) {
            self.cancel(prev);
        }
        self.cleanup_orphaned_fetches();

        let id = QueryId(self.next_query_id);
        self.next_query_id += 1;

        // A complete residency hit needs neither TIFF metadata nor physical block bytes.
        let needs_sources = match &target {
            Target::Window { .. } | Target::Camera { .. } => true,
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
        let mut stats = QueryStats::default();
        stats.peak_arena_bytes = self.arena_used;

        self.native_stats = NativeStats::default();
        let failed = (inputs.len() < program.num_inputs as usize || inputs.len() > 256)
            .then_some(ExecError::InvalidInputs);
        self.query = Some(ActiveQuery {
            id,
            inputs,
            program,
            output,
            resample,
            target,
            largest_admitted_output: 0,
            plan: None,
            next_admit_idx: 0,
            admitted_units: BTreeSet::new(),
            underlay_units: 0,
            completed_units: BTreeSet::new(),
            ready_queue: VecDeque::new(),
            native_hist: None,
            hist_partials: BTreeMap::new(),
            stats,
            failed,
        });
        id
    }

    /// Cancel the currently active query (if any).
    pub fn cancel_active(&mut self) {
        if let Some(qid) = self.query.as_ref().map(|q| q.id) {
            self.cancel(qid);
        }
    }

    /// Cancel an active query, unpinning blocks and issuing `Action::Cancel` for in-flight fetches.
    /// Completed blocks remain warm in the engine-wide LRU cache.
    pub fn cancel(&mut self, qid: QueryId) {
        let Some(q) = self.query.as_mut() else {
            return;
        };
        if q.id != qid {
            return;
        }
        self.teardown_active_query();
    }

    /// Abort any in-flight fetches, drop incomplete `Decoding` blocks, reset abandoned metadata
    /// parsers, and clear stale pending fetches so the next query starts cleanly.
    fn cleanup_orphaned_fetches(&mut self) {
        let fetch_ids: Vec<FetchId> = self.fetches.keys().copied().collect();
        for fid in fetch_ids {
            if let Some(kind) = self.fetches.remove(&fid) {
                if let FetchKind::Metadata { source, .. } = kind {
                    // Drop partial parser so the next query re-probes cleanly from offset 0.
                    self.meta_parsers.remove(&source);
                }
                self.pending_actions.push_back(Action::Cancel { id: fid });
            }
        }
        // Drop ALL remaining Decoding blocks (no fetch can still be feeding them).
        let dead_decoding: Vec<BlockKey> = self
            .blocks
            .iter()
            .filter(|(_, cb)| {
                !self.cfg.retain_warm || matches!(cb.state, BlockState::Decoding { .. })
            })
            .map(|(&k, _)| k)
            .collect();
        for k in dead_decoding {
            if let Some(removed) = self.blocks.remove(&k) {
                self.arena_used = self
                    .arena_used
                    .saturating_sub(removed.state.allocated_bytes());
            }
        }
        self.meta_parsers.clear();
        self.pending_meta_sources.clear();
        self.pending_actions
            .retain(|a| !matches!(a, Action::Fetch { .. }));
    }

    /// Common teardown for `Failed` and `Cancel`: clears pins/uses, aborts fetches, drops incomplete blocks.
    fn teardown_active_query(&mut self) {
        for cb in self.blocks.values_mut() {
            cb.pins = 0;
            cb.remaining_uses = 0;
        }
        self.query = None;
        self.cleanup_orphaned_fetches();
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
        Ok(())
    }

    /// Push an arbitrary network chunk for an in-flight fetch.
    ///
    /// For coalesced multi-block fetches, bytes are demuxed directly into each overlapping
    /// block's `StreamBlockDecoder::push_bytes` and gap bytes are discarded in O(1).
    /// Blocks complete and advance row watermarks *mid-response* while later blocks are still in flight.
    pub fn ingest_bytes(&mut self, id: FetchId, chunk: &[u8]) -> Result<(), ExecError> {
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

        // Streaming demux for CoalescedBlocks.
        let (chunk_start, chunk_end, overlaps) = {
            let Some(FetchKind::CoalescedBlocks {
                cursor,
                blocks,
                finished,
                ..
            }) = self.fetches.get_mut(&id)
            else {
                return Ok(());
            };
            let chunk_start = *cursor;
            let chunk_end = chunk_start + (chunk.len() as u64);
            *cursor = chunk_end;

            let mut overlaps: Vec<(usize, BlockKey, usize, usize, bool)> = Vec::new();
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
                    if completes_now {
                        finished[idx] = true;
                    }
                    overlaps.push((idx, blk.key, s, e, completes_now));
                }
            }
            (chunk_start, chunk_end, overlaps)
        };
        let _ = (chunk_start, chunk_end);

        if let Some(q) = self.query.as_mut() {
            q.stats.bytes_ingested_blocks += chunk.len() as u64;
        }

        let mut advanced_keys = Vec::new();
        for (_, key, s, e, completes_now) in overlaps {
            let mut wm_advanced = false;
            if let Some(cb) = self.blocks.get_mut(&key) {
                cb.bytes_seen += (e - s) as u64;
                self.tick += 1;
                cb.last_ingest = self.tick;
                let prev_wm = cb.state.watermark();
                if let BlockState::Decoding { decoder, .. } = &mut cb.state {
                    let decoded = decoder.push_bytes(&chunk[s..e]).and_then(|wm| {
                        if completes_now {
                            decoder.finish()
                        } else {
                            Ok(wm)
                        }
                    });
                    let new_wm = match decoded {
                        Ok(wm) => wm,
                        Err(err) => {
                            if let Some(q) = self.query.as_mut() {
                                q.failed = Some(ExecError::FetchFailed(id, err.to_string()));
                            }
                            return Err(ExecError::Format(err));
                        }
                    };
                    if new_wm > prev_wm {
                        wm_advanced = true;
                    }
                }
                if completes_now && matches!(cb.state, BlockState::Decoding { .. }) {
                    let cur_spec = cb.state.spec();
                    if let BlockState::Decoding {
                        decoder,
                        allocated_bytes,
                    } = std::mem::replace(
                        &mut cb.state,
                        BlockState::Complete {
                            spec: cur_spec,
                            buf: Vec::new(),
                            allocated_bytes: 0,
                        },
                    ) {
                        let spec = decoder.spec();
                        let buf = decoder.into_buffer();
                        cb.state = BlockState::Complete {
                            spec,
                            buf,
                            allocated_bytes,
                        };
                    }
                }
            }
            if wm_advanced || completes_now {
                advanced_keys.push(key);
            }
        }

        for key in advanced_keys {
            self.notify_watermark_advanced(key);
        }
        Ok(())
    }

    /// Signal completion (or failure) of an in-flight fetch.
    pub fn fetch_end(&mut self, id: FetchId, result: Result<(), String>) {
        let Some(kind) = self.fetches.remove(&id) else {
            return;
        };
        if let Err(msg) = result {
            if let Some(q) = self.query.as_mut() {
                q.failed = Some(ExecError::FetchFailed(id, msg));
            }
            return;
        }
        match kind {
            FetchKind::Metadata { source, offset, buf } => {
                if let Some(parser) = self.meta_parsers.get_mut(&source) {
                    parser.push_chunk(offset, buf);
                    self.pending_meta_sources.insert(source);
                }
            }
            FetchKind::CoalescedBlocks {
                start,
                cursor,
                expected_end,
                blocks,
                finished,
                ..
            } => {
                if cursor < expected_end {
                    if let Some(q) = self.query.as_mut() {
                        q.failed = Some(ExecError::RangeContract(
                            id,
                            format!(
                                "truncated 206 body: got {}/{} bytes",
                                cursor - start,
                                expected_end - start
                            ),
                        ));
                    }
                    return;
                }
                for (blk, was_fin) in blocks.into_iter().zip(finished) {
                    if was_fin {
                        continue;
                    }
                    let res = if let Some(cb) = self.blocks.get_mut(&blk.key) {
                        if let BlockState::Decoding { decoder, .. } = &mut cb.state {
                            decoder.finish().map(|_| ())
                        } else {
                            Ok(())
                        }
                    } else {
                        Ok(())
                    };
                    if let Err(e) = res {
                        if let Some(q) = self.query.as_mut() {
                            q.failed = Some(ExecError::Format(e));
                        }
                        return;
                    }
                    self.notify_watermark_advanced(blk.key);
                }
            }
        }
    }

    /// Release an emitted fragment buffer after the host has uploaded/consumed it.
    pub fn release(&mut self, token: FragToken) {
        if let Some(bytes) = self.unreleased_frags.remove(&token) {
            self.arena_used = self.arena_used.saturating_sub(bytes);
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
            self.arena_used = self.arena_used.saturating_sub(cap);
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
            self.arena_used = self.arena_used.saturating_sub(cap);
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
                self.arena_used = self.arena_used.saturating_sub(cap);
            } else if let Some(buf) = self.frag_buf_pool.pop() {
                let cap = buf.capacity();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena_used = self.arena_used.saturating_sub(cap);
            } else {
                break;
            }
        }
    }

    /// Advance the sans-IO state machine by up to `budget` deterministic work units.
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

        // Phase 1: Sans-IO sparse metadata discovery.
        if !self.pending_meta_sources.is_empty() {
            let sources: Vec<SourceId> = self.pending_meta_sources.iter().copied().collect();
            for source in sources {
                if self.sources.contains_key(&source) {
                    self.pending_meta_sources.remove(&source);
                    continue;
                }
                let Some(parser) = self.meta_parsers.get_mut(&source) else {
                    continue;
                };
                match parser.poll_parse(self.cfg.header_probe_bytes) {
                    Ok(SparseParseResult::Complete(index)) => {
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
                            let fid = self.alloc_fetch_id();
                            self.fetches.insert(
                                fid,
                                FetchKind::Metadata {
                                    source,
                                    offset: start,
                                    buf: Vec::with_capacity(len as usize),
                                },
                            );
                            self.pending_actions.push_back(Action::Fetch {
                                id: fid,
                                source,
                                offset: start,
                                len,
                            });
                        }
                        if let Some(act) = self.pending_actions.pop_front() {
                            return act;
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

        if self
            .fetches
            .values()
            .any(|f| matches!(f, FetchKind::Metadata { .. }))
        {
            return Action::Idle;
        }

        // Phase 2: Build static bipartite Plan (aligned or reprojected).
        let need_plan = self.query.as_ref().is_some_and(|q| q.plan.is_none());
        if need_plan {
            let q = self.query.as_mut().unwrap();
            let mut manifest = None;
            let plan_res = match &q.target {
                Target::Camera { camera, have } => rg_plan::plan_native_view_with_budget(
                    &self.sources,
                    &q.inputs,
                    *camera,
                    self.native_gpu_bytes,
                )
                .and_then(|mut view| {
                    self.native_stats.tiles_visible = view.tiles.len() as u64;
                    self.native_stats.mesh_verts =
                        view.tiles.iter().map(|t| t.vertices.len() as u64).sum();
                    self.native_stats.mesh_tris = view
                        .tiles
                        .iter()
                        .map(|t| (t.indices.len() / 3) as u64)
                        .sum();
                    self.native_stats.max_err_micro_px = view.max_err_micro_px.into();
                    let tiles = view.tiles.iter().map(|m| m.tile).collect::<Vec<_>>();
                    if let Some(bins) = q.output.histogram {
                        let masks = view.clip_masks(*camera, &self.sources[&q.inputs[0].source])?;
                        let layer = masks.iter().any(|m| matches!(m, ClipMask::Full)).then(|| {
                            self.histogram_cache.select(
                                &q.inputs, &q.program, bins, self.cfg.streaming_band_rows,
                            )
                        });
                        q.native_hist = Some(NativeHistogram::new(
                            masks, &tiles, &mut self.histogram_cache, layer,
                        ));
                    }
                    self.native_stats.proj_points = view.proj_points;
                    let resident: BTreeSet<_> = have.iter().copied().collect();
                    let plan = Plan::build_selected_native_rows(
                        &self.sources,
                        &q.inputs,
                        &tiles,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        self.cfg.arena_bytes,
                        |t| {
                            if !resident.contains(&(t.primary_ifd, t.tx, t.ty)) {
                                NativeTileMode::Display
                            } else if q.native_hist.as_ref().is_some_and(|h| {
                                !matches!(h.masks[t.tile_id as usize], ClipMask::Empty)
                            }) {
                                NativeTileMode::HistogramOnly
                            } else {
                                NativeTileMode::Skip
                            }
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
                    manifest = Some((view.resolved_ifd, view.pack()));
                    Ok(plan)
                }),
                Target::Native {
                    tiles,
                    have,
                    band_rows,
                } => {
                    self.native_stats.tiles_visible = tiles.len() as u64;
                    Plan::build_native_rows(
                        &self.sources,
                        &q.inputs,
                        tiles,
                        have,
                        *band_rows,
                        q.output.format,
                        self.cfg.arena_bytes,
                    )
                }
                Target::Window {
                    reproj: Some(target),
                    ..
                } => Plan::build_reprojected_with_format(
                    &self.sources,
                    &q.inputs,
                    target,
                    q.output.format,
                    self.cfg.arena_bytes,
                ),
                Target::Window {
                    window,
                    reproj: None,
                } => Plan::build_with_format(
                    &self.sources,
                    &q.inputs,
                    *window,
                    self.cfg.streaming_band_rows,
                    q.output.format,
                    self.cfg.arena_bytes,
                ),
            };
            match plan_res {
                Ok(plan) => {
                    self.native_stats.tiles_scheduled = plan
                        .units
                        .iter()
                        .filter(|u| u.native_tile.is_some() && u.output_rect.y0 == 0)
                        .count() as u64;
                    let sim = plan.simulate_min(self.cfg.arena_bytes);
                    q.stats.total_planned_block_bytes = sim.total_compressed_bytes;
                    q.stats.min_sim = Some(sim);
                    q.stats.resolved_ifd = plan
                        .reproj_meta
                        .as_ref()
                        .and_then(|m| m.resolved_ifds.first().copied())
                        .unwrap_or_else(|| q.inputs.first().map_or(0, |i| i.ifd));
                    for (key, pb) in &plan.blocks {
                        if let Some(cb) = self.blocks.get_mut(key) {
                            cb.remaining_uses = pb.total_uses;
                        }
                    }
                    q.plan = Some(plan);
                    if let Some((ifd, blob)) = manifest {
                        q.stats.resolved_ifd = ifd;
                        return Action::NativeView(blob);
                    }
                }
                Err(e) => {
                    let qid = q.id;
                    self.teardown_active_query();
                    return Action::Failed {
                        query: qid,
                        err: ExecError::Plan(e),
                    };
                }
            }
        }

        let mut remaining = budget.0;
        loop {
            // Phase 3: Atomic consumer-side admission + streaming range coalescing.
            if let Err(err) = self.admit_units() {
                let query = self.query.as_ref().unwrap().id;
                self.teardown_active_query();
                return Action::Failed { query, err };
            }
            if let Some(act) = self.pending_actions.pop_front() {
                return act;
            }

            // Phase 4: Execute next ready unit.
            if remaining == 0 {
                let has_ready = self
                    .query
                    .as_ref()
                    .is_some_and(|q| !q.ready_queue.is_empty());
                if has_ready {
                    return Action::Yield;
                }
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

        // Phase 5: Completion and deterministic histogram reduction.
        let is_done = self.query.as_ref().is_some_and(|q| {
            q.plan
                .as_ref()
                .is_some_and(|p| q.completed_units.len() == p.units.len())
        });
        if is_done && self.fetches.is_empty() {
            let mut q = self.query.take().unwrap();
            q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
            if let Some((hmin, hmax, hbins)) = q.output.histogram {
                let mut merged = Histogram::new(hmin, hmax, hbins);
                if let Some(native) = q.native_hist {
                    native.finish(&mut self.histogram_cache, &mut merged);
                } else {
                    for partial in q.hist_partials.values() {
                        merged.merge(partial);
                    }
                }
                q.stats.histogram = Some(merged);
            }
            // Reset per-query pins/uses on warm survivors and reconcile any still-open fetches.
            for cb in self.blocks.values_mut() {
                cb.pins = 0;
                cb.remaining_uses = 0;
            }
            self.cleanup_orphaned_fetches();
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

    fn admit_units(&mut self) -> Result<(), ExecError> {
        let mut to_fetch: Vec<CoalescedBlock> = Vec::new();
        let max_new_fetches = self
            .cfg
            .max_inflight_fetches
            .saturating_sub(self.fetches.len());

        // Admit units atomically while arena has room, collecting newly needed blocks for coalescing.
        let max_blocks_this_wave = max_new_fetches * 8;
        loop {
            let (unit_id, order_idx, missing_blocks, frag_bytes, all_deps) = {
                let Some(q) = self.query.as_ref() else {
                    break;
                };
                let Some(plan) = q.plan.as_ref() else {
                    break;
                };
                // Finish coarse coverage before fine ranges compete for bandwidth.
                if q.next_admit_idx == q.underlay_units
                    && q.completed_units.len() < q.underlay_units
                {
                    break;
                }
                if q.next_admit_idx >= plan.units.len() {
                    break;
                }
                let unit = &plan.units[q.next_admit_idx];
                let all_deps = unit.block_keys();
                let missing = all_deps
                    .iter()
                    .filter(|key| !self.blocks.contains_key(key))
                    .copied()
                    .collect::<Vec<_>>();
                let frag_bytes = unit.output_bytes(q.output.format);
                (unit.id, unit.order_idx, missing, frag_bytes, all_deps)
            };

            if !missing_blocks.is_empty() && to_fetch.len() >= max_blocks_this_wave {
                break;
            }
            let needed_block_bytes: usize = {
                let plan = self.query.as_ref().unwrap().plan.as_ref().unwrap();
                missing_blocks
                    .iter()
                    .map(|k| plan.blocks[k].spec.total_decoded_bytes())
                    .sum()
            };
            // Execution is serial: reserving every future strip here would starve unrelated
            // tiles of fetch capacity. Allow one output alongside all pinned physical blocks.
            let headroom = frag_bytes.max(self.query.as_ref().unwrap().largest_admitted_output);
            let total_needed = needed_block_bytes.saturating_add(headroom);

            // Protect this unit's already-resident deps so eviction never drops a block we assume is present!
            if total_needed > self.cfg.arena_bytes.saturating_sub(self.arena_used) {
                if !self.evict_for(total_needed, order_idx, &all_deps) {
                    break;
                }
            }

            for key in missing_blocks {
                let (pb_offset, pb_len, pb_spec, remaining_from_here) = {
                    let plan = self.query.as_ref().unwrap().plan.as_ref().unwrap();
                    let pb = &plan.blocks[&key];
                    let pos = pb.use_positions.partition_point(|&idx| idx < order_idx);
                    let rem = (pb.use_positions.len() - pos) as u32;
                    (pb.offset, pb.compressed_len, pb.spec, rem)
                };
                let alloc_bytes = pb_spec.total_decoded_bytes();
                let buf = self.take_block_buf(alloc_bytes);
                let decoder = StreamBlockDecoder::with_buffer(pb_spec, buf)?;
                self.tick += 1;
                self.blocks.insert(
                    key,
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
                to_fetch.push(CoalescedBlock {
                    key,
                    offset: pb_offset,
                    len: pb_len,
                });
                if let Some(q) = self.query.as_mut() {
                    q.stats.blocks_fetched += 1;
                    q.stats.peak_arena_bytes =
                        q.stats.peak_arena_bytes.max(self.arena_used);
                }
            }

            for key in all_deps {
                if let Some(cb) = self.blocks.get_mut(&key) {
                    cb.pins += 1;
                    self.tick += 1;
                    cb.last_touch = self.tick;
                }
            }

            let is_ready_now = {
                let q = self.query.as_mut().unwrap();
                q.largest_admitted_output = q.largest_admitted_output.max(frag_bytes);
                q.next_admit_idx += 1;
                q.admitted_units.insert(unit_id);
                let plan = q.plan.as_ref().unwrap();
                let unit = &plan.units[unit_id.0 as usize];
                unit.deps.iter().all(|dep| {
                    self.blocks
                        .get(&dep.block)
                        .is_some_and(|cb| cb.state.watermark() >= dep.row_end)
                })
            };

            if is_ready_now {
                if let Some(q) = self.query.as_mut() {
                    q.ready_queue.push_back(unit_id);
                }
            }
        }

        // Coalesce newly admitted blocks per source into merged streaming HTTP ranges!
        if !to_fetch.is_empty() {
            let mut spans = coalesce_block_ranges(
                to_fetch,
                self.cfg.coalesce_max_gap_bytes,
                self.cfg.coalesce_max_span_bytes,
            );
            if let Some(q) = self
                .query
                .as_ref()
                .filter(|q| matches!(q.target, Target::Camera { .. }))
            {
                let blocks = &q.plan.as_ref().unwrap().blocks;
                spans.sort_by_key(|s| {
                    s.blocks
                        .iter()
                        .map(|b| blocks[&b.key].use_positions[0])
                        .min()
                });
            }
            for span in spans {
                let fid = self.alloc_fetch_id();
                let len = span.end - span.start;
                let n = span.blocks.len();
                self.fetches.insert(
                    fid,
                    FetchKind::CoalescedBlocks {
                        source: span.source,
                        start: span.start,
                        cursor: span.start,
                        expected_end: span.end,
                        blocks: span.blocks,
                        finished: vec![false; n],
                    },
                );
                self.pending_actions.push_back(Action::Fetch {
                    id: fid,
                    source: span.source,
                    offset: span.start,
                    len,
                });
                if let Some(q) = self.query.as_mut() {
                    q.stats.http_block_fetches += 1;
                }
            }
        }
        Ok(())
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
                    .min_by_key(|(_, cb)| cb.last_touch)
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
                            plan.map_or(usize::MAX, |p| p.next_use_after(**k, current_order_idx))
                        })
                        .map(|(k, _)| *k)
                }
            };
            let Some(v) = victim else {
                return false;
            };
            if let Some(removed) = self.blocks.remove(&v) {
                self.arena_used = self.arena_used.saturating_sub(removed.state.allocated_bytes());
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
        let Some(waiting) = plan.block_to_units.get(&key) else {
            return;
        };
        for &uid in waiting {
            if !q.admitted_units.contains(&uid)
                || q.completed_units.contains(&uid)
                || q.ready_queue.contains(&uid)
            {
                continue;
            }
            let unit = &plan.units[uid.0 as usize];
            let all_ready = unit.deps.iter().all(|dep| {
                self.blocks
                    .get(&dep.block)
                    .is_some_and(|cb| cb.state.watermark() >= dep.row_end)
            });
            if all_ready {
                if matches!(q.target, Target::Camera { .. }) {
                    // Several tiles may become ready in one coalesced ingest. Their unit IDs
                    // follow the manifest's center-out order, independent of TIFF byte offsets.
                    let pos = q.ready_queue.partition_point(|queued| *queued < uid);
                    q.ready_queue.insert(pos, uid);
                } else {
                    q.ready_queue.push_back(uid);
                }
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
        let (qid, out_rect, format, deps_keys, unit_hist) = {
            let q = self.query.as_ref()?;
            let plan = q.plan.as_ref()?;
            let unit = &plan.units[unit_id.0 as usize];
            let w = unit.output_rect.width() as usize;
            let h = unit.output_rect.height() as usize;
            let bpp = q.output.format.bytes_per_pixel();

            let ramp = q
                .output
                .ramp
                .unwrap_or_else(|| ColorRamp::grayscale(0.0, 1.0));
            let clip =
                tile.and_then(|t| q.native_hist.as_ref().map(|h| &h.masks[t.tile_id as usize]));
            let mut unit_hist = q
                .output
                .histogram
                .filter(|_| !matches!(clip, Some(ClipMask::Empty)))
                .map(|(lo, hi, bins)| Histogram::new(lo, hi, bins));

            if let Some(ref warps) = unit.warps {
                // Reprojected path: assemble halo-padded SourceWindow per input, compute
                // on-the-fly adaptive (u, v) coordinates into reusable patch scratch (zero
                // viewport-sized warp arrays!), resample rows, and feed into the 256-lane SIMD VM.
                let meta = plan.reproj_meta.as_ref().expect("reprojected plan must have reproj_meta");
                let mut windows: Vec<SourceWindow> = Vec::with_capacity(warps.len());
                for warp in warps {
                    let sw = warp.src_rect.width() as usize;
                    let sh = warp.src_rect.height() as usize;
                    let mut win = SourceWindow::new(
                        warp.src_rect.x0 as i32,
                        warp.src_rect.y0 as i32,
                        sw,
                        sh,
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

                let ux0 = unit.output_rect.x0;
                let uy0 = unit.output_rect.y0;
                for (i, warp) in warps.iter().enumerate() {
                    let u_slice = &mut self.warp_u_scratch[i * patch_px..(i + 1) * patch_px];
                    let v_slice = &mut self.warp_v_scratch[i * patch_px..(i + 1) * patch_px];
                    u_slice.fill(f32::NAN);
                    v_slice.fill(f32::NAN);
                    if warp.src_rect.is_empty() {
                        continue;
                    }
                    let binding = &q.inputs[warp.input_idx as usize];
                    let ifd = &self.sources[&binding.source].ifds[warp.ifd as usize];
                    let src_crs = &meta.src_crs_models[warp.input_idx as usize];
                    let grid_cfg = AdaptiveGridConfig {
                        grid_w: w,
                        grid_h: h,
                        halo: 0,
                        out_w: w,
                        out_h: h,
                        src_w: ifd.width as f32,
                        src_h: ifd.height as f32,
                        check_subcell: false,
                        jump_guard: true,
                    };
                    let points = std::cell::Cell::new(0u64);
                    self.native_stats.warp_calls += 1;
                    self.native_stats.warp_px += patch_px as u64;
                    let _ = fill_adaptive_grid(
                        &grid_cfg,
                        |lx, ly| {
                            points.set(points.get() + 1);
                            let dx = (ux0 as f64) + (lx as f64) + 0.5;
                            let dy = (uy0 as f64) + (ly as f64) + 0.5;
                            let (cx, cy) = meta.dst_pixel_to_crs.forward(dx, dy);
                            let Some((sx_crs, sy_crs)) =
                                meta.dst_crs.transform_point(src_crs, cx, cy)
                            else {
                                return (f32::NAN, f32::NAN);
                            };
                            let (su, sv) = ifd.crs_to_pixel.forward(sx_crs, sy_crs);
                            (su as f32, sv as f32)
                        },
                        |_, _, _, _| false,
                        u_slice,
                        v_slice,
                    );
                    self.native_stats.proj_points += points.get();
                }

                let mut resampled_f: Vec<Vec<f32>> = vec![vec![0.0; w]; warps.len()];
                let mut resampled_m: Vec<Vec<u8>> = vec![vec![0; w]; warps.len()];

                let mut strip_hist = unit_hist.as_mut().map(rg_kernel::HistogramStrip::new);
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

                    let mut x = 0usize;
                    let row_out_base = local_y * w * bpp;
                    while x < w {
                        let chunk_len = (w - x).min(LANES);
                        let out_reg = self.frame.eval_chunk(&q.program, &row_views, x, chunk_len);
                        if let Some(hist) = &mut strip_hist {
                            hist.accumulate_non_camera(&self.frame, out_reg, 0, chunk_len);
                        }
                        let dst_slice =
                            &mut out[row_out_base + x * bpp..row_out_base + (x + chunk_len) * bpp];
                        match q.output.format {
                            PixelFormat::Rgba8 => {
                                self.frame.pack_rgba8(out_reg, chunk_len, &ramp, dst_slice);
                            }
                            PixelFormat::Rg32f => {
                                self.frame.pack_rg32f(out_reg, chunk_len, dst_slice)
                            }
                            PixelFormat::F32 => {
                                self.frame.pack_f32(out_reg, chunk_len, dst_slice);
                            }
                        }
                        x += chunk_len;
                    }
                }
            } else {
                let mut strip_hist = unit_hist.as_mut().map(rg_kernel::HistogramStrip::new);
                let mut row_views = vec![RowView::Invalid; q.inputs.len()];
                for local_y in 0..h {
                    let full = [0..w as u32];
                    let mut spans = match clip {
                        Some(ClipMask::Rows(rows)) => {
                            rows.row(unit.output_rect.y0 as usize + local_y)
                        }
                        Some(ClipMask::Empty) => &[],
                        _ => &full[..],
                    };
                    if histogram_only && spans.is_empty() {
                        continue;
                    }
                    for dep in &unit.deps {
                        let cb = &self.blocks[&dep.block];
                        let spec = cb.state.spec();
                        let bytes = cb.state.row_bytes(dep.row_start + (local_y as u32));
                        row_views[dep.input_idx as usize] = RowView::Raw {
                            bytes,
                            sample_type: spec.sample_type,
                            byte_order: spec.byte_order,
                            samples_per_pixel: spec.samples_per_pixel,
                            band_offset: dep.band_offset,
                            nodata: spec.nodata,
                        };
                    }

                    let mut x = 0usize;
                    let row_out_base = local_y * w * bpp;
                    while x < w {
                        let chunk_len = (w - x).min(LANES);
                        let end = x + chunk_len;
                        while spans.first().is_some_and(|s| s.end as usize <= x) {
                            spans = &spans[1..];
                        }
                        if histogram_only && spans.first().is_none_or(|s| s.start as usize >= end) {
                            x = end;
                            continue;
                        }
                        let tile_x0 =
                            unit.deps.first().map_or(0, |dep| dep.tile_x_off as usize) + x;
                        let out_reg = self
                            .frame
                            .eval_chunk(&q.program, &row_views, tile_x0, chunk_len);
                        if let Some(hist) = &mut strip_hist {
                            if clip.is_none() {
                                hist.accumulate_non_camera(&self.frame, out_reg, 0, chunk_len);
                            } else {
                                let ranges = spans.iter()
                                    .take_while(|s| (s.start as usize) < end)
                                    .map(|s| (s.start as usize).saturating_sub(x)..(s.end as usize).min(end) - x);
                                if !histogram_only && q.output.format == PixelFormat::Rg32f {
                                    hist.pack_rg32f(
                                        &self.frame,
                                        out_reg,
                                        chunk_len,
                                        ranges,
                                        &mut out[row_out_base + x * 8..row_out_base + end * 8],
                                    );
                                    x = end;
                                    continue;
                                }
                                for span in ranges {
                                    hist.accumulate(&self.frame, out_reg, span.start, span.end);
                                }
                            }
                        }
                        if histogram_only {
                            x = end;
                            continue;
                        }
                        let dst_slice =
                            &mut out[row_out_base + x * bpp..row_out_base + (x + chunk_len) * bpp];
                        match q.output.format {
                            PixelFormat::Rgba8 => {
                                self.frame.pack_rgba8(out_reg, chunk_len, &ramp, dst_slice);
                            }
                            PixelFormat::Rg32f => {
                                self.frame.pack_rg32f(out_reg, chunk_len, dst_slice)
                            }
                            PixelFormat::F32 => {
                                self.frame.pack_f32(out_reg, chunk_len, dst_slice);
                            }
                        }
                        x += chunk_len;
                    }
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
            )
        };

        // Unpin & decrement exact liveness. Completed blocks stay warm in the engine-wide LRU
        // cache when `cfg.retain_warm == true` (evicted only under arena pressure by `evict_for`).
        for key in deps_keys {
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
                    self.arena_used = self.arena_used.saturating_sub(removed.state.allocated_bytes());
                }
            }
        }

        if let Some(q) = self.query.as_mut() {
            q.admitted_units.remove(&unit_id);
            if q.admitted_units.is_empty() {
                q.largest_admitted_output = 0;
            }
            q.completed_units.insert(unit_id);
            q.stats.units_emitted += u32::from(!histogram_only);
            q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
            if let Some(h) = unit_hist {
                if let (Some(native), Some(t)) = (&mut q.native_hist, tile) {
                    native.add_strip(t, out_rect.y0, out_rect.y1, h);
                } else {
                    q.hist_partials.insert(unit_id, h);
                }
            }
            if !histogram_only && q.stats.first_emit_at_block_bytes.is_none() {
                q.stats.first_emit_at_block_bytes = Some(q.stats.bytes_ingested_blocks);
            }
        }

        if histogram_only {
            *remaining = remaining.saturating_sub(out_rect.area());
            return Some(Action::Yield);
        }
        let token = self.alloc_frag_token();
        self.unreleased_frags.insert(token, out_size);
        if let (Some(tile), Some(data)) = (tile, strip) {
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
