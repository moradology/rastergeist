//! Typed commands in, typed events out.

use rg_core::{BlockKey, FetchId, FragToken, QueryId, SourceId};
use rg_format::CogIndex;

/// What a run table entry is. A probe loads TIFF headers only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunKind {
    Render,
    Probe,
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    Analysis,
}

/// The single terminal outcome of a run.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Done,
    Failed {
        error: String,
        code: i32,
    },
    /// Replaced by a later submit (`by`), or by `Cmd::SupersedeActive` (`None`).
    Superseded {
        by: Option<QueryId>,
    },
    Cancelled,
}

/// Exactly one of these exists for every submitted [`QueryId`]. `Superseded` and
/// `Cancelled` arrive as [`Event::Terminal`]; `Done` and `Failed` arrive from
/// [`crate::Session::poll`] as `PollRecord`s (see [`crate::PollRecord::terminal`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Terminal {
    pub query: QueryId,
    pub kind: RunKind,
    pub outcome: Outcome,
}

/// Exact `value @ cursor` readout (`values` is the 10-word `rg_inspect_3857` layout).
#[derive(Debug, Clone, PartialEq)]
pub struct Inspection {
    pub values: [f64; 10],
    /// Painter index of the mosaic scene behind the hit (0 for a single layer).
    pub scene: u32,
    /// `true` for an RGB hit (legacy return code 2), `false` for scalar (1).
    pub rgb: bool,
}

/// Per-query settings carried by [`Cmd::SubmitWith`]. Nothing persists on the session.
#[derive(Debug, Clone, PartialEq)]
pub struct SubmitOptions {
    pub mosaic_strategy: rg_exec::MosaicStrategy,
    /// Viewport analytics `(min, max, num_bins)` for native camera / mosaic queries;
    /// `None` or `num_bins == 0` disables them.
    pub native_histogram: Option<(f32, f32, u32)>,
    /// A 1024-byte RGBA8 LUT for viewport queries: `ramp = 6` indexes it by the raw value,
    /// `ramp = 7` stretches it over `[vmin, vmax]`. Other lengths are ignored, and `ramp = 7`
    /// is rejected without a palette.
    pub custom_palette: Option<Vec<u8>>,
    /// Select the nearest paged mip. For mosaics, hidden tiles need not be
    /// kept as bilinear gutter donors when the host samples nearest.
    pub nearest_filter: bool,
    /// Per-scene scalar expressions, or consecutive R/G/B triplets for RGB mosaics.
    pub scene_values: Vec<Vec<u8>>,
    pub scene_keys: Vec<Vec<u8>>,
    /// Optional actual drawable camera for perspective-correct page planning.
    pub projection: Option<rg_plan::GroundProjection>,
    /// The host keeps a CPU mirror of its complete R32UI native textures and answers
    /// [`crate::PollTag::ResidentAnalytics`] with [`Cmd::SupplyResidentAnalytics`], so
    /// viewport analytics of resident tiles never decode them again.
    pub resident_analytics: bool,
    /// True when every LUT entry has `alpha == 255` (default true). Disables
    /// opacity-witness fetch skipping when false so transparent palette classes
    /// still reveal lower mosaic scenes.
    pub lut_opaque: bool,
}

impl Default for SubmitOptions {
    fn default() -> Self {
        Self {
            mosaic_strategy: Default::default(),
            native_histogram: None,
            custom_palette: None,
            scene_values: vec![],
            scene_keys: vec![],
            nearest_filter: false,
            projection: None,
            resident_analytics: false,
            lut_opaque: true,
        }
    }
}

/// Data answered by a read-only or registry [`Cmd`].
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    Source(SourceId),
    Origin(u32),
    Url(Option<String>),
    Limits(crate::Limits),
    SourceBounds(Option<[f64; 6]>),
    /// Live counters of the latest submitted query; `None` for any other `QueryId`.
    NativeStats(Option<[u64; 13]>),
    /// Fixed counters and forecast, followed by (origin id, horizon ms) pairs.
    PrefetchStats(Vec<f64>),
    /// `[early_stop_blocks, rows_saved, rows_decoded, fetches_cancelled, bytes_cancelled,
    /// partial_refetches]` of a completed run, or `None` before `Done`.
    EarlyStop(Option<[u64; 6]>),
    /// `[first_emit_ms, coarse_coverage_ms, complete_ms]` of a completed run; a milestone
    /// that never happened (or whose clock was never set) is NaN. `None` before `Done`.
    Timeline(Option<[f64; 3]>),
    Arena {
        used: u64,
        peak: u64,
    },
    /// Empty for any query but the latest submitted one.
    CompletedNativeTiles(Vec<u32>),
    /// `[resident_tiles_skipped, resident_hidden_tiles, filter_refresh, retained_rows]` of
    /// the current (or last) native view: display tiles satisfied by exact resident keys or
    /// hidden under valid resident pixels of higher scenes, the hidden subset, whether a
    /// bilinear restyle needs a new plan for omitted gutter donors (0/1), and partial rows
    /// the host retained instead of streaming them again.
    ResidentStats(Option<[u64; 4]>),
    /// Whether [`Cmd::ManifestFailed`] matched the latest manifest's rollback snapshot
    /// (`false`: a tile-mutating host event or newer view had already retired it, so the
    /// host should fall back to [`Cmd::ClearNativeResidency`]).
    ManifestAck(bool),
    /// The residency ledger's side of the page pool, for telemetry and for
    /// host-side parity checks: `[gpu_bytes, pool_bytes, page_table_bytes,
    /// resident, mapped, complete, truncated, streaming, overflows]`.
    /// `gpu_bytes` is every byte the ledger believes the host holds (fixed
    /// bytes, per-tile textures and meshes, pool, page table, scene mesh): it
    /// equals the host's GL ledger whenever the two agree.
    PagePoolStats([u64; 9]),
    SketchSummary(Option<[f64; 10]>),
    SketchRebin(Option<Vec<u32>>),
    RampLut(Option<Box<[u8; 1024]>>),
    ForegroundBytes(u64),
    ReadCredit(u32),
}

/// Result of applying a [`Cmd`].
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    PackInstalled {
        entries: Vec<rg_exec::InstallStatus>,
    },
    ProvisionalStretch {
        query: QueryId,
        p02: f32,
        p98: f32,
        approx: &'static str,
    },
    /// A submit was accepted and now owns `query` in the run table.
    Submitted {
        query: QueryId,
        kind: RunKind,
    },
    /// A run ended without a poll (superseded or cancelled).
    Terminal(Terminal),
    /// The command was refused (validation, IR compile, range contract, ...). Nothing was
    /// submitted and no run table entry was created or disturbed.
    Rejected {
        error: String,
    },
    /// Answer to a registry or read-only command.
    Reply(Reply),
    /// Answer to [`Cmd::Inspect`]; `None` when outside the footprint or not resident.
    Inspected(Option<Inspection>),
    InspectedSeries(Vec<rg_exec::SeriesSample>),
}

/// A render or probe submission. Wire-level validation lives in the session so a shim
/// only marshals bytes.
#[derive(Debug, Clone)]
pub enum Submit {
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    Analysis {
        bindings: Vec<(u32, u32)>,
        ir: Vec<u8>,
        grid: rg_exec::analysis::AnalysisGrid,
        operation: rg_exec::analysis::AnalysisOp,
    },
    /// Single-band streaming window query (`b0` through a ramp).
    SingleBand {
        source: u32,
        ifd: u32,
        band: u32,
        window: [u32; 4],
        vmin: f32,
        vmax: f32,
        ramp: u32,
    },
    /// Arbitrary compiled-IR window query. `sources == None` binds `0..num_inputs`.
    Ir {
        sources: Option<Vec<u32>>,
        num_inputs: u32,
        ifd: u32,
        window: [u32; 4],
        vmin: f32,
        vmax: f32,
        ramp: u32,
        ir: Vec<u8>,
    },
    /// `(b1 - b0) / (b1 + b0)` over two separate sources.
    Ndvi {
        src_a: u32,
        src_b: u32,
        ifd: u32,
        window: [u32; 4],
        vmin: f32,
        vmax: f32,
        ramp: u32,
    },
    /// Reprojected `EPSG:3857` viewport. `bands == None` selects band 0 of each source.
    Viewport {
        sources: Vec<u32>,
        bands: Option<Vec<u32>>,
        bounds: [f64; 4],
        width: u32,
        height: u32,
        resample: u32,
        vmin: f32,
        vmax: f32,
        ramp: u32,
        ir: Vec<u8>,
    },
    /// Web Mercator XYZ/TMS tile.
    XyzTile {
        sources: Vec<u32>,
        z: u32,
        x: u32,
        y: u32,
        tms_flip: bool,
        tile_size: u32,
        resample: u32,
        vmin: f32,
        vmax: f32,
        ramp: u32,
        ir: Vec<u8>,
    },
    /// 3-channel RGB reprojected viewport. `bindings` are `(source, band)` pairs.
    ViewportRgb {
        bindings: Vec<(u32, u32)>,
        bounds: [f64; 4],
        width: u32,
        height: u32,
        resample: u32,
        ir: [Vec<u8>; 3],
        vmin: f32,
        vmax: f32,
        gamma: f32,
    },
    /// Native-tile camera. Resident tiles come from the engine's residency ledger.
    NativeCamera {
        bindings: Vec<(u32, u32)>,
        bounds: [f64; 4],
        width: u32,
        height: u32,
        ir: Vec<u8>,
    },
    /// RGB native-tile camera.
    NativeCameraRgb {
        bindings: Vec<(u32, u32)>,
        bounds: [f64; 4],
        width: u32,
        height: u32,
        ir: [Vec<u8>; 3],
        vmin: f32,
        vmax: f32,
        gamma: f32,
    },
    /// PixelGrid2D native-tile camera (canonical Y-down pixel-edge bounds `[left, top, right, bottom]`).
    #[cfg(feature = "pixel-grid")]
    PixelCamera {
        bindings: Vec<(u32, u32)>,
        bounds: [f64; 4],
        width: u32,
        height: u32,
        ir: Vec<u8>,
    },
    /// Native mosaic over painter-ordered scenes. `counts == None` is one binding per
    /// scene. `envelopes` are per-scene Mercator bounds (all-NaN means unknown).
    NativeMosaic {
        bindings: Vec<(u32, u32)>,
        counts: Option<Vec<u32>>,
        n_scenes: u32,
        envelopes: Option<Vec<[f64; 4]>>,
        bounds: [f64; 4],
        width: u32,
        height: u32,
        ir: Vec<u8>,
    },
    NativeMosaicRgb {
        bindings: Vec<(u32, u32)>,
        counts: Option<Vec<u32>>,
        n_scenes: u32,
        envelopes: Option<Vec<[f64; 4]>>,
        bounds: [f64; 4],
        width: u32,
        height: u32,
        ir: [Vec<u8>; 3],
        vmin: f32,
        vmax: f32,
        gamma: f32,
    },
    PointSeries {
        bindings: Vec<(u32, u32)>,
        counts: Option<Vec<u32>>,
        n_scenes: u32,
        x: f64,
        y: f64,
        level: u32,
        ir: Vec<u8>,
    },
    Composite {
        bindings: Vec<(u32, u32)>,
        counts: Option<Vec<u32>>,
        n_scenes: u32,
        envelopes: Option<Vec<[f64; 4]>>,
        bounds: [f64; 4],
        width: u32,
        height: u32,
        ir: Vec<u8>,
        op: u32,
        q: f32,
        key_ir: Option<Vec<u8>>,
        maximize: bool,
        grid: u32,
    },
    /// Header-only probe of `1..=256` sources.
    Probe { sources: Vec<u32> },
}

impl Submit {
    pub fn kind(&self) -> RunKind {
        match self {
            Self::Probe { .. } => RunKind::Probe,
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            Self::Analysis { .. } => RunKind::Analysis,
            _ => RunKind::Render,
        }
    }
}

/// Every host operation on the engine.
#[derive(Debug)]
pub enum Cmd {
    InstallHeaderPack {
        bytes: Vec<u8>,
        trust: rg_exec::PackTrust,
    },
    AttachBlockStats {
        source: SourceId,
        bytes: Vec<u8>,
    },
    // ---- configuration -------------------------------------------------------------
    SetBudget {
        arena_bytes: usize,
        streaming_band_rows: u32,
    },
    SetDecodePool {
        workers: u8,
        per_worker_bytes: usize,
        slab_bytes: u32,
        slabs: u16,
        window_rows: u16,
    },
    SetNativeGpuBudget(u64),
    SetGpuExpr(bool),
    /// Maximum evaluated scenes supported by the verified integer fragment reducer.
    SetStackLimit(u32),
    /// GPU bytes the host renderer holds outside tiles (ramp LUT, drawable, ...).
    SetNativeFixedGpuBytes(u64),
    /// The host renderer's real GPU budget; Manifest v4 decisions are made against it.
    SetNativeResidencyCap(u64),
    /// The host's `MAX_TEXTURE_SIZE` (0: unbounded): the ledger skips oversized underlays itself.
    SetNativeMaxTextureSize(u32),
    /// The host's device limits (0: unknown): `MAX_TEXTURE_SIZE` and
    /// `MAX_ARRAY_TEXTURE_LAYERS`. They shape the page pool of the paged native path.
    SetGpuLimits {
        max_texture_size: u32,
        max_array_layers: u32,
    },
    /// Opt single views in to (or out of) the GPU virtual page pool and Manifest v4
    /// (`Config::paged_native`). `page_size` forces the pool's page size in texels
    /// (a power of two in `8..=256`); 0 lets the ledger choose.
    SetPagedNative {
        on: bool,
        page_size: u32,
    },
    /// The host could not install manifest `seq`; the ledger rolls back exactly
    /// its delta and the query planned around it is cancelled. Answered by [`Reply::ManifestAck`].
    ManifestFailed {
        seq: u32,
    },
    /// The host dropped every native tile (context loss, hidden page, forced replay).
    ClearNativeResidency,
    OverviewAck(QueryId, u32),
    /// Associate `source` with `origin`. `connections == 0` is multiplexed HTTP/2+.
    SetTransport {
        source: SourceId,
        origin: u32,
        connections: u32,
    },
    ObserveFetch {
        fetch: FetchId,
        rtt_ms: u32,
        start_ms: u64,
        end_ms: u64,
    },
    UseAdaptiveCoalescing,
    SetCoalescing {
        max_gap_bytes: u64,
        max_span_bytes: u64,
        max_inflight: u32,
        header_probe_bytes: u64,
    },
    SetFetchTransport {
        fetch: FetchId,
        multiplexed: bool,
    },
    SetDrainingEnabled(bool),
    CameraSample(crate::kinematics::Sample),
    SetPrefetch(rg_exec::PrefetchPolicy),
    ForecastTick(f64),
    SetForecastScale(f64),
    PrefetchStats,
    /// Host monotonic clock in milliseconds, stamped into each run's timeline. Without it
    /// timelines are NaN. Non-finite values are ignored.
    SetClockMs(f64),
    /// Stable id for `(url, revision)`; a new revision of a URL is a new source.
    #[cfg(feature = "format-virtual-zarr")]
    ResolveKerchunk {
        url: String,
        revision: String,
        path: String,
    },
    #[cfg(feature = "format-virtual-zarr")]
    ResolveIcechunk {
        url: String,
        revision: String,
        path: String,
        ref_kind: u32,
        ref_value: String,
    },
    #[cfg(feature = "format-virtual-zarr")]
    VirtualResponseHeaders {
        fetch: FetchId,
        meta: rg_exec::ResponseMeta,
        etag: Option<String>,
        last_modified_secs: Option<u64>,
    },
    ResolveSource {
        url: String,
        revision: String,
    },
    /// Stable id (from 1) for an origin string such as `https://host:443`.
    ResolveOrigin(String),
    /// The URL a `SourceId` was resolved from.
    SourceUrl(SourceId),
    /// The engine's input-count limits (see [`crate::Limits`]).
    Limits,
    /// Install a preselected raster index.
    RegisterIndex {
        source: SourceId,
        index: Box<rg_format::SourceIndex>,
    },
    /// Install an already parsed TIFF index for `source`.
    RegisterSource {
        source: SourceId,
        index: Box<CogIndex>,
    },

    // ---- query lifecycle -----------------------------------------------------------
    Submit(Submit),
    /// `Submit` with per-query settings (they apply to this query only).
    SubmitWith(Submit, SubmitOptions),
    /// Cancel the active run, keeping completed blocks warm.
    CancelActive,
    /// Cancel `query` if it is the running run; otherwise a no-op.
    Cancel(QueryId),
    /// Detach the active run without a replacement (bounded speculative drain survives).
    SupersedeActive,
    /// Exact `value @ cursor` against the warm cache.
    Inspect {
        x: f64,
        y: f64,
    },
    /// Exact `value @ cursor` at canonical source pixel-edge `(u, v)` against the warm cache.
    #[cfg(feature = "pixel-grid")]
    InspectPixel {
        u: f64,
        v: f64,
    },

    InspectSeries {
        x: f64,
        y: f64,
        level: u32,
    },
    /// Explicit point-series bindings for a cache-only query independent of the display.
    InspectStack {
        stack: Submit,
        scene_values: Vec<Vec<u8>>,
    },

    // ---- read-only queries ---------------------------------------------------------
    /// `[min_x, min_y, max_x, max_y, width, height]` of a source footprint.
    SourceBounds(SourceId),
    /// Scoped to `QueryId`: answers `None` unless it is the latest submitted query (the
    /// engine resets these counters at every submission).
    NativeStats(QueryId),
    ArenaStats,
    /// Query-local tile ids safe to retain after interrupting a native generation; at most
    /// `cap` are returned.
    CompletedNativeTiles {
        query: QueryId,
        cap: u32,
    },
    /// Incremental-pan counters (see [`Reply::ResidentStats`]).
    ResidentStats(QueryId),
    /// The ledger's page-pool counters and total GPU bytes (see [`Reply::PagePoolStats`]).
    PagePoolStats,
    SketchSummary(QueryId),
    /// Early-stop counters of a completed run (see [`Reply::EarlyStop`]).
    EarlyStop(QueryId),
    /// Timeline of a completed run (see [`Reply::Timeline`]).
    Timeline(QueryId),
    SketchRebin {
        query: QueryId,
        vmin: f32,
        vmax: f32,
        bins: u32,
    },
    /// 1024-byte RGBA8 LUT of a built-in ramp (0..=5).
    RampLut(u32),
    /// 1024-byte RGBA8 LUT of any named colormap (`cmaps` catalog, plus `"nlcd"`/`"worldcover"`).
    RampLutByName(String),
    /// Bytes at the current fetch cursor attributable to the active query.
    ReadCredit {
        fetch: FetchId,
        limit: u32,
    },
    ForegroundBytes {
        fetch: FetchId,
        len: u64,
    },

    // ---- host I/O ------------------------------------------------------------------
    DecoderLost {
        worker: u8,
    },
    ResponseHeaders {
        fetch: FetchId,
        meta: rg_exec::ResponseMeta,
    },
    RemoteResponse {
        fetch: FetchId,
        meta: rg_exec::ResponseMeta,
    },
    RemoteProgress {
        fetch: FetchId,
        cursor: u64,
    },
    RemoteBlock {
        worker: u8,
        epoch: u32,
        key: BlockKey,
        generation: u32,
        end: rg_exec::BlockEnd,
    },
    RemoteCancelled {
        worker: u8,
        epoch: u32,
        fetch: FetchId,
        freed: u64,
    },
    ExternalFailed {
        key: BlockKey,
        generation: u32,
    },
    /// Bulk decoded rows supplied by a Rust host.
    IngestRows {
        worker: u8,
        epoch: u32,
        key: BlockKey,
        generation: u32,
        row_start: u32,
        bytes: Vec<u8>,
    },
    IngestBytes {
        fetch: FetchId,
        bytes: Vec<u8>,
    },
    FetchEnd {
        fetch: FetchId,
        ok: bool,
    },
    /// Fail a fetch with a host reason (empty means the generic `host fetch failed`).
    FetchFail {
        fetch: FetchId,
        reason: String,
    },
    /// Return an emitted fragment/strip buffer to the engine's pool.
    ReleaseFrag(FragToken),
    /// Answer a [`crate::PollTag::ResidentAnalytics`] request: the `words` of rows
    /// `y..y + rows` of manifest tile `tile`'s committed R32UI texture. Rejected unless it
    /// is exactly the outstanding request of `query`.
    SupplyResidentAnalytics {
        query: QueryId,
        tile: u32,
        y: u32,
        words: Vec<u32>,
    },
}
