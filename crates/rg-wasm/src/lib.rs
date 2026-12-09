//! Thin `cdylib` WASM boundary for Rastergeist: raw `extern "C"` exports, no `wasm-bindgen`,
//! no async runtime. JS Worker drives `Fetch` (`ReadableStream`) and `OffscreenCanvas`
//! while WASM owns the deterministic sans-IO state machine and SIMD128 compute.

use std::alloc::{Layout, alloc, dealloc};
use std::collections::BTreeMap;

use cogzilla_proj::CrsModel;
use cogzilla_raster::{Affine2D, TileCoord, tile_bounds_3857};
use rg_core::{FetchId, FragToken, PixelFormat, Rect, SourceId, WorkBudget};
use rg_exec::{
    Action, Config, DrainPolicy, Engine, OutputSpec, QuerySpec, QueryStats, ResponseMeta,
    StripData, Transport,
};
use rg_expr::{Expr, Program};
use rg_geo::ReprojTarget;
use rg_kernel::{ColorRamp, ResampleMode, RgbStretch};
use rg_plan::InputBinding;

/// Opaque handle to a Rastergeist `Engine` instance inside WASM linear memory.
pub struct EngineHandle {
    engine: Engine,
    view: Vec<u8>,
    native_histogram: Option<(f32, f32, usize)>,
    last_fetch: Option<[u64; 4]>,
    emits: BTreeMap<u64, EmitBuf>,
    latest_emit: Option<u64>,
    last_stats: Option<QueryStats>,
    last_error: String,
    custom_palette: Option<ColorRamp>,
    last_inspect_scene: u32,
}

struct EmitBuf {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    token: u64,
    data: EmitData,
    native_descriptor: Option<[u32; 10]>,
}

enum EmitData {
    Fragment(Vec<u8>),
    Strip(StripData),
}

impl EmitData {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Fragment(data) => data,
            Self::Strip(data) => data,
        }
    }
}

/// Unwrap an FFI buffer check, recording the error on the handle and returning `$ret`.
macro_rules! ffi_or {
    ($h:expr, $e:expr, $ret:expr) => {
        match $e {
            Ok(v) => v,
            Err(e) => {
                $h.last_error = String::from(e);
                return $ret;
            }
        }
    };
}

/// Allocate `len` bytes in WASM linear memory for JS chunk ingest (`HEAPU8.set(chunk, ptr)`).
#[unsafe(no_mangle)]
pub extern "C" fn rg_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return core::ptr::null_mut();
    }
    if len > isize::MAX as usize - 16 {
        return core::ptr::null_mut();
    }
    match Layout::from_size_align(len, 16) {
        // SAFETY: the layout has a non-zero size.
        Ok(layout) => unsafe { alloc(layout) },
        Err(_) => core::ptr::null_mut(),
    }
}

/// Revision of the `rg_*` export ABI; hosts must refuse to run on a mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn rg_abi_version() -> u32 {
    1
}

/// Free a buffer previously allocated by `rg_alloc`.
///
/// # Safety
/// `ptr` must come from `rg_alloc(len)` with the same `len` and not be freed twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 16) {
        // SAFETY: caller contract — `ptr` was allocated by `rg_alloc(len)`.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Create a new `Engine` with the specified `arena_bytes` ceiling and `streaming_band_rows`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_engine_new(arena_bytes: usize, streaming_band_rows: u32) -> *mut EngineHandle {
    let cfg = Config {
        arena_bytes,
        // Multiplexed origins can use more streams than an HTTP/1.1 pool.
        max_inflight_fetches: 8,
        streaming_band_rows: streaming_band_rows.max(1),
        ..Config::default()
    };
    Box::into_raw(Box::new(EngineHandle {
        engine: Engine::new(cfg),
        view: Vec::new(),
        native_histogram: None,
        last_fetch: None,
        emits: BTreeMap::new(),
        latest_emit: None,
        last_stats: None,
        last_error: String::new(),
        custom_palette: None,
        last_inspect_scene: 0,
    }))
}

/// Destroy an `Engine` handle.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_engine_free(handle: *mut EngineHandle) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)) };
    }
}

/// Update the arena budget and streaming row-band height on a persistent `Engine`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_set_budget(
    handle: *mut EngineHandle,
    arena_bytes: usize,
    streaming_band_rows: u32,
) {
    if handle.is_null() {
        return;
    }
    let h = unsafe { &mut *handle };
    h.engine.set_budget(arena_bytes, streaming_band_rows);
}

/// Cancel the active query on a persistent `Engine`, keeping completed blocks warm in cache.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_cancel_active(handle: *mut EngineHandle) {
    if handle.is_null() {
        return;
    }
    let h = unsafe { &mut *handle };
    h.engine.cancel_active();
}

/// Detach query output and apply the engine-wide speculative drain limit.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_supersede_active(handle: *mut EngineHandle) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.supersede_active();
    }
}

fn pick_ramp(ramp_kind: u32, vmin: f32, vmax: f32) -> ColorRamp {
    match ramp_kind {
        1 => ColorRamp::ndvi(vmin, vmax),
        2 => ColorRamp::viridis(vmin, vmax),
        3 => ColorRamp::magma(vmin, vmax),
        4 => ColorRamp::nlcd(),
        5 => ColorRamp::worldcover(),
        _ => ColorRamp::grayscale(vmin, vmax),
    }
}

fn pick_ramp_for(h: &EngineHandle, ramp_kind: u32, vmin: f32, vmax: f32) -> ColorRamp {
    if ramp_kind == 6 {
        if let Some(custom) = h.custom_palette {
            return custom;
        }
    }
    pick_ramp(ramp_kind, vmin, vmax)
}

/// Install a custom 256×4 RGBA8 discrete palette on `handle` (selected via `ramp_kind = 6`).
/// Passing null or `len != 1024` clears the custom palette and returns `0`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_set_custom_palette(
    handle: *mut EngineHandle,
    ptr: *const u8,
    len: usize,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &mut *handle };
    if ptr.is_null() || len != 1024 {
        h.custom_palette = None;
        return 0;
    }
    let Ok(bytes) = (unsafe { ffi_bytes(ptr, 1024, 1) }) else {
        h.custom_palette = None;
        return 0;
    };
    let mut lut = [[0u8; 4]; 256];
    for (i, px) in bytes.chunks_exact(4).enumerate() {
        lut[i] = [px[0], px[1], px[2], px[3]];
    }
    h.custom_palette = Some(ColorRamp {
        min: 0.0,
        max: 255.0,
        discrete: true,
        lut,
    });
    1024
}

/// Write the 256 RGBA8 LUT entries for continuous ramps (0=Gray, 1=NDVI, 2=Viridis, 3=Magma)
/// or discrete categorical palettes (4=NLCD, 5=ESA WorldCover).
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_ramp_lut(kind: u32, out_ptr: *mut u8) -> u32 {
    if kind > 5 || out_ptr.is_null() {
        return 0;
    }
    let mut lut = [0u8; 1024];
    pick_ramp(kind, 0.0, 1.0).fill_lut(&mut lut);
    unsafe { std::ptr::copy_nonoverlapping(lut.as_ptr(), out_ptr, lut.len()) };
    1024
}

fn transport(connections: u32) -> Transport {
    match connections {
        0 => Transport::Multiplexed,
        n => Transport::Http1 {
            connections: n as usize,
        },
    }
}

/// Associate a source with an origin and update the shared pool's transport.
/// `connections = 0` selects multiplexed HTTP/2+. Positive values set the HTTP/1
/// connection limit. The current manual or adaptive coalescing policy is preserved.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_set_transport(
    handle: *mut EngineHandle,
    source: u32,
    origin: u32,
    connections: u32,
) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine
            .set_transport(SourceId(source), origin, transport(connections));
    }
}

/// Submit RTT and monotonic body timestamps (integer milliseconds) for a network response.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_observe_fetch(
    handle: *mut EngineHandle,
    fetch_id: u64,
    rtt_ms: u32,
    start_ms: u64,
    end_ms: u64,
) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine
            .observe_fetch(FetchId(fetch_id), rtt_ms, start_ms, end_ms);
    }
}

/// Resume adaptive coalescing using the registered transports and learned timings.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_use_adaptive_coalescing(handle: *mut EngineHandle) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.use_adaptive_coalescing();
    }
}

/// Tune range coalescing, concurrency, and header probe size for HTTP/1.1 vs HTTP/2+ transports.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_set_coalescing(
    handle: *mut EngineHandle,
    max_gap_bytes: u64,
    max_span_bytes: u64,
    max_inflight: u32,
    header_probe_bytes: u64,
) {
    if handle.is_null() {
        return;
    }
    let h = unsafe { &mut *handle };
    h.engine.set_coalescing(
        max_gap_bytes,
        max_span_bytes,
        max_inflight as usize,
        header_probe_bytes,
    );
}

/// Select the tail budget for a physical GET once its transport is known.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_set_fetch_transport(
    handle: *mut EngineHandle,
    id: u64,
    multiplexed: bool,
) {
    if let Some(h) = unsafe { handle.as_mut() } {
        let policy = if multiplexed {
            DrainPolicy::MULTIPLEXED
        } else {
            DrainPolicy::default()
        };
        h.engine.set_fetch_drain_policy(FetchId(id), policy);
    }
}

/// Enable or disable speculative background reads for the whole engine.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_set_draining_enabled(handle: *mut EngineHandle, enabled: bool) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.set_draining_enabled(enabled);
    }
}

/// Submit a single-band streaming query (`ramp_kind`: 0=Gray, 1=RdYlGn, 2=Viridis, 3=Magma).
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_submit_single_band(
    handle: *mut EngineHandle,
    source_id: u32,
    ifd: u32,
    band: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    vmin: f32,
    vmax: f32,
    ramp_kind: u32,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &mut *handle };
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let ramp = pick_ramp(ramp_kind, vmin, vmax);
    let qid = h.engine.submit(QuerySpec {
        inputs: vec![InputBinding::fixed(
            SourceId(source_id),
            ifd as u16,
            band as u16,
        )],
        window: Rect::new(x0, y0, x1, y1),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: prog,
        output: OutputSpec {
            format: PixelFormat::Rgba8,
            ramp: Some(ramp),
            histogram: Some((vmin, vmax, 32)),
        },
    });
    qid.0
}

/// Submit an arbitrary expression compiled from compact binary IR (`rg_expr::Program::compile_ir`).
/// `source_ids_ptr` points to `num_inputs` `u32` stable `SourceId`s (if null, falls back to `0..num_inputs`).
/// Returns `QueryId` (`> 0`) on success, or `0` on compile error (inspectable via `rg_last_error_*`).
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_submit_ir(
    handle: *mut EngineHandle,
    source_ids_ptr: *const u32,
    num_inputs: u32,
    ifd: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    vmin: f32,
    vmax: f32,
    ramp_kind: u32,
    ir_ptr: *const u8,
    ir_len: usize,
) -> u32 {
    if handle.is_null() || ir_ptr.is_null() || ir_len == 0 {
        return 0;
    }
    let h = unsafe { &mut *handle };
    let ir_bytes = ffi_or!(h, unsafe { ffi_bytes(ir_ptr, ir_len, 1) }, 0);
    let prog = match Program::compile_ir(ir_bytes) {
        Ok(p) => p,
        Err(e) => {
            h.last_error = format!("IR compile error: {e}");
            return 0;
        }
    };
    let n_in = prog.num_inputs as usize;
    let source_ids: Vec<u32> = if !source_ids_ptr.is_null() {
        if (num_inputs as usize) < n_in {
            h.last_error =
                format!("IR requires {n_in} inputs but only {num_inputs} source IDs were supplied");
            return 0;
        }
        ffi_or!(
            h,
            unsafe { ffi_slice(source_ids_ptr, num_inputs as usize) },
            0
        )
        .to_vec()
    } else {
        (0..num_inputs.max(prog.num_inputs as u32)).collect()
    };
    let inputs: Vec<InputBinding> = source_ids
        .into_iter()
        .map(|sid| InputBinding::fixed(SourceId(sid), ifd as u16, 0))
        .collect();
    let ramp = pick_ramp(ramp_kind, vmin, vmax);
    let qid = h.engine.submit(QuerySpec {
        inputs,
        window: Rect::new(x0, y0, x1, y1),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: prog,
        output: OutputSpec {
            format: PixelFormat::Rgba8,
            ramp: Some(ramp),
            histogram: Some((vmin, vmax, 32)),
        },
    });
    qid.0
}

/// Submit a 2-band separate-COG normalized difference query: `(b1 - b0) / (b1 + b0)`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_submit_ndvi(
    handle: *mut EngineHandle,
    src_a: u32,
    src_b: u32,
    ifd: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    vmin: f32,
    vmax: f32,
    ramp_kind: u32,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &mut *handle };
    let expr = Expr::clamp(Expr::norm_diff(Expr::band(1), Expr::band(0)), -1.0, 1.0);
    let prog = Program::compile(&expr).unwrap();
    let ramp = pick_ramp(ramp_kind, vmin, vmax);
    let qid = h.engine.submit(QuerySpec {
        inputs: vec![
            InputBinding::fixed(SourceId(src_a), ifd as u16, 0),
            InputBinding::fixed(SourceId(src_b), ifd as u16, 0),
        ],
        window: Rect::new(x0, y0, x1, y1),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: prog,
        output: OutputSpec {
            format: PixelFormat::Rgba8,
            ramp: Some(ramp),
            histogram: Some((vmin, vmax, 32)),
        },
    });
    qid.0
}

/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_set_native_gpu_budget(handle: *mut EngineHandle, bytes: u32) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.set_native_gpu_budget(u64::from(bytes));
    }
}

/// Configure viewport analytics for subsequent native camera submissions.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_set_native_histogram(
    handle: *mut EngineHandle,
    min: f32,
    max: f32,
    num_bins: u32,
) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.native_histogram = (num_bins > 0).then_some((min, max, num_bins as usize));
    }
}

/// Submit native TIFF tiles for a Mercator camera. Bindings are (source,band)
/// pairs. Resident keys are (primary IFD,tx,ty) triples scoped to this layer.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_submit_native_3857(
    handle: *mut EngineHandle,
    bindings: *const u32,
    n: u32,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    width: u32,
    height: u32,
    ir: *const u8,
    ir_len: usize,
    have: *const u32,
    n_have: u32,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &mut *handle };
    if bindings.is_null()
        || n == 0
        || n > 256
        || ir.is_null()
        || ir_len == 0
        || (n_have > 0 && have.is_null())
        || n_have as usize > isize::MAX as usize / 12
    {
        h.last_error = "invalid native bindings, expression or resident list".into();
        return 0;
    }
    let prog = match Program::compile_ir(ffi_or!(h, unsafe { ffi_bytes(ir, ir_len, 1) }, 0)) {
        Ok(p) if p.num_inputs as u32 <= n => p,
        Ok(_) => {
            h.last_error = "IR reads an unbound input".into();
            return 0;
        }
        Err(e) => {
            h.last_error = e.to_string();
            return 0;
        }
    };
    let mut inputs = Vec::new();
    for pair in ffi_or!(h, unsafe { ffi_slice(bindings, n as usize * 2) }, 0).chunks_exact(2) {
        let Ok(band) = u16::try_from(pair[1]) else {
            h.last_error = "invalid band".into();
            return 0;
        };
        inputs.push(InputBinding::auto(SourceId(pair[0]), band));
    }
    let mut keys = Vec::new();
    if n_have > 0 {
        for key in ffi_or!(h, unsafe { ffi_slice(have, n_have as usize * 3) }, 0).chunks_exact(3) {
            let Ok(ifd) = u16::try_from(key[0]) else {
                h.last_error = "invalid IFD".into();
                return 0;
            };
            keys.push((ifd, key[1], key[2]));
        }
    }
    h.engine
        .submit_native_camera_with_histogram(
            inputs,
            rg_geo::Camera3857 {
                bounds: [min_x, min_y, max_x, max_y],
                width,
                height,
            },
            prog,
            keys,
            h.native_histogram,
        )
        .0
}

// Callers supply initialized, readable allocations for the duration of the call.
// Work in bytes so host records need no Rust alignment. Validate the entire
// range before pointer arithmetic, including the wasm32 linear-memory limit.
unsafe fn ffi_bytes<'a>(
    ptr: *const u8,
    count: usize,
    stride: usize,
) -> Result<&'a [u8], &'static str> {
    let len = count.checked_mul(stride).ok_or("buffer size overflow")?;
    if len == 0 {
        return Ok(&[]);
    }
    let end = (ptr as usize)
        .checked_add(len)
        .ok_or("buffer address overflow")?;
    if ptr.is_null() || len > isize::MAX as usize {
        return Err("invalid FFI buffer");
    }
    #[cfg(target_arch = "wasm32")]
    if end as u64 > (core::arch::wasm32::memory_size(0) as u64) * 65536 {
        return Err("buffer outside WASM memory");
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = end;
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Typed variant of [`ffi_bytes`]: also rejects misaligned element pointers.
///
/// # Safety
/// Same contract as [`ffi_bytes`] for `count * size_of::<T>()` bytes.
unsafe fn ffi_slice<'a, T>(ptr: *const T, count: usize) -> Result<&'a [T], &'static str> {
    if count == 0 {
        return Ok(&[]);
    }
    if !ptr.is_aligned() {
        return Err("misaligned FFI buffer");
    }
    let bytes = unsafe { ffi_bytes(ptr.cast(), count, size_of::<T>()) }?;
    // SAFETY: `ffi_bytes` validated non-null, size and range; alignment checked above.
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), count) })
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

fn tile_key(bytes: &[u8]) -> Result<(u16, u32, u32), &'static str> {
    let mut w = words(bytes);
    Ok((
        u16::try_from(w.next().unwrap()).map_err(|_| "invalid resident IFD")?,
        w.next().unwrap(),
        w.next().unwrap(),
    ))
}

/// Native mosaic over painter-ordered scenes (bottom to top). `bindings` are
/// flat (source, band) pairs grouped by each scene's input count; null counts
/// select one binding per scene. A null envelope pointer or a four-NaN record
/// means unknown Mercator bounds. Resident records are [scene, IFD, tx, ty].
/// Scene bit 31 certifies that every rendered texel is valid. Bit 30 asks
/// to retain lower neighbours required for bilinear filtering on exposed edges.
/// Unflagged records remain exact-key residency only for unknown-validity data.
/// Scalar expressions only (RGB mosaics are rejected by the client).
/// Viewport analytics follow `rg_set_native_histogram`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rg_submit_native_mosaic_3857(
    handle: *mut EngineHandle,
    bindings: *const u32,
    n_bindings: u32,
    counts: *const u32,
    n_scenes: u32,
    envelopes: *const f64,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    width: u32,
    height: u32,
    ir: *const u8,
    ir_len: usize,
    have: *const u32,
    n_have: u32,
) -> u32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    let result = (|| -> Result<_, String> {
        if !(1..=256).contains(&n_scenes) || n_bindings > n_scenes * 256 {
            return Err("invalid mosaic size".into());
        }
        let counts = if counts.is_null() {
            vec![1; n_scenes as usize]
        } else {
            words(unsafe { ffi_bytes(counts.cast(), n_scenes as usize, 4) }?).collect()
        };
        let program =
            Program::compile_ir(unsafe { ffi_bytes(ir, ir_len, 1) }?).map_err(|e| e.to_string())?;
        if counts
            .iter()
            .any(|&n| !(1..=256).contains(&n) || n < u32::from(program.num_inputs))
            || counts.iter().sum::<u32>() != n_bindings
        {
            return Err("invalid input count or unbound expression slot in mosaic scene".into());
        }
        let inputs = unsafe { ffi_bytes(bindings.cast(), n_bindings as usize, 8) }?
            .chunks_exact(8)
            .map(|pair| {
                let mut w = words(pair);
                let source = SourceId(w.next().unwrap());
                let band = u16::try_from(w.next().unwrap()).map_err(|_| "invalid band")?;
                Ok(InputBinding::auto(source, band))
            })
            .collect::<Result<Vec<_>, &str>>()?;
        let mut inputs = inputs.as_slice();
        let boxes = if envelopes.is_null() {
            &[]
        } else {
            unsafe { ffi_bytes(envelopes.cast(), n_scenes as usize, 32) }?
        };
        let mut boxes = boxes.chunks_exact(32);
        let mut scenes = Vec::with_capacity(n_scenes as usize);
        for count in counts {
            let bounds = boxes.next().and_then(|bytes| {
                let mut coords = bytes
                    .chunks_exact(8)
                    .map(|b| f64::from_le_bytes(b.try_into().unwrap()));
                let bounds: [f64; 4] = std::array::from_fn(|_| coords.next().unwrap());
                (!bounds.iter().all(|v| v.is_nan())).then_some(bounds)
            });
            let (group, tail) = inputs.split_at(count as usize);
            scenes.push(rg_geo::MosaicScene {
                inputs: group.to_vec(),
                bounds,
            });
            inputs = tail;
        }
        let mut resident = rg_geo::MosaicResidency::new();
        let mut pixels = rg_geo::ResidentPixels {
            bilinear: false,
            ..Default::default()
        };
        for key in unsafe { ffi_bytes(have.cast(), n_have as usize, 16) }?.chunks_exact(16) {
            let id = u32::from_le_bytes(key[..4].try_into().unwrap());
            let scene = scenes
                .get((id & 0x3fff_ffff) as usize)
                .ok_or("invalid resident scene")?;
            let tile = tile_key(&key[4..])?;
            if id & (1 << 31) != 0 {
                pixels
                    .opaque
                    .entry(scene.inputs.clone())
                    .or_default()
                    .insert(tile);
            }
            pixels.bilinear |= id & (1 << 30) != 0;
            resident
                .entry(scene.inputs.clone())
                .or_default()
                .insert(tile);
        }
        // An unflagged legacy submission can still prove opacity from TIFF
        // metadata alone. Preserve its original bilinear gutter semantics.
        pixels.bilinear |= pixels.opaque.is_empty();
        Ok(h.engine
            .submit_native_mosaic_with_pixels(
                scenes,
                rg_geo::Camera3857 {
                    bounds: [min_x, min_y, max_x, max_y],
                    width,
                    height,
                },
                program,
                resident,
                pixels,
                h.native_histogram.is_some(),
                h.native_histogram,
            )
            .0)
    })();
    result.unwrap_or_else(|e| {
        h.last_error = e;
        0
    })
}

/// # Safety
/// Each non-null `ir_*` pointer must reference `ir_*_len` readable bytes.
unsafe fn compile_rgb_programs(
    h: &mut EngineHandle,
    n: u32,
    ir_r: *const u8,
    ir_r_len: usize,
    ir_g: *const u8,
    ir_g_len: usize,
    ir_b: *const u8,
    ir_b_len: usize,
) -> Option<[Program; 3]> {
    if ir_r.is_null()
        || ir_r_len == 0
        || ir_g.is_null()
        || ir_g_len == 0
        || ir_b.is_null()
        || ir_b_len == 0
    {
        h.last_error = "invalid RGB expression IR buffers".into();
        return None;
    }
    let compile_one = |ptr: *const u8, len: usize| -> Result<Program, String> {
        let p =
            Program::compile_ir(unsafe { ffi_bytes(ptr, len, 1) }?).map_err(|e| e.to_string())?;
        if p.num_inputs as u32 > n {
            return Err("IR reads an unbound input".into());
        }
        Ok(p)
    };
    let pr = match compile_one(ir_r, ir_r_len) {
        Ok(p) => p,
        Err(e) => {
            h.last_error = e;
            return None;
        }
    };
    let pg = match compile_one(ir_g, ir_g_len) {
        Ok(p) => p,
        Err(e) => {
            h.last_error = e;
            return None;
        }
    };
    let pb = match compile_one(ir_b, ir_b_len) {
        Ok(p) => p,
        Err(e) => {
            h.last_error = e;
            return None;
        }
    };
    Some([pr, pg, pb])
}

/// Submit 3-channel True-Color RGB native TIFF tiles (`PixelFormat::Rgba8`) for a Mercator camera.
/// Bindings are `(source, band)` pairs. Resident keys are `(primary IFD, tx, ty)` triples.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rg_submit_native_3857_rgb(
    handle: *mut EngineHandle,
    bindings: *const u32,
    n: u32,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    width: u32,
    height: u32,
    ir_r: *const u8,
    ir_r_len: usize,
    ir_g: *const u8,
    ir_g_len: usize,
    ir_b: *const u8,
    ir_b_len: usize,
    vmin: f32,
    vmax: f32,
    gamma: f32,
    have: *const u32,
    n_have: u32,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &mut *handle };
    if bindings.is_null()
        || n == 0
        || n > 256
        || (n_have > 0 && have.is_null())
        || n_have as usize > isize::MAX as usize / 12
    {
        h.last_error = "invalid native RGB bindings or resident list".into();
        return 0;
    }
    let Some(progs) =
        (unsafe { compile_rgb_programs(h, n, ir_r, ir_r_len, ir_g, ir_g_len, ir_b, ir_b_len) })
    else {
        return 0;
    };
    let mut inputs = Vec::with_capacity(n as usize);
    for pair in ffi_or!(h, unsafe { ffi_slice(bindings, n as usize * 2) }, 0).chunks_exact(2) {
        let Ok(band) = u16::try_from(pair[1]) else {
            h.last_error = "invalid band".into();
            return 0;
        };
        inputs.push(InputBinding::auto(SourceId(pair[0]), band));
    }
    let mut keys = Vec::new();
    if n_have > 0 {
        for key in ffi_or!(h, unsafe { ffi_slice(have, n_have as usize * 3) }, 0).chunks_exact(3) {
            let Ok(ifd) = u16::try_from(key[0]) else {
                h.last_error = "invalid IFD".into();
                return 0;
            };
            keys.push((ifd, key[1], key[2]));
        }
    }
    let stretch = RgbStretch::uniform(vmin, vmax, gamma);
    h.engine
        .submit_native_camera_rgb(
            inputs,
            rg_geo::Camera3857 {
                bounds: [min_x, min_y, max_x, max_y],
                width,
                height,
            },
            progs,
            stretch,
            keys,
        )
        .0
}

/// Submit a 3-channel True-Color RGB reprojected Web Mercator (`EPSG:3857`) viewport query.
/// Bindings are `(source, band)` pairs.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rg_submit_viewport_3857_rgb(
    handle: *mut EngineHandle,
    bindings: *const u32,
    n: u32,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    width: u32,
    height: u32,
    resample_mode: u32,
    ir_r: *const u8,
    ir_r_len: usize,
    ir_g: *const u8,
    ir_g_len: usize,
    ir_b: *const u8,
    ir_b_len: usize,
    vmin: f32,
    vmax: f32,
    gamma: f32,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &mut *handle };
    if bindings.is_null()
        || n == 0
        || n > 256
        || width == 0
        || height == 0
        || !min_x.is_finite()
        || !min_y.is_finite()
        || !max_x.is_finite()
        || !max_y.is_finite()
        || max_x <= min_x
        || max_y <= min_y
    {
        h.last_error = "invalid RGB EPSG:3857 viewport bounds, dimensions, or bindings".into();
        return 0;
    }
    let Some(progs) =
        (unsafe { compile_rgb_programs(h, n, ir_r, ir_r_len, ir_g, ir_g_len, ir_b, ir_b_len) })
    else {
        return 0;
    };
    let mut inputs = Vec::with_capacity(n as usize);
    for pair in ffi_or!(h, unsafe { ffi_slice(bindings, n as usize * 2) }, 0).chunks_exact(2) {
        let Ok(band) = u16::try_from(pair[1]) else {
            h.last_error = "invalid band".into();
            return 0;
        };
        inputs.push(InputBinding::auto(SourceId(pair[0]), band));
    }
    let dst_crs = match CrsModel::from_epsg(3857) {
        Ok(c) => c,
        Err(e) => {
            h.last_error = format!("EPSG:3857 init failed: {e}");
            return 0;
        }
    };
    const ORIGIN_SHIFT: f64 = 20_037_508.342_789_244;
    if min_y >= ORIGIN_SHIFT || max_y <= -ORIGIN_SHIFT {
        h.last_error = "viewport Y completely outside Web Mercator domain".to_string();
        return 0;
    }
    let dst_affine = Affine2D::from_gdal([
        min_x,
        (max_x - min_x) / (width as f64),
        0.0,
        max_y,
        0.0,
        -(max_y - min_y) / (height as f64),
    ]);
    let (resample, halo) = if resample_mode == 1 {
        (ResampleMode::Bilinear, 1)
    } else {
        (ResampleMode::Nearest, 0)
    };
    let target = ReprojTarget {
        dst_crs,
        dst_pixel_to_crs: dst_affine,
        width,
        height,
        patch_size: 64,
        resample_halo: halo,
    };
    let stretch = RgbStretch::uniform(vmin, vmax, gamma);
    h.engine
        .submit_rgb(
            inputs,
            Rect::new(0, 0, width, height),
            Some(target),
            resample,
            progs,
            stretch,
        )
        .0
}

/// Declare host-visible row frontiers [manifest tile, contiguous ready rows].
/// Complete R32UI entries opt into clipped analytics using the host's word mirror.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_native_row_frontiers(
    handle: *mut EngineHandle,
    query: u32,
    entries: *const u32,
    count: u32,
) -> bool {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return false;
    };
    let Ok(bytes) = (unsafe { ffi_bytes(entries.cast(), count as usize, 8) }) else {
        return false;
    };
    bytes.chunks_exact(8).all(|pair| {
        let mut w = words(pair);
        h.engine.resume_native_rows(
            rg_core::QueryId(query),
            w.next().unwrap(),
            w.next().unwrap(),
        )
    })
}

/// Report manifest tile IDs the host dropped from the active query's mosaic
/// manifest (`count` u32 IDs at `tiles`): coarse tiles whose padded texture
/// exceeds the maximum texture size or that the GPU budget skipped. The
/// engine never counts them as overlap witnesses, so lower coarse tiles
/// waiting on them are released (and fetched) instead of cancelled. Call it
/// once the dropped set is known, before polling again after rg_poll returned
/// 6: before the manifest's overlap DAG can finish, so before any witness
/// counts. Later reports are still applied. Returns 0 (recording nothing)
/// for a stale query, a query without a mosaic manifest, an ID outside the
/// manifest or an invalid buffer. Call it even when nothing was dropped
/// (`count` 0, `tiles` may be null): that acknowledgment is what lets coarse
/// tiles witness other coarse tiles. A host that never calls it (an older
/// host) gets no coarse witnesses, so no coarse tile is cancelled.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_mosaic_drop_coarse_tiles(
    handle: *mut EngineHandle,
    query: u32,
    tiles: *const u32,
    count: u32,
) -> u32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    let tiles = ffi_or!(h, unsafe { ffi_slice(tiles, count as usize) }, 0);
    u32::from(h.engine.drop_mosaic_tiles(rg_core::QueryId(query), tiles))
}

/// Write [tile, first row, row count, width] after rg_poll returns 8.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_resident_analytics_request(
    handle: *const EngineHandle,
    out: *mut u32,
) -> bool {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return false;
    };
    let Some(request) = h.engine.resident_analytics_request() else {
        return false;
    };
    if out.is_null() {
        return false;
    }
    unsafe { out.cast::<[u32; 4]>().write_unaligned(request) };
    true
}

/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_supply_resident_analytics(
    handle: *mut EngineHandle,
    query: u32,
    tile: u32,
    y: u32,
    data: *const u32,
    count: u32,
) -> bool {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return false;
    };
    let Ok(bytes) = (unsafe { ffi_bytes(data.cast(), count as usize, 4) }) else {
        return false;
    };
    let (prefix, words, suffix) = unsafe { bytes.align_to::<u32>() };
    prefix.is_empty()
        && suffix.is_empty()
        && h.engine
            .supply_resident_analytics(rg_core::QueryId(query), tile, y, words)
}

/// Query-local tile IDs safe to retain when interrupting a partial generation.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_native_completed_tiles(
    handle: *const EngineHandle,
    out: *mut u32,
    cap: usize,
) -> usize {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let mut count = 0;
    for id in h.engine.completed_native_tiles().take(cap) {
        unsafe {
            out.add(count).write(id);
        }
        count += 1;
    }
    count
}

/// Manifest storage remains valid until the next native view or engine destruction.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_native_view_ptr(handle: *const EngineHandle) -> *const u8 {
    unsafe { handle.as_ref() }.map_or(std::ptr::null(), |h| h.view.as_ptr())
}
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_native_view_len(handle: *const EngineHandle) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |h| h.view.len())
}

/// Load only the TIFF headers of `n` sources (`u32` IDs at `source_ids_ptr`), fetching no pixel
/// blocks. Cancels the active query. Poll until `3 = Done` (or a negative failure code), then read
/// each footprint with `rg_source_bounds_3857`. Returns the probe `QueryId`, or `0` on bad arguments.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_submit_probe(
    handle: *mut EngineHandle,
    source_ids_ptr: *const u32,
    n: u32,
) -> u32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    if source_ids_ptr.is_null() || n == 0 || n > 256 {
        h.last_error = "probe needs 1..=256 source IDs".into();
        return 0;
    }
    let ids: Vec<SourceId> = ffi_or!(h, unsafe { ffi_slice(source_ids_ptr, n as usize) }, 0)
        .iter()
        .map(|&id| SourceId(id))
        .collect();
    h.engine.submit_probe(&ids).0
}

/// Write the `EPSG:3857` footprint of `source_id`'s full-resolution grid into `out_f64_6`:
///
/// | index | value |
/// |---|---|
/// | 0..=3 | `min_x, min_y, max_x, max_y` (metres; perimeter-sampled so curved polar/UTM edges are enclosed, latitude clamped to `±85.05112878°`) |
/// | 4, 5 | `width, height` of IFD 0 in pixels |
///
/// `x` is unwrapped across the antimeridian with the footprint center in `[-π·R, π·R)`, so
/// `min_x`/`max_x` may extend past `±20037508.34`. Returns `1` on success, `0` (leaving the
/// output untouched) if metadata is not loaded yet or the CRS/geotransform is missing or invalid.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_source_bounds_3857(
    handle: *mut EngineHandle,
    source_id: u32,
    out_f64_6: *mut f64,
) -> u32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    if out_f64_6.is_null() {
        return 0;
    }
    let Some(bounds) = h.engine.source_bounds_3857(SourceId(source_id)) else {
        return 0;
    };
    unsafe {
        out_f64_6
            .cast::<[f64; 6]>()
            .write_unaligned(bounds.to_array())
    };
    1
}

/// Exact `value @ cursor`: evaluate the most recently submitted expression (scalar or 3-band
/// RGB; `b0` of the first loaded source when nothing was submitted) at Web Mercator
/// `(x_3857, y_3857)` from the warm decoded block cache, locating pixels through the same
/// pixel-edge grid the renderers use. Never fetches or renders. Writes `out_f64_10`:
///
/// | index | value |
/// |---|---|
/// | 0 | `valid`: `1.0` if the expression is valid and finite here (RGB: all three channels), `0.0` for nodata |
/// | 1 | `value`: scalar output decoded from the rendered `R32UI` word, `NaN` when invalid or for RGB |
/// | 2, 3 | `src_x, src_y`: integer column/row of the primary input's pixel in that IFD |
/// | 4 | `ifd_idx`: finest primary IFD whose covering rows are all resident |
/// | 5 | `nodata_or_raw`: primary input's raw sample in full `f64` (the nodata sentinel on nodata pixels, `NaN` for sparse blocks) |
/// | 6..=8 | RGB only: `r, g, b` channel expression outputs before stretch (`NaN` per invalid channel; all `NaN` for scalar) |
/// | 9 | RGB only: displayed RGBA8 texel as `r | g << 8 | b << 16 | a << 24` (`NaN` for scalar) |
///
/// Returns `1` for a scalar hit and `2` for an RGB hit when the point is inside the primary
/// footprint and its covering blocks are resident (including nodata pixels, distinguished by
/// `valid == 0.0`). Returns `0`, leaving the output untouched, when outside the footprint,
/// metadata is missing, or no block is cached.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_inspect_3857(
    handle: *mut EngineHandle,
    x_3857: f64,
    y_3857: f64,
    out_f64_10: *mut f64,
) -> u32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    if out_f64_10.is_null() {
        return 0;
    }
    let Some(hit) = h.engine.inspect_point_3857(x_3857, y_3857) else {
        return 0;
    };
    h.last_inspect_scene = hit.scene;
    unsafe {
        out_f64_10
            .cast::<[f64; 10]>()
            .write_unaligned(hit.to_array_ex())
    };
    if hit.rgb.is_some() { 2 } else { 1 }
}

/// Painter index of the mosaic scene behind the last successful `rg_inspect_3857`
/// (0 for a single layer).
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_inspect_scene(handle: *const EngineHandle) -> u32 {
    unsafe { handle.as_ref() }.map_or(0, |h| h.last_inspect_scene)
}

/// Submit a continuous Web Mercator (`EPSG:3857`) reprojected viewport query with automatic
/// cross-CRS overview selection (`IfdChoice::Auto`) and binary IR expression.
/// `resample_mode`: `0 = Nearest`, `1 = Bilinear`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_submit_viewport_3857(
    handle: *mut EngineHandle,
    source_ids_ptr: *const u32,
    num_inputs: u32,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    width: u32,
    height: u32,
    resample_mode: u32,
    vmin: f32,
    vmax: f32,
    ramp_kind: u32,
    ir_ptr: *const u8,
    ir_len: usize,
) -> u32 {
    // SAFETY: forwards this export's caller contract unchanged.
    unsafe {
        rg_submit_viewport_3857_with_bands(
            handle,
            source_ids_ptr,
            num_inputs,
            min_x,
            min_y,
            max_x,
            max_y,
            width,
            height,
            resample_mode,
            vmin,
            vmax,
            ramp_kind,
            ir_ptr,
            ir_len,
            std::ptr::null(),
        )
    }
}

/// Band-aware viewport submission. A null bands pointer selects band zero in each source.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_submit_viewport_3857_with_bands(
    handle: *mut EngineHandle,
    source_ids_ptr: *const u32,
    num_inputs: u32,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    width: u32,
    height: u32,
    resample_mode: u32,
    vmin: f32,
    vmax: f32,
    ramp_kind: u32,
    ir_ptr: *const u8,
    ir_len: usize,
    bands_ptr: *const u32,
) -> u32 {
    if handle.is_null() || ir_ptr.is_null() || ir_len == 0 {
        return 0;
    }
    let h = unsafe { &mut *handle };
    if width == 0
        || height == 0
        || !min_x.is_finite()
        || !min_y.is_finite()
        || !max_x.is_finite()
        || !max_y.is_finite()
        || max_x <= min_x
        || max_y <= min_y
    {
        h.last_error = "invalid EPSG:3857 viewport bounds or dimensions".to_string();
        return 0;
    }
    let ir_bytes = ffi_or!(h, unsafe { ffi_bytes(ir_ptr, ir_len, 1) }, 0);
    let prog = match Program::compile_ir(ir_bytes) {
        Ok(p) => p,
        Err(e) => {
            h.last_error = format!("IR compile error: {e}");
            return 0;
        }
    };
    let n_in = prog.num_inputs as usize;
    if source_ids_ptr.is_null() && n_in > 0 {
        h.last_error = "source_ids_ptr must be non-null when IR reads inputs".to_string();
        return 0;
    }
    if (num_inputs as usize) < n_in {
        h.last_error =
            format!("IR requires {n_in} inputs but only {num_inputs} source IDs were supplied");
        return 0;
    }
    let source_ids = ffi_or!(h, unsafe { ffi_slice(source_ids_ptr, n_in) }, 0);
    let bands = if bands_ptr.is_null() {
        None
    } else {
        Some(ffi_or!(h, unsafe { ffi_slice(bands_ptr, n_in) }, 0))
    };
    let mut inputs = Vec::with_capacity(n_in);
    for (i, &src_id) in source_ids.iter().enumerate() {
        let source = SourceId(src_id);
        let band = bands.map_or(0, |b| b[i]);
        let Ok(band) = u16::try_from(band) else {
            h.last_error = "invalid band".into();
            return 0;
        };
        inputs.push(InputBinding::auto(source, band));
    }

    let dst_crs = match CrsModel::from_epsg(3857) {
        Ok(c) => c,
        Err(e) => {
            h.last_error = format!("EPSG:3857 init failed: {e}");
            return 0;
        }
    };

    // Keep exact unclamped bounds in dst_affine so partial polar viewports never stretch vertically!
    const ORIGIN_SHIFT: f64 = 20_037_508.342_789_244;
    if min_y >= ORIGIN_SHIFT || max_y <= -ORIGIN_SHIFT {
        h.last_error = "viewport Y completely outside Web Mercator domain".to_string();
        return 0;
    }

    let dst_affine = Affine2D::from_gdal([
        min_x,
        (max_x - min_x) / (width as f64),
        0.0,
        max_y,
        0.0,
        -(max_y - min_y) / (height as f64),
    ]);
    let ramp = pick_ramp_for(h, ramp_kind, vmin, vmax);
    let (resample, halo) = if resample_mode == 1 && !ramp.discrete {
        (ResampleMode::Bilinear, 1)
    } else {
        (ResampleMode::Nearest, 0)
    };
    let target = ReprojTarget {
        dst_crs,
        dst_pixel_to_crs: dst_affine,
        width,
        height,
        patch_size: 64,
        resample_halo: halo,
    };

    let qid = h.engine.submit(QuerySpec {
        inputs,
        window: Rect::new(0, 0, width, height),
        reproj: Some(target),
        resample,
        program: prog,
        output: OutputSpec {
            format: PixelFormat::Rgba8,
            ramp: Some(ramp),
            histogram: Some((vmin, vmax, 32)),
        },
    });
    qid.0
}

/// Submit a standard Web Mercator XYZ/TMS tile (`z/x/y`, `tms_flip = 1` for bottom-origin TMS).
/// Thin wrapper over `cogzilla_raster::tile_bounds_3857` + `rg_submit_viewport_3857`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_submit_xyz_tile(
    handle: *mut EngineHandle,
    source_ids_ptr: *const u32,
    num_inputs: u32,
    z: u32,
    x: u32,
    y: u32,
    tms_flip: u32,
    tile_size: u32,
    resample_mode: u32,
    vmin: f32,
    vmax: f32,
    ramp_kind: u32,
    ir_ptr: *const u8,
    ir_len: usize,
) -> u32 {
    if handle.is_null() {
        return 0;
    }
    if z > 30 || tile_size == 0 {
        unsafe {
            (*handle).last_error = format!("invalid XYZ tile z={z}, tile_size={tile_size}");
        }
        return 0;
    }
    let max_coord = 1u64 << z;
    if (x as u64) >= max_coord || (y as u64) >= max_coord {
        unsafe {
            (*handle).last_error = format!("tile ({z}/{x}/{y}) out of range");
        }
        return 0;
    }
    let y_xyz = if tms_flip != 0 {
        ((max_coord - 1) - (y as u64)) as u32
    } else {
        y
    };
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord {
        z: z as u8,
        x,
        y: y_xyz,
    });
    // SAFETY: forwards this export's caller contract unchanged.
    unsafe {
        rg_submit_viewport_3857(
            handle,
            source_ids_ptr,
            num_inputs,
            min_x,
            min_y,
            max_x,
            max_y,
            tile_size,
            tile_size,
            resample_mode,
            vmin,
            vmax,
            ramp_kind,
            ir_ptr,
            ir_len,
        )
    }
}

/// Read the resolved IFD index chosen by the planner for the last completed query.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_resolved_ifd(handle: *const EngineHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    unsafe {
        (&*handle)
            .last_stats
            .as_ref()
            .map_or(0, |s| s.resolved_ifd as u32)
    }
}

/// Validate HTTP response headers (`status`, `range_start`, `has_range_start`).
/// Returns `0` if accepted, `-1` if rejected.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_response_begin(
    handle: *mut EngineHandle,
    fetch_id: u64,
    status: u32,
    has_range_start: u32,
    range_start: u64,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let h = unsafe { &mut *handle };
    let meta = ResponseMeta {
        status: status as u16,
        content_range_start: if has_range_start != 0 {
            Some(range_start)
        } else {
            None
        },
        content_range_end_inclusive: None,
        content_length: None,
        validator: None,
    };
    match h.engine.response_begin(FetchId(fetch_id), &meta) {
        Ok(()) => 0,
        Err(e) => {
            h.last_error = e.to_string();
            -1
        }
    }
}

/// Ingest a chunk of bytes from a `ReadableStream` directly into the engine's streaming decoder.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_ingest_bytes(
    handle: *mut EngineHandle,
    fetch_id: u64,
    ptr: *const u8,
    len: usize,
) -> i32 {
    if handle.is_null() || (ptr.is_null() && len > 0) {
        return -1;
    }
    let h = unsafe { &mut *handle };
    let slice = ffi_or!(h, unsafe { ffi_bytes(ptr, len, 1) }, -1);
    match h.engine.ingest_bytes(FetchId(fetch_id), slice) {
        Ok(()) => 0,
        Err(e) => {
            h.last_error = e.to_string();
            -1
        }
    }
}

/// Number of bytes at the current fetch cursor attributable to the active query.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_foreground_bytes(
    handle: *const EngineHandle,
    id: u64,
    len: usize,
) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |h| h.engine.foreground_bytes(FetchId(id), len))
}

/// Signal fetch completion (`ok != 0`) or failure (`ok == 0`).
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_fetch_end(handle: *mut EngineHandle, fetch_id: u64, ok: u32) {
    if handle.is_null() {
        return;
    }
    let h = unsafe { &mut *handle };
    let res = if ok != 0 {
        Ok(())
    } else {
        Err("host fetch failed".to_string())
    };
    h.engine.fetch_end(FetchId(fetch_id), res);
}

/// Fail an in-flight fetch with a host-supplied UTF-8 reason (for example a
/// header or idle-body timeout), so the query's error names the actual cause
/// instead of the generic `host fetch failed`. Invalid UTF-8 is replaced.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_fetch_fail(
    handle: *mut EngineHandle,
    fetch_id: u64,
    msg: *const u8,
    len: usize,
) {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return;
    };
    let reason = unsafe { ffi_bytes(msg, len, 1) }
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();
    let reason = if reason.is_empty() {
        "host fetch failed".to_string()
    } else {
        reason
    };
    h.engine.fetch_end(FetchId(fetch_id), Err(reason));
}

/// Release an emitted fragment buffer after rendering completes, recycling its backing Vec
/// back into the engine's fragment buffer pool.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_release_frag(handle: *mut EngineHandle, token: u64) {
    if handle.is_null() {
        return;
    }
    let h = unsafe { &mut *handle };
    if h.latest_emit == Some(token) {
        h.latest_emit = None;
    }
    if let Some(EmitData::Fragment(data)) = h.emits.remove(&token).map(|e| e.data) {
        h.engine.release_with_buf(FragToken(token), data);
    } else {
        h.engine.release(FragToken(token));
    }
}

/// Poll the engine by up to `work_budget` deterministic units.
/// Return codes: `0 = Idle`, `1 = Fetch`, `2 = Emit`, `3 = Done`, `4 = Yield`, `5 = Cancel`, `6 = NativeView`, `7 = NativeStrip`, `8 = ResidentAnalytics`, `-1 = Failed`, `-2 = GridMismatch`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_poll(handle: *mut EngineHandle, work_budget: u64) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let h = unsafe { &mut *handle };
    match h.engine.poll(WorkBudget(work_budget)) {
        Action::NativeView(blob) => {
            h.view = blob;
            6
        }
        Action::Idle => 0,
        Action::Fetch {
            id,
            source,
            offset,
            len,
        } => {
            h.last_fetch = Some([id.0, source.0 as u64, offset, len]);
            1
        }
        Action::Emit {
            rect, data, token, ..
        } => {
            h.emits.insert(
                token.0,
                EmitBuf {
                    x: rect.x0,
                    y: rect.y0,
                    w: rect.width(),
                    h: rect.height(),
                    token: token.0,
                    data: EmitData::Fragment(data),
                    native_descriptor: None,
                },
            );
            h.latest_emit = Some(token.0);
            2
        }
        Action::NativeStrip {
            query,
            tile_id,
            ifd,
            tx,
            ty,
            row_start,
            row_count,
            tile_w,
            tile_h,
            format,
            data,
            token,
        } => {
            h.emits.insert(
                token.0,
                EmitBuf {
                    x: 0,
                    y: row_start,
                    w: tile_w,
                    h: row_count,
                    token: token.0,
                    data: EmitData::Strip(data),
                    native_descriptor: Some([
                        query.0,
                        tile_id,
                        ifd as u32,
                        tx,
                        ty,
                        row_start,
                        row_count,
                        tile_w,
                        tile_h,
                        format as u32,
                    ]),
                },
            );
            h.latest_emit = Some(token.0);
            7
        }
        Action::Done { stats, .. } => {
            h.last_stats = Some(stats);
            3
        }
        Action::Yield if work_budget > 0 && h.engine.resident_analytics_request().is_some() => 8,
        Action::Yield => 4,
        Action::Cancel { id } => {
            h.last_fetch = Some([id.0, 0, 0, 0]);
            5
        }
        Action::Failed { err, .. } => {
            h.last_error = err.to_string();
            err.poll_code()
        }
    }
}

/// Read the last `Fetch` (or `Cancel`) descriptor into `out_u64_4`: `[fetch_id, source_id, offset, len]`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_fetch_info(
    handle: *const EngineHandle,
    out_u64_4: *mut u64,
) -> u32 {
    if handle.is_null() || out_u64_4.is_null() {
        return 0;
    }
    let h = unsafe { &*handle };
    let Some(info) = h.last_fetch else {
        return 0;
    };
    unsafe {
        for i in 0..4 {
            *out_u64_4.add(i) = info[i];
        }
    }
    1
}

/// Zero-copy pointer into WASM linear memory for the last emitted fragment's pixel bytes.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_emit_ptr(handle: *const EngineHandle) -> *const u8 {
    if handle.is_null() {
        return core::ptr::null();
    }
    let h = unsafe { &*handle };
    h.latest_emit
        .and_then(|t| h.emits.get(&t))
        .map_or(core::ptr::null(), |e| e.data.bytes().as_ptr())
}

/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_emit_len(handle: *const EngineHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    let h = unsafe { &*handle };
    h.latest_emit
        .and_then(|t| h.emits.get(&t))
        .map_or(0, |e| e.data.bytes().len())
}

/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_emit_rect(handle: *const EngineHandle, out_xywh: *mut u32) -> u64 {
    if handle.is_null() || out_xywh.is_null() {
        return 0;
    }
    let h = unsafe { &*handle };
    let Some(e) = h.latest_emit.and_then(|t| h.emits.get(&t)) else {
        return 0;
    };
    unsafe {
        *out_xywh.add(0) = e.x;
        *out_xywh.add(1) = e.y;
        *out_xywh.add(2) = e.w;
        *out_xywh.add(3) = e.h;
    }
    e.token
}

/// Write [query, tile_id, ifd, tx, ty, row_start, row_count, tile_w, tile_h, format].
/// Native Mesh format 3 (R32UI) carries one aligned little-endian u32 per texel.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_native_strip(handle: *const EngineHandle, out: *mut u32) -> u64 {
    if handle.is_null() || out.is_null() {
        return 0;
    }
    let h = unsafe { &*handle };
    let Some(e) = h.latest_emit.and_then(|t| h.emits.get(&t)) else {
        return 0;
    };
    let Some(words) = e.native_descriptor else {
        return 0;
    };
    unsafe {
        out.cast::<[u32; 10]>().write_unaligned(words);
    }
    e.token
}

/// Number of mosaic display tiles satisfied by current resident GPU textures.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_resident_tiles_skipped(handle: *const EngineHandle) -> u32 {
    unsafe { handle.as_ref() }.map_or(0, |h| {
        h.engine
            .native_stats()
            .resident_tiles_skipped
            .min(u64::from(u32::MAX)) as u32
    })
}

/// Subset of resident skips established by coverage from a higher painter layer.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_resident_hidden_tiles(handle: *const EngineHandle) -> u32 {
    unsafe { handle.as_ref() }.map_or(0, |h| {
        h.engine
            .native_stats()
            .resident_hidden_tiles
            .min(u64::from(u32::MAX)) as u32
    })
}

/// Whether enabling bilinear filtering needs a new camera plan for donor tiles.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_resident_filter_refresh(handle: *const EngineHandle) -> u32 {
    unsafe { handle.as_ref() }.is_some_and(|h| h.engine.native_stats().filter_donors_omitted) as u32
}

/// Bit flag of [`rg_mosaic_draw_flags`]: the mosaic needs the drawable floor.
pub const MOSAIC_NEEDS_DRAW_FLOOR: u32 = 1;
/// Bit flag of [`rg_mosaic_draw_flags`]: its coarse tiles alone leave no hole.
pub const MOSAIC_COARSE_PREVIEW: u32 = 2;

/// Draw constraints of the last published mosaic manifest, as bit flags.
/// [`MOSAIC_NEEDS_DRAW_FLOOR`]: some tile is omitted, or may be cancelled, only
/// by a proof padded in planned camera pixels, so the host must draw at least
/// 1/`rg_geo::MOSAIC_MIN_DRAW_FRACTION` of the planned camera size on each axis.
/// It is conservatively set while the overlap DAG is pending and may clear
/// later for the same manifest, never set again. [`MOSAIC_COARSE_PREVIEW`]:
/// painting only the coarse tiles below that floor leaves no hole where a
/// coarse tile was omitted on fine evidence. A null handle reports the floor.
/// Additive export: hosts that predate it keep the floor unconditionally.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_mosaic_draw_flags(handle: *const EngineHandle) -> u32 {
    unsafe { handle.as_ref() }.map_or(MOSAIC_NEEDS_DRAW_FLOOR, |h| {
        let s = h.engine.native_stats();
        u32::from(s.mosaic_needs_draw_floor) * MOSAIC_NEEDS_DRAW_FLOOR
            | u32::from(s.mosaic_coarse_preview) * MOSAIC_COARSE_PREVIEW
    })
}

/// Write the twelve original live counters, preserving the existing array ABI.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_native_stats(handle: *const EngineHandle, out_u64_12: *mut u64) -> u32 {
    if handle.is_null() || out_u64_12.is_null() {
        return 0;
    }
    let s = unsafe { &*handle }.engine.native_stats();
    let values = [
        s.warp_calls,
        s.warp_px,
        s.proj_points,
        s.tiles_visible,
        s.tiles_scheduled,
        s.strips,
        s.rows,
        s.mesh_verts,
        s.mesh_tris,
        s.max_err_micro_px,
        s.first_strip_bytes_seen,
        s.first_strip_block_len,
    ];
    unsafe {
        out_u64_12.cast::<[u64; 12]>().write_unaligned(values);
    }
    1
}

/// Read completion stats into `out_u64_8`:
/// `[bytes_meta, bytes_blocks, total_planned_bytes, first_emit_bytes, units_emitted, blocks_fetched, http_fetches, peak_arena_bytes]`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_stats(handle: *const EngineHandle, out_u64_8: *mut u64) -> u32 {
    if handle.is_null() || out_u64_8.is_null() {
        return 0;
    }
    let h = unsafe { &*handle };
    let Some(ref s) = h.last_stats else {
        return 0;
    };
    let vals = [
        s.bytes_ingested_metadata,
        s.bytes_ingested_blocks,
        s.total_planned_block_bytes,
        s.first_emit_at_block_bytes.unwrap_or(0),
        s.units_emitted as u64,
        s.blocks_fetched as u64,
        s.http_block_fetches as u64,
        s.peak_arena_bytes as u64,
    ];
    unsafe {
        for (i, &v) in vals.iter().enumerate() {
            *out_u64_8.add(i) = v;
        }
    }
    1
}

/// Set the host's monotonic clock (`performance.now()` in milliseconds). The engine only
/// stamps `QueryStats::timeline` with it; scheduling never reads time.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_set_clock_ms(handle: *mut EngineHandle, now_ms: f64) {
    if handle.is_null() {
        return;
    }
    unsafe { &mut *handle }.engine.set_clock_ms(now_ms);
}

/// Read the last completed query's host-clock milestones into `out_f64_3`:
/// `[first_emit_ms, coarse_coverage_ms, complete_ms]`, each relative to submission and
/// `NaN` when it does not apply or no clock was set.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_timeline(handle: *const EngineHandle, out_f64_3: *mut f64) -> u32 {
    if handle.is_null() || out_f64_3.is_null() {
        return 0;
    }
    let Some(t) = unsafe { &*handle }.last_stats.as_ref().map(|s| s.timeline) else {
        return 0;
    };
    let values =
        [t.first_emit_ms, t.coarse_coverage_ms, t.complete_ms].map(|v| v.unwrap_or(f64::NAN));
    unsafe {
        out_f64_3.cast::<[f64; 3]>().write_unaligned(values);
    }
    1
}

/// Read the last completed query's early-stop counters into `out_u64_6`:
/// `[early_stop_blocks, rows_saved, rows_decoded, fetches_cancelled, bytes_cancelled, partial_refetches]`.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_early_stop(
    handle: *const EngineHandle,
    out_u64_6: *mut u64,
) -> u32 {
    if handle.is_null() || out_u64_6.is_null() {
        return 0;
    }
    let Some(s) = unsafe { &*handle }
        .last_stats
        .as_ref()
        .map(|s| s.early_stop)
    else {
        return 0;
    };
    let values = [
        u64::from(s.early_stop_blocks),
        s.rows_saved,
        s.rows_decoded,
        u64::from(s.fetches_cancelled),
        s.bytes_cancelled,
        u64::from(s.partial_refetches),
    ];
    unsafe {
        out_u64_6.cast::<[u64; 6]>().write_unaligned(values);
    }
    1
}

/// Copy final histogram bin counts (`u32`) into `out_bins` (up to `max_bins`). Returns number of bins written.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_histogram(
    handle: *const EngineHandle,
    out_bins: *mut u32,
    max_bins: usize,
) -> usize {
    if handle.is_null() || out_bins.is_null() {
        return 0;
    }
    let h = unsafe { &*handle };
    let Some(ref s) = h.last_stats else {
        return 0;
    };
    let Some(ref hist) = s.histogram else {
        return 0;
    };
    let n = hist.bins.len().min(max_bins);
    unsafe {
        for i in 0..n {
            *out_bins.add(i) = hist.bins[i].min(u32::MAX as u64) as u32;
        }
    }
    n
}

/// Last completed native viewport. An empty viewport has counts of zero and NaN statistics.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_sketch_summary(
    handle: *const EngineHandle,
    out_f64_10: *mut f64,
) -> u32 {
    let Some(sketch) =
        (unsafe { handle.as_ref() }).and_then(|h| h.last_stats.as_ref()?.sketch.as_ref())
    else {
        return 0;
    };
    if out_f64_10.is_null() {
        return 0;
    }
    let observed = |v| if sketch.valid_count == 0 { f64::NAN } else { v };
    let percentile = |q| sketch.quantile(q).map_or(f64::NAN, f64::from);
    let values = [
        sketch.valid_count as f64,
        sketch.invalid_count as f64,
        observed(sketch.min_val),
        observed(sketch.max_val),
        observed(sketch.mean),
        sketch.stddev(),
        percentile(0.02),
        percentile(0.5),
        percentile(0.98),
        sketch.bucket_count() as f64,
    ];
    unsafe {
        out_f64_10.cast::<[f64; 10]>().write_unaligned(values);
    }
    1
}

/// Copy a re-binned view of the completed sketch into caller-owned aligned u32 storage.
///
/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_sketch_rebin(
    handle: *const EngineHandle,
    vmin: f32,
    vmax: f32,
    out_ptr: *mut u32,
    max_bins: u32,
) -> u32 {
    let Some(sketch) =
        (unsafe { handle.as_ref() }).and_then(|h| h.last_stats.as_ref()?.sketch.as_ref())
    else {
        return 0;
    };
    if out_ptr.is_null() || !out_ptr.is_aligned() || max_bins as usize > isize::MAX as usize / 4 {
        return 0;
    }
    let n = max_bins as usize;
    unsafe { std::ptr::write_bytes(out_ptr, 0, n) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, n) };
    sketch.rebin(vmin, vmax, out);
    max_bins
}

/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_arena_used(handle: *const EngineHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    unsafe { (&*handle).engine.arena_used() }
}

/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_arena_peak(handle: *const EngineHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    unsafe { (&*handle).engine.arena_peak() }
}

/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_error_ptr(handle: *const EngineHandle) -> *const u8 {
    if handle.is_null() {
        return core::ptr::null();
    }
    unsafe { (&*handle).last_error.as_ptr() }
}

/// # Safety
/// Handle pointers must be null or come from `rg_engine_new` (not yet freed); each
/// non-null buffer pointer must be valid for the length the call describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_last_error_len(handle: *const EngineHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    unsafe { (&*handle).last_error.len() }
}

#[cfg(test)]
mod mosaic_ffi_tests {
    use super::*;

    #[test]
    fn mosaic_records_accept_unaligned_host_memory_and_check_counts_before_reading() {
        let handle = rg_engine_new(1 << 20, 16);
        // Force all typed pointers off their natural alignment.
        #[repr(align(8))]
        struct Aligned([u8; 128]);
        let mut storage = Aligned([0; 128]);
        let bytes = &mut storage.0;
        let pairs = 1;
        let counts = 21;
        let bounds = 29;
        let have = 67;
        let ir = 87;
        bytes[pairs..pairs + 16].copy_from_slice(&[7, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 1, 0, 0, 0]);
        bytes[counts..counts + 4].copy_from_slice(&2u32.to_le_bytes());
        for (i, v) in [10f64, 10., 20., 20.].into_iter().enumerate() {
            bytes[bounds + 8 * i..bounds + 8 * i + 8].copy_from_slice(&v.to_le_bytes());
        }
        // IR loads input one. Scene envelope is offscreen.
        bytes[ir..ir + 12].copy_from_slice(&[1, 0, 0, 1, 0, 0, 128, 63, 0, 0, 0, 0]);
        let base = bytes.as_mut_ptr();
        let submit = |n_bindings, count_ptr| {
            // SAFETY: all pointers address `storage`, which outlives the closure.
            unsafe {
                rg_submit_native_mosaic_3857(
                    handle,
                    base.wrapping_add(pairs).cast(),
                    n_bindings,
                    count_ptr,
                    1,
                    base.wrapping_add(bounds).cast(),
                    0.,
                    0.,
                    1.,
                    1.,
                    1,
                    1,
                    base.wrapping_add(ir),
                    12,
                    base.wrapping_add(have).cast(),
                    1,
                )
            }
        };
        let count_ptr = base.wrapping_add(counts).cast();
        assert_ne!(submit(2, count_ptr), 0);
        assert_eq!(unsafe { rg_poll(handle, u64::MAX) }, 6); // empty manifest without metadata GET
        assert_eq!(submit(1, count_ptr), 0);
        assert_eq!(submit(2, std::ptr::null()), 0);
        unsafe { base.add(have).write(1) }; // refers to a scene beyond the end
        assert_eq!(submit(2, count_ptr), 0);
        assert!(unsafe { ffi_bytes(base, usize::MAX, 4) }.is_err());
        unsafe { rg_engine_free(handle) };
    }

    #[test]
    fn abi_version_is_one() {
        assert_eq!(rg_abi_version(), 1);
    }

    #[test]
    fn alloc_rejects_zero_and_oversized_lengths_without_panicking() {
        assert!(rg_alloc(0).is_null());
        assert!(rg_alloc(usize::MAX).is_null());
        assert!(rg_alloc(isize::MAX as usize).is_null());
        let p = rg_alloc(64);
        assert!(!p.is_null());
        // SAFETY: `p` came from `rg_alloc(64)`.
        unsafe { rg_free(p, 64) };
    }

    #[test]
    fn free_null_and_invalid_lengths_are_no_ops() {
        // SAFETY: null pointers are explicitly accepted.
        unsafe {
            rg_free(std::ptr::null_mut(), 0);
            rg_free(std::ptr::null_mut(), usize::MAX);
        }
    }
}
