//! Thin `cdylib` WASM boundary for Rastergeist: raw `extern "C"` exports, no `wasm-bindgen`,
//! no async runtime. Every export marshals its raw arguments into an `rg_session::Cmd`
//! (or `Session::poll`) and marshals the typed result back into the legacy integer codes
//! and out-pointers, so the JS host is unchanged.

use std::alloc::{Layout, alloc, dealloc};

use rg_core::{FetchId, FragToken, QueryId, SourceId, WorkBudget};
use rg_session::{Cmd, Event, Payload, PollTag, Session, SessionConfig, Submit};

/// Opaque handle to a Rastergeist `Session` inside WASM linear memory.
pub struct EngineHandle {
    session: Session,
    cursor: Cursor,
}

/// Where the legacy "last ..." accessors point. Holds only descriptors of what the latest
/// poll/command returned; all bytes and per-query results live in the `Session`.
#[derive(Default)]
struct Cursor {
    error: String,
    fetch: Option<[u64; 4]>,
    poll_query: u32,
    /// Query whose completion stats the `rg_last_*` stat accessors read.
    done: Option<QueryId>,
    inspect_scene: u32,
    emit: Option<EmitInfo>,
}

struct EmitInfo {
    token: u64,
    /// `[x, y, w, h]`
    rect: [u32; 4],
    /// `[query, tile_id, ifd, tx, ty, row_start, row_count, tile_w, tile_h, format]`
    strip: Option<[u32; 10]>,
}

impl EngineHandle {
    /// Every `rg_submit_*` entry point calls this first, so a later read never observes an
    /// earlier query's result.
    fn begin_submit(&mut self) {
        self.cursor.error.clear();
        self.cursor.done = None;
        self.cursor.inspect_scene = 0;
        self.cursor.poll_query = 0;
    }

    fn reject(&mut self, msg: impl Into<String>) -> u32 {
        self.cursor.error = msg.into();
        0
    }

    fn submit(&mut self, submit: Submit) -> u32 {
        let mut query = 0;
        for event in self.session.command(Cmd::Submit(submit)) {
            match event {
                Event::Submitted { query: q, .. } => query = q.0,
                Event::Rejected { error } => return self.reject(error),
                _ => {}
            }
        }
        query
    }

    /// Apply a host-I/O command; `-1` (and `last_error`) if the session rejected it.
    fn io(&mut self, cmd: Cmd) -> i32 {
        for event in self.session.command(cmd) {
            if let Event::Rejected { error } = event {
                self.cursor.error = error;
                return -1;
            }
        }
        0
    }
}

fn hnd<'a>(h: *mut EngineHandle) -> Option<&'a mut EngineHandle> {
    unsafe { h.as_mut() }
}

/// Allocate `len` bytes in WASM linear memory for JS chunk ingest (`HEAPU8.set(chunk, ptr)`).
#[unsafe(no_mangle)]
pub extern "C" fn rg_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return core::ptr::null_mut();
    }
    let layout = Layout::from_size_align(len, 16).unwrap();
    unsafe { alloc(layout) }
}

/// Free a buffer previously allocated by `rg_alloc`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let layout = Layout::from_size_align(len, 16).unwrap();
    unsafe { dealloc(ptr, layout) };
}

/// Create a new `Session` with the specified `arena_bytes` ceiling and `streaming_band_rows`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_engine_new(arena_bytes: usize, streaming_band_rows: u32) -> *mut EngineHandle {
    Box::into_raw(Box::new(EngineHandle {
        session: Session::new(SessionConfig {
            arena_bytes,
            streaming_band_rows,
            ..SessionConfig::default()
        }),
        cursor: Cursor::default(),
    }))
}

/// Destroy an `Engine` handle.
#[unsafe(no_mangle)]
pub extern "C" fn rg_engine_free(handle: *mut EngineHandle) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)) };
    }
}

/// Update the arena budget and streaming row-band height on a persistent `Engine`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_set_budget(
    handle: *mut EngineHandle,
    arena_bytes: usize,
    streaming_band_rows: u32,
) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::SetBudget {
            arena_bytes,
            streaming_band_rows,
        });
    }
}

/// Cancel the active query on a persistent `Engine`, keeping completed blocks warm in cache.
#[unsafe(no_mangle)]
pub extern "C" fn rg_cancel_active(handle: *mut EngineHandle) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::CancelActive);
    }
}

/// Detach query output and apply the engine-wide speculative drain limit.
#[unsafe(no_mangle)]
pub extern "C" fn rg_supersede_active(handle: *mut EngineHandle) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::SupersedeActive);
    }
}

/// Install a custom 256×4 RGBA8 discrete palette on `handle` (selected via `ramp_kind = 6`).
/// Passing null or `len != 1024` clears the custom palette and returns `0`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_set_custom_palette(
    handle: *mut EngineHandle,
    ptr: *const u8,
    len: usize,
) -> u32 {
    let Some(h) = hnd(handle) else {
        return 0;
    };
    if ptr.is_null() || len != 1024 {
        h.session.command(Cmd::SetCustomPalette(None));
        return 0;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, 1024) }.to_vec();
    h.session.command(Cmd::SetCustomPalette(Some(bytes)));
    1024
}

/// Write the 256 RGBA8 LUT entries for continuous ramps (0=Gray, 1=NDVI, 2=Viridis, 3=Magma)
/// or discrete categorical palettes (4=NLCD, 5=ESA WorldCover).
#[unsafe(no_mangle)]
pub extern "C" fn rg_ramp_lut(kind: u32, out_ptr: *mut u8) -> u32 {
    let Some(lut) = rg_session::ramp_lut(kind) else {
        return 0;
    };
    if out_ptr.is_null() {
        return 0;
    }
    unsafe { out_ptr.cast::<[u8; 1024]>().write(lut) };
    1024
}

/// Associate a source with an origin and update the shared pool's transport.
/// `connections = 0` selects multiplexed HTTP/2+. Positive values set the HTTP/1
/// connection limit. The current manual or adaptive coalescing policy is preserved.
#[unsafe(no_mangle)]
pub extern "C" fn rg_set_transport(
    handle: *mut EngineHandle,
    source: u32,
    origin: u32,
    connections: u32,
) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::SetTransport {
            source: SourceId(source),
            origin,
            connections,
        });
    }
}

/// Submit RTT and monotonic body timestamps (integer milliseconds) for a network response.
#[unsafe(no_mangle)]
pub extern "C" fn rg_observe_fetch(
    handle: *mut EngineHandle,
    fetch_id: u64,
    rtt_ms: u32,
    start_ms: u64,
    end_ms: u64,
) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::ObserveFetch {
            fetch: FetchId(fetch_id),
            rtt_ms,
            start_ms,
            end_ms,
        });
    }
}

/// Resume adaptive coalescing using the registered transports and learned timings.
#[unsafe(no_mangle)]
pub extern "C" fn rg_use_adaptive_coalescing(handle: *mut EngineHandle) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::UseAdaptiveCoalescing);
    }
}

/// Tune range coalescing, concurrency, and header probe size for HTTP/1.1 vs HTTP/2+ transports.
#[unsafe(no_mangle)]
pub extern "C" fn rg_set_coalescing(
    handle: *mut EngineHandle,
    max_gap_bytes: u64,
    max_span_bytes: u64,
    max_inflight: u32,
    header_probe_bytes: u64,
) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::SetCoalescing {
            max_gap_bytes,
            max_span_bytes,
            max_inflight,
            header_probe_bytes,
        });
    }
}

/// Select the tail budget for a physical GET once its transport is known.
#[unsafe(no_mangle)]
pub extern "C" fn rg_set_fetch_transport(handle: *mut EngineHandle, id: u64, multiplexed: bool) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::SetFetchTransport {
            fetch: FetchId(id),
            multiplexed,
        });
    }
}

/// Enable or disable speculative background reads for the whole engine.
#[unsafe(no_mangle)]
pub extern "C" fn rg_set_draining_enabled(handle: *mut EngineHandle, enabled: bool) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::SetDrainingEnabled(enabled));
    }
}

// ---- marshalling helpers -----------------------------------------------------------------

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

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f64> + '_ {
    bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
}

/// `count` u32 words at `ptr`; `None` for a null/invalid pointer with `count > 0`.
fn read_words(ptr: *const u32, count: usize) -> Option<Vec<u32>> {
    Some(words(unsafe { ffi_bytes(ptr.cast(), count, 4) }.ok()?).collect())
}

/// IR bytes; a null pointer or zero length is the empty IR, which the session rejects.
fn read_ir(ptr: *const u8, len: usize) -> Vec<u8> {
    if ptr.is_null() {
        return Vec::new();
    }
    unsafe { ffi_bytes(ptr, len, 1) }.map_or_else(|_| Vec::new(), <[u8]>::to_vec)
}

/// `(source, band)` pairs. Null or more than 256 pairs yield an empty list, which the
/// session rejects with the legacy message.
fn read_bindings(ptr: *const u32, n: u32) -> Vec<(u32, u32)> {
    if ptr.is_null() || n > 256 {
        return Vec::new();
    }
    read_words(ptr, n as usize * 2)
        .unwrap_or_default()
        .chunks_exact(2)
        .map(|p| (p[0], p[1]))
        .collect()
}

fn read_have3(ptr: *const u32, n: u32) -> Option<Vec<[u32; 3]>> {
    let w = read_words(ptr, (n as usize).checked_mul(3)?)?;
    Some(w.chunks_exact(3).map(|k| [k[0], k[1], k[2]]).collect())
}

fn read_rgb_ir(
    r: (*const u8, usize),
    g: (*const u8, usize),
    b: (*const u8, usize),
) -> [Vec<u8>; 3] {
    [read_ir(r.0, r.1), read_ir(g.0, g.1), read_ir(b.0, b.1)]
}

// ---- submits -----------------------------------------------------------------------------

/// Submit a single-band streaming query (`ramp_kind`: 0=Gray, 1=RdYlGn, 2=Viridis, 3=Magma).
#[unsafe(no_mangle)]
pub extern "C" fn rg_submit_single_band(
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
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    h.submit(Submit::SingleBand {
        source: source_id,
        ifd,
        band,
        window: [x0, y0, x1, y1],
        vmin,
        vmax,
        ramp: ramp_kind,
    })
}

/// Submit an arbitrary expression compiled from compact binary IR (`rg_expr::Program::compile_ir`).
/// `source_ids_ptr` points to `num_inputs` `u32` stable `SourceId`s (if null, falls back to `0..num_inputs`).
/// Returns `QueryId` (`> 0`) on success, or `0` on compile error (inspectable via `rg_last_error_*`).
#[unsafe(no_mangle)]
pub extern "C" fn rg_submit_ir(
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
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    let sources = if source_ids_ptr.is_null() {
        None
    } else {
        match read_words(source_ids_ptr, num_inputs as usize) {
            Some(ids) => Some(ids),
            None => return h.reject("invalid FFI buffer"),
        }
    };
    h.submit(Submit::Ir {
        sources,
        num_inputs,
        ifd,
        window: [x0, y0, x1, y1],
        vmin,
        vmax,
        ramp: ramp_kind,
        ir: read_ir(ir_ptr, ir_len),
    })
}

/// Submit a 2-band separate-COG normalized difference query: `(b1 - b0) / (b1 + b0)`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_submit_ndvi(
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
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    h.submit(Submit::Ndvi {
        src_a,
        src_b,
        ifd,
        window: [x0, y0, x1, y1],
        vmin,
        vmax,
        ramp: ramp_kind,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_set_native_gpu_budget(handle: *mut EngineHandle, bytes: u32) {
    if let Some(h) = hnd(handle) {
        h.session
            .command(Cmd::SetNativeGpuBudget(u64::from(bytes)));
    }
}

/// Configure viewport analytics for subsequent native camera submissions.
#[unsafe(no_mangle)]
pub extern "C" fn rg_set_native_histogram(
    handle: *mut EngineHandle,
    min: f32,
    max: f32,
    num_bins: u32,
) {
    if let Some(h) = hnd(handle) {
        h.session
            .command(Cmd::SetNativeHistogram { min, max, num_bins });
    }
}

/// Submit native TIFF tiles for a Mercator camera. Bindings are (source,band)
/// pairs. Resident keys are (primary IFD,tx,ty) triples scoped to this layer.
#[unsafe(no_mangle)]
pub extern "C" fn rg_submit_native_3857(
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
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    let Some(have) = read_have3(have, n_have) else {
        return h.reject("invalid native bindings, expression or resident list");
    };
    h.submit(Submit::NativeCamera {
        bindings: read_bindings(bindings, n),
        bounds: [min_x, min_y, max_x, max_y],
        width,
        height,
        ir: read_ir(ir, ir_len),
        have,
    })
}

/// Native mosaic over painter-ordered scenes (bottom to top). `bindings` are
/// flat (source, band) pairs grouped by each scene's input count; null counts
/// select one binding per scene. A null envelope pointer or a four-NaN record
/// means unknown Mercator bounds. Resident records are [scene, IFD, tx, ty].
/// Scalar expressions only (RGB mosaics are rejected by the client).
/// Viewport analytics follow `rg_set_native_histogram`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn rg_submit_native_mosaic_3857(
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
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    // Sizes bound every read below; the session re-validates the contents.
    if !(1..=256).contains(&n_scenes) || n_bindings > n_scenes * 256 {
        return h.reject("invalid mosaic size");
    }
    let marshal = || -> Result<Submit, &'static str> {
        let counts = if counts.is_null() {
            None
        } else {
            Some(words(unsafe { ffi_bytes(counts.cast(), n_scenes as usize, 4) }?).collect())
        };
        let bindings = unsafe { ffi_bytes(bindings.cast(), n_bindings as usize, 8) }?
            .chunks_exact(8)
            .map(|pair| {
                let mut w = words(pair);
                (w.next().unwrap(), w.next().unwrap())
            })
            .collect();
        let envelopes = if envelopes.is_null() {
            None
        } else {
            let bytes = unsafe { ffi_bytes(envelopes.cast(), n_scenes as usize, 32) }?;
            Some(
                bytes
                    .chunks_exact(32)
                    .map(|b| {
                        let mut c = floats(b);
                        std::array::from_fn(|_| c.next().unwrap())
                    })
                    .collect(),
            )
        };
        let have = unsafe { ffi_bytes(have.cast(), n_have as usize, 16) }?
            .chunks_exact(16)
            .map(|k| {
                let mut w = words(k);
                std::array::from_fn(|_| w.next().unwrap())
            })
            .collect();
        Ok(Submit::NativeMosaic {
            bindings,
            counts,
            n_scenes,
            envelopes,
            bounds: [min_x, min_y, max_x, max_y],
            width,
            height,
            ir: unsafe { ffi_bytes(ir, ir_len, 1) }?.to_vec(),
            have,
        })
    };
    match marshal() {
        Ok(submit) => h.submit(submit),
        Err(e) => h.reject(e),
    }
}

/// Submit 3-channel True-Color RGB native TIFF tiles (`PixelFormat::Rgba8`) for a Mercator camera.
/// Bindings are `(source, band)` pairs. Resident records are `[primary IFD, tx, ty]` words.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn rg_submit_native_3857_rgb(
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
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    let Some(have) = read_have3(have, n_have) else {
        return h.reject("invalid native RGB bindings or resident list");
    };
    h.submit(Submit::NativeCameraRgb {
        bindings: read_bindings(bindings, n),
        bounds: [min_x, min_y, max_x, max_y],
        width,
        height,
        ir: read_rgb_ir((ir_r, ir_r_len), (ir_g, ir_g_len), (ir_b, ir_b_len)),
        vmin,
        vmax,
        gamma,
        have,
    })
}

/// Submit a 3-channel True-Color RGB reprojected Web Mercator (`EPSG:3857`) viewport query.
/// Bindings are `(source, band)` pairs.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn rg_submit_viewport_3857_rgb(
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
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    h.submit(Submit::ViewportRgb {
        bindings: read_bindings(bindings, n),
        bounds: [min_x, min_y, max_x, max_y],
        width,
        height,
        resample: resample_mode,
        ir: read_rgb_ir((ir_r, ir_r_len), (ir_g, ir_g_len), (ir_b, ir_b_len)),
        vmin,
        vmax,
        gamma,
    })
}

/// Query-local tile IDs safe to retain when interrupting a partial generation.
#[unsafe(no_mangle)]
pub extern "C" fn rg_native_completed_tiles(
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
    for id in h.session.completed_native_tiles().into_iter().take(cap) {
        unsafe {
            out.add(count).write(id);
        }
        count += 1;
    }
    count
}

/// Manifest storage remains valid until the next native view or engine destruction.
#[unsafe(no_mangle)]
pub extern "C" fn rg_native_view_ptr(handle: *const EngineHandle) -> *const u8 {
    unsafe { handle.as_ref() }.map_or(std::ptr::null(), |h| h.session.view().as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_native_view_len(handle: *const EngineHandle) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |h| h.session.view().len())
}

/// Load only the TIFF headers of `n` sources (`u32` IDs at `source_ids_ptr`), fetching no pixel
/// blocks. Cancels the active query. Poll until `3 = Done` (or a negative failure code), then read
/// each footprint with `rg_source_bounds_3857`. Returns the probe `QueryId`, or `0` on bad arguments.
#[unsafe(no_mangle)]
pub extern "C" fn rg_submit_probe(
    handle: *mut EngineHandle,
    source_ids_ptr: *const u32,
    n: u32,
) -> u32 {
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    // Out-of-range counts are rejected by the session without reading the buffer.
    let sources = if source_ids_ptr.is_null() || n > 256 {
        Vec::new()
    } else {
        read_words(source_ids_ptr, n as usize).unwrap_or_default()
    };
    h.submit(Submit::Probe { sources })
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
#[unsafe(no_mangle)]
pub extern "C" fn rg_source_bounds_3857(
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
    let Some(bounds) = h.session.source_bounds_3857(SourceId(source_id)) else {
        return 0;
    };
    unsafe { out_f64_6.cast::<[f64; 6]>().write_unaligned(bounds) };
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
#[unsafe(no_mangle)]
pub extern "C" fn rg_inspect_3857(
    handle: *mut EngineHandle,
    x_3857: f64,
    y_3857: f64,
    out_f64_10: *mut f64,
) -> u32 {
    let Some(h) = hnd(handle) else {
        return 0;
    };
    if out_f64_10.is_null() {
        return 0;
    }
    for event in h.session.command(Cmd::Inspect {
        x: x_3857,
        y: y_3857,
    }) {
        if let Event::Inspected(Some(hit)) = event {
            h.cursor.inspect_scene = hit.scene;
            unsafe { out_f64_10.cast::<[f64; 10]>().write_unaligned(hit.values) };
            return if hit.rgb { 2 } else { 1 };
        }
    }
    0
}

/// Painter index of the mosaic scene behind the last successful `rg_inspect_3857`
/// (0 for a single layer).
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_inspect_scene(handle: *const EngineHandle) -> u32 {
    unsafe { handle.as_ref() }.map_or(0, |h| h.cursor.inspect_scene)
}

/// Submit a continuous Web Mercator (`EPSG:3857`) reprojected viewport query with automatic
/// cross-CRS overview selection (`IfdChoice::Auto`) and binary IR expression.
/// `resample_mode`: `0 = Nearest`, `1 = Bilinear`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_submit_viewport_3857(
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

/// Band-aware viewport submission. A null bands pointer selects band zero in each source.
#[unsafe(no_mangle)]
pub extern "C" fn rg_submit_viewport_3857_with_bands(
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
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    let sources = if source_ids_ptr.is_null() {
        Vec::new()
    } else {
        match read_words(source_ids_ptr, num_inputs as usize) {
            Some(ids) => ids,
            None => return h.reject("invalid FFI buffer"),
        }
    };
    let bands = if bands_ptr.is_null() {
        None
    } else {
        match read_words(bands_ptr, sources.len()) {
            Some(b) => Some(b),
            None => return h.reject("invalid FFI buffer"),
        }
    };
    h.submit(Submit::Viewport {
        sources,
        bands,
        bounds: [min_x, min_y, max_x, max_y],
        width,
        height,
        resample: resample_mode,
        vmin,
        vmax,
        ramp: ramp_kind,
        ir: read_ir(ir_ptr, ir_len),
    })
}

/// Submit a standard Web Mercator XYZ/TMS tile (`z/x/y`, `tms_flip = 1` for bottom-origin TMS).
#[unsafe(no_mangle)]
pub extern "C" fn rg_submit_xyz_tile(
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
    let Some(h) = hnd(handle) else {
        return 0;
    };
    h.begin_submit();
    let sources = if source_ids_ptr.is_null() {
        Vec::new()
    } else {
        match read_words(source_ids_ptr, num_inputs as usize) {
            Some(ids) => ids,
            None => return h.reject("invalid FFI buffer"),
        }
    };
    h.submit(Submit::XyzTile {
        sources,
        z,
        x,
        y,
        tms_flip: tms_flip != 0,
        tile_size,
        resample: resample_mode,
        vmin,
        vmax,
        ramp: ramp_kind,
        ir: read_ir(ir_ptr, ir_len),
    })
}

/// Read the resolved IFD index chosen by the planner for the last completed query.
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_resolved_ifd(handle: *const EngineHandle) -> u32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    h.cursor
        .done
        .and_then(|q| h.session.resolved_ifd(q))
        .unwrap_or(0)
}

/// Validate HTTP response headers (`status`, `range_start`, `has_range_start`).
/// Returns `0` if accepted, `-1` if rejected.
#[unsafe(no_mangle)]
pub extern "C" fn rg_response_begin(
    handle: *mut EngineHandle,
    fetch_id: u64,
    status: u32,
    has_range_start: u32,
    range_start: u64,
) -> i32 {
    let Some(h) = hnd(handle) else {
        return -1;
    };
    h.io(Cmd::ResponseBegin {
        fetch: FetchId(fetch_id),
        status,
        range_start: (has_range_start != 0).then_some(range_start),
    })
}

/// Ingest a chunk of bytes from a `ReadableStream` directly into the engine's streaming decoder.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub extern "C" fn rg_ingest_bytes(
    handle: *mut EngineHandle,
    fetch_id: u64,
    ptr: *const u8,
    len: usize,
) -> i32 {
    let Some(h) = hnd(handle) else {
        return -1;
    };
    if ptr.is_null() && len > 0 {
        return -1;
    }
    let bytes = if len == 0 {
        Vec::new()
    } else {
        unsafe { core::slice::from_raw_parts(ptr, len) }.to_vec()
    };
    h.io(Cmd::IngestBytes {
        fetch: FetchId(fetch_id),
        bytes,
    })
}

/// Number of bytes at the current fetch cursor attributable to the active query.
#[unsafe(no_mangle)]
pub extern "C" fn rg_foreground_bytes(handle: *const EngineHandle, id: u64, len: usize) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |h| h.session.foreground_bytes(FetchId(id), len))
}

/// Signal fetch completion (`ok != 0`) or failure (`ok == 0`).
#[unsafe(no_mangle)]
pub extern "C" fn rg_fetch_end(handle: *mut EngineHandle, fetch_id: u64, ok: u32) {
    if let Some(h) = hnd(handle) {
        h.session.command(Cmd::FetchEnd {
            fetch: FetchId(fetch_id),
            ok: ok != 0,
        });
    }
}

/// Fail an in-flight fetch with a host-supplied UTF-8 reason (for example a
/// header or idle-body timeout), so the query's error names the actual cause
/// instead of the generic `host fetch failed`. Invalid UTF-8 is replaced.
#[unsafe(no_mangle)]
pub extern "C" fn rg_fetch_fail(
    handle: *mut EngineHandle,
    fetch_id: u64,
    msg: *const u8,
    len: usize,
) {
    let Some(h) = hnd(handle) else {
        return;
    };
    let reason = unsafe { ffi_bytes(msg, len, 1) }
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();
    h.session.command(Cmd::FetchFail {
        fetch: FetchId(fetch_id),
        reason,
    });
}

/// Release an emitted fragment buffer after rendering completes, recycling its backing Vec
/// back into the engine's fragment buffer pool.
#[unsafe(no_mangle)]
pub extern "C" fn rg_release_frag(handle: *mut EngineHandle, token: u64) {
    let Some(h) = hnd(handle) else {
        return;
    };
    if h.cursor.emit.as_ref().is_some_and(|e| e.token == token) {
        h.cursor.emit = None;
    }
    h.session.command(Cmd::ReleaseFrag(FragToken(token)));
}

/// Poll the engine by up to `work_budget` deterministic units.
/// Return codes: `0 = Idle`, `1 = Fetch`, `2 = Emit`, `3 = Done`, `4 = Yield`, `5 = Cancel`, `6 = NativeView`, `7 = NativeStrip`, `-1 = Failed`, `-2 = GridMismatch`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_poll(handle: *mut EngineHandle, work_budget: u64) -> i32 {
    let Some(h) = hnd(handle) else {
        return -1;
    };
    let record = h.session.poll(WorkBudget(work_budget));
    let c = &mut h.cursor;
    match record.payload {
        Payload::Fetch {
            id,
            source,
            offset,
            len,
        } => c.fetch = Some([id, u64::from(source), offset, len]),
        Payload::CancelFetch { id } => c.fetch = Some([id, 0, 0, 0]),
        Payload::NativeView { .. } => c.poll_query = record.query,
        Payload::Emit {
            rect, token, ..
        } => {
            c.poll_query = record.query;
            c.emit = Some(EmitInfo {
                token,
                rect,
                strip: None,
            });
        }
        Payload::NativeStrip {
            tile_id,
            ifd,
            tx,
            ty,
            row_start,
            row_count,
            tile_w,
            tile_h,
            format,
            token,
            ..
        } => {
            c.poll_query = record.query;
            c.emit = Some(EmitInfo {
                token,
                rect: [0, row_start, tile_w, row_count],
                strip: Some([
                    record.query,
                    tile_id,
                    ifd,
                    tx,
                    ty,
                    row_start,
                    row_count,
                    tile_w,
                    tile_h,
                    format,
                ]),
            });
        }
        Payload::Done(_) => {
            c.poll_query = record.query;
            c.done = Some(QueryId(record.query));
        }
        Payload::Failed { message } => {
            c.poll_query = record.query;
            c.error = message;
        }
        Payload::None => {}
    }
    debug_assert!(PollTag::from_code(record.tag.code()).is_some());
    record.tag.code()
}

/// `QueryId` of the latest `NativeView`, `Emit`, `NativeStrip`, `Done` or failure reported by
/// `rg_poll`. Returns `0` if there has been none since the last submission.
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_poll_query(handle: *const EngineHandle) -> u32 {
    unsafe { handle.as_ref() }.map_or(0, |h| h.cursor.poll_query)
}

/// Read the last `Fetch` (or `Cancel`) descriptor into `out_u64_4`: `[fetch_id, source_id, offset, len]`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_fetch_info(handle: *const EngineHandle, out_u64_4: *mut u64) -> u32 {
    if handle.is_null() || out_u64_4.is_null() {
        return 0;
    }
    let h = unsafe { &*handle };
    let Some(info) = h.cursor.fetch else {
        return 0;
    };
    unsafe {
        for i in 0..4 {
            *out_u64_4.add(i) = info[i];
        }
    }
    1
}

fn latest_fragment(h: &EngineHandle) -> Option<(&EmitInfo, &[u8])> {
    let e = h.cursor.emit.as_ref()?;
    Some((e, h.session.fragment(FragToken(e.token))?))
}

/// Zero-copy pointer into WASM linear memory for the last emitted fragment's pixel bytes.
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_emit_ptr(handle: *const EngineHandle) -> *const u8 {
    unsafe { handle.as_ref() }
        .and_then(latest_fragment)
        .map_or(core::ptr::null(), |(_, b)| b.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_last_emit_len(handle: *const EngineHandle) -> usize {
    unsafe { handle.as_ref() }
        .and_then(latest_fragment)
        .map_or(0, |(_, b)| b.len())
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_last_emit_rect(handle: *const EngineHandle, out_xywh: *mut u32) -> u64 {
    if out_xywh.is_null() {
        return 0;
    }
    let Some((e, _)) = unsafe { handle.as_ref() }.and_then(latest_fragment) else {
        return 0;
    };
    unsafe { out_xywh.cast::<[u32; 4]>().write_unaligned(e.rect) };
    e.token
}

/// Write [query, tile_id, ifd, tx, ty, row_start, row_count, tile_w, tile_h, format].
/// Native Mesh format 3 (R32UI) carries one aligned little-endian u32 per texel.
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_native_strip(handle: *const EngineHandle, out: *mut u32) -> u64 {
    if out.is_null() {
        return 0;
    }
    let Some((e, _)) = unsafe { handle.as_ref() }.and_then(latest_fragment) else {
        return 0;
    };
    let Some(words) = e.strip else {
        return 0;
    };
    unsafe { out.cast::<[u32; 10]>().write_unaligned(words) };
    e.token
}

/// Write the twelve live counters in NativeStats declaration order.
#[unsafe(no_mangle)]
pub extern "C" fn rg_native_stats(handle: *const EngineHandle, out_u64_12: *mut u64) -> u32 {
    if handle.is_null() || out_u64_12.is_null() {
        return 0;
    }
    let values = unsafe { &*handle }.session.native_stats();
    unsafe { out_u64_12.cast::<[u64; 12]>().write_unaligned(values) };
    1
}

/// Read completion stats into `out_u64_8`:
/// `[bytes_meta, bytes_blocks, total_planned_bytes, first_emit_bytes, units_emitted, blocks_fetched, http_fetches, peak_arena_bytes]`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_stats(handle: *const EngineHandle, out_u64_8: *mut u64) -> u32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    if out_u64_8.is_null() {
        return 0;
    }
    let Some(vals) = h.cursor.done.and_then(|q| h.session.counters(q)) else {
        return 0;
    };
    unsafe {
        for (i, &v) in vals.iter().enumerate() {
            *out_u64_8.add(i) = v;
        }
    }
    1
}

/// Copy final histogram bin counts (`u32`) into `out_bins` (up to `max_bins`). Returns number of bins written.
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_histogram(
    handle: *const EngineHandle,
    out_bins: *mut u32,
    max_bins: usize,
) -> usize {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    if out_bins.is_null() {
        return 0;
    }
    let Some(bins) = h.cursor.done.and_then(|q| h.session.histogram(q)) else {
        return 0;
    };
    let n = bins.len().min(max_bins);
    unsafe {
        for (i, &b) in bins.iter().take(n).enumerate() {
            *out_bins.add(i) = b;
        }
    }
    n
}

/// Last completed native viewport. An empty viewport has counts of zero and NaN statistics.
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_sketch_summary(handle: *const EngineHandle, out_f64_10: *mut f64) -> u32 {
    let Some(values) = (unsafe { handle.as_ref() })
        .and_then(|h| h.session.sketch_summary(h.cursor.done?))
    else {
        return 0;
    };
    if out_f64_10.is_null() {
        return 0;
    }
    unsafe { out_f64_10.cast::<[f64; 10]>().write_unaligned(values) };
    1
}

/// Copy a re-binned view of the completed sketch into caller-owned aligned u32 storage.
#[unsafe(no_mangle)]
pub extern "C" fn rg_last_sketch_rebin(
    handle: *const EngineHandle,
    vmin: f32,
    vmax: f32,
    out_ptr: *mut u32,
    max_bins: u32,
) -> u32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    let Some(query) = h.cursor.done else {
        return 0;
    };
    if out_ptr.is_null() || !out_ptr.is_aligned() || max_bins as usize > isize::MAX as usize / 4 {
        return 0;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, max_bins as usize) };
    if h.session.sketch_rebin(query, vmin, vmax, out) {
        max_bins
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_arena_used(handle: *const EngineHandle) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |h| h.session.arena_used())
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_arena_peak(handle: *const EngineHandle) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |h| h.session.arena_peak())
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_last_error_ptr(handle: *const EngineHandle) -> *const u8 {
    unsafe { handle.as_ref() }.map_or(core::ptr::null(), |h| h.cursor.error.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_last_error_len(handle: *const EngineHandle) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |h| h.cursor.error.len())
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
        };
        let count_ptr = base.wrapping_add(counts).cast();
        let qid = submit(2, count_ptr);
        assert_ne!(qid, 0);
        assert_eq!(rg_last_poll_query(handle), 0);
        assert_eq!(rg_poll(handle, u64::MAX), 6); // empty manifest without metadata GET
        assert_eq!(rg_last_poll_query(handle), qid);
        assert_eq!(submit(1, count_ptr), 0);
        assert_eq!(submit(2, std::ptr::null()), 0);
        unsafe { base.add(have).write(1) }; // refers to a scene beyond the end
        assert_eq!(submit(2, count_ptr), 0);
        assert!(unsafe { ffi_bytes(base, usize::MAX, 4) }.is_err());
        rg_engine_free(handle);
    }
}

#[cfg(test)]
mod mailbox_tests {
    use super::*;

    fn last_error(handle: *const EngineHandle) -> String {
        let (ptr, len) = (rg_last_error_ptr(handle), rg_last_error_len(handle));
        String::from_utf8(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()).unwrap()
    }

    #[test]
    fn empty_ir_submit_reports_its_own_error_not_the_previous_querys() {
        let handle = rg_engine_new(1 << 20, 16);
        let junk = [0xffu8; 3];
        let submit_ir = |ptr: *const u8, len| {
            rg_submit_ir(handle, std::ptr::null(), 1, 0, 0, 0, 1, 1, 0., 1., 0, ptr, len)
        };
        let submit_viewport = |ptr: *const u8, len| {
            rg_submit_viewport_3857(
                handle, std::ptr::null(), 0, 0., 0., 1., 1., 1, 1, 0, 0., 1., 0, ptr, len,
            )
        };
        for submit in [&submit_ir as &dyn Fn(*const u8, usize) -> u32, &submit_viewport] {
            for (ptr, len) in [(std::ptr::null(), 3), (junk.as_ptr(), 0)] {
                assert_eq!(submit(junk.as_ptr(), junk.len()), 0);
                assert!(last_error(handle).starts_with("IR compile error"));
                assert_eq!(submit(ptr, len), 0);
                assert_eq!(last_error(handle), "empty expression IR");
            }
        }
        // A successful submission leaves no error behind.
        assert_ne!(rg_submit_single_band(handle, 0, 0, 0, 0, 0, 1, 1, 0., 1., 0), 0);
        assert_eq!(last_error(handle), "");
        rg_engine_free(handle);
    }
}
