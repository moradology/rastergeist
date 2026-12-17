//! Thin `cdylib` WASM boundary for Rastergeist: raw `extern "C"` exports, no `wasm-bindgen`,
//! no async runtime.
//!
//! The ABI is two planes:
//!
//! * **Control plane** (everything that is not bulk bytes): [`rg_command`] decodes one
//!   `rg_session::Cmd` from the host's bytes and writes the encoded events back;
//!   [`rg_poll`] advances the session and writes one tagged `PollRecord`. Both return the
//!   number of bytes written, or a negative error code (see [`ERR_REJECTED`] and friends).
//!   Per-query settings (viewport histogram, custom palette) travel inside the submit
//!   command; the handle holds no per-query state.
//! * **Data plane** (zero-copy bulk bytes): `rg_alloc` / `rg_free`, `rg_ingest_bytes`,
//!   `rg_release_frag`, and the fragment / view pointer helpers that expose the bytes a poll
//!   record described.
//!
//! Fragment ownership: every `Emit` / `NativeStrip` record carries a `token`; its bytes are
//! readable through `rg_fragment_ptr` / `rg_fragment_len` until the host calls
//! `rg_release_frag(token)`, exactly once. See the `rg-session` crate docs.

// Exports are called by the host with raw pointers into linear memory; they cannot be `unsafe fn`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod decoder;
pub use decoder::*;

use std::alloc::{Layout, alloc, dealloc};

use rg_core::{FetchId, FragToken, QueryId, WorkBudget};
use rg_session::{Session, SessionConfig, decode_cmd, encode_events};

/// The command was understood but refused; the output holds the UTF-8 message.
pub const ERR_REJECTED: i32 = -1;
/// The command bytes were malformed; the output holds the UTF-8 message.
pub const ERR_BAD_COMMAND: i32 = -2;
/// The output buffer was too small. For `rg_poll` the record stays held by the session:
/// `rg_poll_len` returns its exact size, and the retry with a buffer that large returns that
/// same record. A command had already been applied (size reply buffers for the largest
/// reply: 64 KiB is always enough).
pub const ERR_OUT_TOO_SMALL: i32 = -3;
/// Null handle or invalid FFI buffer.
pub const ERR_BAD_ARGS: i32 = -4;

/// Opaque handle to a Rastergeist `Session` inside WASM linear memory.
pub struct EngineHandle {
    session: Session,
    cursor: Option<(u32, rg_session::CursorExpression)>,
    /// Why the latest `rg_ingest_bytes` was rejected (cleared by the next accepted chunk).
    ingest_error: String,
}

fn hnd<'a>(h: *mut EngineHandle) -> Option<&'a mut EngineHandle> {
    unsafe { h.as_mut() }
}

/// Control-plane/data-plane WASM ABI version (`rg_command`/`rg_poll` v2).
pub const ABI_VERSION: u32 = 6;

/// Return the compiled WASM ABI version so JS hosts detect stale `.wasm` bundles early.
#[unsafe(no_mangle)]
pub extern "C" fn rg_abi_version() -> u32 {
    ABI_VERSION
}

/// Allocate `len` bytes in WASM linear memory (`HEAPU8.set(chunk, ptr)`).
/// Returns null on zero, oversized, or invalid layouts instead of panicking.
#[unsafe(no_mangle)]
pub extern "C" fn rg_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return core::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, 16) else {
        return core::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Free a buffer previously allocated by `rg_alloc`.
/// No-op on null, zero, or invalid layouts.
#[unsafe(no_mangle)]
pub extern "C" fn rg_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let Ok(layout) = Layout::from_size_align(len, 16) else {
        return;
    };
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
        })
        .with_decoder_host_scratch(decoder::HOST_SCRATCH),
        ingest_error: String::new(),
        cursor: None,
    }))
}

/// Destroy an engine handle.
#[unsafe(no_mangle)]
pub extern "C" fn rg_engine_free(handle: *mut EngineHandle) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)) };
    }
}

// Callers supply initialized, readable allocations for the duration of the call. Validate the
// entire range before pointer arithmetic, including the wasm32 linear-memory limit.
unsafe fn ffi_bytes<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], &'static str> {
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

fn out_slice<'a>(ptr: *mut u8, cap: usize) -> Option<&'a mut [u8]> {
    if cap == 0 {
        return Some(&mut []);
    }
    unsafe { ffi_bytes(ptr, cap) }.ok()?;
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, cap) })
}

/// Copy `bytes` into `out`; `ERR_OUT_TOO_SMALL` if they do not fit.
fn write_out(out: &mut [u8], bytes: &[u8]) -> i32 {
    if bytes.len() > out.len() || bytes.len() > i32::MAX as usize {
        return ERR_OUT_TOO_SMALL;
    }
    out[..bytes.len()].copy_from_slice(bytes);
    bytes.len() as i32
}

/// Write a NUL-terminated error message (truncated to `out.len() - 1` bytes; hosts decode it
/// as lossy UTF-8 up to the first NUL) and return `code`. The terminator is always written so
/// stale bytes from an earlier reply in the reused output buffer never leak into the message.
fn write_err(out: &mut [u8], code: i32, msg: &str) -> i32 {
    let Some(cap) = out.len().checked_sub(1) else {
        return code;
    };
    let bytes = msg.as_bytes();
    let n = bytes.iter().take(cap).position(|&b| b == 0).unwrap_or(bytes.len().min(cap));
    out[..n].copy_from_slice(&bytes[..n]);
    out[n] = 0;
    code
}

/// Apply one wire-encoded command (`rg_session::decode_cmd`).
///
/// Returns the number of reply bytes written to `out` (the encoded events, see
/// `rg_session::encode_events`), or a negative `ERR_*` code with the message in `out`.
#[unsafe(no_mangle)]
pub extern "C" fn rg_command(
    handle: *mut EngineHandle,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
) -> i32 {
    let (Some(h), Some(out)) = (hnd(handle), out_slice(out_ptr, out_cap)) else {
        return ERR_BAD_ARGS;
    };
    let Ok(bytes) = (unsafe { ffi_bytes(in_ptr, in_len) }) else {
        return write_err(out, ERR_BAD_ARGS, "invalid FFI buffer");
    };
    let cmd = match decode_cmd(bytes) {
        Ok(cmd) => cmd,
        Err(e) => return write_err(out, ERR_BAD_COMMAND, &e.0),
    };
    let events = h.session.command(cmd);
    match encode_events(&events) {
        Ok(reply) => {
            let written = write_out(out, &reply);
            if written < 0 {
                h.session.requeue_terminals(&events);
            }
            written
        }
        Err(msg) => {
            h.session.requeue_terminals(&events);
            write_err(out, ERR_REJECTED, &msg)
        }
    }
}

/// Advance the session by up to `budget_work` deterministic work units and write one encoded
/// `PollRecord` to `out` (see `rg_session::PollRecord`). Returns its length (always `>= 16`).
/// `budget_bytes` is reserved for a byte budget and currently ignored.
#[unsafe(no_mangle)]
pub extern "C" fn rg_poll(
    handle: *mut EngineHandle,
    _budget_bytes: u64,
    budget_work: u64,
    out_ptr: *mut u8,
    out_cap: usize,
) -> i32 {
    let (Some(h), Some(out)) = (hnd(handle), out_slice(out_ptr, out_cap)) else {
        return ERR_BAD_ARGS;
    };
    // Nothing is consumed unless the record fits: an oversized one stays held by the session.
    let len = h.session.peek_len(WorkBudget(budget_work));
    if len > out.len() || len > i32::MAX as usize {
        return ERR_OUT_TOO_SMALL;
    }
    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    {
        h.session
            .poll(WorkBudget(0))
            .encode_into(out)
            .map_or(ERR_OUT_TOO_SMALL, |n| n as i32)
    }
    #[cfg(not(any(feature = "zonal-stats", feature = "contours")))]
    {
        write_out(out, &h.session.poll(WorkBudget(0)).encode())
    }
}

/// Byte length of the record the next `rg_poll` returns (advancing the engine by up to
/// `budget_work` units if no record is held yet). The record is held by the session, so the
/// host grows its buffer to this size and calls `rg_poll` again for the same record.
#[unsafe(no_mangle)]
pub extern "C" fn rg_poll_len(handle: *mut EngineHandle, budget_work: u64) -> i32 {
    let Some(h) = hnd(handle) else {
        return ERR_BAD_ARGS;
    };
    i32::try_from(h.session.peek_len(WorkBudget(budget_work))).unwrap_or(ERR_BAD_ARGS)
}

/// Feed a chunk of response bytes straight into the engine's streaming decoder (no command
/// encoding on the hot path). Returns `0` on success, `-1` if the engine rejected the bytes.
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
    let Ok(bytes) = (unsafe { ffi_bytes(ptr, len) }) else {
        return -1;
    };
    h.ingest_error.clear();
    if let Err(error) = h.session.ingest_bytes(FetchId(fetch_id), bytes) {
        h.ingest_error = error.to_string();
        return -1;
    }
    0
}

/// Copy the message of the latest rejected `rg_ingest_bytes` into `out` (truncated to
/// `cap`); returns its length (`0` if the last chunk was accepted).
#[unsafe(no_mangle)]
pub extern "C" fn rg_ingest_error(handle: *const EngineHandle, out: *mut u8, cap: usize) -> i32 {
    let (Some(h), Some(out)) = (unsafe { handle.as_ref() }, out_slice(out, cap)) else {
        return 0;
    };
    let n = h.ingest_error.len().min(out.len());
    out[..n].copy_from_slice(&h.ingest_error.as_bytes()[..n]);
    n as i32
}

/// Install one relayed Manifest v4 expression in a cursor-only handle.
#[unsafe(no_mangle)]
pub extern "C" fn rg_cursor_layer(
    handle: *mut EngineHandle,
    query: u32,
    ptr: *const u8,
    len: usize,
) -> i32 {
    let (Some(h), Ok(bytes)) = (hnd(handle), unsafe { ffi_bytes(ptr, len) }) else {
        return ERR_BAD_ARGS;
    };
    let Some(layer) = rg_session::CursorExpression::decode(bytes) else {
        return ERR_REJECTED;
    };
    h.cursor = Some((query, layer));
    0
}

/// Evaluate raw sample words for the installed layer. Writes one packed R32UI
/// word per output and returns the channel count. Buffers may be unaligned.
#[unsafe(no_mangle)]
pub extern "C" fn rg_eval_lane(
    handle: *const EngineHandle,
    query: u32,
    samples: *const u8,
    count: usize,
    out: *mut u8,
    cap: usize,
) -> i32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ERR_BAD_ARGS;
    };
    if count > 256 {
        return ERR_BAD_ARGS;
    }
    let Ok(bytes) = (unsafe { ffi_bytes(samples, count * 4) }) else {
        return ERR_BAD_ARGS;
    };
    let words: Vec<_> = bytes
        .chunks_exact(4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .collect();
    let evaluated = match &h.cursor {
        Some((id, layer)) => (*id == query).then(|| layer.lane(&words)).flatten(),
        None => h.session.eval_lane(QueryId(query), &words),
    };
    let Some(values) = evaluated else {
        return ERR_REJECTED;
    };
    write_lane(&values, out, cap)
}

/// Like rg_eval_lane, but read the delivered native pages. Zero means a miss.
#[unsafe(no_mangle)]
pub extern "C" fn rg_resident_lane(
    handle: *const EngineHandle,
    query: u32,
    scene: u32,
    level: usize,
    x: u32,
    y: u32,
    out: *mut u8,
    cap: usize,
) -> i32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ERR_BAD_ARGS;
    };
    let Some(values) = h.session.resident_lane(QueryId(query), scene, level, x, y) else {
        return 0;
    };
    write_lane(&values, out, cap)
}

fn write_lane(values: &[u32], out: *mut u8, cap: usize) -> i32 {
    if cap < values.len() * 4 {
        return ERR_OUT_TOO_SMALL;
    }
    let Some(dst) = out_slice(out, values.len() * 4) else {
        return ERR_BAD_ARGS;
    };
    for (word, chunk) in values.iter().zip(dst.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    values.len() as i32
}

/// Release an emitted fragment buffer after the host has consumed it (exactly once per
/// `Emit` / `NativeStrip` record).
#[unsafe(no_mangle)]
pub extern "C" fn rg_release_frag(handle: *mut EngineHandle, token: u64) {
    if let Some(h) = hnd(handle) {
        h.session.release_frag(FragToken(token));
    }
}

/// Pointer to the bytes of the unreleased fragment `token` (null if unknown). Valid until
/// `rg_release_frag(token)`; re-read it after any call that may grow WASM memory.
#[unsafe(no_mangle)]
pub extern "C" fn rg_fragment_ptr(handle: *const EngineHandle, token: u64) -> *const u8 {
    unsafe { handle.as_ref() }
        .and_then(|h| h.session.fragment(FragToken(token)))
        .map_or(core::ptr::null(), <[u8]>::as_ptr)
}

/// Byte length of the unreleased fragment `token` (`0` if unknown).
#[unsafe(no_mangle)]
pub extern "C" fn rg_fragment_len(handle: *const EngineHandle, token: u64) -> usize {
    unsafe { handle.as_ref() }
        .and_then(|h| h.session.fragment(FragToken(token)))
        .map_or(0, <[u8]>::len)
}

/// Manifest bytes for a delivered record or a still-queued proposal of `query`.
/// A peek preserves the delivered bytes until the replacement record is consumed.
#[unsafe(no_mangle)]
pub extern "C" fn rg_view_ptr(handle: *const EngineHandle, query: u32) -> *const u8 {
    unsafe { handle.as_ref() }.map_or(core::ptr::null(), |h| {
        h.session.view(QueryId(query)).as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_view_len(handle: *const EngineHandle, query: u32) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |h| h.session.view(QueryId(query)).len())
}

fn key_at(ptr: *const u8) -> Option<rg_core::BlockKey> {
    let bytes = unsafe { ffi_bytes(ptr, 12) }.ok()?;
    let word = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    Some(rg_core::BlockKey {
        source: rg_core::SourceId(word(0)),
        ifd: word(4).try_into().ok()?,
        block_idx: word(8),
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_remote_tee(
    handle: *mut EngineHandle,
    worker: u8,
    epoch: u32,
    fetch: u64,
    key: *const u8,
    generation: u32,
    at: usize,
    ptr: *const u8,
    len: usize,
) -> i32 {
    let (Some(h), Some(key), Ok(bytes)) =
        (hnd(handle), key_at(key), unsafe { ffi_bytes(ptr, len) })
    else {
        return ERR_BAD_ARGS;
    };
    i32::from(h.session.remote_tee(
        worker,
        epoch,
        rg_core::FetchId(fetch),
        key,
        generation,
        at,
        bytes,
    ))
}

fn strip_at(
    worker: u8,
    epoch: u32,
    key: *const u8,
    generation: u32,
    row_start: u32,
) -> Option<rg_session::StripId> {
    Some(rg_session::StripId {
        worker,
        epoch,
        key: key_at(key)?,
        generation,
        row_start,
    })
}

/// Reserve the destination rows of an ordered decoded strip of `len` bytes.
/// Returns `0` after writing the destination address to `out` (one native-endian
/// `usize`), `1` for a stale strip whose slab credit the host returns unused, or
/// a negative error for a malformed strip.
///
/// The host must re-read the memory buffer, write exactly `len` bytes at that
/// address and call [`rg_remote_commit`] with the same arguments before any
/// other export: linear memory may grow, and the destination may move, on any
/// other call. Rows are published only by the commit.
///
/// # Safety
/// If non-null, `handle` must be a live [`EngineHandle`] created by
/// [`rg_engine_new`], `key` must point to 12 readable bytes, and `out` must
/// point to `size_of::<usize>()` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_remote_reserve(
    handle: *mut EngineHandle,
    worker: u32,
    epoch: u32,
    key: *const u8,
    generation: u32,
    row_start: u32,
    len: usize,
    out: *mut u8,
) -> i32 {
    let Some(h) = hnd(handle) else {
        return ERR_BAD_ARGS;
    };
    let Ok(worker) = u8::try_from(worker) else {
        h.session.clear_strip_reservation();
        return ERR_BAD_ARGS;
    };
    let (Some(strip), Some(out)) = (
        strip_at(worker, epoch, key, generation, row_start),
        out_slice(out, size_of::<usize>()),
    ) else {
        h.session.clear_strip_reservation();
        return ERR_BAD_ARGS;
    };
    match h.session.reserve_rows(strip, len) {
        Ok(Some(rows)) => {
            out.copy_from_slice(&(rows.as_mut_ptr() as usize).to_ne_bytes());
            0
        }
        Ok(None) => 1,
        Err(_) => ERR_REJECTED,
    }
}

/// Publish the rows written since the matching [`rg_remote_reserve`]. Worker,
/// epoch, generation, row order, stride and horizon are all checked again.
/// Returns `0` when the rows were accepted and `1` when the strip went stale.
///
/// # Safety
/// If non-null, `handle` must be a live [`EngineHandle`] created by
/// [`rg_engine_new`] and `key` must point to 12 readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_remote_commit(
    handle: *mut EngineHandle,
    worker: u32,
    epoch: u32,
    key: *const u8,
    generation: u32,
    row_start: u32,
    len: usize,
) -> i32 {
    let Some(h) = hnd(handle) else {
        return ERR_BAD_ARGS;
    };
    let Ok(worker) = u8::try_from(worker) else {
        h.session.clear_strip_reservation();
        return ERR_BAD_ARGS;
    };
    let Some(strip) = strip_at(worker, epoch, key, generation, row_start) else {
        h.session.clear_strip_reservation();
        return ERR_BAD_ARGS;
    };
    match h.session.commit_rows(strip, len) {
        Ok(true) => 0,
        Ok(false) => 1,
        Err(_) => ERR_REJECTED,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_set_bitmap_upload(h: *mut EngineHandle, on: i32) {
    if let Some(h) = hnd(h) {
        h.session.set_bitmap_upload(on != 0);
    }
}

/// Describe the eligible physical tile, or acknowledge a synchronous upload with
/// commit=1. Epoch, query and decoder generation are validated in both calls.
#[unsafe(no_mangle)]
pub extern "C" fn rg_bitmap_tile(
    h: *mut EngineHandle,
    query: u32,
    key: *const u8,
    generation: u32,
    epoch: u32,
    out: *mut u8,
    commit: u32,
) -> i32 {
    let (Some(h), Some(key)) = (hnd(h), key_at(key)) else {
        return ERR_BAD_ARGS;
    };
    if commit == 1 {
        return i32::from(
            h.session
                .finish_bitmap(QueryId(query), key, generation, epoch),
        );
    }
    let Some(out) = out_slice(out, 44) else {
        return ERR_BAD_ARGS;
    };
    let Some(target) = h
        .session
        .bitmap_target(QueryId(query), key, generation, epoch)
    else {
        return 0;
    };
    for (dst, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(target) {
        *dst = word.to_le_bytes();
    }
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_set_external_jpeg(h: *mut EngineHandle, on: i32) {
    if let Some(h) = hnd(h) {
        h.session.set_external_jpeg(on != 0);
    }
}
/// Synchronous planner-worker decoder time for the decoded tier's refetch-cost model.
#[unsafe(no_mangle)]
pub extern "C" fn rg_observe_decode_us(h: *mut EngineHandle, id: u64, bytes: u32, micros: f64) {
    if let Some(h) = hnd(h) {
        h.session.observe_decode_us(FetchId(id), bytes, micros);
    }
}

/// Copy the current source validator into the host scratch buffer.
#[unsafe(no_mangle)]
pub extern "C" fn rg_fetch_validator(
    h: *mut EngineHandle,
    id: u64,
    out: *mut u8,
    cap: usize,
) -> i32 {
    let Some(v) = hnd(h).and_then(|h| h.session.fetch_validator(FetchId(id))) else {
        return 0;
    };
    out_slice(out, cap).map_or(ERR_BAD_ARGS, |out| write_out(out, v.as_bytes()))
}

/// Parent `SourceId` for an interned child object (e.g. a Zarr chunk), or `0` if none.
#[unsafe(no_mangle)]
pub extern "C" fn rg_source_parent(h: *const EngineHandle, source: u32) -> u32 {
    unsafe { h.as_ref() }
        .and_then(|h| h.session.source_parent(rg_core::SourceId(source)))
        .map_or(0, |s| s.0)
}

/// Whether this range is for source discovery rather than block data.
#[unsafe(no_mangle)]
pub extern "C" fn rg_fetch_is_metadata(h: *mut EngineHandle, id: u64) -> i32 {
    i32::from(hnd(h).is_some_and(|h| h.session.fetch_is_metadata(FetchId(id))))
}

/// Current transport priority, including promotion and release of shared prefixes.
/// -1 means the engine already discarded the GET, 0 normal, 1 speculative.
#[unsafe(no_mangle)]
pub extern "C" fn rg_fetch_class(h: *mut EngineHandle, id: u64) -> i32 {
    match hnd(h).and_then(|h| h.session.fetch_class(FetchId(id))) {
        None => -1,
        Some(rg_session::FetchClass::Foreground) => 0,
        Some(rg_session::FetchClass::Speculative) => 1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_planner_budget(h: *mut EngineHandle) -> usize {
    hnd(h).map_or(0, |h| h.session.planner_budget())
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_decode_epoch(h: *mut EngineHandle) -> u32 {
    hnd(h).map_or(0, |h| h.session.decode_epoch())
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_decode_backlog(h: *mut EngineHandle) -> i32 {
    i32::from(hnd(h).is_some_and(|h| h.session.decode_backlog()))
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_activate_decoder(
    h: *mut EngineHandle,
    worker: u8,
    budget: usize,
    slab: u32,
    slabs: u16,
    rows: u16,
) -> i32 {
    i32::from(hnd(h).is_some_and(|h| {
        h.session
            .activate_decoder(worker, budget, slab, slabs, rows)
    }))
}
use rg_session::DecodeAttachment;
fn attachment<'a>(h: *const EngineHandle) -> Option<&'a DecodeAttachment> {
    unsafe { h.as_ref() }?.session.decode_attachment()
}
fn blob<'a>(h: *const EngineHandle) -> &'a [u8] {
    match attachment(h) {
        Some(DecodeAttachment::Descriptor { bytes, .. } | DecodeAttachment::Jpeg { bytes, .. }) => {
            bytes
        }
        None => &[],
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_action_blob_ptr(h: *const EngineHandle) -> *const u8 {
    blob(h).as_ptr()
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_action_blob_len(h: *const EngineHandle) -> usize {
    blob(h).len()
}

/// Write [width,height,spp,photometric] or [source,ifd,table_ptr,table_len]
/// for the indexed attachment. Returns zero once all entries have been read.
#[unsafe(no_mangle)]
pub extern "C" fn rg_action_info(h: *const EngineHandle, index: usize, out: *mut u8) -> i32 {
    let Some(out) = out_slice(out, 16) else {
        return ERR_BAD_ARGS;
    };
    let job = attachment(h);
    let words = match job {
        Some(DecodeAttachment::Descriptor { tables, .. }) => match tables.get(index) {
            Some((s, ifd, b)) => [
                s.0,
                u32::from(*ifd),
                b.as_ptr() as usize as u32,
                b.len() as u32,
            ],
            None => return 0,
        },
        Some(DecodeAttachment::Jpeg { spec, .. }) if index == 0 => [
            spec.width,
            spec.height,
            spec.samples_per_pixel().into(),
            spec.interpretation.legacy_code().into(),
        ],
        _ => return 0,
    };
    for (dst, word) in out.chunks_exact_mut(4).zip(words) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    // 2 requests local zune for an unsupported SOF, precision or sampling layout.
    if matches!(job,Some(a @ DecodeAttachment::Jpeg{..}) if !a.native_jpeg_supported()) {
        2
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_err_nul_terminates_over_stale_output() {
        let mut out = *b"https://stale.invalid/a.tif?sig=SECRET";
        assert_eq!(write_err(&mut out, ERR_BAD_COMMAND, "bad"), ERR_BAD_COMMAND);
        assert_eq!(&out[..4], b"bad\0");
        let mut small = [0xffu8; 4];
        write_err(&mut small, ERR_REJECTED, "too long message");
        assert_eq!(&small, b"too\0");
        let mut empty: [u8; 0] = [];
        assert_eq!(write_err(&mut empty, ERR_REJECTED, "x"), ERR_REJECTED);
    }
    use rg_session::{Cmd, Payload, PollRecord, PollTag, Submit, encode_cmd};

    /// `Ok(reply)` or `Err((code, message))`.
    fn command(handle: *mut EngineHandle, cmd: &Cmd) -> Result<Vec<u8>, (i32, String)> {
        let bytes = encode_cmd(cmd);
        let mut out = vec![0u8; 4096];
        let n = rg_command(
            handle,
            bytes.as_ptr(),
            bytes.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        if n < 0 {
            let len = out.iter().position(|&b| b == 0).unwrap_or(out.len());
            return Err((n, String::from_utf8_lossy(&out[..len]).into_owned()));
        }
        out.truncate(n as usize);
        Ok(out)
    }

    fn poll(handle: *mut EngineHandle, cap: usize) -> Result<PollRecord, i32> {
        let mut out = vec![0u8; cap];
        let n = rg_poll(handle, 0, u64::MAX, out.as_mut_ptr(), out.len());
        if n < 0 {
            return Err(n);
        }
        let (record, used) = PollRecord::decode(&out[..n as usize]).unwrap();
        assert_eq!(used, n as usize);
        Ok(record)
    }

    fn query_of(reply: &[u8]) -> u32 {
        // First record: tag, len, then `query` (Submitted).
        assert_eq!(u32::from_le_bytes(reply[0..4].try_into().unwrap()), 1);
        u32::from_le_bytes(reply[8..12].try_into().unwrap())
    }

    fn single_band() -> Submit {
        Submit::SingleBand {
            source: 0,
            ifd: 0,
            band: 0,
            window: [0, 0, 1, 1],
            vmin: 0.0,
            vmax: 1.0,
            ramp: 0,
        }
    }

    #[test]
    fn cache_only_point_stack_accepts_1024_and_returns_eight_words_per_scene() {
        let handle = rg_engine_new(1 << 20, 8);
        let n = rg_session::MAX_SERIES_SCENES;
        let stack = |n| Submit::PointSeries {
            bindings: (0..n).map(|i| (i, 0)).collect(),
            counts: None,
            n_scenes: n,
            x: 0.,
            y: 0.,
            level: u32::MAX,
            ir: vec![1, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0],
        };
        let bytes = encode_cmd(&Cmd::InspectStack {
            stack: stack(n),
            scene_values: vec![],
        });
        let mut reply = vec![0u8; 16 + 64 * n as usize];
        let len = rg_command(
            handle,
            bytes.as_ptr(),
            bytes.len(),
            reply.as_mut_ptr(),
            reply.len(),
        );
        assert_eq!(len as usize, reply.len());
        assert_eq!(reply[0..4], 4u32.to_le_bytes());
        assert_eq!(reply[8..12], n.to_le_bytes());
        assert_eq!(reply[12..16], 0u32.to_le_bytes());
        for (i, record) in reply[16..].chunks_exact(64).enumerate() {
            assert_eq!(record[0..8], (i as f64).to_le_bytes());
            assert_eq!(record[56..64], 4f64.to_le_bytes());
        }
        assert_eq!(poll(handle, 128).unwrap().tag, PollTag::Idle);
        let err = command(handle, &Cmd::Submit(stack(n + 1))).unwrap_err();
        assert_eq!(err.0, ERR_REJECTED);
        rg_engine_free(handle);
    }

    #[test]
    fn mosaic_submit_checks_sizes_and_surfaces_validation_errors() {
        let h = rg_engine_new(1 << 20, 16);
        let mosaic = |n_bindings: usize, counts: Option<Vec<u32>>| {
            Cmd::Submit(Submit::NativeMosaic {
                bindings: (0..n_bindings as u32).map(|i| (7 + i, i)).collect(),
                counts,
                n_scenes: 1,
                envelopes: Some(vec![[10., 10., 20., 20.]]),
                bounds: [0., 0., 1., 1.],
                width: 1,
                height: 1,
                // IR loads input one; the scene envelope is offscreen.
                ir: vec![1, 0, 0, 1, 0, 0, 128, 63, 0, 0, 0, 0],
            })
        };
        let q = query_of(&command(h, &mosaic(2, Some(vec![2]))).unwrap());
        assert_ne!(q, 0);
        // The empty manifest arrives without a metadata GET.
        let record = poll(h, 4096).unwrap();
        assert_eq!((record.tag, record.query), (PollTag::NativeView, q));
        for bad in [
            mosaic(1, Some(vec![1])), // the expression needs two inputs
            mosaic(2, None),          // default counts bind one input per scene
        ] {
            let (code, msg) = command(h, &bad).unwrap_err();
            assert_eq!(code, ERR_REJECTED, "{msg}");
        }
        rg_engine_free(h);
    }

    #[test]
    fn reject_messages_are_per_command_and_malformed_bytes_are_refused() {
        let h = rg_engine_new(1 << 20, 16);
        let ir = |ir: Vec<u8>| {
            Cmd::Submit(Submit::Ir {
                sources: None,
                num_inputs: 1,
                ifd: 0,
                window: [0, 0, 1, 1],
                vmin: 0.0,
                vmax: 1.0,
                ramp: 0,
                ir,
            })
        };
        let (code, msg) = command(h, &ir(vec![0xff; 3])).unwrap_err();
        assert_eq!(code, ERR_REJECTED);
        assert!(msg.starts_with("IR compile error"), "{msg}");
        assert_eq!(
            command(h, &ir(vec![])).unwrap_err().1,
            "empty expression IR"
        );
        // A successful submission is unaffected by the earlier rejections.
        assert_ne!(
            query_of(&command(h, &Cmd::Submit(single_band())).unwrap()),
            0
        );

        let mut out = [0u8; 64];
        let n = rg_command(h, [0xee, 0, 0, 0].as_ptr(), 4, out.as_mut_ptr(), out.len());
        assert_eq!(n, ERR_BAD_COMMAND);
        assert_eq!(
            rg_command(std::ptr::null_mut(), [].as_ptr(), 0, out.as_mut_ptr(), 64),
            ERR_BAD_ARGS
        );
        rg_engine_free(h);
    }

    #[test]
    fn remote_reserve_and_commit_reject_bad_pointers_and_unreserved_strips() {
        let h = rg_engine_new(1 << 20, 16);
        let key = [0u8; 12];
        let mut out = [0xa5u8; size_of::<usize>()];
        let null = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                rg_remote_reserve(null, 0, 1, key.as_ptr(), 1, 0, 4, out.as_mut_ptr()),
                ERR_BAD_ARGS
            );
            assert_eq!(
                rg_remote_reserve(h, 0, 1, std::ptr::null(), 1, 0, 4, out.as_mut_ptr()),
                ERR_BAD_ARGS
            );
            assert_eq!(
                rg_remote_reserve(h, 0, 1, key.as_ptr(), 1, 0, 4, null.cast()),
                ERR_BAD_ARGS
            );
            assert_eq!(
                rg_remote_reserve(h, 511, 1, key.as_ptr(), 1, 0, 4, out.as_mut_ptr()),
                ERR_BAD_ARGS
            );
            assert_eq!(
                rg_remote_commit(null, 0, 1, key.as_ptr(), 1, 0, 4),
                ERR_BAD_ARGS
            );
            assert_eq!(
                rg_remote_commit(h, 0, 1, std::ptr::null(), 1, 0, 4),
                ERR_BAD_ARGS
            );
            assert_eq!(
                rg_remote_commit(h, 511, 1, key.as_ptr(), 1, 0, 4),
                ERR_BAD_ARGS
            );
            // No block is live: the strip is stale, lends no address and cannot be committed.
            let epoch = rg_decode_epoch(h);
            assert_eq!(
                rg_remote_reserve(h, 0, epoch, key.as_ptr(), 1, 0, 4, out.as_mut_ptr()),
                1
            );
            assert_eq!(out, [0xa5; size_of::<usize>()]);
            assert_eq!(
                rg_remote_commit(h, 0, epoch, key.as_ptr(), 1, 0, 4),
                ERR_REJECTED
            );
        }
        rg_engine_free(h);
    }

    #[test]
    fn abi_version_and_alloc_edge_cases() {
        assert_eq!(rg_abi_version(), ABI_VERSION);
        assert!(rg_alloc(0).is_null());
        assert!(rg_alloc(usize::MAX).is_null());
        rg_free(core::ptr::null_mut(), 0);
        rg_free(core::ptr::null_mut(), 16);
        rg_free(core::ptr::dangling_mut::<u8>(), usize::MAX);
        let p = rg_alloc(64);
        assert!(!p.is_null());
        rg_free(p, 64);
    }

    #[test]
    fn oversized_poll_record_grows_the_buffer_without_zombie_or_replay() {
        let h = rg_engine_new(1 << 20, 16);
        command(h, &Cmd::Submit(single_band())).unwrap();
        // Every record is at least 16 bytes, so an 8-byte buffer never fits one: nothing is
        // consumed, and the exact size is reported.
        let mut tiny = [0u8; 8];
        assert_eq!(
            rg_poll(h, 0, u64::MAX, tiny.as_mut_ptr(), 8),
            ERR_OUT_TOO_SMALL
        );
        let need = rg_poll_len(h, u64::MAX);
        assert!(need >= 16);
        assert_eq!(
            rg_poll(h, 0, u64::MAX, tiny.as_mut_ptr(), 8),
            ERR_OUT_TOO_SMALL
        );
        // A command between the attempts does not disturb the held record.
        command(h, &Cmd::SetClockMs(1.0)).unwrap();
        let first = poll(h, need as usize).unwrap();
        assert_ne!(first.tag, PollTag::Idle);
        assert!(matches!(
            first.payload,
            Payload::Fetch { .. } | Payload::Failed { .. }
        ));
        // Consumed exactly once: the next poll is a new record, not a replay.
        let second = poll(h, 4096).unwrap();
        assert_ne!(
            (second.tag, format!("{:?}", second.payload)),
            (first.tag, format!("{:?}", first.payload))
        );
        rg_engine_free(h);
    }

    #[test]
    fn source_parent_exposes_zarr_parent_and_zero_for_roots() {
        let h = rg_engine_new(1 << 20, 16);
        let reply = command(
            h,
            &Cmd::ResolveSource {
                url: "https://example.com/store.zarr".into(),
                revision: "\"r1\"".into(),
            },
        )
        .unwrap();
        let root = u32::from_le_bytes(reply[8..12].try_into().unwrap());
        assert_ne!(root, 0);
        assert_eq!(rg_source_parent(h, root), 0);
        assert_eq!(rg_source_parent(h, 9999), 0);
        assert_eq!(rg_source_parent(std::ptr::null(), root), 0);
        rg_engine_free(h);
    }

    #[test]
    fn undersized_command_buffer_and_release_frag_preserve_terminal_events() {
        let h = rg_engine_new(1 << 20, 16);
        let q = query_of(&command(h, &Cmd::Submit(single_band())).unwrap());
        let cancel_bytes = encode_cmd(&Cmd::Cancel(QueryId(q)));
        // An 8-byte buffer cannot fit an EV_TERMINAL record (28 bytes), so rg_command fails
        // with ERR_OUT_TOO_SMALL and must requeue the terminal event.
        let mut tiny = [0u8; 8];
        assert_eq!(
            rg_command(
                h,
                cancel_bytes.as_ptr(),
                cancel_bytes.len(),
                tiny.as_mut_ptr(),
                tiny.len(),
            ),
            ERR_OUT_TOO_SMALL
        );
        // `rg_release_frag` must not drain or discard the requeued terminal event.
        rg_release_frag(h, 0);

        // The next normal command delivers the requeued `EV_TERMINAL` (tag = 2) for `q`.
        let reply = command(h, &Cmd::SetClockMs(1.0)).unwrap();
        assert_eq!(reply.len(), 28);
        assert_eq!(u32::from_le_bytes(reply[0..4].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(reply[8..12].try_into().unwrap()), q);
        // Subsequent command has no duplicate terminal.
        assert!(command(h, &Cmd::SetClockMs(2.0)).unwrap().is_empty());
        rg_engine_free(h);
    }

    #[cfg(not(feature = "pixel-grid"))]
    #[test]
    fn pixel_grid_commands_rejected_without_feature() {
        let h = rg_engine_new(1 << 20, 16);
        let mut out = [0u8; 128];
        // Op 80 (InspectPixel) -> ERR_BAD_COMMAND when pixel-grid is not compiled in.
        let mut inspect_pixel = Vec::new();
        inspect_pixel.extend_from_slice(&80u32.to_le_bytes());
        inspect_pixel.extend_from_slice(&1.5f64.to_le_bytes());
        inspect_pixel.extend_from_slice(&2.5f64.to_le_bytes());
        let n = rg_command(
            h,
            inspect_pixel.as_ptr(),
            inspect_pixel.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!(n, ERR_BAD_COMMAND);
        // Submit kind 14 (PixelCamera) -> ERR_BAD_COMMAND when pixel-grid is not compiled in.
        let mut submit_pixel = Vec::new();
        submit_pixel.extend_from_slice(&16u32.to_le_bytes()); // op = Submit
        submit_pixel.extend_from_slice(&0u32.to_le_bytes()); // hist_bins
        submit_pixel.extend_from_slice(&0f32.to_le_bytes()); // hist_min
        submit_pixel.extend_from_slice(&0f32.to_le_bytes()); // hist_max
        submit_pixel.extend_from_slice(&0u32.to_le_bytes()); // palette len
        submit_pixel.extend_from_slice(&0u32.to_le_bytes()); // flags
        submit_pixel.extend_from_slice(&14u32.to_le_bytes()); // submit kind = PixelCamera
        let n = rg_command(
            h,
            submit_pixel.as_ptr(),
            submit_pixel.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!(n, ERR_BAD_COMMAND);
        rg_engine_free(h);
    }

    #[cfg(feature = "pixel-grid")]
    #[test]
    fn pixel_grid_capability_validation_and_inspect_roundtrip() {
        assert_eq!(rg_target_capabilities(), 0b11);
        let h = rg_engine_new(1 << 20, 16);
        let ir = vec![1, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0];
        // Invalid bounds/dimensions rejected cleanly.
        for bad in [
            Submit::PixelCamera {
                bindings: vec![(1, 0)],
                bounds: [10.0, 0.0, 5.0, 10.0],
                width: 64,
                height: 64,
                ir: ir.clone(),
            },
            Submit::PixelCamera {
                bindings: vec![(1, 0)],
                bounds: [0.0, 0.0, 10.0, 10.0],
                width: 0,
                height: 64,
                ir: ir.clone(),
            },
            Submit::PixelCamera {
                bindings: vec![],
                bounds: [0.0, 0.0, 10.0, 10.0],
                width: 64,
                height: 64,
                ir: ir.clone(),
            },
        ] {
            let (code, _) = command(h, &Cmd::Submit(bad)).unwrap_err();
            assert_eq!(code, ERR_REJECTED);
        }
        // Valid submission returns a QueryId.
        let q = query_of(
            &command(
                h,
                &Cmd::Submit(Submit::PixelCamera {
                    bindings: vec![(1, 0)],
                    bounds: [0.0, 0.0, 64.0, 64.0],
                    width: 64,
                    height: 64,
                    ir,
                }),
            )
            .unwrap(),
        );
        assert_ne!(q, 0);
        // InspectPixel before any blocks are resident returns empty EV_INSPECTED (tag 3, len 0).
        let reply = command(h, &Cmd::InspectPixel { u: 1.5, v: 2.5 }).unwrap();
        assert_eq!(reply.len(), 8);
        assert_eq!(u32::from_le_bytes(reply[0..4].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(reply[4..8].try_into().unwrap()), 0);
        rg_engine_free(h);
    }
}

/// Optional ABI 6 extensions. Bit 0 enables zonal statistics, bit 1 vector extraction,
/// bit 2 spatial stencils.
#[cfg(any(feature = "zonal-stats", feature = "contours", feature = "stencils"))]
#[unsafe(no_mangle)]
pub extern "C" fn rg_analysis_features() -> u32 {
    u32::from(cfg!(feature = "zonal-stats"))
        | (u32::from(cfg!(feature = "contours")) << 1)
        | (u32::from(cfg!(feature = "stencils")) << 2)
}

/// Bit 0: bounded whole GET records.
/// Bit 1: Kerchunk source declaration (cmd 77).
/// Bit 2: Icechunk source declaration (cmd 78).
/// Bit 3: Resumable virtual metadata and conditional response headers (cmd 79).
#[unsafe(no_mangle)]
pub extern "C" fn rg_source_capabilities() -> u32 {
    #[cfg(feature = "format-virtual-zarr")]
    {
        1 | (1 << 1) | (1 << 2) | (1 << 3)
    }
    #[cfg(not(feature = "format-virtual-zarr"))]
    {
        1
    }
}

/// Optional target grid capabilities. Bit 0: WebMercator3857. Bit 1: PixelGrid2D.
#[cfg(feature = "pixel-grid")]
#[unsafe(no_mangle)]
pub extern "C" fn rg_target_capabilities() -> u32 {
    1 | (u32::from(cfg!(feature = "pixel-grid")) << 1)
}
