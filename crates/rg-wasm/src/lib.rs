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

use std::alloc::{Layout, alloc, dealloc};

use rg_core::{FetchId, FragToken, QueryId, WorkBudget};
use rg_session::{Cmd, Event, Session, SessionConfig, decode_cmd, encode_events};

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
pub const ABI_VERSION: u32 = 3;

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
        }),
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

/// Write an error message (truncated to fit; hosts decode it as lossy UTF-8) and return `code`.
fn write_err(out: &mut [u8], code: i32, msg: &str) -> i32 {
    let n = msg.len().min(out.len());
    out[..n].copy_from_slice(&msg.as_bytes()[..n]);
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
    match encode_events(&h.session.command(cmd)) {
        Ok(reply) => write_out(out, &reply),
        Err(msg) => write_err(out, ERR_REJECTED, &msg),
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
    write_out(out, &h.session.poll(WorkBudget(0)).encode())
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
    let cmd = Cmd::IngestBytes {
        fetch: FetchId(fetch_id),
        bytes: bytes.to_vec(),
    };
    h.ingest_error.clear();
    for event in h.session.command(cmd) {
        if let Event::Rejected { error } = event {
            h.ingest_error = error;
            return -1;
        }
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
        h.session.command(Cmd::ReleaseFrag(FragToken(token)));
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

#[cfg(test)]
mod tests {
    use super::*;
    use rg_session::{Payload, PollRecord, PollTag, Submit, encode_cmd};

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
}
