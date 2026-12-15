//! Decoder data plane. A strip view is borrowed until ack. The host copies
//! it synchronously before making any other call on the same decoder.
use super::{ERR_BAD_ARGS, ERR_REJECTED, ffi_bytes, key_at, out_slice};
use rg_core::{BlockKey, FetchId, SourceId};
use rg_decode::{BlockEnd, DecodeError, DecodeWorker, Event};
use rg_transport::ResponseMeta;

// The host owns its input buffer and 80 bytes of event/key scratch in addition
// to the actor's private staging for a partially consumed compressed chunk.
pub(super) const HOST_SCRATCH: usize = rg_decode::STAGING_BYTES + 80;
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_used(d: *mut DecHandle) -> usize {
    handle(d).map_or(0, |d| d.actor.used())
}

pub struct DecHandle {
    actor: DecodeWorker,
    view_fetch: Option<FetchId>,
    ack: Option<(BlockKey, u32, u32)>,
    jpeg: Vec<u8>,
    view: (*const u8, usize),
}
fn handle<'a>(d: *mut DecHandle) -> Option<&'a mut DecHandle> {
    unsafe { d.as_mut() }
}
fn bytes<'a>(p: *const u8, n: usize) -> Option<&'a [u8]> {
    unsafe { ffi_bytes(p, n) }.ok()
}
fn status<T, E>(r: Result<T, E>) -> i32 {
    if r.is_ok() { 0 } else { ERR_REJECTED }
}

#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_new(budget: usize, window_rows: u16) -> *mut DecHandle {
    Box::into_raw(Box::new(DecHandle {
        actor: DecodeWorker::with_budget(budget.saturating_sub(HOST_SCRATCH))
            .with_window_limit(window_rows),
        view_fetch: None,
        ack: None,
        jpeg: Vec::new(),
        view: (std::ptr::null(), 0),
    }))
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_free(d: *mut DecHandle) {
    if !d.is_null() {
        unsafe { drop(Box::from_raw(d)) }
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_tables(
    d: *mut DecHandle,
    source: u32,
    ifd: u16,
    p: *const u8,
    n: usize,
) -> i32 {
    let (Some(d), Some(b)) = (handle(d), bytes(p, n)) else {
        return ERR_BAD_ARGS;
    };
    status(d.actor.register_tables(SourceId(source), ifd, b.to_vec()))
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_begin(d: *mut DecHandle, p: *const u8, n: usize) -> i64 {
    let (Some(d), Some(b)) = (handle(d), bytes(p, n)) else {
        return -1;
    };
    d.actor.begin_fetch(b).map_or(-1, |id| id.0 as i64)
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_response(
    d: *mut DecHandle,
    id: u64,
    code: u16,
    total: u64,
    start: u64,
    end: u64,
    has_len: bool,
    len: u64,
    val: *const u8,
    n: usize,
) -> i32 {
    let (Some(d), Some(b)) = (handle(d), bytes(val, n)) else {
        return ERR_BAD_ARGS;
    };
    let Ok(v) = std::str::from_utf8(b) else {
        return ERR_BAD_ARGS;
    };
    status(d.actor.response_begin(
        FetchId(id),
        &ResponseMeta {
            status: code,
            content_range_start: Some(start),
            content_range_end_inclusive: Some(end),
            content_length: has_len.then_some(len),
            complete_length: (total != 0).then_some(total),
            validator: (!v.is_empty()).then(|| v.to_owned()),
        },
    ))
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_ingest(d: *mut DecHandle, id: u64, p: *const u8, n: usize) -> i32 {
    let (Some(d), Some(b)) = (handle(d), bytes(p, n)) else {
        return ERR_BAD_ARGS;
    };
    match d.actor.ingest(FetchId(id), b) {
        Ok(()) => 0,
        Err(DecodeError::WouldOverrun) => 1,
        Err(_) => ERR_REJECTED,
    }
}
/// Header of 16 little-endian u32s. Words 0..2 hold the fetch id,
/// 2..5 key, 5 generation, 6 first row, 7 row count, 8 block end,
/// 9..13 JPEG spec, and 14..16 the absolute progress cursor.
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_next(d: *mut DecHandle, room: usize, out: *mut u8) -> i32 {
    let (Some(d), Some(dst)) = (handle(d), out_slice(out, 64)) else {
        return ERR_BAD_ARGS;
    };
    if d.ack.is_some() || !d.jpeg.is_empty() {
        return ERR_REJECTED;
    }
    let mut words = [0u32; 16];
    let mut identity = |key: BlockKey, g: u32| {
        words[2..6].copy_from_slice(&[key.source.0, key.ifd.into(), key.block_idx, g]);
    };
    let (kind, fetch) = match d.actor.next_event(room) {
        None => return 0,
        Some(Event::Strip {
            fetch,
            key,
            generation,
            rows,
            bytes,
        }) => {
            identity(key, generation);
            words[6] = rows.start;
            words[7] = rows.end - rows.start;
            d.ack = Some((key, generation, rows.end));
            d.view = (bytes.as_ptr(), bytes.len());
            (1, fetch)
        }
        Some(Event::External {
            fetch,
            key,
            generation,
            spliced,
            spec,
        }) => {
            identity(key, generation);
            words[9..13].copy_from_slice(&[
                spec.width,
                spec.height,
                spec.samples_per_pixel().into(),
                spec.interpretation.legacy_code().into(),
            ]);
            d.jpeg = spliced;
            d.view = (d.jpeg.as_ptr(), d.jpeg.len());
            (2, fetch)
        }
        Some(Event::Block {
            fetch,
            key,
            generation,
            kind,
        }) => {
            identity(key, generation);
            let (end, rows) = match kind {
                BlockEnd::Settled { rows } => (0, rows),
                BlockEnd::Stopped { rows } => (1, rows),
                BlockEnd::Failed => (2, 0),
                BlockEnd::NeedsLocal => (3, 0),
            };
            words[8] = end;
            words[7] = rows;
            (3, fetch)
        }
        Some(Event::Progress { fetch, cursor }) => {
            words[14] = cursor as u32;
            words[15] = (cursor >> 32) as u32;
            (4, fetch)
        }
    };
    d.view_fetch = (kind <= 2).then_some(fetch);
    words[0] = fetch.0 as u32;
    words[1] = (fetch.0 >> 32) as u32;
    dst.copy_from_slice(words.map(u32::to_le_bytes).as_flattened());
    kind
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_rows_ptr(d: *const DecHandle) -> *const u8 {
    unsafe { d.as_ref() }.map_or(std::ptr::null(), |d| d.view.0)
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_rows_len(d: *const DecHandle) -> usize {
    unsafe { d.as_ref() }.map_or(0, |d| d.view.1)
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_ack(d: *mut DecHandle) {
    if let Some(d) = handle(d) {
        d.jpeg = Vec::new();
        d.view_fetch = None;
        d.view = (std::ptr::null(), 0);
        if let Some((k, g, r)) = d.ack.take() {
            d.actor.ack_rows(k, g, r)
        }
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_extend(d: *mut DecHandle, key: *const u8, g: u32, stop: u32) -> i32 {
    let (Some(d), Some(k)) = (handle(d), key_at(key)) else {
        return ERR_BAD_ARGS;
    };
    i32::from(
        !d.actor
            .extend_stop_row(k, g, (stop != u32::MAX).then_some(stop)),
    )
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_cancel(d: *mut DecHandle, id: u64) -> u64 {
    let Some(d) = handle(d) else { return 0 };
    let freed = d.actor.cancel(FetchId(id));
    if d.view_fetch == Some(FetchId(id)) {
        d.view_fetch = None;
        d.view = (std::ptr::null(), 0);
        d.jpeg = Vec::new();
        d.ack = None;
    }
    freed as u64
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_end(d: *mut DecHandle, id: u64, ok: i32) -> i32 {
    handle(d).map_or(ERR_BAD_ARGS, |d| {
        status(d.actor.fetch_end(FetchId(id), ok != 0))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_reset(d: *mut DecHandle, epoch: u32) {
    if let Some(d) = handle(d) {
        d.actor.reset(epoch);
        d.ack = None;
        d.jpeg = Vec::new();
        d.view_fetch = None;
        d.view = (std::ptr::null(), 0);
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_reserved(d: *mut DecHandle) -> usize {
    handle(d).map_or(0, |d| d.actor.reserved())
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_fallback_zune(d: *mut DecHandle, key: *const u8, g: u32) -> i32 {
    let (Some(d), Some(k)) = (handle(d), key_at(key)) else {
        return ERR_BAD_ARGS;
    };
    status(d.actor.fallback_zune(k, g))
}
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_external_done(d: *mut DecHandle, key: *const u8, g: u32) -> i32 {
    let (Some(d), Some(k)) = (handle(d), key_at(key)) else {
        return ERR_BAD_ARGS;
    };
    status(d.actor.external_exported(k, g))
}

fn neighbor(pixel: usize, count: usize) -> usize {
    if pixel.is_multiple_of(2) {
        (pixel / 2).saturating_sub(1)
    } else {
        (pixel / 2 + 1).min(count - 1)
    }
}
/// Packed Y, Cb, Cr planes, full-range JPEG with centered chroma siting.
#[unsafe(no_mangle)]
pub extern "C" fn rg_dec_ycbcr_to_rgb(
    p: *const u8,
    layout: u32,
    w: usize,
    h: usize,
    dst: *mut u8,
) -> i32 {
    let (sx, sy) = match layout {
        420 => (2, 2),
        422 => (2, 1),
        444 => (1, 1),
        _ => return ERR_BAD_ARGS,
    };
    let Some(n) = w
        .checked_mul(h)
        .filter(|&n| n > 0 && n <= isize::MAX as usize / 3)
    else {
        return ERR_BAD_ARGS;
    };
    let cw = w.div_ceil(sx);
    let ch = h.div_ceil(sy);
    let plane = cw * ch;
    let len = n + 2 * plane;
    if (p as usize).abs_diff(dst as usize)
        < if p as usize <= dst as usize {
            len
        } else {
            n * 3
        }
    {
        return ERR_BAD_ARGS;
    }
    let (Some(input), Some(out)) = (bytes(p, len), out_slice(dst, n * 3)) else {
        return ERR_BAD_ARGS;
    };
    for y in 0..h {
        for x in 0..w {
            let chroma = |base: usize| {
                let vertical = |cx: usize| {
                    let at = |cy| i32::from(input[base + cy * cw + cx]);
                    let c = at(y / sy);
                    if sy == 1 {
                        c
                    } else {
                        (3 * c + at(neighbor(y, ch)) + 2) >> 2
                    }
                };
                let c = vertical(x / sx);
                (if sx == 1 {
                    c
                } else {
                    (3 * c + vertical(neighbor(x, cw)) + 2) >> 2
                }) - 128
            };
            let l = i32::from(input[y * w + x]) * 16384 + 8191;
            let (cb, cr) = (chroma(n), chroma(n + plane));
            for (b, v) in out[(y * w + x) * 3..].iter_mut().zip([
                l + 22970 * cr,
                l - 11700 * cr - 5638 * cb,
                l + 29032 * cb,
            ]) {
                *b = (v >> 14).clamp(0, 255) as u8;
            }
        }
    }
    0
}
