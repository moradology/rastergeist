//! `blosc.wasm` — the stateless lazy-codec ABI (v1) shared by every optional codec module
//! (`blosc.wasm` today; `jpeg.wasm` / `jpeg2k.wasm` implement the same five exports).
//!
//! ```text
//! codec_abi_version() -> u32                       ABI revision (1)
//! codec_alloc(len: usize) -> *mut u8               16-byte aligned; null on len == 0 / OOM
//! codec_free(ptr: *mut u8, len: usize)             release a codec_alloc block
//! codec_decoded_len(src, src_len) -> i32           >= 0 output size, < 0 error code
//! codec_decode(src, src_len, dst, dst_cap) -> i32  >= 0 bytes written, < 0 error code
//! ```
//!
//! "Stateless" means no call depends on an earlier one: there are no handles, no global
//! decoder state, and no output owned by the module. The host owns both buffers (allocated
//! with `codec_alloc` inside the module memory) and may free them, reuse them, or drop the
//! whole instance between calls. Error codes are `rg_codec_blosc::Error::code()`; the JS
//! loader (`js/host/codecs.js`) mirrors the table.

use std::alloc::{Layout, alloc, dealloc};

/// Revision of the five-function codec ABI.
pub const ABI_VERSION: u32 = 1;
const ALIGN: usize = 16;
/// Null or misaligned pointers / impossible lengths passed by the host.
pub const ERR_BAD_ARGS: i32 = -100;

#[unsafe(no_mangle)]
pub extern "C" fn codec_abi_version() -> u32 {
    ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn codec_alloc(len: usize) -> *mut u8 {
    match Layout::from_size_align(len, ALIGN) {
        // SAFETY: the layout has a non-zero size.
        Ok(layout) if len != 0 => unsafe { alloc(layout) },
        _ => core::ptr::null_mut(),
    }
}

/// # Safety
/// `ptr` must come from `codec_alloc(len)` with the same `len` and not be freed twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn codec_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, ALIGN) {
        // SAFETY: caller contract — `ptr` was allocated with exactly this layout.
        unsafe { dealloc(ptr, layout) }
    }
}

/// # Safety
/// `src..src+len` must be readable (or `len == 0`).
unsafe fn input<'a>(src: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if src.is_null() || len > isize::MAX as usize {
        return None;
    }
    // SAFETY: non-null, length bounded, readable per caller contract.
    Some(unsafe { core::slice::from_raw_parts(src, len) })
}

/// # Safety
/// `src..src+src_len` must be readable memory (typically from `codec_alloc`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn codec_decoded_len(src: *const u8, src_len: usize) -> i32 {
    // SAFETY: forwarded caller contract.
    let Some(src) = (unsafe { input(src, src_len) }) else {
        return ERR_BAD_ARGS;
    };
    match rg_codec_blosc::decompressed_len(src) {
        Ok(n) => n as i32, // Header::parse caps nbytes at i32::MAX.
        Err(e) => e.code(),
    }
}

/// # Safety
/// `src..src+src_len` must be readable and `dst..dst+dst_cap` writable, non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn codec_decode(
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
) -> i32 {
    // SAFETY: forwarded caller contract.
    let Some(src) = (unsafe { input(src, src_len) }) else {
        return ERR_BAD_ARGS;
    };
    if dst_cap > isize::MAX as usize || (dst.is_null() && dst_cap != 0) {
        return ERR_BAD_ARGS;
    }
    let dst: &mut [u8] = if dst_cap == 0 {
        &mut []
    } else {
        // SAFETY: non-null, writable for dst_cap bytes, disjoint from src per contract.
        unsafe { core::slice::from_raw_parts_mut(dst, dst_cap) }
    };
    match rg_codec_blosc::decode_into(src, dst) {
        Ok(n) => n as i32,
        Err(e) => e.code(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_roundtrip_and_errors() {
        // A hand-built MEMCPYED frame: header + 5 payload bytes.
        let mut frame = vec![2, 1, 0x02, 1, 5, 0, 0, 0, 5, 0, 0, 0, 21, 0, 0, 0];
        frame.extend_from_slice(b"hello");
        unsafe {
            let src = codec_alloc(frame.len());
            core::ptr::copy_nonoverlapping(frame.as_ptr(), src, frame.len());
            assert_eq!(codec_decoded_len(src, frame.len()), 5);
            let dst = codec_alloc(5);
            assert_eq!(codec_decode(src, frame.len(), dst, 5), 5);
            assert_eq!(core::slice::from_raw_parts(dst, 5), b"hello");
            assert_eq!(
                codec_decode(src, frame.len(), dst, 4),
                rg_codec_blosc::Error::DstTooSmall.code()
            );
            assert_eq!(
                codec_decode(src, 3, dst, 5),
                rg_codec_blosc::Error::Truncated.code()
            );
            assert_eq!(codec_decode(core::ptr::null(), 3, dst, 5), ERR_BAD_ARGS);
            assert_eq!(
                codec_decode(src, frame.len(), core::ptr::null_mut(), 5),
                ERR_BAD_ARGS
            );
            codec_free(dst, 5);
            codec_free(src, frame.len());
        }
        assert_eq!(codec_abi_version(), 1);
        assert!(codec_alloc(0).is_null());
    }
}
