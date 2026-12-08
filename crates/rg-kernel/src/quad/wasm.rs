//! Only fixed-size references cross the boundary to unaligned Wasm loads/stores.
use core::arch::wasm32::*;

pub(super) type V = v128;
pub(super) type M = v128;
pub(super) use core::arch::wasm32::{
    f32x4_add as add, f32x4_div as div, f32x4_eq as eq, f32x4_lt as lt, f32x4_mul as mul,
    f32x4_ne as ne, f32x4_pmax as lower_bound, f32x4_pmin as upper_bound, f32x4_splat as splat,
    f32x4_sub as sub, v128_and as and, v128_bitselect as select,
};
#[inline]
pub(super) fn mask(valid: bool) -> M {
    i32x4_splat(-i32::from(valid))
}

#[inline]
pub(super) fn positive_zero(v: V) -> V {
    v128_andnot(v, i32x4_eq(v, i32x4_splat(i32::MIN)))
}

#[inline]
pub(super) fn from_f32(bytes: &[u8; 16]) -> V {
    // SAFETY: all 16 bytes are readable. v128_load permits unaligned addresses.
    unsafe { v128_load(bytes.as_ptr().cast()) }
}

#[inline]
pub(super) fn from_four_u16(bytes: &[u8; 8]) -> V {
    // SAFETY: load16x4_u reads eight bytes with alignment one.
    f32x4_convert_u32x4(unsafe { u32x4_load_extend_u16x4(bytes.as_ptr().cast()) })
}

#[inline]
pub(super) fn values(v: &[f32; 4]) -> V {
    // SAFETY: the array contains 16 readable bytes.
    unsafe { v128_load(v.as_ptr().cast()) }
}

#[inline]
pub(super) fn store_values(v: V, out: &mut [f32; 4]) {
    // SAFETY: the array contains 16 writable bytes.
    unsafe { v128_store(out.as_mut_ptr().cast(), v) }
}

#[inline]
pub(super) fn validity(bytes: &[u8; 4]) -> M {
    let packed = u32::from_le_bytes(*bytes);
    let expanded = u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(u32x4_splat(packed)));
    i32x4_ne(expanded, i32x4_splat(0))
}

#[inline]
pub(super) fn packed_mask(m: M) -> u32 {
    let narrow = i16x8_narrow_i32x4(m, m);
    let bytes = i8x16_narrow_i16x8(narrow, narrow);
    u32x4_extract_lane::<0>(bytes)
}

#[inline]
pub(super) fn finite(v: V) -> M {
    f32x4_lt(f32x4_abs(v), f32x4_splat(f32::INFINITY))
}

#[inline]
pub(super) fn store_pairs(v: V, ok: M, out: &mut [u8; 32]) {
    let v = v128_and(v, ok);
    let alpha = v128_and(ok, f32x4_splat(1.));
    // SAFETY: these two unaligned 16-byte stores partition the 32-byte array.
    unsafe {
        v128_store(
            out.as_mut_ptr().cast(),
            i32x4_shuffle::<0, 4, 1, 5>(v, alpha),
        );
        v128_store(
            out.as_mut_ptr().add(16).cast(),
            i32x4_shuffle::<2, 6, 3, 7>(v, alpha),
        );
    }
}
