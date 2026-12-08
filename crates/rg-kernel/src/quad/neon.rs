//! Little-endian AArch64 with NEON enabled at compile time.
use core::arch::aarch64::*;

pub(super) type V = float32x4_t;
pub(super) type M = uint32x4_t;
#[inline]
pub(super) fn add(a: V, b: V) -> V {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vaddq_f32(a, b) }
}

#[inline]
pub(super) fn sub(a: V, b: V) -> V {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vsubq_f32(a, b) }
}

#[inline]
pub(super) fn mul(a: V, b: V) -> V {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vmulq_f32(a, b) }
}

#[inline]
pub(super) fn div(a: V, b: V) -> V {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vdivq_f32(a, b) }
}

#[inline]
pub(super) fn and(a: M, b: M) -> M {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vandq_u32(a, b) }
}

#[inline]
pub(super) fn lower_bound(v: V, lo: V) -> V {
    select(lo, v, lt(v, lo))
}

#[inline]
pub(super) fn upper_bound(v: V, hi: V) -> V {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vbslq_f32(vcgtq_f32(v, hi), hi, v) }
}

#[inline]
pub(super) fn lt(a: V, b: V) -> M {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vcltq_f32(a, b) }
}

#[inline]
pub(super) fn splat(v: f32) -> V {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vdupq_n_f32(v) }
}

#[inline]
pub(super) fn eq(a: V, b: V) -> M {
    // SAFETY: the module cfg guarantees NEON.
    unsafe { vceqq_f32(a, b) }
}

#[inline]
pub(super) fn ne(a: V, b: V) -> M {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vmvnq_u32(vceqq_f32(a, b)) }
}

#[inline]
pub(super) fn select(yes: V, no: V, m: M) -> V {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vbslq_f32(m, yes, no) }
}

#[inline]
pub(super) fn mask(valid: bool) -> M {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe { vdupq_n_u32(u32::from(valid).wrapping_neg()) }
}

#[inline]
pub(super) fn positive_zero(v: V) -> V {
    add(v, splat(0.))
}

#[inline]
pub(super) fn from_f32(bytes: &[u8; 16]) -> V {
    // SAFETY: NEON is enabled and the array provides 16 readable bytes for LD1.
    unsafe { vreinterpretq_f32_u8(vld1q_u8(bytes.as_ptr())) }
}

#[inline]
pub(super) fn from_four_u16(bytes: &[u8; 8]) -> V {
    // SAFETY: the array provides eight readable bytes for the unaligned byte load.
    unsafe { vcvtq_f32_u32(vmovl_u16(vreinterpret_u16_u8(vld1_u8(bytes.as_ptr())))) }
}

#[inline]
pub(super) fn values(v: &[f32; 4]) -> V {
    // SAFETY: NEON is enabled and the array provides four aligned f32 lanes.
    unsafe { vld1q_f32(v.as_ptr()) }
}

#[inline]
pub(super) fn store_values(v: V, out: &mut [f32; 4]) {
    // SAFETY: NEON is enabled and the array provides four writable f32 lanes.
    unsafe { vst1q_f32(out.as_mut_ptr(), v) }
}

#[inline]
pub(super) fn validity(bytes: &[u8; 4]) -> M {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe {
        let bytes = vreinterpret_u8_u32(vdup_n_u32(u32::from_le_bytes(*bytes)));
        let lanes = vmovl_u16(vget_low_u16(vmovl_u8(bytes)));
        vcgtq_u32(lanes, vdupq_n_u32(0))
    }
}

#[inline]
pub(super) fn packed_mask(m: M) -> u32 {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe {
        let half = vmovn_u32(m);
        vget_lane_u32::<0>(vreinterpret_u32_u8(vmovn_u16(vcombine_u16(half, half))))
    }
}

#[inline]
pub(super) fn finite(v: V) -> M {
    // SAFETY: The module cfg guarantees NEON for this register-only operation.
    unsafe {
        vcltq_u32(
            vshlq_n_u32::<1>(vreinterpretq_u32_f32(v)),
            vdupq_n_u32(0xff00_0000),
        )
    }
}

#[inline]
pub(super) fn store_pairs(v: V, ok: M, out: &mut [u8; 32]) {
    // SAFETY: NEON is enabled. Both byte stores have alignment one and their
    // 16-byte ranges partition the 32-byte destination.
    unsafe {
        let v = vandq_u32(vreinterpretq_u32_f32(v), ok);
        let alpha = vandq_u32(vdupq_n_u32(1f32.to_bits()), ok);
        vst1q_u8(out.as_mut_ptr(), vreinterpretq_u8_u32(vzip1q_u32(v, alpha)));
        vst1q_u8(
            out.as_mut_ptr().add(16),
            vreinterpretq_u8_u32(vzip2q_u32(v, alpha)),
        );
    }
}
