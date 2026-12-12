//! Four-lane composite reductions over contiguous state planes. Fixed-size
//! slices bound every unaligned state load and store, including short tails.
use super::ops::{finite, validity, values};
use crate::composite::Reduction;
use core::arch::wasm32::*;
use rg_core::{F32Reg, Mask, SceneIndex, Summary, r32ui};

#[inline]
fn ordered(v: v128) -> v128 {
    v128_xor(v, v128_or(i32x4_shr(v, 31), u32x4_splat(1 << 31)))
}

#[inline]
fn update_words(dst: &mut [u32; 4], update: impl FnOnce(v128) -> v128) {
    // SAFETY: dst contains exactly sixteen writable bytes.
    unsafe {
        let ptr = dst.as_mut_ptr().cast();
        v128_store(ptr, update(v128_load(ptr)));
    }
}

#[inline]
fn increment(dst: &mut [u16; 4], ok: v128) {
    // Validity lanes are all ones. Subtracting the signed narrow adds one.
    let delta = i16x8_narrow_i32x4(ok, ok);
    // SAFETY: the load and lane store each touch exactly eight bytes.
    unsafe {
        let ptr = dst.as_mut_ptr().cast();
        let next = i16x8_sub(v128_load64_zero(ptr), delta);
        v128_store64_lane::<0>(next, ptr);
    }
}

#[inline]
fn add_pair(dst: &mut [f64; 2], floats: v128, ok: v128) {
    // SAFETY: both lanes belong to this destination pair.
    unsafe {
        let ptr = dst.as_mut_ptr().cast();
        let sum = v128_load(ptr);
        let next = f64x2_add(sum, f64x2_promote_low_f32x4(floats));
        v128_store(ptr, v128_bitselect(next, sum, ok));
    }
}

#[inline]
fn rank_pair(dst: &mut [u64; 2], keys: v128, scene: SceneIndex, ok: v128) -> v128 {
    let next = v128_or(u64x2_shl(keys, 16), u64x2_splat(u64::from(scene.0)));
    // SAFETY: the pair contains sixteen bytes. Both packed ranks fit in 48
    // bits, so signed i64x2 comparison gives their unsigned ordering.
    unsafe {
        let ptr = dst.as_mut_ptr().cast();
        let old = v128_load(ptr);
        let wins = v128_and(ok, i64x2_gt(next, old));
        v128_store(ptr, v128_bitselect(next, old, wins));
        wins
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fold(
    state: &mut Reduction,
    pixel: usize,
    scene: SceneIndex,
    src: &F32Reg,
    mask: &Mask,
    summary: Summary,
    key: Option<&F32Reg>,
    lanes: std::ops::Range<usize>,
) {
    let (quads, tail) = src.0[lanes.clone()].as_chunks::<4>();
    let masks = mask.0[lanes.clone()].as_chunks::<4>().0;
    let ok = |i: usize, v| {
        let present = finite(v);
        if summary == Summary::Mixed {
            v128_and(present, validity(&masks[i]))
        } else {
            present
        }
    };
    let run = pixel..pixel + 4 * quads.len();
    match state {
        Reduction::Min(states) => {
            for (i, dst) in states[run].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let v = values(&quads[i]);
                let candidate = v128_or(ordered(v), v128_not(ok(i, v)));
                update_words(dst, |old| u32x4_min(old, candidate));
            }
        }
        Reduction::Max(states) => {
            for (i, dst) in states[run].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let v = values(&quads[i]);
                let candidate = v128_and(ordered(v), ok(i, v));
                update_words(dst, |old| u32x4_max(old, candidate));
            }
        }
        Reduction::Count(counts) => {
            for (i, dst) in counts[run].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                increment(dst, ok(i, values(&quads[i])));
            }
        }
        Reduction::Mean { sums, counts } => {
            let counts = counts[run.clone()].as_chunks_mut::<4>().0;
            for (i, dst) in sums[run].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let v = values(&quads[i]);
                let valid = ok(i, v);
                let [lo, hi] = dst.as_chunks_mut::<2>().0 else {
                    unreachable!()
                };
                add_pair(lo, v, i64x2_extend_low_i32x4(valid));
                add_pair(
                    hi,
                    i32x4_shuffle::<2, 3, 2, 3>(v, v),
                    i64x2_extend_high_i32x4(valid),
                );
                increment(&mut counts[i], valid);
            }
        }
        Reduction::Best {
            ranks,
            words,
            maximize,
        } => {
            let keys = key.expect("keyed reduction").0[lanes.clone()]
                .as_chunks::<4>()
                .0;
            let flip = u32x4_splat(if *maximize { 0 } else { u32::MAX });
            let words = words[run.clone()].as_chunks_mut::<4>().0;
            for (i, dst) in ranks[run].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let v = values(&quads[i]);
                let k = values(&keys[i]);
                let valid = v128_and(ok(i, v), finite(k));
                let rank = v128_xor(ordered(k), flip);
                let [lo, hi] = dst.as_chunks_mut::<2>().0 else {
                    unreachable!()
                };
                let won_lo = rank_pair(
                    lo,
                    u64x2_extend_low_u32x4(rank),
                    scene,
                    i64x2_extend_low_i32x4(valid),
                );
                let won_hi = rank_pair(
                    hi,
                    u64x2_extend_high_u32x4(rank),
                    scene,
                    i64x2_extend_high_i32x4(valid),
                );
                let won = i32x4_shuffle::<0, 2, 4, 6>(won_lo, won_hi);
                let encoded = v128_xor(v, u32x4_splat(r32ui::XOR_MASK));
                update_words(&mut words[i], |old| v128_bitselect(encoded, old, won));
            }
        }
        Reduction::Order(_) => unreachable!(),
    }
    for (j, &v) in tail.iter().enumerate() {
        let offset = quads.len() * 4 + j;
        let lane = lanes.start + offset;
        if summary == Summary::AllValid || mask.0[lane] != 0 {
            state.fold(pixel + offset, scene, v, key.map_or(0., |k| k.0[lane]));
        }
    }
}
