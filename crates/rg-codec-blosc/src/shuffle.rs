//! Byte- and bit-unshuffle filters with C-Blosc 1.x tail semantics.
//!
//! Inner loops are written as fixed-width, bounds-check-free iterator chains so LLVM
//! lowers them to `simd128` (wasm) / NEON / SSE2 shuffles without `unsafe`.

/// Inverse of Blosc byte shuffle: `dst[i * ts + j] = src[j * n + i]` for `n = len / ts`
/// elements; the `len % ts` trailing bytes are copied verbatim. `src.len() == dst.len()`.
pub fn unshuffle(typesize: usize, src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    if typesize <= 1 {
        dst[..len].copy_from_slice(&src[..len]);
        return;
    }
    let n = len / typesize;
    let body = n * typesize;
    match typesize {
        2 => unshuffle_fixed::<2>(&src[..body], &mut dst[..body], n),
        4 => unshuffle_fixed::<4>(&src[..body], &mut dst[..body], n),
        8 => unshuffle_fixed::<8>(&src[..body], &mut dst[..body], n),
        _ => {
            for (j, plane) in src[..body]
                .chunks_exact(n.max(1))
                .enumerate()
                .take(typesize)
            {
                for (out, &b) in dst[j..body].iter_mut().step_by(typesize).zip(plane) {
                    *out = b;
                }
            }
        }
    }
    dst[body..len].copy_from_slice(&src[body..len]);
}

#[inline(always)]
fn unshuffle_fixed<const T: usize>(src: &[u8], dst: &mut [u8], n: usize) {
    if n == 0 {
        return;
    }
    let planes: [&[u8]; T] = core::array::from_fn(|j| &src[j * n..(j + 1) * n]);
    // Process 16 elements per step so the gather/interleave vectorizes.
    const W: usize = 16;
    let full = n / W * W;
    let (head, tail) = dst.split_at_mut(full * T);
    for (k, out) in head.chunks_exact_mut(W * T).enumerate() {
        let lanes: [&[u8]; T] = core::array::from_fn(|j| &planes[j][k * W..][..W]);
        for i in 0..W {
            for j in 0..T {
                out[i * T + j] = lanes[j][i];
            }
        }
    }
    for (i, out) in tail.as_chunks_mut::<T>().0.iter_mut().enumerate() {
        for (j, o) in out.iter_mut().enumerate() {
            *o = planes[j][full + i];
        }
    }
}

/// 8x8 bit-matrix transpose (bitshuffle's `TRANS_BIT_8X8`, little-endian).
#[inline(always)]
fn transpose8(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

/// Inverse of Blosc bitshuffle for one block, matching `blosc_internal_bitunshuffle`:
/// if the element count `n = len / ts` is a multiple of 8 the first `n * ts` bytes are
/// bit-unshuffled and the rest copied; otherwise the whole block is copied verbatim.
pub fn bitunshuffle(typesize: usize, src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    let n = len.checked_div(typesize).unwrap_or(0);
    if typesize == 0 || !n.is_multiple_of(8) {
        dst[..len].copy_from_slice(&src[..len]);
        return;
    }
    let body = n * typesize;
    bitunshuffle_body(typesize, &src[..body], &mut dst[..body]);
    dst[body..len].copy_from_slice(&src[body..len]);
}

/// 8x8 byte-matrix transpose: afterwards byte `b` of `w[k]` is the old byte `k` of `w[b]`.
#[inline(always)]
fn transpose_bytes(w: &mut [u64; 8]) {
    for (shift, mask, step) in [
        (8, 0x00FF_00FF_00FF_00FFu64, 1),
        (16, 0x0000_FFFF_0000_FFFF, 2),
        (32, 0x0000_0000_FFFF_FFFF, 4),
    ] {
        for i in 0..8 {
            if i & step == 0 {
                let t = ((w[i] >> shift) ^ w[i + step]) & mask;
                w[i + step] ^= t;
                w[i] ^= t << shift;
            }
        }
    }
}

/// Byte `jj` of the 64 elements in group `g`, as 8 little-endian u64 words (one per 8
/// elements).
#[inline(always)]
fn lane64(src: &[u8], nrow: usize, g: usize, jj: usize) -> [u64; 8] {
    let mut w: [u64; 8] = core::array::from_fn(|k| {
        // In bounds: g < nrow / 8 and 8 * jj + k < 8 * ts rows of nrow bytes.
        let s = &src[(8 * jj + k) * nrow + 8 * g..][..8];
        u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    });
    transpose_bytes(&mut w);
    w.map(transpose8)
}

/// Row `8 * jj + k` (each `nrow = n / 8` bytes) holds bit `k` of byte `jj` of every element,
/// LSB-first. Groups of 64 elements are handled with eight u64 row loads per element byte,
/// an 8x8 byte transpose and eight 8x8 bit transposes, writing `64 * ts` contiguous bytes.
fn bitunshuffle_body(ts: usize, src: &[u8], dst: &mut [u8]) {
    let nrow = src.len() / ts / 8;
    if nrow == 0 {
        return;
    }
    let groups = nrow / 8;
    let (head, tail) = dst.split_at_mut(groups * 64 * ts);
    let lane = |g: usize, jj: usize| lane64(src, nrow, g, jj);
    for (g, out) in head.chunks_exact_mut(64 * ts).enumerate() {
        if ts == 1 {
            for (o, w) in out.as_chunks_mut::<8>().0.iter_mut().zip(lane(g, 0)) {
                *o = w.to_le_bytes();
            }
        } else if ts == 2 {
            // Interleave the low/high byte lanes 8 elements at a time (u64 -> 2 x u64).
            let pairs = out.as_chunks_mut::<16>().0.iter_mut();
            for ((o, lo), hi) in pairs.zip(lane(g, 0)).zip(lane(g, 1)) {
                let (lo, hi) = (lo.to_le_bytes(), hi.to_le_bytes());
                *o = core::array::from_fn(|i| if i & 1 == 0 { lo[i / 2] } else { hi[i / 2] });
            }
        } else {
            for jj in 0..ts {
                for (b, x) in lane(g, jj).into_iter().enumerate() {
                    for (m, byte) in x.to_le_bytes().into_iter().enumerate() {
                        out[(8 * b + m) * ts + jj] = byte;
                    }
                }
            }
        }
    }
    // Remaining < 8 row bytes (< 64 elements): one row byte = 8 elements at a time.
    for (i, out) in tail.chunks_exact_mut(8 * ts).enumerate() {
        let ii = groups * 8 + i;
        for jj in 0..ts {
            let x = transpose8(u64::from_le_bytes(core::array::from_fn(|k| {
                src[(8 * jj + k) * nrow + ii]
            })));
            for (m, byte) in x.to_le_bytes().into_iter().enumerate() {
                out[m * ts + jj] = byte;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shuffle(ts: usize, src: &[u8]) -> Vec<u8> {
        let n = src.len() / ts;
        let mut out = src.to_vec();
        for i in 0..n {
            for j in 0..ts {
                out[j * n + i] = src[i * ts + j];
            }
        }
        out
    }

    fn bitshuffle(ts: usize, src: &[u8]) -> Vec<u8> {
        let n = src.len() / ts;
        let mut out = src.to_vec();
        if !n.is_multiple_of(8) {
            return out;
        }
        out[..n * ts].fill(0);
        for i in 0..n {
            for byte in 0..ts {
                for bit in 0..8 {
                    let v = (src[i * ts + byte] >> bit) & 1;
                    let row = byte * 8 + bit;
                    out[row * (n / 8) + i / 8] |= v << (i % 8);
                }
            }
        }
        out
    }

    fn data(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
            .collect()
    }

    #[test]
    fn unshuffle_roundtrips_all_widths_and_tails() {
        for ts in 1..=19 {
            for len in [0, 1, 7, 16, 31, 64, 255, 256, 1000, 4097] {
                let src = data(len);
                let mut back = vec![0; len];
                unshuffle(ts, &shuffle(ts, &src), &mut back);
                assert_eq!(back, src, "ts={ts} len={len}");
            }
        }
    }

    #[test]
    fn bitunshuffle_roundtrips_and_copies_non_multiple_of_8() {
        for ts in [1, 2, 3, 4, 7, 8, 16] {
            for len in [0, 5, 64 * ts, 64 * ts + 3, 8 * ts * 13 + 1, 9 * ts] {
                let src = data(len);
                let mut back = vec![0; len];
                bitunshuffle(ts, &bitshuffle(ts, &src), &mut back);
                assert_eq!(back, src, "ts={ts} len={len}");
            }
        }
    }
}
