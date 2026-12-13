use crate::{ColorRamp, Frame, discrete_index, lut_index, quad};
use rg_core::{F32Reg, Mask, Summary};

/// Linear + optional gamma stretch for 3-band True-Color RGB (`Rgba8` output).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbStretch {
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// Display gamma (> 0.0). `1.0` is linear; e.g. `2.0` applies `t^(1/2.0)` to brighten midtones.
    pub gamma: f32,
}

impl RgbStretch {
    pub const fn uniform(min: f32, max: f32, gamma: f32) -> Self {
        Self {
            min: [min; 3],
            max: [max; 3],
            gamma,
        }
    }
}

impl Frame {
    /// Pack `len` pixels from `reg` into RGBA8 bytes using `ramp`. Invalid pixels emit `[0, 0, 0, 0]`.
    pub fn pack_rgba8(&self, reg: usize, len: usize, ramp: &ColorRamp, out: &mut [u8]) {
        debug_assert!(out.len() >= len * 4);
        let summary = self.s[reg];
        if summary == Summary::NoneValid {
            out[..len * 4].fill(0);
            return;
        }
        let inv_span = if ramp.max > ramp.min {
            255.0 / (ramp.max - ramp.min)
        } else {
            0.0
        };
        let vals = &self.f[reg].0;
        let mask = &self.m[reg].0;
        for i in 0..len {
            let off = i * 4;
            if summary == Summary::Mixed && mask[i] == 0 {
                out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            let v = vals[i];
            if ramp.discrete {
                match discrete_index(v) {
                    Some(idx) => out[off..off + 4].copy_from_slice(&ramp.lut[idx]),
                    None => out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]),
                }
            } else {
                if v.is_nan() {
                    out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
                    continue;
                }
                let idx = lut_index(v, ramp.min, inv_span);
                out[off..off + 4].copy_from_slice(&ramp.lut[idx]);
            }
        }
    }

    /// Pack one little-endian R32UI texel per lane, including unaligned fragments.
    /// Only +infinity could XOR to zero, and all nonfinite lanes are invalid.
    /// Shares the four-lane SIMD store with the fused [`R32uiPlan`] rows.
    pub fn pack_r32ui(&self, reg: usize, len: usize, out: &mut [u8]) {
        quad::pack_frame(self, reg, len, out);
    }

    /// Write `len` raw little-endian f32 values from `reg` into `out` (invalid pixels written as `f32::NAN`).
    pub fn pack_f32(&self, reg: usize, len: usize, out: &mut [u8]) {
        debug_assert!(out.len() >= len * 4);
        let summary = self.s[reg];
        let vals = &self.f[reg].0;
        let mask = &self.m[reg].0;
        for i in 0..len {
            let v = if summary == Summary::NoneValid || (summary == Summary::Mixed && mask[i] == 0)
            {
                f32::NAN
            } else {
                vals[i]
            };
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// TIFF integer alpha spans the full sample range. Floating alpha is normalized.
pub fn source_opacity(raw: f64, sample: rg_core::SampleType) -> f32 {
    use rg_core::SampleType::*;
    if !raw.is_finite() || raw <= 0. {
        return 0.;
    }
    let max = match sample {
        Uint8 => 255.,
        Uint16 => 65535.,
        Uint32 => u32::MAX as f64,
        Uint4 => 15.,
        Uint12 => 4095.,
        Uint64 => u64::MAX as f64,
        Int8 => 127.,
        Int16 => 32767.,
        Int32 => i32::MAX as f64,
        Int64 => i64::MAX as f64,
        _ => 1.,
    };
    (raw / max).min(1.) as f32
}

/// Modulate straight RGBA (including ramp alpha). Never revive an invalid RGB
/// triple, and keep fully transparent pixels canonical.
pub fn apply_opacity(out: &mut [u8], opacity: &[f32]) {
    debug_assert_eq!(out.len(), opacity.len() * 4);
    for (pixel, &a) in out.chunks_exact_mut(4).zip(opacity) {
        pixel[3] = (f32::from(pixel[3]) * a + 0.5) as u8;
        if pixel[3] == 0 {
            pixel.fill(0);
        }
    }
}

/// Pack 3 evaluated channels (`R, G, B`) into `len` RGBA8 pixels using `stretch`.
/// Any pixel where any channel is invalid or non-finite emits `[0, 0, 0, 0]`.
#[allow(clippy::too_many_arguments)]
pub fn pack_rgb_rgba8(
    r_f: &F32Reg,
    r_m: &Mask,
    r_s: Summary,
    g_f: &F32Reg,
    g_m: &Mask,
    g_s: Summary,
    b_f: &F32Reg,
    b_m: &Mask,
    b_s: Summary,
    len: usize,
    stretch: &RgbStretch,
    out: &mut [u8],
) {
    debug_assert!(out.len() >= len * 4);
    let combined = r_s.and(g_s).and(b_s);
    if combined == Summary::NoneValid {
        out[..len * 4].fill(0);
        return;
    }
    let inv_span = [
        if stretch.max[0] > stretch.min[0] {
            1.0 / (stretch.max[0] - stretch.min[0])
        } else {
            0.0
        },
        if stretch.max[1] > stretch.min[1] {
            1.0 / (stretch.max[1] - stretch.min[1])
        } else {
            0.0
        },
        if stretch.max[2] > stretch.min[2] {
            1.0 / (stretch.max[2] - stretch.min[2])
        } else {
            0.0
        },
    ];
    let use_gamma =
        stretch.gamma.is_finite() && stretch.gamma > 0.0 && (stretch.gamma - 1.0).abs() > 1e-6;
    let inv_gamma = if use_gamma { 1.0 / stretch.gamma } else { 1.0 };

    for i in 0..len {
        let off = i * 4;
        if combined == Summary::Mixed
            && ((r_s == Summary::Mixed && r_m.0[i] == 0)
                || (g_s == Summary::Mixed && g_m.0[i] == 0)
                || (b_s == Summary::Mixed && b_m.0[i] == 0))
        {
            out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        let rv = r_f.0[i];
        let gv = g_f.0[i];
        let bv = b_f.0[i];
        if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() {
            out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        let mut tr = ((rv - stretch.min[0]) * inv_span[0]).clamp(0.0, 1.0);
        let mut tg = ((gv - stretch.min[1]) * inv_span[1]).clamp(0.0, 1.0);
        let mut tb = ((bv - stretch.min[2]) * inv_span[2]).clamp(0.0, 1.0);
        if use_gamma {
            tr = tr.powf(inv_gamma);
            tg = tg.powf(inv_gamma);
            tb = tb.powf(inv_gamma);
        }
        out[off] = (tr * 255.0 + 0.5) as u8;
        out[off + 1] = (tg * 255.0 + 0.5) as u8;
        out[off + 2] = (tb * 255.0 + 0.5) as u8;
        out[off + 3] = 255;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::{LANES, r32ui};

    #[test]
    fn r32ui_round_trips_finite_bits_and_reserves_zero_for_invalid_lanes() {
        #[repr(align(4))]
        struct Buffer([u8; 4 * LANES]);
        let mut out = Buffer([255; 4 * LANES]);
        assert_eq!(out.0.as_ptr().align_offset(4), 0);
        let mut frame = Frame::new();
        let mut bits = 42u32;
        for summary in [Summary::Mixed, Summary::AllValid, Summary::NoneValid] {
            frame.s[0] = summary;
            for _ in 0..64 {
                for i in 0..LANES {
                    bits = bits.wrapping_mul(1664525).wrapping_add(1013904223);
                    frame.f[0].0[i] = f32::from_bits(bits);
                    frame.m[0].0[i] = if i % 3 == 1 { 0 } else { 255 };
                }
                let cases = [
                    f32::NAN,
                    -0.,
                    0.,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::from_bits(0xff80_0001), // negative signaling NaN
                    4000.,
                    1234.125,
                    -1.,
                    1.,
                    -0.1765,
                    f32::from_bits(1),
                    f32::from_bits(0x807f_ffff),
                    f32::MIN_POSITIVE,
                    f32::MAX,
                    f32::MIN,
                ];
                frame.f[0].0[..cases.len()].copy_from_slice(&cases);
                frame.pack_r32ui(0, LANES, &mut out.0);
                let mut fragment = Buffer([0xa5; 4 * LANES]);
                let end = 1 + 4 * cases.len();
                frame.pack_r32ui(0, cases.len(), &mut fragment.0[1..end]);
                assert_eq!(&fragment.0[1..end], &out.0[..end - 1]);
                assert_eq!((fragment.0[0], fragment.0[end]), (0xa5, 0xa5));
                for (i, bytes) in out.0.chunks_exact(4).enumerate() {
                    let word = u32::from_le_bytes(bytes.try_into().unwrap());
                    let v = frame.f[0].0[i];
                    if v.is_finite()
                        && (summary == Summary::AllValid
                            || summary == Summary::Mixed && frame.m[0].0[i] != 0)
                    {
                        assert_eq!(r32ui::decode(word).map(f32::to_bits), Some(v.to_bits()));
                    } else {
                        assert_eq!(word, r32ui::NODATA);
                    }
                }
            }
        }
    }
}
