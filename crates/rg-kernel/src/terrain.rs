//! DEM terrain morphology kernels (`tri`, `tpi`, `roughness`) over halo-padded `NaN`-masked planes.
//!
//! All operators follow strict neighborhood validity: if any sample in the stencil window
//! (including the center pixel) is non-finite (`NaN` or `±inf`), the output pixel is `f32::NAN`.
//!
//! Numerical contracts:
//! - [`eval_tri`]: Riley Terrain Ruggedness Index, `sqrt(sum((neighbor - center)^2))` over the
//!   8 surrounding neighbors in a 3×3 window, accumulated in `f64`.
//! - [`eval_tpi`]: Topographic Position Index, `center - mean(neighbors)` over the
//!   `(2r + 1)^2 - 1` surrounding neighbors (excluding center) for radius `r`, evaluated via
//!   `sum(center - neighbor) / count` in `f64` to avoid high-elevation offset cancellation.
//! - [`eval_roughness`]: `max - min` over all 9 samples in the 3×3 window (including center),
//!   differenced in `f64`.

use crate::focal::{BufferRole, EvalError, PlaneSize, Radius};

#[inline]
fn validate_plane(
    dem: &[f32],
    padded_w: usize,
    padded_h: usize,
    halo: usize,
    out: &[f32],
) -> Result<PlaneSize, EvalError> {
    let in_size = PlaneSize::new(padded_w, padded_h);
    let in_len = in_size.len().ok_or(EvalError::DimensionOverflow)?;
    let out_size = in_size.unpad(halo).ok_or(EvalError::PlaneTooSmall {
        width: padded_w,
        height: padded_h,
        halo,
    })?;
    let out_len = out_size.len().ok_or(EvalError::DimensionOverflow)?;
    if dem.len() != in_len {
        return Err(EvalError::BufferLen {
            role: BufferRole::Input {
                slot: 0,
                band: None,
            },
            needed: in_len,
            got: dem.len(),
        });
    }
    if out.len() != out_len {
        return Err(EvalError::BufferLen {
            role: BufferRole::Output,
            needed: out_len,
            got: out.len(),
        });
    }
    Ok(out_size)
}

/// Evaluate Riley's Terrain Ruggedness Index (TRI) over a 1-pixel halo-padded DEM plane.
///
/// For each interior pixel, computes `sqrt(sum((neighbor - center)^2))` across the 8 neighbors
/// in `f64`. Any non-finite sample in the 3×3 neighborhood yields `f32::NAN`.
pub fn eval_tri(
    dem: &[f32],
    padded_w: usize,
    padded_h: usize,
    out: &mut [f32],
) -> Result<(), EvalError> {
    let out_size = validate_plane(dem, padded_w, padded_h, 1, out)?;
    let out_w = out_size.width;
    let out_h = out_size.height;

    for oy in 0..out_h {
        let row0 = oy * padded_w;
        let row1 = (oy + 1) * padded_w;
        let row2 = (oy + 2) * padded_w;
        let out_row = oy * out_w;

        for ox in 0..out_w {
            let s00 = dem[row0 + ox];
            let s01 = dem[row0 + ox + 1];
            let s02 = dem[row0 + ox + 2];
            let s10 = dem[row1 + ox];
            let center = dem[row1 + ox + 1];
            let s12 = dem[row1 + ox + 2];
            let s20 = dem[row2 + ox];
            let s21 = dem[row2 + ox + 1];
            let s22 = dem[row2 + ox + 2];

            if !(s00.is_finite()
                && s01.is_finite()
                && s02.is_finite()
                && s10.is_finite()
                && center.is_finite()
                && s12.is_finite()
                && s20.is_finite()
                && s21.is_finite()
                && s22.is_finite())
            {
                out[out_row + ox] = f32::NAN;
                continue;
            }

            let c = f64::from(center);
            let d00 = f64::from(s00) - c;
            let d01 = f64::from(s01) - c;
            let d02 = f64::from(s02) - c;
            let d10 = f64::from(s10) - c;
            let d12 = f64::from(s12) - c;
            let d20 = f64::from(s20) - c;
            let d21 = f64::from(s21) - c;
            let d22 = f64::from(s22) - c;

            let sum_sq = d00 * d00
                + d01 * d01
                + d02 * d02
                + d10 * d10
                + d12 * d12
                + d20 * d20
                + d21 * d21
                + d22 * d22;

            out[out_row + ox] = sum_sq.sqrt() as f32;
        }
    }

    Ok(())
}

/// Exact floating-point summation using Shewchuk's adaptive non-overlapping expansion
/// with half-to-even rounding (order-independent and immune to mixed-sign cancellation).
#[inline]
fn exact_sum_add(partials: &mut Vec<f64>, mut x: f64) {
    let mut i = 0usize;
    let len = partials.len();
    for j in 0..len {
        let mut y = partials[j];
        if x.abs() < y.abs() {
            core::mem::swap(&mut x, &mut y);
        }
        let hi = x + y;
        let lo = y - (hi - x);
        if lo != 0.0 {
            partials[i] = lo;
            i += 1;
        }
        x = hi;
    }
    partials.truncate(i);
    if x != 0.0 {
        partials.push(x);
    }
}

#[inline]
fn exact_sum_finish(partials: &[f64]) -> f64 {
    let mut n = partials.len();
    if n == 0 {
        return 0.0;
    }
    n -= 1;
    let mut hi = partials[n];
    while n > 0 {
        n -= 1;
        let x = hi;
        let y = partials[n];
        hi = x + y;
        let lo = y - (hi - x);
        if lo != 0.0 {
            if n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0))
            {
                let y2 = lo * 2.0;
                let x2 = hi + y2;
                let yr = x2 - hi;
                if y2 == yr {
                    hi = x2;
                }
            }
            break;
        }
    }
    hi
}

/// Evaluate Topographic Position Index (TPI) over an `r`-pixel halo-padded DEM plane.
///
/// For each interior pixel, computes `center - mean(neighbors)` over the `(2r + 1)^2 - 1`
/// neighbors (excluding the center) in `f64`, falling back to Shewchuk exact expansion summation
/// when mixed-sign differences exhibit cancellation. Any non-finite sample in the
/// `(2r + 1) × (2r + 1)` neighborhood yields `f32::NAN`.
pub fn eval_tpi(
    dem: &[f32],
    padded_w: usize,
    padded_h: usize,
    radius: Radius,
    out: &mut [f32],
) -> Result<(), EvalError> {
    let r = radius.get();
    let out_size = validate_plane(dem, padded_w, padded_h, r, out)?;
    let out_w = out_size.width;
    let out_h = out_size.height;
    let diameter = 2 * r + 1;
    let neighbor_count = (diameter * diameter - 1) as f64;
    let mut exact_partials = Vec::new();

    for oy in 0..out_h {
        let cy = oy + r;
        let out_row = oy * out_w;

        for ox in 0..out_w {
            let cx = ox + r;
            let center = dem[cy * padded_w + cx];
            if !center.is_finite() {
                out[out_row + ox] = f32::NAN;
                continue;
            }
            let c = f64::from(center);
            let mut sum_diff = 0.0_f64;
            let mut sum_abs = 0.0_f64;
            let mut valid = true;

            'window: for wy in oy..oy + diameter {
                let row_off = wy * padded_w;
                for wx in ox..ox + diameter {
                    if wy == cy && wx == cx {
                        continue;
                    }
                    let v = dem[row_off + wx];
                    if !v.is_finite() {
                        valid = false;
                        break 'window;
                    }
                    let d = c - f64::from(v);
                    sum_diff += d;
                    sum_abs += d.abs();
                }
            }

            if !valid {
                out[out_row + ox] = f32::NAN;
                continue;
            }

            // Fall back to Shewchuk exact summation whenever signed differences cancel.
            if sum_abs > 0.0 && sum_diff.abs() < 1e-4 * sum_abs {
                exact_partials.clear();
                for wy in oy..oy + diameter {
                    let row_off = wy * padded_w;
                    for wx in ox..ox + diameter {
                        if wy == cy && wx == cx {
                            continue;
                        }
                        let v = dem[row_off + wx];
                        exact_sum_add(&mut exact_partials, c - f64::from(v));
                    }
                }
                sum_diff = exact_sum_finish(&exact_partials);
            }

            out[out_row + ox] = (sum_diff / neighbor_count) as f32;
        }
    }

    Ok(())
}

/// Evaluate 3×3 terrain roughness (`max - min`, including center) over a 1-pixel halo-padded DEM.
///
/// Any non-finite sample in the 3×3 neighborhood yields `f32::NAN`.
pub fn eval_roughness(
    dem: &[f32],
    padded_w: usize,
    padded_h: usize,
    out: &mut [f32],
) -> Result<(), EvalError> {
    let out_size = validate_plane(dem, padded_w, padded_h, 1, out)?;
    let out_w = out_size.width;
    let out_h = out_size.height;

    for oy in 0..out_h {
        let row0 = oy * padded_w;
        let row1 = (oy + 1) * padded_w;
        let row2 = (oy + 2) * padded_w;
        let out_row = oy * out_w;

        for ox in 0..out_w {
            let samples = [
                dem[row0 + ox],
                dem[row0 + ox + 1],
                dem[row0 + ox + 2],
                dem[row1 + ox],
                dem[row1 + ox + 1],
                dem[row1 + ox + 2],
                dem[row2 + ox],
                dem[row2 + ox + 1],
                dem[row2 + ox + 2],
            ];

            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut valid = true;
            for v in samples {
                if !v.is_finite() {
                    valid = false;
                    break;
                }
                let vf = f64::from(v);
                if vf < min_v {
                    min_v = vf;
                }
                if vf > max_v {
                    max_v = vf;
                }
            }

            out[out_row + ox] = if valid {
                (max_v - min_v) as f32
            } else {
                f32::NAN
            };
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::focal::{mask_to_nan_plane, nan_to_mask_plane};
    use rg_core::Summary;

    fn oracle_tri(dem: &[f32], pw: usize, ph: usize) -> Vec<f32> {
        let ow = pw - 2;
        let oh = ph - 2;
        let mut out = vec![0.0f32; ow * oh];
        for oy in 0..oh {
            for ox in 0..ow {
                let c = dem[(oy + 1) * pw + (ox + 1)];
                let mut valid = c.is_finite();
                let mut sum_sq = 0.0_f64;
                for dy in 0..3 {
                    for dx in 0..3 {
                        if dy == 1 && dx == 1 {
                            continue;
                        }
                        let v = dem[(oy + dy) * pw + (ox + dx)];
                        if !v.is_finite() {
                            valid = false;
                        } else if valid {
                            let d = f64::from(v) - f64::from(c);
                            sum_sq += d * d;
                        }
                    }
                }
                out[oy * ow + ox] = if valid {
                    sum_sq.sqrt() as f32
                } else {
                    f32::NAN
                };
            }
        }
        out
    }

    fn oracle_tpi(dem: &[f32], pw: usize, ph: usize, r: usize) -> Vec<f32> {
        let ow = pw - 2 * r;
        let oh = ph - 2 * r;
        let d = 2 * r + 1;
        let n = (d * d - 1) as f64;
        let mut out = vec![0.0f32; ow * oh];
        for oy in 0..oh {
            for ox in 0..ow {
                let c = dem[(oy + r) * pw + (ox + r)];
                let mut valid = c.is_finite();
                let mut sum = 0.0_f64;
                for wy in oy..oy + d {
                    for wx in ox..ox + d {
                        if wy == oy + r && wx == ox + r {
                            continue;
                        }
                        let v = dem[wy * pw + wx];
                        if !v.is_finite() {
                            valid = false;
                        } else if valid {
                            sum += f64::from(v);
                        }
                    }
                }
                out[oy * ow + ox] = if valid {
                    (f64::from(c) - sum / n) as f32
                } else {
                    f32::NAN
                };
            }
        }
        out
    }

    fn oracle_roughness(dem: &[f32], pw: usize, ph: usize) -> Vec<f32> {
        let ow = pw - 2;
        let oh = ph - 2;
        let mut out = vec![0.0f32; ow * oh];
        for oy in 0..oh {
            for ox in 0..ow {
                let mut valid = true;
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for dy in 0..3 {
                    for dx in 0..3 {
                        let v = dem[(oy + dy) * pw + (ox + dx)];
                        if !v.is_finite() {
                            valid = false;
                        } else {
                            lo = lo.min(f64::from(v));
                            hi = hi.max(f64::from(v));
                        }
                    }
                }
                out[oy * ow + ox] = if valid { (hi - lo) as f32 } else { f32::NAN };
            }
        }
        out
    }

    #[test]
    fn tri_tpi_roughness_match_direct_oracles_and_handle_flat_high_offset() {
        let pw = 10usize;
        let ph = 9usize;
        let mut dem = vec![0.0f32; pw * ph];
        for y in 0..ph {
            for x in 0..pw {
                dem[y * pw + x] =
                    500.0 + ((17 * x + 31 * y + 7 * x * y) % 113) as f32 * 0.25 - 10.0;
            }
        }

        // TRI
        let mut tri_out = vec![0.0f32; (pw - 2) * (ph - 2)];
        eval_tri(&dem, pw, ph, &mut tri_out).unwrap();
        let tri_exp = oracle_tri(&dem, pw, ph);
        for (i, (&a, &e)) in tri_out.iter().zip(tri_exp.iter()).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "TRI mismatch at {i}");
        }

        // TPI for radii 1, 2, 3
        for r in 1..=3u8 {
            let rad = Radius::new(r).unwrap();
            let ru = usize::from(r);
            let mut tpi_out = vec![0.0f32; (pw - 2 * ru) * (ph - 2 * ru)];
            eval_tpi(&dem, pw, ph, rad, &mut tpi_out).unwrap();
            let tpi_exp = oracle_tpi(&dem, pw, ph, ru);
            for (i, (&a, &e)) in tpi_out.iter().zip(tpi_exp.iter()).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-5,
                    "TPI r={r} mismatch at {i}: actual={a}, oracle={e}"
                );
            }
        }

        // Roughness
        let mut rough_out = vec![0.0f32; (pw - 2) * (ph - 2)];
        eval_roughness(&dem, pw, ph, &mut rough_out).unwrap();
        let rough_exp = oracle_roughness(&dem, pw, ph);
        for (i, (&a, &e)) in rough_out.iter().zip(rough_exp.iter()).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "Roughness mismatch at {i}");
        }

        // High-offset constant terrain must yield exact 0.0 for all three.
        let flat = [10_000.125_f32; 25];
        let mut one = [1.0f32; 9];
        eval_tri(&flat, 5, 5, &mut one).unwrap();
        assert!(one.iter().all(|&v| v == 0.0));
        eval_tpi(&flat, 5, 5, Radius::new(1).unwrap(), &mut one).unwrap();
        assert!(one.iter().all(|&v| v == 0.0));
        let mut one_r2 = [1.0f32; 1];
        eval_tpi(&flat, 5, 5, Radius::new(2).unwrap(), &mut one_r2).unwrap();
        assert_eq!(one_r2[0], 0.0);
        eval_roughness(&flat, 5, 5, &mut one).unwrap();
        assert!(one.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn tri_tpi_roughness_strict_nan_and_mask_propagation() {
        let pw = 5usize;
        let ph = 5usize;
        let vals: Vec<f32> = (0..pw * ph).map(|i| i as f32 * 1.5).collect();
        let mut valid = vec![0xFFu8; pw * ph];
        // Invalidate pixel (2, 2) — affects all 9 interior outputs of 3x3!
        valid[2 * pw + 2] = 0x00;
        let mut nan_plane = vec![0.0f32; pw * ph];
        mask_to_nan_plane(&vals, &valid, &mut nan_plane).unwrap();

        let mut out = vec![0.0f32; 9];
        let mut out_vals = vec![0.0f32; 9];
        let mut out_valid = vec![0u8; 9];

        eval_tri(&nan_plane, pw, ph, &mut out).unwrap();
        assert_eq!(
            nan_to_mask_plane(&out, &mut out_vals, &mut out_valid).unwrap(),
            Summary::NoneValid
        );

        eval_tpi(&nan_plane, pw, ph, Radius::new(1).unwrap(), &mut out).unwrap();
        assert_eq!(
            nan_to_mask_plane(&out, &mut out_vals, &mut out_valid).unwrap(),
            Summary::NoneValid
        );

        eval_roughness(&nan_plane, pw, ph, &mut out).unwrap();
        assert_eq!(
            nan_to_mask_plane(&out, &mut out_vals, &mut out_valid).unwrap(),
            Summary::NoneValid
        );

        // Invalidate only corner (0, 0) — affects only output (0, 0), leaving 8 valid outputs.
        let mut valid_corner = vec![0xFFu8; pw * ph];
        valid_corner[0] = 0x00;
        mask_to_nan_plane(&vals, &valid_corner, &mut nan_plane).unwrap();

        for kind in 0..3 {
            match kind {
                0 => eval_tri(&nan_plane, pw, ph, &mut out).unwrap(),
                1 => eval_tpi(&nan_plane, pw, ph, Radius::new(1).unwrap(), &mut out).unwrap(),
                _ => eval_roughness(&nan_plane, pw, ph, &mut out).unwrap(),
            }
            let summary = nan_to_mask_plane(&out, &mut out_vals, &mut out_valid).unwrap();
            assert_eq!(summary, Summary::Mixed);
            assert_eq!(out_valid[0], 0x00);
            assert!(out_valid[1..].iter().all(|&m| m == 0xFF));
        }

        // Infinity also propagates as NaN.
        let mut inf_plane = vals.clone();
        inf_plane[0] = f32::INFINITY;
        eval_tri(&inf_plane, pw, ph, &mut out).unwrap();
        assert!(out[0].is_nan());
        assert!(out[1..].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn terrain_rejects_invalid_sizes_without_writing() {
        let mut sentinel = [-99.0f32; 4];
        assert!(matches!(
            eval_tri(&[1.0; 4], 2, 2, &mut []),
            Ok(()) // 2x2 unpad(1) -> 0x0
        ));
        assert!(matches!(
            eval_tri(&[1.0; 1], 1, 1, &mut sentinel),
            Err(EvalError::PlaneTooSmall { halo: 1, .. })
        ));
        assert!(matches!(
            eval_tpi(&[1.0; 9], 3, 3, Radius::new(2).unwrap(), &mut sentinel),
            Err(EvalError::PlaneTooSmall { halo: 2, .. })
        ));
        assert!(matches!(
            eval_roughness(&[1.0; 8], 3, 3, &mut sentinel[..1]),
            Err(EvalError::BufferLen {
                needed: 9,
                got: 8,
                ..
            })
        ));
        assert_eq!(sentinel, [-99.0; 4]);
    }

    #[test]
    fn tpi_preserves_residual_under_mixed_sign_cancellation() {
        let h = 2.0_f32.powi(80);
        // [[2^80, 1, -2^80], [0, 0, 0], [0, 0, 0]]:
        // center = 0, neighbors sum = 1 -> TPI = 0 - 1/8 = -0.125 exact.
        let dem = [h, 1.0, -h, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut out = [0.0f32; 1];
        eval_tpi(&dem, 3, 3, Radius::new(1).unwrap(), &mut out).unwrap();
        assert_eq!(out[0].to_bits(), (-0.125_f32).to_bits());
    }
}
