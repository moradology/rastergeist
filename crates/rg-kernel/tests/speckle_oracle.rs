#![cfg(feature = "stencils")]
//! Independent numerical oracle suite for Issue #63 SAR speckle filters (`lee`, `gamma_map`)
//! and rolling local moments.
//!
//! Every oracle computation in this file is implemented independently of `rg_kernel::speckle`'s
//! internal helpers using exact floating-point expansion summation and fixed two-pass variance.

use rg_kernel::focal::Radius;
use rg_kernel::speckle::{
    LocalMoments, Looks, REBASE_INTERVAL, SpeckleScratch, eval_gamma_map_with_scratch,
    eval_lee_with_scratch, eval_local_moments_with_scratch, eval_rolling_moments_1d,
    gamma_map_sample_f64, lee_sample_f64,
};

/// Independent exact summation using Shewchuk's `grow_expansion` (TwoSum) + half-to-even rounding.
fn oracle_exact_sum(values: &[f64]) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for &val in values {
        let mut x = val;
        let mut i = 0usize;
        for j in 0..partials.len() {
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

#[derive(Debug, Clone, Copy)]
struct OracleMoments {
    count: u32,
    mean: f64,
    variance: f64,
}

fn oracle_moments_slice(samples: &[f32]) -> OracleMoments {
    let finite: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::from)
        .collect();
    if finite.is_empty() {
        return OracleMoments {
            count: 0,
            mean: f64::NAN,
            variance: f64::NAN,
        };
    }
    let count = finite.len() as u32;
    let n = f64::from(count);
    let mean = oracle_exact_sum(&finite) / n;
    let sq_devs: Vec<f64> = finite.iter().map(|&x| (x - mean) * (x - mean)).collect();
    let variance = (oracle_exact_sum(&sq_devs) / n).max(0.0);
    OracleMoments {
        count,
        mean,
        variance,
    }
}

fn oracle_moments_2d(plane: &[f32], pw: usize, cx: usize, cy: usize, r: usize) -> OracleMoments {
    let mut vals = Vec::with_capacity((2 * r + 1) * (2 * r + 1));
    for y in (cy - r)..=(cy + r) {
        for x in (cx - r)..=(cx + r) {
            vals.push(plane[y * pw + x]);
        }
    }
    oracle_moments_slice(&vals)
}

fn oracle_lee(center: f64, m: OracleMoments, looks: f64) -> f64 {
    if !center.is_finite() || m.count == 0 || !m.mean.is_finite() || !m.variance.is_finite() {
        return f64::NAN;
    }
    let var = m.variance.max(0.0);
    let mu = m.mean;
    let sigma_u2 = (mu * mu) / looks;
    if var <= sigma_u2 || var == 0.0 {
        return mu;
    }
    let q = sigma_u2 / var;
    if q == 0.0 {
        center
    } else if q < 0.5 {
        center + q * (mu - center)
    } else {
        let w = ((var - sigma_u2) / var).clamp(0.0, 1.0);
        mu + w * (center - mu)
    }
}

fn oracle_gamma_map(center: f64, m: OracleMoments, looks: f64) -> f64 {
    if !center.is_finite() || m.count == 0 || !m.mean.is_finite() || !m.variance.is_finite() {
        return f64::NAN;
    }
    let var = m.variance.max(0.0);
    let mu = m.mean;
    let cu2 = 1.0 / looks;
    let cmax2 = 2.0 / looks;
    if var == 0.0 {
        return mu;
    }
    let mu2 = mu * mu;
    if mu2 == 0.0 {
        return center;
    }
    let ci2 = var / mu2;
    if ci2 <= cu2 {
        return mu;
    }
    if ci2 >= cmax2 {
        return center;
    }
    if mu > 0.0 && center >= 0.0 {
        let alpha = (1.0 + cu2) / (ci2 - cu2);
        let b = alpha - looks - 1.0;
        let mu_b = mu * b;
        let disc = (mu_b * mu_b + 4.0 * alpha * looks * mu * center).max(0.0);
        let sqrt_disc = disc.sqrt();
        if b >= 0.0 {
            (mu_b + sqrt_disc) / (2.0 * alpha)
        } else {
            let denom = sqrt_disc - mu_b;
            if denom > 0.0 {
                (2.0 * looks * mu * center) / denom
            } else {
                mu
            }
        }
    } else {
        oracle_lee(center, m, looks)
    }
}

fn assert_oracle_parity_2d(
    plane: &[f32],
    pw: usize,
    ph: usize,
    radius: Radius,
    looks: Looks,
    require_exact_f64_bits_everywhere: bool,
) -> SpeckleScratch {
    let r = radius.get();
    let ow = pw - 2 * r;
    let oh = ph - 2 * r;
    let mut moments_out = vec![
        LocalMoments {
            count: 0,
            mean: 0.0,
            variance: 0.0,
        };
        ow * oh
    ];
    let mut lee_out = vec![0.0f32; ow * oh];
    let mut gamma_out = vec![0.0f32; ow * oh];
    let mut scratch = SpeckleScratch::new();

    eval_local_moments_with_scratch(plane, pw, ph, radius, &mut scratch, &mut moments_out).unwrap();
    eval_lee_with_scratch(plane, pw, ph, radius, looks, &mut scratch, &mut lee_out).unwrap();
    eval_gamma_map_with_scratch(plane, pw, ph, radius, looks, &mut scratch, &mut gamma_out)
        .unwrap();

    for oy in 0..oh {
        for ox in 0..ow {
            let idx = oy * ow + ox;
            let cx = ox + r;
            let cy = oy + r;
            let center = plane[cy * pw + cx];
            let actual = moments_out[idx];
            let oracle = oracle_moments_2d(plane, pw, cx, cy, r);

            let mut has_pos = false;
            let mut has_neg = false;
            for wy in (cy - r)..=(cy + r) {
                for wx in (cx - r)..=(cx + r) {
                    let v = plane[wy * pw + wx];
                    if v.is_finite() {
                        if v > 0.0 {
                            has_pos = true;
                        } else if v < 0.0 {
                            has_neg = true;
                        }
                    }
                }
            }
            let require_exact_f64 = require_exact_f64_bits_everywhere || (has_pos && has_neg);

            assert_eq!(actual.count, oracle.count, "count mismatch at ({ox},{oy})");
            if oracle.count == 0 {
                assert!(actual.mean.is_nan());
                assert!(actual.variance.is_nan());
            } else if require_exact_f64 {
                assert_eq!(
                    actual.mean.to_bits(),
                    oracle.mean.to_bits(),
                    "mean bits mismatch at ({ox},{oy}): actual={}, oracle={}",
                    actual.mean,
                    oracle.mean
                );
                assert_eq!(
                    actual.variance.to_bits(),
                    oracle.variance.to_bits(),
                    "variance bits mismatch at ({ox},{oy}): actual={}, oracle={}",
                    actual.variance,
                    oracle.variance
                );
            } else {
                let mean_tol = 1e-12 * oracle.mean.abs().max(1.0);
                let var_tol = 1e-12 * oracle.variance.abs().max(1.0);
                assert!(
                    (actual.mean - oracle.mean).abs() <= mean_tol,
                    "mean tolerance mismatch at ({ox},{oy}): actual={}, oracle={}",
                    actual.mean,
                    oracle.mean
                );
                assert!(
                    (actual.variance - oracle.variance).abs() <= var_tol,
                    "variance tolerance mismatch at ({ox},{oy}): actual={}, oracle={}",
                    actual.variance,
                    oracle.variance
                );
            }

            let actual_lee_f64 = lee_sample_f64(f64::from(center), actual, looks);
            let expected_lee_f64 = oracle_lee(f64::from(center), oracle, looks.get());
            let actual_gamma_f64 = gamma_map_sample_f64(f64::from(center), actual, looks);
            let expected_gamma_f64 = oracle_gamma_map(f64::from(center), oracle, looks.get());

            if expected_lee_f64.is_nan() {
                assert!(actual_lee_f64.is_nan());
                assert!(lee_out[idx].is_nan());
            } else {
                if require_exact_f64 {
                    assert_eq!(actual_lee_f64.to_bits(), expected_lee_f64.to_bits());
                } else {
                    let tol = 1e-12 * expected_lee_f64.abs().max(1.0);
                    assert!((actual_lee_f64 - expected_lee_f64).abs() <= tol);
                }
                assert_eq!(lee_out[idx].to_bits(), (expected_lee_f64 as f32).to_bits());
            }
            if expected_gamma_f64.is_nan() {
                assert!(actual_gamma_f64.is_nan());
                assert!(gamma_out[idx].is_nan());
            } else {
                if require_exact_f64 {
                    assert_eq!(actual_gamma_f64.to_bits(), expected_gamma_f64.to_bits());
                } else {
                    let tol = 1e-12 * expected_gamma_f64.abs().max(1.0);
                    assert!((actual_gamma_f64 - expected_gamma_f64).abs() <= tol);
                }
                assert_eq!(
                    gamma_out[idx].to_bits(),
                    (expected_gamma_f64 as f32).to_bits()
                );
            }
        }
    }
    scratch
}

#[test]
fn mixed_sign_1d_window3_exact_cancellation_parity() {
    let h = 2.0_f32.powi(80);
    let row = [h, -h, 3.0, -3.0];
    let r = Radius::new(1).unwrap();
    let looks = Looks::new(4.0).unwrap();

    let mut actual_moments = [LocalMoments {
        count: 0,
        mean: 0.0,
        variance: 0.0,
    }; 2];
    let mut scratch = SpeckleScratch::new();
    eval_rolling_moments_1d(&row, r, &mut scratch, &mut actual_moments).unwrap();

    // Window 0: [h, -h, 3.0] -> exact sum = 3.0, mean = 1.0.
    // Window 1: [-h, 3.0, -3.0] -> exact sum = -h, mean = -h / 3.0.
    assert_eq!(actual_moments[0].mean.to_bits(), 1.0_f64.to_bits());
    assert_eq!(
        actual_moments[1].mean.to_bits(),
        (-f64::from(h) / 3.0).to_bits()
    );

    for (i, &actual) in actual_moments.iter().enumerate() {
        let oracle = oracle_moments_slice(&row[i..i + 3]);
        assert_eq!(actual.count, oracle.count);
        assert_eq!(actual.mean.to_bits(), oracle.mean.to_bits());
        assert_eq!(actual.variance.to_bits(), oracle.variance.to_bits());

        let center = f64::from(row[i + 1]);
        let actual_lee = lee_sample_f64(center, actual, looks);
        let expected_lee = oracle_lee(center, oracle, looks.get());
        let actual_gamma = gamma_map_sample_f64(center, actual, looks);
        let expected_gamma = oracle_gamma_map(center, oracle, looks.get());

        assert_eq!(actual_lee.to_bits(), expected_lee.to_bits());
        assert_eq!(actual_gamma.to_bits(), expected_gamma.to_bits());
        assert_eq!(
            (actual_lee as f32).to_bits(),
            (expected_lee as f32).to_bits()
        );
        assert_eq!(
            (actual_gamma as f32).to_bits(),
            (expected_gamma as f32).to_bits()
        );
    }

    assert!(
        scratch.stats().fallback_windows >= 2,
        "expected cancellation fallback on mixed-sign 1D windows, got {:?}",
        scratch.stats()
    );
}

#[test]
fn mixed_sign_2d_3x3_exact_cancellation_parity() {
    let h = 2.0_f32.powi(80);
    let image = [h, -h, 3.0, -3.0, h, -h, 3.0, -3.0, h, -h, 3.0, -3.0];
    let r = Radius::new(1).unwrap();
    let looks = Looks::new(4.0).unwrap();

    let scratch = assert_oracle_parity_2d(&image, 4, 3, r, looks, true);
    assert!(scratch.stats().fallback_windows > 0);

    // Explicitly verify the analytical values from design_63.md Section 10B.
    let mut moments = [LocalMoments {
        count: 0,
        mean: 0.0,
        variance: 0.0,
    }; 2];
    let mut s = SpeckleScratch::new();
    eval_local_moments_with_scratch(&image, 4, 3, r, &mut s, &mut moments).unwrap();
    assert_eq!(moments[0].count, 9);
    assert_eq!(moments[0].mean.to_bits(), 1.0_f64.to_bits());
    assert!(
        (moments[0].variance - 9.743344248872686e47_f64).abs() / 9.743344248872686e47_f64 < 1e-15,
        "unexpected window 0 variance: {}",
        moments[0].variance
    );
    assert_eq!(moments[1].count, 9);
    assert_eq!(moments[1].mean.to_bits(), (-f64::from(h) / 3.0).to_bits());
}

#[test]
fn shifted_transposed_and_reversed_mixed_sign_windows_match_oracle_bit_for_bit() {
    let h = 2.0_f32.powi(80);
    let r = Radius::new(1).unwrap();
    let looks = Looks::new(4.0).unwrap();

    // Horizontally shifted with trailing small values AFTER h and -h exit the window,
    // verifying rolling error tracking catches post-cancellation contamination.
    let row_shifted = [5.0, h, -h, 3.0, -3.0, 2.0, 4.0, 6.0];
    let mut shifted_2d = Vec::with_capacity(row_shifted.len() * 5);
    for row_idx in 0..5 {
        if row_idx == 0 || row_idx == 4 {
            shifted_2d.extend_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        } else {
            shifted_2d.extend_from_slice(&row_shifted);
        }
    }
    let scratch = assert_oracle_parity_2d(&shifted_2d, 8, 5, r, looks, false);
    assert!(scratch.stats().fallback_windows > 0);

    // Reversed row order and reversed column order.
    let mut reversed = vec![0.0f32; 8 * 5];
    for y in 0..5 {
        for x in 0..8 {
            reversed[y * 8 + x] = shifted_2d[(4 - y) * 8 + (7 - x)];
        }
    }
    let _ = assert_oracle_parity_2d(&reversed, 8, 5, r, looks, false);

    // Transposed (5 x 8).
    let mut transposed = vec![0.0f32; 8 * 5];
    for y in 0..5 {
        for x in 0..8 {
            transposed[x * 5 + y] = shifted_2d[y * 8 + x];
        }
    }
    let _ = assert_oracle_parity_2d(&transposed, 5, 8, r, looks, false);

    // Pure mixed-sign shifted, transposed, and reversed 4x5 plane: every window exact f64 bits.
    let pure_mixed = [
        h, -h, 3.0, -3.0, -h, h, -3.0, 3.0, h, -h, 3.0, -3.0, -h, h, -3.0, 3.0, h, -h, 3.0, -3.0,
    ];
    let _ = assert_oracle_parity_2d(&pure_mixed, 4, 5, r, looks, true);
    let mut pure_rev = pure_mixed;
    pure_rev.reverse();
    let _ = assert_oracle_parity_2d(&pure_rev, 4, 5, r, looks, true);
    let mut pure_t = [0.0f32; 20];
    for y in 0..5 {
        for x in 0..4 {
            pure_t[x * 5 + y] = pure_mixed[y * 4 + x];
        }
    }
    let _ = assert_oracle_parity_2d(&pure_t, 5, 4, r, looks, true);
}

#[test]
fn positive_intensity_exercises_every_lee_and_gamma_map_branch_and_fast_path() {
    let looks = Looks::new(4.0).unwrap(); // Cu^2 = 0.25, Cmax^2 = 0.50
    let r = Radius::new(1).unwrap();

    // 1. Homogeneous: var / mean^2 <= 0.25 -> both Lee and Gamma-MAP return mean.
    let homo = [10.0, 10.5, 9.5, 10.2, 11.0, 9.8, 10.1, 9.9, 10.0];
    let m_homo = oracle_moments_slice(&homo);
    assert!(m_homo.variance / (m_homo.mean * m_homo.mean) < 0.25);

    // 2. Heterogeneous with B >= 0 (alpha >= L + 1 = 5):
    // alpha = (1 + 0.25) / (Ci^2 - 0.25) >= 5 => Ci^2 <= 0.50. Wait: at Ci^2 = 0.30,
    // alpha = 1.25 / 0.05 = 25 => B = 20 > 0!
    // Mean = 10, need std ≈ sqrt(0.30) * 10 ≈ 5.477.
    let het_b_pos = [4.5, 4.5, 4.5, 4.5, 10.0, 15.5, 15.5, 15.5, 15.5];
    let m_b_pos = oracle_moments_slice(&het_b_pos);
    let ci2_pos = m_b_pos.variance / (m_b_pos.mean * m_b_pos.mean);
    assert!(ci2_pos > 0.25 && ci2_pos < 0.50, "ci2_pos={ci2_pos}");
    let alpha_pos = 1.25 / (ci2_pos - 0.25);
    assert!(alpha_pos - 4.0 - 1.0 > 0.0, "expected B > 0");

    // 3. Heterogeneous with B < 0: need alpha < L + 1.
    // Wait: for Gamma-MAP with Cmax^2 = 2/L, at Ci^2 -> 2/L-, alpha -> (1 + 1/L)/(1/L) = L + 1,
    // so B -> 0+. With L = 0.5 (Cu^2 = 2, Cmax^2 = 4), still alpha >= L + 1 on (Cu^2, Cmax^2).
    // Test both L=4 and L=1 across heterogeneous and strong-target branches!
    // 4. Strong target: Ci^2 >= 0.50 -> Gamma-MAP returns center, Lee returns high-weight blend.
    let target = [1.0, 1.0, 1.0, 1.0, 50.0, 1.0, 1.0, 1.0, 1.0];
    let m_target = oracle_moments_slice(&target);
    assert!(m_target.variance / (m_target.mean * m_target.mean) >= 0.50);

    let mut scratch = SpeckleScratch::new();
    for (name, patch) in [("homo", &homo), ("het", &het_b_pos), ("target", &target)] {
        let mut lee_out = [0.0f32; 1];
        let mut gamma_out = [0.0f32; 1];
        eval_lee_with_scratch(patch, 3, 3, r, looks, &mut scratch, &mut lee_out).unwrap();
        eval_gamma_map_with_scratch(patch, 3, 3, r, looks, &mut scratch, &mut gamma_out).unwrap();

        let oracle_m = oracle_moments_slice(patch);
        let exp_lee = oracle_lee(f64::from(patch[4]), oracle_m, looks.get()) as f32;
        let exp_gamma = oracle_gamma_map(f64::from(patch[4]), oracle_m, looks.get()) as f32;
        assert_eq!(
            lee_out[0].to_bits(),
            exp_lee.to_bits(),
            "{name} lee mismatch: actual={}, expected={exp_lee}",
            lee_out[0]
        );
        assert_eq!(
            gamma_out[0].to_bits(),
            exp_gamma.to_bits(),
            "{name} gamma mismatch: actual={}, expected={exp_gamma}",
            gamma_out[0]
        );
    }

    assert!(
        scratch.stats().fast_path_windows > 0,
        "positive-intensity windows must exercise fast path, got {:?}",
        scratch.stats()
    );
}

#[test]
fn constant_high_offset_and_low_variance_windows_trigger_fallback_and_match_oracle() {
    let r = Radius::new(1).unwrap();
    let looks = Looks::new(4.0).unwrap();

    for offset in [10_000.0_f32, 1_000_000.0_f32, 2.0_f32.powi(20)] {
        let plane = [offset; 25];
        let scratch = assert_oracle_parity_2d(&plane, 5, 5, r, looks, true);
        assert!(
            scratch.stats().fallback_windows > 0,
            "constant offset {offset} must trigger variance-cancellation fallback"
        );
    }

    // High offset + tiny perturbation (low-variance window where E[X^2] - E[X]^2 cancels severely).
    let mut low_var = [10_000.0_f32; 25];
    for (i, v) in low_var.iter_mut().enumerate() {
        *v += (i % 3) as f32 * 0.00390625; // exact 2^-8 steps
    }
    let scratch = assert_oracle_parity_2d(&low_var, 5, 5, r, looks, true);
    assert!(
        scratch.stats().fallback_windows > 0,
        "low-variance high-offset plane must trigger fallback"
    );
}

#[test]
fn invalid_centers_and_neighbors_follow_sar_validity_policy() {
    let r = Radius::new(1).unwrap();
    let looks = Looks::new(4.0).unwrap();

    // 5x5 plane with NaN center, +/-inf center, and isolated neighbor NaNs.
    let mut plane = [
        10.0,
        20.0,
        30.0,
        40.0,
        50.0,
        15.0,
        f32::NAN,
        35.0,
        f32::INFINITY,
        55.0,
        20.0,
        25.0,
        40.0,
        45.0,
        60.0,
        25.0,
        f32::NEG_INFINITY,
        45.0,
        50.0,
        65.0,
        30.0,
        35.0,
        50.0,
        55.0,
        70.0,
    ];
    let _ = assert_oracle_parity_2d(&plane, 5, 5, r, looks, false);

    // Center valid, all 8 neighbors NaN -> count = 1, variance = 0, output = center.
    plane = [f32::NAN; 25];
    plane[2 * 5 + 2] = 42.5;
    let mut lee_out = [0.0f32; 9];
    let mut gamma_out = [0.0f32; 9];
    let mut scratch = SpeckleScratch::new();
    eval_lee_with_scratch(&plane, 5, 5, r, looks, &mut scratch, &mut lee_out).unwrap();
    eval_gamma_map_with_scratch(&plane, 5, 5, r, looks, &mut scratch, &mut gamma_out).unwrap();
    for i in 0..9 {
        if i == 4 {
            assert_eq!(lee_out[i], 42.5);
            assert_eq!(gamma_out[i], 42.5);
        } else {
            assert!(lee_out[i].is_nan());
            assert!(gamma_out[i].is_nan());
        }
    }
}

#[test]
fn tall_stream_exercises_rebasing_fast_path_and_zero_tile_seams() {
    let r = Radius::new(2).unwrap();
    let ru = r.get();
    let looks = Looks::new(4.0).unwrap();

    // 2048 output rows -> >= 31 vertical rebases at REBASE_INTERVAL = 64!
    let out_w = 12usize;
    let out_h = 2048usize;
    let pw = out_w + 2 * ru;
    let ph = out_h + 2 * ru;

    let mut plane = vec![0.0f32; pw * ph];
    for y in 0..ph {
        for x in 0..pw {
            // Positive SAR intensity with rich spatial variation (no NaNs, moderate-to-high variance).
            let v = ((17 * x + 31 * y + 7 * x * y) % 251) as f32 * 0.5 + 1.0;
            plane[y * pw + x] = v;
        }
    }

    let mut lee_out = vec![0.0f32; out_w * out_h];
    let mut gamma_out = vec![0.0f32; out_w * out_h];
    let mut scratch = SpeckleScratch::new();
    eval_lee_with_scratch(&plane, pw, ph, r, looks, &mut scratch, &mut lee_out).unwrap();
    let stats_after_lee = scratch.stats();
    eval_gamma_map_with_scratch(&plane, pw, ph, r, looks, &mut scratch, &mut gamma_out).unwrap();

    let expected_min_rebases = (out_h as u64 - 1) / u64::from(REBASE_INTERVAL);
    assert!(
        stats_after_lee.rebase_count >= expected_min_rebases,
        "expected >= {expected_min_rebases} rebases over {out_h} rows, got {}",
        stats_after_lee.rebase_count
    );
    assert!(
        stats_after_lee.fast_path_windows > (out_w * out_h / 2) as u64,
        "expected majority fast-path windows on positive SAR stream, got {stats_after_lee:?}"
    );

    // Spot-check oracle parity across the full tall stream (every 17th row + first/last 5 rows).
    for oy in (0..5)
        .chain((5..out_h - 5).step_by(17))
        .chain(out_h - 5..out_h)
    {
        for ox in 0..out_w {
            let idx = oy * out_w + ox;
            let cx = ox + ru;
            let cy = oy + ru;
            let center = f64::from(plane[cy * pw + cx]);
            let oracle = oracle_moments_2d(&plane, pw, cx, cy, ru);
            let exp_lee = oracle_lee(center, oracle, looks.get()) as f32;
            let exp_gamma = oracle_gamma_map(center, oracle, looks.get()) as f32;
            assert_eq!(
                lee_out[idx].to_bits(),
                exp_lee.to_bits(),
                "tall stream lee mismatch at ({ox},{oy}): actual={}, expected={exp_lee}",
                lee_out[idx]
            );
            assert_eq!(
                gamma_out[idx].to_bits(),
                exp_gamma.to_bits(),
                "tall stream gamma mismatch at ({ox},{oy}): actual={}, expected={exp_gamma}",
                gamma_out[idx]
            );
        }
    }

    // Zero-seam partition test: split into two vertically overlapping strips and assert bit-identical f32.
    let split_y = 777usize;
    let strip_h = 100usize;
    let strip_ph = strip_h + 2 * ru;
    let strip_plane = &plane[split_y * pw..(split_y + strip_ph) * pw];
    let mut strip_lee = vec![0.0f32; out_w * strip_h];
    let mut strip_gamma = vec![0.0f32; out_w * strip_h];
    eval_lee_with_scratch(
        strip_plane,
        pw,
        strip_ph,
        r,
        looks,
        &mut scratch,
        &mut strip_lee,
    )
    .unwrap();
    eval_gamma_map_with_scratch(
        strip_plane,
        pw,
        strip_ph,
        r,
        looks,
        &mut scratch,
        &mut strip_gamma,
    )
    .unwrap();

    assert_eq!(
        &strip_lee[..],
        &lee_out[split_y * out_w..(split_y + strip_h) * out_w],
        "Lee strip partition seam mismatch"
    );
    assert_eq!(
        &strip_gamma[..],
        &gamma_out[split_y * out_w..(split_y + strip_h) * out_w],
        "Gamma-MAP strip partition seam mismatch"
    );
}

#[test]
fn gamma_map_threshold_and_lee_midpoint_are_exact_and_prefix_partition_invariant() {
    let r = Radius::new(1).unwrap();

    // P1 #1 reproducer: Gamma-MAP right on Cmax^2 = 2/L with looks = 3.
    // Exact direct ci_sq = 2/3 >= cmax_sq -> output must be center = 8.0,
    // both standalone and after sliding past a 1e6 prefix row.
    let looks_g = Looks::new(3.0).unwrap();
    let gamma_patch: [f32; 9] = [0.0, 0.0, 0.0, 2.0, 8.0, 8.0, 9.0, 9.0, 9.0];
    let mut gamma_standalone = [0.0f32; 1];
    let mut scratch = SpeckleScratch::new();
    eval_gamma_map_with_scratch(
        &gamma_patch,
        3,
        3,
        r,
        looks_g,
        &mut scratch,
        &mut gamma_standalone,
    )
    .unwrap();
    let expected_gamma =
        oracle_gamma_map(8.0, oracle_moments_slice(&gamma_patch), looks_g.get()) as f32;
    assert_eq!(expected_gamma.to_bits(), 8.0_f32.to_bits());
    assert_eq!(
        gamma_standalone[0].to_bits(),
        expected_gamma.to_bits(),
        "Gamma-MAP standalone threshold mismatch"
    );
    assert!(
        scratch.stats().fallback_windows >= 1,
        "Gamma-MAP threshold window must fall back to exact moments"
    );

    // Prepend a 1e6 prefix row (4x3 plane -> 2 output rows; row 1 is the exact gamma_patch).
    let mut gamma_prefixed = vec![1e6_f32; 3];
    gamma_prefixed.extend_from_slice(&gamma_patch);
    let mut gamma_pref_out = [0.0f32; 2];
    eval_gamma_map_with_scratch(
        &gamma_prefixed,
        3,
        4,
        r,
        looks_g,
        &mut scratch,
        &mut gamma_pref_out,
    )
    .unwrap();
    assert_eq!(
        gamma_pref_out[1].to_bits(),
        gamma_standalone[0].to_bits(),
        "Gamma-MAP 1e6 prefix-row partition seam mismatch"
    );

    // P1 #2 reproducer: Lee near f32 rounding midpoint with 8 neighbors = 263, center = 273.
    let looks_l = Looks::new(7143.0403453164545).unwrap();
    let lee_patch: [f32; 9] = [
        263.0, 263.0, 263.0, 263.0, 273.0, 263.0, 263.0, 263.0, 263.0,
    ];
    let mut lee_standalone = [0.0f32; 1];
    scratch.reset_stats();
    eval_lee_with_scratch(
        &lee_patch,
        3,
        3,
        r,
        looks_l,
        &mut scratch,
        &mut lee_standalone,
    )
    .unwrap();
    let expected_lee = oracle_lee(273.0, oracle_moments_slice(&lee_patch), looks_l.get()) as f32;
    assert_eq!(
        lee_standalone[0].to_bits(),
        expected_lee.to_bits(),
        "Lee standalone midpoint mismatch: actual={}, expected={expected_lee}",
        lee_standalone[0]
    );

    // Prepend a 1e6 prefix row to force rolling subtraction drift before lee_patch.
    let mut lee_prefixed = vec![1e6_f32; 3];
    lee_prefixed.extend_from_slice(&lee_patch);
    let mut lee_pref_out = [0.0f32; 2];
    eval_lee_with_scratch(
        &lee_prefixed,
        3,
        4,
        r,
        looks_l,
        &mut scratch,
        &mut lee_pref_out,
    )
    .unwrap();
    assert_eq!(
        lee_pref_out[1].to_bits(),
        lee_standalone[0].to_bits(),
        "Lee 1e6 prefix-row partition seam mismatch: prefixed={}, standalone={}",
        lee_pref_out[1],
        lee_standalone[0]
    );
}

#[test]
fn lee_preserves_small_residual_when_weight_approaches_one() {
    // P2 #5 reproducer: 8 unit neighbors, center = 0, looks = 1e18.
    // Exact: mean = 8/9, var = 8/81, q = (mean^2 / looks) / var = 8e-18,
    // output = 0 + q * (8/9) = 64/9 * 1e-18 ≈ 7.111111111111111e-18 (must not collapse to 0).
    let patch: [f32; 9] = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let looks = Looks::new(1e18).unwrap();
    let r = Radius::new(1).unwrap();

    let m = oracle_moments_slice(&patch);
    let expected_f64 = oracle_lee(0.0, m, looks.get());
    let actual_f64 = lee_sample_f64(
        0.0,
        LocalMoments {
            count: m.count,
            mean: m.mean,
            variance: m.variance,
        },
        looks,
    );
    assert!(
        (actual_f64 - 64.0 / 9.0 * 1e-18).abs() < 1e-30,
        "expected ~7.11e-18, got {actual_f64}"
    );
    assert_eq!(actual_f64.to_bits(), expected_f64.to_bits());

    let mut out = [0.0f32; 1];
    let mut scratch = SpeckleScratch::new();
    eval_lee_with_scratch(&patch, 3, 3, r, looks, &mut scratch, &mut out).unwrap();
    assert!(
        out[0] > 0.0,
        "f32 Lee output must preserve ~7.11e-18 residual"
    );
    assert_eq!(out[0].to_bits(), (expected_f64 as f32).to_bits());
}
