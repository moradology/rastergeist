//! SAR speckle filters (`lee`, `gamma_map`) and cancellation-safe rolling local moments.
//!
//! Both filters operate on linear intensity (`f32` `NaN`-masked planes) with a validated positive
//! Equivalent Number of Looks ([`Looks`]), sharing [`LocalMoments`] computed in `f64`.
//!
//! ## Validity policy
//! - A non-finite center pixel (`NaN` or `±inf`) always produces `f32::NAN`.
//! - Non-finite neighbor pixels are excluded from the window's [`LocalMoments`].
//!
//! ## Numerical accuracy & cancellation protection
//! Rolling separable moments maintain compensated `sum` and `sum_sq`, `sum_abs`, sign counts, and
//! running rounding-error bounds, with periodic rebasing from the source plane every
//! [`REBASE_INTERVAL`] steps to prevent unbounded drift.
//!
//! Whenever a window exhibits:
//! - mixed signs (`pos_count > 0 && neg_count > 0`),
//! - ill-conditioned signed sum cancellation (`|sum| < COND_MEAN_THRESH * sum_abs`),
//! - ill-conditioned variance cancellation (`var < COND_VAR_THRESH * E[X^2]`),
//! - negative or non-finite rolling variance, or
//! - accumulated rolling error exceeding the rounding bound,
//!
//! the kernel falls back to an order-independent, direct-window exact-summation (`fsum` / Shewchuk
//! floating-point expansion) two-pass variance evaluation. This guarantees bit-identical `f64`
//! intermediate moments and filter outputs under extreme mixed-sign cancellation such as
//! `[2^80, -2^80, 3, -3]` and exact `0.0` variance on constant high-offset planes.

use crate::focal::{BufferRole, EvalError, PlaneSize, Radius};

/// Number of sliding steps between mandatory rolling-state rebases from source samples.
pub const REBASE_INTERVAL: u32 = 64;

/// Relative cancellation threshold for signed mean (`|sum| / sum_abs`).
const COND_MEAN_THRESH: f64 = 1e-4;

/// Relative cancellation threshold for one-pass variance (`(E[X^2] - E[X]^2) / E[X^2]`).
const COND_VAR_THRESH: f64 = 1e-4;

/// Relative accumulated rolling error bound above which we fall back to exact recomputation.
const ERR_REL_THRESH: f64 = 1e-10;

/// Validated positive Equivalent Number of Looks (ENL) for SAR speckle filters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Looks(f64);

impl Looks {
    /// Construct a validated positive, finite Equivalent Number of Looks.
    #[inline]
    pub fn new(looks: f64) -> Option<Self> {
        if looks.is_finite() && looks > 0.0 {
            Some(Self(looks))
        } else {
            None
        }
    }

    /// Construct from `f32`, validating finite and strictly positive.
    #[inline]
    pub fn from_f32(looks: f32) -> Option<Self> {
        Self::new(f64::from(looks))
    }

    /// Returns the validated positive looks value as `f64`.
    #[inline]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Exact/rolling local window moments in `f64` (population variance, `ddof = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalMoments {
    /// Number of valid finite samples in the window.
    pub count: u32,
    /// Local mean in `f64` (`NaN` when `count == 0`).
    pub mean: f64,
    /// Local population variance `E[(X - mean)^2]` in `f64` (`NaN` when `count == 0`).
    pub variance: f64,
}

/// Diagnostics counters tracking rolling fast-path, cancellation fallback, and rebasing activity.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RollingStats {
    /// Total valid windows evaluated.
    pub total_windows: u64,
    /// Windows satisfied by the O(1) rolling accumulator fast path.
    pub fast_path_windows: u64,
    /// Windows recomputed via the exact direct-window fallback.
    pub fallback_windows: u64,
    /// Number of periodic rolling-state rebases performed.
    pub rebase_count: u64,
}

/// Reusable scratch storage for speckle filters and rolling local moments.
#[derive(Debug, Default, Clone)]
pub struct SpeckleScratch {
    col_count: Vec<u32>,
    col_pos: Vec<u32>,
    col_neg: Vec<u32>,
    col_sum: Vec<f64>,
    col_sum_c: Vec<f64>,
    col_sum_abs: Vec<f64>,
    col_sum_sq: Vec<f64>,
    col_sum_sq_c: Vec<f64>,
    col_err: Vec<f64>,
    col_sq_err: Vec<f64>,
    exact_partials: Vec<f64>,
    stats: RollingStats,
}

impl SpeckleScratch {
    /// Create empty reusable scratch buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return accumulated diagnostics counters for evaluations using this scratch.
    #[inline]
    pub const fn stats(&self) -> RollingStats {
        self.stats
    }

    /// Reset diagnostics counters to zero.
    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = RollingStats::default();
    }

    fn prepare_cols(&mut self, width: usize) {
        self.col_count.resize(width, 0);
        self.col_pos.resize(width, 0);
        self.col_neg.resize(width, 0);
        self.col_sum.resize(width, 0.0);
        self.col_sum_c.resize(width, 0.0);
        self.col_sum_abs.resize(width, 0.0);
        self.col_sum_sq.resize(width, 0.0);
        self.col_sum_sq_c.resize(width, 0.0);
        self.col_err.resize(width, 0.0);
        self.col_sq_err.resize(width, 0.0);
    }
}

/// Exact floating-point summation using Shewchuk's adaptive non-overlapping expansion
/// with half-to-even rounding (identical to Python's `math.fsum`).
///
/// Order-independent and exact for all finite `f32` values and their squares in `f64`.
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

/// Round a Shewchuk non-overlapping expansion to the exact nearest `f64` (ties to even).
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

/// Neumaier compensated addition `(sum, comp) += delta`.
#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, delta: f64) {
    let t = *sum + delta;
    if sum.abs() >= delta.abs() {
        *comp += (*sum - t) + delta;
    } else {
        *comp += (delta - t) + *sum;
    }
    *sum = t;
}

/// Compute exact direct-window [`LocalMoments`] for a 1D slice using Shewchuk exact summation.
///
/// Non-finite samples are ignored.
pub fn direct_window_moments_1d(window: &[f32]) -> LocalMoments {
    let mut partials = Vec::new();
    direct_window_moments_1d_with_buf(window, &mut partials)
}

fn direct_window_moments_1d_with_buf(window: &[f32], partials: &mut Vec<f64>) -> LocalMoments {
    partials.clear();
    let mut count = 0u32;
    for &v in window {
        if v.is_finite() {
            exact_sum_add(partials, f64::from(v));
            count += 1;
        }
    }
    if count == 0 {
        return LocalMoments {
            count: 0,
            mean: f64::NAN,
            variance: f64::NAN,
        };
    }
    let n = f64::from(count);
    let mean = exact_sum_finish(partials) / n;

    partials.clear();
    for &v in window {
        if v.is_finite() {
            let d = f64::from(v) - mean;
            exact_sum_add(partials, d * d);
        }
    }
    let variance = (exact_sum_finish(partials) / n).max(0.0);
    LocalMoments {
        count,
        mean,
        variance,
    }
}

/// Compute exact direct-window [`LocalMoments`] for a 2D `(2r+1) × (2r+1)` window centered at
/// `(center_x, center_y)` in `plane` (row stride `padded_w`), using Shewchuk exact summation.
///
/// Non-finite samples are ignored. Returns empty (`count = 0`, `NaN`) if the window lies outside
/// `plane` or `padded_w == 0`.
pub fn direct_window_moments_2d(
    plane: &[f32],
    padded_w: usize,
    center_x: usize,
    center_y: usize,
    radius: Radius,
) -> LocalMoments {
    let r = radius.get();
    if padded_w == 0 || center_x < r || center_y < r {
        return LocalMoments {
            count: 0,
            mean: f64::NAN,
            variance: f64::NAN,
        };
    }
    let Some(x1) = center_x.checked_add(r) else {
        return LocalMoments {
            count: 0,
            mean: f64::NAN,
            variance: f64::NAN,
        };
    };
    let Some(y1) = center_y.checked_add(r) else {
        return LocalMoments {
            count: 0,
            mean: f64::NAN,
            variance: f64::NAN,
        };
    };
    if x1 >= padded_w {
        return LocalMoments {
            count: 0,
            mean: f64::NAN,
            variance: f64::NAN,
        };
    }
    let Some(max_idx) = y1.checked_mul(padded_w).and_then(|o| o.checked_add(x1)) else {
        return LocalMoments {
            count: 0,
            mean: f64::NAN,
            variance: f64::NAN,
        };
    };
    if max_idx >= plane.len() {
        return LocalMoments {
            count: 0,
            mean: f64::NAN,
            variance: f64::NAN,
        };
    }
    let mut partials = Vec::new();
    direct_window_moments_2d_with_buf(plane, padded_w, center_x, center_y, radius, &mut partials)
}

fn direct_window_moments_2d_with_buf(
    plane: &[f32],
    padded_w: usize,
    center_x: usize,
    center_y: usize,
    radius: Radius,
    partials: &mut Vec<f64>,
) -> LocalMoments {
    let r = radius.get();
    let y0 = center_y - r;
    let y1 = center_y + r;
    let x0 = center_x - r;
    let x1 = center_x + r;

    partials.clear();
    let mut count = 0u32;
    for y in y0..=y1 {
        let row = &plane[y * padded_w + x0..=y * padded_w + x1];
        for &v in row {
            if v.is_finite() {
                exact_sum_add(partials, f64::from(v));
                count += 1;
            }
        }
    }
    if count == 0 {
        return LocalMoments {
            count: 0,
            mean: f64::NAN,
            variance: f64::NAN,
        };
    }
    let n = f64::from(count);
    let mean = exact_sum_finish(partials) / n;

    partials.clear();
    for y in y0..=y1 {
        let row = &plane[y * padded_w + x0..=y * padded_w + x1];
        for &v in row {
            if v.is_finite() {
                let d = f64::from(v) - mean;
                exact_sum_add(partials, d * d);
            }
        }
    }
    let variance = (exact_sum_finish(partials) / n).max(0.0);
    LocalMoments {
        count,
        mean,
        variance,
    }
}

/// Evaluate the Lee (1980) linear-intensity MMSE speckle filter for a single sample in `f64`.
///
/// With equivalent number of looks `L = looks.get()`, speckle variance factor `C_u^2 = 1 / L`:
/// - If `center` is non-finite or `moments` is invalid/empty, returns `f64::NAN`.
/// - If `variance <= mean^2 / L` (homogeneous / constant), weight is `0` and returns `mean`.
/// - Otherwise `q = (mean^2 / L) / variance` (`w = 1 - q`):
///   - When `q == 0.0`, returns `center`.
///   - When `q < 0.5` (`w > 0.5`), uses the complementary form `center + q * (mean - center)`
///     to preserve small residuals when `w` approaches `1`.
///   - Otherwise uses `mean + ((variance - sigma_u2) / variance) * (center - mean)`.
#[inline]
pub fn lee_sample_f64(center: f64, moments: LocalMoments, looks: Looks) -> f64 {
    if !center.is_finite()
        || moments.count == 0
        || !moments.mean.is_finite()
        || !moments.variance.is_finite()
    {
        return f64::NAN;
    }
    let var = moments.variance.max(0.0);
    let mu = moments.mean;
    let sigma_u2 = (mu * mu) / looks.get();
    if var <= sigma_u2 || var == 0.0 {
        return mu;
    }
    let q = sigma_u2 / var;
    if q == 0.0 {
        center
    } else if q < 0.5 {
        center + q * (mu - center)
    } else {
        let weight = ((var - sigma_u2) / var).clamp(0.0, 1.0);
        mu + weight * (center - mu)
    }
}

/// Evaluate the Lopes et al. (1990/1993) three-region Gamma-MAP speckle filter for a single sample
/// in `f64`.
///
/// With `L = looks.get()`, `C_u^2 = 1 / L`, `C_max^2 = 2 / L`, `C_I^2 = variance / mean^2`:
/// - Non-finite `center` or invalid/empty `moments`: returns `f64::NAN`.
/// - Homogeneous (`variance == 0` or `C_I^2 <= C_u^2`): returns `mean`.
/// - Strong point target (`mean == 0` with `variance > 0`, or `C_I^2 >= C_max^2`): returns `center`.
/// - Heterogeneous (`C_u^2 < C_I^2 < C_max^2`):
///   - For positive intensity (`mean > 0 && center >= 0`), solves
///     `alpha * R^2 - mean * (alpha - L - 1) * R - L * mean * center = 0` with
///     `alpha = (1 + C_u^2) / (C_I^2 - C_u^2)` using a cancellation-free quadratic branch.
///   - For signed inputs outside the positive-intensity Gamma domain, falls back to
///     [`lee_sample_f64`].
#[inline]
pub fn gamma_map_sample_f64(center: f64, moments: LocalMoments, looks: Looks) -> f64 {
    if !center.is_finite()
        || moments.count == 0
        || !moments.mean.is_finite()
        || !moments.variance.is_finite()
    {
        return f64::NAN;
    }
    let var = moments.variance.max(0.0);
    let mu = moments.mean;
    let l = looks.get();
    let cu2 = 1.0 / l;
    let cmax2 = 2.0 / l;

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
        gamma_map_hetero_root(center, mu, alpha, l)
    } else {
        lee_sample_f64(center, moments, looks)
    }
}

/// Rolling window state used for both 1D and 2D horizontal sliding passes.
#[derive(Debug, Default, Clone, Copy)]
struct RollingAcc {
    count: u32,
    pos_count: u32,
    neg_count: u32,
    sum: f64,
    sum_c: f64,
    sum_abs: f64,
    sum_sq: f64,
    sum_sq_c: f64,
    err: f64,
    sq_err: f64,
}

/// Conservative uncertainty interval around rolling-window [`LocalMoments`].
#[derive(Debug, Clone, Copy)]
struct MomentsInterval {
    moments: LocalMoments,
    mean_lo: f64,
    mean_hi: f64,
    var_lo: f64,
    var_hi: f64,
}

impl RollingAcc {
    #[inline]
    fn add_sample(&mut self, v: f32) {
        if v.is_finite() {
            let x = f64::from(v);
            let ax = x.abs();
            let x2 = x * x;
            self.count += 1;
            if x > 0.0 {
                self.pos_count += 1;
            } else if x < 0.0 {
                self.neg_count += 1;
            }
            neumaier_add(&mut self.sum, &mut self.sum_c, x);
            self.sum_abs += ax;
            neumaier_add(&mut self.sum_sq, &mut self.sum_sq_c, x2);
            self.err += f64::EPSILON * (self.sum.abs() + ax);
            self.sq_err += f64::EPSILON * (self.sum_sq.abs() + x2);
        }
    }

    #[inline]
    fn remove_sample(&mut self, v: f32) {
        if v.is_finite() {
            let x = f64::from(v);
            let ax = x.abs();
            let x2 = x * x;
            self.count -= 1;
            if x > 0.0 {
                self.pos_count -= 1;
            } else if x < 0.0 {
                self.neg_count -= 1;
            }
            neumaier_add(&mut self.sum, &mut self.sum_c, -x);
            self.sum_abs = (self.sum_abs - ax).max(0.0);
            neumaier_add(&mut self.sum_sq, &mut self.sum_sq_c, -x2);
            self.err += f64::EPSILON * (self.sum.abs() + ax);
            self.sq_err += f64::EPSILON * (self.sum_sq.abs() + x2);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn add_col(
        &mut self,
        count: u32,
        pos: u32,
        neg: u32,
        sum: f64,
        sum_c: f64,
        sum_abs: f64,
        sum_sq: f64,
        sum_sq_c: f64,
        err: f64,
        sq_err: f64,
    ) {
        self.count += count;
        self.pos_count += pos;
        self.neg_count += neg;
        neumaier_add(&mut self.sum, &mut self.sum_c, sum);
        neumaier_add(&mut self.sum, &mut self.sum_c, sum_c);
        self.sum_abs += sum_abs;
        neumaier_add(&mut self.sum_sq, &mut self.sum_sq_c, sum_sq);
        neumaier_add(&mut self.sum_sq, &mut self.sum_sq_c, sum_sq_c);
        self.err += err + f64::EPSILON * (self.sum.abs() + sum_abs);
        self.sq_err += sq_err + f64::EPSILON * (self.sum_sq.abs() + (sum_sq + sum_sq_c).abs());
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn remove_col(
        &mut self,
        count: u32,
        pos: u32,
        neg: u32,
        sum: f64,
        sum_c: f64,
        sum_abs: f64,
        sum_sq: f64,
        sum_sq_c: f64,
        err: f64,
        sq_err: f64,
    ) {
        self.count -= count;
        self.pos_count -= pos;
        self.neg_count -= neg;
        neumaier_add(&mut self.sum, &mut self.sum_c, -sum);
        neumaier_add(&mut self.sum, &mut self.sum_c, -sum_c);
        self.sum_abs = (self.sum_abs - sum_abs).max(0.0);
        neumaier_add(&mut self.sum_sq, &mut self.sum_sq_c, -sum_sq);
        neumaier_add(&mut self.sum_sq, &mut self.sum_sq_c, -sum_sq_c);
        self.err += err + f64::EPSILON * (self.sum.abs() + sum_abs);
        self.sq_err += sq_err + f64::EPSILON * (self.sum_sq.abs() + (sum_sq + sum_sq_c).abs());
    }

    /// Attempt to extract well-conditioned [`MomentsInterval`] from rolling state.
    ///
    /// Returns `None` whenever any cancellation, sign-mixing, non-finite, negative-variance, or
    /// accumulated error condition requires exact direct-window recomputation.
    #[inline]
    fn try_moments_interval(&self) -> Option<MomentsInterval> {
        if self.count == 0 {
            let m = LocalMoments {
                count: 0,
                mean: f64::NAN,
                variance: f64::NAN,
            };
            return Some(MomentsInterval {
                moments: m,
                mean_lo: f64::NAN,
                mean_hi: f64::NAN,
                var_lo: f64::NAN,
                var_hi: f64::NAN,
            });
        }
        // Mixed-sign windows always take exact direct-window fallback to guarantee bit-exact
        // cancellation immunity (including cases like [-2^80, 3, -3]).
        if self.pos_count > 0 && self.neg_count > 0 {
            return None;
        }
        let s = self.sum + self.sum_c;
        let s_sq = self.sum_sq + self.sum_sq_c;
        if !(s.is_finite()
            && s_sq.is_finite()
            && self.sum_abs.is_finite()
            && self.err.is_finite()
            && self.sq_err.is_finite())
        {
            return None;
        }

        let abs_s = s.abs();
        if self.sum_abs > 0.0 {
            if abs_s < COND_MEAN_THRESH * self.sum_abs {
                return None;
            }
            if self.err > ERR_REL_THRESH * abs_s {
                return None;
            }
        } else if self.err > 0.0 {
            return None;
        }

        let n = f64::from(self.count);
        let mean = s / n;
        let e_x2 = s_sq / n;
        let raw_var = e_x2 - mean * mean;
        if !raw_var.is_finite() || raw_var < 0.0 {
            return None;
        }
        if e_x2 > 0.0 {
            if raw_var < COND_VAR_THRESH * e_x2 {
                return None;
            }
            if (self.sq_err / n) > ERR_REL_THRESH * raw_var {
                return None;
            }
        } else if self.sq_err > 0.0 {
            return None;
        }

        let s_err = self.err + 4.0 * f64::EPSILON * (abs_s + self.sum_abs);
        let mean_err = s_err / n + 2.0 * f64::EPSILON * mean.abs();
        let mean_lo = mean - mean_err;
        let mean_hi = mean + mean_err;

        let s_sq_err = self.sq_err + 4.0 * f64::EPSILON * s_sq.abs();
        let e_x2_err = s_sq_err / n + 2.0 * f64::EPSILON * e_x2.abs();

        let m_abs_lo = if mean_lo <= 0.0 && mean_hi >= 0.0 {
            0.0
        } else {
            mean_lo.abs().min(mean_hi.abs())
        };
        let m_abs_hi = mean_lo.abs().max(mean_hi.abs());
        let mean_sq_lo = m_abs_lo * m_abs_lo * (1.0 - 2.0 * f64::EPSILON);
        let mean_sq_hi = m_abs_hi * m_abs_hi * (1.0 + 2.0 * f64::EPSILON);

        let var_lo = ((e_x2 - e_x2_err) - mean_sq_hi - 4.0 * f64::EPSILON * e_x2).max(0.0);
        let var_hi = (e_x2 + e_x2_err) - mean_sq_lo + 4.0 * f64::EPSILON * e_x2;
        if !(mean_lo.is_finite() && mean_hi.is_finite() && var_lo.is_finite() && var_hi.is_finite())
        {
            return None;
        }

        Some(MomentsInterval {
            moments: LocalMoments {
                count: self.count,
                mean,
                variance: raw_var,
            },
            mean_lo,
            mean_hi,
            var_lo,
            var_hi,
        })
    }

    #[inline]
    fn try_moments(&self) -> Option<LocalMoments> {
        self.try_moments_interval().map(|iv| iv.moments)
    }
}

/// Attempt to evaluate Lee on a rolling [`MomentsInterval`] with guaranteed `f32` bit-exactness.
///
/// Returns `Some(val_f32)` only when the conservative output interval `[out_lo, out_hi]` does not
/// straddle the homogeneous threshold and rounds to a single unique `f32` bit pattern.
#[inline]
fn try_lee_fast_f32(center: f64, iv: MomentsInterval, looks: Looks) -> Option<f32> {
    if iv.moments.count == 0 {
        return Some(f32::NAN);
    }
    let m_abs_lo = if iv.mean_lo <= 0.0 && iv.mean_hi >= 0.0 {
        0.0
    } else {
        iv.mean_lo.abs().min(iv.mean_hi.abs())
    };
    let m_abs_hi = iv.mean_lo.abs().max(iv.mean_hi.abs());
    let l = looks.get();
    let sigma_u2_lo = (m_abs_lo * m_abs_lo / l) * (1.0 - 4.0 * f64::EPSILON);
    let sigma_u2_hi = (m_abs_hi * m_abs_hi / l) * (1.0 + 4.0 * f64::EPSILON);

    let (out_lo, out_hi) = if iv.var_hi <= sigma_u2_lo {
        // Strictly homogeneous: output = mean.
        (iv.mean_lo, iv.mean_hi)
    } else if iv.var_lo > sigma_u2_hi && iv.var_lo > 0.0 {
        // Strictly active: q = sigma_u2 / var in [q_lo, q_hi] subset [0, 1).
        let q_lo = ((sigma_u2_lo / iv.var_hi) * (1.0 - 4.0 * f64::EPSILON)).clamp(0.0, 1.0);
        let q_hi = ((sigma_u2_hi / iv.var_lo) * (1.0 + 4.0 * f64::EPSILON)).clamp(0.0, 1.0);
        if q_hi >= 1.0 {
            return None;
        }
        // Bilinear in (q, mu): extrema lie at the 4 corners of [q_lo, q_hi] x [mean_lo, mean_hi].
        let eval_corner = |q: f64, mu: f64| -> f64 {
            if q < 0.5 {
                center + q * (mu - center)
            } else {
                mu + (1.0 - q) * (center - mu)
            }
        };
        let c0 = eval_corner(q_lo, iv.mean_lo);
        let c1 = eval_corner(q_lo, iv.mean_hi);
        let c2 = eval_corner(q_hi, iv.mean_lo);
        let c3 = eval_corner(q_hi, iv.mean_hi);
        let lo = c0.min(c1).min(c2).min(c3);
        let hi = c0.max(c1).max(c2).max(c3);
        let scale = lo.abs().max(hi.abs()).max(center.abs()).max(m_abs_hi);
        let margin = 16.0 * f64::EPSILON * scale;
        (lo - margin, hi + margin)
    } else {
        // Straddles var == sigma_u2 threshold or var_lo == 0: fall back to exact.
        return None;
    };

    if !(out_lo.is_finite() && out_hi.is_finite()) {
        return None;
    }
    let f_lo = out_lo as f32;
    let f_hi = out_hi as f32;
    if f_lo.to_bits() == f_hi.to_bits() {
        Some(f_lo)
    } else {
        None
    }
}

/// Evaluate the positive-intensity Gamma-MAP heterogeneous root for `(center, mu, alpha, l)`.
#[inline]
fn gamma_map_hetero_root(center: f64, mu: f64, alpha: f64, l: f64) -> f64 {
    let b = alpha - l - 1.0;
    let mu_b = mu * b;
    let disc = (mu_b * mu_b + 4.0 * alpha * l * mu * center).max(0.0);
    let sqrt_disc = disc.sqrt();
    if b >= 0.0 {
        (mu_b + sqrt_disc) / (2.0 * alpha)
    } else {
        let denom = sqrt_disc - mu_b;
        if denom > 0.0 {
            (2.0 * l * mu * center) / denom
        } else {
            mu
        }
    }
}

/// Attempt to evaluate Gamma-MAP on a rolling [`MomentsInterval`] with guaranteed `f32`
/// bit-exactness and zero threshold misclassification.
#[inline]
fn try_gamma_map_fast_f32(center: f64, iv: MomentsInterval, looks: Looks) -> Option<f32> {
    if iv.moments.count == 0 {
        return Some(f32::NAN);
    }
    // Require strictly positive mean/variance interval and non-negative center on the fast path.
    if iv.mean_lo <= 0.0 || iv.var_lo <= 0.0 || center < 0.0 {
        return None;
    }
    let l = looks.get();
    let cu2 = 1.0 / l;
    let cmax2 = 2.0 / l;

    let ci_sq_lo = (iv.var_lo / (iv.mean_hi * iv.mean_hi)) * (1.0 - 4.0 * f64::EPSILON);
    let ci_sq_hi = (iv.var_hi / (iv.mean_lo * iv.mean_lo)) * (1.0 + 4.0 * f64::EPSILON);

    if ci_sq_hi < cu2 {
        // Strictly homogeneous: output = mean.
        let f_lo = iv.mean_lo as f32;
        let f_hi = iv.mean_hi as f32;
        if f_lo.to_bits() == f_hi.to_bits() {
            return Some(f_lo);
        }
        return None;
    }
    if ci_sq_lo > cmax2 {
        // Strictly strong target: output = center (exact, zero moment sensitivity).
        return Some(center as f32);
    }
    if ci_sq_lo <= cu2 || ci_sq_hi >= cmax2 {
        // Uncertainty interval overlaps cu2 (1/L) or cmax2 (2/L): must use exact moments.
        return None;
    }

    // Strictly heterogeneous: cu2 < ci_sq_lo <= ci_sq_hi < cmax2.
    let alpha_lo = ((1.0 + cu2) / (ci_sq_hi - cu2)) * (1.0 - 4.0 * f64::EPSILON);
    let alpha_hi = ((1.0 + cu2) / (ci_sq_lo - cu2)) * (1.0 + 4.0 * f64::EPSILON);
    if !(alpha_lo.is_finite() && alpha_hi.is_finite() && alpha_lo > 0.0) {
        return None;
    }

    let c0 = gamma_map_hetero_root(center, iv.mean_lo, alpha_lo, l);
    let c1 = gamma_map_hetero_root(center, iv.mean_lo, alpha_hi, l);
    let c2 = gamma_map_hetero_root(center, iv.mean_hi, alpha_lo, l);
    let c3 = gamma_map_hetero_root(center, iv.mean_hi, alpha_hi, l);
    let lo = c0.min(c1).min(c2).min(c3);
    let hi = c0.max(c1).max(c2).max(c3);
    let scale = lo.abs().max(hi.abs()).max(center.abs()).max(iv.mean_hi);
    let margin = 16.0 * f64::EPSILON * scale;
    let out_lo = lo - margin;
    let out_hi = hi + margin;
    if !(out_lo.is_finite() && out_hi.is_finite()) {
        return None;
    }
    let f_lo = out_lo as f32;
    let f_hi = out_hi as f32;
    if f_lo.to_bits() == f_hi.to_bits() {
        Some(f_lo)
    } else {
        None
    }
}

/// Evaluate 1D rolling-window [`LocalMoments`] with window width `2 * radius + 1`.
///
/// Output length must equal `samples.len() - 2 * radius`. Updates `scratch.stats()`.
pub fn eval_rolling_moments_1d(
    samples: &[f32],
    radius: Radius,
    scratch: &mut SpeckleScratch,
    out: &mut [LocalMoments],
) -> Result<(), EvalError> {
    let r = radius.get();
    let two_r = 2 * r;
    if samples.len() < two_r {
        return Err(EvalError::PlaneTooSmall {
            width: samples.len(),
            height: 1,
            halo: r,
        });
    }
    let out_len = samples.len() - two_r;
    if out.len() != out_len {
        return Err(EvalError::BufferLen {
            role: BufferRole::Output,
            needed: out_len,
            got: out.len(),
        });
    }
    if out_len == 0 {
        return Ok(());
    }

    let diameter = two_r + 1;
    let mut acc = RollingAcc::default();
    for &v in &samples[0..diameter] {
        acc.add_sample(v);
    }
    let mut steps_since_rebase = 0u32;

    for (ox, slot) in out.iter_mut().enumerate() {
        if ox > 0 {
            steps_since_rebase += 1;
            if steps_since_rebase >= REBASE_INTERVAL {
                acc = RollingAcc::default();
                for &v in &samples[ox..ox + diameter] {
                    acc.add_sample(v);
                }
                steps_since_rebase = 0;
                scratch.stats.rebase_count += 1;
            } else {
                acc.remove_sample(samples[ox - 1]);
                acc.add_sample(samples[ox + diameter - 1]);
            }
        }

        scratch.stats.total_windows += 1;
        if let Some(m) = acc.try_moments() {
            scratch.stats.fast_path_windows += 1;
            *slot = m;
        } else {
            scratch.stats.fallback_windows += 1;
            *slot = direct_window_moments_1d_with_buf(
                &samples[ox..ox + diameter],
                &mut scratch.exact_partials,
            );
        }
    }

    Ok(())
}

#[inline]
fn validate_2d(
    plane: &[f32],
    padded_w: usize,
    padded_h: usize,
    radius: Radius,
    out_len_actual: usize,
) -> Result<PlaneSize, EvalError> {
    let r = radius.get();
    let in_size = PlaneSize::new(padded_w, padded_h);
    let in_len = in_size.len().ok_or(EvalError::DimensionOverflow)?;
    let out_size = in_size.unpad(r).ok_or(EvalError::PlaneTooSmall {
        width: padded_w,
        height: padded_h,
        halo: r,
    })?;
    let out_len = out_size.len().ok_or(EvalError::DimensionOverflow)?;
    if plane.len() != in_len {
        return Err(EvalError::BufferLen {
            role: BufferRole::Input {
                slot: 0,
                band: None,
            },
            needed: in_len,
            got: plane.len(),
        });
    }
    if out_len_actual != out_len {
        return Err(EvalError::BufferLen {
            role: BufferRole::Output,
            needed: out_len,
            got: out_len_actual,
        });
    }
    Ok(out_size)
}

/// Rebuild all vertical column accumulators from rows `oy..oy + diameter`.
fn rebuild_columns(
    plane: &[f32],
    padded_w: usize,
    oy: usize,
    diameter: usize,
    scratch: &mut SpeckleScratch,
) {
    for x in 0..padded_w {
        let mut count = 0u32;
        let mut pos = 0u32;
        let mut neg = 0u32;
        let mut sum = 0.0_f64;
        let mut sum_c = 0.0_f64;
        let mut sum_abs = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut sum_sq_c = 0.0_f64;
        let mut err = 0.0_f64;
        let mut sq_err = 0.0_f64;

        for wy in oy..oy + diameter {
            let v = plane[wy * padded_w + x];
            if v.is_finite() {
                let xf = f64::from(v);
                let ax = xf.abs();
                let x2 = xf * xf;
                count += 1;
                if xf > 0.0 {
                    pos += 1;
                } else if xf < 0.0 {
                    neg += 1;
                }
                neumaier_add(&mut sum, &mut sum_c, xf);
                sum_abs += ax;
                neumaier_add(&mut sum_sq, &mut sum_sq_c, x2);
                err += f64::EPSILON * (sum.abs() + ax);
                sq_err += f64::EPSILON * (sum_sq.abs() + x2);
            }
        }
        scratch.col_count[x] = count;
        scratch.col_pos[x] = pos;
        scratch.col_neg[x] = neg;
        scratch.col_sum[x] = sum;
        scratch.col_sum_c[x] = sum_c;
        scratch.col_sum_abs[x] = sum_abs;
        scratch.col_sum_sq[x] = sum_sq;
        scratch.col_sum_sq_c[x] = sum_sq_c;
        scratch.col_err[x] = err;
        scratch.col_sq_err[x] = sq_err;
    }
}

/// Slide vertical column accumulators down by one row (removing `row_out`, adding `row_in`).
fn slide_columns(
    plane: &[f32],
    padded_w: usize,
    row_out: usize,
    row_in: usize,
    scratch: &mut SpeckleScratch,
) {
    let out_base = row_out * padded_w;
    let in_base = row_in * padded_w;
    for x in 0..padded_w {
        let vo = plane[out_base + x];
        if vo.is_finite() {
            let xf = f64::from(vo);
            let ax = xf.abs();
            let x2 = xf * xf;
            scratch.col_count[x] -= 1;
            if xf > 0.0 {
                scratch.col_pos[x] -= 1;
            } else if xf < 0.0 {
                scratch.col_neg[x] -= 1;
            }
            neumaier_add(&mut scratch.col_sum[x], &mut scratch.col_sum_c[x], -xf);
            scratch.col_sum_abs[x] = (scratch.col_sum_abs[x] - ax).max(0.0);
            neumaier_add(
                &mut scratch.col_sum_sq[x],
                &mut scratch.col_sum_sq_c[x],
                -x2,
            );
            scratch.col_err[x] += f64::EPSILON * (scratch.col_sum[x].abs() + ax);
            scratch.col_sq_err[x] += f64::EPSILON * (scratch.col_sum_sq[x].abs() + x2);
        }
        let vi = plane[in_base + x];
        if vi.is_finite() {
            let xf = f64::from(vi);
            let ax = xf.abs();
            let x2 = xf * xf;
            scratch.col_count[x] += 1;
            if xf > 0.0 {
                scratch.col_pos[x] += 1;
            } else if xf < 0.0 {
                scratch.col_neg[x] += 1;
            }
            neumaier_add(&mut scratch.col_sum[x], &mut scratch.col_sum_c[x], xf);
            scratch.col_sum_abs[x] += ax;
            neumaier_add(&mut scratch.col_sum_sq[x], &mut scratch.col_sum_sq_c[x], x2);
            scratch.col_err[x] += f64::EPSILON * (scratch.col_sum[x].abs() + ax);
            scratch.col_sq_err[x] += f64::EPSILON * (scratch.col_sum_sq[x].abs() + x2);
        }
    }
}

/// Rebuild horizontal rolling window accumulator from columns `ox..ox + diameter`.
#[inline]
fn rebuild_horiz(scratch: &SpeckleScratch, ox: usize, diameter: usize) -> RollingAcc {
    let mut acc = RollingAcc::default();
    for x in ox..ox + diameter {
        acc.add_col(
            scratch.col_count[x],
            scratch.col_pos[x],
            scratch.col_neg[x],
            scratch.col_sum[x],
            scratch.col_sum_c[x],
            scratch.col_sum_abs[x],
            scratch.col_sum_sq[x],
            scratch.col_sum_sq_c[x],
            scratch.col_err[x],
            scratch.col_sq_err[x],
        );
    }
    acc
}

/// Core 2D separable rolling-window driver invoking `emit(out_idx, cx, cy, center, &h_acc, ...)`.
fn drive_rolling_2d<F>(
    plane: &[f32],
    padded_w: usize,
    out_size: PlaneSize,
    radius: Radius,
    scratch: &mut SpeckleScratch,
    mut emit: F,
) where
    F: FnMut(usize, usize, usize, f32, &RollingAcc, &mut Vec<f64>, &mut RollingStats),
{
    if out_size.is_empty() {
        return;
    }
    let r = radius.get();
    let diameter = 2 * r + 1;
    let out_w = out_size.width;
    let out_h = out_size.height;

    scratch.prepare_cols(padded_w);
    rebuild_columns(plane, padded_w, 0, diameter, scratch);
    let mut rows_since_rebase = 0u32;

    for oy in 0..out_h {
        if oy > 0 {
            rows_since_rebase += 1;
            if rows_since_rebase >= REBASE_INTERVAL {
                rebuild_columns(plane, padded_w, oy, diameter, scratch);
                rows_since_rebase = 0;
                scratch.stats.rebase_count += 1;
            } else {
                slide_columns(plane, padded_w, oy - 1, oy + diameter - 1, scratch);
            }
        }

        let cy = oy + r;
        let out_row = oy * out_w;
        let mut h_acc = rebuild_horiz(scratch, 0, diameter);
        let mut cols_since_rebase = 0u32;

        for ox in 0..out_w {
            if ox > 0 {
                cols_since_rebase += 1;
                if cols_since_rebase >= REBASE_INTERVAL {
                    h_acc = rebuild_horiz(scratch, ox, diameter);
                    cols_since_rebase = 0;
                    scratch.stats.rebase_count += 1;
                } else {
                    let out_c = ox - 1;
                    let in_c = ox + diameter - 1;
                    h_acc.remove_col(
                        scratch.col_count[out_c],
                        scratch.col_pos[out_c],
                        scratch.col_neg[out_c],
                        scratch.col_sum[out_c],
                        scratch.col_sum_c[out_c],
                        scratch.col_sum_abs[out_c],
                        scratch.col_sum_sq[out_c],
                        scratch.col_sum_sq_c[out_c],
                        scratch.col_err[out_c],
                        scratch.col_sq_err[out_c],
                    );
                    h_acc.add_col(
                        scratch.col_count[in_c],
                        scratch.col_pos[in_c],
                        scratch.col_neg[in_c],
                        scratch.col_sum[in_c],
                        scratch.col_sum_c[in_c],
                        scratch.col_sum_abs[in_c],
                        scratch.col_sum_sq[in_c],
                        scratch.col_sum_sq_c[in_c],
                        scratch.col_err[in_c],
                        scratch.col_sq_err[in_c],
                    );
                }
            }

            let cx = ox + r;
            let center = plane[cy * padded_w + cx];
            emit(
                out_row + ox,
                cx,
                cy,
                center,
                &h_acc,
                &mut scratch.exact_partials,
                &mut scratch.stats,
            );
        }
    }
}

/// Evaluate 2D rolling [`LocalMoments`] for every interior pixel of an `r`-pixel halo-padded plane.
pub fn eval_local_moments_with_scratch(
    plane: &[f32],
    padded_w: usize,
    padded_h: usize,
    radius: Radius,
    scratch: &mut SpeckleScratch,
    out: &mut [LocalMoments],
) -> Result<(), EvalError> {
    let out_size = validate_2d(plane, padded_w, padded_h, radius, out.len())?;
    drive_rolling_2d(
        plane,
        padded_w,
        out_size,
        radius,
        scratch,
        |idx, cx, cy, _center, h_acc, partials, stats| {
            stats.total_windows += 1;
            out[idx] = if let Some(m) = h_acc.try_moments() {
                stats.fast_path_windows += 1;
                m
            } else {
                stats.fallback_windows += 1;
                direct_window_moments_2d_with_buf(plane, padded_w, cx, cy, radius, partials)
            };
        },
    );
    Ok(())
}

/// Evaluate the Lee speckle filter over an `r`-pixel halo-padded linear-intensity plane using
/// reusable [`SpeckleScratch`].
pub fn eval_lee_with_scratch(
    plane: &[f32],
    padded_w: usize,
    padded_h: usize,
    radius: Radius,
    looks: Looks,
    scratch: &mut SpeckleScratch,
    out: &mut [f32],
) -> Result<(), EvalError> {
    let out_size = validate_2d(plane, padded_w, padded_h, radius, out.len())?;
    drive_rolling_2d(
        plane,
        padded_w,
        out_size,
        radius,
        scratch,
        |idx, cx, cy, center, h_acc, partials, stats| {
            if !center.is_finite() {
                out[idx] = f32::NAN;
                return;
            }
            stats.total_windows += 1;
            let c = f64::from(center);
            if let Some(iv) = h_acc.try_moments_interval()
                && let Some(val_f32) = try_lee_fast_f32(c, iv, looks)
            {
                stats.fast_path_windows += 1;
                out[idx] = val_f32;
                return;
            }
            stats.fallback_windows += 1;
            let exact =
                direct_window_moments_2d_with_buf(plane, padded_w, cx, cy, radius, partials);
            out[idx] = lee_sample_f64(c, exact, looks) as f32;
        },
    );
    Ok(())
}

/// Evaluate the Lee speckle filter over an `r`-pixel halo-padded linear-intensity plane.
pub fn eval_lee(
    plane: &[f32],
    padded_w: usize,
    padded_h: usize,
    radius: Radius,
    looks: Looks,
    out: &mut [f32],
) -> Result<(), EvalError> {
    let mut scratch = SpeckleScratch::new();
    eval_lee_with_scratch(plane, padded_w, padded_h, radius, looks, &mut scratch, out)
}

/// Evaluate the Gamma-MAP speckle filter over an `r`-pixel halo-padded linear-intensity plane using
/// reusable [`SpeckleScratch`].
pub fn eval_gamma_map_with_scratch(
    plane: &[f32],
    padded_w: usize,
    padded_h: usize,
    radius: Radius,
    looks: Looks,
    scratch: &mut SpeckleScratch,
    out: &mut [f32],
) -> Result<(), EvalError> {
    let out_size = validate_2d(plane, padded_w, padded_h, radius, out.len())?;
    drive_rolling_2d(
        plane,
        padded_w,
        out_size,
        radius,
        scratch,
        |idx, cx, cy, center, h_acc, partials, stats| {
            if !center.is_finite() {
                out[idx] = f32::NAN;
                return;
            }
            stats.total_windows += 1;
            let c = f64::from(center);
            if let Some(iv) = h_acc.try_moments_interval()
                && let Some(val_f32) = try_gamma_map_fast_f32(c, iv, looks)
            {
                stats.fast_path_windows += 1;
                out[idx] = val_f32;
                return;
            }
            stats.fallback_windows += 1;
            let exact =
                direct_window_moments_2d_with_buf(plane, padded_w, cx, cy, radius, partials);
            out[idx] = gamma_map_sample_f64(c, exact, looks) as f32;
        },
    );
    Ok(())
}

/// Evaluate the Gamma-MAP speckle filter over an `r`-pixel halo-padded linear-intensity plane.
pub fn eval_gamma_map(
    plane: &[f32],
    padded_w: usize,
    padded_h: usize,
    radius: Radius,
    looks: Looks,
    out: &mut [f32],
) -> Result<(), EvalError> {
    let mut scratch = SpeckleScratch::new();
    eval_gamma_map_with_scratch(plane, padded_w, padded_h, radius, looks, &mut scratch, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_validation_rejects_nonpositive_and_nonfinite() {
        assert!(Looks::new(0.0).is_none());
        assert!(Looks::new(-1.0).is_none());
        assert!(Looks::new(f64::NAN).is_none());
        assert!(Looks::new(f64::INFINITY).is_none());
        assert_eq!(Looks::new(4.0).unwrap().get(), 4.0);
        assert_eq!(Looks::from_f32(1.5).unwrap().get(), 1.5);
    }

    #[test]
    fn exact_sum_is_permutation_invariant_under_extreme_cancellation() {
        let h = 2.0_f64.powi(80);
        let orders = [
            [h, -h, 3.0],
            [h, 3.0, -h],
            [3.0, h, -h],
            [3.0, -h, h],
            [-h, 3.0, h],
            [-h, h, 3.0],
        ];
        let mut buf = Vec::new();
        for seq in orders {
            buf.clear();
            for x in seq {
                exact_sum_add(&mut buf, x);
            }
            assert_eq!(exact_sum_finish(&buf).to_bits(), 3.0_f64.to_bits());
        }
    }

    #[test]
    fn speckle_rejects_invalid_buffer_lengths_and_small_planes() {
        let r = Radius::new(2).unwrap();
        let looks = Looks::new(4.0).unwrap();
        let mut out = [0.0f32; 4];
        assert!(matches!(
            eval_lee(&[1.0; 9], 3, 3, r, looks, &mut out),
            Err(EvalError::PlaneTooSmall { halo: 2, .. })
        ));
        assert!(matches!(
            eval_gamma_map(&[1.0; 24], 5, 5, r, looks, &mut out[..1]),
            Err(EvalError::BufferLen {
                needed: 25,
                got: 24,
                ..
            })
        ));
    }

    #[test]
    fn direct_window_moments_2d_guards_invalid_bounds_without_panicking() {
        let r = Radius::new(1).unwrap();
        let plane = [1.0f32; 9];
        for (pw, cx, cy) in [
            (0, 1, 1),
            (3, 0, 1),
            (3, 1, 0),
            (3, 2, 1),
            (3, 1, 2),
            (3, usize::MAX, 1),
            (3, 1, usize::MAX),
        ] {
            let m = direct_window_moments_2d(&plane, pw, cx, cy, r);
            assert_eq!(m.count, 0);
            assert!(m.mean.is_nan());
            assert!(m.variance.is_nan());
        }
    }

    #[test]
    fn invalid_center_skips_exact_fallback_work() {
        let h = 2.0_f32.powi(80);
        // Mixed-sign window that would normally trigger fallback, but center is NaN.
        let plane = [h, -h, 3.0, h, f32::NAN, 3.0, h, -h, 3.0];
        let r = Radius::new(1).unwrap();
        let looks = Looks::new(4.0).unwrap();
        let mut out = [0.0f32; 1];
        let mut scratch = SpeckleScratch::new();
        eval_lee_with_scratch(&plane, 3, 3, r, looks, &mut scratch, &mut out).unwrap();
        assert!(out[0].is_nan());
        assert_eq!(scratch.stats().fallback_windows, 0);
        assert_eq!(scratch.stats().total_windows, 0);

        eval_gamma_map_with_scratch(&plane, 3, 3, r, looks, &mut scratch, &mut out).unwrap();
        assert!(out[0].is_nan());
        assert_eq!(scratch.stats().fallback_windows, 0);
        assert_eq!(scratch.stats().total_windows, 0);
    }
}
