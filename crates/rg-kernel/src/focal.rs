//! Halo-aware 2D focal/spatial operators and geodesic terrain helpers backed by [`rastermath`].
//!
//! This module prepares the M2 focal/DEM stencil surface (#63) on top of `rastermath`'s
//! zero-dependency, subtraction-free `O(1)/px` separable Van Herk / Gil-Werman window kernels
//! (`focal_mean`, `focal_std`, `focal_min`, `focal_max`) and 3×3 Sobel gradients (`dx`, `dy`,
//! `grad`), while keeping `rg-kernel`'s three-state validity masks and `#90` pointwise SIMD VM
//! untouched.

use rg_core::Summary;

use crate::math_fast::{fast_atan_f32, fast_atan2_f32};
pub use rastermath::{
    BufferRole, EvalError, Gradient, PlaneScratch, PlaneSize, Radius, SpatialOp, SpatialProgram,
    WindowStat,
};

/// Per-axis physical pixel spacing in meters for geodesic DEM terrain derivatives.
///
/// Native geographic DEMs (e.g. USGS 3DEP NAD83 at 40°N) have `dx_m != dy_m` by
/// `cos(lat)`. Passing separate `dx_m` and `dy_m` avoids slope/aspect distortion on
/// non-conformal or geographic grids.
///
/// Both axes are validated on construction to be finite and strictly positive (`> 0.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainSpacing {
    dx_m: f32,
    dy_m: f32,
}

impl TerrainSpacing {
    /// Construct validated per-axis pixel spacing in meters. Returns `None` if either axis is
    /// non-finite or `<= 0.0`.
    #[inline]
    pub fn new(dx_m: f32, dy_m: f32) -> Option<Self> {
        if dx_m.is_finite() && dy_m.is_finite() && dx_m > 0.0 && dy_m > 0.0 {
            Some(Self { dx_m, dy_m })
        } else {
            None
        }
    }

    /// East-west pixel spacing in meters (always finite and `> 0.0`).
    #[inline]
    pub const fn dx_m(self) -> f32 {
        self.dx_m
    }

    /// North-south pixel spacing in meters (always finite and `> 0.0`).
    #[inline]
    pub const fn dy_m(self) -> f32 {
        self.dy_m
    }

    /// Construct isotropic spacing (`dx_m == dy_m == meters`).
    #[inline]
    pub fn isotropic(meters: f32) -> Option<Self> {
        Self::new(meters, meters)
    }

    /// Approximate physical pixel spacing in meters for a geographic grid `(dx_deg, dy_deg)`
    /// at latitude `lat_deg` (degrees, `|lat_deg| < 90.0`).
    #[inline]
    pub fn from_degrees_at_lat(dx_deg: f64, dy_deg: f64, lat_deg: f64) -> Option<Self> {
        if !dx_deg.is_finite()
            || !dy_deg.is_finite()
            || !lat_deg.is_finite()
            || dx_deg <= 0.0
            || dy_deg <= 0.0
            || lat_deg.abs() >= 90.0
        {
            return None;
        }
        // Mean WGS84 equatorial arc length per degree (2 * pi * 6_378_137 / 360).
        const METERS_PER_DEG: f64 = 111_319.490_793_273_57;
        let cos_lat = lat_deg.to_radians().cos();
        let dx_m = (dx_deg * METERS_PER_DEG * cos_lat) as f32;
        let dy_m = (dy_deg * METERS_PER_DEG) as f32;
        Self::new(dx_m, dy_m)
    }
}

/// Convert an `rg-kernel` value + `u8` validity-mask plane into a `NaN`-masked `f32` plane
/// suitable for [`SpatialOp`] and [`SpatialProgram`] evaluation.
///
/// Invalid lanes (`valid[i] == 0`) become `f32::NAN`; valid lanes keep `values[i]`.
/// Returns [`EvalError::BufferLen`] without modifying `out` if slice lengths do not match.
pub fn mask_to_nan_plane(values: &[f32], valid: &[u8], out: &mut [f32]) -> Result<(), EvalError> {
    if valid.len() != values.len() {
        return Err(EvalError::BufferLen {
            role: BufferRole::Input {
                slot: 1,
                band: None,
            },
            needed: values.len(),
            got: valid.len(),
        });
    }
    if out.len() != values.len() {
        return Err(EvalError::BufferLen {
            role: BufferRole::Output,
            needed: values.len(),
            got: out.len(),
        });
    }
    for i in 0..values.len() {
        out[i] = if valid[i] != 0 { values[i] } else { f32::NAN };
    }
    Ok(())
}

/// Convert a `NaN`-masked `f32` focal output plane back into `rg-kernel`'s value + `u8`
/// validity-mask representation (`NaN` -> `0.0` with mask `0x00`), returning its [`Summary`].
///
/// Returns [`EvalError::BufferLen`] without modifying outputs if slice lengths do not match.
pub fn nan_to_mask_plane(
    values: &[f32],
    out_values: &mut [f32],
    out_valid: &mut [u8],
) -> Result<Summary, EvalError> {
    if out_values.len() != values.len() {
        return Err(EvalError::BufferLen {
            role: BufferRole::Output,
            needed: values.len(),
            got: out_values.len(),
        });
    }
    if out_valid.len() != values.len() {
        return Err(EvalError::BufferLen {
            role: BufferRole::Output,
            needed: values.len(),
            got: out_valid.len(),
        });
    }
    let mut any_valid = false;
    let mut any_invalid = false;
    for i in 0..values.len() {
        let v = values[i];
        if v.is_nan() {
            out_values[i] = 0.0;
            out_valid[i] = 0x00;
            any_invalid = true;
        } else {
            out_values[i] = v;
            out_valid[i] = 0xFF;
            any_valid = true;
        }
    }
    Ok(match (any_valid, any_invalid) {
        (true, false) => Summary::AllValid,
        (false, true) => Summary::NoneValid,
        (false, false) => Summary::AllValid,
        (true, true) => Summary::Mixed,
    })
}

/// Evaluate Horn's 3×3 geodesic slope (radians in `[0, pi/2]`) and aspect (radians clockwise
/// from North in `[0, 2*pi)`, `NaN` on flat terrain) over a 1-pixel halo-padded DEM plane
/// without extra heap allocations.
///
/// Uses `rastermath`'s cancellation-resistant Sobel `Dx`/`Dy` kernels divided by
/// [`TerrainSpacing::dx_m`] and [`TerrainSpacing::dy_m`], and the fast `atan` / `atan2`
/// kernels in `math_fast`.
pub fn eval_slope_aspect(
    dem: &[f32],
    padded_w: usize,
    padded_h: usize,
    spacing: TerrainSpacing,
    scratch: &mut PlaneScratch,
    slope_rad_out: &mut [f32],
    aspect_rad_out: &mut [f32],
) -> Result<(), EvalError> {
    let out_size =
        SpatialOp::Gradient(Gradient::Dx).output_size(PlaneSize::new(padded_w, padded_h))?;
    let out_len = out_size.len().ok_or(EvalError::DimensionOverflow)?;

    // Reuse output slices to hold raw pixel-unit Sobel gx / gy without temporary allocation.
    SpatialOp::Gradient(Gradient::Dx).eval_with_scratch(
        dem,
        padded_w,
        padded_h,
        scratch,
        slope_rad_out,
    )?;
    SpatialOp::Gradient(Gradient::Dy).eval_with_scratch(
        dem,
        padded_w,
        padded_h,
        scratch,
        aspect_rad_out,
    )?;

    debug_assert!(
        spacing.dx_m.is_finite()
            && spacing.dy_m.is_finite()
            && spacing.dx_m > 0.0
            && spacing.dy_m > 0.0
    );
    let inv_dx = 1.0 / spacing.dx_m;
    let inv_dy = 1.0 / spacing.dy_m;
    let tau = core::f32::consts::TAU;

    for i in 0..out_len {
        let gx = slope_rad_out[i];
        let gy = aspect_rad_out[i];
        if gx.is_nan() || gy.is_nan() {
            slope_rad_out[i] = f32::NAN;
            aspect_rad_out[i] = f32::NAN;
            continue;
        }
        let dz_dx = gx * inv_dx;
        let dz_dy = gy * inv_dy;
        let grad_mag = dz_dx.hypot(dz_dy);
        slope_rad_out[i] = fast_atan_f32(grad_mag);
        if dz_dx == 0.0 && dz_dy == 0.0 {
            aspect_rad_out[i] = f32::NAN;
        } else {
            // Downhill vector in (east, north) coordinates is (-dz_dx, +dz_dy) because
            // raster rows increase southward.
            let mut az = fast_atan2_f32(-dz_dx, dz_dy);
            if az < 0.0 {
                az += tau;
            }
            if az >= tau || az == 0.0 {
                az = 0.0;
            }
            aspect_rad_out[i] = az;
        }
    }
    Ok(())
}

/// Evaluate Horn's 3×3 geodesic slope and aspect with per-row physical spacing.
///
/// `row_spacings` must have length `padded_h - 2` (one [`TerrainSpacing`] per output row),
/// allowing geographic DEM strips to apply latitude-dependent spacing per row without allocating.
#[cfg(feature = "stencils")]
pub fn eval_slope_aspect_per_row(
    dem: &[f32],
    padded_w: usize,
    padded_h: usize,
    row_spacings: &[TerrainSpacing],
    scratch: &mut PlaneScratch,
    slope_rad_out: &mut [f32],
    aspect_rad_out: &mut [f32],
) -> Result<(), EvalError> {
    let out_size =
        SpatialOp::Gradient(Gradient::Dx).output_size(PlaneSize::new(padded_w, padded_h))?;
    let _out_len = out_size.len().ok_or(EvalError::DimensionOverflow)?;
    if row_spacings.len() != out_size.height {
        return Err(EvalError::BufferLen {
            role: BufferRole::Input {
                slot: 1,
                band: None,
            },
            needed: out_size.height,
            got: row_spacings.len(),
        });
    }

    SpatialOp::Gradient(Gradient::Dx).eval_with_scratch(
        dem,
        padded_w,
        padded_h,
        scratch,
        slope_rad_out,
    )?;
    SpatialOp::Gradient(Gradient::Dy).eval_with_scratch(
        dem,
        padded_w,
        padded_h,
        scratch,
        aspect_rad_out,
    )?;

    let out_w = out_size.width;
    let tau = core::f32::consts::TAU;

    for (y, &spacing) in row_spacings.iter().enumerate() {
        let inv_dx = 1.0 / spacing.dx_m;
        let inv_dy = 1.0 / spacing.dy_m;
        let row_off = y * out_w;
        let dem_row0 = y * padded_w;
        let dem_row1 = (y + 1) * padded_w;
        let dem_row2 = (y + 2) * padded_w;
        for x in 0..out_w {
            let i = row_off + x;
            let gx = slope_rad_out[i];
            let gy = aspect_rad_out[i];
            let window_finite = dem[dem_row0 + x].is_finite()
                && dem[dem_row0 + x + 1].is_finite()
                && dem[dem_row0 + x + 2].is_finite()
                && dem[dem_row1 + x].is_finite()
                && dem[dem_row1 + x + 1].is_finite()
                && dem[dem_row1 + x + 2].is_finite()
                && dem[dem_row2 + x].is_finite()
                && dem[dem_row2 + x + 1].is_finite()
                && dem[dem_row2 + x + 2].is_finite();
            if !window_finite || !gx.is_finite() || !gy.is_finite() {
                slope_rad_out[i] = f32::NAN;
                aspect_rad_out[i] = f32::NAN;
                continue;
            }
            let dz_dx = gx * inv_dx;
            let dz_dy = gy * inv_dy;
            let grad_mag = dz_dx.hypot(dz_dy);
            slope_rad_out[i] = fast_atan_f32(grad_mag);
            if dz_dx == 0.0 && dz_dy == 0.0 {
                aspect_rad_out[i] = f32::NAN;
            } else {
                let mut az = fast_atan2_f32(-dz_dx, dz_dy);
                if az < 0.0 {
                    az += tau;
                }
                if az >= tau || az == 0.0 {
                    az = 0.0;
                }
                aspect_rad_out[i] = az;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focal_mean_and_std_handle_high_offset_and_multiscale_cancellation() {
        let mut scratch = PlaneScratch::new();
        let mean_op = SpatialOp::Window {
            stat: WindowStat::Mean,
            radius: Radius::new(1).unwrap(),
        };
        let std_op = SpatialOp::Window {
            stat: WindowStat::Std,
            radius: Radius::new(1).unwrap(),
        };

        // Constant high-offset reflectance plane: std must be exact 0.0, mean exact 10_000.0.
        let high = [10_000.0f32; 9];
        let mut out_mean = [0.0f32; 1];
        let mut out_std = [0.0f32; 1];
        mean_op
            .eval_with_scratch(&high, 3, 3, &mut scratch, &mut out_mean)
            .unwrap();
        std_op
            .eval_with_scratch(&high, 3, 3, &mut scratch, &mut out_std)
            .unwrap();
        assert_eq!(out_mean[0], 10_000.0);
        assert_eq!(out_std[0], 0.0);

        // Mixed-sign extreme cancellation in a 3x3 window: [+1e20, -1e20, 3, -3, 9, 0, 0, 0, 0]
        // Exact sum is 9.0 across 9 samples -> exact mean is 1.0.
        let cancel = [1e20_f32, -1e20_f32, 3.0, -3.0, 9.0, 0.0, 0.0, 0.0, 0.0];
        mean_op
            .eval_with_scratch(&cancel, 3, 3, &mut scratch, &mut out_mean)
            .unwrap();
        assert!(
            (out_mean[0] - 1.0).abs() < 1e-5,
            "expected mean 1.0 under cancellation, got {}",
            out_mean[0]
        );
    }

    #[test]
    fn sloped_geographic_dem_at_40n_respects_per_axis_spacing() {
        // Issue #63 criterion 1: sloped geographic DEM at 40°N where dx_m != dy_m by cos(40°).
        let spacing =
            TerrainSpacing::from_degrees_at_lat(1.0 / 3600.0, 1.0 / 3600.0, 40.0).unwrap();
        assert!(
            (spacing.dx_m() / spacing.dy_m() - 40.0_f32.to_radians().cos()).abs() < 1e-5,
            "dx_m/dy_m should match cos(40°)"
        );

        // Plane z(x, y) = 0.25 * (x * dx_m) + 0.5 * (y * dy_m):
        // True dz/dx_m = 0.25 (uphill east), dz/dy_m = 0.5 (uphill south).
        // Downhill vector is (-0.25 east, +0.5 north).
        let w = 6usize;
        let h = 6usize;
        let mut dem = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                dem[y * w + x] =
                    100.0 + 0.25 * (x as f32 * spacing.dx_m()) + 0.5 * (y as f32 * spacing.dy_m());
            }
        }
        let out_len = (w - 2) * (h - 2);
        let mut slope = vec![0.0f32; out_len];
        let mut aspect = vec![0.0f32; out_len];
        let mut scratch = PlaneScratch::new();
        eval_slope_aspect(&dem, w, h, spacing, &mut scratch, &mut slope, &mut aspect).unwrap();

        let expected_slope = 0.25_f32.hypot(0.5).atan();
        let expected_aspect = (-0.25_f32).atan2(0.5) + core::f32::consts::TAU;
        for i in 0..out_len {
            assert!(
                (slope[i] - expected_slope).abs() < 1e-5,
                "slope[{i}]={}, expected {expected_slope}",
                slope[i]
            );
            assert!(
                (aspect[i] - expected_aspect).abs() < 1e-5,
                "aspect[{i}]={}, expected {expected_aspect}",
                aspect[i]
            );
        }
    }

    #[test]
    fn halo_padded_tiles_have_zero_boundary_seams() {
        // Issue #63 criterion 3: evaluating a full plane vs two adjacent halo-padded tiles
        // produces bit-identical interior pixels across the seam.
        let radius = Radius::new(2).unwrap();
        let op = SpatialOp::Window {
            stat: WindowStat::Mean,
            radius,
        };
        let halo = op.halo();
        let tile_w = 8usize;
        let full_out_w = tile_w * 2;
        let out_h = 8usize;
        let padded_w = full_out_w + 2 * halo;
        let padded_h = out_h + 2 * halo;

        let mut full_src = vec![0.0f32; padded_w * padded_h];
        for y in 0..padded_h {
            for x in 0..padded_w {
                full_src[y * padded_w + x] = ((x * 7 + y * 13) % 29) as f32 * 0.5;
            }
        }

        let mut full_out = vec![0.0f32; full_out_w * out_h];
        op.eval(&full_src, padded_w, padded_h, &mut full_out)
            .unwrap();

        // Extract left and right halo-padded tiles (each (tile_w + 2*halo) x (out_h + 2*halo)).
        let sub_pw = tile_w + 2 * halo;
        let mut left_src = vec![0.0f32; sub_pw * padded_h];
        let mut right_src = vec![0.0f32; sub_pw * padded_h];
        for y in 0..padded_h {
            left_src[y * sub_pw..(y + 1) * sub_pw]
                .copy_from_slice(&full_src[y * padded_w..y * padded_w + sub_pw]);
            right_src[y * sub_pw..(y + 1) * sub_pw]
                .copy_from_slice(&full_src[y * padded_w + tile_w..y * padded_w + tile_w + sub_pw]);
        }

        let mut left_out = vec![0.0f32; tile_w * out_h];
        let mut right_out = vec![0.0f32; tile_w * out_h];
        op.eval(&left_src, sub_pw, padded_h, &mut left_out).unwrap();
        op.eval(&right_src, sub_pw, padded_h, &mut right_out)
            .unwrap();

        for y in 0..out_h {
            assert_eq!(
                &left_out[y * tile_w..(y + 1) * tile_w],
                &full_out[y * full_out_w..y * full_out_w + tile_w],
                "left tile mismatch at row {y}"
            );
            assert_eq!(
                &right_out[y * tile_w..(y + 1) * tile_w],
                &full_out[y * full_out_w + tile_w..(y + 1) * full_out_w],
                "right tile mismatch at row {y}"
            );
        }
    }

    #[test]
    fn mask_nan_plane_round_trip_preserves_summary() {
        let vals = [1.0f32, 99.0, 3.0, -4.0];
        let valid = [0xFFu8, 0x00, 0xFF, 0xFF];
        let mut nan_plane = [0.0f32; 4];
        mask_to_nan_plane(&vals, &valid, &mut nan_plane).unwrap();
        assert!(nan_plane[1].is_nan());
        assert_eq!(nan_plane[0], 1.0);

        let mut back_vals = [0.0f32; 4];
        let mut back_valid = [0u8; 4];
        let summary = nan_to_mask_plane(&nan_plane, &mut back_vals, &mut back_valid).unwrap();
        assert_eq!(summary, Summary::Mixed);
        assert_eq!(back_vals, [1.0, 0.0, 3.0, -4.0]);
        assert_eq!(back_valid, valid);
    }

    #[test]
    fn mask_adapters_reject_mismatched_lengths_without_touching_outputs() {
        let vals = [1.0f32, 2.0, 3.0, 4.0];
        let valid = [0xFFu8; 4];
        let mut sentinel_f32 = [-42.0f32; 3];
        let mut sentinel_u8 = [0xAAu8; 3];

        assert!(matches!(
            mask_to_nan_plane(&vals, &valid[..3], &mut [0.0; 4]),
            Err(EvalError::BufferLen {
                needed: 4,
                got: 3,
                ..
            })
        ));
        assert!(matches!(
            mask_to_nan_plane(&vals, &valid, &mut sentinel_f32),
            Err(EvalError::BufferLen {
                needed: 4,
                got: 3,
                ..
            })
        ));
        assert_eq!(sentinel_f32, [-42.0; 3]);

        assert!(matches!(
            nan_to_mask_plane(&vals, &mut sentinel_f32, &mut [0u8; 4]),
            Err(EvalError::BufferLen {
                needed: 4,
                got: 3,
                ..
            })
        ));
        assert_eq!(sentinel_f32, [-42.0; 3]);

        assert!(matches!(
            nan_to_mask_plane(&vals, &mut [0.0; 4], &mut sentinel_u8),
            Err(EvalError::BufferLen {
                needed: 4,
                got: 3,
                ..
            })
        ));
        assert_eq!(sentinel_u8, [0xAA; 3]);
    }

    #[test]
    fn aspect_canonicalizes_near_north_tau_wrap_to_zero() {
        // Near-north downhill vector: dz_dx = 2^-24, dz_dy = 1.0.
        // Without canonicalization, atan2(-2^-24, 1.0) + TAU rounds to exact TAU, violating [0, TAU).
        let eps = f32::from_bits(0x3380_0000); // 2^-24
        let spacing = TerrainSpacing::isotropic(1.0).unwrap();
        // 3x3 plane z(x, y) = eps * x + 1.0 * y with x in {-1, 0, 1}, y in {-1, 0, 1}
        // yields Sobel gx = eps, gy = 1.0.
        let mut dem = [0.0f32; 9];
        for y in 0..3 {
            for x in 0..3 {
                dem[y * 3 + x] = eps * (x as f32 - 1.0) + (y as f32 - 1.0);
            }
        }
        let mut slope = [0.0f32; 1];
        let mut aspect = [0.0f32; 1];
        let mut scratch = PlaneScratch::new();
        eval_slope_aspect(&dem, 3, 3, spacing, &mut scratch, &mut slope, &mut aspect).unwrap();
        assert!(
            aspect[0] >= 0.0 && aspect[0] < core::f32::consts::TAU,
            "aspect must be in [0, TAU), got {} (bits={:#x})",
            aspect[0],
            aspect[0].to_bits()
        );
        assert_eq!(aspect[0], 0.0);
        assert!(!aspect[0].is_sign_negative());
    }

    #[test]
    fn slope_aspect_halo_seams_flat_terrain_and_center_nan() {
        let spacing = TerrainSpacing::new(23.5, 30.8).unwrap();
        let mut scratch = PlaneScratch::new();

        // 1. Flat terrain: slope == 0.0, aspect == NaN.
        let flat = [250.0f32; 9];
        let mut slope = [0.0f32; 1];
        let mut aspect = [0.0f32; 1];
        eval_slope_aspect(&flat, 3, 3, spacing, &mut scratch, &mut slope, &mut aspect).unwrap();
        assert_eq!(slope[0], 0.0);
        assert!(aspect[0].is_nan());

        // 2. Center NaN propagates NaN to both slope and aspect.
        let mut nan_center = [1.0, 2.0, 3.0, 4.0, f32::NAN, 6.0, 7.0, 8.0, 9.0];
        eval_slope_aspect(
            &nan_center,
            3,
            3,
            spacing,
            &mut scratch,
            &mut slope,
            &mut aspect,
        )
        .unwrap();
        assert!(slope[0].is_nan());
        assert!(aspect[0].is_nan());
        nan_center[4] = 5.0;
        eval_slope_aspect(
            &nan_center,
            3,
            3,
            spacing,
            &mut scratch,
            &mut slope,
            &mut aspect,
        )
        .unwrap();
        assert!(slope[0].is_finite() && aspect[0].is_finite());

        // 3. Adjacent halo-padded tiles produce bit-identical slope & aspect across the seam.
        let tile_w = 6usize;
        let full_w = tile_w * 2;
        let out_h = 6usize;
        let pw = full_w + 2;
        let ph = out_h + 2;
        let mut full_dem = vec![0.0f32; pw * ph];
        for y in 0..ph {
            for x in 0..pw {
                full_dem[y * pw + x] =
                    (x as f32 * 0.7).sin() * 20.0 + (y as f32 * 0.4).cos() * 15.0;
            }
        }
        let mut full_slope = vec![0.0f32; full_w * out_h];
        let mut full_aspect = vec![0.0f32; full_w * out_h];
        eval_slope_aspect(
            &full_dem,
            pw,
            ph,
            spacing,
            &mut scratch,
            &mut full_slope,
            &mut full_aspect,
        )
        .unwrap();

        let sub_pw = tile_w + 2;
        let mut left_dem = vec![0.0f32; sub_pw * ph];
        let mut right_dem = vec![0.0f32; sub_pw * ph];
        for y in 0..ph {
            left_dem[y * sub_pw..(y + 1) * sub_pw]
                .copy_from_slice(&full_dem[y * pw..y * pw + sub_pw]);
            right_dem[y * sub_pw..(y + 1) * sub_pw]
                .copy_from_slice(&full_dem[y * pw + tile_w..y * pw + tile_w + sub_pw]);
        }
        let mut left_slope = vec![0.0f32; tile_w * out_h];
        let mut left_aspect = vec![0.0f32; tile_w * out_h];
        let mut right_slope = vec![0.0f32; tile_w * out_h];
        let mut right_aspect = vec![0.0f32; tile_w * out_h];
        eval_slope_aspect(
            &left_dem,
            sub_pw,
            ph,
            spacing,
            &mut scratch,
            &mut left_slope,
            &mut left_aspect,
        )
        .unwrap();
        eval_slope_aspect(
            &right_dem,
            sub_pw,
            ph,
            spacing,
            &mut scratch,
            &mut right_slope,
            &mut right_aspect,
        )
        .unwrap();

        for y in 0..out_h {
            assert_eq!(
                &left_slope[y * tile_w..(y + 1) * tile_w],
                &full_slope[y * full_w..y * full_w + tile_w]
            );
            assert_eq!(
                &left_aspect[y * tile_w..(y + 1) * tile_w],
                &full_aspect[y * full_w..y * full_w + tile_w]
            );
            assert_eq!(
                &right_slope[y * tile_w..(y + 1) * tile_w],
                &full_slope[y * full_w + tile_w..(y + 1) * full_w]
            );
            assert_eq!(
                &right_aspect[y * tile_w..(y + 1) * tile_w],
                &full_aspect[y * full_w + tile_w..(y + 1) * full_w]
            );
        }
    }
}

#[cfg(all(test, feature = "stencils"))]
mod stencil_tests {
    use super::*;

    #[test]
    fn slope_aspect_per_row_matches_constant_spacing_and_tracks_row_latitude() {
        let pw = 6usize;
        let ph = 6usize;
        let ow = pw - 2;
        let oh = ph - 2;

        let mut dem = vec![0.0f32; pw * ph];
        for y in 0..ph {
            for x in 0..pw {
                dem[y * pw + x] = 200.0 + x as f32 * 3.0 + y as f32 * 5.0;
            }
        }

        // Constant spacing equivalence (bit-identical).
        let sp = TerrainSpacing::from_degrees_at_lat(1.0 / 3600.0, 1.0 / 3600.0, 40.0).unwrap();
        let mut s_const = vec![0.0f32; ow * oh];
        let mut a_const = vec![0.0f32; ow * oh];
        let mut s_rows = vec![0.0f32; ow * oh];
        let mut a_rows = vec![0.0f32; ow * oh];
        let mut scratch = PlaneScratch::new();

        eval_slope_aspect(&dem, pw, ph, sp, &mut scratch, &mut s_const, &mut a_const).unwrap();
        eval_slope_aspect_per_row(
            &dem,
            pw,
            ph,
            &vec![sp; oh],
            &mut scratch,
            &mut s_rows,
            &mut a_rows,
        )
        .unwrap();
        assert_eq!(s_const, s_rows);
        assert_eq!(a_const, a_rows);

        // Varying latitude per row must match per-row single-spacing calls bit-for-bit.
        let lats = [10.0, 30.0, 45.0, 60.0];
        let spacings: Vec<TerrainSpacing> = lats
            .iter()
            .map(|&lat| {
                TerrainSpacing::from_degrees_at_lat(1.0 / 3600.0, 1.0 / 3600.0, lat).unwrap()
            })
            .collect();
        eval_slope_aspect_per_row(
            &dem,
            pw,
            ph,
            &spacings,
            &mut scratch,
            &mut s_rows,
            &mut a_rows,
        )
        .unwrap();

        for (y, &row_sp) in spacings.iter().enumerate() {
            let mut s_ref = vec![0.0f32; ow * oh];
            let mut a_ref = vec![0.0f32; ow * oh];
            eval_slope_aspect(&dem, pw, ph, row_sp, &mut scratch, &mut s_ref, &mut a_ref).unwrap();
            assert_eq!(&s_rows[y * ow..(y + 1) * ow], &s_ref[y * ow..(y + 1) * ow]);
            assert_eq!(&a_rows[y * ow..(y + 1) * ow], &a_ref[y * ow..(y + 1) * ow]);
        }

        // Reject mismatched row_spacings length.
        assert!(matches!(
            eval_slope_aspect_per_row(
                &dem,
                pw,
                ph,
                &spacings[..oh - 1],
                &mut scratch,
                &mut s_rows,
                &mut a_rows,
            ),
            Err(EvalError::BufferLen {
                needed: 4,
                got: 3,
                ..
            })
        ));
    }

    #[test]
    fn slope_aspect_per_row_rejects_infinite_center_and_edge_neighbors() {
        let sp = TerrainSpacing::isotropic(10.0).unwrap();
        let mut scratch = PlaneScratch::new();
        let mut slope = [0.0f32; 1];
        let mut aspect = [0.0f32; 1];

        // +Inf at center pixel (1, 1)
        let inf_center = [1.0, 2.0, 3.0, 4.0, f32::INFINITY, 6.0, 7.0, 8.0, 9.0];
        eval_slope_aspect_per_row(
            &inf_center,
            3,
            3,
            &[sp],
            &mut scratch,
            &mut slope,
            &mut aspect,
        )
        .unwrap();
        assert!(slope[0].is_nan(), "expected NaN slope for +Inf center");
        assert!(aspect[0].is_nan(), "expected NaN aspect for +Inf center");

        // +Inf at edge neighbor (0, 1)
        let inf_edge = [1.0, f32::INFINITY, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        eval_slope_aspect_per_row(
            &inf_edge,
            3,
            3,
            &[sp],
            &mut scratch,
            &mut slope,
            &mut aspect,
        )
        .unwrap();
        assert!(slope[0].is_nan(), "expected NaN slope for +Inf edge");
        assert!(aspect[0].is_nan(), "expected NaN aspect for +Inf edge");

        // -Inf at corner neighbor (2, 2)
        let neg_inf_corner = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, f32::NEG_INFINITY];
        eval_slope_aspect_per_row(
            &neg_inf_corner,
            3,
            3,
            &[sp],
            &mut scratch,
            &mut slope,
            &mut aspect,
        )
        .unwrap();
        assert!(slope[0].is_nan(), "expected NaN slope for -Inf corner");
        assert!(aspect[0].is_nan(), "expected NaN aspect for -Inf corner");
    }

    #[test]
    fn focal_window_stats_match_direct_window_oracles_with_nans() {
        let pw = 11usize;
        let ph = 10usize;
        let mut plane = vec![0.0f32; pw * ph];
        for y in 0..ph {
            for x in 0..pw {
                plane[y * pw + x] = if (x * 5 + y * 3) % 13 == 0 {
                    f32::NAN
                } else {
                    ((x * 11 + y * 19) % 41) as f32 * 0.5 - 5.0
                };
            }
        }
        // Make one 3x3 region all-NaN to verify all-NaN output.
        for y in 1..=3 {
            for x in 1..=3 {
                plane[y * pw + x] = f32::NAN;
            }
        }

        let mut scratch = PlaneScratch::new();
        for r in [1u8, 2u8] {
            let rad = Radius::new(r).unwrap();
            let ru = usize::from(r);
            let ow = pw - 2 * ru;
            let oh = ph - 2 * ru;
            let d = 2 * ru + 1;

            for stat in [
                WindowStat::Mean,
                WindowStat::Min,
                WindowStat::Max,
                WindowStat::Std,
            ] {
                let op = SpatialOp::Window { stat, radius: rad };
                let mut out = vec![0.0f32; ow * oh];
                op.eval_with_scratch(&plane, pw, ph, &mut scratch, &mut out)
                    .unwrap();

                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut vals = Vec::new();
                        for wy in oy..oy + d {
                            for wx in ox..ox + d {
                                let v = plane[wy * pw + wx];
                                if v.is_finite() {
                                    vals.push(f64::from(v));
                                }
                            }
                        }
                        let actual = out[oy * ow + ox];
                        if vals.is_empty() {
                            assert!(actual.is_nan(), "{stat:?} r={r} ({ox},{oy}) expected NaN");
                            continue;
                        }
                        let expected = match stat {
                            WindowStat::Min => vals.iter().copied().fold(f64::INFINITY, f64::min),
                            WindowStat::Max => {
                                vals.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                            }
                            WindowStat::Mean => vals.iter().sum::<f64>() / vals.len() as f64,
                            WindowStat::Std => {
                                let m = vals.iter().sum::<f64>() / vals.len() as f64;
                                let v = vals.iter().map(|&x| (x - m) * (x - m)).sum::<f64>()
                                    / vals.len() as f64;
                                v.sqrt()
                            }
                            _ => unreachable!(),
                        } as f32;
                        assert!(
                            (actual - expected).abs() <= 1e-5,
                            "{stat:?} r={r} ({ox},{oy}): actual={actual}, expected={expected}"
                        );
                    }
                }
            }
        }
    }
}
