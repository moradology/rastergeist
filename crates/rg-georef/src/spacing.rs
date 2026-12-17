//! Physical ground pixel spacing `(dx_m, dy_m)` derived from a resolved [`GeoGrid`].
//!
//! Used by terrain-derivative stencils (`slope`, `aspect`) so every output row receives
//! exact per-axis ground spacing in meters for the selected IFD — respecting overview
//! decimation (including non-integer ratios), `PixelIsArea` / `PixelIsPoint` registration,
//! geographic ellipsoidal curvature, projected linear units, and Web Mercator latitude scale.

use crate::{GeoGrid, crs_from_geo_keys};
use pure_proj::geotiff::GeoKeys;
use pure_proj::{CrsModel, Ellipsoid};
use rg_format::SourceIndex;
use thiserror::Error;

/// Validated per-axis physical pixel spacing in meters (`dx_m > 0`, `dy_m > 0`, both finite).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelSpacing {
    /// East-west (column) ground spacing in meters.
    pub dx_m: f64,
    /// North-south (row) ground spacing in meters.
    pub dy_m: f64,
}

impl PixelSpacing {
    /// Construct validated per-axis pixel spacing in meters. Returns `None` if either axis
    /// is non-finite or `<= 0.0`.
    #[inline]
    pub fn new(dx_m: f64, dy_m: f64) -> Option<Self> {
        if dx_m.is_finite() && dy_m.is_finite() && dx_m > 0.0 && dy_m > 0.0 {
            Some(Self { dx_m, dy_m })
        } else {
            None
        }
    }
}

/// Errors returned while resolving physical ground spacing from a source IFD.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SpacingError {
    #[error("IFD {0} out of range")]
    InvalidIfd(u16),
    #[error("unsupported or invalid raster grid: {0}")]
    InvalidGrid(&'static str),
    #[error("source has no geographic or projected CRS")]
    MissingCrs,
    #[error("unsupported CRS for physical spacing: {0}")]
    UnsupportedCrs(String),
    #[error("rotated or sheared affine transform is not supported for scalar spacing")]
    RotatedOrSheared,
    #[error("non-positive or non-finite pixel spacing")]
    InvalidScale,
    #[error("latitude {0} degrees is outside valid range (-90, 90)")]
    InvalidLatitude(f64),
}

/// Resolved physical spacing model for one selected IFD.
#[derive(Debug, Clone)]
pub enum SpacingModel {
    /// Axis-aligned projected CRS with constant ground spacing in meters across all rows.
    Projected { dx_m: f64, dy_m: f64 },
    /// Axis-aligned Web Mercator (`EPSG:3857`) grid whose ground spacing scales by `cos(lat)`
    /// at each row's pixel-center latitude.
    WebMercator {
        dx_map_m: f64,
        dy_map_m: f64,
        grid: Box<GeoGrid>,
        crs: Box<CrsModel>,
    },
    /// Axis-aligned geographic CRS (degrees) using exact ellipsoidal meridional (`M`) and
    /// prime-vertical (`N`) radii of curvature at each row's pixel-center latitude.
    Geographic {
        dx_deg: f64,
        dy_deg: f64,
        ellipsoid: Ellipsoid,
        grid: Box<GeoGrid>,
    },
}

/// Resolve the physical ground spacing model for `(source, ifd)`.
pub fn resolve_spacing(source: &SourceIndex, ifd: u16) -> Result<SpacingModel, SpacingError> {
    SpacingModel::from_source_ifd(source, ifd)
}

impl SpacingModel {
    /// Build a [`SpacingModel`] from `source` at the selected `ifd`.
    pub fn from_source_ifd(source: &SourceIndex, ifd: u16) -> Result<Self, SpacingError> {
        if usize::from(ifd) >= source.levels() {
            return Err(SpacingError::InvalidIfd(ifd));
        }
        let grid = GeoGrid::new(source, usize::from(ifd)).map_err(SpacingError::InvalidGrid)?;
        Self::from_grid(source, &grid)
    }

    /// Build a [`SpacingModel`] from `source` and an already-constructed canonical [`GeoGrid`].
    pub fn from_grid(source: &SourceIndex, grid: &GeoGrid) -> Result<Self, SpacingError> {
        if source.is_pixel_grid() || !source.has_geo_transform() {
            return Err(SpacingError::MissingCrs);
        }
        let gk = source.geo_keys();
        let crs = crs_from_geo_keys(gk).map_err(|err| {
            if gk.projected_cs_type.is_none()
                && gk.geographic_type.is_none()
                && gk.proj_coord_trans.is_none()
            {
                SpacingError::MissingCrs
            } else {
                SpacingError::UnsupportedCrs(err.to_string())
            }
        })?;

        let affine = grid.pixel_to_crs;
        if !affine.a.is_finite()
            || !affine.b.is_finite()
            || !affine.d.is_finite()
            || !affine.e.is_finite()
            || affine.a == 0.0
            || affine.e == 0.0
        {
            return Err(SpacingError::InvalidScale);
        }

        // Reject rotated or sheared grids: two positive spacing scalars cannot encode a full
        // 2×2 Jacobian. Allow only floating-point noise below 1e-12 relative to axis scale.
        let scale = affine.a.abs().max(affine.e.abs());
        if affine.b.abs() > 1e-12 * scale || affine.d.abs() > 1e-12 * scale {
            return Err(SpacingError::RotatedOrSheared);
        }

        let dx_raw = affine.a.abs();
        let dy_raw = affine.e.abs();

        if crs.is_geographic() {
            let ellipsoid = resolve_ellipsoid(source.geo_keys(), &crs);
            return Ok(Self::Geographic {
                dx_deg: dx_raw,
                dy_deg: dy_raw,
                ellipsoid,
                grid: Box::new(grid.clone()),
            });
        }

        let unit_m = crs.linear_unit().metres();
        if !unit_m.is_finite() || unit_m <= 0.0 {
            return Err(SpacingError::InvalidScale);
        }
        let dx_m = dx_raw * unit_m;
        let dy_m = dy_raw * unit_m;
        if !dx_m.is_finite() || !dy_m.is_finite() || dx_m <= 0.0 || dy_m <= 0.0 {
            return Err(SpacingError::InvalidScale);
        }

        if crs.is_web_mercator() {
            return Ok(Self::WebMercator {
                dx_map_m: dx_m,
                dy_map_m: dy_m,
                grid: Box::new(grid.clone()),
                crs: Box::new(crs),
            });
        }

        Ok(Self::Projected { dx_m, dy_m })
    }

    /// Physical pixel spacing `(dx_m, dy_m)` in meters at `absolute_row` of the resolved IFD.
    ///
    /// For geographic and Web Mercator grids, latitude is evaluated at the canonical pixel
    /// center `(0.5, absolute_row + 0.5)` via [`GeoGrid::project_edge`], which handles both
    /// `PixelIsArea` and normalized `PixelIsPoint` registration as well as non-integer
    /// overview decimation ratios.
    pub fn spacing_for_row(&self, absolute_row: u32) -> Result<PixelSpacing, SpacingError> {
        match self {
            Self::Projected { dx_m, dy_m } => {
                PixelSpacing::new(*dx_m, *dy_m).ok_or(SpacingError::InvalidScale)
            }
            Self::WebMercator {
                dx_map_m,
                dy_map_m,
                grid,
                crs,
            } => {
                let (x, y) = grid.project_edge(0.5, f64::from(absolute_row) + 0.5);
                let (_, lat_deg) = crs.to_lonlat_deg_raw(x, y);
                if !lat_deg.is_finite() || lat_deg.abs() >= 90.0 {
                    return Err(SpacingError::InvalidLatitude(lat_deg));
                }
                let cos_lat = lat_deg.to_radians().cos();
                PixelSpacing::new(dx_map_m * cos_lat, dy_map_m * cos_lat)
                    .ok_or(SpacingError::InvalidScale)
            }
            Self::Geographic {
                dx_deg,
                dy_deg,
                ellipsoid,
                grid,
            } => {
                let (_, lat_deg) = grid.project_edge(0.5, f64::from(absolute_row) + 0.5);
                ellipsoidal_spacing_m(*ellipsoid, *dx_deg, *dy_deg, lat_deg)
            }
        }
    }

    /// Pixel-center latitude in degrees for `absolute_row` on geographic or Web Mercator grids.
    /// Returns `None` for constant-scale projected grids.
    pub fn row_center_lat_deg(&self, absolute_row: u32) -> Option<f64> {
        match self {
            Self::Projected { .. } => None,
            Self::WebMercator { grid, crs, .. } => {
                let (x, y) = grid.project_edge(0.5, f64::from(absolute_row) + 0.5);
                let (_, lat_deg) = crs.to_lonlat_deg_raw(x, y);
                lat_deg.is_finite().then_some(lat_deg)
            }
            Self::Geographic { grid, .. } => {
                let (_, lat_deg) = grid.project_edge(0.5, f64::from(absolute_row) + 0.5);
                lat_deg.is_finite().then_some(lat_deg)
            }
        }
    }
}

/// Compute exact local ellipsoidal ground spacing `(dx_m, dy_m)` in meters for angular steps
/// `(dx_deg, dy_deg)` at latitude `lat_deg` (degrees, `|lat_deg| < 90.0`).
///
/// Uses the prime-vertical radius of curvature `N = a / sqrt(1 - e² sin²φ)` and meridional
/// radius of curvature `M = a(1 - e²) / (1 - e² sin²φ)^(3/2)`:
///
/// ```text
/// dx_m = |dx_rad| * N * cos(φ)
/// dy_m = |dy_rad| * M
/// ```
pub fn ellipsoidal_spacing_m(
    ellipsoid: Ellipsoid,
    dx_deg: f64,
    dy_deg: f64,
    lat_deg: f64,
) -> Result<PixelSpacing, SpacingError> {
    if !dx_deg.is_finite() || !dy_deg.is_finite() || dx_deg <= 0.0 || dy_deg <= 0.0 {
        return Err(SpacingError::InvalidScale);
    }
    if !lat_deg.is_finite() || lat_deg.abs() >= 90.0 {
        return Err(SpacingError::InvalidLatitude(lat_deg));
    }

    let phi = lat_deg.to_radians();
    let sin_phi = phi.sin();
    let cos_phi = phi.cos();
    let a = ellipsoid.a();
    let e2 = ellipsoid.e2();

    let w2 = 1.0 - e2 * sin_phi * sin_phi;
    let w = w2.sqrt();
    let n = a / w;
    let m = a * (1.0 - e2) / (w2 * w);

    let dx_m = dx_deg.to_radians() * n * cos_phi;
    let dy_m = dy_deg.to_radians() * m;
    PixelSpacing::new(dx_m, dy_m).ok_or(SpacingError::InvalidScale)
}

/// Select the ellipsoid matching `geo_keys` and `crs`, falling back to WGS84.
fn resolve_ellipsoid(geo_keys: &GeoKeys, crs: &CrsModel) -> Ellipsoid {
    // 1. Explicit GeoTIFF ellipsoid parameters take precedence when valid.
    if let Some(a) = geo_keys.semi_major_axis
        && a.is_finite()
        && a > 0.0
    {
        if let Some(inv_f) = geo_keys.inv_flattening
            && inv_f.is_finite()
            && inv_f > 1.0
        {
            return Ellipsoid::from_a_inv_f(a, inv_f);
        }
        if let Some(b) = geo_keys.semi_minor_axis
            && b.is_finite()
            && b > 0.0
            && b < a
        {
            let inv_f = a / (a - b);
            if inv_f.is_finite() && inv_f > 1.0 {
                return Ellipsoid::from_a_inv_f(a, inv_f);
            }
        }
    }

    // 2. Explicit GeoTIFF ellipsoid code (GeogEllipsoidGeoKey = 2056).
    match geo_keys.ellipsoid {
        Some(7030) => return Ellipsoid::WGS84,
        Some(7019) => return Ellipsoid::GRS80,
        Some(7008) => return Ellipsoid::CLARKE_1866,
        Some(7001) => return Ellipsoid::AIRY_1830,
        Some(7004) => return Ellipsoid::BESSEL_1841,
        Some(7022) => return Ellipsoid::INTL_1924,
        _ => {}
    }

    // 3. Datum / EPSG code mapping for well-known geographic CRSs.
    let epsg = crs
        .epsg()
        .or_else(|| geo_keys.geographic_type.map(u32::from));
    match epsg {
        // GRS80-based datums: NAD83, ETRS89, GDA94, GDA2020, JGD2000/2011, SIRGAS 2000.
        Some(4269 | 4152 | 4759 | 6318 | 4258 | 4283 | 7844 | 4612 | 6668 | 4674) => {
            return Ellipsoid::GRS80;
        }
        Some(4267) => return Ellipsoid::CLARKE_1866,
        Some(4277) => return Ellipsoid::AIRY_1830,
        Some(4149 | 4150 | 4289 | 4314) => return Ellipsoid::BESSEL_1841,
        Some(4230) => return Ellipsoid::INTL_1924,
        _ => {}
    }

    match geo_keys.geodetic_datum {
        Some(6269 | 6152 | 6258 | 6283 | 6612 | 6674) => Ellipsoid::GRS80,
        Some(6267) => Ellipsoid::CLARKE_1866,
        Some(6277) => Ellipsoid::AIRY_1830,
        Some(6149 | 6150 | 6289 | 6314) => Ellipsoid::BESSEL_1841,
        Some(6230) => Ellipsoid::INTL_1924,
        _ => Ellipsoid::WGS84,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::{Affine2D, SampleType};
    use rg_format::SourceIndex;
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};

    fn geographic_source(
        epsg: u16,
        (width, height): (u32, u32),
        (dx_deg, dy_deg): (f64, f64),
        top_lat: f64,
        raster_type: u16,
        overviews: &[(u32, u32)],
    ) -> SourceIndex {
        let affine = Affine2D {
            a: dx_deg,
            b: 0.0,
            c: -105.0,
            d: 0.0,
            e: -dy_deg,
            f: top_lat,
        };
        let mut ifds = vec![
            IfdMetaBuilder::new(width, height)
                .tile_size(16, 16)
                .sample_type(SampleType::Float32)
                .pixel_to_crs(affine)
                .build(),
        ];
        for &(ow, oh) in overviews {
            ifds.push(
                IfdMetaBuilder::new(ow, oh)
                    .tile_size(16, 16)
                    .sample_type(SampleType::Float32)
                    .build(),
            );
        }
        let mut cog = CogIndexBuilder::from_ifds(ifds).epsg(epsg).build();
        cog.geo_keys.raster_type = Some(raster_type);
        if epsg == 4269 {
            cog.geo_keys.geodetic_datum = Some(6269);
        }
        SourceIndex::from(cog)
    }

    #[test]
    fn geographic_40n_nad83_one_arcsec_ellipsoidal_spacing() {
        // 64×64 DEM at 1/3600° centered on 40°N: row 32 has center at 40°N when top_lat = 40 + 32.5/3600.
        let step = 1.0 / 3600.0;
        let top_lat = 40.0 + 32.5 * step;
        let src = geographic_source(4269, (64, 64), (step, step), top_lat, 1, &[]);
        let model = resolve_spacing(&src, 0).expect("valid NAD83 geographic grid");

        let s = model.spacing_for_row(32).expect("row 32 spacing");
        assert!((model.row_center_lat_deg(32).unwrap() - 40.0).abs() < 1e-12);
        // Independent GRS80 ellipsoidal values from design_63.md §5 (23.720516, 30.842953).
        assert!((s.dx_m - 23.720_516).abs() < 1e-5, "dx_m={}", s.dx_m);
        assert!((s.dy_m - 30.842_953).abs() < 1e-5, "dy_m={}", s.dy_m);
        assert!(
            (s.dx_m - s.dy_m).abs() > 7.0,
            "dx_m and dy_m must differ substantially at 40°N"
        );
    }

    #[test]
    fn geographic_reduced_resolution_and_non_integer_overview_ratio() {
        // Base 64×64 at 1/3600°, overviews: 32×32 (exact 2×) and 25×25 (non-integer 64/25 = 2.56×).
        let step = 1.0 / 3600.0;
        let top_lat = 40.0 + 32.0 * step;
        let src = geographic_source(
            4269,
            (64, 64),
            (step, step),
            top_lat,
            1,
            &[(32, 32), (25, 25)],
        );

        let m0 = resolve_spacing(&src, 0).unwrap();
        let m1 = resolve_spacing(&src, 1).unwrap();
        let m2 = resolve_spacing(&src, 2).unwrap();

        // Compare at the exact same latitude (center of image: row 16 of 32×32 -> lat = 40 - 0.5*(2*step)).
        let lat_ovr1 = m1.row_center_lat_deg(16).unwrap();
        let expected_ovr1 =
            ellipsoidal_spacing_m(Ellipsoid::GRS80, step * 2.0, step * 2.0, lat_ovr1).unwrap();
        let actual_ovr1 = m1.spacing_for_row(16).unwrap();
        assert!((actual_ovr1.dx_m - expected_ovr1.dx_m).abs() < 1e-9);
        assert!((actual_ovr1.dy_m - expected_ovr1.dy_m).abs() < 1e-9);

        // Non-integer overview ratio 64 / 25 = 2.56.
        let ratio = 64.0 / 25.0;
        let lat_ovr2 = m2.row_center_lat_deg(12).unwrap();
        let expected_lat_ovr2 = top_lat - (12.5 * ratio) * step;
        assert!((lat_ovr2 - expected_lat_ovr2).abs() < 1e-12);
        let expected_ovr2 =
            ellipsoidal_spacing_m(Ellipsoid::GRS80, step * ratio, step * ratio, lat_ovr2).unwrap();
        let actual_ovr2 = m2.spacing_for_row(12).unwrap();
        assert!((actual_ovr2.dx_m - expected_ovr2.dx_m).abs() < 1e-9);
        assert!((actual_ovr2.dy_m - expected_ovr2.dy_m).abs() < 1e-9);

        // Ratio between overview and base at the same latitude is exact (2.56×).
        let base_at_lat = ellipsoidal_spacing_m(Ellipsoid::GRS80, step, step, lat_ovr2).unwrap();
        assert!((actual_ovr2.dx_m / base_at_lat.dx_m - ratio).abs() < 1e-12);
        assert!((actual_ovr2.dy_m / base_at_lat.dy_m - ratio).abs() < 1e-12);

        // Ensure base model works too.
        assert!(m0.spacing_for_row(0).is_ok());
    }

    #[test]
    fn geographic_pixel_is_point_respects_normalized_edge_tiepoint() {
        // In GeoGrid, PixelIsPoint (raster_type = 2) tiepoints have already been shifted by
        // cogzilla-tiff from pixel center to top-left edge: top_edge = center_lat + 0.5 * step.
        // Thus row 0's pixel center (v = 0.5) lands at exact center_lat = 40.0°.
        let step = 1.0 / 3600.0;
        let top_edge = 40.0 + 0.5 * step;
        let src = geographic_source(4269, (64, 64), (step, step), top_edge, 2, &[]);
        let model = resolve_spacing(&src, 0).expect("PixelIsPoint geographic grid");

        let lat0 = model.row_center_lat_deg(0).unwrap();
        assert!((lat0 - 40.0).abs() < 1e-12, "lat0={lat0}");
        let s0 = model.spacing_for_row(0).unwrap();
        let expected = ellipsoidal_spacing_m(Ellipsoid::GRS80, step, step, 40.0).unwrap();
        assert!((s0.dx_m - expected.dx_m).abs() < 1e-9);
        assert!((s0.dy_m - expected.dy_m).abs() < 1e-9);
    }

    #[test]
    fn geographic_varies_across_rows_not_constant_tile_center() {
        // Coarse 1° geographic grid spanning 60°N down to 0°N so each row has a distinct latitude.
        let src = geographic_source(4326, (64, 60), (1.0, 1.0), 60.0, 1, &[]);
        let model = resolve_spacing(&src, 0).unwrap();

        let s_north = model.spacing_for_row(0).unwrap(); // 59.5°N
        let s_mid = model.spacing_for_row(20).unwrap(); // 39.5°N
        let s_south = model.spacing_for_row(59).unwrap(); // 0.5°N

        assert!(
            s_north.dx_m < s_mid.dx_m && s_mid.dx_m < s_south.dx_m,
            "dx_m must increase from 59.5°N to equator: north={} mid={} south={}",
            s_north.dx_m,
            s_mid.dx_m,
            s_south.dx_m
        );
        // Meridional radius M is also larger near the poles than at the equator on an oblate ellipsoid.
        assert!(
            s_north.dy_m > s_south.dy_m,
            "ellipsoidal dy_m must be larger at 59.5°N ({}) than at 0.5°N ({})",
            s_north.dy_m,
            s_south.dy_m
        );
    }

    #[test]
    fn projected_utm_meters_and_overview_scaling() {
        let affine = Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 4_500_000.0,
        };
        let src = SourceIndex::from(
            CogIndexBuilder::from_ifds(vec![
                IfdMetaBuilder::new(100, 100)
                    .tile_size(32, 32)
                    .sample_type(SampleType::Float32)
                    .pixel_to_crs(affine)
                    .build(),
                IfdMetaBuilder::new(33, 33)
                    .tile_size(32, 32)
                    .sample_type(SampleType::Float32)
                    .build(),
            ])
            .epsg(32610)
            .build(),
        );

        let m0 = resolve_spacing(&src, 0).unwrap();
        let s0 = m0.spacing_for_row(0).unwrap();
        assert_eq!(s0.dx_m, 10.0);
        assert_eq!(s0.dy_m, 10.0);
        assert_eq!(m0.spacing_for_row(99).unwrap(), s0);

        let m1 = resolve_spacing(&src, 1).unwrap();
        let s1 = m1.spacing_for_row(0).unwrap();
        let expected = 10.0 * (100.0 / 33.0);
        assert!((s1.dx_m - expected).abs() < 1e-12);
        assert!((s1.dy_m - expected).abs() < 1e-12);
    }

    #[test]
    fn projected_us_survey_feet_converts_to_meters() {
        // EPSG:2227 (NAD83 / California zone 3, ftUS).
        let affine = Affine2D {
            a: 100.0,
            b: 0.0,
            c: 6_000_000.0,
            d: 0.0,
            e: -100.0,
            f: 2_100_000.0,
        };
        let src = SourceIndex::from(
            CogIndexBuilder::from_ifd(
                IfdMetaBuilder::new(64, 64)
                    .tile_size(16, 16)
                    .pixel_to_crs(affine)
                    .build(),
            )
            .epsg(2227)
            .build(),
        );
        let model = resolve_spacing(&src, 0).unwrap();
        let s = model.spacing_for_row(0).unwrap();
        let expected_m = 100.0 * (1200.0 / 3937.0);
        assert!((s.dx_m - expected_m).abs() < 1e-9, "dx_m={}", s.dx_m);
        assert!((s.dy_m - expected_m).abs() < 1e-9, "dy_m={}", s.dy_m);
    }

    #[test]
    fn web_mercator_applies_local_cosine_latitude_scale() {
        // Place row 0 near 45°N in Web Mercator.
        let crs = CrsModel::from_epsg(3857).unwrap();
        let (_, y45) = crs.from_lonlat_deg_raw(0.0, 45.0);
        let affine = Affine2D {
            a: 100.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -100.0,
            f: y45 + 50.0,
        };
        let src = SourceIndex::from(
            CogIndexBuilder::from_ifd(
                IfdMetaBuilder::new(16, 16)
                    .tile_size(16, 16)
                    .pixel_to_crs(affine)
                    .build(),
            )
            .epsg(3857)
            .build(),
        );
        let model = resolve_spacing(&src, 0).unwrap();
        let s = model.spacing_for_row(0).unwrap();
        let expected = 100.0 * 45.0_f64.to_radians().cos();
        assert!((s.dx_m - expected).abs() < 1e-4, "dx_m={}", s.dx_m);
        assert!((s.dy_m - expected).abs() < 1e-4, "dy_m={}", s.dy_m);
    }

    #[test]
    fn rejects_rotated_affine_and_missing_crs() {
        let rotated = Affine2D {
            a: 10.0,
            b: 1.0,
            c: 500_000.0,
            d: -1.0,
            e: -10.0,
            f: 4_500_000.0,
        };
        let src_rot = SourceIndex::from(
            CogIndexBuilder::from_ifd(
                IfdMetaBuilder::new(32, 32)
                    .tile_size(16, 16)
                    .pixel_to_crs(rotated)
                    .build(),
            )
            .epsg(32610)
            .build(),
        );
        assert_eq!(
            resolve_spacing(&src_rot, 0).unwrap_err(),
            SpacingError::RotatedOrSheared
        );

        let src_no_crs = SourceIndex::from(
            CogIndexBuilder::from_ifd(IfdMetaBuilder::new(32, 32).tile_size(16, 16).build())
                .build(),
        );
        assert_eq!(
            resolve_spacing(&src_no_crs, 0).unwrap_err(),
            SpacingError::MissingCrs
        );
    }

    #[test]
    fn explicit_geotiff_ellipsoid_code_7019_selects_grs80() {
        let step = 1.0 / 3600.0;
        let top_lat = 40.0 + 0.5 * step;
        let affine = Affine2D {
            a: step,
            b: 0.0,
            c: -105.0,
            d: 0.0,
            e: -step,
            f: top_lat,
        };
        let mut cog = CogIndexBuilder::from_ifd(
            IfdMetaBuilder::new(16, 16)
                .tile_size(16, 16)
                .pixel_to_crs(affine)
                .build(),
        )
        .epsg(4326)
        .build();
        // Explicit GeoKey 2056 = 7019 (GRS80) overrides default WGS84 fallback.
        cog.geo_keys.ellipsoid = Some(7019);
        let src = SourceIndex::from(cog);

        let model = resolve_spacing(&src, 0).unwrap();
        let s = model.spacing_for_row(0).unwrap();
        let expected_grs80 = ellipsoidal_spacing_m(Ellipsoid::GRS80, step, step, 40.0).unwrap();
        assert_eq!(s.dx_m.to_bits(), expected_grs80.dx_m.to_bits());
        assert_eq!(s.dy_m.to_bits(), expected_grs80.dy_m.to_bits());
    }

    #[test]
    fn boundary_poles_nonfinite_zero_scale_and_reversed_axes() {
        let step = 1.0 / 3600.0;
        // Poles (±90°), out-of-range, and NaN latitudes are rejected.
        assert!(matches!(
            ellipsoidal_spacing_m(Ellipsoid::WGS84, step, step, 90.0),
            Err(SpacingError::InvalidLatitude(_))
        ));
        assert!(matches!(
            ellipsoidal_spacing_m(Ellipsoid::WGS84, step, step, -90.0),
            Err(SpacingError::InvalidLatitude(_))
        ));
        assert!(matches!(
            ellipsoidal_spacing_m(Ellipsoid::WGS84, step, step, 95.0),
            Err(SpacingError::InvalidLatitude(_))
        ));
        assert!(matches!(
            ellipsoidal_spacing_m(Ellipsoid::WGS84, step, step, f64::NAN),
            Err(SpacingError::InvalidLatitude(_))
        ));

        // Zero, negative, and non-finite scales are rejected.
        assert_eq!(
            ellipsoidal_spacing_m(Ellipsoid::WGS84, 0.0, step, 40.0),
            Err(SpacingError::InvalidScale)
        );
        assert_eq!(
            ellipsoidal_spacing_m(Ellipsoid::WGS84, step, f64::INFINITY, 40.0),
            Err(SpacingError::InvalidScale)
        );
        assert_eq!(
            ellipsoidal_spacing_m(Ellipsoid::WGS84, f64::NAN, step, 40.0),
            Err(SpacingError::InvalidScale)
        );

        // Reversed axes (negative a, positive e: south-up / east-left) produce exact positive spacing.
        let reversed = Affine2D {
            a: -10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: 15.0,
            f: 4_500_000.0,
        };
        let src_rev = SourceIndex::from(
            CogIndexBuilder::from_ifd(
                IfdMetaBuilder::new(32, 32)
                    .tile_size(16, 16)
                    .pixel_to_crs(reversed)
                    .build(),
            )
            .epsg(32610)
            .build(),
        );
        let s_rev = resolve_spacing(&src_rev, 0)
            .unwrap()
            .spacing_for_row(0)
            .unwrap();
        assert_eq!(s_rev.dx_m, 10.0);
        assert_eq!(s_rev.dy_m, 15.0);

        // Geographic south-up grid: row 0 center is at bottom_lat + 0.5 * step.
        let geo_rev = Affine2D {
            a: -step,
            b: 0.0,
            c: -105.0,
            d: 0.0,
            e: step,
            f: 40.0 - 0.5 * step,
        };
        let src_geo_rev = SourceIndex::from(
            CogIndexBuilder::from_ifd(
                IfdMetaBuilder::new(16, 16)
                    .tile_size(16, 16)
                    .pixel_to_crs(geo_rev)
                    .build(),
            )
            .epsg(4326)
            .build(),
        );
        let m_geo_rev = resolve_spacing(&src_geo_rev, 0).unwrap();
        assert!((m_geo_rev.row_center_lat_deg(0).unwrap() - 40.0).abs() < 1e-12);
        let s_geo_rev = m_geo_rev.spacing_for_row(0).unwrap();
        let expected = ellipsoidal_spacing_m(Ellipsoid::WGS84, step, step, 40.0).unwrap();
        assert!((s_geo_rev.dx_m - expected.dx_m).abs() < 1e-12);
        assert!((s_geo_rev.dy_m - expected.dy_m).abs() < 1e-12);
    }
}
