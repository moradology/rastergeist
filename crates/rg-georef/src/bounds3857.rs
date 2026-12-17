//! Geographic footprint of a source in `EPSG:3857`.
use crate::crs_from_geo_keys;
use pure_proj::CrsModel;
use rg_core::mercator::{CAP as MERCATOR_CAP, EARTH_RADIUS, MAX_LAT as MERCATOR_MAX_LAT};
use rg_format::SourceIndex;
use std::f64::consts::FRAC_PI_4;

/// Pixel-edge samples per raster edge. Polar and UTM edges are curves in Web Mercator, so the
/// extremes generally lie between the corners.
const EDGE_SAMPLES: u32 = 256;

/// Geographic footprint of a source's full-resolution grid in `EPSG:3857`.
///
/// `min_x`/`max_x` are unwrapped across the antimeridian and shifted so the footprint's center
/// lies in `[-MERCATOR_CAP, MERCATOR_CAP)`; `min_x` may therefore be `< -MERCATOR_CAP` or `max_x`
/// `> MERCATOR_CAP` for footprints straddling `±180°`. A footprint containing a pole spans the
/// whole world in `x` and reaches the clamped Web Mercator edge in `y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceBounds3857 {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    /// Full-resolution (IFD 0) raster width in pixels.
    pub width: u32,
    /// Full-resolution (IFD 0) raster height in pixels.
    pub height: u32,
}

impl SourceBounds3857 {
    /// `[min_x, min_y, max_x, max_y, width, height]`, the `rg_source_bounds_3857` ABI layout.
    pub fn to_array(self) -> [f64; 6] {
        [
            self.min_x,
            self.min_y,
            self.max_x,
            self.max_y,
            f64::from(self.width),
            f64::from(self.height),
        ]
    }
}

/// Latitudes at or beyond `±MERCATOR_MAX_LAT` map exactly onto the square domain edge.
fn mercator_y(lat_deg: f64) -> f64 {
    if lat_deg.abs() >= MERCATOR_MAX_LAT {
        return MERCATOR_CAP.copysign(lat_deg);
    }
    let phi = lat_deg.to_radians();
    (EARTH_RADIUS * (FRAC_PI_4 + phi * 0.5).tan().ln()).clamp(-MERCATOR_CAP, MERCATOR_CAP)
}

/// Project the IFD 0 pixel-edge perimeter (plus pole containment) into `EPSG:3857`.
///
/// Returns `None` without an affine/GCP geotransform, a recognized CRS, a non-empty grid, or any
/// part of the footprint inside the Web Mercator domain.
pub fn footprint_3857(cog: &SourceIndex) -> Option<SourceBounds3857> {
    if !cog.has_geo_transform() {
        return None;
    }
    let ifd = cog.level(0)?;
    if ifd.width == 0 || ifd.height == 0 {
        return None;
    }
    let src = crs_from_geo_keys(cog.geo_keys()).ok()?;
    let (w, h) = (f64::from(ifd.width), f64::from(ifd.height));
    let corners = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];

    // Batch-project the closed perimeter into WGS84 via SoA chunked transform.
    const TOTAL_SAMPLES: usize = 4 * EDGE_SAMPLES as usize;
    let mut xs = [0.0f64; TOTAL_SAMPLES];
    let mut ys = [0.0f64; TOTAL_SAMPLES];
    for edge in 0..4 {
        let (a, b) = (corners[edge], corners[(edge + 1) % 4]);
        let base = edge * EDGE_SAMPLES as usize;
        for i in 0..EDGE_SAMPLES as usize {
            let t = i as f64 / f64::from(EDGE_SAMPLES);
            let (x, y) = ifd
                .pixel_to_crs
                .forward(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
            xs[base + i] = x;
            ys[base + i] = y;
        }
    }
    // Failed points come back as NaN; the perimeter walk below skips non-finite samples.
    let _converted = src
        .transformer_to(&CrsModel::WGS84)
        .points_soa(&mut xs, &mut ys);

    // Walk the closed perimeter, unwrapping longitude so antimeridian crossings stay continuous.
    let (mut lon_lo, mut lon_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut lat_lo, mut lat_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut first_lon = None;
    let mut prev_lon = None;
    let mut unwrap = 0.0;
    let step = |d: f64| {
        if d > 180.0 {
            -360.0
        } else if d < -180.0 {
            360.0
        } else {
            0.0
        }
    };
    for (&lon, &lat) in xs.iter().zip(ys.iter()) {
        if !lon.is_finite() || !lat.is_finite() || !(-90.0..=90.0).contains(&lat) {
            continue;
        }
        if let Some(p) = prev_lon {
            unwrap += step(lon - p);
        }
        first_lon.get_or_insert(lon);
        prev_lon = Some(lon);
        let u = lon + unwrap;
        lon_lo = lon_lo.min(u);
        lon_hi = lon_hi.max(u);
        lat_lo = lat_lo.min(lat);
        lat_hi = lat_hi.max(lat);
    }
    let (first, last) = (first_lon?, prev_lon?);
    // A perimeter that winds once around the axis encloses a pole.
    let winding = unwrap + step(first - last);

    let from_wgs84 = pure_proj::Transformer::new(CrsModel::WGS84, &src);
    let pole_inside = |lat: f64| {
        from_wgs84.point(0.0, lat).ok().is_some_and(|(x, y)| {
            let (u, v) = ifd.crs_to_pixel.forward(x, y);
            (0.0..=w).contains(&u) && (0.0..=h).contains(&v)
        })
    };
    let mut north = pole_inside(90.0);
    let mut south = pole_inside(-90.0);
    if winding.abs() > 180.0 && !north && !south {
        if lat_lo + lat_hi >= 0.0 {
            north = true;
        } else {
            south = true;
        }
    }
    if north {
        lat_hi = 90.0;
    }
    if south {
        lat_lo = -90.0;
    }

    let (min_x, max_x) = if north || south || lon_hi - lon_lo >= 360.0 {
        (-MERCATOR_CAP, MERCATOR_CAP)
    } else {
        let shift = (((lon_lo + lon_hi) * 0.5 + 180.0) / 360.0).floor() * 360.0;
        let to_x = |lon: f64| (lon - shift) * (MERCATOR_CAP / 180.0);
        (to_x(lon_lo), to_x(lon_hi))
    };
    let (min_y, max_y) = (mercator_y(lat_lo), mercator_y(lat_hi));
    let ok = [min_x, min_y, max_x, max_y].iter().all(|v| v.is_finite())
        && min_x < max_x
        && min_y < max_y;
    ok.then_some(SourceBounds3857 {
        min_x,
        min_y,
        max_x,
        max_y,
        width: ifd.width,
        height: ifd.height,
    })
}
