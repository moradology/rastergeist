//! Raster registration and the pixel-edge coordinate system shared by all renderers.
use crate::{InputBinding, PlanError};
use cogzilla_raster::Affine2D;
use pure_proj::CrsModel;
use rg_core::SourceId;
use rg_core::mercator::{WORLD, wrap_near};
use rg_format::SourceIndex;
use std::cell::OnceCell;
use std::collections::BTreeMap;

/// A plan's canonical pixel-edge grids for one source. Fixed-level queries
/// never need to construct the other grids in the pyramid.
pub struct SourceGrids<'a> {
    pub source: &'a SourceIndex,
    grids: Vec<OnceCell<Result<GeoGrid, &'static str>>>,
}

impl<'a> SourceGrids<'a> {
    pub fn new(cog: &'a SourceIndex) -> Self {
        Self {
            source: cog,
            grids: (0..cog.levels()).map(|_| OnceCell::new()).collect(),
        }
    }

    pub fn get(&self, idx: u16) -> Result<&GeoGrid, &'static str> {
        self.grids
            .get(usize::from(idx))
            .ok_or("IFD out of range")?
            .get_or_init(|| GeoGrid::new(self.source, usize::from(idx)))
            .as_ref()
            .map_err(|s| *s)
    }

    pub fn require(&self, source_id: SourceId, idx: u16) -> Result<&GeoGrid, PlanError> {
        if usize::from(idx) >= self.grids.len() {
            return Err(PlanError::InvalidIfd(source_id, idx));
        }
        self.get(idx).map_err(|reason| PlanError::GridMismatch {
            source_id,
            primary_ifd: idx,
            reason,
        })
    }
}

pub fn source_grids<'a>(
    sources: &'a BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
) -> Result<BTreeMap<SourceId, SourceGrids<'a>>, PlanError> {
    let mut cache = BTreeMap::new();
    for input in inputs {
        let cog = sources
            .get(&input.source)
            .ok_or(PlanError::MissingSource(input.source))?;
        cache
            .entry(input.source)
            .or_insert_with(|| SourceGrids::new(cog));
    }
    Ok(cache)
}

#[derive(Clone, Debug)]
pub struct GeoGrid {
    pub width: u32,
    pub height: u32,
    pub pixel_to_crs: Affine2D,
    crs_to_pixel: Affine2D,
    center_x: f64,
    base_affine: Affine2D,
    base_size: [u32; 2],
    base_det: f64,
    tile_shape: (u32, u32),
    short_last_strip: bool,
}

fn rescale(value: f64, from: u32, to: u32) -> f64 {
    if value == f64::from(from) {
        f64::from(to)
    } else if from == to {
        value
    } else {
        let scaled = value * f64::from(to) / f64::from(from);
        if value < f64::from(from) && scaled == f64::from(to) {
            scaled.next_down()
        } else {
            scaled
        }
    }
}

/// Exact pixel-edge rescaling between a reference level of size `from` and a target level
/// of size `to`, matching [`GeoGrid`]'s overview-to-base mapping without rounding decimation factors.
#[cfg(feature = "pixel-grid")]
#[inline]
pub fn rescale_pixel(value: f64, from: u32, to: u32) -> f64 {
    rescale(value, from, to)
}

impl GeoGrid {
    pub fn new(cog: &SourceIndex, idx: usize) -> Result<Self, &'static str> {
        if !matches!(cog.geo_keys().raster_type.unwrap_or(1), 1 | 2) {
            return Err("unknown GTRasterTypeGeoKey");
        }
        let ifd = cog.level_at(idx).ok_or("missing level")?;
        let base = cog.level(0).ok_or("missing reference")?;
        if ifd.width == 0
            || ifd.height == 0
            || ifd.tile_width == 0
            || ifd.tile_height == 0
            || base.width == 0
            || base.height == 0
            || ifd.gcp_poly.is_some()
            || base.gcp_poly.is_some()
        {
            return Err("expected a nonempty affine grid");
        }
        // cogzilla-tiff has already moved Point tiepoints from centers to edges,
        // including both linear terms of a rotated affine. Never shift them again.
        // Larger or same-size sibling images are independent grids, not reduced images.
        let reference = cog
            .level(cog.reference_level(idx as u16).ok_or("missing reference")?)
            .ok_or("missing reference")?;
        let a = reference.pixel_to_crs;
        let sx = f64::from(reference.width) / f64::from(ifd.width);
        let sy = f64::from(reference.height) / f64::from(ifd.height);
        let pixel_to_crs = Affine2D {
            a: a.a * sx,
            b: a.b * sy,
            d: a.d * sx,
            e: a.e * sy,
            ..a
        };
        let crs_to_pixel = pixel_to_crs.invert().ok_or("singular affine")?;
        Ok(Self {
            width: ifd.width,
            height: ifd.height,
            pixel_to_crs,
            crs_to_pixel,
            base_affine: a,
            base_det: a.a * a.e - a.b * a.d,
            base_size: [reference.width, reference.height],
            tile_shape: (ifd.tile_width, ifd.tile_height),
            short_last_strip: cog.edge(idx as u16) == rg_format::EdgeBlocks::ClippedRows
                && ifd.height % ifd.tile_height != 0,
            center_x: a
                .forward(
                    f64::from(reference.width) * 0.5,
                    f64::from(reference.height) * 0.5,
                )
                .0,
        })
    }

    /// Map a reduced image edge to the reference grid without rounding a decimation factor.
    fn overview_to_base(&self, u: f64, v: f64) -> (f64, f64) {
        (
            rescale(u, self.width, self.base_size[0]),
            rescale(v, self.height, self.base_size[1]),
        )
    }

    pub fn project_edge(&self, u: f64, v: f64) -> (f64, f64) {
        let (x, y) = self.overview_to_base(u, v);
        self.base_affine.forward(x, y)
    }

    fn unproject(&self, x: f64, y: f64) -> (f64, f64) {
        // Invert in IFD0 pixel space before scaling. Inverting the rounded
        // overview affine can put the exact right or bottom edge one ULP inside.
        let a = self.base_affine;
        let (dx, dy) = (x - a.c, y - a.f);
        let u = (a.e * dx - a.b * dy) / self.base_det;
        let v = (a.a * dy - a.d * dx) / self.base_det;
        (
            rescale(u, self.base_size[0], self.width),
            rescale(v, self.base_size[1], self.height),
        )
    }

    pub fn unproject_in_crs(&self, crs: &CrsModel, x: f64, y: f64) -> (f64, f64) {
        self.unproject(nearest_world_x(crs, x, self.center_x), y)
    }

    pub fn tile_shape(&self) -> (u32, u32) {
        self.tile_shape
    }

    /// True when this grid is at full (unreduced) base resolution, so `pixel_to_crs`
    /// is identical to `base_affine` and `unproject` performs no overview rescaling.
    #[inline]
    pub fn is_unreduced(&self) -> bool {
        self.width == self.base_size[0] && self.height == self.base_size[1]
    }

    /// Build both planning and execution warps from the unrounded reference grid.
    pub fn warp(
        &self,
        src: &CrsModel,
        dst: &CrsModel,
        output: Affine2D,
    ) -> Option<pure_proj::Warp> {
        let mut warp = pure_proj::Warp::new(
            src,
            &crate::pure_affine(self.base_affine),
            dst,
            &crate::pure_affine(output),
        )?;
        if !self.is_unreduced() {
            warp = warp.with_source_overview(self.base_size, [self.width, self.height])?;
        }
        if src.is_geographic() || src.is_web_mercator() {
            warp = warp.with_periodic_source(self.base_size)?;
        }
        Some(warp)
    }

    pub fn decimation(&self) -> f64 {
        let (x, y) = self.overview_to_base(1., 1.);
        x.max(y)
    }

    /// Every input to `unproject_in_crs` matches bit for bit, so both grids map any
    /// CRS point to the same pixel coordinates. Unlike `same_pixel_edge_grid` there
    /// is no tolerance: a one-ULP difference in any term keeps the grids distinct.
    pub fn bit_identical_unprojection(&self, other: &Self) -> bool {
        let bits = |a: &Affine2D| [a.a, a.b, a.c, a.d, a.e, a.f].map(f64::to_bits);
        (self.width, self.height, self.base_size) == (other.width, other.height, other.base_size)
            && bits(&self.pixel_to_crs) == bits(&other.pixel_to_crs)
            && bits(&self.crs_to_pixel) == bits(&other.crs_to_pixel)
            && bits(&self.base_affine) == bits(&other.base_affine)
            && self.base_det.to_bits() == other.base_det.to_bits()
            && self.center_x.to_bits() == other.center_x.to_bits()
    }

    pub fn same_pixel_edge_grid(&self, other: &Self) -> bool {
        if (
            self.width,
            self.height,
            self.tile_shape,
            self.short_last_strip,
        ) != (
            other.width,
            other.height,
            other.tile_shape,
            other.short_last_strip,
        ) {
            return false;
        }
        // Compare canonical corner differences in primary pixel units.
        let (a, b) = (self.pixel_to_crs, other.pixel_to_crs);
        let inv = self.crs_to_pixel;
        [0., f64::from(self.width)].into_iter().all(|u| {
            [0., f64::from(self.height)].into_iter().all(|v| {
                let dx = (b.c - a.c) + (b.a - a.a) * u + (b.b - a.b) * v;
                let dy = (b.f - a.f) + (b.d - a.d) * u + (b.e - a.e) * v;
                (inv.a * dx + inv.b * dy).hypot(inv.d * dx + inv.e * dy) <= 1e-6
            })
        })
    }
}

/// Map a point in `crs` (the source's own CRS) to fractional pixel-edge coordinates of IFD
/// `ifd`, using the same canonical registration every renderer uses: overviews derive from IFD 0
/// without rounding decimation factors, PixelIsPoint tiepoints are already normalized to edges,
/// and periodic CRSs pick the copy nearest the raster. `None` for an unsupported grid (GCPs,
/// unknown raster type, empty or singular affine) or an out-of-range IFD.
pub fn source_point_to_pixel(
    cog: &SourceIndex,
    ifd: u16,
    crs: &CrsModel,
    x: f64,
    y: f64,
) -> Option<(f64, f64)> {
    if usize::from(ifd) >= cog.levels() {
        return None;
    }
    let grid = GeoGrid::new(cog, usize::from(ifd)).ok()?;
    Some(grid.unproject_in_crs(crs, x, y))
}

/// Choose the periodic copy closest to the footprint or viewport being projected.
pub fn nearest_world_x(crs: &CrsModel, x: f64, center: f64) -> f64 {
    let period = if crs.is_geographic() {
        360.
    } else if crs.is_web_mercator() {
        WORLD
    } else {
        return x;
    };
    wrap_near(x, center, period)
}
