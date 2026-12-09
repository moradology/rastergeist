//! Native image selection in the periodic Web Mercator display domain.
use super::*;
use cogzilla_tiff::IfdMeta;
use rg_core::mercator::{Bounds, CAP, EMPTY, MAX_LAT, WORLD, extend, wrap_near};
use std::borrow::Cow;
use std::cell::Cell;

mod clip;
mod occlusion;
mod polar_clip;
pub use clip::{ClipMask, ClipRows};
pub(crate) use clip::clip_masks;
pub(crate) use occlusion::{Occluder, exclude_occluded};
#[cfg(test)]
pub(crate) use occlusion::{exclude_occluded_reference, footprint_bounds};
mod mesh;
pub use mesh::{GeometryKey, MeshTopology, MeshVertex, TileMesh};

type Point = [f64; 2];

#[derive(Clone, Copy, Debug)]
pub struct Camera3857 {
    pub bounds: [f64; 4],
    pub width: u32,
    pub height: u32,
}

impl Camera3857 {
    /// Test a conservative Mercator envelope against all periodic camera copies.
    pub fn intersects(self, b: [f64; 4]) -> Result<bool, PlanError> {
        if !b.iter().all(|x| x.is_finite()) || b[2] < b[0] || b[3] < b[1] {
            return Err(PlanError::InvalidCamera);
        }
        Ok(self.pieces()?.iter().any(|p| {
            b[1] <= p[3]
                && b[3] >= p[1]
                && ((p[0] - b[2]) / WORLD).ceil() <= ((p[2] - b[0]) / WORLD).floor()
        }))
    }

    fn resolution(self) -> Point {
        [
            (self.bounds[2] - self.bounds[0]) / f64::from(self.width),
            (self.bounds[3] - self.bounds[1]) / f64::from(self.height),
        ]
    }

    fn pieces(self) -> Result<Vec<Bounds>, PlanError> {
        let [x0, y0, x1, y1] = self.bounds;
        if self.width == 0
            || self.height == 0
            || !self.bounds.iter().all(|v| v.is_finite())
            || x0 >= x1
            || y0 >= y1
            || !self.resolution().iter().all(|s| s.is_finite() && *s > 0.)
        {
            return Err(PlanError::InvalidCamera);
        }
        let (lo, hi) = (y0.max(-CAP), y1.min(CAP));
        if lo >= hi {
            return Ok(vec![]);
        }
        if x1 - x0 >= WORLD {
            return Ok(vec![[-CAP, lo, CAP, hi]]);
        }
        // Reduce before shifting. Adding CAP to a distant world copy can
        // round a boundary past a pixel center that lay exactly on the edge.
        let x = x0 % WORLD;
        let x = if x >= CAP {
            x - WORLD
        } else if x < -CAP {
            x + WORLD
        } else {
            x
        };
        let end = x + (x1 - x0);
        let mut out = vec![[x, lo, end.min(CAP), hi]];
        if end > CAP {
            out.push([-CAP, lo, end - WORLD, hi]);
        }
        Ok(out)
    }
}

struct Projection<'a> {
    src: Cow<'a, CrsModel>,
    ifd: &'a IfdMeta,
    grid: Cow<'a, GeoGrid>,
    points: &'a Cell<u64>,
}
/// A source pixel-edge grid viewed through one display projection. Native
/// Mesh planning and Screen Patch overview selection share this footprint.
pub(super) trait ViewProjection {
    fn grid(&self) -> &GeoGrid;
    fn forward(&self, p: Point) -> Option<Point>;
    fn inverse(&self, p: Point) -> Option<Point>;
    fn wrap_x(&self, x: f64, _reference: f64) -> f64 {
        x
    }
    fn rect(&self) -> Bounds {
        [
            0.,
            0.,
            f64::from(self.grid().width),
            f64::from(self.grid().height),
        ]
    }
    /// Source-CRS pole and display cap ordinate of a concentric polar chart.
    fn concentric_polar_cap(&self) -> Option<(Point, f64)> {
        None
    }
    /// Conservative display-space envelope of the whole raster, if known.
    fn tm_envelope(&self) -> Option<Bounds> {
        None
    }
    // Symmetric one-source-pixel stencil on a single world copy. Overview
    // selection limits the stencil to the visible Mercator domain.
    fn jacobian(&self, p: Point, q: Point, y_limit: f64) -> Option<[Point; 2]> {
        if q[1].abs() > y_limit {
            return None;
        }
        let column = |axis: usize| {
            let mut left = p;
            let mut right = p;
            left[axis] -= 0.5;
            right[axis] += 0.5;
            let lo = self.forward(left)?;
            let hi = self.forward(right)?;
            (lo[1].abs() <= y_limit && hi[1].abs() <= y_limit).then(|| {
                [
                    self.wrap_x(hi[0], q[0]) - self.wrap_x(lo[0], q[0]),
                    hi[1] - lo[1],
                ]
            })
        };
        Some([column(0)?, column(1)?])
    }
}

impl<'a> Projection<'a> {
    /// A self-contained projection of one resolved IFD, for analytics clipping.
    fn for_ifd(cog: &'a CogIndex, ifd: u16, points: &'a Cell<u64>) -> Result<Self, PlanError> {
        let src = CrsModel::from_geo_keys(&cog.geo_keys)?;
        let missing = || PlanError::InvalidNativeTile("missing resolved IFD for clipping");
        let grids = SourceGrids::new(cog);
        Ok(Self {
            src: Cow::Owned(src),
            ifd: cog.ifds.get(usize::from(ifd)).ok_or_else(missing)?,
            grid: Cow::Owned(grids.get(ifd).map_err(|_| missing())?.clone()),
            points,
        })
    }

    /// The general checked transform, without the display-band polar
    /// shortcut. Histogram clip masks classify pixel centers with it so their
    /// exact edge ties do not depend on the mesh's faster approximation.
    /// Uses the same GeoGrid pixel-edge mapping as `forward`.
    fn forward_exact(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (x, y) = self.grid.project_edge(p[0], p[1]);
        self.src
            .transform_point(&CrsModel::Epsg3857, x, y)
            .map(|(x, y)| [x, y])
    }
}

impl ViewProjection for Projection<'_> {
    fn grid(&self) -> &GeoGrid {
        &self.grid
    }
    fn wrap_x(&self, x: f64, reference: f64) -> f64 {
        wrap_near(x, reference, WORLD)
    }
    fn forward(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (x, y) = self.grid.project_edge(p[0], p[1]);
        if let CrsModel::PolarStereographic(ps) = &*self.src {
            if let Some(world) = mesh::polar_mercator(ps, x, y) {
                return Some(world);
            }
        }
        self.src
            .transform_point(&CrsModel::Epsg3857, x, y)
            .map(|(x, y)| [x, y])
    }
    fn concentric_polar_cap(&self) -> Option<(Point, f64)> {
        let CrsModel::PolarStereographic(ps) = self.src.unshifted() else {
            return None;
        };
        // A translated datum moves the WGS84 cap off the source pole.
        if matches!(*self.src, CrsModel::DatumShifted { .. }) {
            return None;
        }
        Some((
            [ps.false_easting, ps.false_northing],
            if ps.south { -CAP } else { CAP },
        ))
    }

    // Enclose the entire TM raster, including texel support, before asking the
    // inverse to trace screen edges. Interval bounds on the Krüger series avoid
    // mistaking the extrema of a sparse forward sample for a conservative box.
    fn tm_envelope(&self) -> Option<Bounds> {
        let CrsModel::TransverseMercator(tm) = self.src.unshifted() else {
            return None;
        };
        let [_, _, w, h] = self.rect();
        let mut b = EMPTY;
        for [u, v] in corners([-2., -2., w + 2., h + 2.]) {
            let (x, y) = self.grid.project_edge(u, v);
            let scale = tm.k0 * tm.rect_a;
            extend(
                &mut b,
                [
                    ((x - tm.false_easting) * tm.unit) / scale,
                    ((y - tm.false_northing) * tm.unit + tm.m0) / scale,
                ],
            );
        }
        let eta = b[0].abs().max(b[2].abs());
        let mut de = 0.;
        let mut dx = 0.;
        for (i, beta) in tm.beta.iter().enumerate() {
            let phase = (2 * (i + 1)) as f64 * eta;
            de += beta.abs() * phase.sinh();
            dx += beta.abs() * phase.cosh();
        }
        let xi = [b[1] - dx, b[3] + dx];
        let max_xi = xi[0].abs().max(xi[1].abs());
        if max_xi >= std::f64::consts::FRAC_PI_2 || !de.is_finite() {
            return None;
        }
        let eta = [b[0] - de, b[2] + de];
        let mut geo = EMPTY;
        // lon = lon0 + atan2(sinh(eta'), cos(xi')),
        // sin(chi) = sin(xi') / cosh(eta').  Each denominator is positive.
        for e in eta {
            for divisor in [1., max_xi.cos()] {
                let lon = tm.lon0 + e.sinh().atan2(divisor);
                geo[0] = geo[0].min(lon);
                geo[2] = geo[2].max(lon);
            }
        }
        let correction: f64 = tm.delta.iter().map(|d| d.abs()).sum();
        for x in xi {
            for divisor in [1., eta[0].abs().max(eta[1].abs()).cosh()] {
                let chi = (x.sin() / divisor).asin();
                geo[1] = geo[1].min(chi - correction);
                geo[3] = geo[3].max(chi + correction);
            }
        }
        let radius = WORLD / std::f64::consts::TAU;
        let max_lat = MAX_LAT.to_radians();
        if let CrsModel::DatumShifted { helmert, .. } = &*self.src {
            // Longitude is also the ECEF azimuth. Bound its change by the
            // Helmert translation and rotation relative to the smallest
            // horizontal radius in the TM latitude interval.
            let ellip = helmert.local_ellip;
            let lat = geo[1].abs().max(geo[3].abs());
            if lat >= std::f64::consts::FRAC_PI_2 {
                return None;
            }
            let radius_xy = helmert.scale * ellip.a * lat.cos();
            let rotation = helmert.rx.hypot(helmert.ry).hypot(helmert.rz);
            let movement = helmert.dx.hypot(helmert.dy) + helmert.scale * ellip.a * rotation;
            if movement >= radius_xy {
                return None;
            }
            let pad = (movement / radius_xy).asin();
            geo[0] -= pad;
            geo[2] += pad;
            // The TM latitude interval is on the local ellipsoid. Trace the
            // full display latitude range within the bounded longitude strip.
            geo[1] = -max_lat;
            geo[3] = max_lat;
        }
        let northing = |phi: f64| radius * phi.clamp(-max_lat, max_lat).tan().asinh();
        Some([
            geo[0] * radius,
            northing(geo[1]),
            geo[2] * radius,
            northing(geo[3]),
        ])
    }

    fn inverse(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (x, y) = CrsModel::Epsg3857.transform_point(&self.src, p[0], p[1])?;
        // Unproject in the canonical pixel-edge grid, on the periodic copy
        // nearest the raster.
        let (x, y) = self.grid.unproject_in_crs(&self.src, x, y);
        let uv = [x, y];
        if !uv.iter().all(|v| v.is_finite()) {
            return None;
        }
        if matches!(self.src.unshifted(), CrsModel::TransverseMercator(_)) {
            let q = self.forward(uv)?;
            // Accept the local TM chart only if it closes in display space and
            // preserves the orientation of the raster affine.
            if (wrap_near(q[0], p[0], WORLD) - p[0]).hypot(q[1] - p[1]) > 0.01 {
                return None;
            }
            let [a, b] = self.jacobian(uv, q, f64::INFINITY)?;
            let t = self.grid.pixel_to_crs;
            let determinant = a[0] * b[1] - a[1] * b[0];
            if !determinant.is_finite()
                || determinant == 0.
                || determinant.signum() != (t.a * t.e - t.b * t.d).signum()
            {
                return None;
            }
        }
        Some(uv)
    }
}
fn mix(a: Point, b: Point, t: f64) -> Point {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}
fn contains(b: Bounds, p: Point) -> bool {
    p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3]
}
fn corners(b: Bounds) -> [Point; 4] {
    [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
}

// Parametric segment/box intersection, including a camera edge grazing the footprint.
fn clip_segment(a: Point, b: Point, rect: Bounds) -> Option<[Point; 2]> {
    let (mut lo, mut hi) = (0f64, 1f64);
    for i in 0..2 {
        let d = b[i] - a[i];
        if d == 0. {
            if a[i] < rect[i] || a[i] > rect[i + 2] {
                return None;
            }
        } else {
            let s = (rect[i] - a[i]) / d;
            let t = (rect[i + 2] - a[i]) / d;
            lo = lo.max(s.min(t));
            hi = hi.min(s.max(t));
        }
    }
    (lo <= hi).then(|| [mix(a, b, lo), mix(a, b, hi)])
}

/// Where a camera piece lands on one IFD's native raster.
enum Footprint {
    /// The image is provably invisible (e.g. inside the hidden polar cap).
    Hidden,
    /// Native pixel bounds of the overlap, with scale sample points.
    Traced { bounds: Bounds, covered: Vec<Point> },
    /// A missing chart or unresolved edge: the whole raster is a candidate and
    /// the forward mesh decides visibility.
    Unbounded { covered: Vec<Point> },
}

/// Accumulator for edge densification while building a [`Footprint`].
struct Trace {
    bounds: Bounds,
    covered: Vec<Point>, // native pixels where the camera and image overlap
    uncertain: bool,
}

impl Trace {
    fn edge(
        &mut self,
        proj: &impl ViewProjection,
        screen: [Point; 2],
        pixels: [Option<Point>; 2],
        depth: u8,
        rect: Bounds,
    ) {
        let mid = mix(screen[0], screen[1], 0.5);
        let pm = proj.inverse(mid);
        let limit = match (pixels[0], pm, pixels[1]) {
            (Some(a), Some(m), Some(b)) => {
                let linear = mix(a, b, 0.5);
                let bend = (linear[0] - m[0]).hypot(linear[1] - m[1]);
                // On a continuous branch the two half-edge tangents converge
                // to the same direction. Never clip a chord across a reversal.
                let continuous =
                    (m[0] - a[0]) * (b[0] - m[0]) + (m[1] - a[1]) * (b[1] - m[1]) >= 0.;
                if depth >= 2 && continuous && bend <= 0.5 {
                    for p in [a, m, b] {
                        extend(&mut self.bounds, p);
                    }
                    if let Some(clipped) = clip_segment(a, b, rect) {
                        self.covered.extend(clipped);
                        self.covered.push(mix(clipped[0], clipped[1], 0.5));
                    }
                    return;
                }
                12 // Resolve continuous curved edges to half a source pixel.
            }
            _ => {
                // A missing chart cannot bound a native tile search. Let the
                // forward mesh decide visibility, while isolating valid branches
                // to recover scale samples at crossings.
                self.uncertain = true;
                if pixels == [None, None] && pm.is_none() {
                    return;
                }
                8 // Limit work isolating a missing projection branch.
            }
        };
        if depth >= limit {
            self.uncertain = true;
            return;
        }
        self.edge(proj, [screen[0], mid], [pixels[0], pm], depth + 1, rect);
        self.edge(proj, [mid, screen[1]], [pm, pixels[1]], depth + 1, rect);
    }
}

impl Footprint {
    /// Native pixel rectangle to search for tiles; `rect` is the raster extent.
    fn tile_bounds(&self, rect: Bounds) -> Bounds {
        match self {
            Self::Hidden => EMPTY,
            Self::Traced { bounds, .. } => *bounds,
            Self::Unbounded { .. } => rect,
        }
    }

    fn covered(&self) -> &[Point] {
        match self {
            Self::Hidden => &[],
            Self::Traced { covered, .. } | Self::Unbounded { covered } => covered,
        }
    }

    fn new(proj: &impl ViewProjection, view: Bounds) -> Self {
        let mut f = Trace {
            bounds: EMPTY,
            covered: vec![],
            uncertain: false,
        };
        let rect = proj.rect();
        let cx = (view[0] + view[2]) * 0.5;
        if let Some(([px, py], cap)) = proj.concentric_polar_cap() {
            // In this chart the hidden polar cap is a convex disk. The
            // affine raster lies in it iff all four corners lie in it.
            if corners(rect).iter().all(|&p| match proj.forward(p) {
                Some(q) => cap.signum() * q[1] > CAP,
                None => proj.grid().project_edge(p[0], p[1]) == (px, py),
            }) {
                return Self::Hidden;
            }
        }
        let mut screen_bounds = EMPTY;
        let mut count = 0;
        for row in 0..5 {
            for col in 0..5 {
                let p = [rect[2] * f64::from(col) / 4., rect[3] * f64::from(row) / 4.];
                if let Some([x, y]) = proj.forward(p) {
                    let q = [proj.wrap_x(x, cx), y];
                    extend(&mut screen_bounds, q);
                    count += 1;
                    if contains(view, q) {
                        f.covered.push(p);
                        extend(&mut f.bounds, p);
                    }
                }
            }
        }
        if count == 25 && corners(screen_bounds).iter().all(|&p| contains(view, p)) {
            // Sample the centers between forward probes for overview selection.
            for j in [1., 3., 5., 7.] {
                for i in [1., 3., 5., 7.] {
                    let p = [rect[2] * i / 8., rect[3] * j / 8.];
                    if proj
                        .forward(p)
                        .is_some_and(|[x, y]| contains(view, [proj.wrap_x(x, cx), y]))
                    {
                        f.covered.push(p);
                    }
                }
            }
            return Self::Traced {
                bounds: rect,
                covered: f.covered,
            };
        }
        let mut trace = |window| {
            let c = corners(window);
            let pixels = c.map(|p| proj.inverse(p));
            for i in 0..4 {
                let j = (i + 1) % 4;
                f.edge(proj, [c[i], c[j]], [pixels[i], pixels[j]], 0, rect);
            }
        };
        if let Some([x0, y0, x1, y1]) = proj.tm_envelope() {
            let k = ((cx - (x0 + x1) * 0.5) / WORLD).round();
            for copy in [k - 1., k, k + 1.] {
                let window = [
                    view[0].max(x0 + copy * WORLD),
                    view[1].max(y0),
                    view[2].min(x1 + copy * WORLD),
                    view[3].min(y1),
                ];
                if window[0] <= window[2] && window[1] <= window[3] {
                    trace(window);
                }
            }
        } else {
            trace(view);
        }
        if f.uncertain {
            Self::Unbounded { covered: f.covered }
        } else {
            Self::Traced {
                bounds: f.bounds,
                covered: f.covered,
            }
        }
    }
}

// The smallest inverse singular value is the reciprocal of the largest
// forward singular value. All probes stay local even for a world-wide view.
fn scale_at(proj: &impl ViewProjection, p: Point, res: Point) -> Option<f64> {
    let [a, b] = proj.jacobian(p, proj.forward(p)?, CAP)?;
    let [a, c] = [a[0] / res[0], a[1] / res[1]];
    let [b, d] = [b[0] / res[0], b[1] / res[1]];
    let sigma = 2. / ((a + d).hypot(c - b) + (a - d).hypot(c + b));
    sigma.is_finite().then_some(sigma)
}

pub(super) fn target_scale(proj: &impl ViewProjection, view: Bounds) -> f64 {
    coverage_scale(proj, &[Footprint::new(proj, view)], [1., 1.])
}

fn coverage_scale(proj: &impl ViewProjection, footprints: &[Footprint], resolution: Point) -> f64 {
    let mut ratio = footprints
        .iter()
        .flat_map(|f| f.covered())
        .filter_map(|&p| scale_at(proj, p, resolution))
        .fold(f64::INFINITY, f64::min);
    if !ratio.is_finite() {
        let center = [
            f64::from(proj.grid().width) * 0.5,
            f64::from(proj.grid().height) * 0.5,
        ];
        ratio = scale_at(proj, center, resolution).unwrap_or(f64::INFINITY);
    }

    ratio
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u32)]
pub enum MeshLevel {
    Fine = 0,
    Underlay = 1,
}

impl MeshLevel {
    /// A data-dependent witness must belong to the same rendering stage.
    /// In particular, coarse fill cannot wait for fine data across scenes.
    pub fn may_cover(self, lower: Self) -> bool {
        self == lower
    }
}

pub const DEFAULT_GPU_BYTES: u64 = 192 << 20;
/// "2MGR" little endian: a versioned mosaic manifest.
pub const MOSAIC_MAGIC: u32 = 0x5247_4d32;

pub struct NativeView {
    pub tiles: Vec<TileMesh>,
    pub mesh_cells: u32,
    pub max_err_micro_px: u32,
    pub row_streaming: bool,
    pub resolved_ifd: u16,
    pub proj_points: u64,
}

pub fn plan_native_view(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
) -> Result<NativeView, PlanError> {
    plan_native_view_with_budget(sources, inputs, camera, DEFAULT_GPU_BYTES)
}

pub fn plan_native_view_with_budget(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    gpu_bytes: u64,
) -> Result<NativeView, PlanError> {
    plan_native_view_with_residency(sources, inputs, camera, gpu_bytes, &[])
}

/// Prefer an already rendered underlay covering this camera when the adjacent level needs I/O.
pub fn plan_native_view_with_residency(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    gpu_bytes: u64,
    have: &[TileCoord],
) -> Result<NativeView, PlanError> {
    let (mut view, _, _) = plan_native_view_from_rank(
        sources,
        inputs,
        camera,
        gpu_bytes,
        have,
        RankRange::ALL,
        None,
    )?;
    view.assign_tile_ids();
    Ok(view)
}

/// Upper mosaic layers which can hide, or still need gutter taps from, a lower tile.
pub(super) trait MeshOcclusion {
    fn hidden(&self, tile: &TileMesh) -> bool;
    fn needs_gutter(&self, tile: &TileMesh, dx: i32, dy: i32) -> bool;
}

/// Inclusive range of level ranks a scene may choose from.
#[derive(Clone, Copy, Debug)]
pub(super) struct RankRange {
    pub min: usize,
    pub max_inclusive: usize,
}

impl RankRange {
    pub const ALL: Self = Self {
        min: 0,
        max_inclusive: usize::MAX,
    };
}

/// Result of meshing one IFD for the camera.
enum LevelOutcome {
    Fits {
        tiles: Vec<TileMesh>,
        cells: u32,
    },
    /// The level needs more GPU bytes than were offered.
    OverBudget,
    /// No tile of this level intersects the camera.
    Empty,
}

/// Mesh grid reported for a level with no visible tiles.
const EMPTY_LEVEL_CELLS: u32 = 8;

impl LevelOutcome {
    /// `None` when over budget; an empty level is a fit with no tiles.
    fn fit(self) -> Option<(Vec<TileMesh>, u32)> {
        match self {
            Self::Fits { tiles, cells } => Some((tiles, cells)),
            Self::OverBudget => None,
            Self::Empty => Some((vec![], EMPTY_LEVEL_CELLS)),
        }
    }
}

struct LevelSearch<'a> {
    cog: &'a CogIndex,
    src: &'a CrsModel,
    cache: &'a SourceGrids<'a>,
    primary: SourceId,
    points: &'a Cell<u64>,
    camera: Camera3857,
    pieces: &'a [Bounds],
    footprints: &'a [Footprint],
    occlusion: Option<&'a dyn MeshOcclusion>,
}

impl LevelSearch<'_> {
    fn projection(&self, idx: u16) -> Result<Projection<'_>, PlanError> {
        let grid = self.cache.require(self.primary, idx)?;
        Ok(Projection {
            src: Cow::Borrowed(self.src),
            ifd: &self.cog.ifds[usize::from(idx)],
            grid: Cow::Borrowed(grid),
            points: self.points,
        })
    }

    fn build(
        &self,
        idx: u16,
        role: MeshLevel,
        paired: bool,
        budget: u64,
    ) -> Result<LevelOutcome, PlanError> {
        level_meshes(
            &self.projection(idx)?,
            idx,
            self.camera,
            self.pieces,
            // Footprints were traced on IFD 0; other levels retrace.
            (idx == 0).then_some(self.footprints),
            role,
            paired,
            budget,
            self.occlusion,
        )
    }

    /// Phase 1: the fine level plus an underlay (from the next-coarser level)
    /// sharing the budget. `None` if either does not fit or the underlay is empty.
    fn fine_with_underlay(
        &self,
        fine_idx: u16,
        underlay_idx: u16,
        gpu_bytes: u64,
    ) -> Result<Option<(Vec<TileMesh>, u32)>, PlanError> {
        let Some((fine, cells)) = self
            .build(fine_idx, MeshLevel::Fine, true, gpu_bytes)?
            .fit()
        else {
            return Ok(None);
        };
        let remaining = gpu_bytes - fine.iter().map(TileMesh::gpu_bytes).sum::<u64>();
        let underlay = self.build(underlay_idx, MeshLevel::Underlay, true, remaining)?;
        let Some((mut tiles, _)) = underlay.fit() else {
            return Ok(None);
        };
        if tiles.is_empty() {
            return Ok(None);
        }
        tiles.extend(fine);
        Ok(Some((tiles, cells)))
    }

    /// Phase 2: the fine level alone. `None` if it is over budget.
    fn fine_only(
        &self,
        fine_idx: u16,
        gpu_bytes: u64,
    ) -> Result<Option<(Vec<TileMesh>, u32)>, PlanError> {
        Ok(self
            .build(fine_idx, MeshLevel::Fine, false, gpu_bytes)?
            .fit())
    }

    /// Phase 3: preserve the fine plan and its GPU reservation. If the normal
    /// underlay would need I/O, a complete resident overview can cover it now.
    fn substitute_resident_underlay(
        &self,
        tiles: &mut Vec<TileMesh>,
        coarser: &[(f64, u16, &NativeLevel)],
        resident: &BTreeSet<TileCoord>,
        gpu_bytes: u64,
    ) {
        let underlay_len = tiles.partition_point(|m| m.level == MeshLevel::Underlay);
        let is_resident = |m: &TileMesh| resident.contains(&m.tile.coord());
        if resident.is_empty() || tiles[..underlay_len].iter().all(is_resident) {
            return;
        }
        let used = tiles.iter().map(TileMesh::gpu_bytes).sum::<u64>();
        let underlay_budget = gpu_bytes - used
            + tiles[..underlay_len]
                .iter()
                .map(TileMesh::gpu_bytes)
                .sum::<u64>();
        for &(_, id, _) in coarser {
            let first = TileCoord {
                ifd: id,
                tx: 0,
                ty: 0,
            };
            let last = TileCoord {
                ifd: id,
                tx: u32::MAX,
                ty: u32::MAX,
            };
            if resident.range(first..=last).next().is_none() {
                continue;
            }
            if let Ok(outcome) = self.build(id, MeshLevel::Underlay, true, underlay_budget)
                && let Some((cached, _)) = outcome.fit()
                && !cached.is_empty()
                && cached.iter().all(is_resident)
            {
                tiles.splice(..underlay_len, cached);
                break;
            }
        }
    }
}

// Ranks index compatible IFDs from fine to coarse. Return their actual
// decimation factors so a fixed IFD or missing intermediate overview keeps
// its physical scale. Tile IDs are left for the caller, which assembles the
// manifest.
pub(super) fn plan_native_view_from_rank(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    gpu_bytes: u64,
    have: &[TileCoord],
    ranks: RankRange,
    occlusion: Option<&dyn MeshOcclusion>,
) -> Result<(NativeView, usize, Vec<f64>), PlanError> {
    let pieces = camera.pieces()?;
    let primary = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let cog = sources
        .get(&primary)
        .ok_or(PlanError::MissingSource(primary))?;
    let src = CrsModel::from_geo_keys(&cog.geo_keys)?;
    let points = Cell::new(0);
    let grids = source_grids(sources, inputs)?;
    let cache = &grids[&primary];
    let base = LevelSearch {
        cog,
        src: &src,
        cache,
        primary,
        points: &points,
        camera,
        pieces: &pieces,
        footprints: &[],
        occlusion,
    };
    let (footprints, ratio) = {
        let proj = base.projection(0)?;
        let footprints: Vec<_> = pieces.iter().map(|&p| Footprint::new(&proj, p)).collect();
        let ratio = coverage_scale(&proj, &footprints, camera.resolution());
        (footprints, ratio)
    };
    let search = LevelSearch {
        footprints: &footprints,
        ..base
    };
    let mut levels = vec![];
    for i in 0..cog.ifds.len() {
        if let Ok(level) = native::resolve_cached_grid(&grids, inputs, i as u16) {
            let dec = cache.require(primary, i as u16)?.decimation();
            levels.push((dec, i as u16, level));
        }
    }
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    if levels.is_empty() {
        return Err(native::resolve_cached_grid(&grids, inputs, 0).unwrap_err());
    }
    // Only strictly coarser levels qualify as underlays or budget downgrades.
    levels.dedup_by(|a, b| a.0 == b.0);
    let target = levels
        .iter()
        .rposition(|l| l.0 <= ratio * 1.15)
        .unwrap_or(0);
    let resident: BTreeSet<_> = have.iter().copied().collect();
    let last = ranks.max_inclusive.min(levels.len() - 1);
    for i in target.min(last).max(ranks.min)..=last {
        let (_, idx, level) = &levels[i];
        // Optional geometry must never displace a fine level that fits alone.
        let paired = match levels.get(i + 1) {
            Some(&(_, underlay, _)) => search.fine_with_underlay(*idx, underlay, gpu_bytes),
            None => Ok(None),
        };
        let (mut tiles, fine_cells) = match paired {
            Ok(Some(pair)) => pair,
            Ok(None) | Err(PlanError::GeometryLimit) => match search.fine_only(*idx, gpu_bytes)? {
                Some(fine) => fine,
                None => continue,
            },
            Err(err) => return Err(err),
        };
        let coarser: Vec<_> = levels
            .iter()
            .skip(i + 2)
            .map(|l| (l.0, l.1, &l.2))
            .collect();
        search.substitute_resident_underlay(&mut tiles, &coarser, &resident, gpu_bytes);
        let err = tiles.iter().map(|m| m.error).fold(0., f64::max);
        return Ok((
            NativeView {
                tiles,
                mesh_cells: fine_cells,
                max_err_micro_px: (err * 1e6).ceil() as u32,
                row_streaming: level.row_streaming,
                resolved_ifd: *idx,
                proj_points: points.get(),
            },
            i,
            levels.iter().map(|l| l.0).collect(),
        ));
    }
    Err(PlanError::GpuBudget)
}

fn level_meshes(
    proj: &Projection,
    idx: u16,
    camera: Camera3857,
    pieces: &[Bounds],
    traced: Option<&[Footprint]>,
    role: MeshLevel,
    refine_perimeter: bool,
    budget: u64,
    occlusion: Option<&dyn MeshOcclusion>,
) -> Result<LevelOutcome, PlanError> {
    let ifd = proj.ifd;
    let mut regions = Vec::with_capacity(pieces.len());
    for (i, &piece) in pieces.iter().enumerate() {
        let rect = proj.rect();
        let b = match traced {
            Some(footprints) => footprints[i].tile_bounds(rect),
            None => Footprint::new(proj, piece).tile_bounds(rect),
        };
        // Densification resolves edges to half a source pixel. Round outwards.
        let tile_range = |lo: f64, hi: f64, step: u32, n: u32| {
            (((lo - 2.) / f64::from(step)).floor() as u32).min(n)
                ..(((hi + 2.) / f64::from(step)).ceil() as u32).min(n)
        };
        regions.push((
            tile_range(b[0], b[2], ifd.tile_width, ifd.tiles_across),
            tile_range(b[1], b[3], ifd.tile_height, ifd.tiles_down),
        ));
    }
    // A wrapped viewport has at most two regions. Iterate their union lazily:
    // an uncertain whole-image footprint can exceed the budget after only a few tiles.
    let candidates = regions.iter().enumerate().flat_map(|(i, (xs, ys))| {
        let previous = &regions[..i];
        ys.clone().flat_map(move |ty| {
            xs.clone().filter_map(move |tx| {
                (!previous
                    .iter()
                    .any(|(x, y)| x.contains(&tx) && y.contains(&ty)))
                .then_some((ty, tx))
            })
        })
    });
    if regions
        .iter()
        .all(|(xs, ys)| xs.is_empty() || ys.is_empty())
    {
        return Ok(LevelOutcome::Empty);
    }
    let domain = mesh::Domain::for_ifd(proj);
    for cells in [8, 16, 32] {
        let config = mesh::MeshConfig {
            cells,
            role,
            refine_perimeter,
            camera,
            pieces,
        };
        let mut tiles = vec![];
        let mut err = 0f64;
        let mut bytes = 0;
        let build = |tx: u32, ty: u32| {
            let tile = NativeTileSpec {
                tile_id: 0, // assigned at manifest assembly
                primary_ifd: idx,
                tx,
                ty,
                valid_rect: NativeTileSpec::physical(ifd, tx, ty),
            };
            mesh::build(proj, tile, &domain, config)
        };
        for (ty, tx) in candidates.clone() {
            if let Some((m, refinement_error)) = build(tx, ty)? {
                // Cull and charge only after accounting for the projection
                // tolerance of this tessellation, including hidden tiles.
                err = err.max(refinement_error);
                if occlusion.is_some_and(|c| c.hidden(&m)) {
                    continue;
                }
                bytes += m.gpu_bytes();
                if bytes > budget {
                    return Ok(LevelOutcome::OverBudget);
                }
                tiles.push(m);
            }
        }
        // Only neighbours of visible tiles can contribute bilinear taps.
        // Rebuild those on demand instead of storing all hidden geometry.
        if let Some(c) = occlusion {
            let mut kept: BTreeSet<_> = tiles.iter().map(|t| (t.tile.tx, t.tile.ty)).collect();
            let mut gutters = BTreeSet::new();
            for t in &tiles {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (Some(x), Some(y)) = (
                            t.tile.tx.checked_add_signed(dx),
                            t.tile.ty.checked_add_signed(dy),
                        ) else {
                            continue;
                        };
                        if !kept.contains(&(x, y))
                            && regions
                                .iter()
                                .any(|(xs, ys)| xs.contains(&x) && ys.contains(&y))
                            && c.needs_gutter(t, dx, dy)
                        {
                            kept.insert((x, y));
                            gutters.insert((x, y));
                        }
                    }
                }
            }
            for (x, y) in gutters {
                if let Some((m, refinement_error)) = build(x, y)? {
                    bytes += m.gpu_bytes();
                    if bytes > budget {
                        return Ok(LevelOutcome::OverBudget);
                    }
                    err = err.max(refinement_error);
                    tiles.push(m);
                }
            }
        }
        // Prefer the tighter refinement target while preserving the public
        // quarter-pixel contract at the finest supported shared grid.
        if err <= mesh::TARGET_ERROR_PX || (cells == 32 && err <= 0.25) {
            let [cx, cy] = mix(
                [camera.bounds[0], camera.bounds[1]],
                [camera.bounds[2], camera.bounds[3]],
                0.5,
            );
            let [rx, ry] = camera.resolution();
            let distance = |m: &TileMesh| {
                let mut center = m.origin;
                if matches!(m.topology, MeshTopology::Explicit(_)) {
                    for (i, coordinate) in center.iter_mut().enumerate() {
                        *coordinate += (f64::from(m.bounds[i]) + f64::from(m.bounds[i + 2])) * 0.5;
                    }
                }
                ((wrap_near(center[0], cx, WORLD) - cx) / rx).hypot((center[1] - cy) / ry)
            };
            tiles.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
            return Ok(LevelOutcome::Fits {
                tiles,
                cells: u32::from(cells),
            });
        }
    }
    Err(PlanError::GeometryLimit)
}

impl NativeView {
    /// A view with no tiles, resolved to the finest IFD.
    pub fn empty() -> Self {
        Self {
            tiles: vec![],
            mesh_cells: 0,
            max_err_micro_px: 0,
            row_streaming: true,
            resolved_ifd: 0,
            proj_points: 0,
        }
    }

    /// Number the tiles of an assembled manifest in painter order.
    pub(super) fn assign_tile_ids(&mut self) {
        for (id, mesh) in self.tiles.iter_mut().enumerate() {
            mesh.tile.tile_id = id as u32;
        }
    }

    /// Little endian. Six u32 header words (last = total vertex count), 80-byte
    /// records, 24-byte vertices (offset hi.xy, offset lo.xy, pixel.xy) and
    /// tile-local u16 indices. Record offsets count vertices and indices
    /// respectively. Bounds are relative to the f64 tile origin.
    pub fn pack(&self) -> Vec<u8> {
        pack_records(
            &self.tiles,
            PackHeader {
                mesh_cells: self.mesh_cells,
                max_err_micro_px: self.max_err_micro_px,
                row_streaming: self.row_streaming,
                resolved_ifd: self.resolved_ifd,
            },
            None,
        )
    }
}

/// Wire header of a manifest; `resolved_ifd` is 0 for a merged mosaic.
pub(crate) struct PackHeader {
    pub mesh_cells: u32,
    pub max_err_micro_px: u32,
    pub row_streaming: bool,
    pub resolved_ifd: u16,
}

pub(crate) fn pack_records(
    tiles: &[TileMesh],
    header: PackHeader,
    scenes: Option<&[usize]>,
) -> Vec<u8> {
    let mut out = vec![];
    if scenes.is_some() {
        out.extend(MOSAIC_MAGIC.to_le_bytes());
        out.extend(2_u32.to_le_bytes());
    }
    let mut vert_start = 0;
    let mut idx_start = 0;
    for v in [
        tiles.len() as u32,
        header.mesh_cells,
        header.max_err_micro_px,
        header.row_streaming as u32,
        u32::from(header.resolved_ifd),
        tiles.iter().map(|m| m.vertices.len() as u32).sum(),
    ] {
        out.extend(v.to_le_bytes());
    }
    for (i, m) in tiles.iter().enumerate() {
        let t = m.tile;
        for v in [
            t.tile_id,
            u32::from(t.primary_ifd),
            t.tx,
            t.ty,
            t.valid_rect.width(),
            t.valid_rect.height(),
        ] {
            out.extend(v.to_le_bytes());
        }
        for v in m.origin {
            out.extend(v.to_le_bytes());
        }
        for v in [
            vert_start,
            m.vertices.len() as u32,
            idx_start,
            m.indices.len() as u32,
        ] {
            out.extend(v.to_le_bytes());
        }
        for v in m.bounds {
            out.extend(v.to_le_bytes());
        }
        out.extend((m.level as u32).to_le_bytes());
        out.extend(m.topology.to_wire().to_le_bytes());
        if let Some(ids) = scenes {
            out.extend((ids[i] as u32).to_le_bytes());
        }
        vert_start += m.vertices.len() as u32;
        idx_start += m.indices.len() as u32;
    }
    for m in tiles {
        for v in &m.vertices {
            for word in v.off_hi.into_iter().chain(v.off_lo).chain(v.px) {
                out.extend(word.to_le_bytes());
            }
        }
    }
    for m in tiles {
        for v in &m.indices {
            out.extend(v.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_polar_mercator_matches_checked_projection_on_display_band() {
        for epsg in [3031, 3413] {
            let CrsModel::PolarStereographic(mut ps) = CrsModel::from_epsg(epsg).unwrap() else {
                unreachable!()
            };
            ps.false_easting = 48_000.;
            ps.false_northing = -31_000.;
            ps.unit = 0.3048;
            let src = CrsModel::PolarStereographic(ps);
            for j in -50i32..=50 {
                let t = 2f64.powf(f64::from(j) / 10.);
                let r = t * ps.scale_factor / ps.unit;
                for i in 0..32 {
                    let (s, c) = (f64::from(i) * std::f64::consts::TAU / 32.).sin_cos();
                    let (x, y) = (ps.false_easting + r * c, ps.false_northing + r * s);
                    let Some(q) = mesh::polar_mercator(&ps, x, y) else {
                        assert_eq!(j.abs(), 50);
                        continue;
                    };
                    let (ex, ey) = src.transform_point(&CrsModel::Epsg3857, x, y).unwrap();
                    assert!((wrap_near(q[0], ex, WORLD) - ex).hypot(q[1] - ey) < 1e-6);
                }
            }
            assert!(mesh::polar_mercator(&ps, ps.false_easting, ps.false_northing).is_none());
        }
    }
    #[test]
    fn continuous_footprint_edge_resolves_beyond_eight_bisections() {
        let bytes = include_bytes!("../../../js/demo/fixtures/svalbard_deflate_3413.tif");
        let mut cog = cogzilla_tiff::parse_cog(bytes).unwrap();
        let ifd = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
        // A continuous Mercator meridian sampled in a high-resolution
        // geographic image. At depth eight its chord still misses by pixels.
        ifd.pixel_to_crs = Affine2D::from_gdal([0., 1e-5, 0., 60., 0., -1e-5]);
        ifd.crs_to_pixel = ifd.pixel_to_crs.invert().unwrap();
        let grids = SourceGrids::new(&cog);
        let points = Cell::new(0);
        let proj = Projection {
            src: Cow::Borrowed(&CrsModel::Geographic),
            ifd: &cog.ifds[0],
            grid: Cow::Borrowed(grids.get(0).unwrap()),
            points: &points,
        };
        let screen = [[0., 0.], [0., CAP]];
        let start = mix(screen[0], screen[1], 64. / 256.);
        let end = mix(screen[0], screen[1], 65. / 256.);
        let chord = mix(
            proj.inverse(start).unwrap(),
            proj.inverse(end).unwrap(),
            0.5,
        );
        let actual = proj.inverse(mix(start, end, 0.5)).unwrap();
        assert!((actual[1] - chord[1]).abs() > 0.5);

        let mut footprint = Trace {
            bounds: EMPTY,
            covered: vec![],
            uncertain: false,
        };
        footprint.edge(
            &proj,
            screen,
            screen.map(|p| proj.inverse(p)),
            0,
            proj.rect(),
        );
        assert!(!footprint.uncertain);
        assert!(!footprint.covered.is_empty());
    }
}
