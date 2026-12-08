//! Conservative union of the displayed geometry of completely valid GPU tiles.
use super::*;
use std::cell::OnceCell;

pub(super) struct ResidentFootprint {
    affine: Affine2D,
    // Exact native footprint across translated TIFFs (scene-local tx/ty may differ).
    registered: BTreeMap<[[u64; 2]; 4], usize>,
    pub(super) rectangles: Vec<ResidentRect>,
    curved: Option<Coverage>,
    max_texel_step: OnceCell<Option<f64>>,
}

impl ResidentFootprint {
    pub(super) fn new(
        view: &NativeView,
        cog: &CogIndex,
        camera: Camera3857,
        indices: Vec<usize>,
    ) -> Option<Self> {
        if indices.is_empty() {
            return None;
        }
        let grids = SourceGrids::new(cog);
        let grid = grids.get(view.resolved_ifd).ok()?;
        let mut rectangles = Vec::new();
        let mut registered = BTreeMap::new();
        for &idx in &indices {
            let m = &view.tiles[idx];
            registered.insert(corners(grid, m.tile.valid_rect), idx);
            if let Some(b) = rectangle(m, cog, grid) {
                rectangles.push(ResidentRect {
                    bounds: b,
                    error: m.error,
                });
            }
        }
        // At a curved or clipped edge, use the oriented triangle boundary test.
        let curved =
            (rectangles.len() != indices.len()).then(|| Coverage::new(view, camera, indices));
        // A shared edge between two valid textures on this regular raster
        // has identical packed positions. Apply margins only at the exterior
        // of a joined run, so interior seams do not manufacture holes.
        join_runs(&mut rectangles, 0);
        join_runs(&mut rectangles, 1);
        Some(Self {
            affine: grid.pixel_to_crs,
            registered,
            rectangles,
            curved,
            max_texel_step: OnceCell::new(),
        })
    }

    pub(super) fn coincides(&self, view: &NativeView, m: &TileMesh, grid: &GeoGrid) -> bool {
        // Equal registered corners are the analytics proof. Identical packed
        // draw geometry is the display proof, even when the new camera puts
        // the common edge exactly on a framebuffer center.
        self.registered
            .get(&corners(grid, m.tile.valid_rect))
            .is_some_and(|&idx| {
                let upper = &view.tiles[idx];
                upper.origin == m.origin
                    && upper.vertices == m.vertices
                    && upper.indices == m.indices
            })
    }

    pub(super) fn interior_covers(&self, view: &NativeView, bounds: Bounds) -> bool {
        self.curved.as_ref().is_some_and(|c| c.covers(view, bounds))
    }

    pub(super) fn max_texel_step(&self, view: &NativeView) -> Option<f64> {
        *self.max_texel_step.get_or_init(|| {
            self.registered.values().try_fold(0f64, |max, &idx| {
                Some(max.max(mesh_steps(&view.tiles[idx])?.1))
            })
        })
    }

    /// Compare pixel steps in the common native CRS. Parallel axes permit a
    /// componentwise comparison even on rotated grids. Decline incomparable grids.
    pub(super) fn at_least_as_fine(&self, grid: &GeoGrid) -> bool {
        let a = self.affine;
        let b = grid.pixel_to_crs;
        let finer = |x: f64, y: f64, u: f64, v: f64| {
            x * v == y * u && x.abs() <= u.abs() && y.abs() <= v.abs()
        };
        finer(a.a, a.d, b.a, b.d) && finer(a.b, a.e, b.b, b.e)
    }
}

fn corners(grid: &GeoGrid, r: Rect) -> [[u64; 2]; 4] {
    [[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1]].map(|[x, y]| {
        let (east, north) = grid.project_edge(f64::from(x), f64::from(y));
        [east.to_bits(), north.to_bits()]
    })
}

/// Bounds on the projected length of a one-texel step in any direction
/// on the displayed piecewise-affine mesh. Compare the coarsest step of an
/// upper footprint against the finest step of the candidate in the same
/// Mercator units, including projection distortion across CRS boundaries.
pub(super) fn mesh_steps(m: &TileMesh) -> Option<(f64, f64)> {
    let mut min = f64::INFINITY;
    let mut max = 0f64;
    for tri in m.indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| m.vertices[usize::from(i)]);
        let du = f64::from(b.px[0]) - f64::from(a.px[0]);
        let dv = f64::from(b.px[1]) - f64::from(a.px[1]);
        let eu = f64::from(c.px[0]) - f64::from(a.px[0]);
        let ev = f64::from(c.px[1]) - f64::from(a.px[1]);
        let det = du * ev - eu * dv;
        if det == 0. {
            return None;
        }
        let [o, p, q] = [a, b, c].map(MeshVertex::offset);
        let derivative = |i: usize| {
            let (d, e) = (p[i] - o[i], q[i] - o[i]);
            ((d * ev - e * dv) / det, (e * du - d * eu) / det)
        };
        let (xu, xv) = derivative(0);
        let (yu, yv) = derivative(1);
        let s1 = ((xu + yv).hypot(yu - xv) + (xu - yv).hypot(yu + xv)) * 0.5;
        let s2 = (xu * yv - xv * yu).abs() / s1;
        if !s1.is_finite() || !s2.is_finite() || s2 <= 0. {
            return None;
        }
        min = min.min(s2);
        max = max.max(s1);
    }
    // Decline near-equality on different grids rather than accepting a rounded
    // estimate on the wrong side of the target resolution.
    (min.is_finite()).then_some((min * (1. - 1e-8), max * (1. + 1e-8)))
}

/// These native axes project to lines of constant Mercator X and Y. Only
/// ordinary, complete, unwrapped grids qualify. Use the packed corner vertices
/// (the actual drawn edges), never an outward-rounded bounding box as coverage.
pub(super) fn rectangle(mesh: &TileMesh, cog: &CogIndex, grid: &GeoGrid) -> Option<Bounds> {
    let n = mesh.cells as usize;
    if !matches!(cog.epsg(), Some(3857 | 3785 | 4326))
        || grid.pixel_to_crs.b != 0.
        || grid.pixel_to_crs.d != 0.
        || !matches!(n, 8 | 16 | 32)
        || mesh.vertices.len() != (n + 1).pow(2)
        || mesh.indices.len() != n * n * 6
    {
        return None;
    }
    let a = mesh.position(mesh.vertices[0]);
    let b = mesh.position(*mesh.vertices.last()?);
    Some([
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[0].max(b[0]),
        a[1].max(b[1]),
    ])
}

pub(super) struct ResidentRect {
    bounds: Bounds,
    error: f64,
}

fn join_runs(rects: &mut Vec<ResidentRect>, axis: usize) {
    let across = 1 - axis;
    rects.sort_unstable_by(|a, b| {
        a.bounds[across]
            .total_cmp(&b.bounds[across])
            .then_with(|| a.bounds[across + 2].total_cmp(&b.bounds[across + 2]))
            .then_with(|| a.bounds[axis].total_cmp(&b.bounds[axis]))
    });
    rects.dedup_by(|next, prev| {
        if prev.bounds[axis + 2] != next.bounds[axis]
            || prev.bounds[across] != next.bounds[across]
            || prev.bounds[across + 2] != next.bounds[across + 2]
        {
            return false;
        }
        prev.bounds[axis + 2] = next.bounds[axis + 2];
        prev.error = prev.error.max(next.error);
        true
    });
}

/// Spatial coverage and framebuffer sample coverage are independent. Closing
/// a subpixel gap by rounding to a framebuffer column cannot prove geographic
/// containment. Conversely, ideal touching edges alone do not prove which
/// fragments survive GPU rasterization at the submitted camera.
pub(super) struct RectangleProof {
    pub footprint: Bounds,
    curved: bool,
    resolution: Point,
    world_rects: Vec<Bounds>,
    samples: Vec<SampleGrid>,
}

impl RectangleProof {
    pub fn new(tile: &TileMesh, cog: &CogIndex, grid: &GeoGrid, camera: Camera3857) -> Self {
        let rect = rectangle(tile, cog, grid);
        // Forward-exact analytics projects native centers, which can lie
        // outside a curved triangle's packed chord by its refinement error.
        let footprint = rect.unwrap_or_else(|| camera::footprint_bounds(tile, camera));
        let resolution = [
            (camera.bounds[2] - camera.bounds[0]) / f64::from(camera.width),
            (camera.bounds[3] - camera.bounds[1]) / f64::from(camera.height),
        ];
        let world = 2. * camera::CAP;
        let first = ((camera.bounds[0] - footprint[2]) / world).ceil();
        let last = ((camera.bounds[2] - footprint[0]) / world).floor();
        let mut samples = Vec::new();
        // On a many-world camera use the generic guarded geometry path. Never
        // certify thousands of copies based on the rounding in a single copy.
        if last - first <= 2. && first <= last {
            for i in 0..=(last - first) as usize {
                let copy = first + i as f64;
                let margin = if copy != 0.
                    || camera.bounds[0] < -camera::CAP
                    || camera.bounds[2] > camera::CAP
                {
                    1.
                } else {
                    0.25
                };
                let mut sample = SampleGrid {
                    origin: [camera.bounds[0] - copy * world, camera.bounds[1]],
                    resolution,
                    size: [f64::from(camera.width), f64::from(camera.height)],
                    margin,
                    target: [0.; 4],
                    covered: Vec::new(),
                };
                sample.target = sample.centers(footprint, -margin - tile.error);
                samples.push(sample);
            }
        }
        Self {
            footprint,
            curved: rect.is_none(),
            resolution,
            world_rects: Vec::new(),
            samples,
        }
    }

    pub fn add(&mut self, rect: &ResidentRect) -> bool {
        if self.samples.is_empty() || !touches(rect.bounds, self.footprint) {
            return false;
        }
        let mut inner = rect.bounds;
        if self.curved {
            // Include uncertainty of both projections. The lower box is already
            // padded by footprint_bounds. This shrink protects the upper edge.
            let round =
                4. * f64::from(f32::EPSILON) * (inner[2] - inner[0]).max(inner[3] - inner[1]);
            for axis in 0..2 {
                let pad = rect.error * self.resolution[axis] + round;
                inner[axis] += pad;
                inner[axis + 2] -= pad;
            }
        }
        if empty(inner) {
            return false;
        }
        self.world_rects.push(inner);
        let mut full = contains(inner, self.footprint);
        for sample in &mut self.samples {
            let b = sample.centers(rect.bounds, sample.margin + rect.error);
            if !empty(b) {
                sample.covered.push(b);
            }
            full &= empty(sample.target) || contains(b, sample.target);
        }
        full
    }

    pub fn complete(&self) -> bool {
        !self.samples.is_empty()
            && union_covers(&self.world_rects, self.footprint)
            && self
                .samples
                .iter()
                .all(|s| empty(s.target) || union_covers(&s.covered, s.target))
    }
}

/// Half-open integer ranges [i,j) describe *all* pixel centers, including
/// subpixel guards. Adjacent upper tiles can jointly certify centers without
/// requiring them to both own the no-sample interval between two centers.
struct SampleGrid {
    origin: Point,
    resolution: Point,
    size: Point,
    margin: f64,
    target: Bounds,
    covered: Vec<Bounds>,
}

impl SampleGrid {
    fn centers(&self, b: Bounds, inset: f64) -> Bounds {
        let mut result = [0.; 4];
        for i in 0..2 {
            let lo = (b[i] - self.origin[i]) / self.resolution[i] - 0.5 + inset;
            let hi = (b[i + 2] - self.origin[i]) / self.resolution[i] - 0.5 - inset;
            result[i] = lo.ceil().clamp(0., self.size[i]);
            result[i + 2] = (hi.floor() + 1.).clamp(0., self.size[i]);
        }
        result
    }
}

fn empty(r: Bounds) -> bool {
    r[0] >= r[2] || r[1] >= r[3]
}

fn union_covers(rects: &[Bounds], b: Bounds) -> bool {
    rects.iter().any(|&r| contains(r, b)) || rectangles_cover(rects, b)
}

pub(super) fn contains(r: Bounds, b: Bounds) -> bool {
    r[0] <= b[0] && r[1] <= b[1] && r[2] >= b[2] && r[3] >= b[3]
}

/// Sweep only X slabs where the rectangle union can change. For each slab a
/// continuous chain of overlapping Y intervals must reach the far edge.
pub(super) fn rectangles_cover(rects: &[Bounds], b: Bounds) -> bool {
    if rects.len() < 2 {
        return false;
    }
    let mut xs = vec![b[0], b[2]];
    for r in rects {
        xs.extend([r[0], r[2]].into_iter().filter(|&x| b[0] < x && x < b[2]));
    }
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    xs.windows(2).all(|w| {
        let mut ys: Vec<_> = rects
            .iter()
            .filter(|r| r[0] <= w[0] && r[2] >= w[1])
            .map(|r| [r[1], r[3]])
            .collect();
        ys.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut end = b[1];
        for [lo, hi] in ys {
            if lo > end {
                break;
            }
            end = end.max(hi);
            if end >= b[3] {
                return true;
            }
        }
        false
    })
}
