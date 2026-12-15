//! Conservative union of the displayed geometry of completely valid GPU tiles.
use super::*;
use cogzilla_raster::Affine2D;
use rg_core::Rect;
use rg_core::mercator::CAP;
use rg_georef::{GeoGrid, SourceGrids};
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
        cog: &SourceIndex,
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

    /// Compare pixel steps in the common native CRS for axis-aligned grids.
    /// Rotated or sheared grids fall back to the singular-value check in Mercator.
    pub(super) fn at_least_as_fine(&self, grid: &GeoGrid) -> bool {
        let a = self.affine;
        let b = grid.pixel_to_crs;
        a.b == 0.
            && a.d == 0.
            && b.b == 0.
            && b.d == 0.
            && a.a.abs() <= b.a.abs()
            && a.e.abs() <= b.e.abs()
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
    for tri in m.indices.as_chunks::<3>().0 {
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
        let det_j = (xu * yv - xv * yu).abs();
        let det_scale = xu.abs() * yv.abs() + xv.abs() * yu.abs();
        if det_j <= 16. * f64::EPSILON * det_scale {
            return None;
        }
        let s2 = det_j / s1;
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
pub(super) fn rectangle(mesh: &TileMesh, cog: &SourceIndex, grid: &GeoGrid) -> Option<Bounds> {
    let MeshTopology::SharedGrid(n) = mesh.topology else {
        return None;
    };
    let n = usize::from(n);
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

/// Phase-invariant display coverage proof.
///
/// The renderer may shift the displayed camera by up to ±0.5 drawable pixels
/// (GPU pan-cache snap) and the frame-time governor may scale drawable
/// dimensions down to 0.5× (doubling world meters per drawable pixel). A
/// resident display skip must therefore hold across *every* sample phase and
/// allowed drawable scale: each non-coincident exterior edge of an upper
/// rectangle is inset by at least 1.5 camera pixels (plus mesh error and
/// rounding) before testing world-space union coverage.
pub(super) struct RectangleProof {
    pub footprint: Bounds,
    curved: bool,
    tile_error: f64,
    resolution: Point,
    world_rects: Vec<Bounds>,
    valid: bool,
}

impl RectangleProof {
    pub fn new(tile: &TileMesh, cog: &SourceIndex, grid: &GeoGrid, camera: Camera3857) -> Self {
        let rect = rectangle(tile, cog, grid);
        // Forward-exact analytics projects native centers, which can lie
        // outside a curved triangle's packed chord by its refinement error.
        let footprint = rect.unwrap_or_else(|| mesh_box(tile, Conservativeness::Footprint(camera)));
        let resolution = [
            (camera.bounds[2] - camera.bounds[0]) / f64::from(camera.width),
            (camera.bounds[3] - camera.bounds[1]) / f64::from(camera.height),
        ];
        let world = 2. * CAP;
        let first = ((camera.bounds[0] - footprint[2]) / world).ceil();
        let last = ((camera.bounds[2] - footprint[0]) / world).floor();
        // On a many-world camera use the generic guarded geometry path.
        let valid = last - first <= 2. && first <= last;
        Self {
            footprint,
            curved: rect.is_none(),
            tile_error: tile.error,
            resolution,
            world_rects: Vec::new(),
            valid,
        }
    }

    pub fn add(&mut self, rect: &ResidentRect) -> bool {
        if !self.valid || !touches(rect.bounds, self.footprint) {
            return false;
        }
        let mut inner = rect.bounds;
        let round = 4. * f64::from(f32::EPSILON) * (inner[2] - inner[0]).max(inner[3] - inner[1]);
        // 1.5 camera pixels covers ±0.5 drawable-pixel pan-cache snap at 0.5×
        // governor scale (1.0 camera px) plus rasterization edge uncertainty.
        let margin = 1.5;
        for side in 0..4 {
            // Bit-identical packed GPU edges on axis-aligned rasters are
            // invariant under every camera phase and drawable scale.
            if !self.curved && rect.bounds[side] == self.footprint[side] {
                continue;
            }
            let axis = side % 2;
            let pad = (margin + rect.error + self.tile_error) * self.resolution[axis] + round;
            if side < 2 {
                inner[side] += pad;
            } else {
                inner[side] -= pad;
            }
        }
        if empty(inner) {
            return false;
        }
        self.world_rects.push(inner);
        contains(inner, self.footprint)
    }

    pub fn complete(&self) -> bool {
        self.valid && union_covers(&self.world_rects, self.footprint)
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
