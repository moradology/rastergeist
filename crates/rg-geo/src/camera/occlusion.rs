//! Footprint precedence for mosaic analytics: remove the native pixel centers
//! of a lower scene that lie inside the full-resolution raster of an upper one.
//!
//! The exact predicate for one center is two checked projections (lower pixel
//! to Mercator, Mercator to upper pixel). Evaluating it for every center of
//! every overlapped tile made the first mosaic poll O(overlap area) — hundreds
//! of milliseconds for a few UTM scenes. Here the predicate is evaluated
//! hierarchically, so the work is O(footprint boundary length):
//!
//! 1. Over a block of lower pixel centers, the map to upper pixel coordinates
//!    is modelled bilinearly from its four corner centers. Its exact values at
//!    the block center and the four edge midpoints measure the model error; a
//!    bound `e = SAFETY * measured + FLOOR` encloses every center of the block.
//! 2. The bilinear model lies in the convex hull of the corner values, so the
//!    hull widened by `e` encloses the true image of the block. A hull inside
//!    the upper raster culls the whole block in O(1); a hull outside drops that
//!    occluder for the block and all of its children in O(1).
//! 3. Undecided blocks split until they are at most `LEAF` pixels on a side.
//!    In a leaf each center is classified from the model; only centers within
//!    `e` of an upper raster edge (or where a projection failed or the model is
//!    unavailable) are tested with the exact per-pixel predicate.
//!
//! Smooth projection maps at tile scale have bilinear residuals of
//! micro-pixels, so ambiguity is confined to centers essentially on a
//! footprint edge. A branch cut or other discontinuity inside a block shows up
//! as a large midpoint discrepancy, which widens `e` until every affected
//! center is evaluated exactly. A model decides centers only when all nine
//! stencil projections of its block succeed: projection domain limits are
//! smooth curves at tile scale, which cannot enclose a block's interior
//! without crossing its stencil. Results are identical to the per-pixel
//! reference (`exclude_occluded_reference`, used by the differential tests).
use super::clip::{ClipMask, ClipRows};
use super::*;
use std::ops::Range;

/// Largest block side classified per center from one bilinear model.
const LEAF: u32 = 32;
/// Multiplier on the measured midpoint residual. For quadratic and cubic
/// residuals the midpoint error is within 4% of the maximum over the block.
const SAFETY: f64 = 4.;
/// Absolute model tolerance in upper-scene pixels, far above f64 round-off.
const FLOOR: f64 = 1e-2;

/// The full-resolution pixel-edge rectangle of an upper mosaic scene.
pub(crate) struct Occluder {
    src: CrsModel,
    grid: crate::grid::GeoGrid,
    /// Conservative Mercator box of the scene's planned geometry.
    bbox: Bounds,
}

impl Occluder {
    pub(crate) fn new(
        cog: &CogIndex,
        tiles: &[TileMesh],
        camera: Camera3857,
    ) -> Result<Option<Self>, PlanError> {
        let mut bbox = EMPTY;
        for m in tiles {
            let b = footprint_bounds(m, camera);
            extend(&mut bbox, [b[0], b[1]]);
            extend(&mut bbox, [b[2], b[3]]);
        }
        if bbox[0] > bbox[2] {
            return Ok(None);
        }
        let grid = crate::grid::SourceGrids::new(cog)
            .get(0)
            .map_err(|_| PlanError::InvalidNativeTile("missing IFD0 grid for mosaic analytics"))?
            .clone();
        Ok(Some(Self {
            src: CrsModel::from_geo_keys(&cog.geo_keys)
                .map_err(|e| PlanError::Proj(e.to_string()))?,
            grid,
            bbox,
        }))
    }

    /// Full-resolution pixel-edge coordinates of a Mercator point.
    fn uv(&self, [x, y]: Point) -> Option<Point> {
        let (sx, sy) = CrsModel::Epsg3857.transform_point(&self.src, x, y)?;
        let (u, v) = self.grid.unproject_in_crs(&self.src, sx, sy);
        Some([u, v])
    }

    fn inside(&self, [u, v]: Point) -> bool {
        (0.0..f64::from(self.grid.width)).contains(&u)
            && (0.0..f64::from(self.grid.height)).contains(&v)
    }

    fn contains(&self, p: Point) -> bool {
        self.uv(p).is_some_and(|uv| self.inside(uv))
    }

    /// Three-valued test of a modelled point whose true value is within `e`.
    fn classify(&self, [u, v]: Point, e: f64) -> Verdict {
        let (w, h) = (f64::from(self.grid.width), f64::from(self.grid.height));
        if u - e >= 0. && u + e < w && v - e >= 0. && v + e < h {
            Verdict::Inside
        } else if u + e < 0. || u - e >= w || v + e < 0. || v - e >= h {
            Verdict::Outside
        } else {
            // Also NaN: never decided by the model.
            Verdict::Ambiguous
        }
    }

    fn overlaps(&self, bbox: Bounds) -> bool {
        let shift =
            ((bbox[0] + bbox[2] - self.bbox[0] - self.bbox[2]) * 0.5 / WORLD).round() * WORLD;
        self.bbox[0] + shift <= bbox[2]
            && bbox[0] <= self.bbox[2] + shift
            && self.bbox[1] <= bbox[3]
            && bbox[1] <= self.bbox[3]
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Verdict {
    Inside,
    Outside,
    Ambiguous,
}

/// Bilinear model of one occluder's pixel coordinates over a block, from the
/// corner centers `[top-left, top-right, bottom-left, bottom-right]`.
#[derive(Clone, Copy)]
struct Model {
    corners: [Point; 4],
    err: f64,
}

impl Model {
    fn fit(samples: &[Point; 9]) -> Self {
        let [a, b, c, d] = [samples[0], samples[1], samples[2], samples[3]];
        let avg = |p: Point, q: Point| [(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5];
        // Center, top, bottom, left and right midpoints, as sampled in `Block::stencil`.
        let predicted = [
            avg(avg(a, b), avg(c, d)),
            avg(a, b),
            avg(c, d),
            avg(a, c),
            avg(b, d),
        ];
        let mut residual = 0f64;
        for (p, q) in predicted.iter().zip(&samples[4..]) {
            residual = residual.max((p[0] - q[0]).abs()).max((p[1] - q[1]).abs());
        }
        // A non-finite sample makes the bound NaN, so no center is decided by it.
        let finite = samples.iter().flatten().all(|v| v.is_finite());
        let err = if finite && residual.is_finite() {
            SAFETY * residual + FLOOR
        } else {
            f64::NAN
        };
        Self {
            corners: [a, b, c, d],
            err,
        }
    }

    /// Hull of the model over the whole block, widened by the error bound.
    fn hull(&self, o: &Occluder) -> Verdict {
        let mut b = EMPTY;
        for p in self.corners {
            extend(&mut b, p);
        }
        let e = self.err;
        let (w, h) = (f64::from(o.grid.width), f64::from(o.grid.height));
        if !e.is_finite() {
            Verdict::Ambiguous
        } else if b[0] - e >= 0. && b[2] + e < w && b[1] - e >= 0. && b[3] + e < h {
            Verdict::Inside
        } else if b[2] + e < 0. || b[0] - e >= w || b[3] + e < 0. || b[1] - e >= h {
            Verdict::Outside
        } else {
            Verdict::Ambiguous
        }
    }
}

fn lerp(p: Point, q: Point, t: f64) -> Point {
    [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]
}

/// A block of lower pixel centers `[x0, x1) x [y0, y1)` in tile-local indices.
#[derive(Clone, Copy)]
struct Block {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl Block {
    /// Corner centers, then center, top, bottom, left and right midpoints.
    fn stencil(&self) -> [Point; 9] {
        let (ax, bx) = (f64::from(self.x0) + 0.5, f64::from(self.x1) - 0.5);
        let (ay, by) = (f64::from(self.y0) + 0.5, f64::from(self.y1) - 0.5);
        let (mx, my) = ((ax + bx) * 0.5, (ay + by) * 0.5);
        [
            [ax, ay],
            [bx, ay],
            [ax, by],
            [bx, by],
            [mx, my],
            [mx, ay],
            [mx, by],
            [ax, my],
            [bx, my],
        ]
    }

    /// Split every side longer than `LEAF` in half.
    fn children(&self) -> impl Iterator<Item = Self> {
        let xs = if self.x1 - self.x0 > LEAF {
            let m = self.x0 + (self.x1 - self.x0) / 2;
            [(self.x0, m), (m, self.x1)]
        } else {
            [(self.x0, self.x1), (self.x1, self.x1)]
        };
        let ys = if self.y1 - self.y0 > LEAF {
            let m = self.y0 + (self.y1 - self.y0) / 2;
            [(self.y0, m), (m, self.y1)]
        } else {
            [(self.y0, self.y1), (self.y1, self.y1)]
        };
        ys.into_iter()
            .flat_map(move |(y0, y1)| xs.into_iter().map(move |(x0, x1)| Self { x0, y0, x1, y1 }))
            .filter(|b| b.x0 < b.x1 && b.y0 < b.y1)
    }

    fn is_leaf(&self) -> bool {
        self.x1 - self.x0 <= LEAF && self.y1 - self.y0 <= LEAF
    }
}

struct Classifier<'a, 'p> {
    proj: &'a Projection<'p>,
    rect: Rect,
    occluders: &'a [&'a Occluder],
    /// Occluded `(row, start, end)` runs, in any order.
    runs: Vec<(u32, u32, u32)>,
}

impl Classifier<'_, '_> {
    fn mercator(&self, [x, y]: Point) -> Option<Point> {
        self.proj
            .forward_exact([f64::from(self.rect.x0) + x, f64::from(self.rect.y0) + y])
    }

    /// The reference predicate for one center, restricted to `occluders`.
    fn exact(&self, x: u32, y: u32, occluders: impl Iterator<Item = usize>) -> bool {
        let mut occluders = occluders.peekable();
        if occluders.peek().is_none() {
            return false;
        }
        self.mercator([f64::from(x) + 0.5, f64::from(y) + 0.5])
            .is_some_and(|p| occluders.into_iter().any(|k| self.occluders[k].contains(p)))
    }

    fn fill(&mut self, b: Block) {
        for y in b.y0..b.y1 {
            self.runs.push((y, b.x0, b.x1));
        }
    }

    fn block(&mut self, b: Block, live: &[usize]) {
        let stencil = b.stencil();
        let mut merc = [[0.; 2]; 9];
        let mut projected = true;
        for (m, &p) in merc.iter_mut().zip(&stencil) {
            match self.mercator(p) {
                Some(q) => *m = q,
                None => {
                    projected = false;
                    break;
                }
            }
        }
        // Without a projected stencil no center may be decided by a model.
        let mut models: Vec<(usize, Option<Model>)> = Vec::with_capacity(live.len());
        for &k in live {
            let o = self.occluders[k];
            let model = projected
                .then(|| {
                    let mut uv = [[0.; 2]; 9];
                    for (out, &m) in uv.iter_mut().zip(&merc) {
                        *out = o.uv(m)?;
                    }
                    Some(Model::fit(&uv))
                })
                .flatten();
            match model.map(|m| m.hull(o)) {
                Some(Verdict::Inside) => {
                    self.fill(b);
                    return;
                }
                Some(Verdict::Outside) => {}
                _ => models.push((k, model)),
            }
        }
        if models.is_empty() {
            return;
        }
        if !b.is_leaf() {
            let live: Vec<usize> = models.iter().map(|&(k, _)| k).collect();
            for child in b.children() {
                self.block(child, &live);
            }
            return;
        }
        self.leaf(b, &models);
    }

    fn leaf(&mut self, b: Block, models: &[(usize, Option<Model>)]) {
        let [[ax, ay], [bx, _], [_, by], ..] = b.stencil();
        let param = |p: f64, a: f64, b: f64| if b > a { (p - a) / (b - a) } else { 0. };
        let mut ambiguous = Vec::with_capacity(models.len());
        let mut edges: Vec<(Point, Point)> = vec![([0.; 2], [0.; 2]); models.len()];
        for y in b.y0..b.y1 {
            let t = param(f64::from(y) + 0.5, ay, by);
            for ((_, model), edge) in models.iter().zip(edges.iter_mut()) {
                if let Some(m) = model {
                    *edge = (
                        lerp(m.corners[0], m.corners[2], t),
                        lerp(m.corners[1], m.corners[3], t),
                    );
                }
            }
            let mut start = None;
            for x in b.x0..b.x1 {
                let s = param(f64::from(x) + 0.5, ax, bx);
                ambiguous.clear();
                let mut inside = false;
                for (&(k, model), &(l, r)) in models.iter().zip(&edges) {
                    let verdict = match model {
                        Some(m) => self.occluders[k].classify(lerp(l, r, s), m.err),
                        None => Verdict::Ambiguous,
                    };
                    match verdict {
                        Verdict::Inside => {
                            inside = true;
                            break;
                        }
                        Verdict::Ambiguous => ambiguous.push(k),
                        Verdict::Outside => {}
                    }
                }
                let hidden = inside || self.exact(x, y, ambiguous.iter().copied());
                match (hidden, start) {
                    (true, None) => start = Some(x),
                    (false, Some(s)) => {
                        self.runs.push((y, s, x));
                        start = None;
                    }
                    _ => {}
                }
            }
            if let Some(s) = start {
                self.runs.push((y, s, b.x1));
            }
        }
    }
}

/// Pixel-edge extent of the mask's spans, if any.
fn mask_extent(mask: &ClipMask, w: u32, h: u32) -> Option<Block> {
    match mask {
        ClipMask::Empty => None,
        ClipMask::Full => Some(Block {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        }),
        ClipMask::Rows(rows) => {
            let mut b = Block {
                x0: w,
                y0: h,
                x1: 0,
                y1: 0,
            };
            for y in 0..h {
                for s in rows.row(y as usize) {
                    b = Block {
                        x0: b.x0.min(s.start),
                        y0: b.y0.min(y),
                        x1: b.x1.max(s.end),
                        y1: b.y1.max(y + 1),
                    };
                }
            }
            (b.x0 < b.x1 && b.y0 < b.y1).then_some(b)
        }
    }
}

/// Spans of `keep` minus the sorted runs of `cut`, appended to `out`.
fn subtract(keep: &[Range<u32>], cut: &[(u32, u32, u32)], out: &mut Vec<Range<u32>>) {
    let mut cut = cut.iter().map(|&(_, s, e)| s..e).peekable();
    for span in keep {
        let mut x = span.start;
        while x < span.end {
            while cut.peek().is_some_and(|c| c.end <= x) {
                cut.next();
            }
            match cut.peek() {
                Some(c) if c.start <= x => x = c.end.min(span.end),
                Some(c) if c.start < span.end => {
                    out.push(x..c.start);
                    x = c.end.min(span.end);
                }
                _ => {
                    out.push(x..span.end);
                    x = span.end;
                }
            }
        }
    }
}

/// Conservative Mercator box of a tile's true footprint. The mesh bounds
/// enclose its vertices; between vertices the projected raster edge can bow
/// out by up to the mesh's measured refinement error (screen pixels), and the
/// f32 vertex offsets round by a few ulps of the box size.
pub(crate) fn footprint_bounds(mesh: &TileMesh, camera: Camera3857) -> Bounds {
    let [rx, ry] = camera.resolution();
    let b: Bounds = std::array::from_fn(|i| mesh.origin[i % 2] + f64::from(mesh.bounds[i]));
    let round = 4. * f64::from(f32::EPSILON) * (b[2] - b[0]).abs().max((b[3] - b[1]).abs());
    let (px, py) = (mesh.error * rx + round, mesh.error * ry + round);
    [b[0] - px, b[1] - py, b[2] + px, b[3] + py]
}

fn setup<'p>(mesh: &TileMesh, camera: Camera3857, occluders: &[&'p Occluder]) -> Vec<&'p Occluder> {
    let bbox = footprint_bounds(mesh, camera);
    occluders
        .iter()
        .copied()
        .filter(|o| o.overlaps(bbox))
        .collect()
}

/// Remove native pixel centers owned by an upper scene's raster footprint
/// from a lower scene's analytics mask. Precedence is by footprint, so the
/// counts never include a location twice and never depend on pixel values.
pub(crate) fn exclude_occluded(
    mask: ClipMask,
    mesh: &TileMesh,
    cog: &CogIndex,
    ifd: u16,
    camera: Camera3857,
    occluders: &[&Occluder],
) -> Result<ClipMask, PlanError> {
    let r = mesh.tile.valid_rect;
    let (w, h) = (r.width(), r.height());
    let hit = setup(mesh, camera, occluders);
    let Some(extent) = mask_extent(&mask, w, h).filter(|_| !hit.is_empty()) else {
        return Ok(mask);
    };
    let src = CrsModel::from_geo_keys(&cog.geo_keys).map_err(|e| PlanError::Proj(e.to_string()))?;
    let points = Cell::new(0);
    let missing = || PlanError::InvalidNativeTile("missing resolved IFD for clipping");
    let grids = crate::grid::SourceGrids::new(cog);
    let proj = Projection {
        src: &src,
        ifd: cog.ifds.get(usize::from(ifd)).ok_or_else(missing)?,
        grid: grids.get(ifd).map_err(|_| missing())?,
        refine_perimeter: false,
        points: &points,
    };
    let mut classifier = Classifier {
        proj: &proj,
        rect: r,
        occluders: &hit,
        runs: Vec::new(),
    };
    let all: Vec<usize> = (0..hit.len()).collect();
    classifier.block(extent, &all);
    let mut runs = classifier.runs;
    if runs.is_empty() {
        return Ok(mask);
    }
    runs.sort_unstable();
    let whole = 0..w;
    let full = std::slice::from_ref(&whole);
    let mut rows = ClipRows::new(h as usize);
    let mut at = 0;
    let mut row = Vec::new();
    for y in 0..h {
        let keep: &[Range<u32>] = match &mask {
            ClipMask::Full => full,
            ClipMask::Rows(rows) => rows.row(y as usize),
            ClipMask::Empty => &[],
        };
        let end = at + runs[at..].partition_point(|&(ry, ..)| ry == y);
        row.clear();
        subtract(keep, &runs[at..end], &mut row);
        at = end;
        rows.spans.extend(row.iter().cloned());
        rows.finish_row();
    }
    Ok(rows.finish(mesh))
}

/// The per-center reference predicate: every candidate center is tested.
/// Kept for differential tests of [`exclude_occluded`].
#[cfg(test)]
pub(crate) fn exclude_occluded_reference(
    mask: ClipMask,
    mesh: &TileMesh,
    cog: &CogIndex,
    ifd: u16,
    camera: Camera3857,
    occluders: &[&Occluder],
) -> Result<ClipMask, PlanError> {
    let r = mesh.tile.valid_rect;
    let hit = setup(mesh, camera, occluders);
    if hit.is_empty() || matches!(mask, ClipMask::Empty) {
        return Ok(mask);
    }
    let src = CrsModel::from_geo_keys(&cog.geo_keys).map_err(|e| PlanError::Proj(e.to_string()))?;
    let points = Cell::new(0);
    let grids = crate::grid::SourceGrids::new(cog);
    let proj = Projection {
        src: &src,
        ifd: &cog.ifds[usize::from(ifd)],
        grid: grids.get(ifd).unwrap(),
        refine_perimeter: false,
        points: &points,
    };
    let (w, h) = (r.width(), r.height());
    let visible = |x: u32, y: u32| {
        let Some(p) = proj.forward_exact([f64::from(r.x0 + x) + 0.5, f64::from(r.y0 + y) + 0.5])
        else {
            return true;
        };
        !hit.iter().any(|o| o.contains(p))
    };
    let mut rows = ClipRows::new(h as usize);
    let whole = 0..w;
    let full = std::slice::from_ref(&whole);
    for y in 0..h {
        let spans: &[Range<u32>] = match &mask {
            ClipMask::Full => full,
            ClipMask::Rows(rows) => rows.row(y as usize),
            ClipMask::Empty => &[],
        };
        for span in spans {
            let mut start = None;
            for x in span.clone() {
                match (visible(x, y), start) {
                    (true, None) => start = Some(x),
                    (false, Some(s)) => {
                        rows.spans.push(s..x);
                        start = None;
                    }
                    _ => {}
                }
            }
            if let Some(s) = start {
                rows.spans.push(s..span.end);
            }
        }
        rows.finish_row();
    }
    Ok(rows.finish(mesh))
}
