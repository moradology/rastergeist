//! Clip in the same unwrapped Mercator frame as the rendering triangles. All
//! intersections carry TIFF pixel-edge coordinates through the affine triangle.
use super::polar_clip::PolarClip;
use super::*;
use std::ops::Range;

pub enum ClipMask {
    Empty,
    Full,
    Rows(ClipRows),
}

/// Packed row spans. Offsets include a sentinel for the last row.
pub struct ClipRows {
    offsets: Vec<u32>,
    pub(super) spans: Vec<Range<u32>>,
}

impl ClipRows {
    pub fn row(&self, y: usize) -> &[Range<u32>] {
        &self.spans[self.offsets[y] as usize..self.offsets[y + 1] as usize]
    }

    fn new(height: usize) -> Self {
        let mut offsets = Vec::with_capacity(height + 1);
        offsets.push(0);
        Self {
            offsets,
            spans: Vec::with_capacity(height),
        }
    }

    pub(super) fn finish_row(&mut self) {
        self.offsets.push(self.spans.len() as u32);
    }

    fn finish(self, mesh: &TileMesh) -> ClipMask {
        if self.spans.is_empty() {
            ClipMask::Empty
        } else if mesh.covers_tile
            && (0..self.offsets.len() - 1).all(|y| self.row(y) == [0..mesh.tile.valid_rect.width()])
        {
            ClipMask::Full
        } else {
            ClipMask::Rows(self)
        }
    }
}

type Vertex = [f64; 4];

// All rows share one span pool, including rows crossing a seam or cap twice.
#[derive(Default)]
struct Envelope {
    heads: Vec<usize>,
    nodes: Vec<(Range<u32>, usize)>,
}

impl Envelope {
    fn reset(&mut self, h: usize) {
        self.heads.clear();
        self.heads.resize(h, usize::MAX);
        self.nodes.clear();
    }
    fn add(&mut self, y: usize, span: Range<u32>) {
        let head = self.heads[y];
        if let Some((last, _)) = self.nodes.get_mut(head)
            && last.start <= span.end
            && span.start <= last.end
        {
            last.start = last.start.min(span.start);
            last.end = last.end.max(span.end);
            return;
        }
        self.heads[y] = self.nodes.len();
        self.nodes.push((span, head));
    }
    fn collect(&self, y: usize, row: &mut Vec<Range<u32>>) {
        row.clear();
        let mut at = self.heads[y];
        while let Some((s, next)) = self.nodes.get(at) {
            row.push(s.start..s.end);
            at = *next;
        }
        union(row);
    }
}

#[derive(Default)]
struct Scratch {
    outer: Envelope,
    inner: Envelope,
    outside: Vec<Range<u32>>,
    inside: Vec<Range<u32>>,
}

impl NativeView {
    /// Masks are indexed by manifest tile ID. Underlays have no analytics pixels.
    pub fn clip_masks(
        &mut self,
        camera: Camera3857,
        cog: &CogIndex,
    ) -> Result<Vec<ClipMask>, PlanError> {
        let pieces = camera.pieces()?;
        let src = CrsModel::from_geo_keys(&cog.geo_keys)?;
        let points = Cell::new(0);
        let missing = || PlanError::InvalidNativeTile("missing resolved IFD for clipping");
        let grids = crate::grid::SourceGrids::new(cog);
        let proj = Projection {
            src: &src,
            ifd: cog.ifds.get(self.resolved_ifd as usize).ok_or_else(missing)?,
            grid: grids.get(self.resolved_ifd).map_err(|_| missing())?,
            refine_perimeter: false,
            points: &points,
        };
        if self.tiles.is_empty() {
            return Ok(Vec::new());
        }
        let polar = match cog.epsg() {
            Some(3413 | 3031) => PolarClip::new(camera, &proj),
            _ => None,
        };
        let utm_northing = match cog.epsg() {
            Some(32601..=32660) => Some(0.0..=9_330_000.0),
            Some(32701..=32760) => Some(1_100_000.0..=10_000_000.0),
            _ => None,
        };
        let mut scratch = Scratch::default();
        let masks = self
            .tiles
            .iter()
            .map(|m| {
                if m.level == MeshLevel::Fine && m.tile.primary_ifd == self.resolved_ifd {
                    tile_mask(
                        m,
                        &proj,
                        &pieces,
                        camera,
                        polar.as_ref(),
                        utm_northing.as_ref(),
                        &mut scratch,
                    )
                } else {
                    ClipMask::Empty
                }
            })
            .collect();
        self.proj_points += points.get();
        Ok(masks)
    }
}

// Intersect a native scanline with a triangle once. Within that interval
// both Mercator coordinates are affine in x. Moving each outer clipping
// plane inward by twice its pad yields the inner interval on the same line.
fn rasterize(t: [Vertex; 3], b: Bounds, pad: Point, scratch: &mut Scratch, w: u32) {
    let du = [t[1][2] - t[0][2], t[2][2] - t[0][2]];
    let dv = [t[1][3] - t[0][3], t[2][3] - t[0][3]];
    let det = du[0] * dv[1] - du[1] * dv[0];
    if det == 0. {
        return;
    }
    let gradient = |axis: usize| {
        let d = [t[1][axis] - t[0][axis], t[2][axis] - t[0][axis]];
        [
            (d[0] * dv[1] - d[1] * dv[0]) / det,
            (du[0] * d[1] - du[1] * d[0]) / det,
        ]
    };
    let gradients = [gradient(0), gradient(1)];
    let min_y = t.iter().map(|v| v[3]).fold(f64::INFINITY, f64::min);
    let max_y = t.iter().map(|v| v[3]).fold(f64::NEG_INFINITY, f64::max);
    let y0 = (min_y - 0.5).ceil() as usize;
    let y1 = ((max_y + 0.5).floor() as usize).min(scratch.outer.heads.len());
    for y in y0..y1 {
        let v = y as f64 + 0.5;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..3 {
            let (a, c) = (t[i], t[(i + 1) % 3]);
            if v == a[3] {
                lo = lo.min(a[2]);
                hi = hi.max(a[2]);
            }
            if (a[3] < v && v < c[3]) || (c[3] < v && v < a[3]) {
                let x = a[2] + (v - a[3]) / (c[3] - a[3]) * (c[2] - a[2]);
                lo = lo.min(x);
                hi = hi.max(x);
            }
        }
        let mut inner = [lo, hi];
        for axis in 0..2 {
            let [gx, gy] = gradients[axis];
            let center = t[0][axis] + gy * (v - t[0][3]);
            let margin = pad[axis] + gx.abs() + gy.abs();
            if gx == 0. {
                if center < b[axis] - margin || center > b[axis + 2] + margin {
                    hi = f64::NEG_INFINITY;
                    inner[1] = hi;
                    break;
                }
                if center < b[axis] + margin || center > b[axis + 2] - margin {
                    inner[1] = f64::NEG_INFINITY;
                }
            } else {
                let a = t[0][2] + (b[axis] - center) / gx;
                let c = t[0][2] + (b[axis + 2] - center) / gx;
                let dx = margin / gx.abs();
                let left = a.min(c) - dx;
                let right = a.max(c) + dx;
                lo = lo.max(left);
                hi = hi.min(right);
                inner[0] = inner[0].max(left + 2. * dx);
                inner[1] = inner[1].min(right - 2. * dx);
            }
        }
        for (env, [lo, hi]) in [(&mut scratch.outer, [lo, hi]), (&mut scratch.inner, inner)] {
            let start = (lo - 0.5).ceil() as u32;
            let end = ((hi + 0.5).floor() as u32).min(w);
            if start < end {
                env.add(y, start..end);
            }
        }
    }
}

fn union(row: &mut Vec<Range<u32>>) {
    row.sort_unstable_by_key(|r| r.start);
    let mut n = 0;
    for i in 0..row.len() {
        if n > 0 && row[i].start <= row[n - 1].end {
            row[n - 1].end = row[n - 1].end.max(row[i].end);
        } else {
            row.swap(n, i);
            n += 1;
        }
    }
    row.truncate(n);
}

fn copies(pieces: &[Bounds], x: f64) -> impl Iterator<Item = Bounds> + '_ {
    pieces.iter().flat_map(move |&b| {
        let mid = (b[0] + b[2]) * 0.5;
        let k = ((x - mid) / WORLD).round();
        [k - 1., k, k + 1.].into_iter().filter_map(move |copy| {
            if b[0] == -CAP && b[2] == CAP {
                return (copy == k).then_some([f64::NEG_INFINITY, b[1], f64::INFINITY, b[3]]);
            }
            Some([b[0] + copy * WORLD, b[1], b[2] + copy * WORLD, b[3]])
        })
    })
}

fn padded(b: Bounds, dx: f64, dy: f64) -> Bounds {
    [b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy]
}

fn tile_mask(
    mesh: &TileMesh,
    proj: &Projection,
    pieces: &[Bounds],
    camera: Camera3857,
    polar: Option<&PolarClip>,
    utm_northing: Option<&std::ops::RangeInclusive<f64>>,
    scratch: &mut Scratch,
) -> ClipMask {
    let rect = mesh.tile.valid_rect;
    let (w, h) = (rect.width(), rect.height() as usize);
    let [x0, y0, x1, y1] = camera.bounds;
    let mid = (x0 + x1) * 0.5;
    let included = |p| {
        proj.forward_exact(p).is_some_and(|[x, y]| {
            y.abs() <= CAP
                && y0 <= y
                && y <= y1
                && (x1 - x0 >= WORLD || (x0..=x1).contains(&near(x, mid, WORLD)))
        })
    };
    let bbox = std::array::from_fn(|i| mesh.origin[i % 2] + f64::from(mesh.bounds[i]));
    let pad = camera
        .resolution()
        .map(|s| 0.5 * s + 8. * f64::EPSILON * WORLD);
    let native_step = f64::from(rect.width().min(rect.height()));
    let expanded = padded(
        bbox,
        pad[0] + (bbox[2] - bbox[0]) / native_step,
        pad[1] + (bbox[3] - bbox[1]) / native_step,
    );
    let empty = copies(pieces, mesh.origin[0])
        .all(|b| (0..2).any(|i| expanded[i] > b[i + 2] || expanded[i + 2] < b[i]));
    let full = mesh.covers_tile
        && copies(pieces, mesh.origin[0]).any(|b| {
            contains(b, [expanded[0], expanded[1]]) && contains(b, [expanded[2], expanded[3]])
        });
    if polar.is_none() && (empty || full) {
        let edges = [
            f64::from(rect.x0),
            f64::from(rect.y0),
            f64::from(rect.x1),
            f64::from(rect.y1),
        ];
        let c = corners(edges);
        let probes = [c[0], c[1], c[2], c[3], mix(c[0], c[2], 0.5)].map(included);
        if full && probes == [true; 5] {
            return ClipMask::Full;
        }
        if mesh.covers_tile && empty && probes == [false; 5] {
            return ClipMask::Empty;
        }
    }

    let affine = proj.ifd.pixel_to_crs;
    if proj.src.is_web_mercator()
        && affine.b == 0.
        && affine.d == 0.
        && affine.a.abs() * f64::from(w) < WORLD * 0.5
    {
        // Separable affine grid. Binary searches use the original camera's
        // f64 edges so adjacent representable coordinates stay distinguishable.
        let mut rows = ClipRows::new(h);
        let x_at = |x: u32| affine.forward(f64::from(rect.x0 + x) + 0.5, 0.).0;
        let center = x_at(w / 2);
        let base = ((mid - center) / WORLD).round();
        let mut runs = Vec::with_capacity(2);
        if x1 - x0 >= WORLD {
            runs.push(0..w);
        } else {
            for k in [base - 1., base, base + 1.] {
                let at = |i| x_at(if affine.a > 0. { i } else { w - 1 - i }) + k * WORLD;
                let start = partition(w, |i| at(i) < x0);
                let end = partition(w, |i| at(i) <= x1);
                if start < end {
                    runs.push(if affine.a > 0. {
                        start..end
                    } else {
                        w - end..w - start
                    });
                }
            }
            union(&mut runs);
        }
        for y in 0..h {
            let py = affine.forward(0., f64::from(rect.y0) + y as f64 + 0.5).1;
            if py.abs() <= CAP && y0 <= py && py <= y1 {
                rows.spans.extend_from_slice(&runs);
            }
            rows.finish_row();
        }
        return rows.finish(mesh);
    }

    if let Some(polar) = polar {
        let mut rows = ClipRows::new(h);
        polar.rows(mesh, proj, &included, &mut rows);
        return rows.finish(mesh);
    }

    if let Some(northing) = utm_northing
        && affine.b == 0.
        && affine.d == 0.
        && affine.a > 0.
    {
        let (e0, n0) = affine.forward(rect.x0.into(), rect.y0.into());
        let (e1, n1) = affine.forward(rect.x1.into(), rect.y1.into());
        // Within one half of a UTM zone, meridians and parallels are
        // monotone in both easting and northing. Stay in the regular UTM
        // domain, on one side of the central meridian and the equator.
        if e0 >= 166_000.
            && e1 <= 834_000.
            && (e0 >= 500_000. || e1 <= 500_000.)
            && northing.contains(&n0)
            && northing.contains(&n1)
            && (near(mesh.origin[0], mid, WORLD) - mid).abs() < CAP * 0.5
            && let Some(rows) = monotone_rows(mesh, proj, camera)
        {
            return rows.finish(mesh);
        }
    }

    let mut rows = ClipRows::new(h);
    scratch.outer.reset(h);
    scratch.inner.reset(h);
    for idx in mesh.indices.chunks_exact(3) {
        let t = [idx[0], idx[1], idx[2]].map(|i| {
            // The same two-word offset the df64 vertex shader reconstructs.
            let v = mesh.vertices[usize::from(i)];
            let [dx, dy] = v.offset();
            [mesh.origin[0] + dx, mesh.origin[1] + dy, f64::from(v.px[0]), f64::from(v.px[1])]
        });
        let mut extent = EMPTY;
        for p in t {
            extend(&mut extent, [p[0], p[1]]);
        }
        for b in copies(pieces, t[0][0]) {
            if b[0] > extent[2] + pad[0] + (extent[2] - extent[0])
                || b[2] < extent[0] - pad[0] - (extent[2] - extent[0])
            {
                continue;
            }
            rasterize(t, b, pad, scratch, w);
        }
    }

    for y in 0..h {
        let exact = |x| {
            included([
                f64::from(rect.x0 + x) + 0.5,
                f64::from(rect.y0) + y as f64 + 0.5,
            ])
        };
        scratch.outer.collect(y, &mut scratch.outside);
        scratch.inner.collect(y, &mut scratch.inside);
        // If the true run reaches an outer boundary, follow it until
        // an exterior center (or the tile edge) brackets that transition.
        for span in &mut scratch.outside {
            while span.start > 0 && exact(span.start - 1) {
                span.start -= 1;
            }
            while span.end < w && exact(span.end) {
                span.end += 1;
            }
        }
        union(&mut scratch.outside);
        let mut inner = scratch.inside.iter().peekable();
        let begin = rows.spans.len();
        for r in &scratch.outside {
            let mut x = r.start;
            while x < r.end {
                while inner.peek().is_some_and(|s| s.end <= x) {
                    inner.next();
                }
                let mut end = x + 1;
                let accepted = if inner.peek().is_some_and(|s| s.start <= x) {
                    let s = inner.next().unwrap();
                    if exact(x) && exact(s.end - 1) {
                        end = s.end;
                        true
                    } else {
                        // An endpoint disagreed with interpolation. Check every
                        // center in this candidate, including narrow islands.
                        exact(x)
                    }
                } else {
                    exact(x)
                };
                if accepted {
                    if rows.spans.len() > begin && rows.spans.last().unwrap().end == x {
                        rows.spans.last_mut().unwrap().end = end;
                    } else {
                        rows.spans.push(x..end);
                    }
                }
                x = end;
            }
        }
        rows.finish_row();
    }
    rows.finish(mesh)
}

fn partition(n: u32, pred: impl Fn(u32) -> bool) -> u32 {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        if pred(m) {
            lo = m + 1;
        } else {
            hi = m;
        }
    }
    lo
}

// Find four half-plane crossings on each native scanline. Each crossing is
// monotone in y, so equal integer crossings at two rows certify every row
// between them. Every transition is determined by the actual forward map.
fn monotone_rows(mesh: &TileMesh, proj: &Projection, camera: Camera3857) -> Option<ClipRows> {
    let r = mesh.tile.valid_rect;
    let w = r.width();
    let [x0, y0, x1, y1] = camera.bounds;
    let mid = (x0 + x1) * 0.5;
    let cuts = |y: u32, a: [u32; 4], b: [u32; 4]| {
        let world = |i| {
            let p = proj
                .forward_exact([f64::from(r.x0 + i) + 0.5, f64::from(r.y0 + y) + 0.5])?;
            Some([near(p[0], mid, WORLD), p[1]])
        };
        let first = world(0)?;
        let last = world(w - 1)?;
        let mut cuts = [0; 4];
        for (axis, (lo, hi)) in [(x0, x1), (y0.max(-CAP), y1.min(CAP))]
            .into_iter()
            .enumerate()
        {
            if axis == 0 && x1 - x0 >= WORLD {
                cuts[1] = w;
                continue;
            }
            let inc = first[axis] <= last[axis];
            let tests = |v: f64| {
                if inc {
                    [v < lo, v <= hi]
                } else {
                    [v > hi, v >= lo]
                }
            };
            for k in 0..2 {
                let edge = 2 * axis + k;
                let lower = a[edge].min(b[edge]);
                let upper = a[edge].max(b[edge]);
                cuts[edge] = if lower == upper || !tests(first[axis])[k] {
                    lower
                } else if tests(last[axis])[k] {
                    upper
                } else {
                    let (mut lo, mut hi) = (lower, upper);
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if tests(world(mid)?[axis])[k] {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    lo
                };
            }
        }
        Some(cuts)
    };
    fn fill(
        lo: u32,
        hi: u32,
        a: [u32; 4],
        b: [u32; 4],
        cuts: &impl Fn(u32, [u32; 4], [u32; 4]) -> Option<[u32; 4]>,
        rows: &mut ClipRows,
    ) -> Option<()> {
        if a != b && hi > lo + 1 {
            let mid = lo + (hi - lo) / 2;
            let m = cuts(mid, a, b)?;
            fill(lo, mid, a, m, cuts, rows)?;
            fill(mid, hi, m, b, cuts, rows)?;
        } else {
            let span = a[0].max(a[2])..a[1].min(a[3]);
            for _ in lo..hi {
                if !span.is_empty() {
                    rows.spans.push(span.start..span.end);
                }
                rows.finish_row();
            }
        }
        Some(())
    }
    let mut rows = ClipRows::new(r.height() as usize);
    let last = r.height() - 1;
    let first = cuts(0, [0; 4], [w; 4])?;
    let end = if last == 0 {
        first
    } else {
        cuts(last, [0; 4], [w; 4])?
    };
    fill(0, last, first, end, &cuts, &mut rows)?;
    fill(last, last + 1, end, end, &cuts, &mut rows)?;
    Some(rows)
}

/// The full-resolution pixel-edge rectangle of an upper mosaic scene.
pub(crate) struct Occluder {
    src: CrsModel,
    grid: crate::grid::GeoGrid,
    /// Conservative Mercator box of the scene's planned geometry.
    bbox: Bounds,
}

impl Occluder {
    pub(crate) fn new(cog: &CogIndex, tiles: &[TileMesh]) -> Result<Option<Self>, PlanError> {
        let mut bbox = EMPTY;
        for m in tiles {
            for i in [0, 2] {
                extend(
                    &mut bbox,
                    [
                        m.origin[0] + f64::from(m.bounds[i]),
                        m.origin[1] + f64::from(m.bounds[i + 1]),
                    ],
                );
            }
        }
        if bbox[0] > bbox[2] {
            return Ok(None);
        }
        let grid = crate::grid::SourceGrids::new(cog)
            .get(0)
            .map_err(|_| PlanError::InvalidNativeTile("missing IFD0 grid for mosaic analytics"))?
            .clone();
        Ok(Some(Self {
            src: CrsModel::from_geo_keys(&cog.geo_keys)?,
            grid,
            bbox,
        }))
    }

    fn contains(&self, [x, y]: Point) -> bool {
        CrsModel::Epsg3857
            .transform_point(&self.src, x, y)
            .is_some_and(|(sx, sy)| {
                let (u, v) = self.grid.unproject_in_crs(&self.src, sx, sy);
                (0.0..f64::from(self.grid.width)).contains(&u)
                    && (0.0..f64::from(self.grid.height)).contains(&v)
            })
    }
}

/// Remove native pixel centers owned by an upper scene's raster footprint
/// from a lower scene's analytics mask. Precedence is by footprint, so the
/// counts never include a location twice and never depend on pixel values.
pub(crate) fn exclude_occluded(
    mask: ClipMask,
    mesh: &TileMesh,
    cog: &CogIndex,
    ifd: u16,
    occluders: &[&Occluder],
) -> Result<ClipMask, PlanError> {
    let r = mesh.tile.valid_rect;
    let bbox: Bounds = std::array::from_fn(|i| mesh.origin[i % 2] + f64::from(mesh.bounds[i]));
    let hit: Vec<&Occluder> = occluders
        .iter()
        .copied()
        .filter(|o| {
            let shift = ((bbox[0] + bbox[2] - o.bbox[0] - o.bbox[2]) * 0.5 / WORLD).round() * WORLD;
            o.bbox[0] + shift <= bbox[2]
                && bbox[0] <= o.bbox[2] + shift
                && o.bbox[1] <= bbox[3]
                && bbox[1] <= o.bbox[3]
        })
        .collect();
    if hit.is_empty() || matches!(mask, ClipMask::Empty) {
        return Ok(mask);
    }
    let src = CrsModel::from_geo_keys(&cog.geo_keys)?;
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
    let (w, h) = (r.width(), r.height());
    // Every candidate center is tested. A projected UTM footprint edge can
    // cross a Mercator row twice between sparse samples, so no stride is sound.
    let visible = |x: u32, y: u32| {
        let Some(p) = proj.forward_exact([
            f64::from(r.x0 + x) + 0.5,
            f64::from(r.y0 + y) + 0.5,
        ]) else {
            return true;
        };
        !hit.iter().any(|o| o.contains(p))
    };
    let mut rows = ClipRows::new(h as usize);
    let full = [0..w];
    let mut row = Vec::new();
    for y in 0..h {
        let spans: &[Range<u32>] = match &mask {
            ClipMask::Full => &full,
            ClipMask::Rows(rows) => rows.row(y as usize),
            ClipMask::Empty => &[],
        };
        row.clear();
        for span in spans {
            let mut start = None;
            for x in span.clone() {
                match (visible(x, y), start) {
                    (true, None) => start = Some(x),
                    (false, Some(s)) => {
                        row.push(s..x);
                        start = None;
                    }
                    _ => {}
                }
            }
            if let Some(s) = start {
                row.push(s..span.end);
            }
        }
        row.retain(|r| !r.is_empty());
        union(&mut row);
        rows.spans.extend(row.iter().cloned());
        rows.finish_row();
    }
    Ok(rows.finish(mesh))
}
