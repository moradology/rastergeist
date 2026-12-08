//! Native image selection in the periodic Web Mercator display domain.
use super::*;
use cogzilla_tiff::IfdMeta;
use std::cell::Cell;

mod mesh;
pub use mesh::TileMesh;

pub const CAP: f64 = 20_037_508.342_789_244;
const WORLD: f64 = 2.0 * CAP;
type Point = [f64; 2];
type Bounds = [f64; 4];

#[derive(Clone, Copy, Debug)]
pub struct Camera3857 {
    pub bounds: [f64; 4],
    pub width: u32,
    pub height: u32,
}

impl Camera3857 {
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
        let x = (x0 + CAP).rem_euclid(WORLD) - CAP;
        let end = x + (x1 - x0);
        let mut out = vec![[x, lo, end.min(CAP), hi]];
        if end > CAP {
            out.push([-CAP, lo, end - WORLD, hi]);
        }
        Ok(out)
    }
}

struct Projection<'a> {
    src: &'a CrsModel,
    ifd: &'a IfdMeta,
    points: &'a Cell<u64>,
}
fn near(x: f64, reference: f64, period: f64) -> f64 {
    x + ((reference - x) / period).round() * period
}
impl Projection<'_> {
    fn forward(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (x, y) = self.ifd.pixel_to_crs.forward(p[0], p[1]);
        self.src
            .transform_point(&CrsModel::Epsg3857, x, y)
            .map(|(x, y)| [x, y])
    }
    fn inverse(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (mut x, y) = CrsModel::Epsg3857.transform_point(self.src, p[0], p[1])?;
        let period = if self.src.is_geographic() {
            360.
        } else if self.src.is_web_mercator() {
            WORLD
        } else {
            0.
        };
        if period > 0. {
            let (cx, _) = self.ifd.pixel_to_crs.forward(
                f64::from(self.ifd.width) * 0.5,
                f64::from(self.ifd.height) * 0.5,
            );
            x = near(x, cx, period);
        }
        let (x, y) = self.ifd.crs_to_pixel.forward(x, y);
        (x.is_finite() && y.is_finite()).then_some([x, y])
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
fn extend(b: &mut Bounds, p: Point) {
    for i in 0..2 {
        b[i] = b[i].min(p[i]);
        b[i + 2] = b[i + 2].max(p[i]);
    }
}
const EMPTY: Bounds = [
    f64::INFINITY,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NEG_INFINITY,
];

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

struct Footprint {
    bounds: Bounds,
    covered: Vec<Point>, // native pixels where the camera and image overlap
    uncertain: bool,
}

impl Footprint {
    fn edge(
        &mut self,
        proj: &Projection,
        screen: [Point; 2],
        pixels: [Option<Point>; 2],
        depth: u8,
        rect: Bounds,
    ) {
        let mid = mix(screen[0], screen[1], 0.5);
        let pm = proj.inverse(mid);
        let [Some(a), Some(b), Some(m)] = [pixels[0], pixels[1], pm] else {
            self.uncertain = true;
            return;
        };
        let linear = mix(a, b, 0.5);
        if depth < 2 || (linear[0] - m[0]).hypot(linear[1] - m[1]) > 0.5 {
            if depth == 12 {
                self.uncertain = true;
                return;
            }
            self.edge(proj, [screen[0], mid], [Some(a), pm], depth + 1, rect);
            self.edge(proj, [mid, screen[1]], [pm, Some(b)], depth + 1, rect);
        } else {
            for p in [a, m, b] {
                extend(&mut self.bounds, p);
            }
            if let Some(clipped) = clip_segment(a, b, rect) {
                self.covered.extend(clipped);
            }
        }
    }
    fn new(proj: &Projection, view: Bounds) -> Self {
        let mut f = Self {
            bounds: EMPTY,
            covered: vec![],
            uncertain: false,
        };
        let rect = [
            0.,
            0.,
            f64::from(proj.ifd.width),
            f64::from(proj.ifd.height),
        ];
        let c = corners(view);
        for i in 0..4 {
            let edge = [c[i], c[(i + 1) % 4]];
            f.edge(proj, edge, edge.map(|p| proj.inverse(p)), 0, rect);
        }
        for i in 0..5 {
            for j in 0..5 {
                let p = [
                    view[0] + (view[2] - view[0]) * f64::from(i) / 4.,
                    view[1] + (view[3] - view[1]) * f64::from(j) / 4.,
                ];
                if let Some(q) = proj.inverse(p) {
                    extend(&mut f.bounds, q);
                    if contains(rect, q) {
                        f.covered.push(q);
                    }
                } else {
                    f.uncertain = true;
                }
            }
        }
        // Includes a small source entirely between the screen probes.
        for p in corners(rect)
            .into_iter()
            .chain([mix([0., 0.], [rect[2], rect[3]], 0.5)])
        {
            if let Some(mut q) = proj.forward(p) {
                q[0] = near(q[0], (view[0] + view[2]) * 0.5, WORLD);
                if contains(view, q) {
                    f.covered.push(p);
                    extend(&mut f.bounds, p);
                }
            }
        }
        if f.uncertain {
            f.bounds = rect;
        }
        f
    }
}

// Sample the inverse Jacobian at covered points, including footprint intersections.
fn scale_at(proj: &Projection, p: Point, res: Point) -> Option<f64> {
    let [x, y] = proj.forward(p)?;
    let left = proj.inverse([x - res[0] * 0.5, y])?;
    let right = proj.inverse([x + res[0] * 0.5, y])?;
    let bottom = proj.inverse([x, y - res[1] * 0.5])?;
    let top = proj.inverse([x, y + res[1] * 0.5])?;
    let sigma = smallest_singular_value(
        [right[0] - left[0], right[1] - left[1]],
        [top[0] - bottom[0], top[1] - bottom[1]],
    );
    sigma.is_finite().then_some(sigma)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MeshLevel {
    Fine = 0,
    Underlay = 1,
}

pub const DEFAULT_GPU_BYTES: u64 = 192 << 20;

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
    have: &[(u16, u32, u32)],
) -> Result<NativeView, PlanError> {
    let pieces = camera.pieces()?;
    let primary = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let cog = sources
        .get(&primary)
        .ok_or(PlanError::MissingSource(primary))?;
    let src = CrsModel::from_geo_keys(&cog.geo_keys)?;
    let points = Cell::new(0);
    let base = cog.ifds.first().ok_or(PlanError::InvalidIfd(primary, 0))?;
    let projection = |ifd| Projection {
        src: &src,
        ifd,
        points: &points,
    };
    let proj = projection(base);
    let footprints: Vec<_> = pieces.iter().map(|&p| Footprint::new(&proj, p)).collect();
    let mut ratio = footprints
        .iter()
        .flat_map(|f| &f.covered)
        .filter_map(|&p| scale_at(&proj, p, camera.resolution()))
        .fold(f64::INFINITY, f64::min);
    if !ratio.is_finite() {
        let center = [f64::from(base.width) * 0.5, f64::from(base.height) * 0.5];
        ratio = scale_at(&proj, center, camera.resolution()).unwrap_or(f64::INFINITY);
    }

    let mut levels = vec![];
    for (i, ifd) in cog.ifds.iter().enumerate() {
        if let Ok(level) = resolve_common_grid(sources, inputs, i as u16) {
            let dec = (f64::from(base.width) / f64::from(ifd.width))
                .max(f64::from(base.height) / f64::from(ifd.height));
            levels.push((dec, i as u16, level));
        }
    }
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    if levels.is_empty() {
        return Err(resolve_common_grid(sources, inputs, 0).unwrap_err());
    }
    // Only strictly coarser levels qualify as underlays or budget downgrades.
    levels.dedup_by(|a, b| a.0 == b.0);
    let target = levels
        .iter()
        .rposition(|l| l.0 <= ratio * 1.15)
        .unwrap_or(0);
    let resident: BTreeSet<_> = have.iter().copied().collect();
    'target: for i in target..levels.len() {
        let (_, idx, level) = &levels[i];
        let mut tiles = vec![];
        let mut remaining = gpu_bytes;
        let mut fine_cells = 8;
        for (entry, role) in [
            (levels.get(i + 1), MeshLevel::Underlay),
            (levels.get(i), MeshLevel::Fine),
        ] {
            let Some((_, ifd, _)) = entry else { continue };
            let proj = projection(&cog.ifds[usize::from(*ifd)]);
            let Some((mut meshes, cells)) =
                level_meshes(&proj, *ifd, camera, &pieces, &footprints, role, remaining)?
            else {
                continue 'target;
            };
            remaining -= meshes.iter().map(TileMesh::gpu_bytes).sum::<u64>();
            if role == MeshLevel::Fine {
                fine_cells = cells;
            }
            tiles.append(&mut meshes);
        }
        // Preserve the fine plan and its GPU reservation. If the normal underlay
        // would need I/O, a complete resident overview can cover it immediately.
        let underlay_len = tiles.partition_point(|m| m.level == MeshLevel::Underlay);
        let resident_tile =
            |m: &TileMesh| resident.contains(&(m.tile.primary_ifd, m.tile.tx, m.tile.ty));
        if !resident.is_empty() && tiles[..underlay_len].iter().any(|m| !resident_tile(m)) {
            let underlay_budget = remaining
                + tiles[..underlay_len]
                    .iter()
                    .map(TileMesh::gpu_bytes)
                    .sum::<u64>();
            for (_, id, _) in levels.iter().skip(i + 2) {
                if resident
                    .range((*id, 0, 0)..=(*id, u32::MAX, u32::MAX))
                    .next()
                    .is_none()
                {
                    continue;
                }
                let proj = projection(&cog.ifds[usize::from(*id)]);
                if let Ok(Some((cached, _))) = level_meshes(
                    &proj,
                    *id,
                    camera,
                    &pieces,
                    &footprints,
                    MeshLevel::Underlay,
                    underlay_budget,
                ) && !cached.is_empty()
                    && cached.iter().all(resident_tile)
                {
                    tiles.splice(..underlay_len, cached);
                    break;
                }
            }
        }
        for (id, mesh) in tiles.iter_mut().enumerate() {
            mesh.tile.tile_id = id as u32;
        }
        let err = tiles.iter().map(|m| m.error).fold(0., f64::max);
        return Ok(NativeView {
            tiles,
            mesh_cells: fine_cells,
            max_err_micro_px: (err * 1e6).ceil() as u32,
            row_streaming: level.row_streaming,
            resolved_ifd: *idx,
            proj_points: points.get(),
        });
    }
    Err(PlanError::GpuBudget)
}

fn level_meshes(
    proj: &Projection,
    idx: u16,
    camera: Camera3857,
    pieces: &[Bounds],
    footprints: &[Footprint],
    role: MeshLevel,
    budget: u64,
) -> Result<Option<(Vec<TileMesh>, u32)>, PlanError> {
    let ifd = proj.ifd;
    let mut regions = Vec::with_capacity(pieces.len());
    for (i, &piece) in pieces.iter().enumerate() {
        let b = if idx == 0 {
            footprints[i].bounds
        } else {
            Footprint::new(proj, piece).bounds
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
    for cells in [8, 16, 32] {
        let mut tiles = vec![];
        let mut err = 0f64;
        let mut bytes = 0;
        for (ty, tx) in candidates.clone() {
            let x = tx * ifd.tile_width;
            let y = ty * ifd.tile_height;
            let tile = NativeTileSpec {
                tile_id: tiles.len() as u32,
                primary_ifd: idx,
                tx,
                ty,
                valid_rect: Rect::new(
                    x,
                    y,
                    x.saturating_add(ifd.tile_width).min(ifd.width),
                    y.saturating_add(ifd.tile_height).min(ifd.height),
                ),
            };
            if let Some(mut m) = mesh::build(proj, tile, cells, camera, pieces)? {
                m.level = role;
                bytes += m.gpu_bytes();
                if bytes > budget {
                    return Ok(None);
                }
                err = err.max(m.error);
                tiles.push(m);
            }
        }
        if err <= 0.25 {
            let [cx, cy] = mix(
                [camera.bounds[0], camera.bounds[1]],
                [camera.bounds[2], camera.bounds[3]],
                0.5,
            );
            let [rx, ry] = camera.resolution();
            let distance = |m: &TileMesh| {
                ((near(m.origin[0], cx, WORLD) - cx) / rx).hypot((m.origin[1] - cy) / ry)
            };
            tiles.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
            return Ok(Some((tiles, cells)));
        }
    }
    Err(PlanError::GeometryLimit)
}

impl NativeView {
    /// Little endian. Six u32 header words (last = total vertex count), 80-byte
    /// records, vec4 f32 vertices, tile-local u16 indices. Bounds are origin-relative.
    pub fn pack(&self) -> Vec<u8> {
        let mut out = vec![];
        let mut vert_start = 0;
        let mut idx_start = 0;
        for v in [
            self.tiles.len() as u32,
            self.mesh_cells,
            self.max_err_micro_px,
            self.row_streaming as u32,
            u32::from(self.resolved_ifd),
            self.tiles.iter().map(|m| m.vertices.len() as u32).sum(),
        ] {
            out.extend(v.to_le_bytes());
        }
        for m in &self.tiles {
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
            out.extend(m.cells.to_le_bytes());
            vert_start += m.vertices.len() as u32;
            idx_start += m.indices.len() as u32;
        }
        for m in &self.tiles {
            for v in m.vertices.iter().flatten() {
                out.extend(v.to_le_bytes());
            }
        }
        for m in &self.tiles {
            for v in &m.indices {
                out.extend(v.to_le_bytes());
            }
        }
        out
    }
}
