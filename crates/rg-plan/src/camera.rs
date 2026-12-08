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
    grid: &'a GeoGrid,
    refine_perimeter: bool,
    points: &'a Cell<u64>,
}
fn near(x: f64, reference: f64, period: f64) -> f64 {
    x + ((reference - x) / period).round() * period
}
pub(super) trait ViewProjection {
    fn grid(&self) -> &GeoGrid;
    fn forward(&self, p: Point) -> Option<Point>;
    fn inverse(&self, p: Point) -> Option<Point>;
    fn wrap_x(&self, x: f64, _reference: f64) -> f64 {
        x
    }
}

impl ViewProjection for Projection<'_> {
    fn grid(&self) -> &GeoGrid {
        self.grid
    }
    fn wrap_x(&self, x: f64, reference: f64) -> f64 {
        near(x, reference, WORLD)
    }
    fn forward(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (x, y) = self.grid.project_edge(p[0], p[1]);
        self.src
            .transform_point(&CrsModel::Epsg3857, x, y)
            .map(|(x, y)| [x, y])
    }
    fn inverse(&self, p: Point) -> Option<Point> {
        self.points.set(self.points.get() + 1);
        let (x, y) = CrsModel::Epsg3857.transform_point(self.src, p[0], p[1])?;
        let (x, y) = self.grid.unproject_in_crs(self.src, x, y);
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
        proj: &impl ViewProjection,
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
    fn new(proj: &impl ViewProjection, view: Bounds) -> Self {
        let mut f = Self {
            bounds: EMPTY,
            covered: vec![],
            uncertain: false,
        };
        let rect = [
            0.,
            0.,
            f64::from(proj.grid().width),
            f64::from(proj.grid().height),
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
                q[0] = proj.wrap_x(q[0], (view[0] + view[2]) * 0.5);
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
fn scale_at(proj: &impl ViewProjection, p: Point, res: Point) -> Option<f64> {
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

pub(super) fn target_scale(proj: &impl ViewProjection, view: Bounds) -> f64 {
    coverage_scale(proj, &[Footprint::new(proj, view)], [1., 1.])
}

fn coverage_scale(proj: &impl ViewProjection, footprints: &[Footprint], resolution: Point) -> f64 {
    let mut ratio = footprints
        .iter()
        .flat_map(|f| &f.covered)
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
    let pieces = camera.pieces()?;
    let primary = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let cog = sources
        .get(&primary)
        .ok_or(PlanError::MissingSource(primary))?;
    let src = CrsModel::from_geo_keys(&cog.geo_keys)?;
    let points = Cell::new(0);
    let grids = source_grids(sources, inputs)?;
    let cache = &grids[&primary];
    let projection = |idx: u16, refine_perimeter: bool| -> Result<Projection<'_>, PlanError> {
        let grid = cache.require(primary, idx)?;
        Ok(Projection {
            src: &src,
            ifd: &cog.ifds[usize::from(idx)],
            grid,
            refine_perimeter,
            points: &points,
        })
    };
    let proj = projection(0, false)?;
    let footprints: Vec<_> = pieces.iter().map(|&p| Footprint::new(&proj, p)).collect();
    let ratio = coverage_scale(&proj, &footprints, camera.resolution());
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
    for i in target..levels.len() {
        let (_, idx, level) = &levels[i];
        let build_level = |idx, role, paired, budget| {
            level_meshes(
                &projection(idx, paired)?,
                idx,
                camera,
                &pieces,
                &footprints,
                role,
                budget,
            )
        };
        let build_pair = |underlay| -> Result<_, PlanError> {
            let Some((fine, cells)) = build_level(*idx, MeshLevel::Fine, true, gpu_bytes)? else {
                return Ok(None);
            };
            let remaining = gpu_bytes - fine.iter().map(TileMesh::gpu_bytes).sum::<u64>();
            let Some((mut tiles, _)) = build_level(underlay, MeshLevel::Underlay, true, remaining)?
            else {
                return Ok(None);
            };
            if tiles.is_empty() {
                return Ok(None);
            }
            tiles.extend(fine);
            Ok(Some((tiles, cells)))
        };
        // Optional geometry must never displace a fine level that fits alone.
        let pair = match levels.get(i + 1) {
            Some(&(_, underlay, _)) => build_pair(underlay),
            None => Ok(None),
        };
        let (mut tiles, fine_cells) = match pair {
            Ok(Some(pair)) => pair,
            Ok(None) | Err(PlanError::GeometryLimit) => {
                let Some(fine) = build_level(*idx, MeshLevel::Fine, false, gpu_bytes)? else {
                    continue;
                };
                fine
            }
            Err(err) => return Err(err),
        };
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
                err = err.max(m.refinement_error);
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
    /// records, six f32s per vertex (absolute world high, pixel UV, absolute world low), tile-local u16 indices. Bounds are origin-relative.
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
            for &[x, y, u, v] in &m.vertices {
                let (hi_x, hi_y) = (x as f32, y as f32);
                for attr in [
                    hi_x,
                    hi_y,
                    u as f32,
                    v as f32,
                    (x - f64::from(hi_x)) as f32,
                    (y - f64::from(hi_y)) as f32,
                ] {
                    out.extend(attr.to_le_bytes());
                }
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
