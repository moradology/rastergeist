//! Conservative footprints in the coordinate system of the packed display mesh.
use super::{Camera3857, MeshLevel, NativeView, Point, TileMesh, camera};
use rg_core::Rect;
use std::collections::{BTreeMap, BTreeSet};

const GRID: usize = 128;

/// Screen-grid proofs pad by one camera pixel, which absorbs vertex snapping
/// (>= 4 subpixel bits in OpenGL ES 3.0) only while the host draws at least
/// this fraction of the planned camera size on each axis. Hosts must not
/// shrink the drawable further while a mosaic manifest is displayed.
pub const MOSAIC_MIN_DRAW_FRACTION: u32 = 8;

/// Planned pixels per drawn pixel at the draw floor, per axis.
const FLOOR_SCALE: f64 = MOSAIC_MIN_DRAW_FRACTION as f64;

/// Continuous texel reach `R_i = 0.5 + D_i` of the scalar footprint filter
/// along each UV axis of one triangle, at the draw floor. `uv` are the packed
/// texture coordinates and `xy` the two edge vectors from vertex 0 in planned
/// pixels. With `K = d(uv)/d(planned px)`, a drawn pixel's half-box reaches
/// `D_i = FLOOR_SCALE / 2 * (|K_ix| + |K_iy|)` texels and a bilinear tap half
/// a texel more. Returns `None` (reach unproved) when moving each vertex by one
/// 4-bit subpixel step at the floor (`FLOOR_SCALE / 16` planned pixels per
/// axis) can make the screen triangle singular.
pub(crate) fn gutter_reach(uv: [Point; 3], xy: [Point; 2]) -> Option<[f64; 2]> {
    let u = [1, 2].map(|j| [uv[j][0] - uv[0][0], uv[j][1] - uv[0][1]]);
    let [e1, e2] = xy;
    let det = e1[0] * e2[1] - e2[0] * e1[1];
    // Each edge component moves by at most two subpixel steps.
    let step = 2. * FLOOR_SCALE / 16.;
    let slack = step * (e1[0].abs() + e1[1].abs() + e2[0].abs() + e2[1].abs()) + 2. * step * step;
    if det.is_nan() || det.abs() <= slack {
        return None;
    }
    // K = U E^-1 with the edges as the columns of U and E.
    let inverse = [[e2[1], -e2[0]], [-e1[1], e1[0]]].map(|row| row.map(|v| v / det));
    let reach = std::array::from_fn(|i| {
        let k = [0, 1].map(|axis| u[0][i] * inverse[0][axis] + u[1][i] * inverse[1][axis]);
        0.5 + 0.5 * FLOOR_SCALE * (k[0].abs() + k[1].abs())
    });
    reach.iter().all(|r: &f64| r.is_finite()).then_some(reach)
}

/// Integer owner band `B_i = 1 + floor(R_i)` per axis (a closed enclosure of
/// the reach, counting an uncertain integer tie). Zero, meaning uncapped,
/// when the reach is unproved or the band spans the whole tile axis.
pub(crate) fn owner_band(reach: Option<[f64; 2]>, size: [u32; 2]) -> [u16; 2] {
    let Some(reach) = reach else { return [0; 2] };
    std::array::from_fn(|i| {
        let band = 1. + (reach[i] * (1. + 4. * f64::EPSILON)).floor();
        if band < f64::from(size[i]) && band <= f64::from(u16::MAX) {
            band as u16
        } else {
            0
        }
    })
}

/// The owners of tile `size` that may read the gutter holding the donor at
/// `consumer - donor = d`, in the consumer's texel coordinates. The scalar
/// sampler (gl_native.js `tap`) drops every gutter texel whose fragment's
/// owning texel lies outside its side's band, so no other owner reads it at
/// any drawable size. A diagonal donor needs both axes' bands.
fn consumer_strip(d: [i32; 2], size: [u32; 2], band: [u16; 2]) -> Rect {
    let [(x0, x1), (y0, y1)] = std::array::from_fn(|i| {
        let n = size[i];
        let b = match band[i] {
            0 => n,
            b => u32::from(b).min(n),
        };
        match d[i] {
            1 => (0, b),
            -1 => (n - b, n),
            _ => (0, n),
        }
    });
    Rect::new(x0, y0, x1, y1)
}

/// Bit x of row y denotes a closed viewport cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScreenMask(pub [u128; GRID]);

impl Default for ScreenMask {
    fn default() -> Self {
        Self([0; GRID])
    }
}

impl ScreenMask {
    pub const SIDE: usize = GRID;

    pub fn intersects(&self, other: &Self) -> bool {
        self.0.iter().zip(other.0.iter()).any(|(a, b)| a & b != 0)
    }

    pub fn subtract(&mut self, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(other.0.iter()) {
            *a &= !b;
        }
    }

    pub fn empty(&self) -> bool {
        self.0.iter().all(|&row| row == 0)
    }

    /// Iterate set bits only. Row-major order is stable across native and WASM.
    pub fn cells(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.0.iter().enumerate().flat_map(|(y, &bits)| {
            let mut bits = bits;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let x = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some((x, y))
            })
        })
    }

    fn span(&mut self, y: usize, left: f64, right: f64) {
        if right < 0. || left >= GRID as f64 {
            return;
        }
        let l = left.floor().max(0.) as usize;
        let r = right.floor().min((GRID - 1) as f64) as usize;
        self.0[y] |= (u128::MAX << l) & (u128::MAX >> (GRID - 1 - r));
    }

    /// Rasterize every cell touched by a convex polygon plus its rectangular
    /// filter support. Intersect edges with the entire row, never just its center.
    fn outer(&mut self, poly: &[Point], pad: Point) {
        let mut bottom = f64::INFINITY;
        let mut top = f64::NEG_INFINITY;
        for p in poly {
            bottom = bottom.min(p[1]);
            top = top.max(p[1]);
        }
        let first = (bottom - pad[1]).floor().max(0.) as usize;
        let end = ((top + pad[1]).floor() + 1.).clamp(0., GRID as f64) as usize;
        for y in first..end {
            let (lo, hi) = (y as f64 - pad[1], (y + 1) as f64 + pad[1]);
            let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
            for (a, b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
                if a[1] >= lo && a[1] <= hi {
                    left = left.min(a[0]);
                    right = right.max(a[0]);
                }
                for line in [lo, hi] {
                    if (a[1] < line && line < b[1]) || (b[1] < line && line < a[1]) {
                        let x = a[0] + (b[0] - a[0]) * ((line - a[1]) / (b[1] - a[1]));
                        left = left.min(x);
                        right = right.max(x);
                    }
                }
            }
            if left <= right {
                self.span(y, left - pad[0], right + pad[0]);
            }
        }
    }
}

struct Triangle {
    /// Shader inputs of each vertex: tile origin and both df64 offset words.
    /// Only bit-identical inputs give bit-identical gl_Position. Equal f64
    /// sums from different origins can round apart by a sub-pixel amount,
    /// and a pixel center in that crack is drawn by neither tile.
    words: [Word; 3],
    xy: [Point; 3],
    uv: [Point; 3],
    /// `[min u, min v, max u, max v]` of `uv`.
    uv_box: [f64; 4],
    // d(screen xy)/d(texture u,v), per axis.
    jac: [[f64; 2]; 2],
    pad: Point,
}

type Polygon = Vec<Point>;

/// Clip a viewport polygon to n·p <= c.
fn clip(poly: &Polygon, n: Point, c: f64) -> Polygon {
    let distance = |p: Point| n[0] * p[0] + n[1] * p[1] - c;
    let mut out = Vec::new();
    for (&a, &b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
        let (da, db) = (distance(a), distance(b));
        if da <= 0. {
            out.push(a);
        }
        if (da < 0. && db > 0.) || (da > 0. && db < 0.) {
            let t = da / (da - db);
            out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        }
    }
    out
}

impl Triangle {
    fn viewport_polygon(&self, margin: Point, shared: [bool; 3]) -> Polygon {
        let end = GRID as f64;
        let mut poly = vec![[0., 0.], [end, 0.], [end, end], [0., end]];
        // Facet normals of triangle + rectangle (Minkowski sum).
        let mut normals = vec![[1., 0.], [-1., 0.], [0., 1.], [0., -1.]];
        for i in 0..3 {
            let [a, b, c] = [i, (i + 1) % 3, (i + 2) % 3].map(|j| self.xy[j]);
            let mut n = [b[1] - a[1], a[0] - b[0]];
            if n[0] * (c[0] - a[0]) + n[1] * (c[1] - a[1]) > 0. {
                n = [-n[0], -n[1]];
            }
            if shared[i] {
                poly = clip(&poly, n, a[0] * n[0] + a[1] * n[1]);
            } else {
                normals.push(n);
            }
        }
        for n in normals {
            let c = self
                .xy
                .iter()
                .map(|p| p[0] * n[0] + p[1] * n[1])
                .fold(f64::NEG_INFINITY, f64::max);
            poly = clip(
                &poly,
                n,
                c + margin[0] * n[0].abs() + margin[1] * n[1].abs(),
            );
        }
        poly
    }
}

pub struct TileFootprint {
    triangles: Vec<Triangle>,
    /// Cells this tile's own fragments may touch.
    owners: ScreenMask,
    /// After the region phase, the cells whose framebuffer values depend on
    /// this tile: its owners and the gutter consumer strips of its neighbours.
    pub cells: ScreenMask,
    pub spec: super::NativeTileSpec,
    pub scene: usize,
    pub level: MeshLevel,
}

impl TileFootprint {
    /// Bound the affine image of a rectangle of invalid texels on each mesh
    /// triangle. Intersect its UV bounds first, then include filter support.
    pub fn invalid_cells(&self, rect: rg_core::Rect) -> ScreenMask {
        let mut bad = ScreenMask::default();
        for (quad, pad) in self.owner_quads(rect) {
            bad.outer(&quad, pad);
        }
        bad
    }

    /// Whether every fragment that may own a texel of `rect`, padded as in
    /// [`Self::invalid_cells`], lies inside the proof viewport. Tested before
    /// the grid clips anything away.
    fn owners_on_screen(&self, rect: rg_core::Rect) -> bool {
        self.owner_quads(rect).all(|(quad, pad)| {
            quad.iter()
                .all(|p| (0..2).all(|k| p[k] - pad[k] >= 0. && p[k] + pad[k] <= GRID as f64))
        })
    }

    /// The image of `rect` on each triangle whose UV bounds it meets, with
    /// that triangle's padding.
    fn owner_quads(&self, rect: rg_core::Rect) -> impl Iterator<Item = ([Point; 4], Point)> + '_ {
        self.triangles.iter().filter_map(move |tri| {
            let b = tri.uv_box;
            let lo = [f64::from(rect.x0).max(b[0]), f64::from(rect.y0).max(b[1])];
            let hi = [f64::from(rect.x1).min(b[2]), f64::from(rect.y1).min(b[3])];
            if lo[0] > hi[0] || lo[1] > hi[1] {
                return None;
            }
            let quad = [[lo[0], lo[1]], [hi[0], lo[1]], hi, [lo[0], hi[1]]].map(|p| {
                std::array::from_fn(|k| {
                    tri.xy[0][k]
                        + tri.jac[k][0] * (p[0] - tri.uv[0][0])
                        + tri.jac[k][1] * (p[1] - tri.uv[0][1])
                })
            });
            Some((quad, tri.pad))
        })
    }
}

type Word = ([u64; 2], [u32; 4]);
type Edge = (Word, Word);

fn vertex_word(origin: Point, v: super::super::MeshVertex) -> Word {
    let [a, b] = v.off_hi.map(f32::to_bits);
    let [c, d] = v.off_lo.map(f32::to_bits);
    (origin.map(f64::to_bits), [a, b, c, d])
}

fn edge_key(a: Word, b: Word) -> (Edge, i64) {
    if a < b { ((a, b), 1) } else { ((b, a), -1) }
}

#[derive(Default)]
struct Outline {
    // Oppositely oriented edges with bit-identical positions cancel exactly,
    // including tile seams. Values carry the screen endpoints in key order.
    edges: BTreeMap<Edge, (i64, [Point; 2])>,
    pad: Point,
}

impl Outline {
    fn add(&mut self, tri: &Triangle) {
        for i in 0..3 {
            let j = (i + 1) % 3;
            let (edge, sign) = edge_key(tri.words[i], tri.words[j]);
            let screen = if sign > 0 {
                [tri.xy[i], tri.xy[j]]
            } else {
                [tri.xy[j], tri.xy[i]]
            };
            let entry = self.edges.entry(edge).or_insert((0, screen));
            entry.0 += sign;
            if entry.0 == 0 {
                self.edges.remove(&edge);
            }
        }
        for k in 0..2 {
            self.pad[k] = self.pad[k].max(tri.pad[k]);
        }
    }

    fn interior(self) -> ScreenMask {
        let mut barriers = ScreenMask::default();
        let mut crossings = vec![[0i64; GRID + 1]; GRID];
        for (count, [a, b]) in self.edges.into_values() {
            barriers.outer(&[a, b], self.pad);
            for (y, row) in crossings.iter_mut().enumerate() {
                let mid = y as f64 + 0.5;
                if (a[1] > mid) != (b[1] > mid) {
                    let x = a[0] + (b[0] - a[0]) * ((mid - a[1]) / (b[1] - a[1]));
                    let first = (x - 0.5).ceil().clamp(0., GRID as f64) as usize;
                    row[first] += if b[1] > a[1] { count } else { -count };
                }
            }
        }
        // Away from every boundary, winding is constant throughout the cell.
        let mut inside = ScreenMask::default();
        for (y, row) in crossings.iter().enumerate() {
            let mut winding = 0;
            for (x, n) in row[..GRID].iter().enumerate() {
                winding += n;
                if winding != 0 {
                    inside.0[y] |= 1 << x;
                }
            }
        }
        inside.subtract(&barriers);
        inside
    }
}

#[derive(Clone)]
pub struct ExactRegion {
    pub band: Rect,
    pub candidates: Vec<usize>,
}

pub struct OverlapDag {
    pub tiles: Vec<TileFootprint>,
    pub interiors: BTreeMap<(usize, MeshLevel), ScreenMask>,
    pub successors: Vec<Vec<usize>>,
    pub predecessors: Vec<usize>,
    /// Each region needs one valid higher tile with a bit-identical packed mesh.
    /// Regions may have different witnesses where a higher scene has holes.
    pub exact: Vec<Vec<ExactRegion>>,
}

fn footprint(
    mesh: &TileMesh,
    camera: Camera3857,
    scene: usize,
    outline: &mut Outline,
) -> Option<TileFootprint> {
    let scale = [0, 1].map(|k| GRID as f64 / (camera.bounds[k + 2] - camera.bounds[k]));
    let screen_pixel = [camera.width, camera.height].map(|v| GRID as f64 / f64::from(v));
    let mut triangles = Vec::new();
    for indices in mesh.indices.chunks_exact(3) {
        let vs = [indices[0], indices[1], indices[2]].map(|i| mesh.vertices[usize::from(i)]);
        // The df64 Mercator position the vertex shader reconstructs.
        let words = vs.map(|v| vertex_word(mesh.origin, v));
        let xy = vs.map(|v| {
            let p = mesh.position(v);
            std::array::from_fn(|k| (p[k] - camera.bounds[k]) * scale[k])
        });
        let uv = vs.map(|v| v.px.map(f64::from));
        let [du, dv] = [0, 1].map(|k| uv[1][k] - uv[0][k]);
        let [eu, ev] = [0, 1].map(|k| uv[2][k] - uv[0][k]);
        let det = du * ev - eu * dv;
        if det == 0. {
            return None;
        }
        let jac: [[f64; 2]; 2] = std::array::from_fn(|k| {
            let (a, b) = (xy[1][k] - xy[0][k], xy[2][k] - xy[0][k]);
            [(a * ev - b * dv) / det, (b * du - a * eu) / det]
        });
        let pad = [0, 1].map(|k| screen_pixel[k] + jac[k][0].abs() + jac[k][1].abs() + 1e-8);
        if !pad.iter().all(|v| v.is_finite()) {
            return None;
        }
        let uv_box = std::array::from_fn(|i| {
            let axis = uv.iter().map(|p| p[i % 2]);
            if i < 2 {
                axis.fold(f64::INFINITY, f64::min)
            } else {
                axis.fold(f64::NEG_INFINITY, f64::max)
            }
        });
        let tri = Triangle {
            words,
            xy,
            uv,
            uv_box,
            jac,
            pad,
        };
        outline.add(&tri);
        triangles.push(tri);
    }
    Some(TileFootprint {
        triangles,
        spec: mesh.tile,
        owners: ScreenMask::default(),
        cells: ScreenMask::default(),
        scene,
        level: mesh.level,
    })
}

/// Congruent-mesh lookups for [`exact_regions_for`], built once per view.
struct RegionIndex {
    classes: Vec<usize>,
    matches: BTreeMap<(usize, MeshLevel, usize), usize>,
    positions: BTreeMap<(usize, u16, u32, u32), usize>,
    top: Option<usize>,
    /// Screen cells of each consumer strip, and whether they lie on screen,
    /// shared by the lower neighbours on the same side.
    strips: BTreeMap<(usize, [u32; 4]), (ScreenMask, bool)>,
}

fn region_index(view: &NativeView, tiles: &[TileFootprint]) -> RegionIndex {
    let mut classes = Vec::with_capacity(tiles.len());
    let mut by_mesh = BTreeMap::new();
    let mut matches = BTreeMap::new();
    let mut positions = BTreeMap::new();
    for (i, (mesh, tile)) in view.tiles.iter().zip(tiles.iter()).enumerate() {
        let key = (
            mesh.origin.map(f64::to_bits),
            mesh.vertices
                .iter()
                .map(|v| [v.off_hi, v.off_lo, v.px].map(|pair| pair.map(f32::to_bits)))
                .collect::<Vec<_>>(),
            mesh.indices.as_slice(),
            mesh.tile.valid_rect.width(),
            mesh.tile.valid_rect.height(),
        );
        let class = *by_mesh.entry(key).or_insert(i);
        classes.push(class);
        matches.insert((class, tile.level, tile.scene), i);
        positions.insert(
            (
                tile.scene,
                tile.spec.primary_ifd,
                tile.spec.tx,
                tile.spec.ty,
            ),
            i,
        );
    }
    RegionIndex {
        classes,
        matches,
        positions,
        top: tiles.iter().map(|t| t.scene).max(),
        strips: BTreeMap::new(),
    }
}

/// Expand target `l` to include the neighbouring fragments that may read its
/// texture gutter, then find the higher meshes that can certify each region.
/// Also returns whether the whole affected footprint lies inside the camera,
/// as the screen grid requires of each tile it certifies.
fn exact_regions_for(
    l: usize,
    view: &NativeView,
    tiles: &mut [TileFootprint],
    index: &mut RegionIndex,
) -> (Vec<ExactRegion>, bool) {
    let mut exact = vec![];
    let lower = &tiles[l];
    // Witnesses share the target's level (`MeshLevel::may_cover`): coarse
    // tiles certify only coarse tiles. The host reports coarse tiles it drops
    // from the manifest, and the frontier never counts those as witnesses.
    if Some(lower.scene) == index.top {
        return (exact, false);
    }
    let (scene, level, spec) = (lower.scene, lower.level, lower.spec);
    let whole = Rect::new(0, 0, spec.valid_rect.width(), spec.valid_rect.height());
    // A missing gutter changes the shader's renormalized bilinear sum,
    // including at diagonal corners. Invariant (gl_native.js `tap`): at every
    // drawable size, a neighbour fragment reads this tile through its gutter
    // only while its owning texel lies within the neighbour's `gutter_band`
    // of the shared edge (both bands at a corner). The affected fragments
    // therefore own texels of `consumer_strip`: the whole axis where the
    // band is zero. Gutters copy only adjacent interiors: eight neighbours.
    let mut on_screen = lower.owners_on_screen(whole);
    let mut regions = vec![(l, whole)];
    let mut needed = lower.cells.clone();
    for dy in -1..=1 {
        for dx in -1..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let (Some(x), Some(y)) = (
                spec.tx.checked_add_signed(dx),
                spec.ty.checked_add_signed(dy),
            ) else {
                continue;
            };
            let Some(&n) = index.positions.get(&(scene, spec.primary_ifd, x, y)) else {
                continue;
            };
            let r = tiles[n].spec.valid_rect;
            let strip =
                consumer_strip([dx, dy], [r.width(), r.height()], view.tiles[n].gutter_band);
            regions.push((n, strip));
            let (cells, visible) = index
                .strips
                .entry((n, [strip.x0, strip.y0, strip.x1, strip.y1]))
                .or_insert_with(|| {
                    let consumer = &tiles[n];
                    (
                        consumer.invalid_cells(strip),
                        consumer.owners_on_screen(strip),
                    )
                });
            // A neighbour may extend off screen, but not its affected strip:
            // a later pan at the same draw floor would expose it.
            on_screen &= *visible;
            for (row, mask) in needed.0.iter_mut().zip(cells.0) {
                *row |= mask;
            }
        }
    }
    for (n, rect) in regions {
        let class = index.classes[n];
        let candidates: Vec<_> = index
            .matches
            .range((class, level, scene + 1)..=(class, level, usize::MAX))
            .map(|(_, &u)| u)
            .collect();
        if candidates.is_empty() {
            exact.clear();
            break;
        }
        exact.push(ExactRegion {
            band: rect,
            candidates,
        });
    }
    tiles[l].cells = needed;
    (exact, on_screen)
}

/// Incremental builder for [`OverlapDag`], advancing a few tiles per poll so
/// high-scene-count mosaics never exceed a frame budget during planning.
pub struct OverlapDagBuilder {
    camera: Camera3857,
    scenes: Vec<usize>,
    margin: [f64; 2],
    phase: OverlapPhase,
    failed: bool,
    cursor: usize,
    outlines: BTreeMap<(usize, MeshLevel), Outline>,
    tiles: Vec<TileFootprint>,
    higher_edges: BTreeMap<(MeshLevel, [u64; 2], [[u32; 2]; 2], [[u32; 2]; 2]), usize>,
    interiors: BTreeMap<(usize, MeshLevel), ScreenMask>,
    exact: Vec<Vec<ExactRegion>>,
    footprint_on_screen: Vec<bool>,
    regions: Option<RegionIndex>,
    successors: Vec<Vec<usize>>,
    predecessors: Vec<usize>,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum OverlapPhase {
    Footprints,
    Cells,
    Regions,
    RegionTiles,
    Edges,
    Done,
}

impl OverlapDagBuilder {
    /// Start incremental DAG construction, or return `None` if no overlapping
    /// scene pair can exist in this view.
    pub fn new(view: &NativeView, scenes: &[usize], camera: Camera3857) -> Option<Self> {
        if !Self::applies(view, scenes, camera) {
            return None;
        }
        let n = view.tiles.len();
        Some(Self {
            camera,
            scenes: scenes.to_vec(),
            margin: [camera.width, camera.height].map(|v| GRID as f64 / f64::from(v)),
            phase: OverlapPhase::Footprints,
            failed: false,
            cursor: 0,
            outlines: BTreeMap::new(),
            tiles: Vec::with_capacity(n),
            higher_edges: BTreeMap::new(),
            interiors: BTreeMap::new(),
            exact: Vec::new(),
            footprint_on_screen: Vec::new(),
            regions: None,
            successors: Vec::new(),
            predecessors: Vec::new(),
        })
    }

    /// Whether [`Self::new`] would start a DAG: some overlapping scene pair can
    /// exist in this view. Cheap (one pass over tile bounds).
    pub fn applies(view: &NativeView, scenes: &[usize], camera: Camera3857) -> bool {
        if scenes.first() == scenes.last() {
            return false;
        }
        // A periodic copy requires its own coverage proof. Fall back to the
        // normal scheduler when the renderer can draw another world copy.
        let world = 2. * camera::CAP;
        if view.tiles.iter().any(|m| {
            let b = super::mesh_bounds(m);
            ((camera.bounds[0] - b[2]) / world).ceil() != 0.
                || ((camera.bounds[2] - b[0]) / world).floor() != 0.
        }) {
            return false;
        }
        // Disjoint scene envelopes need neither rasterization nor triangle pairs.
        let mut bounds = BTreeMap::new();
        for (mesh, &scene) in view.tiles.iter().zip(scenes) {
            let b = super::mesh_bounds(mesh);
            let envelope = bounds.entry(scene).or_insert(b);
            for axis in 0..2 {
                envelope[axis] = envelope[axis].min(b[axis]);
                envelope[axis + 2] = envelope[axis + 2].max(b[axis + 2]);
            }
        }
        bounds
            .iter()
            .any(|(&s, &a)| bounds.range(..s).any(|(_, &b)| super::touches(a, b)))
    }

    /// Advance one bounded batch of tiles. Returns `true` when finished.
    pub fn advance(&mut self, view: &NativeView) -> bool {
        let n = view.tiles.len();
        match self.phase {
            OverlapPhase::Footprints => {
                const BATCH: usize = 8;
                let end = (self.cursor + BATCH).min(n);
                for i in self.cursor..end {
                    let m = &view.tiles[i];
                    let scene = self.scenes[i];
                    let outline = self.outlines.entry((scene, m.level)).or_default();
                    let Some(fp) = footprint(m, self.camera, scene, outline) else {
                        self.failed = true;
                        self.phase = OverlapPhase::Done;
                        return true;
                    };
                    self.tiles.push(fp);
                }
                self.cursor = end;
                if self.cursor >= n {
                    self.phase = OverlapPhase::Cells;
                    self.cursor = n;
                }
                false
            }
            OverlapPhase::Cells => {
                const BATCH: usize = 6;
                let start = self.cursor.saturating_sub(BATCH);
                for idx in (start..self.cursor).rev() {
                    let mesh = &view.tiles[idx];
                    let tile = &mut self.tiles[idx];
                    let outline = &self.outlines[&(tile.scene, tile.level)];
                    let mut cells = ScreenMask::default();
                    for (tri, indices) in tile.triangles.iter().zip(mesh.indices.chunks_exact(3)) {
                        let shared = std::array::from_fn(|i| {
                            let j = (i + 1) % 3;
                            let (edge, sign) = edge_key(tri.words[i], tri.words[j]);
                            if outline.edges.get(&edge).map(|e| e.0) != Some(sign) {
                                return false;
                            }
                            let packed = |idx: u16| {
                                let v = mesh.vertices[usize::from(idx)];
                                [v.off_hi, v.off_lo].map(|pair| pair.map(f32::to_bits))
                            };
                            let key = (
                                tile.level,
                                mesh.origin.map(f64::to_bits),
                                packed(indices[i]),
                                packed(indices[j]),
                            );
                            let highest = self.higher_edges.entry(key).or_insert(tile.scene);
                            *highest > tile.scene
                        });
                        if shared.contains(&true) {
                            cells.outer(&tri.viewport_polygon(self.margin, shared), [0., 0.]);
                        } else {
                            cells.outer(&tri.xy, self.margin);
                        }
                    }
                    tile.owners = cells.clone();
                    tile.cells = cells;
                }
                self.cursor = start;
                if self.cursor == 0 {
                    self.phase = OverlapPhase::Regions;
                }
                false
            }
            OverlapPhase::Regions => {
                let outlines = std::mem::take(&mut self.outlines);
                self.interiors = outlines
                    .into_iter()
                    .map(|(k, o)| (k, o.interior()))
                    .collect();
                self.regions = Some(region_index(view, &self.tiles));
                self.exact = vec![vec![]; self.tiles.len()];
                self.footprint_on_screen = vec![true; self.tiles.len()];
                self.phase = OverlapPhase::RegionTiles;
                self.cursor = 0;
                false
            }
            OverlapPhase::RegionTiles => {
                // Certification rasterizes up to eight neighbour strips per
                // tile: bound the tiles per poll.
                const BATCH: usize = 4;
                let end = (self.cursor + BATCH).min(n);
                let index = self.regions.as_mut().expect("region index");
                for l in self.cursor..end {
                    (self.exact[l], self.footprint_on_screen[l]) =
                        exact_regions_for(l, view, &mut self.tiles, index);
                }
                self.cursor = end;
                if self.cursor >= n {
                    self.regions = None;
                    self.successors = vec![vec![]; self.tiles.len()];
                    self.predecessors = vec![0; self.tiles.len()];
                    self.phase = OverlapPhase::Edges;
                    self.cursor = self.tiles.len();
                }
                false
            }
            OverlapPhase::Edges => {
                const BATCH: usize = 1;
                let start = self.cursor.saturating_sub(BATCH);
                for l in (start..self.cursor).rev() {
                    if !self.exact[l].is_empty() {
                        let sources: BTreeSet<_> = self.exact[l]
                            .iter()
                            .flat_map(|region| region.candidates.iter().copied())
                            .collect();
                        self.predecessors[l] = sources.len();
                        for upper in sources {
                            self.successors[upper].push(l);
                        }
                        continue;
                    }
                    // The screen grid certifies a tile only while its whole
                    // footprint and its neighbours' consumer strips are on screen.
                    if !self.footprint_on_screen[l] {
                        continue;
                    }
                    let mut exposed = self.tiles[l].cells.clone();
                    if exposed.empty() {
                        continue;
                    }
                    let lower_scene = self.tiles[l].scene;
                    let lower_level = self.tiles[l].level;
                    for (&(s, level), inside) in &self.interiors {
                        if s > lower_scene && level.may_cover(lower_level) {
                            exposed.subtract(inside);
                        }
                    }
                    if !exposed.empty() {
                        continue;
                    }
                    // Any upper tile whose fragments meet a needed cell may be
                    // part of the cover, including one that covers only a
                    // neighbour's consumer strip and never the donor itself.
                    for u in (l + 1)..self.tiles.len() {
                        if self.tiles[u].scene > lower_scene
                            && self.tiles[u].level.may_cover(lower_level)
                            && self.tiles[u].owners.intersects(&self.tiles[l].cells)
                        {
                            self.successors[u].push(l);
                            self.predecessors[l] += 1;
                        }
                    }
                }
                self.cursor = start;
                if self.cursor == 0 {
                    self.phase = OverlapPhase::Done;
                    true
                } else {
                    false
                }
            }
            OverlapPhase::Done => true,
        }
    }

    pub fn finish(self) -> Option<OverlapDag> {
        if self.failed || !self.predecessors.iter().any(|&n| n > 0) {
            return None;
        }
        Some(OverlapDag {
            tiles: self.tiles,
            interiors: self.interiors,
            successors: self.successors,
            predecessors: self.predecessors,
            exact: self.exact,
        })
    }
}

impl OverlapDag {
    /// Whether any edge cancels a lower tile through the padded screen grid
    /// rather than exact witnesses. Such cancellations hold only while the
    /// host draws at least 1/[`MOSAIC_MIN_DRAW_FRACTION`] of the planned camera.
    pub fn needs_draw_floor(&self) -> bool {
        (0..self.tiles.len()).any(|t| self.screen_edge(t))
    }

    /// Whether tile `t` waits on a screen-grid (padded) coverage proof.
    pub fn screen_edge(&self, t: usize) -> bool {
        self.predecessors[t] > 0 && self.exact[t].is_empty()
    }

    pub fn build(view: &NativeView, scenes: &[usize], camera: Camera3857) -> Option<Self> {
        let mut builder = OverlapDagBuilder::new(view, scenes, camera)?;
        while !builder.advance(view) {}
        builder.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MeshVertex, NativeTileSpec};

    fn quad_at(tx: u32, id: u32, rect: [f32; 4]) -> TileMesh {
        quad_from(tx, id, [0.; 2], rect)
    }

    /// `rect` in world units; vertices are stored relative to `origin`.
    fn quad_from(tx: u32, id: u32, origin: Point, rect: [f32; 4]) -> TileMesh {
        quad(tx, 0, id, origin, rect)
    }

    /// A unit-scale tile (one texel per world unit) with a gutter owner band.
    fn banded(tx: u32, ty: u32, id: u32, rect: [f32; 4], band: [u16; 2]) -> TileMesh {
        let mut m = quad(tx, ty, id, [0.; 2], rect);
        m.gutter_band = band;
        m
    }

    fn quad(tx: u32, ty: u32, id: u32, origin: Point, [x, y, r, t]: [f32; 4]) -> TileMesh {
        let (w, h) = (r - x, t - y);
        let [ox, oy] = origin.map(|v| v as f32);
        let [x, y, r, t] = [x - ox, y - oy, r - ox, t - oy];
        let vertex = |p: [f32; 2], px: [f32; 2]| MeshVertex {
            off_hi: p,
            off_lo: [0.; 2],
            px,
        };
        TileMesh::from_parts(
            NativeTileSpec {
                tile_id: id,
                primary_ifd: 0,
                tx,
                ty,
                valid_rect: Rect::new(0, 0, w as u32, h as u32),
            },
            MeshLevel::Fine,
            origin,
            vec![
                vertex([x, y], [0., 0.]),
                vertex([r, y], [w, 0.]),
                vertex([r, t], [w, h]),
                vertex([x, t], [0., h]),
            ],
            vec![0, 1, 2, 0, 2, 3],
        )
    }

    fn view(tiles: Vec<TileMesh>) -> NativeView {
        NativeView {
            tiles,
            mesh_cells: 1,
            max_err_micro_px: 0,
            row_streaming: true,
            resolved_ifd: 0,
            proj_points: 0,
        }
    }

    const CAMERA: Camera3857 = Camera3857 {
        bounds: [0., 0., 100., 100.],
        width: 100,
        height: 100,
    };

    #[test]
    fn minified_gutter_consumer_is_part_of_donor_coverage() {
        let camera = Camera3857 {
            bounds: [0., 0., 128., 128.],
            width: 128,
            height: 128,
        };
        // One texel per submitted pixel. At 1/4 horizontal scale the first fragment
        // owns column 2 and a -1.75 tap reads the left gutter (q = -0.25).
        // At 1/32 horizontal scale the fragment at x=48 owns column 12.
        // The second of 16 horizontal taps has offset -13: q = -1.5,
        // which the shader accepts and clamps to the gutter texel.
        let view = view(vec![
            quad_at(0, 0, [4., 32., 36., 64.]),
            quad_at(1, 1, [36., 32., 68., 64.]),
            quad_at(2, 2, [-4., 24., 44., 72.]),
        ]);
        let mut dag = OverlapDagBuilder::new(&view, &[0, 0, 1], camera).unwrap();
        while !dag.advance(&view) {}
        // Non-congruent upper mesh: the screen-mask proof must include the
        // neighbouring owners even where the upper mesh ends.
        assert!(dag.exact[0].is_empty());
        assert!(dag.tiles[0].cells.cells().any(|cell| cell == (38, 34)));
        assert!(dag.tiles[0].cells.cells().any(|cell| cell == (48, 48)));
        assert_eq!(dag.predecessors[0], 0);
    }

    // An uncapped neighbour (gutter band zero: reach unproved, or a host
    // without the sampler's band contract) may read the gutter from any owner,
    // e.g. column 5 at a 1/16 drawable has taps 8 texels to its left. Only the
    // whole neighbour certifies it.
    #[test]
    fn the_screen_grid_certifies_an_uncapped_tile_only_with_its_whole_neighbours() {
        let lower = |tx, x| quad_at(tx, 0, [x, 20., x + 20., 40.]);
        let partial = view(vec![
            lower(0, 20.),
            lower(1, 40.),
            quad_at(0, 0, [10., 10., 50., 50.]),
        ]);
        assert!(OverlapDag::build(&partial, &[0, 0, 1], CAMERA).is_none());
        let whole = view(vec![
            lower(0, 20.),
            lower(1, 40.),
            quad_at(0, 0, [10., 10., 70., 50.]),
        ]);
        let dag = OverlapDag::build(&whole, &[0, 0, 1], CAMERA).unwrap();
        assert!(dag.predecessors[0] > 0 && dag.predecessors[1] > 0);
    }

    #[test]
    fn coarse_tiles_certify_only_coarse_tiles() {
        let (coarse, fine) = (MeshLevel::Underlay, MeshLevel::Fine);
        let levelled = |lower, upper, upper_rect| {
            let mut tiles = vec![
                quad_at(0, 0, [20., 20., 40., 40.]),
                quad_at(0, 1, upper_rect),
            ];
            tiles[0].level = lower;
            tiles[1].level = upper;
            view(tiles)
        };
        let larger = [10., 10., 50., 50.];
        // A larger coarse upper covers a coarse lower through the padded
        // screen grid only: that edge needs the draw floor.
        let dag = OverlapDag::build(&levelled(coarse, coarse, larger), &[0, 1], CAMERA).unwrap();
        assert!(dag.screen_edge(0) && dag.successors[1] == [0]);
        assert!(dag.needs_draw_floor());
        // A congruent coarse upper is an exact witness, valid at any size.
        let same = [20., 20., 40., 40.];
        let dag = OverlapDag::build(&levelled(coarse, coarse, same), &[0, 1], CAMERA).unwrap();
        assert!(!dag.exact[0].is_empty() && dag.predecessors[0] > 0);
        assert_eq!(dag.exact[0][0].candidates, [1]);
        assert!(!dag.needs_draw_floor());
        // Never across levels: coarse fill never waits on fine data, and
        // settled frames draw no coarse tile over a fine one.
        for (lower, upper) in [(coarse, fine), (fine, coarse)] {
            for rect in [larger, same] {
                assert!(
                    OverlapDag::build(&levelled(lower, upper, rect), &[0, 1], CAMERA).is_none()
                );
            }
        }
        assert!(OverlapDag::build(&levelled(fine, fine, larger), &[0, 1], CAMERA).is_some());
    }

    #[test]
    fn only_screen_grid_edges_need_the_draw_floor() {
        // Bit-identical meshes: an exact witness, valid at any drawable size.
        let same = view(vec![
            quad_at(0, 0, [20., 20., 40., 40.]),
            quad_at(0, 1, [20., 20., 40., 40.]),
        ]);
        let dag = OverlapDag::build(&same, &[0, 1], CAMERA).unwrap();
        assert!(!dag.exact[0].is_empty() && dag.predecessors[0] > 0);
        assert!(!dag.needs_draw_floor());
        // A larger upper mesh covers the lower tile only through the grid
        // padded by one planned camera pixel.
        let padded = view(vec![
            quad_at(0, 0, [20., 20., 40., 40.]),
            quad_at(0, 0, [10., 10., 50., 50.]),
        ]);
        let dag = OverlapDag::build(&padded, &[0, 1], CAMERA).unwrap();
        assert!(dag.exact[0].is_empty() && dag.predecessors[0] > 0);
        assert!(dag.needs_draw_floor());
        // Disjoint scenes need no DAG at all.
        let disjoint = view(vec![
            quad_at(0, 0, [10., 10., 30., 30.]),
            quad_at(0, 0, [60., 60., 80., 80.]),
        ]);
        assert!(!OverlapDagBuilder::applies(&disjoint, &[0, 1], CAMERA));
        assert!(OverlapDag::build(&disjoint, &[0, 1], CAMERA).is_none());
    }

    // Equal f64 vertex sums from different tile origins can round to different
    // gl_Position bits. Such a seam must stay a barrier in the upper outline.
    #[test]
    fn a_seam_between_tiles_with_different_origins_is_a_barrier() {
        let split = |origin| {
            view(vec![
                quad_at(0, 0, [40., 20., 60., 40.]),
                quad_at(0, 1, [10., 10., 50., 50.]),
                quad_from(1, 2, origin, [50., 10., 90., 50.]),
            ])
        };
        assert!(OverlapDag::build(&split([50., 0.]), &[0, 1, 1], CAMERA).is_none());
        let dag = OverlapDag::build(&split([0., 0.]), &[0, 1, 1], CAMERA).unwrap();
        assert!(dag.predecessors[0] > 0);
    }

    #[test]
    fn owner_band_is_five_texels_at_unit_scale_and_widens_or_uncaps_off_axis() {
        let uv = [[0., 0.], [8., 0.], [0., 8.]];
        let size = [256, 256];
        // One texel per planned pixel: R = 0.5 + 8/2 = 4.5, so five owners.
        let unit = gutter_reach(uv, [[8., 0.], [0., 8.]]);
        assert_eq!(unit, Some([4.5, 4.5]));
        assert_eq!(owner_band(unit, size), [5, 5]);
        // Two texels per planned pixel along u.
        let minified = gutter_reach(uv, [[4., 0.], [0., 8.]]);
        assert_eq!(owner_band(minified, size), [9, 5]);
        // A 45 degree rotation: the box reaches sqrt(2) further per axis.
        let (c, s) = (8. * 0.5f64.sqrt(), 8. * 0.5f64.sqrt());
        let rotated = gutter_reach(uv, [[c, s], [-s, c]]).unwrap();
        assert!((rotated[0] - (0.5 + 4. * 2f64.sqrt())).abs() < 1e-12);
        assert_eq!(owner_band(Some(rotated), size), [7, 7]);
        // One subpixel step at the floor can collapse a sliver: reach unproved,
        // so both axes stay uncapped (whole-neighbour fallback).
        assert_eq!(gutter_reach(uv, [[8., 0.], [8., 0.5]]), None);
        assert_eq!(gutter_reach(uv, [[0., 0.], [0., 8.]]), None);
        assert_eq!(owner_band(None, size), [0, 0]);
        // A band spanning the whole axis is no cap.
        assert_eq!(owner_band(Some([4.5, 40.]), [256, 16]), [5, 0]);
    }

    #[test]
    fn consumer_strips_follow_the_gutter_side_and_intersect_at_diagonals() {
        let (size, band) = ([20, 30], [5, 5]);
        assert_eq!(consumer_strip([1, 0], size, band), Rect::new(0, 0, 5, 30));
        assert_eq!(
            consumer_strip([-1, 0], size, band),
            Rect::new(15, 0, 20, 30)
        );
        assert_eq!(consumer_strip([0, 1], size, band), Rect::new(0, 0, 20, 5));
        assert_eq!(consumer_strip([1, -1], size, band), Rect::new(0, 25, 5, 30));
        assert_eq!(consumer_strip([-1, 1], size, band), Rect::new(15, 0, 20, 5));
        // An uncapped axis certifies the whole neighbour along it.
        assert_eq!(consumer_strip([1, 1], size, [0, 5]), Rect::new(0, 0, 20, 5));
        assert_eq!(
            consumer_strip([1, 0], size, [0, 0]),
            Rect::new(0, 0, 20, 30)
        );
    }

    // Exact witnesses need valid texels only in each neighbour's consumer
    // band: a nodata hole in a unit-scale neighbour's fifth column still
    // blocks the witness, one in its sixth does not.
    #[test]
    fn exact_regions_cover_only_the_neighbours_consumer_bands() {
        let tiles = |band| {
            let lower = [
                banded(0, 0, 0, [20., 20., 40., 40.], band),
                banded(1, 0, 1, [40., 20., 60., 40.], band),
                banded(1, 1, 2, [40., 0., 60., 20.], band),
            ];
            let upper = [3, 4, 5].map(|id| {
                let mut m = banded(0, 0, id, [0.; 4], band);
                let src = &lower[id as usize - 3];
                m.tile = NativeTileSpec {
                    tile_id: id,
                    ..src.tile
                };
                m.vertices = src.vertices.clone();
                m.bounds = src.bounds;
                m
            });
            view(lower.into_iter().chain(upper).collect())
        };
        let dag = OverlapDag::build(&tiles([5, 5]), &[0, 0, 0, 1, 1, 1], CAMERA).unwrap();
        let bands: Vec<_> = dag.exact[0].iter().map(|r| r.band).collect();
        // The lower tile itself, then the east and diagonal (south-east) neighbours.
        assert_eq!(
            bands,
            [
                Rect::new(0, 0, 20, 20),
                Rect::new(0, 0, 5, 20),
                Rect::new(0, 0, 5, 5)
            ]
        );
        assert_eq!(dag.exact[0][1].candidates, [4]);
        let east = dag.exact[0][1].band;
        assert!(Rect::new(4, 7, 5, 8).intersect(east).is_some());
        assert!(Rect::new(5, 7, 6, 8).intersect(east).is_none());
        // Nearly singular consumers (band zero) stay uncapped: whole neighbours.
        let dag = OverlapDag::build(&tiles([0, 0]), &[0, 0, 0, 1, 1, 1], CAMERA).unwrap();
        let bands: Vec<_> = dag.exact[0].iter().map(|r| r.band).collect();
        assert_eq!(bands, [Rect::new(0, 0, 20, 20); 3]);
    }

    // The screen grid needs only the five-column strip of the neighbour
    // covered, where the whole-neighbour rule needed all of it.
    #[test]
    fn the_screen_grid_certifies_a_tile_with_its_neighbours_consumer_strips() {
        let build = |band| {
            let view = view(vec![
                banded(0, 0, 0, [20., 20., 40., 40.], band),
                banded(1, 0, 1, [40., 20., 60., 40.], band),
                quad_at(0, 2, [10., 10., 52., 50.]),
            ]);
            OverlapDag::build(&view, &[0, 0, 1], CAMERA)
        };
        let dag = build([5, 5]).unwrap();
        assert!(dag.exact[0].is_empty() && dag.predecessors[0] > 0);
        // The east neighbour is not covered outside its strip.
        assert_eq!(dag.predecessors[1], 0);
        assert!(dag.needs_draw_floor());
        assert!(build([0, 0]).is_none());
    }

    // A neighbour may extend off screen when its affected strip does not.
    // Once the strip crosses the proof viewport a later pan could expose
    // it at the same draw floor, so the screen certificate fails.
    #[test]
    fn an_affected_strip_crossing_the_viewport_fails_the_screen_certificate() {
        let build = |x: f32, band| {
            let view = view(vec![
                banded(0, 0, 0, [x, 20., x + 20., 40.], band),
                banded(1, 0, 1, [x + 20., 20., x + 40., 40.], band),
                quad_at(0, 2, [50., 10., 140., 50.]),
            ]);
            OverlapDag::build(&view, &[0, 0, 1], CAMERA)
        };
        let dag = build(70., [5, 5]).unwrap();
        assert!(dag.exact[0].is_empty() && dag.predecessors[0] > 0);
        // The same neighbour, uncapped, extends past the viewport.
        assert!(build(70., [0, 0]).is_none());
        // The strip [95, 100] plus its padding crosses x = 100.
        assert!(build(75., [5, 5]).is_none());
    }

    // The only upper tile over the neighbour strip never meets the donor's
    // own footprint. It is still a predecessor: until it is drawn, the
    // strip's gutter consumers are exposed.
    #[test]
    fn an_upper_tile_covering_only_a_neighbour_strip_is_a_dag_edge() {
        let view = view(vec![
            banded(0, 0, 0, [20., 20., 40., 40.], [5, 5]),
            banded(1, 0, 1, [40., 20., 60., 40.], [5, 5]),
            quad_at(0, 2, [10., 10., 43., 50.]),
            quad_at(1, 3, [43., 10., 70., 50.]),
        ]);
        let dag = OverlapDag::build(&view, &[0, 0, 1, 1], CAMERA).unwrap();
        assert!(dag.exact[0].is_empty());
        let mut builder = OverlapDagBuilder::new(&view, &[0, 0, 1, 1], CAMERA).unwrap();
        while !builder.advance(&view) {}
        assert!(!builder.tiles[3].owners.intersects(&builder.tiles[0].owners));
        assert!(builder.tiles[3].owners.intersects(&builder.tiles[0].cells));
        assert!(dag.successors[2].contains(&0) && dag.successors[3].contains(&0));
        assert_eq!(dag.predecessors[0], 2);
    }
}
