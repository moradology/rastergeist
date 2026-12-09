//! Conservative footprints in the coordinate system of the packed display mesh.
use super::{Camera3857, MeshLevel, NativeView, Point, TileMesh};
use rg_core::Rect;
use rg_core::mercator::{WORLD, extend, touches};
use std::collections::{BTreeMap, BTreeSet};

const GRID: usize = 128;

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
    /// Reconstructed df64 Mercator positions. Seams are matched on these, as
    /// in the static fine coverage: screen coordinates may round distinct
    /// positions together.
    pos: [Point; 3],
    xy: [Point; 3],
    uv: [Point; 3],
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

fn polygons_overlap(a: &Polygon, b: &Polygon) -> bool {
    let separated = |p: &Polygon, q: &Polygon| {
        // clip() preserves the counterclockwise orientation of the viewport.
        p.iter().zip(p.iter().cycle().skip(1)).any(|(u, v)| {
            q.iter()
                .all(|w| (v[0] - u[0]) * (w[1] - u[1]) < (v[1] - u[1]) * (w[0] - u[0]))
        })
    };
    !separated(a, b) && !separated(b, a)
}

pub struct TileFootprint {
    triangles: Vec<Triangle>,
    /// Owner texel columns/rows next to each edge whose filter taps can read
    /// the gutter copied from the neighbouring texture.
    pub gutter_reach: [u32; 2],
    /// Cells rasterized from this tile's own triangles.
    raster_cells: ScreenMask,
    /// `raster_cells` plus the gutter samples of neighbours, which a higher
    /// scene must also cover. Empty until the exact regions are planned.
    pub needed_cells: ScreenMask,
    pub spec: super::NativeTileSpec,
    pub scene: usize,
    pub level: MeshLevel,
}

impl TileFootprint {
    /// Bound the affine image of a rectangle of invalid texels on each mesh
    /// triangle. Intersect its UV bounds first, then include filter support.
    pub fn invalid_cells(&self, rect: rg_core::Rect) -> ScreenMask {
        let mut bad = ScreenMask::default();
        for tri in &self.triangles {
            let mut lo = [f64::from(rect.x0), f64::from(rect.y0)];
            let mut hi = [f64::from(rect.x1), f64::from(rect.y1)];
            for axis in 0..2 {
                lo[axis] =
                    lo[axis].max(tri.uv.iter().map(|v| v[axis]).fold(f64::INFINITY, f64::min));
                hi[axis] = hi[axis].min(
                    tri.uv
                        .iter()
                        .map(|v| v[axis])
                        .fold(f64::NEG_INFINITY, f64::max),
                );
            }
            if lo[0] > hi[0] || lo[1] > hi[1] {
                continue;
            }
            let quad = [[lo[0], lo[1]], [hi[0], lo[1]], hi, [lo[0], hi[1]]].map(|p| {
                std::array::from_fn(|k| {
                    tri.xy[0][k]
                        + tri.jac[k][0] * (p[0] - tri.uv[0][0])
                        + tri.jac[k][1] * (p[1] - tri.uv[0][1])
                })
            });
            bad.outer(&quad, tri.pad);
        }
        bad
    }
}

type Edge = ([u64; 2], [u64; 2]);

fn edge_key(a: Point, b: Point) -> (Edge, i64) {
    let (a, b) = (a.map(f64::to_bits), b.map(f64::to_bits));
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
            let (edge, sign) = edge_key(tri.pos[i], tri.pos[j]);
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

/// Which tiles of a view can hide which. Immutable once built: each query
/// tracks its own progress, so any number of them can share one graph.
pub struct OverlapDag {
    tiles: Vec<TileFootprint>,
    interiors: BTreeMap<(usize, MeshLevel), ScreenMask>,
    successors: Vec<Vec<usize>>,
    in_degrees: Vec<u32>,
    exact: Vec<Vec<ExactRegion>>,
}

impl OverlapDag {
    pub fn build(view: &NativeView, scenes: &[usize], camera: Camera3857) -> Option<Self> {
        let mut builder = OverlapDagBuilder::new(view, scenes, camera)?;
        while !builder.advance(view) {}
        builder.finish()
    }

    /// Footprints, indexed by tile.
    pub fn tiles(&self) -> &[TileFootprint] {
        &self.tiles
    }

    /// Lower tiles that wait on tile `t`.
    pub fn successors(&self, t: usize) -> &[usize] {
        &self.successors[t]
    }

    /// Number of higher tiles that tile `t` waits on.
    pub fn in_degree(&self, t: usize) -> u32 {
        self.in_degrees[t]
    }

    /// Each region needs one valid higher tile with a bit-identical packed mesh.
    /// Regions may have different witnesses where a higher scene has holes.
    pub fn exact(&self, t: usize) -> &[ExactRegion] {
        &self.exact[t]
    }

    /// Cells certainly inside the outline of one scene's tiles at one level.
    pub fn interior(&self, scene: usize, level: MeshLevel) -> Option<&ScreenMask> {
        self.interiors.get(&(scene, level))
    }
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
        let pos = vs.map(|v| mesh.position(v));
        let xy = pos.map(|p| std::array::from_fn(|k| (p[k] - camera.bounds[k]) * scale[k]));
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
        let tri = Triangle {
            pos,
            xy,
            uv,
            jac,
            pad,
        };
        outline.add(&tri);
        triangles.push(tri);
    }
    // gl_native.js keeps every tap inside the screen-pixel box around the
    // fragment: a texel offset of at most r = (|dFdx| + |dFdy|) / 2 per axis.
    // A tap at q = v_px + offset - 0.5 below 0 reads the gutter, so owners in
    // [0, 0.5 + r) can. Double r for a quality governor rendering at down to
    // half the camera resolution.
    let size = [mesh.tile.valid_rect.width(), mesh.tile.valid_rect.height()];
    let mut gutter_reach = [1u32; 2];
    for tri in &triangles {
        let det = tri.jac[0][0] * tri.jac[1][1] - tri.jac[0][1] * tri.jac[1][0];
        // d(texel)/d(screen pixel), columns per screen axis.
        let inv = [
            [tri.jac[1][1] / det, -tri.jac[0][1] / det],
            [-tri.jac[1][0] / det, tri.jac[0][0] / det],
        ];
        for k in 0..2 {
            let r = 0.5 * (inv[k][0].abs() * screen_pixel[0] + inv[k][1].abs() * screen_pixel[1]);
            let band = (0.5 + 2. * r).ceil();
            let band = if band.is_finite() {
                band.min(f64::from(size[k])) as u32
            } else {
                size[k]
            };
            gutter_reach[k] = gutter_reach[k].max(band);
        }
    }
    Some(TileFootprint {
        triangles,
        gutter_reach,
        spec: mesh.tile,
        raster_cells: ScreenMask::default(),
        needed_cells: ScreenMask::default(),
        scene,
        level: mesh.level,
    })
}

/// Expand each target to include any neighbouring samples that use its
/// texture gutter, then find the higher meshes that can certify each region.
fn exact_regions(view: &NativeView, tiles: &mut [TileFootprint]) -> Vec<Vec<ExactRegion>> {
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
    let mut exact = vec![vec![]; tiles.len()];
    let top = tiles.iter().map(|t| t.scene).max();
    for tile in tiles.iter_mut() {
        tile.needed_cells = tile.raster_cells.clone();
    }
    for l in 0..tiles.len() {
        let lower = &tiles[l];
        if Some(lower.scene) == top {
            continue;
        }
        let spec = lower.spec;
        // A missing gutter changes the shader's renormalized bilinear sum,
        // including at diagonal corners. Its consumers lie inside the
        // neighbour, so certify the band on that side of the seam whose
        // owner texels can sample the gutter.
        let mut regions = vec![(
            l,
            Rect::new(0, 0, spec.valid_rect.width(), spec.valid_rect.height()),
        )];
        let mut needed = lower.raster_cells.clone();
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
                let Some(&n) = positions.get(&(lower.scene, spec.primary_ifd, x, y)) else {
                    continue;
                };
                let neighbour = &tiles[n];
                // Under minification the taps reach past the first texel.
                let band = |size: u32, reach: u32, delta| match delta {
                    -1 => (size.saturating_sub(reach), size),
                    1 => (0, reach.min(size)),
                    _ => (0, size),
                };
                let [rx, ry] = neighbour.gutter_reach;
                let (x0, x1) = band(neighbour.spec.valid_rect.width(), rx, dx);
                let (y0, y1) = band(neighbour.spec.valid_rect.height(), ry, dy);
                let gutter = neighbour.invalid_cells(Rect::new(x0, y0, x1, y1));
                if !gutter.empty() {
                    // The host may draw below half the camera resolution
                    // (framebuffer budget), where taps reach farther still.
                    // A congruent witness must therefore cover the whole
                    // neighbour.
                    let r = neighbour.spec.valid_rect;
                    regions.push((n, Rect::new(0, 0, r.width(), r.height())));
                    for (row, mask) in needed.0.iter_mut().zip(gutter.0) {
                        *row |= mask;
                    }
                }
            }
        }
        for (n, rect) in regions {
            let candidates: Vec<_> = matches
                .range(
                    (classes[n], lower.level, lower.scene + 1)
                        ..=(classes[n], lower.level, usize::MAX),
                )
                .map(|(_, &u)| u)
                .collect();
            if candidates.is_empty() {
                exact[l].clear();
                break;
            }
            exact[l].push(ExactRegion {
                band: rect,
                candidates,
            });
        }
        tiles[l].needed_cells = needed;
    }
    exact
}

type EdgeKey = (MeshLevel, [u64; 2], [[u32; 2]; 2], [[u32; 2]; 2]);
type Outlines = BTreeMap<(usize, MeshLevel), Outline>;
/// A tile's expanded triangles with their bounding boxes.
type BoundedPolygons = Vec<(Polygon, [f64; 4])>;

/// Incremental builder for [`OverlapDag`], advancing a few tiles per poll so
/// high-scene-count mosaics never exceed a frame budget during planning.
pub struct OverlapDagBuilder {
    camera: Camera3857,
    scenes: Vec<usize>,
    margin: [f64; 2],
    phase: OverlapPhase,
}

enum OverlapPhase {
    /// Project the tiles from `next` on and accumulate scene outlines.
    Footprints {
        outlines: Outlines,
        tiles: Vec<TileFootprint>,
        next: usize,
    },
    /// Rasterize the first `remaining` tiles, from the top down. One further
    /// step then plans the interiors and exact regions.
    Cells {
        outlines: Outlines,
        tiles: Vec<TileFootprint>,
        higher_edges: BTreeMap<EdgeKey, usize>,
        remaining: usize,
    },
    /// Link the first `remaining` tiles to the higher tiles they wait on.
    Edges {
        partial: PartialDag,
        remaining: usize,
    },
    /// `None` if a footprint was degenerate or no tile waits on another.
    Done(Option<OverlapDag>),
}

/// A graph whose edges are still being added.
struct PartialDag {
    dag: OverlapDag,
    /// Computed on first use.
    polygons: Vec<Option<BoundedPolygons>>,
}

impl OverlapDagBuilder {
    /// Start incremental DAG construction, or return `None` if no overlapping
    /// scene pair can exist in this view.
    pub fn new(view: &NativeView, scenes: &[usize], camera: Camera3857) -> Option<Self> {
        if scenes.first() == scenes.last() {
            return None;
        }
        // A periodic copy requires its own coverage proof. Fall back to the
        // normal scheduler when the renderer can draw another world copy.
        if view.tiles.iter().any(|m| {
            let b = super::mesh_bounds(m);
            ((camera.bounds[0] - b[2]) / WORLD).ceil() != 0.
                || ((camera.bounds[2] - b[0]) / WORLD).floor() != 0.
        }) {
            return None;
        }
        // Disjoint scene envelopes need neither rasterization nor triangle pairs.
        let mut bounds = BTreeMap::new();
        for (mesh, &scene) in view.tiles.iter().zip(scenes) {
            let b = super::mesh_bounds(mesh);
            let envelope = bounds.entry(scene).or_insert(b);
            extend(envelope, [b[0], b[1]]);
            extend(envelope, [b[2], b[3]]);
        }
        if !bounds
            .iter()
            .any(|(&s, &a)| bounds.range(..s).any(|(_, &b)| touches(a, b)))
        {
            return None;
        }
        Some(Self {
            camera,
            scenes: scenes.to_vec(),
            margin: [camera.width, camera.height].map(|v| GRID as f64 / f64::from(v)),
            phase: OverlapPhase::Footprints {
                outlines: BTreeMap::new(),
                tiles: Vec::with_capacity(view.tiles.len()),
                next: 0,
            },
        })
    }

    /// Advance one bounded batch of tiles. Returns `true` when finished.
    pub fn advance(&mut self, view: &NativeView) -> bool {
        let phase = std::mem::replace(&mut self.phase, OverlapPhase::Done(None));
        self.phase = match phase {
            OverlapPhase::Footprints {
                outlines,
                tiles,
                next,
            } => self.footprints(view, outlines, tiles, next),
            OverlapPhase::Cells {
                outlines,
                tiles,
                remaining: 0,
                ..
            } => regions(view, outlines, tiles),
            OverlapPhase::Cells {
                outlines,
                tiles,
                higher_edges,
                remaining,
            } => self.cells(view, outlines, tiles, higher_edges, remaining),
            OverlapPhase::Edges { partial, remaining } => self.edges(view, partial, remaining),
            done @ OverlapPhase::Done(_) => done,
        };
        matches!(self.phase, OverlapPhase::Done(_))
    }

    /// The graph, once [`Self::advance`] has returned `true`.
    pub fn finish(self) -> Option<OverlapDag> {
        match self.phase {
            OverlapPhase::Done(dag) => dag,
            _ => None,
        }
    }

    fn footprints(
        &self,
        view: &NativeView,
        mut outlines: Outlines,
        mut tiles: Vec<TileFootprint>,
        next: usize,
    ) -> OverlapPhase {
        const BATCH: usize = 8;
        let n = view.tiles.len();
        let end = (next + BATCH).min(n);
        for i in next..end {
            let m = &view.tiles[i];
            let scene = self.scenes[i];
            let outline = outlines.entry((scene, m.level)).or_default();
            let Some(fp) = footprint(m, self.camera, scene, outline) else {
                return OverlapPhase::Done(None);
            };
            tiles.push(fp);
        }
        if end < n {
            OverlapPhase::Footprints {
                outlines,
                tiles,
                next: end,
            }
        } else {
            OverlapPhase::Cells {
                outlines,
                tiles,
                higher_edges: BTreeMap::new(),
                remaining: n,
            }
        }
    }

    fn cells(
        &self,
        view: &NativeView,
        outlines: Outlines,
        mut tiles: Vec<TileFootprint>,
        mut higher_edges: BTreeMap<EdgeKey, usize>,
        remaining: usize,
    ) -> OverlapPhase {
        const BATCH: usize = 6;
        let start = remaining.saturating_sub(BATCH);
        for idx in (start..remaining).rev() {
            let mesh = &view.tiles[idx];
            let tile = &mut tiles[idx];
            let outline = &outlines[&(tile.scene, tile.level)];
            let mut cells = ScreenMask::default();
            for (tri, indices) in tile.triangles.iter().zip(mesh.indices.chunks_exact(3)) {
                let shared = std::array::from_fn(|i| {
                    let j = (i + 1) % 3;
                    let (edge, sign) = edge_key(tri.pos[i], tri.pos[j]);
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
                    let highest = higher_edges.entry(key).or_insert(tile.scene);
                    *highest > tile.scene
                });
                if shared.contains(&true) {
                    cells.outer(&tri.viewport_polygon(self.margin, shared), [0., 0.]);
                } else {
                    cells.outer(&tri.xy, self.margin);
                }
            }
            tile.raster_cells = cells;
        }
        OverlapPhase::Cells {
            outlines,
            tiles,
            higher_edges,
            remaining: start,
        }
    }

    fn edges(&self, view: &NativeView, mut partial: PartialDag, remaining: usize) -> OverlapPhase {
        const BATCH: usize = 1;
        let start = remaining.saturating_sub(BATCH);
        for l in (start..remaining).rev() {
            partial.link(l, &view.tiles[l], self.camera, self.margin);
        }
        if start > 0 {
            return OverlapPhase::Edges {
                partial,
                remaining: start,
            };
        }
        let dag = partial.dag;
        OverlapPhase::Done(dag.in_degrees.iter().any(|&n| n > 0).then_some(dag))
    }
}

fn regions(view: &NativeView, outlines: Outlines, mut tiles: Vec<TileFootprint>) -> OverlapPhase {
    let interiors = outlines
        .into_iter()
        .map(|(k, o)| (k, o.interior()))
        .collect();
    let exact = exact_regions(view, &mut tiles);
    let n = tiles.len();
    OverlapPhase::Edges {
        partial: PartialDag {
            dag: OverlapDag {
                tiles,
                interiors,
                successors: vec![vec![]; n],
                in_degrees: vec![0; n],
                exact,
            },
            polygons: vec![None; n],
        },
        remaining: n,
    }
}

impl PartialDag {
    fn ensure_polygons(&mut self, margin: [f64; 2], i: usize) {
        if self.polygons[i].is_some() {
            return;
        }
        let polygons = self.dag.tiles[i]
            .triangles
            .iter()
            .map(|t| t.viewport_polygon(margin, [false; 3]))
            .filter(|p| p.len() >= 3)
            .map(|p| {
                let mut b = [
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ];
                for pt in &p {
                    b[0] = b[0].min(pt[0]);
                    b[1] = b[1].min(pt[1]);
                    b[2] = b[2].max(pt[0]);
                    b[3] = b[3].max(pt[1]);
                }
                (p, b)
            })
            .collect();
        self.polygons[i] = Some(polygons);
    }

    /// Add the edges into lower tile `l`.
    fn link(&mut self, l: usize, mesh: &TileMesh, camera: Camera3857, margin: [f64; 2]) {
        if !self.dag.exact[l].is_empty() {
            let sources: BTreeSet<_> = self.dag.exact[l]
                .iter()
                .flat_map(|region| region.candidates.iter().copied())
                .collect();
            self.dag.in_degrees[l] = sources.len() as u32;
            for upper in sources {
                self.dag.successors[upper].push(l);
            }
            return;
        }
        let b = super::mesh_bounds(mesh);
        if !(0..2).all(|k| b[k] >= camera.bounds[k] && b[k + 2] <= camera.bounds[k + 2]) {
            return;
        }
        let mut exposed = self.dag.tiles[l].needed_cells.clone();
        if exposed.empty() {
            return;
        }
        let lower_scene = self.dag.tiles[l].scene;
        let lower_level = self.dag.tiles[l].level;
        for (&(s, level), inside) in &self.dag.interiors {
            if s > lower_scene && level.may_cover(lower_level) {
                exposed.subtract(inside);
            }
        }
        if !exposed.empty() {
            return;
        }
        for u in (l + 1)..self.dag.tiles.len() {
            if self.dag.tiles[u].scene > lower_scene
                && self.dag.tiles[u].level.may_cover(lower_level)
                && self.dag.tiles[u]
                    .needed_cells
                    .intersects(&self.dag.tiles[l].needed_cells)
            {
                self.ensure_polygons(margin, u);
                self.ensure_polygons(margin, l);
                let pu = self.polygons[u].as_ref().unwrap();
                let pl = self.polygons[l].as_ref().unwrap();
                if pu.iter().any(|(a, ba)| {
                    pl.iter().any(|(b, bb)| {
                        ba[0] <= bb[2]
                            && bb[0] <= ba[2]
                            && ba[1] <= bb[3]
                            && bb[1] <= ba[3]
                            && polygons_overlap(a, b)
                    })
                }) {
                    self.dag.successors[u].push(l);
                    self.dag.in_degrees[l] += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MeshVertex, NativeTileSpec};

    fn quad(id: u32, [x, y, r, t]: [f32; 4]) -> TileMesh {
        let (w, h) = (r - x, t - y);
        let vertex = |p: [f32; 2], px: [f32; 2]| MeshVertex {
            off_hi: p,
            off_lo: [0.; 2],
            px,
        };
        TileMesh::from_parts(
            NativeTileSpec {
                tile_id: id,
                primary_ifd: 0,
                tx: id,
                ty: 0,
                valid_rect: Rect::new(0, 0, w as u32, h as u32),
            },
            MeshLevel::Fine,
            [0.; 2],
            vec![
                vertex([x, y], [0., 0.]),
                vertex([r, y], [w, 0.]),
                vertex([r, t], [w, h]),
                vertex([x, t], [0., h]),
            ],
            vec![0, 1, 2, 0, 2, 3],
        )
    }

    #[test]
    fn gutter_band_widens_with_minification() {
        for (width, reach) in [(100, 2), (10, 11), (1, 32)] {
            let camera = Camera3857 {
                bounds: [0., 0., 100., 100.],
                width,
                height: width,
            };
            let mut outline = Outline::default();
            let tile = footprint(&quad(0, [10., 10., 42., 42.]), camera, 0, &mut outline).unwrap();
            assert_eq!(tile.gutter_reach, [reach; 2], "{width} px");
        }
    }
}
