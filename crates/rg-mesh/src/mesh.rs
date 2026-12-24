//! Piecewise-linear interpolation of TIFF pixel edges. All error probes compare
//! the split offsets consumed by GL against a fresh f64 projection.
use super::*;

mod adaptive;
mod ring;
pub(crate) use ring::clip_rect;

// Leave headroom below 0.25 px for f32 UVs and off-probe extrema.
pub(super) const TARGET_ERROR_PX: f64 = 0.19;
/// The most rendered position error a shared anchor origin may cost a tile
/// before it falls back to a tile-local origin: the f32 hi/lo packing error of
/// its vertices plus the df64 shader error, both measured against the fresh
/// projection at the packed UVs. A small part of the refinement target.
const SHARED_ORIGIN_MAX_SHADER_PX: f64 = 1. / 64.;
/// Regular-grid anchor cells span at least this many tiles per axis.
const ANCHOR_TILES: f64 = 64.;

/// Three consecutive vec2 attributes in the native little-endian vertex stream.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshVertex {
    /// Offset in Mercator metres, relative to the tile origin.
    pub off_hi: [f32; 2],
    /// Residual after rounding the offset to its high word.
    pub off_lo: [f32; 2],
    /// Tile-local TIFF pixel-edge coordinates.
    pub px: [f32; 2],
}

impl MeshVertex {
    pub fn offset(self) -> [f64; 2] {
        std::array::from_fn(|i| f64::from(self.off_hi[i]) + f64::from(self.off_lo[i]))
    }
}

/// Content key of explicitly indexed geometry. The high bit is always set,
/// which keeps keys disjoint from grid dimensions on the wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GeometryKey(u32);

impl GeometryKey {
    /// The key as the manifest carries it.
    pub fn raw(self) -> u32 {
        self.0
    }

    /// FNV-1a over the wire representation of the geometry.
    pub(crate) fn of(origin: Point, vertices: &[MeshVertex], indices: &[u16]) -> Self {
        let mut hash = 0x811c9dc5u32;
        for byte in origin
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .chain((vertices.len() as u32).to_le_bytes())
            .chain(
                vertices
                    .iter()
                    .flat_map(|v| v.off_hi.into_iter().chain(v.off_lo).chain(v.px))
                    .flat_map(|v| v.to_le_bytes()),
            )
            .chain(indices.iter().flat_map(|i| i.to_le_bytes()))
        {
            hash = (hash ^ u32::from(byte)).wrapping_mul(0x01000193);
        }
        Self(hash | 0x8000_0000)
    }
}

/// What identifies a tile's mesh to the renderer, which merges it into its
/// scene's buffers and keeps it while this identity is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshTopology {
    /// Row-major grid of this dimension: every tile of that size has the same indices.
    SharedGrid(u8),
    /// Irregular indices, identified by their content key.
    Explicit(GeometryKey),
}

impl MeshTopology {
    /// The manifest record word by which `gl_native.js` tells a resident mesh from a new one.
    pub fn to_wire(&self) -> u32 {
        match *self {
            Self::SharedGrid(n) => u32::from(n),
            Self::Explicit(key) => key.0,
        }
    }
}

/// How completely a mesh's faces cover its physical tile. A mesh with nothing
/// visible is never built (`Empty`); `Partial` is sticky.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileCoverage {
    Partial,
    Whole,
}

/// Geometry for one physical TIFF tile at the selected subdivision level.
#[derive(Debug, Clone, PartialEq)]
pub struct TileMesh {
    pub tile: NativeTileSpec,
    pub level: MeshLevel,
    pub topology: MeshTopology,
    /// Mercator metres, retained in f64 when the mesh is packed.
    pub origin: Point,
    /// Outward-rounded `[left, bottom, right, top]` offsets from the origin.
    pub bounds: [f32; 4],
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u16>,
    /// Maximum sampled error in framebuffer pixels, including capped perimeter edges.
    pub error: f64,
    /// Whether the emitted faces tile the whole physical tile. Sticky `Partial`
    /// once any positive-area face was discarded or clipped. Only `Whole`
    /// authorizes whole-tile clip shortcuts.
    pub(super) coverage: TileCoverage,
}

#[inline(never)]
pub(crate) fn vertex_bounds(vertices: &[MeshVertex]) -> [f32; 4] {
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for v in vertices {
        for (axis, hi) in v.off_hi.into_iter().enumerate() {
            let d = v.offset()[axis];
            bounds[axis] = bounds[axis].min(if f64::from(hi) > d {
                hi.next_down()
            } else {
                hi
            });
            bounds[axis + 2] =
                bounds[axis + 2].max(if f64::from(hi) < d { hi.next_up() } else { hi });
        }
    }
    bounds
}

impl TileMesh {
    /// Explicit geometry for tests and tools outside the planner. `bounds` are
    /// recomputed from the vertex offsets.
    #[doc(hidden)]
    pub fn from_parts(
        tile: NativeTileSpec,
        level: MeshLevel,
        origin: Point,
        vertices: Vec<MeshVertex>,
        indices: Vec<u16>,
    ) -> Self {
        let bounds = vertex_bounds(&vertices);
        Self {
            tile,
            level,
            topology: MeshTopology::SharedGrid(1),
            origin,
            bounds,
            vertices,
            indices,
            error: 0.,
            coverage: TileCoverage::Whole,
        }
    }

    pub fn coverage(&self) -> TileCoverage {
        self.coverage
    }

    /// The f64 Mercator position the df64 vertex shader reconstructs.
    pub fn position(&self, v: MeshVertex) -> [f64; 2] {
        let [dx, dy] = v.offset();
        [self.origin[0] + dx, self.origin[1] + dy]
    }

    // The texture plus this mesh's share of its scene's merged WebGL buffers
    // while the scene's indices are 16-bit (`rg_exec`'s residency byte model).
    pub fn gpu_bytes(&self) -> u64 {
        let r = self.tile.valid_rect;
        r.area() * PixelFormat::R32ui.bytes_per_pixel() as u64
            + (self.vertices.len() * size_of::<MeshVertex>()) as u64
            + self.indices.len() as u64 * 2
    }
}

#[derive(Clone, Copy)]
struct Sample {
    uv: Point,
    world: Option<Point>,
}

/// A projected pixel-edge coordinate, or the vertex made of one of its world copies.
#[derive(Clone, Copy)]
struct Slot {
    p: Sample,
    copy: i32,
    index: u16,
}

/// Open addressing on coordinate and copy, NaN when vacant. Refinement is depth first, so
/// projections start afresh in a full table. The u16 vertices of a mesh never fill one.
#[derive(Default)]
struct Table {
    slots: Vec<Slot>,
    len: usize,
}

impl Table {
    /// The entry, or the vacant slot where it belongs.
    fn find(&mut self, uv: Point, copy: i32) -> &mut Slot {
        if self.len * 2 >= self.slots.len() {
            let vacant = Slot {
                p: Sample {
                    uv: [f64::NAN; 2],
                    world: None,
                },
                copy: 0,
                index: 0,
            };
            let size = (self.slots.len() * 2).clamp(1 << 10, 1 << 17);
            let old = std::mem::replace(&mut self.slots, vec![vacant; size]);
            self.len = 0;
            if old.len() < size {
                for s in old {
                    if !s.p.uv[0].is_nan() {
                        *self.find(s.p.uv, s.copy) = s;
                        self.len += 1;
                    }
                }
            }
        }
        let mask = self.slots.len() - 1;
        let hash =
            (uv[0].to_bits() ^ uv[1].to_bits().rotate_left(29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut i = (hash >> 40) as usize & mask;
        while !self.slots[i].p.uv[0].is_nan()
            && (self.slots[i].p.uv != uv || self.slots[i].copy != copy)
        {
            i = (i + 1) & mask;
        }
        &mut self.slots[i]
    }
}

/// An emitted (or deferred perimeter) triangle. `corners` carry solved cap
/// ordinates; `oracle` is the fresh projection at the packed f32 UVs.
#[derive(Clone, Copy)]
struct Face {
    corners: [Sample; 3],
    oracle: [Sample; 3],
    indices: [u16; 3],
    reference_x: f64,
}

/// Per-level settings shared by every tile's builder.
#[derive(Clone, Copy)]
pub(super) struct MeshConfig<'a> {
    /// Subdivisions per tile edge before any adaptive refinement.
    pub cells: u8,
    pub role: MeshLevel,
    /// Refine the raster outline so that paired levels share it.
    pub refine_perimeter: bool,
    pub camera: Camera3857,
    pub pieces: &'a [Bounds],
    /// Projections the plan may have made before adaptive cells give up.
    pub max_points: u64,
}

/// A builder's output before it has a level and a topology.
struct MeshDraft {
    tile: NativeTileSpec,
    origin: Point,
    bounds: [f32; 4],
    vertices: Vec<MeshVertex>,
    indices: Vec<u16>,
    error: f64,
    /// Error used for subdivision selection. Excludes perimeter edges whose
    /// optional refinement stopped at its depth or u16 vertex limit.
    refinement_error: f64,
    coverage: TileCoverage,
    /// Largest visible rendered position error of any emitted triangle
    /// against the fresh projection at its packed UVs (packing + shader).
    origin_error: f64,
}

struct Builder<'a, 'b> {
    proj: &'a Projection<'b>,
    config: MeshConfig<'a>,
    draft: MeshDraft,
    /// Grid dimension while the geometry can still use the shared index buffer.
    shared_grid: Option<u8>,
    vertices: Table,
    samples: Table,
    /// Adaptive faces left to refine and their depths, the next one last.
    pending: Vec<([Sample; 3], u8)>,
    /// What the last of them was divided into.
    parts: Vec<[Sample; 3]>,
    /// Camera pieces outside which adaptive faces are dropped. Empty keeps them all.
    guard: &'a [Bounds],
    resolution: Point,
    visible: bool,
    rebase_caps: bool,
    perimeter_tolerance: f64,
    // Allocate mandatory topology before spending any u16 vertices on the outline.
    perimeter: Vec<(usize, Face)>,
}

impl<'a, 'b> Builder<'a, 'b> {
    fn new(
        proj: &'a Projection<'b>,
        tile: NativeTileSpec,
        domain: &Domain,
        config: MeshConfig<'a>,
    ) -> Self {
        let origin = match domain {
            Domain::Seam(origin) | Domain::Local(origin) => *origin,
            Domain::Regular(step) => anchor(local_origin(proj, tile), *step),
            Domain::Ring(ring) => [0., two_cap_origin(ring.cap_y)],
        };
        let resolution = config.camera.resolution();
        Self {
            proj,
            config,
            draft: MeshDraft {
                tile,
                origin,
                bounds: EMPTY.map(|x| x as f32),
                vertices: vec![],
                indices: vec![],
                error: 0.,
                refinement_error: 0.,
                coverage: TileCoverage::Whole,
                origin_error: 0.,
            },
            shared_grid: domain.is_regular().then_some(config.cells),
            vertices: Table::default(),
            samples: Table::default(),
            pending: Vec::new(),
            parts: Vec::new(),
            guard: &[],
            resolution,
            visible: false,
            rebase_caps: false,
            // Keep substantial zoom headroom when reusing this mesh between manifests.
            perimeter_tolerance: (0.0001 * resolution[0].min(resolution[1])).max(0.0002),
            perimeter: Vec::new(),
        }
    }

    /// Record that positive-area faces were dropped or clipped away.
    pub(super) fn discard_area(&mut self) {
        self.draft.coverage = TileCoverage::Partial;
    }

    /// Emit the grid, or ring, of one domain. The perimeter is still pending.
    fn tessellate(&mut self, domain: &Domain) -> Result<(), PlanError> {
        let n = self.config.cells;
        if let Domain::Ring(ring) = domain {
            return ring.build(self, u32::from(n));
        }
        let r = self.draft.tile.valid_rect;
        let (w, h) = (f64::from(r.width()), f64::from(r.height()));
        let origin_x = self.draft.origin[0];
        let stride = usize::from(n) + 1;
        let total = stride * stride;
        let mut xs = Vec::with_capacity(total);
        let mut ys = Vec::with_capacity(total);
        let mut uvs = Vec::with_capacity(total);
        for y in 0..=n {
            let v = h * f64::from(y) / f64::from(n);
            let py = f64::from(r.y0) + v;
            for x in 0..=n {
                let u = w * f64::from(x) / f64::from(n);
                uvs.push([u, v]);
                xs.push(f64::from(r.x0) + u);
                ys.push(py);
            }
        }
        self.proj.forward_batch_soa(&mut xs, &mut ys);
        let mut grid = Vec::with_capacity(total);
        for k in 0..total {
            let uv = uvs[k];
            let world = (xs[k].is_finite() && ys[k].is_finite()).then_some([xs[k], ys[k]]);
            let p = Sample { uv, world };
            self.samples.find(uv, 0).p = p;
            self.samples.len += 1;
            // Preseed ordinary grids in row-major order to share a GL index buffer.
            if domain.is_regular() && side(p) == 0 {
                self.vertex(p, origin_x)?;
            }
            grid.push(p);
        }
        let n = usize::from(n);
        for y in 0..n {
            for x in 0..n {
                let i = y * stride + x;
                let c = [grid[i], grid[i + 1], grid[i + stride + 1], grid[i + stride]];
                for t in [[c[0], c[1], c[2]], [c[0], c[2], c[3]]] {
                    if matches!(domain, Domain::Seam(_)) {
                        self.pending.push((t, 0));
                    } else {
                        self.triangle(t)?;
                    }
                }
            }
        }
        self.pending.reverse();
        Ok(())
    }

    /// The finished mesh and its subdivision-selection error, if visible.
    fn finish(self) -> Option<(TileMesh, f64)> {
        if !self.visible {
            return None;
        }
        let MeshDraft {
            tile,
            origin,
            bounds,
            vertices,
            indices,
            error,
            refinement_error,
            coverage,
            ..
        } = self.draft;
        let topology = match self.shared_grid {
            Some(n) => MeshTopology::SharedGrid(n),
            None => MeshTopology::Explicit(GeometryKey::of(origin, &vertices, &indices)),
        };
        let mesh = TileMesh {
            tile,
            level: self.config.role,
            topology,
            origin,
            bounds,
            vertices,
            indices,
            error,
            coverage,
        };
        Some((mesh, refinement_error))
    }

    fn project(proj: &Projection, tile: NativeTileSpec, uv: Point) -> Sample {
        let r = tile.valid_rect;
        Sample {
            uv,
            world: proj.forward([f64::from(r.x0) + uv[0], f64::from(r.y0) + uv[1]]),
        }
    }

    fn sample(&mut self, uv: Point) -> Sample {
        let slot = self.samples.find(uv, 0);
        if slot.p.uv != uv {
            slot.p = Self::project(self.proj, self.draft.tile, uv);
            let p = slot.p;
            self.samples.len += 1;
            return p;
        }
        slot.p
    }
    /// Every tessellation counts against the work of its plan.
    fn check_work(&self) -> Result<(), PlanError> {
        if self.proj.points.get() > self.config.max_points {
            return Err(PlanError::GeometryLimit);
        }
        Ok(())
    }
    fn middle(&mut self, a: Sample, b: Sample) -> Sample {
        self.sample([(a.uv[0] + b.uv[0]) * 0.5, (a.uv[1] + b.uv[1]) * 0.5])
    }
    fn centroid(&mut self, [a, b, c]: [Sample; 3]) -> Sample {
        Self::project(
            self.proj,
            self.draft.tile,
            [
                (a.uv[0] + b.uv[0] + c.uv[0]) / 3.,
                (a.uv[1] + b.uv[1] + c.uv[1]) / 3.,
            ],
        )
    }

    fn vertex(&mut self, p: Sample, reference: f64) -> Result<u16, PlanError> {
        let [x, y] = p.world.unwrap();
        let k = ((reference - x) / WORLD).round() as i32;
        let slot = self.vertices.find(p.uv, k);
        if slot.p.uv == p.uv {
            return Ok(slot.index);
        }
        // WebGL2 reserves the all-ones index for fixed primitive restart.
        if self.draft.vertices.len() >= usize::from(u16::MAX) {
            return Err(PlanError::GeometryLimit);
        }
        let i = self.draft.vertices.len() as u16;
        *slot = Slot {
            p,
            copy: k,
            index: i,
        };
        self.vertices.len += 1;
        let oy = self.draft.origin[1];
        // Tiles of a regular IFD in one anchor cell share their origin. A
        // vertex on a seam between them has the same pixel-edge coordinate,
        // projection and world copy in both tiles, so both pack the same
        // (origin, hi, lo) bits and the invariant vertex shader places it at
        // the same gl_Position.
        let world = [x + f64::from(k) * WORLD, y];
        let offset = [world[0] - self.draft.origin[0], world[1] - oy];
        let off_hi = offset.map(|d| d as f32);
        let mut off_lo: [f32; 2] =
            std::array::from_fn(|i| (offset[i] - f64::from(off_hi[i])) as f32);
        // The shader reconstructs origin + hi + lo. Keep that sum inside the
        // display cap by moving only the low word, so the high word (and the
        // TwoSum split of shared vertices) is unchanged.
        off_lo[1] = clamp_low_to_cap(oy, off_hi[1], off_lo[1]);
        let packed =
            std::array::from_fn::<f64, 2, _>(|i| f64::from(off_hi[i]) + f64::from(off_lo[i]));
        if y.abs() == CAP && (oy + packed[1] - y).abs() > 1e-3 {
            self.rebase_caps = true;
        }
        self.draft.vertices.push(MeshVertex {
            off_hi,
            off_lo,
            px: p.uv.map(|v| v as f32),
        });
        // Round the packed culling box outwards so it contains the split vertices.
        let b = &mut self.draft.bounds;
        for (axis, hi) in off_hi.into_iter().enumerate() {
            let d = packed[axis];
            b[axis] = b[axis].min(if f64::from(hi) > d {
                hi.next_down()
            } else {
                hi
            });
            b[axis + 2] = b[axis + 2].max(if f64::from(hi) < d { hi.next_up() } else { hi });
        }
        Ok(i)
    }
    // The geometric probes apply to the whole mesh. The additional error from
    // rounding gl_Position is affine inside each triangle. Bound its visible
    // contribution, since distant clipped vertices can be millions of pixels away.
    // `ideal` holds the world positions the rendered vertices are compared to.
    fn shader_error(&self, idx: [u16; 3], ideal: [Point; 3], bounds: Bounds) -> f64 {
        let [x0, y0, x1, y1] = self.config.camera.bounds;
        if bounds[1] > y1 || bounds[3] < y0 {
            return 0.;
        }
        let first = ((x0 - bounds[2]) / WORLD).ceil();
        let last = ((x1 - bounds[0]) / WORLD).floor();
        if first > last {
            return 0.;
        }
        let center = [(x0 + x1) * 0.5, (y0 + y1) * 0.5];
        let half = [
            f64::from(self.config.camera.width) * 0.5,
            f64::from(self.config.camera.height) * 0.5,
        ];
        let scale = [(2. / (x1 - x0)) as f32, (2. / (y1 - y0)) as f32];
        let mut worst = 0_f64;
        // For very wide views bound horizontal rounding uniformly across all
        // copies. Their vertical coordinates are identical.
        let many = last - first > 3.;
        for copy in 0..=if many { 0 } else { (last - first) as i32 } {
            let shift = (first + f64::from(copy)) * WORLD;
            let delta = [
                self.draft.origin[0] + shift - center[0],
                self.draft.origin[1] - center[1],
            ];
            let ideal = ideal.map(|p| {
                [
                    (p[0] + shift - center[0]) / self.resolution[0],
                    (p[1] - center[1]) / self.resolution[1],
                ]
            });
            let screen: [Point; 3] = idx.map(|i| {
                let v = self.draft.vertices[usize::from(i)];
                std::array::from_fn(|axis| {
                    let hi = delta[axis] as f32;
                    let lo = (delta[axis] - f64::from(hi)) as f32;
                    let sum = hi + v.off_hi[axis];
                    let b = sum - hi;
                    let err = (hi - (sum - b)) + (v.off_hi[axis] - b);
                    let rel = sum + (err + (lo + v.off_lo[axis]));
                    f64::from(rel * scale[axis]) * half[axis]
                })
            });
            let e: [f64; 3] = std::array::from_fn(|i| {
                (screen[i][0] - ideal[i][0]).hypot(screen[i][1] - ideal[i][1])
            });
            if many {
                worst = worst.max(
                    half[0] * 8. * f64::from(f32::EPSILON)
                        + (0..3)
                            .map(|i| (screen[i][1] - ideal[i][1]).abs())
                            .fold(0., f64::max),
                );
                continue;
            }
            // Each barycentric weight is affine. Its maximum on the viewport
            // is attained at a corner. Clamp to the triangle's weight range.
            let mut bound = 0.;
            for i in 0..3 {
                let p = screen[(i + 1) % 3];
                let q = screen[(i + 2) % 3];
                let normal = [p[1] - q[1], q[0] - p[0]];
                let denom = normal[0] * (screen[i][0] - p[0]) + normal[1] * (screen[i][1] - p[1]);
                if denom == 0. {
                    bound = f64::INFINITY;
                    break;
                }
                let [a, b] = normal.map(|n| n / denom);
                let max_weight = a.abs() * half[0] + b.abs() * half[1] - a * p[0] - b * p[1];
                if max_weight < 0. {
                    bound = 0.;
                    break;
                }
                bound += max_weight.min(1.) * e[i];
            }
            worst = worst.max(bound.min(e.into_iter().fold(0., f64::max)));
        }
        worst
    }
    /// Returns the sample at the f32 UV consumed by WebGL, keeping a solved cap
    /// ordinate, and the fresh projection there used as the error oracle.
    fn pack(&mut self, p: Sample) -> (Sample, Sample) {
        // Measure the interpolant on the UVs actually consumed by WebGL.
        let uv = p.uv.map(|x| f64::from(x as f32));
        let mut oracle = if p.uv == uv && !p.world.is_some_and(|q| q[1].abs() == CAP) {
            p
        } else {
            self.sample(uv)
        };
        // Rounding can cross the limb of the projection, where the unrounded point still holds.
        if !self.guard.is_empty() {
            oracle.world = oracle.world.or(p.world);
        }
        // Keep the solved cap ordinate through UV packing. The error oracle
        // still uses the actual projection at the rounded UV.
        let mut corner = oracle;
        if let (Some([_, y]), Some(q)) = (p.world, &mut corner.world) {
            if y.abs() == CAP {
                q[1] = y;
            }
        }
        (corner, oracle)
    }
    fn world_of(&self, i: u16) -> Point {
        let v = self.draft.vertices[usize::from(i)].offset();
        [self.draft.origin[0] + v[0], self.draft.origin[1] + v[1]]
    }
    fn on_outer_edge(&self, a: Sample, b: Sample) -> bool {
        let r = self.draft.tile.valid_rect;
        (a.uv[0] == b.uv[0]
            && ((r.x0 == 0 && a.uv[0] == 0.)
                || (r.x1 == self.proj.grid.width && a.uv[0] == f64::from(r.width()))))
            || (a.uv[1] == b.uv[1]
                && ((r.y0 == 0 && a.uv[1] == 0.)
                    || (r.y1 == self.proj.grid.height && a.uv[1] == f64::from(r.height()))))
    }
    fn triangle(&mut self, t: [Sample; 3]) -> Result<(), PlanError> {
        self.check_work()?;
        let pairs = t.map(|p| self.pack(p));
        let packed = pairs.map(|(_, oracle)| oracle);
        let t = pairs.map(|(corner, _)| corner);
        let [a, b, c] = t;
        if (b.uv[0] - a.uv[0]) * (c.uv[1] - a.uv[1]) <= (b.uv[1] - a.uv[1]) * (c.uv[0] - a.uv[0]) {
            return Ok(());
        }
        let mid = [self.middle(a, b), self.middle(b, c), self.middle(c, a)];
        let center = self.centroid(t);
        let probes = t.into_iter().chain(mid).chain([center]);
        if self.shared_grid.is_some() {
            // A shared grid cannot discard, wrap or clip individual triangles.
            // Classify all seven probes before publishing any part of this tile.
            let mut raw = EMPTY;
            for s in probes.clone() {
                let Some(p) = s.world else {
                    return Err(PlanError::GeometryLimit);
                };
                extend(&mut raw, p);
                if p[1].abs() > CAP || (p[0] - self.draft.origin[0]).abs() >= CAP {
                    return Err(PlanError::GeometryLimit);
                }
            }
            if raw[2] - raw[0] >= CAP
                || ((raw[0] + CAP) / WORLD).floor() != ((raw[2] + CAP) / WORLD).floor()
            {
                return Err(PlanError::GeometryLimit);
            }
        }
        if beyond_cap(probes.clone()) {
            self.discard_area();
            return Ok(());
        }
        let ref_x = center.world.or(a.world).map_or(self.draft.origin[0], |p| {
            wrap_near(p[0], self.draft.origin[0], WORLD)
        });
        // Guarded cells follow the limb: only rounding takes their other probes across it.
        let needed = if self.guard.is_empty() { 7 } else { 3 };
        let valid = probes.clone().take(needed).all(|p| p.world.is_some());
        let mut bounds = EMPTY;
        for p in probes.filter_map(|s| s.world) {
            extend(&mut bounds, [wrap_near(p[0], ref_x, WORLD), p[1]]);
        }
        if !valid || bounds[2] - bounds[0] >= CAP {
            return Err(PlanError::GeometryLimit);
        }
        let idx = [
            self.vertex(a, ref_x)?,
            self.vertex(b, ref_x)?,
            self.vertex(c, ref_x)?,
        ];
        let face = Face {
            corners: t,
            oracle: packed,
            indices: idx,
            reference_x: ref_x,
        };
        if self.config.refine_perimeter && (0..3).any(|i| self.on_outer_edge(t[i], t[(i + 1) % 3]))
        {
            // Reserve this triangle's position; flush_perimeter refines it last.
            self.perimeter.push((self.draft.indices.len(), face));
            self.draft.indices.extend(idx);
        } else {
            self.emit(face, mid, center, 0., false);
        }
        Ok(())
    }

    /// Paired coarse/fine levels share a curved outer outline: split raster
    /// boundary edges until their chord stays within a scale-aware tolerance.
    fn refine_edge(&mut self, face: Face, depth: u8) {
        let Face {
            corners: t,
            oracle,
            indices: idx,
            reference_x: ref_x,
        } = face;
        let mid = [
            self.middle(t[0], t[1]),
            self.middle(t[1], t[2]),
            self.middle(t[2], t[0]),
        ];
        let center = self.centroid(t);
        let mut edge_error = 0f64;
        let mut capped = false;
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            if !self.on_outer_edge(t[i], t[j]) {
                continue;
            }
            let (start, end) = (self.world_of(idx[i]), self.world_of(idx[j]));
            let mut split = false;
            for (probe, weight) in [
                (self.middle(t[i], mid[i]), 0.25),
                (mid[i], 0.5),
                (self.middle(mid[i], t[j]), 0.75),
            ] {
                let Some([x, y]) = probe.world else { continue };
                let linear = mix(start, end, weight);
                let (dx, dy) = (wrap_near(x, ref_x, WORLD) - linear[0], y - linear[1]);
                edge_error =
                    edge_error.max((dx / self.resolution[0]).hypot(dy / self.resolution[1]));
                split |= dx.hypot(dy) > self.perimeter_tolerance;
            }
            if split {
                let (m, m_oracle) = self.pack(mid[i]);
                if depth < 24
                    && m.uv != t[i].uv
                    && m.uv != t[j].uv
                    && m.world.is_some_and(|q| q[1].abs() <= CAP)
                    && let Ok(mi) = self.vertex(m, ref_x)
                {
                    self.refine_edge(
                        Face {
                            corners: [t[i], m, t[k]],
                            oracle: [oracle[i], m_oracle, oracle[k]],
                            indices: [idx[i], mi, idx[k]],
                            reference_x: ref_x,
                        },
                        depth + 1,
                    );
                    self.refine_edge(
                        Face {
                            corners: [m, t[j], t[k]],
                            oracle: [m_oracle, oracle[j], oracle[k]],
                            indices: [mi, idx[j], idx[k]],
                            reference_x: ref_x,
                        },
                        depth + 1,
                    );
                    return;
                }
                capped = true;
            }
        }
        self.emit(face, mid, center, edge_error, capped);
    }

    fn flush_perimeter(&mut self) {
        if self.perimeter.is_empty() {
            return;
        }
        // Preserve row-major triangle order (and shared GL index buffers) when
        // the scale-aware probes choose no extra vertices.
        let count = self.draft.vertices.len();
        let indices = std::mem::take(&mut self.draft.indices);
        self.draft.indices.reserve(indices.len());
        let mut start = 0;
        for (at, face) in std::mem::take(&mut self.perimeter) {
            self.draft.indices.extend_from_slice(&indices[start..at]);
            self.refine_edge(face, 0);
            start = at + 3;
        }
        self.draft.indices.extend_from_slice(&indices[start..]);
        if self.draft.vertices.len() != count {
            // No longer the shared grid: publish explicit indices under a content key.
            self.shared_grid = None;
        }
    }

    fn emit(&mut self, face: Face, mid: [Sample; 3], center: Sample, mut error: f64, capped: bool) {
        let Face {
            corners: t,
            oracle,
            indices: idx,
            reference_x: ref_x,
        } = face;
        let [a, b, c] = t;
        let actual = idx.map(|i| self.world_of(i));
        let mut bounds = EMPTY;
        for p in t
            .into_iter()
            .chain(mid)
            .chain([center])
            .filter_map(|s| s.world)
        {
            extend(&mut bounds, [wrap_near(p[0], ref_x, WORLD), p[1]]);
        }
        for (s, w) in [
            (oracle[0], [1., 0., 0.]),
            (oracle[1], [0., 1., 0.]),
            (oracle[2], [0., 0., 1.]),
            (mid[0], [0.5, 0.5, 0.]),
            (mid[1], [0., 0.5, 0.5]),
            (mid[2], [0.5, 0., 0.5]),
            (center, [1. / 3.; 3]),
        ] {
            let Some(exact) = s.world else { continue };
            let interp = |axis: usize| (0..3).map(|j| actual[j][axis] * w[j]).sum::<f64>();
            error = error.max(
                ((wrap_near(exact[0], ref_x, WORLD) - interp(0)) / self.resolution[0])
                    .hypot((exact[1] - interp(1)) / self.resolution[1]),
            );
        }
        let shader_error = self.shader_error(idx, actual, bounds);
        error += shader_error;
        // The origin gate measures the whole rendered error against the fresh
        // projection at the packed UVs. Measured against the packed vertices
        // alone it would miss offsets that lost bits in the f32 hi/lo split.
        let rendered = match oracle.map(|s| s.world) {
            [Some(p), Some(q), Some(r)] => {
                let fresh = [p, q, r].map(|w| [wrap_near(w[0], ref_x, WORLD), w[1]]);
                self.shader_error(idx, fresh, bounds)
            }
            _ => shader_error,
        };
        self.draft.origin_error = self.draft.origin_error.max(rendered);
        self.draft.error = self.draft.error.max(error);
        if !capped {
            self.draft.refinement_error = self.draft.refinement_error.max(error);
        }
        self.draft.indices.extend(idx);
        if !self.visible {
            // Project a one-source-texel support pad through this triangle's
            // affine map. This includes diagonal neighbours on rotated grids.
            let [du1, dv1] = [b.uv[0] - a.uv[0], b.uv[1] - a.uv[1]];
            let [du2, dv2] = [c.uv[0] - a.uv[0], c.uv[1] - a.uv[1]];
            let det = (du1 * dv2 - du2 * dv1).abs();
            let pad = |axis: usize| {
                let p = actual[1][axis] - actual[0][axis];
                let q = actual[2][axis] - actual[0][axis];
                ((p * dv2 - q * dv1).abs() + (du1 * q - du2 * p).abs()) / det
                    + self.resolution[axis] * error
            };
            let (ex, ey) = (pad(0), pad(1));
            self.visible = self.config.pieces.iter().any(|&view| {
                let mid = (view[0] + view[2]) * 0.5;
                let k = ((ref_x - mid) / WORLD).round();
                [k - 1., k, k + 1.].iter().any(|copy| {
                    let shift = copy * WORLD;
                    triangle_intersects(
                        actual,
                        [
                            view[0] + shift - ex,
                            view[1] - ey,
                            view[2] + shift + ex,
                            view[3] + ey,
                        ],
                    )
                })
            });
        }
    }
}

/// Returns a low word such that `oy + (hi + lo)`, evaluated in f64 as the
/// planner and the df64 shader reconstruct it, does not cross either cap.
fn clamp_low_to_cap(oy: f64, hi: f32, mut lo: f32) -> f32 {
    for _ in 0..8 {
        let y = oy + (f64::from(hi) + f64::from(lo));
        let excess = if y > CAP {
            y - CAP
        } else if y < -CAP {
            y + CAP
        } else {
            return lo;
        };
        // Remove the f64 excess, rounded towards the inside, and always make
        // progress by at least one low-word ULP.
        let target = f64::from(lo) - excess;
        let mut next = target as f32;
        if excess > 0. && f64::from(next) > target {
            next = next.next_down();
        } else if excess < 0. && f64::from(next) < target {
            next = next.next_up();
        }
        lo = match (next == lo, excess > 0.) {
            (true, true) => lo.next_down(),
            (true, false) => lo.next_up(),
            (false, _) => next,
        };
    }
    debug_assert!((oy + (f64::from(hi) + f64::from(lo))).abs() <= CAP);
    lo
}

fn beyond_cap(samples: impl Iterator<Item = Sample> + Clone) -> bool {
    // At an exact pole the transform is undefined. The surrounding finite probes
    // determine which side of the display cap contains the cell.
    [1., -1.].into_iter().any(|sign| {
        samples
            .clone()
            .filter_map(|p| p.world)
            .all(|p| sign * p[1] > CAP)
    })
}
fn side(s: Sample) -> i8 {
    match s.world {
        None => 2,
        Some([_, y]) if y > CAP => 1,
        Some([_, y]) if y < -CAP => -1,
        _ => 0,
    }
}

// Separating axes of the rectangle and triangle. Includes the case where all
// three vertices are outside and the entire camera is inside the triangle.
fn triangle_intersects(t: [Point; 3], b: Bounds) -> bool {
    for i in 0..2 {
        if t.iter().all(|p| p[i] < b[i]) || t.iter().all(|p| p[i] > b[i + 2]) {
            return false;
        }
    }
    let rect = corners(b);
    for i in 0..3 {
        let a = t[i];
        let p = t[(i + 1) % 3];
        let cross = |q: Point| (p[0] - a[0]) * (q[1] - a[1]) - (p[1] - a[1]) * (q[0] - a[0]);
        let inside = cross(t[(i + 2) % 3]);
        if rect.iter().all(|&q| cross(q) * inside < 0.) {
            return false;
        }
    }
    true
}

pub(super) enum Domain {
    /// A regular grid whose tiles take the nearest point of a world-space
    /// lattice with this power-of-two step to their projected centers as
    /// origin (see [`anchor`]). Tiles in one anchor cell (typically the whole
    /// IFD) share an origin, so their seam vertices pack bit-identically. One
    /// origin per IFD would also differ between same-grid scenes of different
    /// extent, whose coincident tiles then lose the bit-identical packing that
    /// exact witnesses and resident proofs need. A world lattice keeps both:
    /// only seams on an anchor cell boundary remain barriers. [`build`]
    /// retries a tile with [`Domain::Local`] when its anchor costs shader
    /// precision.
    Regular(f64),
    /// A regular grid tile with its own origin.
    Local(Point),
    Seam(Point),
    Ring(ring::PolarRing),
}

impl Domain {
    fn is_regular(&self) -> bool {
        matches!(self, Self::Regular(_) | Self::Local(_))
    }

    /// Adaptive cells on one origin for the IFD, for a regular grid that its
    /// finest uniform subdivision leaves inaccurate.
    pub(super) fn refined(&self, proj: &Projection) -> Option<Self> {
        let [_, _, w, h] = proj.rect();
        self.is_regular()
            .then(|| proj.forward([w * 0.5, h * 0.5]))?
            .map(|p| Self::Seam(seam_origin(p)))
    }

    pub(super) fn for_ifd(proj: &Projection) -> Self {
        let [_, _, w, h] = proj.rect();
        // A common origin makes the packed offsets of shared vertices identical
        // across tile boundaries on each unwrapped chart.
        if let Some(ring) = ring::PolarRing::for_ifd(proj) {
            return Self::Ring(ring);
        }
        let [x, y] = proj.forward([w * 0.5, h * 0.5]).unwrap_or([0., 0.]);
        let center = seam_origin([x, y]);
        // Choose one mode for the IFD so both sides of a TIFF tile boundary
        // use the same edge rule, including partial-width/height tiles.
        let mut previous_copy = None;
        let mut span = EMPTY;
        for j in 0..=2 {
            for i in 0..=2 {
                let Some(p) = proj.forward([w * f64::from(i) / 2., h * f64::from(j) / 2.]) else {
                    return Self::Seam(center);
                };
                let copy = ((p[0] + CAP) / WORLD).floor();
                extend(&mut span, p);
                if p[1].abs() >= CAP
                    || previous_copy.is_some_and(|k| k != copy)
                    || span[2] - span[0] >= CAP
                {
                    return Self::Seam(center);
                }
                previous_copy = Some(copy);
            }
        }
        // Size anchor cells from the world size of one tile, per axis, so
        // scenes on the same pixel/tile grid choose the same lattice whatever
        // their extent or aspect ratio.
        let tile_x = (span[2] - span[0]) * (f64::from(proj.ifd.tile_width) / w).min(1.);
        let tile_y = (span[3] - span[1]) * (f64::from(proj.ifd.tile_height) / h).min(1.);
        let tile = tile_x.max(tile_y);
        Self::Regular(2f64.powi((ANCHOR_TILES * tile).max(1.).log2().ceil() as i32))
    }
}

/// Positive zero, so equal origins have equal bits.
fn canonical(p: Point) -> Point {
    p.map(|v| v + 0.)
}

/// The nearest anchor lattice point to a tile center. Exact: `step` is a power
/// of two. The step depends only on the grid and the point on its world
/// position, so coincident tiles of same-grid scenes share origins. Packing
/// keeps a 48-bit significand of each origin-relative offset; the planner's
/// error probes measure the remainder against fresh projections.
fn anchor(p: Point, step: f64) -> Point {
    canonical(p.map(|v| (v / step).round() * step))
}

/// The projected center of the tile (or its first projectable corner).
fn local_origin(proj: &Projection, tile: NativeTileSpec) -> Point {
    let r = tile.valid_rect;
    let (w, h) = (f64::from(r.width()), f64::from(r.height()));
    canonical(
        [[w * 0.5, h * 0.5], [0., 0.], [w, 0.], [0., h], [w, h]]
            .into_iter()
            .find_map(|p| proj.forward([p[0] + f64::from(r.x0), p[1] + f64::from(r.y0)]))
            .unwrap_or([0., 0.]),
    )
}

// Keep offsets local while making the nearer cap exactly representable in f32.
fn seam_origin([x, y]: Point) -> Point {
    let cap = CAP.copysign(y);
    [x, cap - f64::from((cap - y.clamp(-CAP, CAP)) as f32)]
}

// With this origin the distant cap uses an exactly representable world-sized
// f32 offset, and the nearby cap needs only a sub-metre offset.
fn two_cap_origin(y: f64) -> f64 {
    (f64::from(WORLD as f32) - CAP).copysign(y)
}

/// Tessellate one tile, falling back from `domain` to adaptive seam charts
/// until one holds. Returns the mesh and its subdivision-selection error.
pub(super) fn build(
    proj: &Projection,
    tile: NativeTileSpec,
    domain: &Domain,
    config: MeshConfig,
) -> Result<Option<(TileMesh, f64)>, PlanError> {
    build_gated(proj, tile, domain, config, SHARED_ORIGIN_MAX_SHADER_PX)
}

/// [`build`] with the shared-origin precision gate at `limit` pixels.
fn build_gated(
    proj: &Projection,
    tile: NativeTileSpec,
    domain: &Domain,
    config: MeshConfig,
    limit: f64,
) -> Result<Option<(TileMesh, f64)>, PlanError> {
    let (mesh, rendered_error) = build_at(proj, tile, domain, config)?;
    // Neither the f32 hi/lo split nor TwoSum can recover bits lost far from a
    // shared origin: at extreme zoom the rendered position could drift from
    // the fresh projection. Such a tile keeps a local origin, and its seams
    // stay barriers. (The anchor's offset bound keeps this a safety net.)
    if let (Domain::Regular(step), Some((m, _))) = (domain, &mesh)
        && rendered_error > limit
    {
        let local = local_origin(proj, tile);
        // Not after a chart-discontinuity (Seam) rebuild.
        if m.origin.map(f64::to_bits) == anchor(local, *step).map(f64::to_bits) {
            return Ok(build_at(proj, tile, &Domain::Local(local), config)?.0);
        }
    }
    Ok(mesh)
}

/// Build one tile, also returning its largest visible rendered position error
/// (packing + df64 shader) against the fresh projection at the packed UVs.
fn build_at(
    proj: &Projection,
    tile: NativeTileSpec,
    domain: &Domain,
    config: MeshConfig,
) -> Result<(Option<(TileMesh, f64)>, f64), PlanError> {
    let mut fallback = None;
    loop {
        let current = fallback.as_ref().unwrap_or(domain);
        let mut b = Builder::new(proj, tile, current, config);
        let origin = b.draft.origin;
        // Chart discontinuities and cap crossings keep tile-local origins.
        let local = || match current {
            Domain::Regular(_) => local_origin(proj, tile),
            _ => origin,
        };
        b.check_work()?;
        let next = match (
            b.tessellate(current).and_then(|()| b.refine(u64::MAX)),
            current,
        ) {
            // A regular grid fits in u16 even at n=32. Its only geometry
            // limit here is a chart discontinuity found by the probes.
            (Err(PlanError::GeometryLimit), Domain::Regular(_) | Domain::Local(_)) => {
                seam_origin(local())
            }
            (Err(err), _) => return Err(err),
            (Ok(()), _) => {
                b.flush_perimeter();
                if !b.rebase_caps || matches!(current, Domain::Ring(_)) {
                    let rendered = b.draft.origin_error;
                    return Ok((b.finish(), rendered));
                }
                let [x, y] = local();
                let rebased = [x, two_cap_origin(y)];
                // Rebasing is idempotent: retrying the same chart cannot help.
                if matches!(current, Domain::Seam(_)) && rebased == origin {
                    return Err(PlanError::GeometryLimit);
                }
                rebased
            }
        };
        fallback = Some(Domain::Seam(next));
    }
}

/// A guarded tessellation between two steps.
pub(super) struct Paused {
    draft: MeshDraft,
    vertices: Table,
    samples: Table,
    pending: Vec<([Sample; 3], u8)>,
    visible: bool,
}

/// Tessellate only what `guard` can show of one tile, adaptively, and pause at `pause`
/// projections. The result stands once `paused` is empty.
pub(super) fn build_guarded(
    proj: &Projection,
    tile: NativeTileSpec,
    config: MeshConfig,
    guard: &[Bounds],
    pause: u64,
    paused: &mut Option<Paused>,
) -> Result<Option<(TileMesh, f64)>, PlanError> {
    // Either cap may be in view, so no chart needs a second attempt.
    let [x, y] = local_origin(proj, tile);
    let domain = Domain::Seam([x, two_cap_origin(y)]);
    let mut b = Builder::new(proj, tile, &domain, config);
    b.guard = guard;
    if let Some(p) = paused.take() {
        b.draft = p.draft;
        b.vertices = p.vertices;
        b.samples = p.samples;
        b.pending = p.pending;
        b.visible = p.visible;
    } else {
        b.tessellate(&domain)?;
    }
    b.refine(pause)?;
    if b.pending.is_empty() {
        return Ok(b.finish());
    }
    *paused = Some(Paused {
        draft: b.draft,
        vertices: b.vertices,
        samples: b.samples,
        pending: b.pending,
        visible: b.visible,
    });
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::Rect;

    #[test]
    fn low_word_clamp_keeps_reconstructed_cap_vertices_inside() {
        let mut moved = 0;
        for oy in [
            0.,
            1.,
            -12_345.678_9,
            CAP * 0.5,
            -CAP * 0.75,
            CAP - 0.1,
            f64::from(WORLD as f32) - CAP,
            two_cap_origin(-1.),
            seam_origin([0., CAP - 7_777.])[1],
        ] {
            for target in [CAP, -CAP] {
                for nudge in [0., 1e-9, -1e-9, 1e-6] {
                    let d = target - oy + nudge;
                    let hi = d as f32;
                    let raw = (d - f64::from(hi)) as f32;
                    let lo = clamp_low_to_cap(oy, hi, raw);
                    moved += usize::from(lo != raw);
                    let y = oy + (f64::from(hi) + f64::from(lo));
                    assert!(y.abs() <= CAP, "{oy} {target} {nudge}: {y}");
                    // The low word only absorbs rounding, never a visible shift.
                    assert!((y - target).abs() <= 1e-3 + nudge.abs());
                }
            }
        }
        assert!(moved > 0);
    }

    /// Run `f` on the 512 px tiles of a fixture IFD re-registered in `src`
    /// with pixel size `res` (degrees or metres) and north-west corner `corner`.
    fn with_ifd<R>(src: CrsModel, corner: Point, res: f64, f: impl FnOnce(&Projection) -> R) -> R {
        with_grid(src, corner, res, None, f)
    }

    /// [`with_ifd`], optionally resized to `[width, height, tile_width, tile_height]`.
    fn with_grid<R>(
        src: CrsModel,
        corner: Point,
        res: f64,
        size: Option<[u32; 4]>,
        f: impl FnOnce(&Projection) -> R,
    ) -> R {
        let mut cog = rg_format::parse_cog(include_bytes!(
            "../../../js/demo/fixtures/svalbard_deflate_3413.tif"
        ))
        .unwrap();
        let ifd = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
        if let Some([w, h, tw, th]) = size {
            (ifd.width, ifd.height, ifd.tile_width, ifd.tile_height) = (w, h, tw, th);
            ifd.tiles_across = w.div_ceil(tw);
            ifd.tiles_down = h.div_ceil(th);
        }
        ifd.pixel_to_crs = rg_core::Affine2D::from_gdal([corner[0], res, 0., corner[1], 0., -res]);
        ifd.crs_to_pixel = ifd.pixel_to_crs.invert().unwrap();
        let cog = SourceIndex::Tiff(cog);
        let grids = SourceGrids::new(&cog);
        let points = Cell::new(0);
        f(&Projection {
            src: Cow::Owned(src),
            ifd: cog.level(0).unwrap(),
            grid: Cow::Borrowed(grids.get(0).unwrap()),
            points: &points,
        })
    }

    fn spec(proj: &Projection, tx: u32, ty: u32) -> NativeTileSpec {
        let (tw, th) = (proj.ifd.tile_width, proj.ifd.tile_height);
        NativeTileSpec {
            tx,
            ty,
            tile_id: 0,
            primary_ifd: 0,
            valid_rect: Rect::new(
                tx * tw,
                ty * th,
                ((tx + 1) * tw).min(proj.ifd.width),
                ((ty + 1) * th).min(proj.ifd.height),
            ),
        }
    }

    fn config(camera: Camera3857, pieces: &[Bounds]) -> MeshConfig<'_> {
        MeshConfig {
            cells: 8,
            role: MeshLevel::Fine,
            refine_perimeter: false,
            camera,
            pieces,
            max_points: u64::MAX,
        }
    }

    fn mesh_of(
        proj: &Projection,
        tile: NativeTileSpec,
        domain: &Domain,
        camera: Camera3857,
        pieces: &[Bounds],
    ) -> TileMesh {
        build(proj, tile, domain, config(camera, pieces))
            .unwrap()
            .unwrap()
            .0
    }

    // Adjacent tiles of a regular IFD in one anchor cell share its origin, so
    // a seam vertex packs to the same (origin, hi, lo) bits on both sides even
    // on a nonlinear chart, and the oppositely wound seam edges cancel exactly.
    #[test]
    fn adjacent_regular_tiles_pack_bit_identical_seam_vertices() {
        with_ifd(CrsModel::WGS84, [9.5, 60.5], 1e-4, |proj| {
            let domain = Domain::for_ifd(proj);
            let Domain::Regular(step) = domain else {
                panic!("expected a regular domain");
            };
            // Cells of at least 64 tiles: here the whole IFD shares one anchor.
            let tile_span = 512. * 1e-4 * WORLD / 360. / 60.5f64.to_radians().cos();
            assert!(step >= 64. * tile_span && step < 128. * tile_span);
            let [left, right] = [0, 1].map(|tx| {
                let tile = spec(proj, tx, 0);
                let r = tile.valid_rect;
                let a = proj.forward([f64::from(r.x0), f64::from(r.y0)]).unwrap();
                let b = proj.forward([f64::from(r.x1), f64::from(r.y1)]).unwrap();
                let camera = Camera3857 {
                    bounds: [
                        a[0].min(b[0]),
                        a[1].min(b[1]),
                        a[0].max(b[0]),
                        a[1].max(b[1]),
                    ],
                    width: 512,
                    height: 512,
                };
                mesh_of(proj, tile, &domain, camera, &[camera.bounds])
            });
            assert_eq!(left.topology, MeshTopology::SharedGrid(8));
            let shared = anchor(local_origin(proj, left.tile), step);
            assert_eq!(left.origin.map(f64::to_bits), shared.map(f64::to_bits));
            assert_eq!(
                left.origin.map(f64::to_bits),
                right.origin.map(f64::to_bits)
            );
            let width = left.tile.valid_rect.width() as f32;
            let word = |v: &MeshVertex| [v.off_hi, v.off_lo].map(|w| w.map(f32::to_bits));
            let seam = |m: &TileMesh, u: f32| -> Vec<_> {
                m.vertices
                    .iter()
                    .filter(|v| v.px[0] == u)
                    .map(|v| (v.px[1].to_bits(), word(v)))
                    .collect()
            };
            let (a, b) = (seam(&left, width), seam(&right, 0.));
            assert_eq!(a.len(), 9);
            assert_eq!(a, b);
        });
    }

    // Anchors are a function of world position: the same tile of a scene on
    // the same (exactly representable) grid but a different extent packs
    // identically, as exact witnesses and resident proofs require.
    #[test]
    fn coincident_tiles_of_shifted_same_grid_scenes_pack_identically() {
        let res = 2f64.powi(-13);
        let mesh = |corner: f64, tx: u32| {
            with_ifd(CrsModel::WGS84, [corner, 60.5], res, |proj| {
                let domain = Domain::for_ifd(proj);
                let tile = spec(proj, tx, 0);
                let a = proj.forward([f64::from(tile.valid_rect.x0), 0.]).unwrap();
                let camera = Camera3857 {
                    bounds: [a[0], a[1] - 1000., a[0] + 1000., a[1]],
                    width: 256,
                    height: 256,
                };
                let m = mesh_of(proj, tile, &domain, camera, &[camera.bounds]);
                (m.origin.map(f64::to_bits), m.vertices)
            })
        };
        // The second scene starts one 512 px tile further east.
        assert_eq!(mesh(9.5, 1), mesh(9.5 + 512. * res, 0));
    }

    // The precision gate: a tile whose shared anchor costs more shader error
    // than the limit is rebuilt around its own projected center, keeping its
    // shared index grid. A typical anchor costs nothing measurable.
    #[test]
    fn a_shared_anchor_over_the_precision_gate_falls_back_to_the_tile_center() {
        with_ifd(CrsModel::WEB_MERCATOR, [1000.3, 1000.7], 1e-3, |proj| {
            let tile = spec(proj, 0, 0);
            let center = local_origin(proj, tile);
            let [cx, cy] = [center[0] + 0.0123, center[1] - 0.0321];
            let camera = Camera3857 {
                bounds: [cx - 5e-5, cy - 5e-5, cx + 5e-5, cy + 5e-5],
                width: 1000,
                height: 1000,
            };
            let step = 2f64.powi(10);
            let shared = anchor(center, step);
            assert_ne!(shared, center);
            let domain = Domain::Regular(step);
            let pieces = [camera.bounds];
            let (_, error) = build_at(proj, tile, &domain, config(camera, &pieces)).unwrap();
            assert!(
                error > 0. && error <= SHARED_ORIGIN_MAX_SHADER_PX,
                "{error}"
            );
            let gated = |limit| {
                build_gated(proj, tile, &domain, config(camera, &pieces), limit)
                    .unwrap()
                    .unwrap()
                    .0
            };
            assert_eq!(gated(SHARED_ORIGIN_MAX_SHADER_PX).origin, shared);
            let fallback = gated(error / 2.);
            assert_eq!(fallback.origin.map(f64::to_bits), center.map(f64::to_bits));
            assert_eq!(fallback.topology, MeshTopology::SharedGrid(8));
            assert!(fallback.error.is_finite());
        });
    }

    // O = 0, C = 2^22 + 3/16, P = C + 2^-28. The f32 hi/lo split of P - O
    // keeps 48 bits, so the packed vertex misses the fresh projection by up to
    // 2^-27 m. The view is centred on the f32-exact C, so df64 shader rounding
    // against the packed vertices is negligible and a gate on shader error
    // alone would keep the shared origin.
    #[test]
    fn packing_error_alone_triggers_the_local_origin_fallback() {
        let c = 2f64.powi(22) + 3. / 16.;
        // n = 8 grid vertices lie on 64 px multiples: the first is P.
        let res = 2f64.powi(-34);
        with_ifd(CrsModel::WEB_MERCATOR, [c, 1.], res, |proj| {
            let tile = spec(proj, 0, 0);
            // Every pixel edge is exactly representable in f64 here.
            let p = proj.forward([64., 0.]).unwrap()[0];
            assert_eq!(p, c + 2f64.powi(-28));
            let hi = p as f32;
            assert_ne!(f64::from(hi) + f64::from((p - f64::from(hi)) as f32), p);
            let step = 2f64.powi(30);
            let domain = Domain::Regular(step);
            assert_eq!(anchor(local_origin(proj, tile), step), [0., 0.]);
            let side = 2f64.powi(-20);
            let camera = Camera3857 {
                bounds: [c - side, 1. - side, c + side, 1. + side],
                width: 1024,
                height: 1024,
            };
            let pieces = [camera.bounds];
            let mut b = Builder::new(proj, tile, &domain, config(camera, &pieces));
            let s = b.sample([64., 64.]);
            let i = b.vertex(s, s.world.unwrap()[0]).unwrap();
            let px = camera.resolution();
            let w = b.world_of(i);
            let packing =
                ((w[0] - s.world.unwrap()[0]) / px[0]).hypot((w[1] - s.world.unwrap()[1]) / px[1]);
            assert!(packing > SHARED_ORIGIN_MAX_SHADER_PX, "{packing}");

            // The df64 shader error against the packed mesh stays under the gate ...
            let shader = {
                let mut b = Builder::new(proj, tile, &domain, config(camera, &pieces));
                let corners = [[0., 0.], [64., 0.], [0., 64.]].map(|uv| b.sample(uv));
                let r = corners[0].world.unwrap()[0];
                let idx = corners.map(|p| b.vertex(p, r).unwrap());
                let actual = idx.map(|i| b.world_of(i));
                let mut bounds = EMPTY;
                for p in actual {
                    extend(&mut bounds, p);
                }
                b.shader_error(idx, actual, bounds)
            };
            assert!(shader <= SHARED_ORIGIN_MAX_SHADER_PX, "{shader}");
            // ... but the rendered error against the fresh projection does not.
            let (shared, rendered) =
                build_at(proj, tile, &domain, config(camera, &pieces)).unwrap();
            assert_eq!(shared.unwrap().0.origin, [0., 0.]);
            assert!(rendered > SHARED_ORIGIN_MAX_SHADER_PX, "{rendered}");
            let m = mesh_of(proj, tile, &domain, camera, &pieces);
            let center = local_origin(proj, tile);
            assert_ne!(center, [0., 0.]);
            assert_eq!(m.origin.map(f64::to_bits), center.map(f64::to_bits));
            assert_eq!(m.topology, MeshTopology::SharedGrid(8));
            // The local origin removes the packing error.
            let (_, local) =
                build_at(proj, tile, &Domain::Local(center), config(camera, &pieces)).unwrap();
            assert!(local <= SHARED_ORIGIN_MAX_SHADER_PX, "{local}");
        });
    }

    // The anchor step depends only on the world size of one tile, so a
    // 512x512 and a 2048x512 IFD on the same 1 m/px, 256x256-tile grid share
    // a lattice and coincident tiles share their origins and packing.
    #[test]
    fn anchor_step_ignores_scene_extent_and_aspect() {
        let corner = [20_000., 30_000.];
        // The step and the (tile, origin, vertices) of the four top-left tiles.
        let scene = |w: u32| {
            with_grid(
                CrsModel::WEB_MERCATOR,
                corner,
                1.,
                Some([w, 512, 256, 256]),
                |proj| {
                    let domain = Domain::for_ifd(proj);
                    let Domain::Regular(step) = domain else {
                        panic!("expected a regular domain");
                    };
                    let meshes: Vec<_> = [(0, 0), (1, 0), (0, 1), (1, 1)]
                        .into_iter()
                        .map(|(tx, ty)| {
                            let tile = spec(proj, tx, ty);
                            let r = tile.valid_rect;
                            let camera = Camera3857 {
                                bounds: [
                                    corner[0] + f64::from(r.x0),
                                    corner[1] - f64::from(r.y1),
                                    corner[0] + f64::from(r.x1),
                                    corner[1] - f64::from(r.y0),
                                ],
                                width: 256,
                                height: 256,
                            };
                            let m = mesh_of(proj, tile, &domain, camera, &[camera.bounds]);
                            (tx + 2 * ty, m.origin, m.vertices)
                        })
                        .collect();
                    (step, meshes)
                },
            )
        };
        let (square, a) = scene(512);
        let (wide, b) = scene(2048);
        // 64 tiles of 256 m: 16384 m, independent of the 2048 m extent.
        assert_eq!(square, 16384.);
        assert_eq!(wide, square);
        assert_eq!(a[0].1, [16384., 32768.]);
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.map(f64::to_bits), b.1.map(f64::to_bits));
            assert_eq!(a.2, b.2);
        }
    }

    #[test]
    fn adaptive_cells_stop_at_the_projection_limit() {
        // 5,760 km of Lambert conformal Canada at 8 km per camera pixel.
        let src = CrsModel::from_epsg(3979).unwrap();
        with_ifd(src, [-2_600_000., 3_900_000.], 11_250., |proj| {
            let tile = spec(proj, 0, 0);
            let domain = Domain::for_ifd(proj).refined(proj).unwrap();
            let [x, y] = local_origin(proj, tile);
            let half = 512. * 8_000.;
            let camera = Camera3857 {
                bounds: [x - half, y - half, x + half, y + half],
                width: 1024,
                height: 1024,
            };
            let pieces = [camera.bounds];
            let attempt = |max_points| {
                let start = proj.points.get();
                let config = MeshConfig {
                    max_points: start + max_points,
                    ..config(camera, &pieces)
                };
                let mesh = build(proj, tile, &domain, config).map(|m| m.unwrap().0);
                (mesh, proj.points.get() - start)
            };
            let (mesh, needed) = attempt(1 << 40);
            assert!(mesh.is_ok() && needed > 20_000, "{needed}");
            let (mesh, spent) = attempt(5_000);
            assert!(matches!(mesh, Err(PlanError::GeometryLimit)));
            // One more triangle's probes at most.
            assert!((5_000..5_100).contains(&spent), "{spent}");
        });
    }

    #[test]
    fn uniform_grids_and_rings_stop_at_the_projection_limit() {
        for (epsg, corner, res, cells, ring) in [
            (32633, [300_000., 4_230_000.], 450., 32, false),
            (3413, [-3_850_000., 5_850_000.], 25_000., 8, true),
        ] {
            let src = CrsModel::from_epsg(epsg).unwrap();
            with_ifd(src, corner, res, |proj| {
                let domain = Domain::for_ifd(proj);
                assert_eq!(matches!(domain, Domain::Ring(_)), ring);
                let tile = spec(proj, 0, 0);
                let [x, y] = local_origin(proj, tile);
                let half = 512. * res;
                let camera = Camera3857 {
                    bounds: [x - half, y - half, x + half, y + half],
                    width: 1024,
                    height: 1024,
                };
                let pieces = [camera.bounds];
                let attempt = |max_points| {
                    let start = proj.points.get();
                    let config = MeshConfig {
                        cells,
                        max_points: start + max_points,
                        ..config(camera, &pieces)
                    };
                    let mesh = build(proj, tile, &domain, config);
                    (mesh.map(|m| m.unwrap().0), proj.points.get() - start)
                };
                let (mesh, needed) = attempt(1 << 40);
                assert!(mesh.is_ok() && needed > 6_000, "{needed}");
                let (mesh, spent) = attempt(1_500);
                assert!(matches!(mesh, Err(PlanError::GeometryLimit)));
                // One more triangle's probes at most.
                assert!(spent < 1_600, "{epsg}: {spent} of {needed}");
            });
        }
    }

    #[test]
    fn projection_limit_leaves_room_for_a_tiled_antimeridian_raster() {
        // Australia to beyond the antimeridian: every tile is adaptive.
        let size = [16_384, 14_895, 256, 256];
        let src = CrsModel::from_epsg(3577).unwrap();
        let res = 11_000_000. / 16_384.;
        with_grid(src, [-5_000_000., 1_000_000.], res, Some(size), |proj| {
            let domain = Domain::for_ifd(proj);
            assert!(matches!(domain, Domain::Seam(_)));
            let camera = Camera3857 {
                bounds: [-97_000_000., -75_000_000., 128_000_000., 66_000_000.],
                width: 2880,
                height: 1800,
            };
            let pieces = camera.pieces().unwrap();
            // Every tenth tile each way, at each tessellation the level tries.
            for (ty, tx) in (0..59)
                .step_by(10)
                .flat_map(|y| (0..64).step_by(10).map(move |x| (y, x)))
            {
                for cells in [8, 16, 32] {
                    let config = MeshConfig {
                        cells,
                        ..config(camera, &pieces)
                    };
                    build(proj, spec(proj, tx, ty), &domain, config).unwrap();
                }
            }
            let level = proj.points.get() * (59 * 64) / (6 * 7);
            assert!(
                (1 << 26..crate::scene::MAX_SCENE_POINTS).contains(&level),
                "{level}"
            );
        });
    }

    #[test]
    fn capped_perimeter_keeps_triangle_and_reports_measured_error() {
        let cog = rg_format::parse_cog(include_bytes!(
            "../../../js/demo/fixtures/svalbard_deflate_3413.tif"
        ))
        .unwrap();
        let cog = SourceIndex::Tiff(cog);
        let grids = SourceGrids::new(&cog);
        let src = crs_from_geo_keys(cog.geo_keys()).unwrap();
        let points = Cell::new(0);
        let proj = Projection {
            src: Cow::Borrowed(&src),
            ifd: cog.level(0).unwrap(),
            grid: Cow::Borrowed(grids.get(0).unwrap()),
            points: &points,
        };
        let tile = NativeTileSpec {
            tx: 0,
            ty: 0,
            tile_id: 0,
            primary_ifd: 0,
            valid_rect: Rect::new(0, 0, 512, 512),
        };
        for full in [false, true] {
            let camera = Camera3857 {
                bounds: [0., 0., 1., 1.],
                width: 100,
                height: 100,
            };
            let config = MeshConfig {
                cells: 8,
                role: MeshLevel::Fine,
                refine_perimeter: true,
                camera,
                pieces: &[],
                max_points: u64::MAX,
            };
            let mut b = Builder::new(
                &proj,
                tile,
                &Domain::Local(local_origin(&proj, tile)),
                config,
            );
            let corners = [[0., 0.], [512., 0.], [128., 128.]].map(|uv| b.sample(uv));
            let reference_x = corners[0].world.unwrap()[0];
            let indices = corners.map(|p| b.vertex(p, reference_x).unwrap());
            if full {
                b.draft.vertices.resize(
                    usize::from(u16::MAX),
                    MeshVertex {
                        off_hi: [0.; 2],
                        off_lo: [0.; 2],
                        px: [0.; 2],
                    },
                );
            }
            let count = b.draft.vertices.len();
            b.refine_edge(
                Face {
                    corners,
                    oracle: corners,
                    indices,
                    reference_x,
                },
                if full { 0 } else { 24 },
            );
            assert_eq!(b.draft.vertices.len(), count);
            assert_eq!(b.draft.indices, indices);
            let midpoint = proj.forward([256., 0.]).unwrap();
            let chord = mix(corners[0].world.unwrap(), corners[1].world.unwrap(), 0.5);
            let error =
                (midpoint[0] - chord[0]).hypot(midpoint[1] - chord[1]) / camera.resolution()[0];
            assert!(error > 0.25);
            assert!(b.draft.error + 1e-6 >= error && b.draft.error.is_finite());
            assert_eq!(b.draft.refinement_error, 0.);
        }
    }
}
