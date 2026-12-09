//! Piecewise-linear interpolation of TIFF pixel edges. All error probes compare
//! the split offsets consumed by GL against a fresh f64 projection.
use super::*;

mod adaptive;
mod ring;
pub(super) use ring::polar_mercator;

// Leave headroom below 0.25 px for f32 UVs and off-probe extrema.
pub(super) const TARGET_ERROR_PX: f64 = 0.19;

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
    /// FNV-1a over the wire representation of the geometry.
    fn of(origin: Point, vertices: &[MeshVertex], indices: &[u16]) -> Self {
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

/// How the renderer obtains a tile's index buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshTopology {
    /// Row-major grid of this dimension, sharing one index buffer per size.
    SharedGrid(u8),
    /// Per-tile indices, cached under their content key.
    Explicit(GeometryKey),
}

impl MeshTopology {
    /// The manifest record word on which `gl_native.js` keys its geometry cache.
    pub fn to_wire(&self) -> u32 {
        match *self {
            Self::SharedGrid(n) => u32::from(n),
            Self::Explicit(key) => key.0,
        }
    }
}

/// Geometry for one physical TIFF tile at the selected subdivision level.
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
    pub(super) covers_tile: bool,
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
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for v in &vertices {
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
        Self {
            tile,
            level,
            topology: MeshTopology::SharedGrid(1),
            origin,
            bounds,
            vertices,
            indices,
            error: 0.,
            covers_tile: true,
        }
    }

    /// The f64 Mercator position the df64 vertex shader reconstructs.
    pub fn position(&self, v: MeshVertex) -> [f64; 2] {
        let [dx, dy] = v.offset();
        [self.origin[0] + dx, self.origin[1] + dy]
    }

    // Conservative for regular grids whose index buffer is shared in WebGL.
    pub fn gpu_bytes(&self) -> u64 {
        let r = self.tile.valid_rect;
        (u64::from(r.width()) + 2)
            * (u64::from(r.height()) + 2)
            * PixelFormat::R32ui.bytes_per_pixel() as u64
            + (self.vertices.len() * size_of::<MeshVertex>()) as u64
            + self.indices.len() as u64 * 2
    }
}

#[derive(Clone, Copy)]
struct Sample {
    uv: Point,
    world: Option<Point>,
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
    covers_tile: bool,
}

struct Builder<'a, 'b> {
    proj: &'a Projection<'b>,
    config: MeshConfig<'a>,
    draft: MeshDraft,
    /// Grid dimension while the geometry can still use the shared index buffer.
    shared_grid: Option<u8>,
    vertices: BTreeMap<(u64, u64, i32), u16>,
    samples: BTreeMap<(u64, u64), Sample>,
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
        let r = tile.valid_rect;
        let (w, h) = (f64::from(r.width()), f64::from(r.height()));
        let origin = match domain {
            Domain::Seam(origin) => *origin,
            Domain::Ring(ring) => [0., two_cap_origin(ring.cap_y)],
            Domain::Regular(step) => [[w * 0.5, h * 0.5], [0., 0.], [w, 0.], [0., h], [w, h]]
                .into_iter()
                .find_map(|p| proj.forward([p[0] + f64::from(r.x0), p[1] + f64::from(r.y0)]))
                .unwrap_or([0., 0.])
                .map(|v| snap(v, *step)),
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
                covers_tile: true,
            },
            shared_grid: matches!(domain, Domain::Regular(_)).then_some(config.cells),
            vertices: BTreeMap::new(),
            samples: BTreeMap::new(),
            resolution,
            visible: false,
            rebase_caps: false,
            // Keep substantial zoom headroom when reusing this mesh between manifests.
            perimeter_tolerance: (0.0001 * resolution[0].min(resolution[1])).max(0.0002),
            perimeter: Vec::new(),
        }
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
        let mut grid = vec![];
        for y in 0..=n {
            for x in 0..=n {
                let p = self.sample([
                    w * f64::from(x) / f64::from(n),
                    h * f64::from(y) / f64::from(n),
                ]);
                // Preseed ordinary grids in row-major order to share a GL index buffer.
                if matches!(domain, Domain::Regular(_)) && side(p) == 0 {
                    self.vertex(p, origin_x)?;
                }
                grid.push(p);
            }
        }
        let n = usize::from(n);
        let stride = n + 1;
        for y in 0..n {
            for x in 0..n {
                let i = y * stride + x;
                let c = [grid[i], grid[i + 1], grid[i + stride + 1], grid[i + stride]];
                for t in [[c[0], c[1], c[2]], [c[0], c[2], c[3]]] {
                    if matches!(domain, Domain::Seam(_)) {
                        self.adaptive(t, 0)?;
                    } else {
                        self.triangle(t)?;
                    }
                }
            }
        }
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
            covers_tile,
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
            covers_tile,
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
        *self
            .samples
            .entry((uv[0].to_bits(), uv[1].to_bits()))
            .or_insert_with(|| Self::project(self.proj, self.draft.tile, uv))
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
        let key = (p.uv[0].to_bits(), p.uv[1].to_bits(), k);
        if let Some(&i) = self.vertices.get(&key) {
            return Ok(i);
        }
        // WebGL2 reserves the all-ones index for fixed primitive restart.
        if self.draft.vertices.len() >= usize::from(u16::MAX) {
            return Err(PlanError::GeometryLimit);
        }
        let i = self.draft.vertices.len() as u16;
        self.vertices.insert(key, i);
        let oy = self.draft.origin[1];
        // Tiles of a regular IFD have different origins, all on a common dyadic
        // grid. Wherever a coordinate's f64 ULP is at least that step, its
        // offset is exact in f64 and in hi + lo, so a shared vertex
        // reconstructs to the same f64 point in every incident tile.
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
    fn shader_error(&self, idx: [u16; 3], actual: [Point; 3], bounds: Bounds) -> f64 {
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
            let ideal = actual.map(|p| {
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
        let oracle = if p.uv == uv && !p.world.is_some_and(|q| q[1].abs() == CAP) {
            p
        } else {
            self.sample(uv)
        };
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
            self.draft.covers_tile = false;
            return Ok(());
        }
        let ref_x = center.world.map_or(self.draft.origin[0], |p| {
            wrap_near(p[0], self.draft.origin[0], WORLD)
        });
        let valid = probes.clone().all(|p| p.world.is_some());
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
        error += self.shader_error(idx, actual, bounds);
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
    /// Per-tile origins on a dyadic grid with this step, shared by the IFD.
    Regular(f64),
    Seam(Point),
    Ring(ring::PolarRing),
}

impl Domain {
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
        // A vertex is offset only from the origins of its incident tiles. Bound
        // that by eight tile spans of the sampled extent, so 47 fraction bits
        // fit the 48-bit hi + lo pair. Only origins are rounded to this step.
        let tile = (f64::from(proj.ifd.tile_width) / w).max(f64::from(proj.ifd.tile_height) / h);
        let reach = 8. * (span[2] - span[0]).max(span[3] - span[1]) * tile.min(1.);
        Self::Regular(2f64.powi(reach.max(1.).log2().ceil() as i32 - 47))
    }
}

/// Round to a multiple of a power-of-two step.
fn snap(value: f64, step: f64) -> f64 {
    (value / step).round() * step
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
    let mut fallback = None;
    loop {
        let current = fallback.as_ref().unwrap_or(domain);
        let mut b = Builder::new(proj, tile, current, config);
        let origin = b.draft.origin;
        let next = match (b.tessellate(current), current) {
            // A regular grid fits in u16 even at n=32. Its only geometry
            // limit here is a chart discontinuity found by the probes.
            (Err(PlanError::GeometryLimit), Domain::Regular(_)) => seam_origin(origin),
            (Err(err), _) => return Err(err),
            (Ok(()), _) => {
                b.flush_perimeter();
                if !b.rebase_caps || matches!(current, Domain::Ring(_)) {
                    return Ok(b.finish());
                }
                let rebased = [origin[0], two_cap_origin(origin[1])];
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

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::Rect;

    // `gl_native.js` caches geometry by the record's last word, so these bytes
    // are a contract: grid dimension, or a high-bit FNV-1a key of the payload.
    #[test]
    fn manifest_mesh_wire_bytes_are_stable() {
        let tile = NativeTileSpec {
            tile_id: 7,
            primary_ifd: 2,
            tx: 3,
            ty: 4,
            valid_rect: Rect::new(0, 0, 256, 256),
        };
        let vertex = |off_hi, off_lo, px| MeshVertex { off_hi, off_lo, px };
        let vertices = vec![
            vertex([0., 0.], [0., 0.], [0., 0.]),
            vertex([10., 0.], [0.5, 0.], [256., 0.]),
            vertex([0., -10.], [0., -0.25], [0., 256.]),
        ];
        let mut mesh = TileMesh::from_parts(
            tile,
            MeshLevel::Underlay,
            [1000.5, -2000.25],
            vertices,
            vec![0, 1, 2],
        );
        mesh.bounds = [0., -10.25, 10.5, 0.];
        let key = GeometryKey::of(mesh.origin, &mesh.vertices, &mesh.indices);
        for (topology, word) in [
            (MeshTopology::SharedGrid(8), 8_u32),
            (MeshTopology::SharedGrid(16), 16),
            (MeshTopology::SharedGrid(32), 32),
            (MeshTopology::Explicit(key), 0x9140_bbf9),
        ] {
            mesh.topology = topology;
            let view = NativeView {
                tiles: vec![mesh],
                mesh_cells: 16,
                max_err_micro_px: 0,
                row_streaming: true,
                resolved_ifd: 2,
                proj_points: 0,
            };
            let bytes = view.pack();
            let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            let word: String = word.to_le_bytes().map(|b| format!("{b:02x}")).concat();
            let expected = [
                // header
                "010000001000000000000000010000000200000003000000",
                // record: ids and size, origin, ranges, bounds, level, topology
                "070000000200000003000000040000000001000000010000",
                "0000000000448f400000000000419fc0",
                "00000000030000000000000003000000",
                "00000000000024c10000284100000000",
                "01000000",
                &word,
                // vertices
                "000000000000000000000000000000000000000000000000",
                "00002041000000000000003f000000000000804300000000",
                "00000000000020c100000000000080be0000000000008043",
                // indices
                "000001000200",
            ]
            .concat();
            assert_eq!(hex, expected);
            mesh = view.tiles.into_iter().next().unwrap();
        }
    }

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

    #[test]
    fn capped_perimeter_keeps_triangle_and_reports_measured_error() {
        let cog = cogzilla_tiff::parse_cog(include_bytes!(
            "../../../js/demo/fixtures/svalbard_deflate_3413.tif"
        ))
        .unwrap();
        let grids = SourceGrids::new(&cog);
        let src = CrsModel::from_geo_keys(&cog.geo_keys).unwrap();
        let points = Cell::new(0);
        let proj = Projection {
            src: Cow::Borrowed(&src),
            ifd: &cog.ifds[0],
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
            };
            let mut b = Builder::new(&proj, tile, &Domain::Regular(2f64.powi(-20)), config);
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
