//! Piecewise-linear interpolation of TIFF pixel edges. All error probes compare
//! the actual f32 vertex offsets consumed by GL against a fresh f64 projection.
use super::*;

pub struct TileMesh {
    pub tile: NativeTileSpec,
    pub level: MeshLevel,
    pub cells: u32,
    pub origin: Point,
    pub bounds: [f32; 4],
    pub vertices: Vec<[f32; 4]>,
    pub indices: Vec<u16>,
    pub error: f64,
}

impl TileMesh {
    // Conservative for regular grids whose index buffer is shared in WebGL.
    pub fn gpu_bytes(&self) -> u64 {
        let r = self.tile.valid_rect;
        // The renderer stores vertices in an RGBA32F texture. WebGL2 guarantees
        // 2048 texels per row, even for irregular meshes near projection limits.
        let vertices = self.vertices.len() as u64;
        let rows = vertices.div_ceil(2048).max(1);
        (u64::from(r.width()) + 2) * (u64::from(r.height()) + 2) * 8
            + vertices.div_ceil(rows) * rows * 16
            + self.indices.len() as u64 * 2
    }
}

#[derive(Clone, Copy)]
struct Sample {
    uv: Point,
    world: Option<Point>,
}

struct Builder<'a, 'b> {
    proj: &'a Projection<'b>,
    mesh: TileMesh,
    vertices: BTreeMap<(u64, u64, i32), u16>,
    samples: BTreeMap<(u64, u64), Sample>,
    origins: [[Option<Point>; 3]; 3],
    resolution: Point,
    pieces: &'a [Bounds],
    visible: bool,
}

impl Builder<'_, '_> {
    fn sample(&mut self, uv: Point) -> Sample {
        let r = self.mesh.tile.valid_rect;
        *self
            .samples
            .entry((uv[0].to_bits(), uv[1].to_bits()))
            .or_insert_with(|| Sample {
                uv,
                world: self
                    .proj
                    .forward([f64::from(r.x0) + uv[0], f64::from(r.y0) + uv[1]]),
            })
    }
    fn middle(&mut self, a: Sample, b: Sample) -> Sample {
        self.sample(mix(a.uv, b.uv, 0.5))
    }
    /// On a TIFF tile edge all incident tiles choose the same world point.
    /// Round only as far as necessary for the most distant incident origin,
    /// including neighbours outside this viewport. Interior offsets stay local.
    fn packed_offset(&self, world: Point, uv: Point) -> Result<[f32; 2], PlanError> {
        let r = self.mesh.tile.valid_rect;
        let edge = |v, size| {
            if v == 0. {
                -1
            } else if v == f64::from(size) {
                1
            } else {
                0
            }
        };
        let (dx, dy) = (edge(uv[0], r.width()), edge(uv[1], r.height()));
        let origin = self.mesh.origin;
        if dx == 0 && dy == 0 {
            return Ok([(world[0] - origin[0]) as f32, (world[1] - origin[1]) as f32]);
        }
        let mut span = [0f64; 2];
        for j in 0.min(dy)..=0.max(dy) {
            for i in 0.min(dx)..=0.max(dx) {
                if let Some(mut o) = self.origins[(1 + j) as usize][(1 + i) as usize] {
                    o[0] = near(o[0], world[0], WORLD);
                    for axis in 0..2 {
                        span[axis] = span[axis].max((world[axis] - o[axis]).abs());
                    }
                }
            }
        }
        let mut result = [0.; 2];
        for axis in 0..2 {
            let value = snap(world[axis], span[axis], 23);
            result[axis] = (value - origin[axis]) as f32;
            if origin[axis] + f64::from(result[axis]) != value {
                return Err(PlanError::GeometryLimit);
            }
        }
        Ok(result)
    }
    fn vertex(&mut self, p: Sample, reference: f64) -> Result<u16, PlanError> {
        let [x, y] = p.world.unwrap();
        let k = ((reference - x) / WORLD).round() as i32;
        let key = (p.uv[0].to_bits(), p.uv[1].to_bits(), k);
        if let Some(&i) = self.vertices.get(&key) {
            return Ok(i);
        }
        let i = u16::try_from(self.mesh.vertices.len()).map_err(|_| PlanError::GeometryLimit)?;
        self.vertices.insert(key, i);
        let [dx, dy] = self.packed_offset([x + f64::from(k) * WORLD, y], p.uv)?;
        self.mesh
            .vertices
            .push([dx, dy, p.uv[0] as f32, p.uv[1] as f32]);
        let b = &mut self.mesh.bounds;
        b[0] = b[0].min(dx);
        b[1] = b[1].min(dy);
        b[2] = b[2].max(dx);
        b[3] = b[3].max(dy);
        Ok(i)
    }
    fn triangle(&mut self, t: [Sample; 3], depth: u8) -> Result<(), PlanError> {
        let [a, b, c] = t;
        let mid = [self.middle(a, b), self.middle(b, c), self.middle(c, a)];
        let center = self.sample([
            (a.uv[0] + b.uv[0] + c.uv[0]) / 3.,
            (a.uv[1] + b.uv[1] + c.uv[1]) / 3.,
        ]);
        let probes = t.into_iter().chain(mid).chain([center]);
        if beyond_cap(probes.clone()) {
            return Ok(());
        }
        let ref_x = t
            .iter()
            .find_map(|v| v.world)
            .map_or(self.mesh.origin[0], |p| {
                near(p[0], self.mesh.origin[0], WORLD)
            });
        let valid = probes.clone().all(|p| p.world.is_some());
        let mut bounds = EMPTY;
        for p in probes.filter_map(|s| s.world) {
            extend(&mut bounds, [near(p[0], ref_x, WORLD), p[1]]);
        }
        if !valid || bounds[2] - bounds[0] >= CAP {
            if depth >= 8 {
                return Err(PlanError::GeometryLimit);
            }
            let [ab, bc, ca] = mid;
            for sub in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
                self.triangle(sub, depth + 1)?;
            }
            return Ok(());
        }
        let idx = [
            self.vertex(a, ref_x)?,
            self.vertex(b, ref_x)?,
            self.vertex(c, ref_x)?,
        ];
        let actual = idx.map(|i| {
            let v = self.mesh.vertices[usize::from(i)];
            [
                self.mesh.origin[0] + f64::from(v[0]),
                self.mesh.origin[1] + f64::from(v[1]),
            ]
        });
        let mut error = 0f64;
        for (s, w) in [
            (a, [1., 0., 0.]),
            (b, [0., 1., 0.]),
            (c, [0., 0., 1.]),
            (mid[0], [0.5, 0.5, 0.]),
            (mid[1], [0., 0.5, 0.5]),
            (mid[2], [0.5, 0., 0.5]),
            (center, [1. / 3.; 3]),
        ] {
            let exact = s.world.unwrap();
            let interp = |axis: usize| (0..3).map(|j| actual[j][axis] * w[j]).sum::<f64>();
            error = error.max(
                ((near(exact[0], ref_x, WORLD) - interp(0)) / self.resolution[0])
                    .hypot((exact[1] - interp(1)) / self.resolution[1]),
            );
        }
        self.mesh.error = self.mesh.error.max(error);
        self.mesh.indices.extend(idx);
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
            self.visible = self.pieces.iter().any(|&view| {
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
        Ok(())
    }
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

/// Dyadic spacing preserves exact sums when stored relative to different
/// binary-aligned origins. The exponent depends on source geometry, never on a pan.
fn snap(value: f64, span: f64, fraction_bits: i32) -> f64 {
    if span == 0. {
        return value;
    }
    let exponent = ((span.log2().ceil() as i32) - fraction_bits).clamp(-126, 127);
    let step = 2f64.powi(exponent);
    (value / step).round() * step
}

fn tile_origin(proj: &Projection, tx: u32, ty: u32, scene_x: f64) -> Point {
    let ifd = proj.ifd;
    let (x, y) = (tx * ifd.tile_width, ty * ifd.tile_height);
    let (w, h) = (
        f64::from(ifd.tile_width.min(ifd.width - x)),
        f64::from(ifd.tile_height.min(ifd.height - y)),
    );
    let points = [[0.5 * w, 0.5 * h], [0., 0.], [w, 0.], [0., h], [w, h]].map(|p| {
        proj.forward([f64::from(x) + p[0], f64::from(y) + p[1]])
            .map(|q| [near(q[0], scene_x, WORLD), q[1]])
    });
    let center = points.iter().flatten().next().copied().unwrap_or([0., 0.]);
    std::array::from_fn(|axis| {
        let span = points
            .iter()
            .flatten()
            .map(|p| (p[axis] - center[axis]).abs())
            .fold(0., f64::max);
        // Align the origin more coarsely than the offsets' f32 ULP. Even a
        // strong change in scale within a tile leaves room for exact edge offsets.
        snap(center[axis], span, 12)
    })
}

pub(super) fn build(
    proj: &Projection,
    tile: NativeTileSpec,
    n: u32,
    camera: Camera3857,
    pieces: &[Bounds],
) -> Result<Option<TileMesh>, PlanError> {
    let r = tile.valid_rect;
    let (w, h) = (f64::from(r.width()), f64::from(r.height()));
    // Choose a common periodic copy from the scene, including when its center
    // lies near the antimeridian. Meshes with the same source and cell count
    // therefore pack identically on every pan.
    let scene_x = proj
        .forward([
            f64::from(proj.ifd.width) * 0.5,
            f64::from(proj.ifd.height) * 0.5,
        ])
        .map_or(0., |p| p[0]);
    let origins = std::array::from_fn(|j| {
        std::array::from_fn(|i| {
            let x = tile.tx.checked_add_signed(i as i32 - 1)?;
            let y = tile.ty.checked_add_signed(j as i32 - 1)?;
            (x < proj.ifd.tiles_across && y < proj.ifd.tiles_down)
                .then(|| tile_origin(proj, x, y, scene_x))
        })
    });
    let origin = origins[1][1].unwrap();
    let mut b = Builder {
        proj,
        mesh: TileMesh {
            tile,
            level: MeshLevel::Fine,
            cells: n,
            origin,
            bounds: EMPTY.map(|x| x as f32),
            vertices: vec![],
            indices: vec![],
            error: 0.,
        },
        vertices: BTreeMap::new(),
        samples: BTreeMap::new(),
        origins,
        resolution: camera.resolution(),
        pieces,
        visible: false,
    };
    let mut grid = vec![];
    for y in 0..=n {
        for x in 0..=n {
            let p = b.sample([
                w * f64::from(x) / f64::from(n),
                h * f64::from(y) / f64::from(n),
            ]);
            // Preseed ordinary grids in row-major order to share a GL index buffer.
            if side(p) == 0 {
                b.vertex(p, origin[0])?;
            }
            grid.push(p);
        }
    }
    let stride = n as usize + 1;
    for y in 0..n as usize {
        for x in 0..n as usize {
            let i = y * stride + x;
            let c = [grid[i], grid[i + 1], grid[i + stride + 1], grid[i + stride]];
            let center = b.middle(c[0], c[2]);
            let mids = [
                b.middle(c[0], c[1]),
                b.middle(c[1], c[2]),
                b.middle(c[2], c[3]),
                b.middle(c[3], c[0]),
            ];
            let probes = c.into_iter().chain(mids).chain([center]);
            if beyond_cap(probes.clone()) {
                continue;
            }
            if probes.clone().all(|p| side(p) == 0) {
                b.triangle([c[0], c[1], c[2]], 0)?;
                b.triangle([c[0], c[2], c[3]], 0)?;
            } else {
                // Subdivide straddlers about the center. Split a shared edge only on
                // evidence from that edge, so the neighbour makes the same decision.
                for j in 0..4 {
                    let (a, d, m) = (c[j], c[(j + 1) % 4], mids[j]);
                    if side(a) != side(d) || side(a) != side(m) {
                        b.triangle([a, m, center], 0)?;
                        b.triangle([m, d, center], 0)?;
                    } else {
                        b.triangle([a, d, center], 0)?;
                    }
                }
            }
        }
    }
    Ok(b.visible.then_some(b.mesh))
}
