//! Piecewise-linear interpolation of TIFF pixel edges. All error probes compare
//! the split offsets consumed by GL against a fresh f64 projection.
use super::*;

/// Three consecutive vec2 attributes in the native little-endian vertex stream.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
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

/// Geometry for one physical TIFF tile at the selected subdivision level.
pub struct TileMesh {
    pub tile: NativeTileSpec,
    pub level: MeshLevel,
    pub cells: u32,
    /// Mercator metres, retained in f64 when the mesh is packed.
    pub origin: Point,
    /// Outward-rounded `[left, bottom, right, top]` offsets from the origin.
    pub bounds: [f32; 4],
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u16>,
    pub error: f64,
}

impl TileMesh {
    // Conservative for regular grids whose index buffer is shared in WebGL.
    pub(super) fn gpu_bytes(&self) -> u64 {
        let r = self.tile.valid_rect;
        (u64::from(r.width()) + 2) * (u64::from(r.height()) + 2) * 8
            + size_of_val(self.vertices.as_slice()) as u64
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
    camera: Camera3857,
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
    fn vertex(&mut self, p: Sample, reference: f64) -> Result<u16, PlanError> {
        let [x, y] = p.world.unwrap();
        let k = ((reference - x) / WORLD).round() as i32;
        let key = (p.uv[0].to_bits(), p.uv[1].to_bits(), k);
        if let Some(&i) = self.vertices.get(&key) {
            return Ok(i);
        }
        let i = u16::try_from(self.mesh.vertices.len()).map_err(|_| PlanError::GeometryLimit)?;
        self.vertices.insert(key, i);
        let offset = [
            x + f64::from(k) * WORLD - self.mesh.origin[0],
            y - self.mesh.origin[1],
        ];
        let off_hi = offset.map(|d| d as f32);
        let off_lo = std::array::from_fn(|i| (offset[i] - f64::from(off_hi[i])) as f32);
        self.mesh.vertices.push(MeshVertex {
            off_hi,
            off_lo,
            px: p.uv.map(|v| v as f32),
        });
        // Round the packed culling box outwards so it contains the split vertices.
        let b = &mut self.mesh.bounds;
        for (axis, hi) in off_hi.into_iter().enumerate() {
            let d = offset[axis];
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
        let [x0, y0, x1, y1] = self.camera.bounds;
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
            f64::from(self.camera.width) * 0.5,
            f64::from(self.camera.height) * 0.5,
        ];
        let scale = [(2. / (x1 - x0)) as f32, (2. / (y1 - y0)) as f32];
        let mut worst = 0_f64;
        // For very wide views bound horizontal rounding uniformly across all
        // copies. Their vertical coordinates are identical.
        let many = last - first > 3.;
        for copy in 0..=if many { 0 } else { (last - first) as i32 } {
            let shift = (first + f64::from(copy)) * WORLD;
            let delta = [
                self.mesh.origin[0] + shift - center[0],
                self.mesh.origin[1] - center[1],
            ];
            let ideal = actual.map(|p| {
                [
                    (p[0] + shift - center[0]) / self.resolution[0],
                    (p[1] - center[1]) / self.resolution[1],
                ]
            });
            let screen: [Point; 3] = idx.map(|i| {
                let v = self.mesh.vertices[usize::from(i)];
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
            let v = self.mesh.vertices[usize::from(i)].offset();
            [self.mesh.origin[0] + v[0], self.mesh.origin[1] + v[1]]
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
        error += self.shader_error(idx, actual, bounds);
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

pub(super) fn build(
    proj: &Projection,
    tile: NativeTileSpec,
    n: u32,
    camera: Camera3857,
    pieces: &[Bounds],
) -> Result<Option<TileMesh>, PlanError> {
    let r = tile.valid_rect;
    let (w, h) = (f64::from(r.width()), f64::from(r.height()));
    let origin = [[w * 0.5, h * 0.5], [0., 0.], [w, 0.], [0., h], [w, h]]
        .into_iter()
        .find_map(|p| proj.forward([p[0] + f64::from(r.x0), p[1] + f64::from(r.y0)]))
        .unwrap_or([0., 0.]);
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
        camera,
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
