//! Piecewise-linear interpolation of TIFF pixel edges. All error probes compare
//! the actual f32 vertex offsets consumed by GL against a fresh f64 projection.
use super::*;

mod adaptive;
mod ring;
pub(super) use ring::polar_mercator;

// Leave headroom below 0.25 px for f32 UVs and off-probe extrema.
pub(super) const TARGET_ERROR_PX: f64 = 0.19;

pub struct TileMesh {
    pub tile: NativeTileSpec,
    pub level: MeshLevel,
    /// Shared grid dimension, or a high-bit content key for explicitly indexed geometry.
    pub cells: u32,
    pub origin: Point,
    pub bounds: [f32; 4],
    pub vertices: Vec<[f32; 4]>,
    pub indices: Vec<u16>,
    pub error: f64,
}

impl TileMesh {
    fn geometry_key(&self) -> u32 {
        // FNV-1a over the wire representation. The high bit reserves 8/16/32 for grids.
        let mut hash = 0x811c9dc5u32;
        for byte in self
            .origin
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .chain((self.vertices.len() as u32).to_le_bytes())
            .chain(self.vertices.iter().flatten().flat_map(|v| v.to_le_bytes()))
            .chain(self.indices.iter().flat_map(|i| i.to_le_bytes()))
        {
            hash = (hash ^ u32::from(byte)).wrapping_mul(0x01000193);
        }
        hash | 0x8000_0000
    }

    // Conservative for regular grids whose index buffer is shared in WebGL.
    pub(super) fn gpu_bytes(&self) -> u64 {
        let r = self.tile.valid_rect;
        (u64::from(r.width()) + 2)
            * (u64::from(r.height()) + 2)
            * PixelFormat::R32ui.bytes_per_pixel() as u64
            + self.vertices.len() as u64 * 16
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
    resolution: Point,
    pieces: &'a [Bounds],
    visible: bool,
    rebase_caps: bool,
}

impl Builder<'_, '_> {
    fn finish(mut self) -> Option<TileMesh> {
        if !self.visible {
            return None;
        }
        if self.mesh.cells == 0 {
            self.mesh.cells = self.mesh.geometry_key();
        }
        Some(self.mesh)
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
            .or_insert_with(|| Self::project(self.proj, self.mesh.tile, uv))
    }
    fn middle(&mut self, a: Sample, b: Sample) -> Sample {
        self.sample([(a.uv[0] + b.uv[0]) * 0.5, (a.uv[1] + b.uv[1]) * 0.5])
    }
    fn centroid(&mut self, [a, b, c]: [Sample; 3]) -> Sample {
        Self::project(
            self.proj,
            self.mesh.tile,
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
        let i = u16::try_from(self.mesh.vertices.len()).map_err(|_| PlanError::GeometryLimit)?;
        self.vertices.insert(key, i);
        let dx = (x + f64::from(k) * WORLD - self.mesh.origin[0]) as f32;
        let oy = self.mesh.origin[1];
        let mut dy = (y - oy) as f32;
        if oy + f64::from(dy) > CAP {
            dy = dy.next_down();
        } else if oy + f64::from(dy) < -CAP {
            dy = dy.next_up();
        }
        if y.abs() == CAP && (oy + f64::from(dy) - y).abs() > 1e-3 {
            self.rebase_caps = true;
        }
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
    fn triangle(&mut self, t: [Sample; 3]) -> Result<(), PlanError> {
        // Measure the interpolant on the UVs actually consumed by WebGL.
        let packed = t.map(|p| {
            let uv = p.uv.map(|x| f64::from(x as f32));
            if p.uv == uv && !p.world.is_some_and(|q| q[1].abs() == CAP) {
                p
            } else {
                self.sample(uv)
            }
        });
        // Keep the solved cap ordinate through UV packing. The error oracle
        // below still uses the actual projection at the rounded UV.
        let t = std::array::from_fn(|i| {
            let mut p = packed[i];
            if let (Some([_, y]), Some(q)) = (t[i].world, &mut p.world) {
                if y.abs() == CAP {
                    q[1] = y;
                }
            }
            p
        });
        let [a, b, c] = t;
        if (b.uv[0] - a.uv[0]) * (c.uv[1] - a.uv[1]) <= (b.uv[1] - a.uv[1]) * (c.uv[0] - a.uv[0]) {
            return Ok(());
        }
        let mid = [self.middle(a, b), self.middle(b, c), self.middle(c, a)];
        let center = self.centroid(t);
        let probes = t.into_iter().chain(mid).chain([center]);
        if self.mesh.cells != 0 {
            // A shared grid cannot discard, wrap or clip individual triangles.
            // Classify all seven probes before publishing any part of this tile.
            let mut raw = EMPTY;
            for s in probes.clone() {
                let Some(p) = s.world else {
                    return Err(PlanError::GeometryLimit);
                };
                extend(&mut raw, p);
                if p[1].abs() > CAP || (p[0] - self.mesh.origin[0]).abs() >= CAP {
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
            return Ok(());
        }
        let ref_x = center.world.map_or(self.mesh.origin[0], |p| {
            near(p[0], self.mesh.origin[0], WORLD)
        });
        let valid = probes.clone().all(|p| p.world.is_some());
        let mut bounds = EMPTY;
        for p in probes.filter_map(|s| s.world) {
            extend(&mut bounds, [near(p[0], ref_x, WORLD), p[1]]);
        }
        if !valid || bounds[2] - bounds[0] >= CAP {
            return Err(PlanError::GeometryLimit);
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
            (packed[0], [1., 0., 0.]),
            (packed[1], [0., 1., 0.]),
            (packed[2], [0., 0., 1.]),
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

pub(super) enum Domain {
    Regular,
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
        Self::Regular
    }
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

pub(super) fn build(
    proj: &Projection,
    tile: NativeTileSpec,
    domain: &Domain,
    n: u32,
    camera: Camera3857,
    pieces: &[Bounds],
) -> Result<Option<TileMesh>, PlanError> {
    let r = tile.valid_rect;
    let (w, h) = (f64::from(r.width()), f64::from(r.height()));
    let origin = match domain {
        Domain::Seam(origin) => *origin,
        Domain::Ring(ring) => [0., two_cap_origin(ring.cap_y)],
        Domain::Regular => [[w * 0.5, h * 0.5], [0., 0.], [w, 0.], [0., h], [w, h]]
            .into_iter()
            .find_map(|p| proj.forward([p[0] + f64::from(r.x0), p[1] + f64::from(r.y0)]))
            .unwrap_or([0., 0.]),
    };
    let mut b = Builder {
        proj,
        mesh: TileMesh {
            tile,
            level: MeshLevel::Fine,
            cells: if matches!(domain, Domain::Regular) {
                n
            } else {
                0
            },
            origin,
            bounds: EMPTY.map(|x| x as f32),
            vertices: vec![],
            indices: vec![],
            error: 0.,
        },
        vertices: BTreeMap::new(),
        samples: BTreeMap::new(),
        resolution: camera.resolution(),
        pieces,
        visible: false,
        rebase_caps: false,
    };
    if let Domain::Ring(ring) = domain {
        ring.build(&mut b, n)?;
        return Ok(b.finish());
    }
    let mut grid = vec![];
    for y in 0..=n {
        for x in 0..=n {
            let p = b.sample([
                w * f64::from(x) / f64::from(n),
                h * f64::from(y) / f64::from(n),
            ]);
            // Preseed ordinary grids in row-major order to share a GL index buffer.
            if matches!(domain, Domain::Regular) && side(p) == 0 {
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
            for t in [[c[0], c[1], c[2]], [c[0], c[2], c[3]]] {
                if matches!(domain, Domain::Seam(_)) {
                    b.adaptive(t, 0)?;
                } else if let Err(err) = b.triangle(t) {
                    // A regular grid fits in u16 even at n=32. Its only geometry
                    // limit here is a chart discontinuity found by the probes.
                    return match err {
                        PlanError::GeometryLimit => build(
                            proj,
                            tile,
                            &Domain::Seam(seam_origin(origin)),
                            n,
                            camera,
                            pieces,
                        ),
                        other => Err(other),
                    };
                }
            }
        }
    }
    if b.rebase_caps {
        let origin = [origin[0], two_cap_origin(origin[1])];
        return build(proj, tile, &Domain::Seam(origin), n, camera, pieces);
    }
    Ok(b.finish())
}
