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
    /// Shared grid dimension, or a high-bit content key for explicitly indexed geometry.
    pub cells: u32,
    /// Mercator metres, retained in f64 when the mesh is packed.
    pub origin: Point,
    /// Outward-rounded `[left, bottom, right, top]` offsets from the origin.
    pub bounds: [f32; 4],
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u16>,
    pub error: f64,
    pub(super) covers_tile: bool,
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
            .chain(
                self.vertices
                    .iter()
                    .flat_map(|v| v.off_hi.into_iter().chain(v.off_lo).chain(v.px))
                    .flat_map(|v| v.to_le_bytes()),
            )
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
            + (self.vertices.len() * size_of::<MeshVertex>()) as u64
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
        let oy = self.mesh.origin[1];
        let offset = [x + f64::from(k) * WORLD - self.mesh.origin[0], y - oy];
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
        self.mesh.vertices.push(MeshVertex {
            off_hi,
            off_lo,
            px: p.uv.map(|v| v as f32),
        });
        // Round the packed culling box outwards so it contains the split vertices.
        let b = &mut self.mesh.bounds;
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
            self.mesh.covers_tile = false;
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
            let v = self.mesh.vertices[usize::from(i)].offset();
            [self.mesh.origin[0] + v[0], self.mesh.origin[1] + v[1]]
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
            covers_tile: true,
        },
        vertices: BTreeMap::new(),
        samples: BTreeMap::new(),
        camera,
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
