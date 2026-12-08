//! Piecewise-linear interpolation of TIFF pixel edges. All error probes compare
//! the projected world geometry against a fresh f64 projection.
use super::*;

pub struct TileMesh {
    pub tile: NativeTileSpec,
    pub level: MeshLevel,
    pub cells: u32,
    /// Tile reference point for periodic copy selection and relative bounds.
    pub origin: Point,
    pub bounds: [f32; 4],
    /// Absolute unwrapped world x/y in metres, followed by tile-local pixel u/v.
    pub vertices: Vec<[f64; 4]>,
    pub indices: Vec<u16>,
    /// Maximum sampled error in framebuffer pixels, including capped perimeter edges.
    pub error: f64,
    pub(super) refinement_error: f64,
}

impl TileMesh {
    // Conservative for regular grids whose index buffer is shared in WebGL.
    pub(super) fn gpu_bytes(&self) -> u64 {
        let r = self.tile.valid_rect;
        (u64::from(r.width()) + 2) * (u64::from(r.height()) + 2) * 8
            + self.vertices.len() as u64 * 24
            + self.indices.len() as u64 * 2
    }
}

#[derive(Clone, Copy)]
struct Sample {
    uv: Point,
    world: Option<Point>,
}

#[derive(Clone, Copy)]
struct Face {
    corners: [Sample; 3],
    indices: [u16; 3],
    reference_x: f64,
}

struct Builder<'a, 'b> {
    proj: &'a Projection<'b>,
    mesh: TileMesh,
    vertices: BTreeMap<(u64, u64, i32), u16>,
    samples: BTreeMap<(u64, u64), Sample>,
    resolution: Point,
    pieces: &'a [Bounds],
    visible: bool,
    perimeter_tolerance: f64,
    // Allocate mandatory topology before spending any u16 vertices on the outline.
    perimeter: Vec<(usize, Face)>,
}

impl<'a, 'b> Builder<'a, 'b> {
    fn new(
        proj: &'a Projection<'b>,
        tile: NativeTileSpec,
        n: u32,
        camera: Camera3857,
        pieces: &'a [Bounds],
    ) -> Self {
        let r = tile.valid_rect;
        let (w, h) = (f64::from(r.width()), f64::from(r.height()));
        let origin = [[w * 0.5, h * 0.5], [0., 0.], [w, 0.], [0., h], [w, h]]
            .into_iter()
            .find_map(|p| proj.forward([p[0] + f64::from(r.x0), p[1] + f64::from(r.y0)]))
            .unwrap_or([0., 0.]);
        let resolution = camera.resolution();
        Self {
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
                refinement_error: 0.,
            },
            vertices: BTreeMap::new(),
            samples: BTreeMap::new(),
            resolution,
            // Keep substantial zoom headroom when reusing this mesh between manifests.
            perimeter_tolerance: (0.0001 * resolution[0].min(resolution[1])).max(0.0002),
            perimeter: Vec::new(),
            pieces,
            visible: false,
        }
    }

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
        // WebGL2 reserves the all-ones index for fixed primitive restart.
        if self.mesh.vertices.len() >= usize::from(u16::MAX) {
            return Err(PlanError::GeometryLimit);
        }
        let i = self.mesh.vertices.len() as u16;
        self.vertices.insert(key, i);
        let x = x + f64::from(k) * WORLD;
        self.mesh.vertices.push([x, y, p.uv[0], p.uv[1]]);
        let dx = (x - self.mesh.origin[0]) as f32;
        let dy = (y - self.mesh.origin[1]) as f32;
        let b = &mut self.mesh.bounds;
        b[0] = b[0].min(dx.next_down());
        b[1] = b[1].min(dy.next_down());
        b[2] = b[2].max(dx.next_up());
        b[3] = b[3].max(dy.next_up());
        Ok(i)
    }
    fn on_outer_edge(&self, a: Sample, b: Sample) -> bool {
        let r = self.mesh.tile.valid_rect;
        (a.uv[0] == b.uv[0]
            && ((r.x0 == 0 && a.uv[0] == 0.)
                || (r.x1 == self.proj.grid.width && a.uv[0] == f64::from(r.width()))))
            || (a.uv[1] == b.uv[1]
                && ((r.y0 == 0 && a.uv[1] == 0.)
                    || (r.y1 == self.proj.grid.height && a.uv[1] == f64::from(r.height()))))
    }
    fn probes(&mut self, t: [Sample; 3]) -> ([Sample; 3], Sample) {
        let [a, b, c] = t;
        let mid = [self.middle(a, b), self.middle(b, c), self.middle(c, a)];
        let center = self.sample([
            (a.uv[0] + b.uv[0] + c.uv[0]) / 3.,
            (a.uv[1] + b.uv[1] + c.uv[1]) / 3.,
        ]);
        (mid, center)
    }
    fn triangle(&mut self, t: [Sample; 3], depth: u8) -> Result<(), PlanError> {
        let [a, b, c] = t;
        let (mid, center) = self.probes(t);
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
        let face = Face {
            corners: t,
            indices: idx,
            reference_x: ref_x,
        };
        if self.proj.refine_perimeter && (0..3).any(|i| self.on_outer_edge(t[i], t[(i + 1) % 3])) {
            self.perimeter.push((self.mesh.indices.len(), face));
            self.mesh.indices.extend(idx);
        } else {
            self.emit(face, mid, center, 0., false);
        }
        Ok(())
    }

    fn refine_edge(&mut self, face: Face, depth: u8) {
        let Face {
            corners: t,
            indices: idx,
            reference_x: ref_x,
        } = face;
        let (mid, center) = self.probes(t);
        let mut edge_error = 0f64;
        let mut capped = false;
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            if !self.on_outer_edge(t[i], t[j]) {
                continue;
            }
            let (start, end) = (
                self.mesh.vertices[idx[i] as usize],
                self.mesh.vertices[idx[j] as usize],
            );
            let mut split = false;
            for (probe, weight) in [
                (self.middle(t[i], mid[i]), 0.25),
                (mid[i], 0.5),
                (self.middle(mid[i], t[j]), 0.75),
            ] {
                let Some([x, y]) = probe.world else { continue };
                let linear = mix([start[0], start[1]], [end[0], end[1]], weight);
                let (dx, dy) = (near(x, ref_x, WORLD) - linear[0], y - linear[1]);
                edge_error =
                    edge_error.max((dx / self.resolution[0]).hypot(dy / self.resolution[1]));
                split |= dx.hypot(dy) > self.perimeter_tolerance;
            }
            if split {
                if depth < 24
                    && mid[i].world.is_some()
                    && let Ok(m) = self.vertex(mid[i], ref_x)
                {
                    self.refine_edge(
                        Face {
                            corners: [t[i], mid[i], t[k]],
                            indices: [idx[i], m, idx[k]],
                            ..face
                        },
                        depth + 1,
                    );
                    self.refine_edge(
                        Face {
                            corners: [mid[i], t[j], t[k]],
                            indices: [m, idx[j], idx[k]],
                            ..face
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

    fn emit(&mut self, face: Face, mid: [Sample; 3], center: Sample, mut error: f64, capped: bool) {
        let Face {
            corners: t,
            indices: idx,
            reference_x: ref_x,
        } = face;
        let [a, b, c] = t;
        let actual = idx.map(|i| {
            let v = self.mesh.vertices[usize::from(i)];
            [v[0], v[1]]
        });
        for (s, w) in [
            (a, [1., 0., 0.]),
            (b, [0., 1., 0.]),
            (c, [0., 0., 1.]),
            (mid[0], [0.5, 0.5, 0.]),
            (mid[1], [0., 0.5, 0.5]),
            (mid[2], [0.5, 0., 0.5]),
            (center, [1. / 3.; 3]),
        ] {
            let Some(exact) = s.world else { continue };
            let interp = |axis: usize| (0..3).map(|j| actual[j][axis] * w[j]).sum::<f64>();
            error = error.max(
                ((near(exact[0], ref_x, WORLD) - interp(0)) / self.resolution[0])
                    .hypot((exact[1] - interp(1)) / self.resolution[1]),
            );
        }
        self.mesh.error = self.mesh.error.max(error);
        if !capped {
            self.mesh.refinement_error = self.mesh.refinement_error.max(error);
        }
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
    let mut b = Builder::new(proj, tile, n, camera, pieces);
    let mut grid = vec![];
    for y in 0..=n {
        for x in 0..=n {
            let p = b.sample([
                w * f64::from(x) / f64::from(n),
                h * f64::from(y) / f64::from(n),
            ]);
            // Preseed ordinary grids in row-major order to share a GL index buffer.
            if side(p) == 0 {
                b.vertex(p, b.mesh.origin[0])?;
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
    if !b.perimeter.is_empty() {
        // Preserve row-major triangle order (and shared GL index buffers) when
        // the scale-aware probes choose no extra vertices.
        let indices = std::mem::take(&mut b.mesh.indices);
        b.mesh.indices.reserve(indices.len());
        let mut start = 0;
        for (at, face) in std::mem::take(&mut b.perimeter) {
            b.mesh.indices.extend_from_slice(&indices[start..at]);
            b.refine_edge(face, 0);
            start = at + 3;
        }
        b.mesh.indices.extend_from_slice(&indices[start..]);
    }
    Ok(b.visible.then_some(b.mesh))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capped_perimeter_keeps_triangle_and_reports_measured_error() {
        let cog = cogzilla_tiff::parse_cog(include_bytes!(
            "../../../../js/demo/fixtures/svalbard_deflate_3413.tif"
        ))
        .unwrap();
        let grids = SourceGrids::new(&cog);
        let src = CrsModel::from_geo_keys(&cog.geo_keys).unwrap();
        let points = Cell::new(0);
        let proj = Projection {
            src: &src,
            ifd: &cog.ifds[0],
            grid: grids.get(0).unwrap(),
            refine_perimeter: true,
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
            let mut b = Builder::new(&proj, tile, 8, camera, &[]);
            let corners = [[0., 0.], [512., 0.], [128., 128.]].map(|uv| b.sample(uv));
            let reference_x = corners[0].world.unwrap()[0];
            let indices = corners.map(|p| b.vertex(p, reference_x).unwrap());
            if full {
                b.mesh.vertices.resize(usize::from(u16::MAX), [0.; 4]);
            }
            let count = b.mesh.vertices.len();
            b.refine_edge(
                Face {
                    corners,
                    indices,
                    reference_x,
                },
                if full { 0 } else { 24 },
            );
            assert_eq!(b.mesh.vertices.len(), count);
            assert_eq!(b.mesh.indices, indices);
            let midpoint = proj.forward([256., 0.]).unwrap();
            let chord = mix(corners[0].world.unwrap(), corners[1].world.unwrap(), 0.5);
            let error =
                (midpoint[0] - chord[0]).hypot(midpoint[1] - chord[1]) / camera.resolution()[0];
            assert!(error > 0.25);
            assert!(b.mesh.error + 1e-6 >= error && b.mesh.error.is_finite());
            assert_eq!(b.mesh.refinement_error, 0.);
        }
    }
}
