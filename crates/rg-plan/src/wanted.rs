//! Screen-space page demand for a single scene. Clip in homogeneous coordinates
//! before division. Inside a projected triangle, q/w and 1/w are screen-linear,
//! so the quotient rule gives exactly the Jacobian used by the fragment shader.
use crate::{Camera3857, SceneLevel, SceneMesh};
use rg_core::mercator::WORLD;
use std::collections::BTreeMap;

/// Native overview selection allows 15% scale tolerance. The same f32
/// value is serialized in Manifest v4 and added to the fragment's lambda.
pub const LOD_BIAS: f32 = 0.201_633_86;

/// Column-major MapLibre normalized Mercator (x east, y south) → clip matrix,
/// and the physical pixel size of the drawable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundProjection {
    pub matrix: [f64; 16],
    pub viewport: [u32; 2],
}

#[derive(Clone, Copy)]
pub struct PageCamera {
    pub camera: Camera3857,
    pub projection: Option<GroundProjection>,
    pub nearest: bool,
}

impl From<Camera3857> for PageCamera {
    fn from(camera: Camera3857) -> Self {
        Self {
            camera,
            projection: None,
            nearest: false,
        }
    }
}

// Homogeneous vertices: clip x,y,w and reference q.x,q.y. After clipping,
// these become screen x,y, 1/w, q.x/w, q.y/w.
type Vertex = [f64; 5];

fn clip(poly: &[Vertex], distance: impl Fn(Vertex) -> f64) -> Vec<Vertex> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    let Some(mut prev) = poly.last().copied() else {
        return out;
    };
    let mut a = distance(prev);
    for &cur in poly {
        let b = distance(cur);
        if (a < 0.) != (b < 0.) {
            let t = a / (a - b);
            out.push(std::array::from_fn(|k| prev[k] + (cur[k] - prev[k]) * t));
        }
        if b >= 0. {
            out.push(cur);
        }
        prev = cur;
        a = b;
    }
    out
}

fn bounds(poly: &[Vertex], axis: usize) -> [f64; 2] {
    poly.iter()
        .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], v| {
            [lo.min(v[axis]), hi.max(v[axis])]
        })
}

impl PageCamera {
    /// Ground-plane perspective varies only when the homogeneous denominator
    /// depends on a Mercator coordinate. Bearing alone stays orthographic.
    pub fn is_pitched(self) -> bool {
        self.projection
            .is_some_and(|p| p.matrix[3] != 0. || p.matrix[7] != 0.)
    }

    fn clip_vertex(self, world: [f64; 2], q: [f32; 2]) -> Vertex {
        let [x, y] = world;
        let [u, v, w] = match self.projection {
            Some(p) => {
                let x = x / WORLD + 0.5;
                let y = 0.5 - y / WORLD;
                let row = |i| p.matrix[i] * x + p.matrix[4 + i] * y + p.matrix[12 + i];
                [row(0usize), row(1usize), row(3usize)]
            }
            None => {
                let [l, b, r, t] = self.camera.bounds;
                [2. * (x - l) / (r - l) - 1., 2. * (y - b) / (t - b) - 1., 1.]
            }
        };
        [u, v, w, f64::from(q[0]), f64::from(q[1])]
    }

    fn center_x(self) -> f64 {
        if let Some(p) = self.projection {
            // Ground point at NDC (0,0), including the actual MapLibre world copy.
            let m = p.matrix;
            let x = (m[4] * m[13] - m[5] * m[12]) / (m[0] * m[5] - m[4] * m[1]);
            if x.is_finite() {
                return (x - 0.5) * WORLD;
            }
        }
        (self.camera.bounds[0] + self.camera.bounds[2]) * 0.5
    }
}

/// Virtual page address (level index, page y, page x).
pub type WantedPage = (usize, u32, u32);

/// Conservative texel radius of every sampling footprint in the mesh. Used in
/// reverse: a lower page can influence owners this far beyond its boundaries.
/// For perspective views use the entire level until a per-region bound is available.
pub fn filter_reach(mesh: &SceneMesh, camera: PageCamera) -> Vec<f64> {
    if camera.nearest && camera.projection.is_none() {
        return vec![0.; mesh.levels.len()];
    }
    if camera.projection.is_some() {
        return mesh
            .levels
            .iter()
            .map(|l| f64::from(l.dims[0].max(l.dims[1])))
            .collect();
    }
    let bounds = camera.camera.bounds;
    let sx = (bounds[2] - bounds[0]) / f64::from(camera.camera.width);
    let sy = (bounds[3] - bounds[1]) / f64::from(camera.camera.height);
    let mut radius = 0_f64;
    for tri in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[usize::from(i)]);
        let [ax, ay] = a.offset();
        let [bx, by] = b.offset();
        let [cx, cy] = c.offset();
        let det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if det == 0. {
            continue;
        }
        for axis in 0..2 {
            let db = f64::from(b.px[axis]) - f64::from(a.px[axis]);
            let dc = f64::from(c.px[axis]) - f64::from(a.px[axis]);
            let dx = ((cy - ay) * db - (by - ay) * dc) * sx / det;
            let dy = ((bx - ax) * dc - (cx - ax) * db) * sy / det;
            radius = radius.max(dx.abs() + dy.abs());
        }
    }
    mesh.levels
        .iter()
        .map(|l| 2. + radius * f64::from(l.scale[0].max(l.scale[1])))
        .collect()
}

pub fn wanted_pages(
    mesh: &SceneMesh,
    camera: PageCamera,
    page: u32,
    window_side: u32,
    finest: usize,
) -> BTreeMap<WantedPage, f64> {
    if mesh.levels.is_empty() {
        return BTreeMap::new();
    }
    let mut regions = Vec::new();
    let [w, h] = camera
        .projection
        .map_or([camera.camera.width, camera.camera.height], |p| p.viewport);
    let center = camera.center_x();
    let radius = (camera.camera.bounds[2] - camera.camera.bounds[0]) * 0.5;
    let scene_x = mesh.origin[0];
    let nearest_copy = ((center - scene_x) / WORLD).round();
    // A repeated world has the same texels. Orthographic views wider than
    // one world therefore only need its centre copy and its two neighbours.
    let radius = radius.min(WORLD);
    let lo = ((center - radius - scene_x - f64::from(mesh.bounds[2])) / WORLD).ceil();
    let hi = ((center + radius - scene_x - f64::from(mesh.bounds[0])) / WORLD).floor();
    let copies = if camera.projection.is_some() {
        (lo.min(nearest_copy - 1.) as i64)..=(hi.max(nearest_copy + 1.) as i64)
    } else {
        (lo as i64)..=(hi as i64)
    };
    for copy in copies {
        for ids in mesh.indices.chunks_exact(3) {
            let mut poly: Vec<Vertex> = ids
                .iter()
                .map(|&id| {
                    let v = mesh.vertices[usize::from(id)];
                    let [x, y] = v.offset();
                    camera.clip_vertex(
                        [
                            mesh.origin[0] + x + (copy as f64) * WORLD,
                            mesh.origin[1] + y,
                        ],
                        v.px,
                    )
                })
                .collect();
            for axis in 0..2 {
                poly = clip(&poly, |v| v[2] + v[axis]);
                poly = clip(&poly, |v| v[2] - v[axis]);
            }
            if poly.iter().any(|v| v[2] <= 0.) {
                continue;
            }
            for v in &mut poly {
                let inv = 1. / v[2];
                *v = [
                    v[0] * inv * f64::from(w) * 0.5,
                    v[1] * inv * f64::from(h) * 0.5,
                    inv,
                    v[3] * inv,
                    v[4] * inv,
                ];
            }
            for i in 2..poly.len() {
                let tri = [poly[0], poly[i - 1], poly[i]];
                let [a, b, c] = tri;
                let (bx, by, cx, cy) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
                let det = bx * cy - by * cx;
                if det.abs() < 1e-12 {
                    continue;
                }
                let gradients = [2, 3, 4].map(|k| {
                    [
                        ((b[k] - a[k]) * cy - (c[k] - a[k]) * by) / det,
                        (bx * (c[k] - a[k]) - cx * (b[k] - a[k])) / det,
                    ]
                });
                region(&tri, gradients, mesh, camera, finest, &mut regions);
            }
        }
    }
    // Determine each window's demand envelope before expanding polygons to
    // individual pages. A global image without overviews can cover millions
    // of pages on a tiny screen; only one address window can be streamed.
    let mut extents = vec![[[u32::MAX, 0]; 2]; mesh.levels.len()];
    for r in &regions {
        for (axis, e) in extents[r.index].iter_mut().enumerate() {
            let span = r.range(bounds(&r.coords, axis), axis, page);
            e[0] = e[0].min(span.start);
            e[1] = e[1].max(span.end);
        }
    }
    let mut pages = BTreeMap::new();
    for r in regions {
        let window = extents[r.index].map(|[lo, hi]| {
            let start = lo
                + hi.saturating_sub(lo)
                    .saturating_sub(window_side)
                    .div_ceil(2);
            start..start.saturating_add(window_side)
        });
        r.rasterize(page, window, &mut pages);
    }
    pages
}

// Radius bounds by interval arithmetic on each quotient derivative. Singular
// values vary by at most ||delta J||_2 <= ||delta J||_F (Weyl's inequality).
fn region(
    poly: &[Vertex],
    grad: [[f64; 2]; 3],
    mesh: &SceneMesh,
    camera: PageCamera,
    finest: usize,
    regions: &mut Vec<Footprint>,
) {
    if poly.len() < 3 {
        return;
    }
    let inv = bounds(poly, 2);
    let mut q = [[f64::INFINITY, f64::NEG_INFINITY]; 2];
    for v in poly {
        for k in 0..2 {
            let n = v[3 + k] / v[2];
            q[k] = [q[k][0].min(n), q[k][1].max(n)];
        }
    }
    let mut norm_delta = 0.;
    let mut j = [[0.; 2]; 2];
    for k in 0..2 {
        for a in 0..2 {
            let ends = q[k].map(|n| grad[k + 1][a] - n * grad[0][a]);
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for n in ends {
                for d in inv {
                    lo = lo.min(n / d);
                    hi = hi.max(n / d);
                }
            }
            j[k][a] = (lo + hi) * 0.5;
            norm_delta += ((hi - lo) * 0.5).powi(2);
        }
    }
    let [[a, b], [c, d]] = j;
    let sum = (a + d).hypot(b - c);
    let diff = (a - d).hypot(b + c);
    let major = (sum + diff) * 0.5;
    let minor = (sum - diff).abs() * 0.5;
    let err = norm_delta.sqrt();
    let rho = minor.max(major / 16.);
    let lod = |rho: f64, upper: bool| {
        let lambda = rho.log2() + f64::from(LOD_BIAS);
        let i = mesh
            .levels
            .partition_point(|l| f64::from(l.octave) <= lambda)
            .saturating_sub(1);
        let Some(next) = mesh.levels.get(i + 1) else {
            return i;
        };
        let t = (lambda - f64::from(mesh.levels[i].octave))
            / f64::from(next.octave - mesh.levels[i].octave);
        i + usize::from(if camera.nearest {
            t >= 0.5
        } else {
            upper && t >= 0.75
        })
    };
    let first = lod((rho - err).max(0.), false).max(finest);
    let last = lod(rho + err, true).max(finest);
    let [x, y] = [bounds(poly, 0), bounds(poly, 1)];
    let axis = usize::from(y[1] - y[0] > x[1] - x[0]);
    let [lo, hi] = [x, y][axis];
    // Subdivide only ambiguous mip transitions. The remaining 12-pixel
    // slab conservatively requests both levels near a band boundary.
    if err > 0.05 * rho && first != last && hi - lo > 12. {
        let mid = (lo + hi) * 0.5;
        for sign in [-1., 1.] {
            region(
                &clip(poly, |v| (v[axis] - mid) * sign),
                grad,
                mesh,
                camera,
                finest,
                regions,
            );
        }
        return;
    }
    let root = mesh.levels.len() - 1;
    for i in (first..=last).chain((last < root).then_some(root)) {
        let level = mesh.levels[i];
        let r = if camera.nearest {
            // A projected DEM can enable Horn hillshade without a new plan.
            if camera.projection.is_some() { 2. } else { 0. }
        } else {
            // A screen pixel is within sqrt(1/2) of its centre. Include
            // bilinear support and the one-texel Horn neighbourhood.
            2. + (major + err)
                * std::f64::consts::FRAC_1_SQRT_2
                * f64::from(level.scale[0].max(level.scale[1]))
        };
        regions.push(Footprint::new(poly, i, level, r));
    }
}

struct Footprint {
    index: usize,
    coords: Vec<Vertex>,
    dims: [u32; 2],
    radius: f64,
}

impl Footprint {
    fn new(poly: &[Vertex], index: usize, level: SceneLevel, radius: f64) -> Self {
        let coords = poly
            .iter()
            .map(|v| {
                let xy: [f64; 2] = std::array::from_fn(|a| {
                    f64::from(level.anchor[a])
                        + f64::from(level.phase[a])
                        + f64::from(level.scale[a]) * v[3 + a] / v[2]
                });
                [xy[0], xy[1], 1. / v[2], 0., 0.]
            })
            .collect();
        Self {
            index,
            coords,
            dims: level.dims,
            radius,
        }
    }

    fn range(&self, [lo, hi]: [f64; 2], axis: usize, page: u32) -> std::ops::Range<u32> {
        let dim = f64::from(self.dims[axis]);
        ((lo - self.radius).clamp(0., dim) as u32 / page)
            ..(((hi + self.radius).ceil().clamp(0., dim) as u32).div_ceil(page))
    }

    // Slab-clip each page row so a long, rotated triangle only requests
    // pages in its footprint, bounded by the level's addressable window.
    fn rasterize(
        self,
        page: u32,
        window: [std::ops::Range<u32>; 2],
        pages: &mut BTreeMap<WantedPage, f64>,
    ) {
        let span = |poly: &[Vertex], axis: usize| {
            let r = self.range(bounds(poly, axis), axis, page);
            r.start.max(window[axis].start)..r.end.min(window[axis].end)
        };
        for py in span(&self.coords, 1) {
            let lo = f64::from(py) * f64::from(page) - self.radius;
            let hi = (f64::from(py) + 1.) * f64::from(page) + self.radius;
            let strip = clip(&clip(&self.coords, |v| v[1] - lo), |v| hi - v[1]);
            if !strip.is_empty() {
                let [near, far] = bounds(&strip, 2);
                for px in span(&strip, 0) {
                    // w is affine in native coordinates. Clip to the actual
                    // page intersection before comparing its depth against
                    // another page, even when the whole DEM is two triangles.
                    let depth = if near == far {
                        near
                    } else {
                        let lo = f64::from(px) * f64::from(page) - self.radius;
                        let hi = (f64::from(px) + 1.) * f64::from(page) + self.radius;
                        let cell = clip(&clip(&strip, |v| v[0] - lo), |v| hi - v[0]);
                        bounds(&cell, 2)[0]
                    };
                    pages
                        .entry((self.index, py, px))
                        .and_modify(|w| *w = w.min(depth))
                        .or_insert(depth);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MeshVertex;
    use rg_core::Rect;

    fn square(size: u32) -> SceneMesh {
        let n = size as f32;
        let vertices = [[0., 0.], [n, 0.], [n, n], [0., n]].map(|px| MeshVertex {
            off_hi: px,
            off_lo: [0.; 2],
            px,
        });
        SceneMesh::from_parts(
            [0.; 2],
            Rect::new(0, 0, size, size),
            vec![SceneLevel {
                ifd: 0,
                dims: [size; 2],
                tile: [256; 2],
                anchor: [0; 2],
                phase: [0.; 2],
                scale: [1.; 2],
                octave: 0.,
            }],
            vertices.to_vec(),
            vec![0, 1, 2, 0, 2, 3],
        )
    }

    #[test]
    fn mip_tolerance_matches_the_native_overview_threshold() {
        let mut mesh = square(1024);
        let fine = mesh.levels[0];
        for (ifd, n) in [(1, 2), (2, 4)] {
            mesh.levels.push(SceneLevel {
                ifd,
                dims: [1024 / n; 2],
                scale: [1. / n as f32; 2],
                octave: (n as f32).log2(),
                ..fine
            });
        }
        // 1.8 texels/pixel lies below 2, but within the 15% tolerance.
        // Without the bias this requests fine pages throughout the view.
        let camera = Camera3857 {
            bounds: [0., 0., 900., 900.],
            width: 500,
            height: 500,
        };
        let pages = wanted_pages(&mesh, camera.into(), 256, 32, 0);
        assert!(pages.keys().all(|&(level, _, _)| level != 0));
        assert!(pages.contains_key(&(1, 0, 0)));
    }

    #[test]
    fn page_depth_tracks_the_eye_on_both_sides_of_an_affine_scene() {
        let mesh = square(1024);
        let camera = Camera3857 {
            bounds: [0., 0., 1024., 1024.],
            width: 512,
            height: 512,
        };
        for sign in [-1., 1.] {
            let mut m = [0.; 16];
            m[0] = WORLD / 1024.;
            m[5] = -WORLD / 1024.;
            m[7] = sign * m[5] * 0.2;
            m[12] = -m[0] * 0.5 - 0.5;
            m[13] = -m[5] * 0.5 - 0.5;
            m[15] = 1. - m[7] * 0.5;
            let display = PageCamera {
                camera,
                nearest: false,
                projection: Some(GroundProjection {
                    matrix: m,
                    viewport: [512; 2],
                }),
            };
            let pages = wanted_pages(&mesh, display, 256, 32, 0);
            assert_eq!(pages[&(0, 0, 2)] < pages[&(0, 3, 2)], sign > 0.);
        }
    }

    #[test]
    fn whole_level_without_overviews_is_bounded_by_one_table_window() {
        let n = 1 << 24;
        let camera = Camera3857 {
            bounds: [0., 0., f64::from(n), f64::from(n)],
            width: 128,
            height: 128,
        };
        let pages = wanted_pages(&square(n), camera.into(), 256, 32, 0);
        assert_eq!(pages.len(), 32 * 32);
        assert!(pages.contains_key(&(0, n / 512, n / 512)));
    }

    #[test]
    fn a_nearest_projected_dem_keeps_the_horn_neighbourhood() {
        let camera = Camera3857 {
            bounds: [256., 256., 512., 512.],
            width: 128,
            height: 128,
        };
        let mut m = [0.; 16];
        m[0] = WORLD / 128.;
        m[5] = -WORLD / 128.;
        m[12] = -m[0] * 0.5 - 3.;
        m[13] = -m[5] * 0.5 - 3.;
        m[15] = 1.;
        let display = PageCamera {
            camera,
            nearest: true,
            projection: Some(GroundProjection {
                matrix: m,
                viewport: [128; 2],
            }),
        };
        let pages = wanted_pages(&square(1024), display, 256, 32, 0);
        // All nine samples of the Horn stencil remain reachable on all
        // four sides of the viewport with uniform-only hillshade toggles.
        assert_eq!(pages.len(), 9);
        assert!(pages.contains_key(&(0, 0, 0)) && pages.contains_key(&(0, 2, 2)));
    }
}
