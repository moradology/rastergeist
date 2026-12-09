use super::clip::ClipRows;
use super::*;

// In EPSG:3413 and 3031 the pole is the coordinate origin. The inverse
// image of a Mercator rectangle is an annular sector: latitude edges are
// circles, longitude edges are rays. This includes the part cut by the cap
// even when the render mesh omitted triangles near the pole.
pub(super) struct PolarClip {
    radii: [f64; 2],
    normals: Option<[Point; 2]>,
    wide: bool,
}

impl PolarClip {
    pub(super) fn new(camera: Camera3857, proj: &Projection) -> Option<Self> {
        let [x0, y0, x1, y1] = camera.bounds;
        let project = |x, y| {
            proj.points.set(proj.points.get() + 1);
            CrsModel::Epsg3857.transform_point(&proj.src, x, y)
        };
        let r = |y| project(0., y).map(|(x, y)| x.hypot(y));
        let mut radii = [r(y0.clamp(-CAP, CAP))?, r(y1.clamp(-CAP, CAP))?];
        radii.sort_by(f64::total_cmp);
        let mut normals = None;
        if x1 - x0 < WORLD {
            let mid = project(((x0 + x1) * 0.5) % WORLD, 0.)?;
            let normal = |edge: f64| {
                let (x, y) = project(edge % WORLD, 0.)?;
                let mag = x.hypot(y);
                let n = [-y / mag, x / mag];
                Some(if n[0] * mid.0 + n[1] * mid.1 >= 0. {
                    n
                } else {
                    [-n[0], -n[1]]
                })
            };
            normals = Some([normal(x0)?, normal(x1)?]);
        }
        Some(Self {
            radii,
            normals,
            wide: x1 - x0 > WORLD * 0.5,
        })
    }

    pub(super) fn rows(
        &self,
        mesh: &TileMesh,
        proj: &Projection,
        exact: &impl Fn(Point) -> bool,
        out: &mut ClipRows,
    ) {
        let r = mesh.tile.valid_rect;
        let a = proj.ifd.pixel_to_crs;
        let step = a.a.hypot(a.d);
        let dir = [a.a / step, a.d / step];
        let w = r.width();
        for y in r.y0..r.y1 {
            let py = f64::from(y) + 0.5;
            let (ox, oy) = a.forward(f64::from(r.x0) + 0.5, py);
            let along = ox * dir[0] + oy * dir[1];
            let perp = ox * dir[1] - oy * dir[0];
            // Split on each circle crossing and meridian. Isolate the nearest
            // center on each side and the radial extremum (a tangent double root).
            let mut cuts = [0u32; 24];
            let mut n = 2;
            cuts[1] = w;
            let mut cut = |x: f64| {
                if x >= -1. && x <= f64::from(w) {
                    let i = x.floor() as i64;
                    for k in i..=i + 2 {
                        if k > 0 && k < i64::from(w) {
                            cuts[n] = k as u32;
                            n += 1;
                        }
                    }
                }
            };
            cut(-along / step);
            for radius in self.radii {
                let d = (radius - perp.abs()) * (radius + perp.abs());
                if d >= 0. {
                    let root = d.sqrt();
                    cut((-along - root) / step);
                    cut((-along + root) / step);
                }
            }
            if let Some(normals) = self.normals {
                for [nx, ny] in normals {
                    cut(-(nx * ox + ny * oy) / (nx * a.a + ny * a.d));
                }
            }
            cuts[..n].sort_unstable();
            let start = out.spans.len();
            for pair in cuts[..n].windows(2) {
                let (lo, hi) = (pair[0], pair[1]);
                if lo == hi {
                    continue;
                }
                let classify = |i: u32| {
                    let pixel = [f64::from(r.x0 + i) + 0.5, py];
                    let (x, y) = a.forward(pixel[0], pixel[1]);
                    let rr = x * x + y * y;
                    // Resolve inverse/forward roundoff at the actual camera edge,
                    // including centers coincident with a meridian over an entire row.
                    let radius = self.radii;
                    let delta = radius.map(|rho| rr - rho * rho);
                    // Allow 10 micrometres for projection roundoff plus 32 epsilons
                    // at the row coordinate scale. Squaring rho + tol expands
                    // the squared-radius threshold by (2*rho + tol)*tol.
                    let tol =
                        1e-5 + 32. * f64::EPSILON * (ox.abs() + oy.abs() + step * f64::from(w));
                    if (0..2).any(|k| delta[k].abs() <= (2. * radius[k] + tol) * tol) {
                        return None;
                    }
                    if delta[0] < 0. || delta[1] > 0. {
                        return Some(false);
                    }
                    self.normals.map_or(Some(true), |normals| {
                        let side = normals.map(|[nx, ny]| nx * x + ny * y);
                        if side.iter().any(|v| v.abs() <= tol) {
                            None
                        } else if self.wide {
                            Some(side[0] >= 0. || side[1] >= 0.)
                        } else {
                            Some(side[0] >= 0. && side[1] >= 0.)
                        }
                    })
                };
                // Each condition is monotone between the cuts. If inverse
                // roundoff moved a crossing into this interval, refine exactly.
                let left = classify(lo);
                let right = if hi == lo + 1 { left } else { classify(hi - 1) };
                let mut push = |x, end| {
                    if out.spans.len() > start && out.spans.last().unwrap().end == x {
                        out.spans.last_mut().unwrap().end = end;
                    } else {
                        out.spans.push(x..end);
                    }
                };
                if let Some(inside) = left
                    && left == right
                {
                    if inside {
                        push(lo, hi);
                    }
                } else {
                    for i in lo..hi {
                        if exact([f64::from(r.x0 + i) + 0.5, py]) {
                            push(i, i + 1);
                        }
                    }
                }
            }
            out.finish_row();
        }
    }
}
