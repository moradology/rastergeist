//! A Mercator cap is a circle in the polar stereographic plane. Tile boundaries
//! clip a common annular tessellation; they never choose its angular phase or
//! radial subdivision. Thus even a pole on a four-tile corner needs no vertex.
use super::*;
use std::f64::consts::{LN_2, TAU};

/// Direct composition on the display band. Outside it the caller uses the
/// general checked transform, including its exact pole singularity handling.
pub(crate) fn polar_mercator(
    ps: &cogzilla_proj::PolarStereographic,
    x: f64,
    y: f64,
) -> Option<Point> {
    let dx = x - ps.false_easting;
    let dy = y - ps.false_northing;
    let t = dx.hypot(dy) * ps.unit / ps.scale_factor;
    // The display caps have t around 0.044 and 23. Limit the shortcut to
    // terrestrial eccentricities and a small margin around both caps.
    if !(1. / 32. ..=32.).contains(&t) || !(0. ..=0.1).contains(&ps.e) {
        return None;
    }
    let ellipsoidal = -t.ln();
    let mut psi = ellipsoidal;
    // Spherical isometric latitude satisfies psi - e*atanh(e*tanh(psi)) =
    // -ln(t). Here |initial residual| <= 0.011 and the derivative >= 0.99;
    // two Newton corrections give double precision inside the display band.
    let e2 = ps.e * ps.e;
    let mut sin_lat = (1. - t * t) / (1. + t * t);
    for i in 0..2 {
        if i != 0 {
            sin_lat = psi.tanh();
        }
        let es = ps.e * sin_lat;
        let residual = psi - ellipsoidal - ps.e * es.atanh();
        psi -= residual * (1. - es * es) / (1. - e2);
    }
    let sign = if ps.south { -1. } else { 1. };
    let mut lon = ps.lon0 + dx.atan2(-sign * dy);
    if lon.abs() > TAU * 0.5 {
        lon = (lon + TAU * 0.5).rem_euclid(TAU) - TAU * 0.5;
    }
    let radius = WORLD / TAU;
    Some([lon * radius, sign * psi * radius])
}

pub(crate) struct PolarRing {
    pub(super) cap_y: f64,
    pole: Point,
    inner: f64,
    outer: f64,
}

fn radius_range(poly: [Point; 4], contains_pole: bool) -> Point {
    let mut lo = f64::INFINITY;
    let mut hi = 0_f64;
    for i in 0..4 {
        let a = poly[i];
        let b = poly[(i + 1) % 4];
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let t = (-(a[0] * dx + a[1] * dy) / (dx * dx + dy * dy)).clamp(0., 1.);
        let p = mix(a, b, t);
        lo = lo.min(p[0].hypot(p[1]));
        hi = hi.max(a[0].hypot(a[1]));
    }
    [if contains_pole { 0. } else { lo }, hi]
}

impl PolarRing {
    fn polar_corners(&self, proj: &Projection, rect: Bounds) -> [Point; 4] {
        corners(rect).map(|[u, v]| {
            let (x, y) = proj.grid.project_edge(u, v);
            [x - self.pole[0], y - self.pole[1]]
        })
    }

    pub(super) fn for_ifd(proj: &Projection) -> Option<Self> {
        let (pole, cap) = proj.concentric_polar_cap()?;
        let radius = |y| {
            proj.points.set(proj.points.get() + 1);
            let (x, y) = CrsModel::Epsg3857.transform_point(&proj.src, 0., y)?;
            Some((x - pole[0]).hypot(y - pole[1]))
        };
        let ring = Self {
            cap_y: cap,
            pole,
            inner: radius(cap)?,
            outer: radius(-cap)?,
        };
        let (u, v) = proj.grid.unproject_in_crs(&proj.src, pole[0], pole[1]);
        let rect = proj.rect();
        let [lo, hi] = radius_range(ring.polar_corners(proj, rect), contains(rect, [u, v]));
        (lo <= ring.inner || hi >= ring.outer).then_some(ring)
    }

    pub(super) fn build(&self, b: &mut Builder, n: u32) -> Result<(), PlanError> {
        let r = b.draft.tile.valid_rect;
        let rect = [r.x0, r.y0, r.x1, r.y1].map(f64::from);
        let poly = self.polar_corners(b.proj, rect);
        let (pu, pv) = b
            .proj
            .grid
            .unproject_in_crs(&b.proj.src, self.pole[0], self.pole[1]);
        let encloses = contains(rect, [pu, pv]);
        let [lo, hi] = radius_range(poly, encloses);
        if hi <= self.inner || lo >= self.outer {
            b.discard_area();
            return Ok(());
        }
        // The ring only emits the annulus: any tile reaching outside it, or
        // enclosing the pole, is partially covered.
        if encloses || lo < self.inner || hi > self.outer {
            b.discard_area();
        }

        // In polar coordinates Mercator x is R*theta and y is approximately
        // +/-R*log(radius) (ellipsoidal correction <1% for WGS84). Their
        // Cartesian Hessians scale as R/radius^2. Bound both angular length
        // and relative radial length, leaving room for cap chords and f32
        // packing. The actual packed triangles are independently error-tested.
        // Angular/radial mixing contributes R*da*dr/4 to longitude error.
        // The pure radial/angular terms contribute about R*step²/8 to y.
        let [rx, ry] = b.resolution;
        // The 0.25 rad ceiling also bounds chords in very coarse views.
        let step = ((0.65 * rx).min(1.25 * ry) / (WORLD / TAU))
            .sqrt()
            .min(0.25)
            * 8.
            / f64::from(n);
        // Quantize angles in octants and radii in half-octaves. All tiles use
        // the same phase, and small changes of resolution can reuse GPU buffers.
        let divisions = |span: f64| -> Result<i64, PlanError> {
            let count = (span / step).ceil();
            // Bound integer bin indices before constructing the shared lattice.
            if count > f64::from(1 << 30) {
                return Err(PlanError::GeometryLimit);
            }
            Ok(count.max(1.) as i64)
        };
        let angles = 8 * divisions(TAU / 8.)?;
        let da = TAU / angles as f64;
        let layers = divisions(LN_2)?;
        let dr = LN_2 / 2f64.powf(((layers as f64).log2() * 2.).ceil() * 0.5).ceil();
        let cos_half = (da * 0.5).cos();
        // Inscribe the inner circle and circumscribe the outer one. This
        // retains every in-cap UV; the narrow overhang snaps to the cap in GL.
        let outer = self.outer / cos_half;
        let first = ((lo / self.inner).ln() / dr).floor().max(0.) as i64;
        let last = ((hi / (self.inner * cos_half)).ln() / dr).ceil() as i64;
        let last = last.min(((outer / self.inner).ln() / dr).ceil() as i64);
        let (start, end) = if encloses {
            (0, angles)
        } else {
            // A convex tile avoiding the origin subtends at most a half-turn.
            let reference = poly
                .iter()
                .map(|p| p[1])
                .sum::<f64>()
                .atan2(poly.iter().map(|p| p[0]).sum::<f64>());
            let theta = poly.map(|p| wrap_near(p[1].atan2(p[0]), reference, TAU) / da);
            (
                theta.into_iter().fold(f64::INFINITY, f64::min).floor() as i64,
                theta.into_iter().fold(f64::NEG_INFINITY, f64::max).ceil() as i64,
            )
        };
        let radial = |i| (self.inner * (i as f64 * dr).exp()).min(outer);
        let proj = b.proj;
        let (grid, src) = (&proj.grid, &proj.src);
        for j in first..last {
            let (a, z) = (radial(j), radial(j + 1));
            let inner_cap = (j == 0).then_some(self.cap_y);
            let outer_cap = (z == outer).then_some(-self.cap_y);
            let spoke = |i: i64| {
                let (s, c) = (i.rem_euclid(angles) as f64 * da).sin_cos();
                [a, z].map(|r| {
                    let (u, v) =
                        grid.unproject_in_crs(src, self.pole[0] + r * c, self.pole[1] + r * s);
                    [u, v]
                })
            };
            let mut left = spoke(start);
            for i in start..end {
                let right = spoke(i + 1);
                let quad = [
                    (left[0], inner_cap),
                    (left[1], outer_cap),
                    (right[1], outer_cap),
                    (right[0], inner_cap),
                ];
                left = right;
                let clipped;
                let polygon: &[_] = if quad.iter().all(|(p, _)| contains(rect, *p)) {
                    &quad
                } else {
                    clipped = clip_rect(&quad, rect);
                    &clipped
                };
                let mut verts: Vec<_> = polygon
                    .iter()
                    .copied()
                    .map(|(p, cap)| {
                        let mut s = b.sample([
                            f64::from((p[0] - rect[0]) as f32),
                            f64::from((p[1] - rect[1]) as f32),
                        ]);
                        if let Some(q) = &mut s.world {
                            // The narrow chord overhang lies outside the ring.
                            q[1] = cap.unwrap_or_else(|| q[1].clamp(-CAP, CAP));
                        }
                        s
                    })
                    .collect();
                if verts.len() < 3 {
                    continue;
                }
                let t = b.proj.grid.pixel_to_crs;
                if t.a * t.e < t.b * t.d {
                    verts.reverse();
                }
                for pair in verts[1..].windows(2) {
                    let t = [verts[0], pair[0], pair[1]];
                    b.triangle(t)?;
                }
            }
        }
        Ok(())
    }
}

// Clip each edge against a whole slab before proceeding to the other axis.
// Intersections always use the same low -> high endpoint order on either tile.
fn clip_rect(quad: &[(Point, Option<f64>); 4], rect: Bounds) -> Vec<(Point, Option<f64>)> {
    let mut poly = quad.to_vec();
    for axis in 0..2 {
        let mut clipped = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let (a, cap_a) = poly[i];
            let (b, cap_b) = poly[(i + 1) % poly.len()];
            let lo = rect[axis];
            let hi = rect[axis + 2];
            if (lo..=hi).contains(&a[axis]) {
                clipped.push((a, cap_a));
            }
            let (p, q, cuts) = if a[axis] <= b[axis] {
                (a, b, [lo, hi])
            } else {
                (b, a, [hi, lo])
            };
            for cut in cuts {
                if p[axis] < cut && cut < q[axis] {
                    let mut point = mix(p, q, (cut - p[axis]) / (q[axis] - p[axis]));
                    point[axis] = cut;
                    clipped.push((point, if cap_a == cap_b { cap_a } else { None }));
                }
            }
        }
        poly = clipped;
    }
    poly
}
