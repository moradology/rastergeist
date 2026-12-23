//! Conforming refinement on a periodic chart. A triangle may introduce edges
//! in its interior, but may bisect a boundary edge only on that edge's evidence.
use super::*;

impl Builder<'_, '_> {
    fn cap_side(&self, p: Sample) -> i8 {
        if p.world.is_none() && self.proj.src.is_geographic() {
            let r = self.draft.tile.valid_rect;
            let (_, lat) = self
                .proj
                .grid
                .project_edge(f64::from(r.x0) + p.uv[0], f64::from(r.y0) + p.uv[1]);
            return if lat > 0. { 1 } else { -1 };
        }
        side(p)
    }

    fn split_edge(&mut self, a: Sample, b: Sample, mid: Sample) -> bool {
        let (a, b) = if a.uv < b.uv { (a, b) } else { (b, a) };
        let sides = [a, mid, b].map(|s| self.cap_side(s));
        if sides[0] == sides[2]
            && sides[1] != sides[0]
            && ![a, b]
                .iter()
                .all(|s| s.world.is_some_and(|p| p[1].abs() == CAP))
        {
            return true;
        }
        if sides[0] != 0 && sides.iter().all(|s| *s == sides[0]) {
            return false;
        }
        let [Some(pa), Some(pb)] = [a.world, b.world] else {
            // Bracket the domain boundary before measuring the finite edge.
            // Subdivision above already isolates an invalid midpoint between
            // two valid endpoints, or a valid midpoint between two invalid ones.
            return false;
        };
        let pb = [wrap_near(pb[0], pa[0], WORLD), pb[1]];
        // Keep a one-percent margin from the ambiguous half-world unwrap.
        if (pb[0] - pa[0]).abs() >= 0.99 * CAP {
            return true;
        }
        for (t, p) in [
            (0.5, mid),
            (0.25, self.middle(a, mid)),
            (0.75, self.middle(mid, b)),
        ] {
            let linear = mix(pa, pb, t);
            let Some(q) = p.world else { return true };
            if ((wrap_near(q[0], linear[0], WORLD) - linear[0]) / self.resolution[0])
                .hypot((q[1] - linear[1]) / self.resolution[1])
                > TARGET_ERROR_PX
            {
                return true;
            }
        }
        false
    }

    fn intersection(&mut self, mut inside: Sample, mut outside: Sample, sign: i8) -> Sample {
        if sign == 2 {
            // A projection limb has no Mercator ordinate to snap to. Retain
            // the closest *packed* UV on the valid side (rounding can cross it).
            for _ in 0..56 {
                let uv = mix(inside.uv, outside.uv, 0.5).map(|v| f64::from(v as f32));
                if uv == inside.uv || uv == outside.uv {
                    break;
                }
                let m = self.sample(uv);
                if m.world.is_some() {
                    inside = m;
                } else {
                    outside = m;
                }
            }
            return inside;
        }
        let target = f64::from(sign) * CAP;
        let r = self.draft.tile.valid_rect;
        let ordinate = |p: Sample| {
            self.proj
                .grid
                .project_edge(f64::from(r.x0) + p.uv[0], f64::from(r.y0) + p.uv[1])
                .1
        };
        // In these two CRSs a cap is an affine level set in source pixel space,
        // even for rotated TIFFs or an endpoint beyond a geographic pole.
        let level = if self.proj.src.is_web_mercator() && self.proj.src.datum_bridge().is_wgs84() {
            Some(target)
        } else if self.proj.src.is_wgs84_degrees() {
            Some(f64::from(sign) * MAX_LAT)
        } else {
            None
        };
        let mut p = if let Some(level) = level {
            let (a, b) = (ordinate(inside), ordinate(outside));
            self.sample(mix(
                inside.uv,
                outside.uv,
                ((level - a) / (b - a)).clamp(0., 1.),
            ))
        } else {
            // Canonical in -> out ordering gives both triangles the same root.
            // Bisect to f64 resolution before rounding UV for the GPU.
            for _ in 0..56 {
                let m = self.middle(inside, outside);
                if m.uv == inside.uv || m.uv == outside.uv {
                    break;
                }
                if self.cap_side(m) == sign {
                    outside = m;
                } else {
                    inside = m;
                }
            }
            inside
        };
        if let Some(q) = &mut p.world {
            q[1] = target;
        }
        p
    }

    pub(super) fn adaptive(&mut self, t: [Sample; 3], depth: u8) -> Result<(), PlanError> {
        self.check_work()?;
        // Beyond 24 bisections another split can round to the same f32 UV.
        if depth >= 24 {
            return Err(PlanError::GeometryLimit);
        }
        let mid = std::array::from_fn::<_, 3, _>(|i| self.middle(t[i], t[(i + 1) % 3]));
        let center = self.centroid(t);
        if beyond_cap(t.into_iter().chain(mid).chain([center])) {
            self.discard_area();
            return Ok(());
        }
        let marked: [bool; 3] =
            std::array::from_fn(|i| self.split_edge(t[i], t[(i + 1) % 3], mid[i]));
        let count = marked.into_iter().filter(|s| *s).count();
        if count != 0 {
            // Rotate the template so ab is the sole marked edge (one split)
            // or the sole unmarked edge (two splits).
            let i = marked.iter().position(|&s| s == (count == 1)).unwrap_or(0);
            let [a, b, c] = [0, 1, 2].map(|j| t[(i + j) % 3]);
            let [ab, bc, ca] = [0, 1, 2].map(|j| mid[(i + j) % 3]);
            let mut recurse = |sub| self.adaptive(sub, depth + 1);
            match count {
                1 => {
                    recurse([a, ab, c])?;
                    recurse([ab, b, c])?;
                }
                2 => {
                    recurse([a, b, bc])?;
                    recurse([a, bc, ca])?;
                    recurse([ca, bc, c])?;
                }
                _ => {
                    recurse([a, ab, ca])?;
                    recurse([ab, b, bc])?;
                    recurse([ca, bc, c])?;
                    recurse([ab, bc, ca])?;
                }
            }
            return Ok(());
        }

        if t.iter().any(|&p| self.cap_side(p) != 0) {
            // The cap cut removes the part of this face beyond the cap.
            self.discard_area();
            let mut poly = t.to_vec();
            // Remove undefined projection coordinates before either cap cut.
            for sign in [2, -1, 1] {
                let mut clipped = Vec::with_capacity(5);
                for i in 0..poly.len() {
                    let a = poly[i];
                    let b = poly[(i + 1) % poly.len()];
                    let a_out = self.cap_side(a) == sign;
                    let b_out = self.cap_side(b) == sign;
                    if !a_out {
                        clipped.push(a);
                    }
                    if a_out != b_out {
                        clipped.push(if a_out {
                            self.intersection(b, a, sign)
                        } else {
                            self.intersection(a, b, sign)
                        });
                    }
                }
                poly = clipped;
            }
            if poly.iter().any(|p| p.world.is_none()) {
                return Err(PlanError::GeometryLimit);
            }
            for i in 2..poly.len() {
                self.adaptive([poly[0], poly[i - 1], poly[i]], depth + 1)?;
            }
            return Ok(());
        }
        // An interior error can introduce a vertex without changing any of
        // the three already-accepted boundary edges.
        let [a, b, c] = t.map(|p| p.world.unwrap());
        let expected = [
            (a[0] + wrap_near(b[0], a[0], WORLD) + wrap_near(c[0], a[0], WORLD)) / 3.,
            (a[1] + b[1] + c[1]) / 3.,
        ];
        if self.cap_side(center) != 0 && [a, b, c].iter().all(|p| p[1].abs() < CAP)
            || center.world.is_none_or(|p| {
                ((wrap_near(p[0], expected[0], WORLD) - expected[0]) / self.resolution[0])
                    .hypot((p[1] - expected[1]) / self.resolution[1])
                    > TARGET_ERROR_PX
            })
        {
            for i in 0..3 {
                self.adaptive([t[i], t[(i + 1) % 3], center], depth + 1)?;
            }
            return Ok(());
        }
        self.triangle(t)
    }
}
