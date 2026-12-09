//! Primitives shared by the three "upper covers lower" occlusion models
//! (camera culling, mosaic scene views, overlap DAG): the level rule, mesh
//! boxes, seam-edge cancellation and the 3x3 tile neighbour walk.
use crate::{Camera3857, MeshLevel, TileMesh};
use rg_core::mercator::Bounds;
use std::collections::BTreeMap;

/// Which upper levels may hide a lower level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OcclusionRule {
    /// Pure geometry: a fine upper hides either level, a coarse upper only an
    /// underlay lower (settled frames draw no underlays, so a coarse upper
    /// cannot hide a fine lower).
    Geometric,
    /// A data-dependent witness must belong to the same rendering stage; coarse
    /// fill cannot wait for fine data across scenes.
    Witness,
}

impl OcclusionRule {
    pub(crate) fn admits(self, upper: MeshLevel, lower: MeshLevel) -> bool {
        match self {
            Self::Geometric => upper == MeshLevel::Fine || lower == MeshLevel::Underlay,
            Self::Witness => upper == lower,
        }
    }
}

/// How generously [`mesh_box`] encloses a tile.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Conservativeness {
    /// The box of the packed vertices.
    Vertices,
    /// The true raster footprint: vertices plus the mesh's measured refinement
    /// error (screen pixels at this camera) and f32 offset rounding.
    Footprint(Camera3857),
}

pub(crate) fn mesh_box(mesh: &TileMesh, how: Conservativeness) -> Bounds {
    let b: Bounds = std::array::from_fn(|i| mesh.origin[i % 2] + f64::from(mesh.bounds[i]));
    match how {
        Conservativeness::Vertices => b,
        Conservativeness::Footprint(camera) => {
            let [rx, ry] = camera.resolution();
            let round = 4. * f64::from(f32::EPSILON) * (b[2] - b[0]).abs().max((b[3] - b[1]).abs());
            let (px, py) = (mesh.error * rx + round, mesh.error * ry + round);
            [b[0] - px, b[1] - py, b[2] + px, b[3] + py]
        }
    }
}

/// Outcome of adding one directed edge to [`SeamEdges`].
pub(crate) enum Seam<P> {
    /// No earlier edge on this seam.
    Open,
    /// Cancelled (part of) an oppositely oriented edge. Both payloads are in
    /// canonical key order.
    Cancelled { prev: [P; 2], new: [P; 2] },
    /// Repeated the orientation of an earlier edge; its payload is returned.
    Stacked([P; 2]),
}

/// Oriented edges keyed by bit-identical endpoints. Oppositely oriented edges
/// cancel exactly, which removes interior tile seams.
pub(crate) struct SeamEdges<K, P> {
    edges: BTreeMap<(K, K), (i64, [P; 2])>,
}

impl<K, P> Default for SeamEdges<K, P> {
    fn default() -> Self {
        Self {
            edges: BTreeMap::new(),
        }
    }
}

impl<K: Ord + Copy, P: Copy> SeamEdges<K, P> {
    /// Add `a -> b` carrying endpoint payloads `[pa, pb]`; counts accumulate.
    pub(crate) fn add(&mut self, a: K, b: K, pts: [P; 2]) -> Seam<P> {
        self.add_with(a, b, pts, false)
    }

    /// Like [`add`](Self::add) but a repeated orientation replaces the stored
    /// edge instead of accumulating, so at most one edge per seam is retained.
    pub(crate) fn add_unique(&mut self, a: K, b: K, pts: [P; 2]) -> Seam<P> {
        self.add_with(a, b, pts, true)
    }

    fn add_with(&mut self, a: K, b: K, pts: [P; 2], unique: bool) -> Seam<P> {
        let (key, sign, pts) = if a < b {
            ((a, b), 1, pts)
        } else {
            ((b, a), -1, [pts[1], pts[0]])
        };
        let Some(entry) = self.edges.get_mut(&key) else {
            self.edges.insert(key, (sign, pts));
            return Seam::Open;
        };
        let prev = entry.1;
        if entry.0 * sign < 0 {
            entry.0 += sign;
            if entry.0 == 0 {
                self.edges.remove(&key);
            }
            Seam::Cancelled { prev, new: pts }
        } else {
            if unique {
                *entry = (sign, pts);
            } else {
                entry.0 += sign;
            }
            Seam::Stacked(prev)
        }
    }

    /// Net count of surviving edges on this seam, oriented along `a -> b`.
    pub(crate) fn net(&self, a: K, b: K) -> i64 {
        let (key, sign) = if a < b { ((a, b), 1) } else { ((b, a), -1) };
        self.edges.get(&key).map_or(0, |e| e.0 * sign)
    }

    /// Surviving edges as `(net orientation count, endpoint payloads)`, with
    /// payloads in canonical key order.
    pub(crate) fn into_edges(self) -> impl Iterator<Item = (i64, [P; 2])> {
        self.edges.into_values()
    }
}

/// The up-to-eight tiles around `(tx, ty)` as `(dx, dy, x, y)`, rows first.
/// Neighbours past the grid origin are skipped.
pub(crate) fn neighbours(tx: u32, ty: u32) -> impl Iterator<Item = (i32, i32, u32, u32)> {
    (-1..=1).flat_map(move |dy| {
        (-1..=1).filter_map(move |dx| {
            if dx == 0 && dy == 0 {
                return None;
            }
            Some((
                dx,
                dy,
                tx.checked_add_signed(dx)?,
                ty.checked_add_signed(dy)?,
            ))
        })
    })
}

/// Screen cells per axis of the overlap grid; also the unit of `gutter_reach`.
pub(crate) const GRID: usize = 128;

type Point = [f64; 2];

/// d(screen xy)/d(texture uv) of one triangle, per axis; `None` if degenerate.
pub(crate) fn jacobian(xy: [Point; 3], uv: [Point; 3]) -> Option<[[f64; 2]; 2]> {
    let [du, dv] = [0, 1].map(|k| uv[1][k] - uv[0][k]);
    let [eu, ev] = [0, 1].map(|k| uv[2][k] - uv[0][k]);
    let det = du * ev - eu * dv;
    if det == 0. {
        return None;
    }
    Some(std::array::from_fn(|k| {
        let (a, b) = (xy[1][k] - xy[0][k], xy[2][k] - xy[0][k]);
        [(a * ev - b * dv) / det, (b * du - a * eu) / det]
    }))
}

/// Owner texel columns/rows next to each edge whose filter taps can read the
/// gutter of the neighbouring tile, given one triangle's `jac` (see
/// [`jacobian`]) and the screen-pixel size in the same units as its `xy`.
///
/// gl_native.js keeps every tap inside the screen-pixel box around the
/// fragment: a texel offset of at most r = (|dFdx| + |dFdy|) / 2 per axis. A
/// tap at q = v_px + offset - 0.5 below 0 reads the gutter, so owners in
/// [0, 0.5 + r) can. Double r for a quality governor rendering at down to half
/// the camera resolution.
pub(crate) fn triangle_gutter_reach(
    jac: [[f64; 2]; 2],
    screen_pixel: [f64; 2],
    size: [u32; 2],
) -> [u32; 2] {
    let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
    // d(texel)/d(screen pixel), columns per screen axis.
    let inv = [
        [jac[1][1] / det, -jac[0][1] / det],
        [-jac[1][0] / det, jac[0][0] / det],
    ];
    std::array::from_fn(|k| {
        let r = 0.5 * (inv[k][0].abs() * screen_pixel[0] + inv[k][1].abs() * screen_pixel[1]);
        let band = (0.5 + 2. * r).ceil();
        if band.is_finite() {
            band.min(f64::from(size[k])) as u32
        } else {
            size[k]
        }
        .max(1)
    })
}

/// The single minification-aware gutter reach used by both planning-time
/// culling and the runtime overlap certificates: the widest per-triangle band
/// of owner texels (at least one) that can sample a neighbour's gutter.
pub(crate) fn gutter_reach(mesh: &TileMesh, camera: Camera3857) -> Option<[u32; 2]> {
    let scale = [0, 1].map(|k| GRID as f64 / (camera.bounds[k + 2] - camera.bounds[k]));
    let screen_pixel = [camera.width, camera.height].map(|v| GRID as f64 / f64::from(v));
    let size = [mesh.tile.valid_rect.width(), mesh.tile.valid_rect.height()];
    let mut reach = [1u32; 2];
    for tri in mesh.indices.chunks_exact(3) {
        let vs = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[usize::from(i)]);
        let xy = vs.map(|v| {
            let p = mesh.position(v);
            std::array::from_fn(|k| (p[k] - camera.bounds[k]) * scale[k])
        });
        let uv = vs.map(|v| v.px.map(f64::from));
        let jac = jacobian(xy, uv)?;
        let r = triangle_gutter_reach(jac, screen_pixel, size);
        reach = [reach[0].max(r[0]), reach[1].max(r[1])];
    }
    Some(reach)
}
