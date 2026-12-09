//! Primitives shared by the three "upper covers lower" occlusion models
//! (camera culling, mosaic scene views, overlap DAG): the level rule, mesh
//! boxes, seam-edge cancellation and the 3x3 tile neighbour walk.
pub(crate) use rg_mesh::cover::{Conservativeness, OcclusionRule, mesh_box, neighbours};
use std::collections::BTreeMap;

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

/// Screen cells per axis of the overlap grid.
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
