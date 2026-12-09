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
