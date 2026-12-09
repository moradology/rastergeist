//! Pure mesh helpers shared by camera culling and the mosaic occlusion models:
//! the level rule, mesh boxes and the 3x3 tile neighbour walk.
use crate::{Camera3857, MeshLevel, TileMesh};
use rg_core::mercator::Bounds;

/// Which upper levels may hide a lower level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OcclusionRule {
    /// Pure geometry: a fine upper hides either level, a coarse upper only an
    /// underlay lower (settled frames draw no underlays, so a coarse upper
    /// cannot hide a fine lower).
    Geometric,
    /// A data-dependent witness must belong to the same rendering stage; coarse
    /// fill cannot wait for fine data across scenes.
    Witness,
}

impl OcclusionRule {
    pub fn admits(self, upper: MeshLevel, lower: MeshLevel) -> bool {
        match self {
            Self::Geometric => upper == MeshLevel::Fine || lower == MeshLevel::Underlay,
            Self::Witness => upper == lower,
        }
    }
}

/// How generously [`mesh_box`] encloses a tile.
#[derive(Clone, Copy, Debug)]
pub enum Conservativeness {
    /// The box of the packed vertices.
    Vertices,
    /// The true raster footprint: vertices plus the mesh's measured refinement
    /// error (screen pixels at this camera) and f32 offset rounding.
    Footprint(Camera3857),
}

pub fn mesh_box(mesh: &TileMesh, how: Conservativeness) -> Bounds {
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

/// The up-to-eight tiles around `(tx, ty)` as `(dx, dy, x, y)`, rows first.
/// Neighbours past the grid origin are skipped.
pub fn neighbours(tx: u32, ty: u32) -> impl Iterator<Item = (i32, i32, u32, u32)> {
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
