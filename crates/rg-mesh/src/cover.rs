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
    /// A data-dependent witness must belong to the same rendering stage:
    /// coarse fill never waits for fine data across scenes, and coarse data
    /// never hides a fine tile (settled frames draw no coarse tiles). Coarse
    /// tiles may witness lower coarse tiles. The host may drop a coarse tile
    /// from a manifest (texture size or GPU budget), so it reports every tile
    /// it drops (`Cmd::DropMosaicTiles`) before the engine lets one count as a
    /// witness.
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

type Point = [f64; 2];

/// Screen-grid proofs pad by one camera pixel, which absorbs vertex snapping
/// (>= 4 subpixel bits in OpenGL ES 3.0) only while the host draws at least
/// this fraction of the planned camera size on each axis. Hosts must not
/// shrink the drawable further while a mosaic manifest that needs the floor
/// is displayed.
pub const MOSAIC_MIN_DRAW_FRACTION: u32 = 8;

/// Planned pixels per drawn pixel at the draw floor, per axis.
const FLOOR_SCALE: f64 = MOSAIC_MIN_DRAW_FRACTION as f64;

/// Continuous texel reach `R_i = 0.5 + D_i` of the scalar footprint filter
/// along each UV axis of one triangle, at the draw floor. `uv` are the packed
/// texture coordinates and `xy` the two edge vectors from vertex 0 in planned
/// pixels. With `K = d(uv)/d(planned px)`, a drawn pixel's half-box reaches
/// `D_i = FLOOR_SCALE / 2 * (|K_ix| + |K_iy|)` texels and a bilinear tap half
/// a texel more. Returns `None` (reach unproved) when moving each vertex by one
/// 4-bit subpixel step at the floor (`FLOOR_SCALE / 16` planned pixels per
/// axis) can make the screen triangle singular.
pub fn gutter_reach(uv: [Point; 3], xy: [Point; 2]) -> Option<[f64; 2]> {
    let u = [1, 2].map(|j| [uv[j][0] - uv[0][0], uv[j][1] - uv[0][1]]);
    let [e1, e2] = xy;
    let det = e1[0] * e2[1] - e2[0] * e1[1];
    // Each edge component moves by at most two subpixel steps.
    let step = 2. * FLOOR_SCALE / 16.;
    let slack = step * (e1[0].abs() + e1[1].abs() + e2[0].abs() + e2[1].abs()) + 2. * step * step;
    if det.is_nan() || det.abs() <= slack {
        return None;
    }
    // K = U E^-1 with the edges as the columns of U and E.
    let inverse = [[e2[1], -e2[0]], [-e1[1], e1[0]]].map(|row| row.map(|v| v / det));
    let reach = std::array::from_fn(|i| {
        let k = [0, 1].map(|axis| u[0][i] * inverse[0][axis] + u[1][i] * inverse[1][axis]);
        0.5 + 0.5 * FLOOR_SCALE * (k[0].abs() + k[1].abs())
    });
    reach.iter().all(|r: &f64| r.is_finite()).then_some(reach)
}

/// Integer owner band `B_i = 1 + floor(R_i)` per axis (a closed enclosure of
/// the reach, counting an uncertain integer tie). Zero, meaning uncapped,
/// when the reach is unproved or the band spans the whole tile axis.
pub fn owner_band(reach: Option<[f64; 2]>, size: [u32; 2]) -> [u16; 2] {
    let Some(reach) = reach else { return [0; 2] };
    std::array::from_fn(|i| {
        let band = 1. + (reach[i] * (1. + 4. * f64::EPSILON)).floor();
        if band < f64::from(size[i]) && band <= f64::from(u16::MAX) {
            band as u16
        } else {
            0
        }
    })
}

/// Texels of an owner band along one axis of `length` texels: the whole axis
/// when the band is zero (uncapped).
pub fn band_texels(band: u16, length: u32) -> u32 {
    match band {
        0 => length,
        b => u32::from(b).min(length),
    }
}
