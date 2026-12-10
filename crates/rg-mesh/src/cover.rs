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
    /// tiles may witness lower coarse tiles.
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
/// a texel more. A singular projected triangle has unbounded support.
fn triangle_reach(uv: [Point; 3], xy: [Point; 2]) -> Option<[f64; 2]> {
    let u = [1, 2].map(|j| [uv[j][0] - uv[0][0], uv[j][1] - uv[0][1]]);
    let [e1, e2] = xy;
    let det = e1[0] * e2[1] - e2[0] * e1[1];
    // This planner evaluates typed CPU geometry at pixel centres. Degenerate
    // projected triangles have no finite inverse.
    if !det.is_finite() || det == 0. {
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

/// Native texels around each owning centre which can contribute to its filtered value.
pub fn filter_extent(mesh: &TileMesh, camera: Camera3857) -> [u32; 2] {
    let resolution = camera.resolution();
    let mut reach = [0_u32; 2];
    for tri in mesh.indices.chunks_exact(3) {
        let v = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[usize::from(i)]);
        let xy = v.map(|p| p.offset());
        let edges = [1, 2].map(|j| std::array::from_fn(|i| (xy[j][i] - xy[0][i]) / resolution[i]));
        let Some(r) = triangle_reach(v.map(|p| p.px.map(f64::from)), edges) else {
            return [u32::MAX; 2];
        };
        for i in 0..2 {
            reach[i] = reach[i].max((r[i].floor() as u32).saturating_add(1));
        }
    }
    reach
}

/// Half-open sampling footprint, clipped at the native coordinate limits.
pub fn dilated(rect: rg_core::Rect, [x, y]: [u32; 2]) -> rg_core::Rect {
    rg_core::Rect::new(
        rect.x0.saturating_sub(x),
        rect.y0.saturating_sub(y),
        rect.x1.saturating_add(x),
        rect.y1.saturating_add(y),
    )
}
