//! Per-scene mesh of the paged native path (Manifest v4).
//!
//! One mesh covers a scene's visible footprint. It ignores TIFF tiles and
//! overview levels: its vertices carry `q`, the pixel-edge coordinate at the
//! scene's *reference level* (the planner's fine level) relative to an integer
//! *scene anchor*, and the fragment shader maps `q` to every level it samples:
//!
//! ```text
//! X_l(fragment) = I_l + (phi_l + s_l * q)
//! ```
//!
//! `I_l` (integer) and `phi_l` in `[0, 1)` are the anchor at level `l`,
//! evaluated here in doubles; only the small parenthesised part ever reaches
//! `f32`. `s_l` comes from the per-IFD registration ([`GeoGrid`]), never from
//! an assumed `2^-l`: overview sizes are `ceil(w / 2^k)`, so the ratio is
//! close to two but not equal to it.
//!
//! The mesh is the existing tessellation ([`mesh::build`]) of one rectangle:
//! the bounding box of the view's fine tiles. It is refined by projection
//! error only, so an affine source is two triangles, and it is watertight by
//! construction (one tessellation, no seams between tiles). The scene draws
//! with one instanced call whatever the number of tiles, levels or world
//! copies.
use crate::mesh::{self, GeometryKey, MeshConfig, MeshVertex};
use crate::{Camera3857, MeshLevel, NativeView, Projection};
use cogzilla_proj::CrsModel;
use cogzilla_tiff::CogIndex;
use rg_core::{Rect, SourceId};
use rg_georef::{GeoGrid, InputBinding, NativeTileSpec, PlanError, Point, source_grids};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::BTreeMap;

/// Subdivisions per rectangle edge tried in turn, coarsest first.
const CELLS: [u8; 7] = [1, 2, 4, 8, 16, 32, 64];
/// The public quarter-pixel contract, accepted at the finest grid.
const MAX_ERROR_PX: f64 = 0.25;
/// Largest cross-axis term of a level transform still treated as axis aligned,
/// in level texels across the whole mesh.
const MAX_SHEAR_TEXELS: f64 = 1e-6;

/// One level a scene samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneLevel {
    pub ifd: u16,
    /// Raster size at this level.
    pub dims: [u32; 2],
    /// TIFF tile size at this level (the strip routing unit).
    pub tile: [u32; 2],
    /// `I_l`: integer part of the scene anchor at this level.
    pub anchor: [i32; 2],
    /// `phi_l` in `[0, 1)`: its fraction.
    pub phase: [f32; 2],
    /// `s_l`: level texels per reference texel.
    pub scale: [f32; 2],
    /// `-log2 sqrt(s.x * s.y)`: 0 at the reference level, growing coarser.
    pub octave: f32,
}

/// The mesh of one scene and the levels its fragments resolve, finest first.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneMesh {
    /// Mercator metres; vertex offsets are relative to it.
    pub origin: Point,
    /// Outward-rounded `[left, bottom, right, top]` offsets from the origin.
    pub bounds: [f32; 4],
    /// Reference-level texels the mesh covers. Its corner is the scene anchor:
    /// `q` runs over `[0, width] x [0, height]`.
    pub rect: Rect,
    pub levels: Vec<SceneLevel>,
    /// `px` holds `q`.
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u16>,
    /// Subdivisions per rectangle edge before adaptive refinement.
    pub cells: u8,
    /// Maximum sampled error in framebuffer pixels.
    pub error: f64,
    /// Content key: an unchanged key means the host keeps its buffers.
    pub key: GeometryKey,
}

impl SceneMesh {
    /// Explicit geometry for tests and tools outside the planner. `bounds`
    /// and the content key are computed from the vertices.
    #[doc(hidden)]
    pub fn from_parts(
        origin: Point,
        rect: Rect,
        levels: Vec<SceneLevel>,
        vertices: Vec<MeshVertex>,
        indices: Vec<u16>,
    ) -> Self {
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for v in &vertices {
            for (axis, hi) in v.off_hi.into_iter().enumerate() {
                let d = v.offset()[axis];
                bounds[axis] = bounds[axis].min(if f64::from(hi) > d {
                    hi.next_down()
                } else {
                    hi
                });
                bounds[axis + 2] =
                    bounds[axis + 2].max(if f64::from(hi) < d { hi.next_up() } else { hi });
            }
        }
        let key = GeometryKey::of(origin, &vertices, &indices);
        Self {
            origin,
            bounds,
            rect,
            levels,
            vertices,
            indices,
            cells: 1,
            error: 0.,
            key,
        }
    }

    /// The level a strip of `ifd` belongs to.
    pub fn level(&self, ifd: u16) -> Option<&SceneLevel> {
        self.levels.iter().find(|l| l.ifd == ifd)
    }
}

/// `level`'s pixel-edge coordinate of reference coordinate `p`.
fn to_level(reference: &GeoGrid, level: &GeoGrid, src: &CrsModel, p: Point) -> Point {
    let (x, y) = reference.project_edge(p[0], p[1]);
    let (u, v) = level.unproject_in_crs(src, x, y);
    [u, v]
}

/// The affine map from reference coordinates to `level` coordinates around
/// the scene `rect`, as a [`SceneLevel`]. `None` when the two registrations
/// are not axis aligned to each other (independent sibling images).
fn scene_level(
    cog: &CogIndex,
    reference: &GeoGrid,
    level: &GeoGrid,
    src: &CrsModel,
    ifd: u16,
    rect: Rect,
) -> Option<SceneLevel> {
    let anchor = [f64::from(rect.x0), f64::from(rect.y0)];
    let (w, h) = (f64::from(rect.width()), f64::from(rect.height()));
    let at = to_level(reference, level, src, anchor);
    let dx = to_level(reference, level, src, [anchor[0] + w, anchor[1]]);
    let dy = to_level(reference, level, src, [anchor[0], anchor[1] + h]);
    let finite = |p: Point| p.iter().all(|v| v.is_finite());
    if !(finite(at) && finite(dx) && finite(dy)) {
        return None;
    }
    if (dx[1] - at[1]).abs() > MAX_SHEAR_TEXELS || (dy[0] - at[0]).abs() > MAX_SHEAR_TEXELS {
        return None;
    }
    let scale = [(dx[0] - at[0]) / w, (dy[1] - at[1]) / h];
    if !scale.iter().all(|s| s.is_finite() && *s > 0.) {
        return None;
    }
    let whole = at.map(f64::floor);
    if whole.iter().any(|v| v.abs() > f64::from(i32::MAX)) {
        return None;
    }
    // The fraction stays below one after rounding to f32.
    let phase = std::array::from_fn(|i| ((at[i] - whole[i]) as f32).min(1f32.next_down()));
    let meta = &cog.ifds[usize::from(ifd)];
    Some(SceneLevel {
        ifd,
        dims: [level.width, level.height],
        tile: [meta.tile_width, meta.tile_height],
        anchor: whole.map(|v| v as i32),
        phase,
        scale: scale.map(|s| s as f32),
        octave: (-0.5 * (scale[0] * scale[1]).log2()) as f32,
    })
}

/// The scene mesh of a planned single view: one tessellation of the bounding
/// rectangle of `view`'s fine tiles, and its fine and root (underlay) levels.
/// `None` for a view without fine tiles.
pub fn plan_scene_mesh(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    view: &NativeView,
) -> Result<Option<SceneMesh>, PlanError> {
    let fine = || view.tiles.iter().filter(|m| m.level == MeshLevel::Fine);
    let Some(rect) = fine().map(|m| m.tile.valid_rect).reduce(|a, b| {
        Rect::new(
            a.x0.min(b.x0),
            a.y0.min(b.y0),
            a.x1.max(b.x1),
            a.y1.max(b.y1),
        )
    }) else {
        return Ok(None);
    };
    let pieces = camera.pieces()?;
    let primary = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let cog = sources
        .get(&primary)
        .ok_or(PlanError::MissingSource(primary))?;
    let src = CrsModel::from_geo_keys(&cog.geo_keys)?;
    let grids = source_grids(sources, inputs)?;
    let cache = &grids[&primary];
    let reference = cache.require(primary, view.resolved_ifd)?;
    let points = Cell::new(0);
    let proj = Projection {
        src: Cow::Borrowed(&src),
        ifd: &cog.ifds[usize::from(view.resolved_ifd)],
        grid: Cow::Borrowed(reference),
        points: &points,
    };
    let spec = NativeTileSpec {
        tile_id: 0,
        primary_ifd: view.resolved_ifd,
        tx: 0,
        ty: 0,
        valid_rect: rect,
    };
    let domain = mesh::Domain::for_ifd(&proj);
    let mut built = None;
    let mut hidden = false;
    for (i, &cells) in CELLS.iter().enumerate() {
        let config = MeshConfig {
            cells,
            role: MeshLevel::Fine,
            refine_perimeter: false,
            camera,
            pieces: &pieces,
        };
        match mesh::build(&proj, spec, &domain, config) {
            // A grid too coarse for its chart: refine.
            Err(PlanError::GeometryLimit) => continue,
            Err(err) => return Err(err),
            // Nothing of the rectangle reaches the camera at this tessellation.
            Ok(None) => hidden = true,
            Ok(Some((m, refinement_error))) => {
                let last = i + 1 == CELLS.len();
                if refinement_error <= mesh::TARGET_ERROR_PX
                    || (last && refinement_error <= MAX_ERROR_PX)
                {
                    built = Some((m, cells));
                    break;
                }
            }
        }
    }
    let Some((m, cells)) = built else {
        return if hidden {
            Ok(None)
        } else {
            Err(PlanError::GeometryLimit)
        };
    };
    // The fine level, then the root: the level of the view's underlay tiles.
    let root = view
        .tiles
        .iter()
        .find(|m| m.level == MeshLevel::Underlay)
        .map(|m| m.tile.primary_ifd);
    let mut levels = Vec::with_capacity(2);
    for ifd in [Some(view.resolved_ifd), root].into_iter().flatten() {
        let grid = cache.require(primary, ifd)?;
        match scene_level(cog, reference, grid, &src, ifd, rect) {
            Some(level) => levels.push(level),
            // The reference level always maps onto itself.
            None if ifd == view.resolved_ifd => return Err(PlanError::GeometryLimit),
            None => {}
        }
    }
    let key = GeometryKey::of(m.origin, &m.vertices, &m.indices);
    Ok(Some(SceneMesh {
        origin: m.origin,
        bounds: m.bounds,
        rect,
        levels,
        vertices: m.vertices,
        indices: m.indices,
        cells,
        error: m.error,
        key,
    }))
}
