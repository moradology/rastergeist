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
//!
//! A rectangle much larger than the view, or one that a hard projection bends,
//! can take millions of projections or more vertices than an index holds. Past
//! [`MAX_WHOLE_POINTS`] the mesh is *guarded* instead: adaptive cells that stay
//! clear of the widened camera are dropped before they are refined, and the
//! work is spread over steps ([`SceneFit`]). Its open edges lie off screen.
use crate::cover::{Conservativeness, mesh_box};
use crate::mesh::{self, GeometryKey, MeshConfig, MeshVertex};
use crate::{
    Camera3857, LevelOutcome, MeshLevel, MeshTopology, NativeView, Projection, TileCoverage,
    TileMesh, meets,
};
use pure_proj::CrsModel;
use rg_core::mercator::{Bounds, EMPTY, extend};
use rg_core::{Rect, SourceId};
use rg_format::{LevelIndex, SourceIndex};
use rg_georef::{
    Footprint, GeoGrid, InputBinding, NativeTileSpec, PlanError, Point, SourceGrids,
    ViewProjection, resolve_cached_grid, source_grids,
};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::BTreeMap;

/// Subdivisions per rectangle edge tried in turn, coarsest first.
const CELLS: [u8; 7] = [1, 2, 4, 8, 16, 32, 64];
/// Subdivisions a guarded mesh starts from: faces small enough to tell whether they can show.
const GUARDED_CELLS: u8 = 8;
/// The public quarter-pixel contract, accepted at the finest grid.
const MAX_ERROR_PX: f64 = 0.25;
/// Projections one scene may make, over every tessellation tried for its mesh
/// and tiles, before it is a [`PlanError::GeometryLimit`]. The vertex limit ends
/// a failing scene mesh within 2^24, but the work of its tiles grows with their
/// number: a 16,384 px raster in 256 px tiles across the antimeridian needs over 2^26.
pub(crate) const MAX_SCENE_POINTS: u64 = 1 << 27;
/// Projections spent on meshes of the whole rectangle before the camera bounds the work.
/// Analytics tiles get half as many again for meshes of their own.
const MAX_WHOLE_POINTS: u64 = 5 << 15;
/// Projections after which a guarded mesh waits for the next step.
const STEP_POINTS: u64 = 1 << 17;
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
    /// Reference-level texels the mesh covers, as far as it is not guarded. Its corner is the scene anchor:
    /// `q` runs over `[0, width] x [0, height]`.
    pub rect: Rect,
    pub levels: Vec<SceneLevel>,
    /// Index of the reference grid in the sorted sampling pyramid.
    pub ref_level: u16,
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
        let bounds = crate::mesh::vertex_bounds(&vertices);
        let key = GeometryKey::of(origin, &vertices, &indices);
        Self {
            origin,
            bounds,
            rect,
            ref_level: 0,
            levels,
            vertices,
            indices,
            cells: 1,
            error: 0.,
            key,
        }
    }

    /// This mesh's faces shared out among the tiles of its reference level: geometry for clip
    /// masks where a mesh of every tile takes too much work.
    fn shares(
        &self,
        level: &LevelIndex,
        ifd: u16,
        pieces: &[Bounds],
        camera: Camera3857,
    ) -> Vec<TileMesh> {
        let size = [level.tile_width, level.tile_height];
        let first = [self.rect.x0 / size[0], self.rect.y0 / size[1]];
        let corner = [self.rect.x0, self.rect.y0].map(f64::from);
        let across = self.rect.width().div_ceil(size[0]);
        // The faces that reach into each tile, and twice the area they cover of it.
        let mut tiles = Vec::new();
        tiles.resize_with(
            (across * self.rect.height().div_ceil(size[1])) as usize,
            || (Vec::new(), 0.),
        );
        for face in self.indices.chunks_exact(3) {
            let mut b = EMPTY;
            let mut uv = [([0.; 2], None); 3];
            for (p, &i) in uv.iter_mut().zip(face) {
                let px = self.vertices[usize::from(i)].px;
                p.0 = [corner[0] + f64::from(px[0]), corner[1] + f64::from(px[1])];
                extend(&mut b, p.0);
            }
            for ty in b[1] as u32 / size[1]..(b[3].ceil() as u32).div_ceil(size[1]) {
                for tx in b[0] as u32 / size[0]..(b[2].ceil() as u32).div_ceil(size[0]) {
                    let r = NativeTileSpec::physical(level, tx, ty);
                    let poly = mesh::clip_rect(&uv, [r.x0, r.y0, r.x1, r.y1].map(f64::from));
                    let mut area = 0.;
                    for pair in poly.windows(2) {
                        let [a, b, c] = [poly[0].0, pair[0].0, pair[1].0];
                        area += (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                    }
                    if area > 0. {
                        let tile = &mut tiles[((ty - first[1]) * across + tx - first[0]) as usize];
                        tile.0.extend_from_slice(face);
                        tile.1 += area;
                    }
                }
            }
        }
        // The tile that last took each vertex, and its index there.
        let mut taken = vec![(u32::MAX, 0); self.vertices.len()];
        let mut shares = Vec::new();
        for (i, (mut indices, covered)) in (0..).zip(tiles) {
            let (tx, ty) = (first[0] + i % across, first[1] + i / across);
            let r = NativeTileSpec::physical(level, tx, ty);
            let mut vertices = Vec::new();
            for index in &mut indices {
                let at = usize::from(*index);
                if taken[at].0 != i {
                    taken[at] = (i, vertices.len() as u16);
                    let mut v = self.vertices[at];
                    v.px[0] = (corner[0] - f64::from(r.x0) + f64::from(v.px[0])) as f32;
                    v.px[1] = (corner[1] - f64::from(r.y0) + f64::from(v.px[1])) as f32;
                    vertices.push(v);
                }
                *index = taken[at].1;
            }
            let tile = NativeTileSpec {
                tile_id: 0,
                primary_ifd: ifd,
                tx,
                ty,
                valid_rect: r,
            };
            let mut mesh =
                TileMesh::from_parts(tile, MeshLevel::Fine, self.origin, vertices, indices);
            mesh.topology = MeshTopology::Explicit(self.key);
            mesh.error = self.error;
            if covered < 2. * r.area() as f64 * (1. - 1e-9) {
                mesh.coverage = TileCoverage::Partial;
            }
            if meets(pieces, mesh_box(&mesh, Conservativeness::Footprint(camera))) {
                shares.push(mesh);
            }
        }
        shares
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
    cog: &SourceIndex,
    reference: &GeoGrid,
    level: &GeoGrid,
    src: &CrsModel,
    ifd: u16,
    rect: Rect,
) -> Option<SceneLevel> {
    // Rounding can put one side of a raster as wide as the world a turn away from the other.
    // Points inside it still tell where both sides of a north-up one are.
    let insets = [0., 0.25];
    let north_up = reference.pixel_to_crs.d == 0.;
    insets[..=usize::from(north_up)]
        .iter()
        .find_map(|&inset| level_map(cog, reference, level, src, ifd, rect, inset))
}

/// [`scene_level`] from points this share of the width inside `rect`.
fn level_map(
    cog: &SourceIndex,
    reference: &GeoGrid,
    level: &GeoGrid,
    src: &CrsModel,
    ifd: u16,
    rect: Rect,
    inset: f64,
) -> Option<SceneLevel> {
    let anchor = [f64::from(rect.x0), f64::from(rect.y0)];
    let (w, h) = (f64::from(rect.width()), f64::from(rect.height()));
    let left = anchor[0] + w * inset;
    let w = w * (1. - 2. * inset);
    let mut at = to_level(reference, level, src, [left, anchor[1]]);
    let dx = to_level(reference, level, src, [left + w, anchor[1]]);
    let dy = to_level(reference, level, src, [left, anchor[1] + h]);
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
    at[0] -= (left - anchor[0]) * scale[0];
    let whole = at.map(f64::floor);
    if whole.iter().any(|v| v.abs() > f64::from(i32::MAX)) {
        return None;
    }
    // The fraction stays below one after rounding to f32.
    let phase = std::array::from_fn(|i| ((at[i] - whole[i]) as f32).min(1f32.next_down()));
    let meta = cog.level(ifd).unwrap();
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

/// Resolve bindings before deduplicating scales. A fixed binding may name
/// the second of two same-scale IFDs (e.g. an independent sibling image).
fn compatible_levels(
    grids: &BTreeMap<SourceId, SourceGrids>,
    inputs: &[InputBinding],
) -> Result<Vec<(f64, u16, bool)>, PlanError> {
    let primary = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let cache = &grids[&primary];
    let mut levels = Vec::new();
    for i in 0..cache.source.levels() {
        let ifd = i as u16;
        if let Ok(level) = resolve_cached_grid(grids, inputs, ifd) {
            levels.push((
                cache.require(primary, ifd)?.decimation(),
                ifd,
                level.row_streaming,
            ));
        }
    }
    if levels.is_empty() {
        return Err(resolve_cached_grid(grids, inputs, 0).unwrap_err());
    }
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    levels.dedup_by(|a, b| a.0 == b.0);
    Ok(levels)
}

/// The scene mesh of a planned single view: one tessellation of the bounding
/// rectangle of `view`'s fine tiles, with the registered sampling pyramid.
/// `None` for a view without fine tiles.
pub fn plan_scene_mesh(
    sources: &BTreeMap<SourceId, SourceIndex>,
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
    let grids = source_grids(sources, inputs)?;
    let primary = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let src = rg_georef::crs_from_geo_keys(&grids[&primary].source.geo_keys())?;
    let compatible = compatible_levels(&grids, inputs)?;
    let points = Cell::new(0);
    let scene = SceneInputs {
        grids: &grids,
        inputs,
        src: &src,
        compatible: &compatible,
        pieces: &camera.pieces()?,
        points: &points,
    };
    let mut fit = SceneFit::default();
    loop {
        let mesh = build_scene(&scene, camera, rect, view.resolved_ifd, &mut fit)?;
        if fit.paused.is_none() {
            return Ok(mesh.map(|(m, _)| m));
        }
        // A guarded mesh pauses at a count of its step alone.
        fit.points += points.take();
    }
}

/// Registration already resolved by the caller. The paged planner builds every
/// grid, CRS model and compatible level once and reuses them for the scene mesh.
struct SceneInputs<'a> {
    grids: &'a BTreeMap<SourceId, SourceGrids<'a>>,
    inputs: &'a [InputBinding],
    src: &'a CrsModel,
    compatible: &'a [(f64, u16, bool)],
    pieces: &'a [Bounds],
    points: &'a Cell<u64>,
}

/// Build the paged display geometry directly on the source lattice. The outer
/// rectangle is tile-aligned for stable geometry on small resident pans. Tiles
/// are never tessellated or charged for gutters on this path.
pub fn plan_paged_scene(
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
) -> Result<(NativeView, Option<SceneMesh>), PlanError> {
    plan_paged_scene_with_masks(sources, inputs, camera, false)
}

/// Build fine-level tile geometry only when the CPU needs exact viewport masks.
pub fn plan_paged_scene_with_masks(
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    analytics: bool,
) -> Result<(NativeView, Option<SceneMesh>), PlanError> {
    let mut fit = SceneFit::default();
    loop {
        if let Some(planned) = fit.step(sources, inputs, camera, analytics)? {
            return Ok(planned);
        }
    }
}

/// A paged scene fit whose guarded mesh may take several steps.
#[derive(Default)]
pub struct SceneFit {
    /// Projections made by earlier steps.
    points: u64,
    paused: Option<mesh::Paused>,
}

impl SceneFit {
    /// Perform one bounded step of [`plan_paged_scene_with_masks`]. Every step of a fit takes
    /// the same arguments. `None` asks for another one.
    pub fn step(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        camera: Camera3857,
        analytics: bool,
    ) -> Result<Option<(NativeView, Option<SceneMesh>)>, PlanError> {
        plan_step(self, sources, inputs, camera, analytics)
    }
}

fn plan_step(
    fit: &mut SceneFit,
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    camera: Camera3857,
    analytics: bool,
) -> Result<Option<(NativeView, Option<SceneMesh>)>, PlanError> {
    let pieces = camera.pieces()?;
    let primary = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let grids = source_grids(sources, inputs)?;
    let cache = &grids[&primary];
    let points = Cell::new(0);
    let base = Projection::for_ifd(cache.source, 0, &points)?;
    let (footprints, scale) = camera.footprints(&base, &pieces);
    let compatible = compatible_levels(&grids, inputs)?;
    let (_, ifd, streaming) = compatible
        .iter()
        .rev()
        .find(|l| l.0 <= scale)
        .unwrap_or(&compatible[0]);
    let (ifd, streaming) = (*ifd, *streaming);
    let proj = Projection::for_ifd(cache.source, ifd, &points)?;
    let meta = cache.source.level(ifd).unwrap();
    let mut view = NativeView {
        resolved_ifd: ifd,
        row_streaming: streaming,
        ..NativeView::empty()
    };
    let mut rect: Option<Rect> = None;
    for (i, &piece) in pieces.iter().enumerate() {
        let bounds = if ifd == 0 {
            footprints[i].tile_bounds(proj.rect())
        } else {
            Footprint::new(&proj, piece).tile_bounds(proj.rect())
        };
        let range = |axis: usize, step: u32, limit: u32| {
            let step = f64::from(step);
            let lo = (((bounds[axis] - 2.) / step).floor() * step) as u32;
            let hi = (((bounds[axis + 2] + 2.) / step).ceil() * step) as u32;
            (lo.min(limit), hi.min(limit))
        };
        let (x0, x1) = range(0, meta.tile_width, meta.width);
        let (y0, y1) = range(1, meta.tile_height, meta.height);
        if x0 < x1 && y0 < y1 {
            rect = Some(rect.map_or(Rect::new(x0, y0, x1, y1), |r| {
                Rect::new(r.x0.min(x0), r.y0.min(y0), r.x1.max(x1), r.y1.max(y1))
            }));
        }
    }
    let mesh = match rect {
        Some(rect) => {
            let scene = SceneInputs {
                grids: &grids,
                inputs,
                src: &proj.src,
                compatible: &compatible,
                pieces: &pieces,
                points: &points,
            };
            build_scene(&scene, camera, rect, ifd, fit)?
        }
        None => None,
    };
    if fit.paused.is_some() {
        fit.points += points.get();
        return Ok(None);
    }
    if analytics && let Some((mesh, guarded)) = &mesh {
        let level = crate::level_meshes(
            &proj,
            ifd,
            camera,
            &pieces,
            (ifd == 0).then_some(footprints.as_slice()),
            MeshLevel::Fine,
            false,
            Some(if *guarded {
                0
            } else {
                MAX_WHOLE_POINTS * 3 / 2
            }),
            u64::MAX,
            None,
        );
        // The mesh in hand also serves where no grid of their own fits the tiles.
        (view.tiles, view.mesh_cells) = match level.ok().and_then(LevelOutcome::fit) {
            Some((tiles, cells, _)) => (tiles, cells),
            None => (
                mesh.shares(meta, ifd, &pieces, camera),
                u32::from(mesh.cells),
            ),
        };
        view.assign_tile_ids();
    }
    view.proj_points = fit.points + points.get();
    Ok(Some((view, mesh.map(|(m, _)| m))))
}

fn build_scene(
    scene: &SceneInputs,
    camera: Camera3857,
    rect: Rect,
    reference_ifd: u16,
    fit: &mut SceneFit,
) -> Result<Option<(SceneMesh, bool)>, PlanError> {
    let SceneInputs {
        grids,
        inputs,
        src,
        compatible,
        pieces,
        points,
    } = *scene;
    let primary = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let cache = &grids[&primary];
    let cog = cache.source;
    let reference = cache.require(primary, reference_ifd)?;
    let proj = Projection {
        src: Cow::Borrowed(src),
        ifd: cog.level(reference_ifd).unwrap(),
        grid: Cow::Borrowed(reference),
        points,
    };
    let spec = NativeTileSpec {
        tile_id: 0,
        primary_ifd: reference_ifd,
        tx: 0,
        ty: 0,
        valid_rect: rect,
    };
    let config = MeshConfig {
        cells: GUARDED_CELLS,
        role: MeshLevel::Fine,
        refine_perimeter: false,
        camera,
        pieces,
        max_points: MAX_WHOLE_POINTS,
    };
    let mut domain = mesh::Domain::for_ifd(&proj);
    let mut built = None;
    let mut inaccurate = false;
    for (i, &cells) in CELLS.iter().chain(&[1]).enumerate() {
        if fit.paused.is_some() {
            break;
        }
        if i == CELLS.len() {
            // Uniform cells miss a continental outline by a little. Spend the
            // vertices where the projection bends instead.
            let Some(refined) = domain.refined(&proj).filter(|_| inaccurate) else {
                break;
            };
            domain = refined;
        }
        let config = MeshConfig { cells, ..config };
        match mesh::build(&proj, spec, &domain, config) {
            // A grid too coarse for its chart: refine. Without work left, all the others fail.
            Err(PlanError::GeometryLimit) => continue,
            Err(err) => return Err(err),
            // Nothing of the rectangle reaches the camera at this tessellation.
            Ok(None) => {}
            Ok(Some((m, refinement_error))) => {
                let last = i + 1 >= CELLS.len();
                if refinement_error <= mesh::TARGET_ERROR_PX
                    || (last && refinement_error <= MAX_ERROR_PX)
                {
                    built = Some((m, cells));
                    break;
                }
                inaccurate = last;
            }
        }
    }
    let guarded = built.is_none();
    if guarded {
        let config = MeshConfig {
            max_points: MAX_SCENE_POINTS.saturating_sub(fit.points),
            ..config
        };
        let guard = camera.guard().pieces()?;
        let paused = &mut fit.paused;
        match mesh::build_guarded(&proj, spec, config, &guard, STEP_POINTS, paused)? {
            Some((_, error)) if error > MAX_ERROR_PX => return Err(PlanError::GeometryLimit),
            Some((m, _)) => built = Some((m, GUARDED_CELLS)),
            // Paused, or nothing of the rectangle reaches the camera.
            None => {}
        }
    }
    let Some((m, cells)) = built else {
        return Ok(None);
    };
    let mut levels = Vec::new();
    for &(_, ifd, _) in compatible {
        let grid = cache.require(primary, ifd)?;
        if let Some(level) = scene_level(cog, reference, grid, src, ifd, rect) {
            levels.push(level);
        }
    }
    levels.sort_by(|a, b| a.octave.total_cmp(&b.octave));
    // WebGL2 uniform budget. Retain the active neighbourhood and a coarse fallback.
    if levels.len() > 16 {
        let reference_index = levels
            .iter()
            .position(|l| l.ifd == reference_ifd)
            .unwrap_or(0);
        let start = reference_index.saturating_sub(7).min(levels.len() - 16);
        let root = *levels.last().unwrap();
        levels = levels[start..start + 15].to_vec();
        levels.push(root);
    }
    let key = GeometryKey::of(m.origin, &m.vertices, &m.indices);
    let mesh = SceneMesh {
        origin: m.origin,
        bounds: m.bounds,
        rect,
        ref_level: levels
            .iter()
            .position(|l| l.ifd == reference_ifd)
            .ok_or(PlanError::GeometryLimit)? as u16,
        levels,
        vertices: m.vertices,
        indices: m.indices,
        cells,
        error: m.error,
        key,
    };
    Ok(Some((mesh, guarded)))
}
