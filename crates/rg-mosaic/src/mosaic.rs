//! Native mosaic geometry, shared GPU level selection and tile execution order.
use rg_core::mercator::{Bounds, EMPTY, WORLD, extend, touches};
use rg_core::{CompositeKind, PixelFormat, SourceId, TileCoord};
use rg_format::SourceIndex;
use rg_mesh::*;
use rg_plan::*;
use std::collections::{BTreeMap, BTreeSet};
mod overlap;
use crate::cover::{Conservativeness, OcclusionRule, Seam, SeamEdges, mesh_box};
pub use overlap::{OverlapDag, OverlapDagBuilder, ScreenMask};
use std::collections::VecDeque;

mod mask_cache;
pub use mask_cache::MaskCache;
mod resident;
use resident::{RectangleProof, ResidentFootprint};
use std::ops::Range;

/// One scene in bottom-to-top painter order. Bounds, when supplied by a catalog,
/// must enclose the entire scene in EPSG:3857 (unwrapped X at the dateline).
#[derive(Clone, Debug)]
pub struct MosaicScene {
    pub inputs: Vec<InputBinding>,
    pub bounds: Option<[f64; 4]>,
}

/// Completed textures for the submitted expression, grouped by ordered input bindings.
pub type MosaicResidency = BTreeMap<Vec<InputBinding>, BTreeSet<TileCoord>>;

/// Opacity of complete textures of the submitted expression. A key certifies
/// that every texel is valid; holes in any other texture can reveal lower scenes.
#[derive(Clone, Debug)]
pub struct ResidentPixels {
    pub opaque: MosaicResidency,
    /// Retain hidden neighbours needed to filter the edge of an exposed tile.
    pub bilinear: bool,
}

impl Default for ResidentPixels {
    fn default() -> Self {
        // Without sampler state, keep every bilinear gutter donor.
        Self {
            opaque: MosaicResidency::new(),
            bilinear: true,
        }
    }
}

impl MosaicScene {
    pub fn intersects(&self, camera: Camera3857) -> Result<bool, PlanError> {
        self.bounds.map_or(Ok(true), |b| camera.intersects(b))
    }
}

/// What a host must honor when drawing a layout: the static halves of
/// [`MosaicLayout::needs_draw_floor`] and [`MosaicLayout::coarse_preview`].
/// Dynamic overlap cancellation is reported separately by the frontier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawRequirements {
    /// Draw at least 1/[`MOSAIC_MIN_DRAW_FRACTION`] of the planned camera.
    ///
    /// [`MOSAIC_MIN_DRAW_FRACTION`]: rg_mesh::cover::MOSAIC_MIN_DRAW_FRACTION
    pub needs_draw_floor: bool,
    /// A coarse-only preview below the floor leaves no hole.
    pub coarse_preview: bool,
}

pub struct MosaicPlan {
    /// Static floor and preview eligibility of `view`.
    pub draw: DrawRequirements,
    pub plan: Plan,
    pub view: MosaicView,
    pub scene_ids: Vec<usize>,
    pub coarse_units: usize,
    pub overlap: Option<OverlapDag>,
}

/// The merged manifest of every visible scene in painter order. Unlike a
/// single-scene [`NativeView`] it has no resolved IFD: each scene resolves its
/// own ([`MosaicLayout::resolved`]), and the wire header carries zero.
#[derive(Debug, PartialEq)]
pub struct MosaicView {
    pub tiles: Vec<TileMesh>,
    pub mesh_cells: u32,
    pub max_err_micro_px: u32,
    pub row_streaming: bool,
    pub proj_points: u64,
}

impl MosaicView {
    fn empty() -> Self {
        Self {
            tiles: vec![],
            mesh_cells: 0,
            max_err_micro_px: 0,
            row_streaming: true,
            proj_points: 0,
        }
    }
}

fn opaque(cog: &SourceIndex) -> bool {
    cog.opaque()
}

type Point = [f64; 2];

fn mesh_bounds(mesh: &TileMesh) -> Bounds {
    mesh_box(mesh, Conservativeness::Vertices)
}

/// Boundaries of the *fine* mesh. Match edges by native pixel topology; a
/// different packed position for a shared vertex leaves both edges as barriers.
/// Coarse and fine have independent tessellations and must never cancel edges.
struct Coverage {
    /// Indices of the covering fine tiles in the scene view.
    fine: Vec<usize>,
    barriers: Vec<Bounds>,
    screen_pixel: Point,
    max_projection_error: f64,
}

impl Coverage {
    fn new(view: &NativeView, camera: Camera3857, fine: Vec<usize>) -> Self {
        let mut edges = SeamEdges::default();
        let mut barriers = Vec::new();
        let mut barrier = |a: Point, b: Point| {
            barriers.push([
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[0].max(b[0]),
                a[1].max(b[1]),
            ]);
        };
        for &i in &fine {
            let m = &view.tiles[i];
            let r = m.tile.valid_rect;
            let vertices: Vec<_> = m
                .vertices
                .iter()
                .map(|&v| {
                    let uv = [
                        (f64::from(r.x0) + f64::from(v.px[0])).to_bits(),
                        (f64::from(r.y0) + f64::from(v.px[1])).to_bits(),
                    ];
                    (uv, m.position(v))
                })
                .collect();
            for tri in m.indices.chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| vertices[usize::from(i)]);
                for ((u, p), (v, q)) in [(a, b), (b, c), (c, a)] {
                    match edges.add_unique(u, v, [p, q]) {
                        Seam::Open => {}
                        Seam::Cancelled { prev, new } => {
                            if prev != new {
                                barrier(new[0], new[1]);
                                barrier(prev[0], prev[1]);
                            }
                        }
                        Seam::Stacked([old_p, old_q]) => barrier(old_p, old_q),
                    }
                }
            }
        }
        for (_, [a, b]) in edges.into_edges() {
            barrier(a, b);
        }
        let max_projection_error = fine.iter().map(|&i| view.tiles[i].error).fold(0., f64::max);
        Self {
            fine,
            barriers,
            max_projection_error,
            screen_pixel: [
                (camera.bounds[2] - camera.bounds[0]) / f64::from(camera.width),
                (camera.bounds[3] - camera.bounds[1]) / f64::from(camera.height),
            ],
        }
    }

    fn covers(&self, upper: &NativeView, bounds: Bounds) -> bool {
        // Include one screen pixel on all sides for raster subpixel rounding.
        let [x0, y0, x1, y1] = bounds;
        let [dx, dy] = self
            .screen_pixel
            .map(|step| step * (1. + self.max_projection_error));
        let b = [x0 - dx, y0 - dy, x1 + dx, y1 + dy];
        if self.barriers.iter().any(|&edge| touches(edge, b)) {
            return false;
        }
        // With no boundary entering the box the oriented triangle multiplicity
        // is constant throughout. Certify a nonzero multiplicity at an interior
        // point directly, avoiding ray crossings on horizontal edges/vertex rows.
        let p = [b[0] + (b[2] - b[0]) * 0.37, b[1] + (b[3] - b[1]) * 0.61];
        let mut multiplicity = 0i64;
        for m in self
            .fine
            .iter()
            .map(|&i| &upper.tiles[i])
            .filter(|m| touches(mesh_bounds(m), [p[0], p[1], p[0], p[1]]))
        {
            for tri in m.indices.chunks_exact(3) {
                let [a, b, c] =
                    [tri[0], tri[1], tri[2]].map(|i| m.position(m.vertices[usize::from(i)]));
                let sides = [(a, b), (b, c), (c, a)].map(|(a, b)| {
                    let l = (b[0] - a[0]) * (p[1] - a[1]);
                    let r = (b[1] - a[1]) * (p[0] - a[0]);
                    let tol = 16. * f64::EPSILON * (l.abs() + r.abs());
                    if l - r > tol {
                        1
                    } else if r - l > tol {
                        -1
                    } else {
                        0
                    }
                });
                if sides.contains(&1) && sides.contains(&-1) {
                    continue;
                }
                if sides.contains(&0) {
                    return false;
                }
                multiplicity += sides[0];
            }
        }
        multiplicity != 0
    }
}

struct SceneView {
    id: usize,
    view: NativeView,
    coverage: Option<Coverage>,
    /// Complete, valid fine textures the host already holds for this scene.
    resident: Option<ResidentFootprint>,
    skipped: rg_mesh::ResidentSkips,
    rank: usize,
    scales: Vec<f64>,
    footprint: Bounds,
    weight: f64,
}

/// A planned upper tile on a lower tile's registration (IFD and tile key).
/// Ordered so the strongest witness is the maximum: exact, then coarse.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Witness {
    /// Both meshes have the same packed origin and outline, so they cover the
    /// same fragments at any drawable size. Otherwise paired and fine-only
    /// plans (or different grids) may chord a curved boundary differently,
    /// within both meshes' projection error: a proof padded in camera pixels.
    exact: bool,
    /// The witness is a coarse tile, which a coarse-only preview also paints.
    coarse: bool,
}

/// Directed boundary edges of a mesh, keyed by packed vertex bits.
fn outline(m: &TileMesh) -> BTreeSet<([u32; 4], [u32; 4])> {
    let key = |i: u16| {
        let v = m.vertices[usize::from(i)];
        [v.off_hi[0], v.off_hi[1], v.off_lo[0], v.off_lo[1]].map(f32::to_bits)
    };
    let mut edges = BTreeSet::new();
    for &[i, j, k] in m.indices.as_chunks::<3>().0 {
        for (a, b) in [(i, j), (j, k), (k, i)] {
            let (a, b) = (key(a), key(b));
            if !edges.remove(&(b, a)) {
                edges.insert((a, b));
            }
        }
    }
    edges
}

/// Two meshes with the same packed origin and outline rasterize the same
/// fragments, whatever their interior triangulation or level.
fn same_outline(a: &TileMesh, b: &TileMesh) -> bool {
    a.origin.map(f64::to_bits) == b.origin.map(f64::to_bits) && outline(a) == outline(b)
}

impl SceneView {
    /// An opaque upper scene hides a lower tile on the same pixel-edge grid
    /// that it also plans (a fine upper hides either level; a coarse upper only
    /// a coarse lower), or a lower tile its fine coverage certifies. Equal
    /// footprints may still be tessellated differently (paired underlay
    /// perimeters, or another grid size), so registration is exact only for
    /// an identical outline; otherwise it pads by the meshes' error, as
    /// coverage pads by a planned camera pixel.
    ///
    /// With viewport analytics only the registration test applies: analytics
    /// need exact native-center ownership, which a sampled envelope cannot prove.
    fn occludes(
        &self,
        tile: &TileMesh,
        same_grid: bool,
        camera: Camera3857,
        analytics: bool,
    ) -> Option<rg_mesh::Occlusion> {
        let c = self.coverage.as_ref()?;
        let planned = |screen, coarse| rg_mesh::Occlusion {
            resident: false,
            screen,
            coarse,
        };
        if let Some(w) = self.registered_witness(tile, same_grid) {
            return Some(planned(!w.exact, w.exact && w.coarse));
        }
        (!analytics
            && c.covers(
                &self.view,
                mesh_box(tile, Conservativeness::Footprint(camera)),
            ))
        .then(|| planned(true, false))
    }

    /// The strongest tile this opaque scene plans on the lower tile's
    /// registration that hides it ([`OcclusionRule::Geometric`]: settled frames
    /// draw no underlays, so a coarse upper cannot hide a fine lower). A
    /// witness with another outline counts (as a padded proof) only while both
    /// meshes' errors fit one camera pixel. A coarse upper the host later
    /// drops is covered by the host's preview rule (see
    /// [`MosaicLayout::coarse_preview`]).
    fn registered_witness(&self, tile: &TileMesh, same_grid: bool) -> Option<Witness> {
        if !same_grid || self.coverage.is_none() {
            return None;
        }
        let key = tile.tile.coord();
        let mut best = None;
        for upper in &self.view.tiles {
            if upper.tile.coord() != key
                || !OcclusionRule::Geometric.admits(upper.level, tile.level)
            {
                continue;
            }
            let coarse = upper.level == MeshLevel::Underlay;
            let exact = same_outline(upper, tile);
            if !exact && upper.error + tile.error >= 1. {
                continue;
            }
            let w = Witness { exact, coarse };
            best = best.max(Some(w));
            if exact && coarse {
                break;
            }
        }
        best
    }
}

/// Same CRS, full-resolution grid and tiling: every IFD and tile coincides.
pub fn same_grid(a: &SourceIndex, b: &SourceIndex) -> bool {
    a.epsg().is_some()
        && a.epsg() == b.epsg()
        && a.geo_keys().raster_type == b.geo_keys().raster_type
        && a.levels() == b.levels()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            (x.width, x.height, x.tile_width, x.tile_height)
                == (y.width, y.height, y.tile_width, y.tile_height)
                && x.pixel_to_crs == y.pixel_to_crs
        })
}

struct UpperViews<'a> {
    upper: &'a [SceneView],
    camera: Camera3857,
    /// Whether each upper scene shares the lower scene's grid.
    same: Vec<bool>,
    /// Whether each resident upper scene shares the lower scene's CRS, so
    /// native pixel dimensions compare directly.
    common_crs: Vec<bool>,
    has_resident: bool,
    lower_grids: rg_georef::SourceGrids<'a>,
    bilinear: bool,
    analytics: bool,
}

impl UpperViews<'_> {
    /// The best exact registration witness among upper scenes: `Some(true)`
    /// for a coarse one, which the coarse level alone also paints. Witnesses
    /// with another outline are padded proofs and never qualify.
    fn exact_witness(&self, tile: &TileMesh) -> Option<bool> {
        let mut witness = None;
        for (s, &same) in self.upper.iter().zip(&self.same) {
            match s.registered_witness(tile, same) {
                Some(Witness {
                    exact: true,
                    coarse: true,
                }) => return Some(true),
                Some(Witness { exact: true, .. }) => witness = Some(false),
                _ => {}
            }
        }
        witness
    }

    /// Prefer exact (and coarse) registration witnesses to a camera-pixel
    /// proof, so the drawable floor and coarse preview are needed only when
    /// no other proof hides the tile.
    fn strongest(&self, tile: &TileMesh, found: rg_mesh::Occlusion) -> rg_mesh::Occlusion {
        if !found.screen && (found.coarse || tile.level == MeshLevel::Fine) {
            return found;
        }
        match self.exact_witness(tile) {
            Some(coarse) => rg_mesh::Occlusion {
                screen: false,
                coarse: coarse || found.coarse,
                ..found
            },
            None => found,
        }
    }

    fn resident_occlusion(&self, tile: &TileMesh) -> Option<rg_mesh::Occlusion> {
        let resident = |screen| rg_mesh::Occlusion {
            resident: true,
            screen,
            coarse: false,
        };
        let grid = self.lower_grids.get(tile.tile.primary_ifd).ok()?;
        // Analytics need exact native-center ownership (half-open native
        // predicates and exact forward projections). Never drop analytics
        // work from closed-rectangle unions or sampled curved envelopes. Both
        // display proofs below pad by planned camera pixels.
        let mut proof = (!self.analytics)
            .then(|| RectangleProof::new(tile, self.lower_grids.source, grid, self.camera));
        let lower_step = std::cell::OnceCell::new();
        for (i, scene) in self.upper.iter().enumerate() {
            let Some(footprint) = &scene.resident else {
                continue;
            };
            if !(self.common_crs[i] && footprint.at_least_as_fine(grid)) {
                let min = lower_step.get_or_init(|| resident::mesh_steps(tile).map(|s| s.0));
                if !min
                    .zip(footprint.max_texel_step(&scene.view))
                    .is_some_and(|(min, max)| max <= min)
                {
                    continue;
                }
            }
            if self.common_crs[i] && footprint.coincides(&scene.view, tile, grid) {
                return Some(resident(false));
            }
            if let Some(proof) = &mut proof {
                if footprint.interior_covers(&scene.view, proof.footprint) {
                    return Some(resident(true));
                }
                for rect in &footprint.rectangles {
                    if proof.add(rect) {
                        return Some(resident(true));
                    }
                }
            }
        }
        proof.is_some_and(|p| p.complete()).then(|| resident(true))
    }
}

impl rg_mesh::MeshOcclusion for UpperViews<'_> {
    fn hidden(&self, tile: &TileMesh) -> Option<rg_mesh::Occlusion> {
        // Only complete, currently drawable fine textures of higher painter
        // layers can satisfy another layer. An underlay never hides a zoom upgrade.
        let found = self
            .has_resident
            .then(|| self.resident_occlusion(tile))
            .flatten()
            .or_else(|| {
                self.upper
                    .iter()
                    .zip(&self.same)
                    .find_map(|(s, &same)| s.occludes(tile, same, self.camera, self.analytics))
            })?;
        Some(self.strongest(tile, found))
    }

    fn filtered(&self) -> bool {
        self.bilinear
    }

    fn covers_centres(&self, tile: &TileMesh, region: rg_core::Rect) -> bool {
        let origin = tile.tile.valid_rect;
        let lo = [
            (region.x0 - origin.x0) as f32,
            (region.y0 - origin.y0) as f32,
        ];
        let hi = [
            (region.x1 - origin.x0) as f32,
            (region.y1 - origin.y0) as f32,
        ];
        let mut bounds = EMPTY;
        for tri in tile.indices.chunks_exact(3) {
            let v = [tri[0], tri[1], tri[2]].map(|i| tile.vertices[usize::from(i)]);
            if (0..2).any(|axis| {
                v.iter().all(|p| p.px[axis] < lo[axis]) || v.iter().all(|p| p.px[axis] > hi[axis])
            }) {
                continue;
            }
            for vertex in v {
                extend(&mut bounds, tile.position(vertex));
            }
        }
        bounds == EMPTY
            || self.upper.iter().any(|s| {
                s.coverage
                    .as_ref()
                    .is_some_and(|c| c.covers(&s.view, bounds))
            })
    }
}

/// Weight visible area by distance from the viewport center. Normalize in
/// viewport units so the decision is independent of zoom and output size.
fn priority(view: &NativeView, camera: Camera3857) -> (Bounds, f64) {
    let [x0, y0, x1, y1] = camera.bounds;
    let (w, h) = (x1 - x0, y1 - y0);
    let mut area = 0.;
    let mut footprint = EMPTY;
    for mesh in view.tiles.iter().filter(|m| m.level == MeshLevel::Fine) {
        let [l, b, r, t] = mesh_bounds(mesh);
        let shift = (((x0 + x1 - l - r) * 0.5) / WORLD).round() * WORLD;
        let (l, r) = (
            ((l + shift - x0) / w).clamp(0., 1.),
            ((r + shift - x0) / w).clamp(0., 1.),
        );
        let (b, t) = (((b - y0) / h).clamp(0., 1.), ((t - y0) / h).clamp(0., 1.));
        extend(&mut footprint, [l, b]);
        extend(&mut footprint, [r, t]);
        let radius2 = (r + l - 1.).powi(2) + (t + b - 1.).powi(2);
        area += (r - l) * (t - b) / (1. + radius2);
    }
    // Touching and one-screen-pixel neighbours share a level constraint.
    let (dx, dy) = (
        0.5 / f64::from(camera.width),
        0.5 / f64::from(camera.height),
    );
    (
        [
            footprint[0] - dx,
            footprint[1] - dy,
            footprint[2] + dx,
            footprint[3] + dy,
        ],
        area,
    )
}

/// Build one scene's view against the already fitted upper scenes.
#[allow(clippy::too_many_arguments)]
fn build_scene(
    sources: &BTreeMap<SourceId, SourceIndex>,
    scenes: &[MosaicScene],
    camera: Camera3857,
    gpu: u64,
    identity_band: bool,
    analytics: bool,
    have: &MosaicResidency,
    pixels: &ResidentPixels,
    bottom: usize,
    id: usize,
    ranks: (usize, usize),
    upper: &[SceneView],
) -> Result<SceneView, PlanError> {
    let (min_rank, max_rank) = ranks;
    let scene = &scenes[id];
    let primary = |id: usize| &sources[&scenes[id].inputs[0].source];
    let occluders = UpperViews {
        upper,
        camera,
        lower_grids: rg_georef::SourceGrids::new(primary(id)),
        has_resident: upper.iter().any(|s| s.resident.is_some()),
        common_crs: upper
            .iter()
            .map(|s| s.resident.is_some() && rg_georef::equivalent_crs(primary(id), primary(s.id)))
            .collect(),
        bilinear: pixels.bilinear,
        analytics,
        same: upper
            .iter()
            .map(|s| same_grid(primary(s.id), primary(id)))
            .collect(),
    };
    let culling = upper
        .iter()
        .any(|s| s.coverage.is_some() || s.resident.is_some())
        .then_some(&occluders as &dyn rg_mesh::MeshOcclusion);
    // A resident overview of this scene can stand in for its underlay.
    let resident: Vec<_> = have
        .get(&scene.inputs)
        .map_or_else(Vec::new, |keys| keys.iter().copied().collect());
    let (view, rank, scales, skipped) = rg_mesh::plan_native_view_from_rank(
        sources,
        &scene.inputs,
        camera,
        gpu,
        &resident,
        rg_mesh::RankRange {
            min: min_rank,
            max_inclusive: max_rank,
        },
        culling,
    )?;
    let can_cover = id != bottom
        && !view.tiles.is_empty()
        && identity_band
        && scene.inputs.len() == 1
        && opaque(&sources[&scene.inputs[0].source]);
    let fine = || {
        view.tiles
            .iter()
            .enumerate()
            .filter_map(|(i, m)| (m.level == MeshLevel::Fine).then_some(i))
    };
    let coverage = can_cover.then(|| Coverage::new(&view, camera, fine().collect()));
    // Complete resident fine textures cover lower scenes when the source
    // proves them opaque or the host certified every texel valid.
    let certified = pixels.opaque.get(&scene.inputs);
    let resident = match have.get(&scene.inputs) {
        Some(drawable) if id != bottom && !drawable.is_empty() => {
            let indices = fine()
                .filter(|&i| {
                    let key = view.tiles[i].tile.coord();
                    drawable.contains(&key)
                        && (can_cover || certified.is_some_and(|set| set.contains(&key)))
                })
                .collect();
            ResidentFootprint::new(&view, primary(id), camera, indices)
        }
        _ => None,
    };
    let (footprint, weight) = priority(&view, camera);
    Ok(SceneView {
        id,
        view,
        coverage,
        resident,
        skipped,
        rank,
        scales,
        footprint,
        weight,
    })
}

enum FitStage {
    /// Building the initial views top-down; `top_first` is top-first.
    Initial { top_first: Vec<SceneView> },
    /// Repairing scale ceilings and the GPU budget; `views` is in painter order.
    /// `cascade` holds lower layers still to re-evaluate after an opaque
    /// footprint changed (popped from the back, i.e. top-down).
    Repair {
        views: Vec<SceneView>,
        last: Vec<usize>,
        cascade: Vec<usize>,
    },
    /// The layout was handed out by [`MosaicFit::advance`].
    Finished,
}

/// Progress of one bounded [`MosaicFit::advance`]. A layout exists only in
/// `Done`, so a partially fitted mosaic is unrepresentable.
pub enum Step {
    Pending,
    Done(MosaicLayout),
}

/// Resumable mosaic geometry fit. Each [`MosaicFit::advance`] performs at
/// most one scene view build, so a host can interleave planning of 16-64
/// scenes with frames and input. Driving it to completion yields exactly the
/// layout of [`MosaicLayout::build`], which is implemented on top of it.
pub struct MosaicFit {
    kind: CompositeKind,
    camera: Camera3857,
    gpu: u64,
    identity_band: bool,
    analytics: bool,
    /// Visible physical layers in painter order (last occurrence of equal bindings).
    visible_ids: Vec<usize>,
    stage: FitStage,
    /// Scene view builds performed so far (telemetry and tests).
    pub steps: usize,
    /// Native pixels of the tiles planned by the last step (work units).
    last_cost: u64,
}

fn tiles_area(tiles: &[TileMesh]) -> u64 {
    tiles
        .iter()
        .map(|m| m.tile.valid_rect.area())
        .sum::<u64>()
        .max(1)
}

fn visible_indices(
    scenes: &[MosaicScene],
    camera: Camera3857,
    unique: bool,
) -> Result<Vec<usize>, PlanError> {
    // Under one program (`unique`), equal bindings evaluate to identical values and validity. In
    // A/B/A the last A owns every valid A pixel; its holes also occur in the
    // first A. Plan that physical layer once, retaining its last painter index.
    let mut visible_ids = Vec::new();
    let mut last_occurrence = BTreeMap::new();
    for (id, scene) in scenes.iter().enumerate() {
        if scene.intersects(camera)? {
            if unique {
                last_occurrence.insert(scene.inputs.as_slice(), id);
            } else {
                visible_ids.push(id);
            }
        }
    }
    visible_ids.extend(last_occurrence.into_values());
    visible_ids.sort_unstable();
    Ok(visible_ids)
}

impl MosaicFit {
    pub fn new(
        scenes: &[MosaicScene],
        camera: Camera3857,
        gpu: u64,
        identity_band: bool,
    ) -> Result<Self, PlanError> {
        Self::for_kind(
            scenes,
            camera,
            gpu,
            identity_band,
            CompositeKind::FirstValid,
        )
    }

    fn for_kind(
        scenes: &[MosaicScene],
        camera: Camera3857,
        gpu: u64,
        identity_band: bool,
        kind: CompositeKind,
    ) -> Result<Self, PlanError> {
        let visible_ids = visible_indices(scenes, camera, kind.prunable())?;
        Ok(Self {
            camera,
            gpu,
            kind,
            identity_band: identity_band && kind.prunable(),
            analytics: false,
            visible_ids,
            stage: FitStage::Initial {
                top_first: Vec::new(),
            },
            steps: 0,
            last_cost: 0,
        })
    }

    /// With viewport analytics, retain any lower tile whose exact native-center
    /// clip mask has not been proved empty: never drop analytics work through
    /// display-only rectangle unions or sampled curved envelopes.
    pub fn with_analytics(mut self, analytics: bool) -> Self {
        self.analytics = analytics;
        self
    }

    /// Work units (native pixels of the planned tiles) of the last step, so a
    /// host budget in output pixels also bounds planning.
    pub fn last_step_cost(&self) -> u64 {
        self.last_cost
    }

    /// Perform one bounded step: at most one scene view build. Returns the
    /// finished layout once the fit is complete (immediately for a mosaic with
    /// no visible scene). Must not be called again after `Done`.
    pub fn advance(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        have: &MosaicResidency,
    ) -> Result<Step, PlanError> {
        self.advance_with_resident_pixels(sources, scenes, have, &ResidentPixels::default())
    }

    /// As [`Self::advance`], with the opacity of resident textures: complete,
    /// valid upper textures can then hide lower tiles (incremental pan).
    pub fn advance_with_resident_pixels(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        have: &MosaicResidency,
        pixels: &ResidentPixels,
    ) -> Result<Step, PlanError> {
        let (camera, gpu, identity, analytics) =
            (self.camera, self.gpu, self.identity_band, self.analytics);
        // Source display residency and upper-scene witnesses do not describe a derived texture.
        let no_residency = MosaicResidency::new();
        let no_pixels = ResidentPixels::default();
        let (have, pixels) = if self.kind.prunable() {
            (have, pixels)
        } else {
            (&no_residency, &no_pixels)
        };
        let bottom = self.visible_ids.first().copied().unwrap_or(usize::MAX);
        let build = |id: usize, ranks: (usize, usize), upper: &[SceneView]| {
            build_scene(
                sources,
                scenes,
                camera,
                gpu,
                identity,
                analytics,
                have,
                pixels,
                bottom,
                id,
                ranks,
                if self.kind.prunable() { upper } else { &[] },
            )
        };
        self.last_cost = 1;
        match &mut self.stage {
            FitStage::Finished => panic!("MosaicFit::advance after Done"),
            FitStage::Initial { .. } if self.visible_ids.is_empty() => {
                self.stage = FitStage::Finished;
                Ok(Step::Done(assemble(Vec::new(), self.kind)))
            }
            // The top layer establishes coverage before lower levels are tested
            // against the GPU cap. Fully hidden tiles need no texture or mesh storage.
            FitStage::Initial { top_first } => {
                let id = self.visible_ids[self.visible_ids.len() - 1 - top_first.len()];
                let view = build(id, (0, usize::MAX), top_first)?;
                self.last_cost = tiles_area(&view.view.tiles);
                top_first.push(view);
                self.steps += 1;
                if top_first.len() == self.visible_ids.len() {
                    let views: Vec<_> = std::mem::take(top_first).into_iter().rev().collect();
                    // Keep established scale ceilings when a change in tessellation shifts
                    // a footprint by a fraction of a pixel. Each repair then tightens a
                    // ceiling or advances a rank, including across missing overview levels.
                    let last = views.iter().map(|s| s.scales.len() - 1).collect();
                    self.stage = FitStage::Repair {
                        views,
                        last,
                        cascade: Vec::new(),
                    };
                }
                Ok(Step::Pending)
            }
            FitStage::Repair {
                views,
                last,
                cascade,
            } => {
                // A changed opaque footprint can expose or hide tiles at any lower
                // layer. Re-evaluate them in painter order at the selected ranks.
                // Advance the cursor only once the rebuild succeeded.
                if let Some(&j) = cascade.last() {
                    views[j] = build(views[j].id, (views[j].rank, last[j]), &views[j + 1..])?;
                    cascade.pop();
                    self.last_cost = tiles_area(&views[j].view.tiles);
                    self.steps += 1;
                    return Ok(Step::Pending);
                }
                let adjacent: Vec<Vec<usize>> = views
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        (0..views.len())
                            .filter(|&j| i != j && touches(a.footprint, views[j].footprint))
                            .collect()
                    })
                    .collect();
                // Propagate coarsest feasible scales through touching footprints. This
                // prevents an irreversible jump across a missing overview when a pinned
                // neighbour cannot follow. A pyramid level is a factor of two in scale.
                loop {
                    let mut changed = false;
                    for (i, scene) in views.iter().enumerate() {
                        let ceiling = adjacent[i]
                            .iter()
                            .map(|&j| views[j].scales[last[j]] * 2.)
                            .fold(f64::INFINITY, f64::min);
                        let feasible = scene.scales[..=last[i]]
                            .iter()
                            .rposition(|&d| d <= ceiling)
                            .ok_or(PlanError::GpuBudget)?;
                        changed |= feasible != last[i];
                        last[i] = feasible;
                    }
                    if !changed {
                        break;
                    }
                }
                let costs: Vec<u64> = views
                    .iter()
                    .map(|s| s.view.tiles.iter().map(TileMesh::gpu_bytes).sum())
                    .collect();
                let scale = |i: usize| views[i].scales[views[i].rank];
                let too_coarse = (0..views.len()).find(|&i| views[i].rank > last[i]);
                let behind = (0..views.len())
                    .filter(|&i| adjacent[i].iter().any(|&j| scale(j) > 2. * scale(i)))
                    .min_by(|&i, &j| scale(i).total_cmp(&scale(j)));
                if too_coarse.is_none()
                    && behind.is_none()
                    && (!self.kind.prunable() || costs.iter().sum::<u64>() <= gpu)
                {
                    let views = std::mem::take(views);
                    self.stage = FitStage::Finished;
                    return Ok(Step::Done(assemble(views, self.kind)));
                }
                // Repair initial scale differences first. Under pressure prefer a
                // single-level change; if both neighbours lack an intermediate IFD,
                // the next iteration will bring the second scene along.
                let (i, min_rank) = if let Some(i) = too_coarse {
                    (i, 0)
                } else if let Some(i) = behind {
                    (i, views[i].rank + 1)
                } else {
                    let i = (0..views.len())
                        .filter(|&i| costs[i] > 0 && views[i].rank < last[i])
                        .min_by(|&a, &b| {
                            let joint = |i: usize| {
                                adjacent[i]
                                    .iter()
                                    .any(|&j| views[i].scales[views[i].rank + 1] > 2. * scale(j))
                            };
                            joint(a)
                                .cmp(&joint(b))
                                .then_with(|| views[a].weight.total_cmp(&views[b].weight))
                                .then_with(|| costs[b].cmp(&costs[a]))
                        })
                        .ok_or(PlanError::GpuBudget)?;
                    (i, views[i].rank + 1)
                };
                let was_opaque = views[i].coverage.is_some() || views[i].resident.is_some();
                views[i] = build(views[i].id, (min_rank, last[i]), &views[i + 1..])?;
                self.last_cost = tiles_area(&views[i].view.tiles);
                self.steps += 1;
                if was_opaque || views[i].coverage.is_some() || views[i].resident.is_some() {
                    *cascade = (0..i).collect();
                }
                Ok(Step::Pending)
            }
        }
    }
}

/// Assemble the fitted views (painter order) into one layout.
fn assemble(views: Vec<SceneView>, kind: CompositeKind) -> MosaicLayout {
    let mut view = MosaicView::empty();
    let mut scene_ids = Vec::new();
    let mut resolved = BTreeMap::new();
    let mut skips = rg_mesh::ResidentSkips::default();
    for SceneView {
        id,
        view: v,
        skipped,
        ..
    } in views
    {
        skips = skips.merge(skipped);
        // A coarse-only preview paints nothing of a scene that keeps fine
        // tiles without any underlay (no coarser IFD, or a fine-only
        // fallback): a lower scene's coarse tile would show in its place.
        let level = |l| v.tiles.iter().any(|m| m.level == l);
        skips.coarse_holes |= level(MeshLevel::Fine) && !level(MeshLevel::Underlay);
        view.proj_points += v.proj_points;
        view.max_err_micro_px = view.max_err_micro_px.max(v.max_err_micro_px);
        view.row_streaming &= v.row_streaming;
        view.mesh_cells = view.mesh_cells.max(v.mesh_cells);
        resolved.insert(id, v.resolved_ifd);
        scene_ids.resize(scene_ids.len() + v.tiles.len(), id);
        view.tiles.extend(v.tiles);
    }
    for (id, mesh) in view.tiles.iter_mut().enumerate() {
        mesh.tile.tile_id = id as u32;
    }
    MosaicLayout {
        kind,
        view,
        scene_ids,
        resolved,
        resident_skipped: skips.tiles,
        filter_donors_omitted: skips.filter_refresh,
        needs_draw_floor: skips.screen,
        coarse_preview: !skips.coarse_holes,
    }
}

fn recompute_paged_flags(layout: &mut MosaicLayout) {
    // Match `assemble()`: a coarse-only preview paints nothing of a scene that
    // keeps fine tiles without any underlay.
    let mut coarse_holes = false;
    let mut i = 0;
    while i < layout.scene_ids.len() {
        let id = layout.scene_ids[i];
        let mut fine = false;
        let mut underlay = false;
        while i < layout.scene_ids.len() && layout.scene_ids[i] == id {
            match layout.view.tiles[i].level {
                MeshLevel::Fine => fine = true,
                MeshLevel::Underlay => underlay = true,
            }
            i += 1;
        }
        coarse_holes |= fine && !underlay;
    }
    layout.needs_draw_floor = false;
    layout.coarse_preview = !coarse_holes;
}

/// Removes centers owned by upper footprints from one lower tile's mask.
type ExcludeOccluded = fn(
    ClipMask,
    &TileMesh,
    &SourceIndex,
    u16,
    Camera3857,
    &[&crate::occlusion::Occluder],
) -> Result<ClipMask, PlanError>;

/// Viewport geometry for every visible scene, in painter order.
pub struct MosaicLayout {
    pub kind: CompositeKind,
    pub view: MosaicView,
    /// Painter index of each manifest tile.
    pub scene_ids: Vec<usize>,
    /// Resolved fine IFD of each visible scene.
    pub resolved: BTreeMap<usize, u16>,
    /// Lower tiles left out because resident valid pixels hide them entirely.
    pub resident_skipped: usize,
    /// A hidden lower tile is a gutter donor a bilinear restyle would need.
    pub filter_donors_omitted: bool,
    /// Some tile (or a bilinear gutter a kept tile reads) is omitted only by
    /// a proof padded in planned camera pixels. Hosts must then draw at least
    /// 1/[`MOSAIC_MIN_DRAW_FRACTION`] of the planned camera size on each axis.
    /// Exact registration and bit-identical resident geometry need no floor.
    /// Dynamic overlap cancellation is reported separately
    /// ([`OverlapDag::needs_draw_floor`]).
    ///
    /// [`MOSAIC_MIN_DRAW_FRACTION`]: rg_mesh::cover::MOSAIC_MIN_DRAW_FRACTION
    pub needs_draw_floor: bool,
    /// No coarse tile is omitted on evidence other than a planned coarse tile
    /// of a higher scene on the same registration. Painting only the coarse
    /// level (a preview below the floor) then leaves no hole where a hidden
    /// coarse tile relied on fine pixels. Dynamic overlap cancellation keeps
    /// this: while it holds, a coarse tile is cancelled only by exact coarse
    /// witnesses, never through the padded screen grid (the frontier).
    ///
    /// The host may still drop the upper coarse witness of a statically
    /// omitted coarse tile (texture size or GPU budget). The omission is final
    /// for this manifest, but the host voids the preview of any manifest it
    /// dropped a coarse tile from, and settled frames draw no coarse tiles:
    /// the gap shows only in streaming frames, until fine data covers it.
    /// Dynamic cancellations avoid even that, as the host reports its drops
    /// before any coarse witness can count.
    pub coarse_preview: bool,
}

impl MosaicLayout {
    /// The static draw constraints of this layout.
    pub fn draw_requirements(&self) -> DrawRequirements {
        DrawRequirements {
            needs_draw_floor: self.needs_draw_floor,
            coarse_preview: self.coarse_preview,
        }
    }

    /// Viewport analytics masks indexed by manifest tile ID. Each scene counts
    /// its own visible fine pixel centers, as for a single layer, except
    /// centers inside the full-resolution raster footprint of any upper
    /// visible scene. A location is therefore counted at most once, by the
    /// topmost footprint containing it, independent of pixel values.
    ///
    /// Occlusion is resolved hierarchically (see `camera::occlusion`): work is
    /// proportional to the length of upper footprint edges inside the view,
    /// not to the overlapped area, and the result is exact per pixel center.
    /// [`MosaicMasks`] computes the same masks a few tiles per step.
    pub fn clip_masks(
        &mut self,
        camera: Camera3857,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
    ) -> Result<Vec<ClipMask>, PlanError> {
        self.clip_masks_with(camera, sources, scenes, crate::occlusion::exclude_occluded)
    }

    fn clip_masks_with(
        &mut self,
        camera: Camera3857,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        exclude: ExcludeOccluded,
    ) -> Result<Vec<ClipMask>, PlanError> {
        let mut job = MosaicMasks::with(self, camera, sources, scenes, exclude)?;
        while !job.advance(self, sources, scenes)? {}
        let (masks, proj_points) = job.finish();
        self.view.proj_points += proj_points;
        Ok(masks)
    }

    pub fn build(
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        camera: Camera3857,
        gpu: u64,
        identity_band: bool,
        have: &MosaicResidency,
    ) -> Result<Self, PlanError> {
        let mut fit = MosaicFit::new(scenes, camera, gpu, identity_band)?;
        loop {
            if let Step::Done(layout) = fit.advance(sources, scenes, have)? {
                return Ok(layout);
            }
        }
    }

    /// Admission order: every scene's coarse stage first, then fine tiles,
    /// round-robin across scenes within each stage. Returns the plan and the
    /// number of coarse units.
    pub fn schedule(
        &self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        arena: usize,
        rows: u32,
        format: PixelFormat,
        select: impl Fn(usize, &NativeTileSpec) -> NativeTileMode,
    ) -> Result<(Plan, usize), PlanError> {
        self.schedule_with_extra(&[], sources, scenes, arena, rows, format, select)
    }

    /// Schedule a single reduction sink with the contributor stack in submitted order.
    pub fn schedule_composite(
        &self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        grid: CompositeGrid,
        arena: usize,
        rows: u32,
    ) -> Result<Plan, PlanError> {
        let stack = scenes.iter().map(|s| s.inputs.clone()).collect::<Vec<_>>();
        Plan::build_composite(sources, &stack, grid, self.kind, arena, rows)
    }

    pub fn schedule_with_extra(
        &self,
        extra: &[(usize, bool, NativeTileSpec)],
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        arena: usize,
        rows: u32,
        format: PixelFormat,
        select: impl Fn(usize, &NativeTileSpec) -> NativeTileMode,
    ) -> Result<(Plan, usize), PlanError> {
        if !self.kind.prunable() {
            return Err(PlanError::InvalidComposite(
                "painter schedule requested for a reduction",
            ));
        }
        let mut queues: Vec<(usize, [VecDeque<NativeTileSpec>; 2])> = Vec::new();
        let underlays: BTreeSet<usize> = self
            .view
            .tiles
            .iter()
            .zip(&self.scene_ids)
            .filter(|(m, _)| m.level == MeshLevel::Underlay)
            .map(|(_, &id)| id)
            .chain(
                extra
                    .iter()
                    .filter(|(_, root, _)| *root)
                    .map(|(id, _, _)| *id),
            )
            .collect();
        for (mesh, &id) in self.view.tiles.iter().zip(&self.scene_ids) {
            if queues.last().is_none_or(|(last, _)| *last != id) {
                queues.push((id, Default::default()));
            }
            let stage = usize::from(underlays.contains(&id) && mesh.level == MeshLevel::Fine);
            queues.last_mut().unwrap().1[stage].push_back(mesh.tile);
        }
        for &(id, root, tile) in extra {
            if let Some(queue) = queues.iter_mut().find(|q| q.0 == id) {
                queue.1[usize::from(!root)].push_back(tile);
            } else {
                let mut stages = [VecDeque::new(), VecDeque::new()];
                stages[usize::from(!root)].push_back(tile);
                queues.push((id, stages));
            }
        }
        let mut planner = NativeRowPlanner::new(sources, rows, format, arena);
        let mut coarse_units = 0;
        for stage in 0..2 {
            loop {
                let mut progress = false;
                for (id, stages) in &mut queues {
                    let Some(t) = stages[stage].pop_front() else {
                        continue;
                    };
                    progress = true;
                    planner.push_scene(
                        rg_core::SceneIndex(*id as u16),
                        &scenes[*id].inputs,
                        t,
                        select(*id, &t),
                    )?;
                }
                if !progress {
                    break;
                }
            }
            if stage == 0 {
                coarse_units = planner.unit_count();
            }
        }
        Ok((planner.finish(), coarse_units))
    }
}

/// Tiles whose camera clip and occlusion are computed per [`MosaicMasks::advance`].
const MASK_TILES_PER_STEP: usize = 2;

/// Resumable analytics mask construction for a published layout. The layout
/// stays with the caller and is lent to every step, so nothing is moved out
/// of it and nothing needs restoring on error. Each step clips and
/// occlusion-tests at most [`MASK_TILES_PER_STEP`] tiles, so mask work for
/// many overlapping scenes never monopolises one poll. Results are identical
/// to [`MosaicLayout::clip_masks`], which is implemented on top of it.
pub struct MosaicMasks {
    camera: Camera3857,
    /// Painter scene and manifest tile range of each run of tiles.
    groups: Vec<(usize, Range<usize>)>,
    occluders: Vec<Option<crate::occlusion::Occluder>>,
    group: usize,
    tile: usize,
    masks: Vec<ClipMask>,
    total: usize,
    proj_points: u64,
    exclude: ExcludeOccluded,
    last_cost: u64,
}

impl MosaicMasks {
    pub fn new(
        layout: &MosaicLayout,
        camera: Camera3857,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
    ) -> Result<Self, PlanError> {
        Self::with(
            layout,
            camera,
            sources,
            scenes,
            crate::occlusion::exclude_occluded,
        )
    }

    fn with(
        layout: &MosaicLayout,
        camera: Camera3857,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        exclude: ExcludeOccluded,
    ) -> Result<Self, PlanError> {
        if !layout.kind.prunable() {
            return Err(PlanError::InvalidComposite(
                "footprint masks require painter precedence",
            ));
        }
        let mut groups: Vec<(usize, Range<usize>)> = Vec::new();
        for (i, &id) in layout.scene_ids.iter().enumerate() {
            match groups.last_mut() {
                Some((last, range)) if *last == id => range.end = i + 1,
                _ => groups.push((id, i..i + 1)),
            }
        }
        let occluders = groups
            .iter()
            .map(|(id, range)| {
                crate::occlusion::Occluder::new(
                    &sources[&scenes[*id].inputs[0].source],
                    &layout.view.tiles[range.clone()],
                    camera,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            camera,
            groups,
            occluders,
            group: 0,
            tile: 0,
            masks: Vec::with_capacity(layout.scene_ids.len()),
            total: layout.scene_ids.len(),
            proj_points: 0,
            exclude,
            last_cost: 0,
        })
    }

    /// Work units (native pixels of the clipped tiles) of the last step.
    pub fn last_step_cost(&self) -> u64 {
        self.last_cost
    }

    /// Masks completed so far, in manifest tile order.
    pub fn progress(&self) -> (usize, usize) {
        (self.masks.len(), self.total)
    }

    /// Clip at most [`MASK_TILES_PER_STEP`] tiles of `layout`. Returns true
    /// when complete.
    pub fn advance(
        &mut self,
        layout: &MosaicLayout,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
    ) -> Result<bool, PlanError> {
        self.advance_with_cache(layout, sources, scenes, None)
    }

    fn advance_with_cache(
        &mut self,
        layout: &MosaicLayout,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        cache: Option<&mut MaskCache>,
    ) -> Result<bool, PlanError> {
        while self.group < self.groups.len() && self.tile >= self.groups[self.group].1.len() {
            self.group += 1;
            self.tile = 0;
        }
        self.last_cost = 1;
        let Some((id, range)) = self.groups.get(self.group) else {
            return Ok(true);
        };
        let (id, group_len) = (*id, range.len());
        let tiles = &layout.view.tiles[range.clone()];
        let cog = &sources[&scenes[id].inputs[0].source];
        let step = self.tile..(self.tile + MASK_TILES_PER_STEP).min(group_len);
        let resolved_ifd = layout.resolved[&id];
        let tiles = &tiles[step.clone()];
        let uppers = &self.occluders[self.group + 1..];
        if let Some(cache) = cache {
            // The only use of upper geometry is setup's periodic overlap
            // test. After that, each predicate depends solely on IFD0 and
            // the CRS of its primary source. Mark binding boundaries so a
            // secondary can never alias another scene's primary.
            self.last_cost = 0;
            let mut key = Vec::new();
            let mut hits = Vec::new();
            for mesh in tiles {
                key.clear();
                hits.clear();
                let mut bind = |scene: &MosaicScene| {
                    key.extend(
                        scene
                            .inputs
                            .iter()
                            .enumerate()
                            .map(|(i, b)| (b.source, i == 0)),
                    );
                };
                bind(&scenes[id]);
                let bbox = mesh_box(mesh, Conservativeness::Footprint(self.camera));
                for (upper, (idx, _)) in uppers.iter().zip(&self.groups[self.group + 1..]) {
                    if let Some(o) = upper
                        && o.overlaps(bbox)
                    {
                        hits.push(o);
                        bind(&scenes[*idx]);
                    }
                }
                if let Some(mask) = cache.get(self.camera, resolved_ifd, &key, mesh) {
                    self.masks.push(mask);
                    continue;
                }
                let one = std::slice::from_ref(mesh);
                let (mut masks, points) = rg_mesh::clip_masks(one, resolved_ifd, self.camera, cog)?;
                self.proj_points += points;
                self.last_cost = self.last_cost.saturating_add(tiles_area(one));
                let mask = (self.exclude)(
                    masks.pop().unwrap(),
                    mesh,
                    cog,
                    resolved_ifd,
                    self.camera,
                    &hits,
                )?;
                cache.put(self.camera, resolved_ifd, &key, mesh, &mask);
                self.masks.push(mask);
            }
        } else {
            let uppers: Vec<_> = uppers.iter().flatten().collect();
            let (scene, points) = rg_mesh::clip_masks(tiles, resolved_ifd, self.camera, cog)?;
            self.proj_points += points;
            self.last_cost = tiles_area(tiles);
            for (mask, mesh) in scene.into_iter().zip(tiles) {
                self.masks.push((self.exclude)(
                    mask,
                    mesh,
                    cog,
                    resolved_ifd,
                    self.camera,
                    &uppers,
                )?);
            }
        }
        self.last_cost = self.last_cost.max(1);
        self.tile = step.end;
        Ok(self.group == self.groups.len() - 1 && self.tile >= group_len)
    }

    /// The masks built so far and the checked projections they cost.
    pub fn finish(self) -> (Vec<ClipMask>, u64) {
        (self.masks, self.proj_points)
    }
}

/// A fitted mosaic with its optional analytics masks and overlap DAG.
pub struct MosaicReady {
    pub layout: MosaicLayout,
    pub masks: Option<Vec<ClipMask>>,
    pub overlap: Option<OverlapDag>,
}

/// Result of one [`MosaicPlanner::step`].
pub struct StepOutcome {
    /// Work units spent (native pixels touched, at least one per unit of work).
    pub cost: u64,
    /// The geometry was fitted during this step. Its layout is in `ready`, or
    /// still lent by [`MosaicPlanner::layout`], so the host can publish it.
    pub fitted: bool,
    /// Set once planning is complete; the planner is then finished.
    pub ready: Option<MosaicReady>,
}

enum PlannerStage {
    Paged {
        remaining: Vec<usize>,
        /// Fit of the next remaining scene, once started.
        fit: SceneFit,
        layout: MosaicLayout,
    },
    Fit(MosaicFit),
    Masks {
        layout: MosaicLayout,
        job: MosaicMasks,
    },
    Overlap {
        layout: MosaicLayout,
        masks: Option<Vec<ClipMask>>,
        builder: OverlapDagBuilder,
    },
    Finished,
}

/// Budgeted Fit -> Masks -> Overlap state machine of a mosaic query. Hosts
/// own only the caches that consume its result.
pub struct MosaicPlanner {
    camera: Camera3857,
    meshes: Vec<(usize, SceneMesh)>,
    stage: PlannerStage,
    /// Build analytics masks after the fit.
    analytics: bool,
    /// Build the overlap DAG (R32UI output) after the fit and masks.
    overlap: bool,
}

/// Charge of one projection made while fitting a scene, in native pixels: a sample costs
/// about as much as decoding this many.
const PROJECTION_COST: u64 = 64;
/// Charge of one overlap batch or unfinished scene fit: a full poll slice, so each yields cleanly.
pub const FULL_STEP_COST: u64 = 1_000_000;

impl MosaicPlanner {
    pub fn new(
        scenes: &[MosaicScene],
        camera: Camera3857,
        gpu: u64,
        identity_band: bool,
        analytics: bool,
        overlap: bool,
        kind: CompositeKind,
    ) -> Result<Self, PlanError> {
        let analytics = analytics && kind.prunable();
        let overlap = overlap && kind.prunable();
        Ok(Self {
            camera,
            meshes: Vec::new(),
            stage: PlannerStage::Fit(
                MosaicFit::for_kind(scenes, camera, gpu, identity_band, kind)?
                    .with_analytics(analytics),
            ),
            analytics,
            overlap,
        })
    }

    /// Plan every visible scene, equal bindings included, for scenes that evaluate their own
    /// programs.
    pub fn with_scene_programs(mut self, scenes: &[MosaicScene]) -> Result<Self, PlanError> {
        if let PlannerStage::Fit(fit) = &mut self.stage {
            fit.visible_ids = visible_indices(scenes, self.camera, false)?;
        }
        Ok(self)
    }

    pub fn paged(
        scenes: &[MosaicScene],
        camera: Camera3857,
        analytics: bool,
    ) -> Result<Self, PlanError> {
        let ids = Self::paged_indices(scenes, camera, false)?;
        Ok(Self::paged_batch(ids, camera, analytics))
    }

    /// Intersecting scenes in canonical painter order. Only the last of equal bindings is
    /// kept, unless scenes evaluate their own programs (`per_scene`).
    pub fn paged_indices(
        scenes: &[MosaicScene],
        camera: Camera3857,
        per_scene: bool,
    ) -> Result<Vec<usize>, PlanError> {
        visible_indices(scenes, camera, !per_scene)
    }

    /// Plan a slice of `paged_indices` against the same immutable scene stack.
    pub fn paged_batch(mut remaining: Vec<usize>, camera: Camera3857, analytics: bool) -> Self {
        remaining.reverse();
        Self {
            camera,
            meshes: Vec::new(),
            analytics,
            overlap: false,
            stage: PlannerStage::Paged {
                remaining,
                fit: SceneFit::default(),
                layout: assemble(Vec::new(), CompositeKind::FirstValid),
            },
        }
    }

    /// Restrict planning to scenes with painter index `>= min_scene_idx` while
    /// preserving original scene indices (used for top-first progressive Wave 1).
    pub fn with_min_scene(self, min_scene_idx: usize) -> Self {
        self.with_scene_range(min_scene_idx..usize::MAX)
    }

    /// Retain original painter indices, including gaps for offscreen scenes.
    pub fn with_scene_range(mut self, range: std::ops::Range<usize>) -> Self {
        if range.start > 0 || range.end != usize::MAX {
            match &mut self.stage {
                PlannerStage::Fit(fit) => fit.visible_ids.retain(|&id| range.contains(&id)),
                PlannerStage::Paged { remaining, .. } => {
                    remaining.retain(|&id| range.contains(&id));
                }
                _ => {}
            }
        }
        self
    }

    pub fn meshes(&self) -> &[(usize, SceneMesh)] {
        &self.meshes
    }

    /// The fitted layout while planning continues past the fit.
    pub fn layout(&self) -> Option<&MosaicLayout> {
        match &self.stage {
            PlannerStage::Masks { layout, .. } | PlannerStage::Overlap { layout, .. } => {
                Some(layout)
            }
            _ => None,
        }
    }

    /// Perform bounded units of work (one scene fit, a couple of tiles of
    /// masks or one overlap batch each) until `budget` work units are spent,
    /// the geometry has been fitted (so the host can publish it before
    /// anything else) or planning is complete. At least one unit runs. After
    /// an error or `ready` the planner is finished and must not be stepped.
    pub fn step(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        have: &MosaicResidency,
        budget: u64,
    ) -> Result<StepOutcome, PlanError> {
        self.step_with_resident_pixels(sources, scenes, have, &ResidentPixels::default(), budget)
    }

    /// Budgeted step for a [`Self::paged`] planner (never touches legacy per-tile fit or overlap DAG).
    pub fn step_paged(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        budget: u64,
    ) -> Result<StepOutcome, PlanError> {
        self.step_paged_with(sources, scenes, budget, |fit, inputs, camera, analytics| {
            fit.step(sources, inputs, camera, analytics)
        })
    }

    /// As [`Self::step_paged`], with a caller-provided fit for each independent
    /// scene. Tile IDs, painter order and masks are always resolved here.
    pub fn step_paged_with(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        budget: u64,
        fit: impl FnMut(
            &mut SceneFit,
            &[InputBinding],
            Camera3857,
            bool,
        ) -> Result<Option<(NativeView, Option<SceneMesh>)>, PlanError>,
    ) -> Result<StepOutcome, PlanError> {
        self.step_paged_cached(sources, scenes, budget, None, fit)
    }

    /// As [`Self::step_paged_with`], with a session-local analytics cache.
    // Keep the paged path separate so WASM can discard legacy fit and overlap.
    pub fn step_paged_cached(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        budget: u64,
        mut cache: Option<&mut MaskCache>,
        mut fit: impl FnMut(
            &mut SceneFit,
            &[InputBinding],
            Camera3857,
            bool,
        ) -> Result<Option<(NativeView, Option<SceneMesh>)>, PlanError>,
    ) -> Result<StepOutcome, PlanError> {
        let mut cost = 0u64;
        loop {
            let scene_step = matches!(self.stage, PlannerStage::Paged { .. });
            let (unit, fitted, ready) =
                match std::mem::replace(&mut self.stage, PlannerStage::Finished) {
                    PlannerStage::Paged {
                        remaining,
                        fit: started,
                        layout,
                    } => self.paged_unit(remaining, started, layout, sources, scenes, &mut fit)?,
                    PlannerStage::Masks {
                        mut layout,
                        mut job,
                    } => {
                        let done =
                            job.advance_with_cache(&layout, sources, scenes, cache.as_deref_mut())?;
                        let step_cost = job.last_step_cost();
                        if !done {
                            self.stage = PlannerStage::Masks { layout, job };
                            (step_cost, false, None)
                        } else {
                            let (masks, proj_points) = job.finish();
                            layout.view.proj_points += proj_points;
                            (step_cost, false, Self::finish_paged(layout, Some(masks)))
                        }
                    }
                    PlannerStage::Finished => {
                        panic!("MosaicPlanner::step_paged after completion")
                    }
                    _ => panic!("MosaicPlanner::step_paged called on non-paged planner"),
                };
            cost = cost.saturating_add(unit.max(1));
            if scene_step || fitted || ready.is_some() || cost >= budget {
                return Ok(StepOutcome {
                    cost,
                    fitted,
                    ready,
                });
            }
        }
    }

    /// As [`Self::step`], with the opacity of resident textures (see
    /// [`MosaicFit::advance_with_resident_pixels`]).
    pub fn step_with_resident_pixels(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        have: &MosaicResidency,
        pixels: &ResidentPixels,
        budget: u64,
    ) -> Result<StepOutcome, PlanError> {
        self.step_cached(sources, scenes, have, pixels, budget, None)
    }

    /// As [`Self::step_with_resident_pixels`], with a session-local analytics cache.
    pub fn step_cached(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        have: &MosaicResidency,
        pixels: &ResidentPixels,
        budget: u64,
        mut cache: Option<&mut MaskCache>,
    ) -> Result<StepOutcome, PlanError> {
        let mut cost = 0u64;
        loop {
            let scene_step = matches!(self.stage, PlannerStage::Paged { .. });
            let (unit, fitted, ready) =
                self.unit(sources, scenes, have, pixels, cache.as_deref_mut())?;
            cost = cost.saturating_add(unit.max(1));
            if scene_step || fitted || ready.is_some() || cost >= budget {
                return Ok(StepOutcome {
                    cost,
                    fitted,
                    ready,
                });
            }
        }
    }

    // Paged planners never build an overlap DAG, so finish directly without
    // referencing `OverlapDagBuilder` (preserving WASM dead-code elimination).
    fn finish_paged(layout: MosaicLayout, masks: Option<Vec<ClipMask>>) -> Option<MosaicReady> {
        Some(MosaicReady {
            layout,
            masks,
            overlap: None,
        })
    }

    fn paged_unit(
        &mut self,
        mut remaining: Vec<usize>,
        mut started: SceneFit,
        mut layout: MosaicLayout,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        fit: &mut impl FnMut(
            &mut SceneFit,
            &[InputBinding],
            Camera3857,
            bool,
        ) -> Result<Option<(NativeView, Option<SceneMesh>)>, PlanError>,
    ) -> Result<(u64, bool, Option<MosaicReady>), PlanError> {
        if let Some(id) = remaining.pop() {
            let inputs = &scenes[id].inputs;
            let Some((view, mesh)) = fit(&mut started, inputs, self.camera, self.analytics)? else {
                remaining.push(id);
                self.stage = PlannerStage::Paged {
                    remaining,
                    fit: started,
                    layout,
                };
                return Ok((FULL_STEP_COST, false, None));
            };
            let step_cost = view
                .proj_points
                .saturating_mul(PROJECTION_COST)
                .max(tiles_area(&view.tiles));
            if let Some(mesh) = mesh {
                layout.view.proj_points += view.proj_points;
                layout.view.row_streaming &= view.row_streaming;
                layout.resolved.insert(id, view.resolved_ifd);
                layout.view.mesh_cells = layout.view.mesh_cells.max(u32::from(mesh.cells));
                layout.view.max_err_micro_px = layout
                    .view
                    .max_err_micro_px
                    .max((mesh.error * 1e6).ceil() as u32);
                self.meshes.push((id, mesh));
                for mut tile in view.tiles {
                    tile.tile.tile_id = layout.scene_ids.len() as u32;
                    layout.scene_ids.push(id);
                    layout.view.tiles.push(tile);
                }
            }
            self.stage = PlannerStage::Paged {
                remaining,
                fit: SceneFit::default(),
                layout,
            };
            return Ok((step_cost.max(1), false, None));
        }
        recompute_paged_flags(&mut layout);
        if self.analytics {
            let job = MosaicMasks::new(&layout, self.camera, sources, scenes)?;
            self.stage = PlannerStage::Masks { layout, job };
            Ok((1, true, None))
        } else {
            Ok((1, true, Self::finish_paged(layout, None)))
        }
    }

    fn unit(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        have: &MosaicResidency,
        pixels: &ResidentPixels,
        cache: Option<&mut MaskCache>,
    ) -> Result<(u64, bool, Option<MosaicReady>), PlanError> {
        match std::mem::replace(&mut self.stage, PlannerStage::Finished) {
            PlannerStage::Finished => panic!("MosaicPlanner::step after completion"),
            PlannerStage::Paged {
                remaining,
                fit,
                layout,
            } => self.paged_unit(
                remaining,
                fit,
                layout,
                sources,
                scenes,
                &mut |fit, inputs, camera, analytics| fit.step(sources, inputs, camera, analytics),
            ),
            PlannerStage::Fit(mut fit) => {
                let advanced = fit.advance_with_resident_pixels(sources, scenes, have, pixels)?;
                let cost = fit.last_step_cost();
                match advanced {
                    Step::Pending => {
                        self.stage = PlannerStage::Fit(fit);
                        Ok((cost, false, None))
                    }
                    Step::Done(layout) if self.analytics => {
                        // Geometry is published now; masks follow in later steps.
                        let job = MosaicMasks::new(&layout, self.camera, sources, scenes)?;
                        self.stage = PlannerStage::Masks { layout, job };
                        Ok((cost, true, None))
                    }
                    Step::Done(layout) => Ok((cost, true, self.after_masks(layout, None))),
                }
            }
            PlannerStage::Masks {
                mut layout,
                mut job,
            } => {
                let done = job.advance_with_cache(&layout, sources, scenes, cache)?;
                let cost = job.last_step_cost();
                if !done {
                    self.stage = PlannerStage::Masks { layout, job };
                    return Ok((cost, false, None));
                }
                let (masks, proj_points) = job.finish();
                // Clipping adds its checked projections to the view's count.
                layout.view.proj_points += proj_points;
                Ok((cost, false, self.after_masks(layout, Some(masks))))
            }
            PlannerStage::Overlap {
                layout,
                masks,
                mut builder,
            } => {
                if builder.advance(&layout.view.tiles) {
                    let overlap = builder.finish();
                    Ok((
                        FULL_STEP_COST,
                        false,
                        Some(MosaicReady {
                            layout,
                            masks,
                            overlap,
                        }),
                    ))
                } else {
                    self.stage = PlannerStage::Overlap {
                        layout,
                        masks,
                        builder,
                    };
                    Ok((FULL_STEP_COST, false, None))
                }
            }
        }
    }

    /// The single Masks -> Overlap edge: stage the overlap build when one is
    /// wanted and possible, else the plan is ready.
    fn after_masks(
        &mut self,
        layout: MosaicLayout,
        masks: Option<Vec<ClipMask>>,
    ) -> Option<MosaicReady> {
        if self.overlap
            && let Some(builder) =
                OverlapDagBuilder::new(&layout.view.tiles, &layout.scene_ids, self.camera)
        {
            self.stage = PlannerStage::Overlap {
                layout,
                masks,
                builder,
            };
            return None;
        }
        Some(MosaicReady {
            layout,
            masks,
            overlap: None,
        })
    }
}

impl MosaicPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        camera: Camera3857,
        gpu: u64,
        arena: usize,
        rows: u32,
        identity_band: bool,
        have: &MosaicResidency,
    ) -> Result<Self, PlanError> {
        let layout = MosaicLayout::build(sources, scenes, camera, gpu, identity_band, have)?;
        let (plan, coarse_units) =
            layout.schedule(sources, scenes, arena, rows, PixelFormat::R32ui, |id, t| {
                if have
                    .get(&scenes[id].inputs)
                    .is_some_and(|keys| keys.contains(&t.coord()))
                {
                    NativeTileMode::Skip
                } else {
                    NativeTileMode::Display
                }
            })?;
        let overlap = OverlapDag::build(&layout.view.tiles, &layout.scene_ids, camera);
        Ok(Self {
            draw: layout.draw_requirements(),
            overlap,
            plan,
            view: layout.view,
            scene_ids: layout.scene_ids,
            coarse_units,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pure_proj::CrsModel;
    use rg_core::Affine2D;
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use std::ops::Range;

    const RES: f64 = 10.;

    /// Pixel-is-area two-band raster whose north-west corner is `corner`.
    fn scene(epsg: u16, corner: [f64; 2], size: u32, tile: u32, res: [f64; 2]) -> SourceIndex {
        let ifd = IfdMetaBuilder::new(size, size)
            .tile_size(tile, tile)
            .bands(2)
            .sample_type(rg_core::SampleType::Uint16)
            .pixel_to_crs(Affine2D {
                a: res[0],
                b: 0.,
                c: corner[0],
                d: 0.,
                e: -res[1],
                f: corner[1],
            })
            .build();
        CogIndexBuilder::from_ifd(ifd).epsg(epsg).build().into()
    }

    /// Opaque single-band 3857 raster with one 2x overview, north-west corner
    /// `corner`, `size` px at `res` units/px, square `tile` px tiles.
    fn pyramid(corner: [f64; 2], size: u32, tile: u32, res: f64) -> SourceIndex {
        raster(3857, corner, size, tile, res, 2)
    }

    /// As [`pyramid`], in `epsg` with `levels` IFDs (each a 2x overview).
    fn raster(
        epsg: u16,
        corner: [f64; 2],
        size: u32,
        tile: u32,
        res: f64,
        levels: u32,
    ) -> SourceIndex {
        let level = |size: u32, res: f64| {
            // Every tile present: no sparse (zero offset or length) tile.
            let n = size.div_ceil(tile).pow(2) as usize;
            IfdMetaBuilder::new(size, size)
                .tile_size(tile, tile)
                .offsets_and_counts(vec![4096; n], vec![128; n])
                .sample_type(rg_core::SampleType::Uint16)
                .pixel_to_crs(Affine2D {
                    a: res,
                    b: 0.,
                    c: corner[0],
                    d: 0.,
                    e: -res,
                    f: corner[1],
                })
                .build()
        };
        let ifds = (0..levels)
            .map(|l| level(size >> l, res * f64::from(1u32 << l)))
            .collect();
        CogIndexBuilder::from_ifds(ifds).epsg(epsg).build().into()
    }

    /// Plan opaque, identity-band scenes (bottom to top) without analytics, so
    /// the planner may hide lower tiles statically.
    fn opaque_layout(cogs: Vec<SourceIndex>, camera: Camera3857) -> MosaicLayout {
        fit_layout(cogs, camera, false)
    }

    /// As [`opaque_layout`], driving a [`MosaicFit`] with viewport `analytics`.
    fn fit_layout(cogs: Vec<SourceIndex>, camera: Camera3857, analytics: bool) -> MosaicLayout {
        let sources: BTreeMap<_, _> = cogs
            .into_iter()
            .enumerate()
            .map(|(id, cog)| (SourceId(id as u32), cog))
            .collect();
        let scenes: Vec<_> = sources
            .keys()
            .map(|&source| MosaicScene {
                inputs: vec![InputBinding::auto(source, 0)],
                bounds: None,
            })
            .collect();
        assert!(sources.values().all(opaque));
        let mut fit = MosaicFit::new(&scenes, camera, 1 << 30, true)
            .unwrap()
            .with_analytics(analytics);
        loop {
            if let Step::Done(layout) = fit.advance(&sources, &scenes, &Default::default()).unwrap()
            {
                return layout;
            }
        }
    }

    const FLOOR_CAMERA: Camera3857 = Camera3857 {
        bounds: [-4., -4., 68., 68.],
        width: 72,
        height: 72,
    };

    fn levels(layout: &MosaicLayout, scene: usize) -> Vec<MeshLevel> {
        layout
            .view
            .tiles
            .iter()
            .zip(&layout.scene_ids)
            .filter_map(|(m, &id)| (id == scene).then_some(m.level))
            .collect()
    }

    #[test]
    fn disjoint_and_identical_scenes_need_no_draw_floor() {
        // Disjoint footprints hide nothing.
        let disjoint = opaque_layout(
            vec![
                pyramid([0., 64.], 64, 16, 1.),
                pyramid([200., 64.], 64, 16, 1.),
            ],
            Camera3857 {
                bounds: [-4., -4., 268., 68.],
                width: 272,
                height: 72,
            },
        );
        assert!(levels(&disjoint, 0).contains(&MeshLevel::Fine));
        assert!(!disjoint.needs_draw_floor);
        assert!(disjoint.coarse_preview);
        // Identical grids: every lower tile is hidden by an upper tile on the
        // same registration (fine by fine, coarse by coarse). Exact at any
        // drawable size, and the upper coarse level paints where the lower's was.
        let identical = opaque_layout(
            vec![
                pyramid([0., 64.], 64, 16, 1.),
                pyramid([0., 64.], 64, 16, 1.),
            ],
            FLOOR_CAMERA,
        );
        assert!(
            levels(&identical, 0).is_empty(),
            "the lower scene is fully hidden"
        );
        assert!(levels(&identical, 1).contains(&MeshLevel::Underlay));
        assert!(!identical.needs_draw_floor);
        assert!(identical.coarse_preview);
    }

    #[test]
    fn padded_screen_coverage_needs_the_draw_floor_and_voids_the_coarse_preview() {
        // A finer upper grid offset by half a pixel covers the left half of
        // the lower raster. Only the camera-pixel-padded coverage proof hides
        // lower tiles, coarse ones included, on fine evidence.
        let layout = opaque_layout(
            vec![
                pyramid([0., 64.], 64, 16, 1.),
                pyramid([-8.5, 72.5], 98, 14, 0.5),
            ],
            FLOOR_CAMERA,
        );
        let lower = levels(&layout, 0);
        assert!(lower.contains(&MeshLevel::Fine) && lower.contains(&MeshLevel::Underlay));
        assert!(lower.len() < 16 + 4, "no lower tile hidden: {lower:?}");
        assert!(layout.needs_draw_floor);
        assert!(!layout.coarse_preview);
        // Viewport analytics never drop tiles on padded proofs. (The upper
        // scene plans its coarsest IFD, without an underlay, so its coarse
        // level still cannot preview it.)
        let analytics = fit_layout(
            vec![
                pyramid([0., 64.], 64, 16, 1.),
                pyramid([-8.5, 72.5], 98, 14, 0.5),
            ],
            FLOOR_CAMERA,
            true,
        );
        assert!(!levels(&analytics, 1).contains(&MeshLevel::Underlay));
        assert!(!analytics.needs_draw_floor);
        assert!(!analytics.coarse_preview);
    }

    // A real planned regular seam: the upper scene's tiles share their anchor
    // origin, so the seam vertices have equal bits, the seam edges cancel in
    // the upper outline, and the screen grid certifies a lower tile
    // straddling it. Tile-local origins left the seam a barrier.
    #[test]
    fn a_planned_regular_seam_cancels_in_the_upper_outline() {
        let mercator = |lon: f64, lat: f64| {
            CrsModel::WGS84
                .transformer_to(&CrsModel::WEB_MERCATOR)
                .point(lon, lat)
                .ok()
                .unwrap()
        };
        let (x0, y0) = mercator(10., 49.9936);
        let (x1, y1) = mercator(10.0064, 50.);
        let camera = Camera3857 {
            bounds: [x0, y0, x1, y1],
            width: 64,
            height: 100,
        };
        let layout = fit_layout(
            vec![
                raster(4326, [10.0024, 49.9992], 16, 16, 1e-4, 1),
                raster(4326, [10., 50.], 64, 32, 1e-4, 1),
            ],
            camera,
            true,
        );
        let fine = |scene| -> Vec<usize> {
            (0..layout.view.tiles.len())
                .filter(|&i| {
                    layout.scene_ids[i] == scene && layout.view.tiles[i].level == MeshLevel::Fine
                })
                .collect()
        };
        let (lower, upper) = (fine(0), fine(1));
        assert_eq!((lower.len(), upper.len()), (1, 4));
        let origins: BTreeSet<_> = upper
            .iter()
            .map(|&i| layout.view.tiles[i].origin.map(f64::to_bits))
            .collect();
        assert_eq!(origins.len(), 1);
        let dag = OverlapDag::build(&layout.view.tiles, &layout.scene_ids, camera).unwrap();
        let l = lower[0];
        assert!(dag.exact(l).is_empty() && dag.in_degree(l) > 0);
        // Both upper tiles of the top row cover part of it.
        let top_row: Vec<_> = upper
            .iter()
            .copied()
            .filter(|&u| layout.view.tiles[u].tile.ty == 0)
            .collect();
        assert_eq!(top_row.len(), 2);
        assert!(top_row.iter().all(|&u| dag.successors(u).contains(&l)));
    }

    #[test]
    fn a_wholly_hidden_coarse_level_still_voids_the_coarse_preview() {
        // The upper scene covers the entire lower raster: every lower tile is
        // hidden, so its fine-only fallback plan has no coarse tile at all.
        let layout = opaque_layout(
            vec![
                pyramid([0., 64.], 64, 16, 1.),
                pyramid([-16.5, 80.5], 196, 14, 0.5),
            ],
            Camera3857 {
                bounds: [-8., -8., 72., 72.],
                width: 80,
                height: 80,
            },
        );
        assert!(levels(&layout, 0).is_empty(), "{:?}", levels(&layout, 0));
        assert!(layout.needs_draw_floor);
        assert!(!layout.coarse_preview);
    }

    /// Hides every underlay tile for one reason and no fine tile.
    struct HideUnderlays(rg_mesh::Occlusion);

    impl rg_mesh::MeshOcclusion for HideUnderlays {
        fn hidden(&self, tile: &TileMesh) -> Option<rg_mesh::Occlusion> {
            (tile.level == MeshLevel::Underlay).then_some(self.0)
        }
        fn filtered(&self) -> bool {
            false
        }
    }

    #[test]
    fn a_wholly_hidden_underlay_keeps_its_screen_bit_in_the_fine_only_fallback() {
        // Every coarse tile is hidden, so the pair falls back to a fine-only
        // plan. How the coarse tiles were hidden still constrains the host:
        // a camera-pixel proof needs the floor (needs_draw_floor), fine
        // evidence voids the coarse preview.
        let sources = BTreeMap::from([(SourceId(0), pyramid([0., 64.], 64, 16, 1.))]);
        let inputs = [InputBinding::auto(SourceId(0), 0)];
        let plan = |screen, coarse| {
            let hide = HideUnderlays(rg_mesh::Occlusion {
                resident: false,
                screen,
                coarse,
            });
            let (view, _, _, skips) = rg_mesh::plan_native_view_from_rank(
                &sources,
                &inputs,
                FLOOR_CAMERA,
                1 << 30,
                &[],
                rg_mesh::RankRange::ALL,
                Some(&hide),
            )
            .unwrap();
            assert!(!view.tiles.is_empty());
            assert!(view.tiles.iter().all(|m| m.level == MeshLevel::Fine));
            (skips.screen, skips.coarse_holes)
        };
        assert_eq!(plan(true, true), (true, false), "screen-proof underlay");
        assert_eq!(plan(false, false), (false, true), "fine-evidence underlay");
        assert_eq!(plan(false, true), (false, false), "coarse-witness underlay");
    }

    #[test]
    fn an_upper_scene_without_an_underlay_voids_the_coarse_preview() {
        // Analytics hide nothing on padded proofs, so no tile is omitted at
        // all. An upper scene that keeps fine tiles over the lower raster
        // still has to paint in a coarse-only preview, or the lower scene's
        // underlay would show in its place.
        let upper = |ifds| raster(3857, [16.5, 48.5], 32, 16, 1., ifds);
        for (ifds, preview) in [(2, true), (1, false)] {
            let layout = fit_layout(
                vec![pyramid([0., 64.], 64, 16, 1.), upper(ifds)],
                FLOOR_CAMERA,
                true,
            );
            let lower = levels(&layout, 0);
            assert!(lower.contains(&MeshLevel::Fine) && lower.contains(&MeshLevel::Underlay));
            assert!(levels(&layout, 1).contains(&MeshLevel::Fine));
            assert_eq!(levels(&layout, 1).contains(&MeshLevel::Underlay), ifds > 1);
            assert!(!layout.needs_draw_floor);
            assert_eq!(layout.coarse_preview, preview, "{ifds} upper IFDs");
        }
    }

    #[test]
    fn paired_and_fine_only_outlines_are_no_exact_registration_witness() {
        // Identical polar stereographic pyramids: every lower coarse tile is
        // hidden by its exact upper twin, so the lower scene falls back to a
        // fine-only plan, whose curved outer chords are not subdivided as the
        // upper's paired fine tiles are. Same tile keys, different outlines:
        // hiding those lower tiles is only a padded proof.
        let p = project(3413, 15., 78.);
        let c = project(3857, 15., 78.);
        let cog = |ifds| raster(3413, [p[0] - 4_000., p[1] + 4_000.], 64, 16, 200., ifds);
        let camera = Camera3857 {
            bounds: [c[0] - 6_000., c[1] - 6_000., c[0] + 6_000., c[1] + 6_000.],
            width: 80,
            height: 80,
        };
        // Precondition: the same tiles planned paired and fine-only.
        let tiles = |ifds| {
            let sources = BTreeMap::from([(SourceId(0), cog(ifds))]);
            let (view, ..) = rg_mesh::plan_native_view_from_rank(
                &sources,
                &[InputBinding::auto(SourceId(0), 0)],
                camera,
                1 << 30,
                &[],
                rg_mesh::RankRange::ALL,
                None,
            )
            .unwrap();
            view.tiles
                .into_iter()
                .filter(|m| m.level == MeshLevel::Fine)
                .map(|m| ((m.tile.tx, m.tile.ty), m))
                .collect::<BTreeMap<_, _>>()
        };
        let (paired, fine_only) = (tiles(2), tiles(1));
        assert_eq!(
            paired.keys().collect::<Vec<_>>(),
            fine_only.keys().collect::<Vec<_>>()
        );
        assert!(paired.iter().any(|(k, m)| !same_outline(m, &fine_only[k])));
        assert!(paired.iter().any(|(k, m)| same_outline(m, &fine_only[k])));
        let layout = opaque_layout(vec![cog(2), cog(2)], camera);
        assert!(
            levels(&layout, 0).is_empty(),
            "the lower scene is fully hidden"
        );
        assert!(levels(&layout, 1).contains(&MeshLevel::Underlay));
        assert!(layout.needs_draw_floor);
        assert!(layout.coarse_preview);
    }

    fn project(epsg: u16, lon: f64, lat: f64) -> [f64; 2] {
        let crs = if epsg == 4326 {
            CrsModel::WGS84
        } else {
            CrsModel::from_epsg(u32::from(epsg)).unwrap()
        };
        let (x, y) = CrsModel::WGS84
            .transformer_to(&crs)
            .point(lon, lat)
            .unwrap();
        [x, y]
    }

    fn key(ifd: u16, tx: u32, ty: u32) -> TileCoord {
        TileCoord { ifd, tx, ty }
    }

    fn resident_layout(
        sources: [SourceIndex; 2],
        camera: Camera3857,
        keys: BTreeSet<TileCoord>,
    ) -> MosaicLayout {
        let sources = BTreeMap::from_iter(
            sources
                .into_iter()
                .enumerate()
                .map(|(id, cog)| (SourceId(id as u32), cog)),
        );
        let scenes: Vec<_> = sources
            .keys()
            .map(|&source| MosaicScene {
                inputs: vec![InputBinding::auto(source, 0)],
                bounds: None,
            })
            .collect();
        let have = MosaicResidency::from([(scenes[1].inputs.clone(), keys)]);
        let pixels = ResidentPixels {
            opaque: have.clone(),
            bilinear: false,
        };
        let mut fit = MosaicFit::new(&scenes, camera, 1 << 30, false).unwrap();
        loop {
            if let Step::Done(layout) = fit
                .advance_with_resident_pixels(&sources, &scenes, &have, &pixels)
                .unwrap()
            {
                return layout;
            }
        }
    }

    #[test]
    fn resident_rectangles_preserve_a_subpixel_gap_and_a_missing_tile() {
        // Four upper 8x8 textures exactly cover the lower 16x16 texture. A
        // single uncertified texture or a shift of one millionth of a pixel
        // leaves a real gap, even though the bounding envelopes nearly agree.
        let camera = Camera3857 {
            bounds: [-1., -1., 17., 17.],
            width: 32,
            height: 32,
        };
        let lower = || scene(3857, [0., 16.], 16, 16, [1., 1.]);
        let upper = |x| scene(3857, [x, 16.], 16, 8, [1., 1.]);
        let keys = BTreeSet::from([key(0, 0, 0), key(0, 0, 1), key(0, 1, 0), key(0, 1, 1)]);
        let exact = resident_layout([lower(), upper(0.)], camera, keys.clone());
        assert_eq!(exact.resident_skipped, 1);
        assert!(!exact.scene_ids.contains(&0));
        let partial = resident_layout([lower(), upper(1e-6)], camera, keys.clone());
        assert!(partial.scene_ids.contains(&0));
        let mut hole = keys;
        hole.remove(&key(0, 1, 0));
        assert!(
            resident_layout([lower(), upper(0.)], camera, hole)
                .scene_ids
                .contains(&0)
        );
    }

    #[test]
    fn near_coincident_edges_require_phase_invariant_margin_for_display_skips() {
        // An upper rectangle enclosing the lower by only 0.01m is unsafe under
        // ±0.5 px pan-cache snap or governor scaling, so it must never skip at
        // any camera phase. A ≥2 px margin is safe at every phase.
        let [x, y] = project(3857, -120., 37.);
        let run = |epsg, pad_m, dx, dy, size| {
            let lower = scene(3857, [x, y + 16.], 16, 16, [1., 1.]);
            let crs = CrsModel::from_epsg(u32::from(epsg)).unwrap();
            let to_crs = pure_proj::Transformer::new(CrsModel::WEB_MERCATOR, &crs);
            let (west, north) = to_crs.point(x - pad_m, y + 16. + pad_m).unwrap();
            let (east, south) = to_crs.point(x + 16. + pad_m, y - pad_m).unwrap();
            let upper = scene(
                epsg,
                [west, north],
                32,
                32,
                [(east - west) / 32., (north - south) / 32.],
            );
            let camera = Camera3857 {
                bounds: [
                    x + dx,
                    y + dy,
                    x + dx + f64::from(size),
                    y + dy + f64::from(size),
                ],
                width: size,
                height: size,
            };
            resident_layout([lower, upper], camera, BTreeSet::from([key(0, 0, 0)])).resident_skipped
        };
        for epsg in [3857, 4326] {
            // 0.01m margin is never skipped regardless of camera phase.
            assert_eq!(run(epsg, 0.01, -0.5, -0.5, 17), 0);
            assert_eq!(run(epsg, 0.01, -1., -1., 18), 0);
            assert_eq!(
                run(epsg, 0.01, 2. * rg_core::mercator::CAP - 1., -1., 18),
                0
            );
            // 2.0m (2 px) margin is phase-invariant and skipped across phases.
            assert_eq!(run(epsg, 2., -0.5, -0.5, 22), 1);
            assert_eq!(run(epsg, 2., -1., -1., 22), 1);
        }
    }

    #[test]
    fn touching_seam_analytics_retains_lower_tile_for_exact_clip_mask() {
        // Astra's x=4 touching-seam counterexample:
        // Left upper scene over [0,4]×[0,8] with u=x; right upper scene over
        // [4,8]×[0,8] with u=8-x (flipped X). At x=4, both upper half-open
        // native predicates exclude u=4, so the 5 lower native centers at x=4,
        // y=2..6 must survive in analytics.
        let camera = Camera3857 {
            bounds: [0., 0., 8., 8.],
            width: 8,
            height: 8,
        };
        let rect_scene = |corner: [f64; 2], w: u32, h: u32, res: [f64; 2]| {
            let ifd = IfdMetaBuilder::new(w, h)
                .tile_size(w, h)
                .bands(2)
                .sample_type(rg_core::SampleType::Uint16)
                .pixel_to_crs(Affine2D {
                    a: res[0],
                    b: 0.,
                    c: corner[0],
                    d: 0.,
                    e: -res[1],
                    f: corner[1],
                })
                .build();
            CogIndexBuilder::from_ifd(ifd).epsg(3857).build().into()
        };
        let lower = rect_scene([2.5, 6.5], 3, 5, [1., 1.]);
        let left_upper = rect_scene([0., 8.], 4, 8, [1., 1.]);
        // Flipped-X right upper scene: origin at (8, 8) with pixel scale (-1, 1)
        // maps native u in [0,4) to x in (4,8], excluding x=4 (where u=4).
        let right_upper = rect_scene([8., 8.], 4, 8, [-1., 1.]);
        let sources = BTreeMap::from([
            (SourceId(0), lower),
            (SourceId(1), left_upper),
            (SourceId(2), right_upper),
        ]);
        let scenes: Vec<_> = sources
            .keys()
            .map(|&source| MosaicScene {
                inputs: vec![InputBinding::auto(source, 0)],
                bounds: None,
            })
            .collect();
        let keys = BTreeSet::from([key(0, 0, 0)]);
        let have = MosaicResidency::from([
            (scenes[1].inputs.clone(), keys.clone()),
            (scenes[2].inputs.clone(), keys),
        ]);
        let pixels = ResidentPixels {
            opaque: have.clone(),
            bilinear: false,
        };
        for identity_band in [false, true] {
            let mut fit = MosaicFit::new(&scenes, camera, 1 << 30, identity_band)
                .unwrap()
                .with_analytics(true);
            let mut layout = loop {
                if let Step::Done(layout) = fit
                    .advance_with_resident_pixels(&sources, &scenes, &have, &pixels)
                    .unwrap()
                {
                    break layout;
                }
            };
            assert!(
                layout.scene_ids.contains(&0),
                "analytics must retain the lower tile on a touching seam (identity_band={identity_band})"
            );
            let masks = layout.clip_masks(camera, &sources, &scenes).unwrap();
            let lower_idx = layout.scene_ids.iter().position(|&id| id == 0).unwrap();
            let active = match &masks[lower_idx] {
                ClipMask::Full => 15,
                ClipMask::Empty => 0,
                ClipMask::Rows(rows) => (0..5)
                    .map(|y| {
                        rows.row(y)
                            .iter()
                            .map(|r| (r.end - r.start) as usize)
                            .sum::<usize>()
                    })
                    .sum(),
            };
            assert_eq!(
                active, 5,
                "all 5 lower centers at x=4, y=2..6 must survive (identity_band={identity_band})"
            );
        }
    }

    #[test]
    fn mercator_rectangle_must_cover_the_curved_lowers_forward_projection() {
        let (lon, lat) = (-120.01, 37.);
        let [x, y] = project(3857, lon, lat);
        let [e, n] = project(32610, lon, lat);
        let camera = Camera3857 {
            bounds: [x - 2400., y - 2400., x + 2400., y + 2400.],
            width: 480,
            height: 480,
        };
        let lower = || scene(32610, [e - 960., n + 960.], 64, 64, [30., 30.]);
        let source = SourceId(0);
        let view = plan_native_view(
            &BTreeMap::from([(source, lower())]),
            &[InputBinding::auto(source, 0)],
            camera,
        )
        .unwrap();
        let mesh = &view.tiles[0];
        let raw = mesh_bounds(mesh);
        let true_bounds = mesh_box(mesh, Conservativeness::Footprint(camera));
        let padding = (raw[0] - true_bounds[0]).min(raw[1] - true_bounds[1]);
        assert!(mesh.error > 0. && padding > 0.);
        let hidden = |pad| {
            let upper = scene(
                3857,
                [raw[0] - pad, raw[3] + pad],
                128,
                128,
                [
                    (raw[2] - raw[0] + 2. * pad) / 128.,
                    (raw[3] - raw[1] + 2. * pad) / 128.,
                ],
            );
            resident_layout([lower(), upper], camera, BTreeSet::from([key(0, 0, 0)]))
                .resident_skipped
        };
        // This upper box contains every drawn lower vertex but falls inside
        // its measured error envelope, so it cannot certify forward_exact centers.
        assert_eq!(hidden(padding * 0.25), 0);
        assert_eq!(hidden(padding + 30.), 1);
    }

    #[test]
    fn resident_overview_never_occludes_zoomed_fine_tiles() {
        let primary = || scene(3857, [0., 64.], 64, 16, [1., 1.]);
        let pyramid = CogIndexBuilder::from_ifds(vec![
            primary().tiff_level(0).unwrap().clone(),
            scene(3857, [0., 64.], 16, 16, [4., 4.])
                .tiff_level(0)
                .unwrap()
                .clone(),
        ])
        .epsg(3857)
        .build()
        .into();
        let keys = BTreeSet::from([key(1, 0, 0)]);
        let camera = Camera3857 {
            bounds: [0., 0., 64., 64.],
            width: 128,
            height: 128,
        };
        let layout = resident_layout([primary(), pyramid], camera, keys);
        assert_eq!(layout.resolved[&1], 0);
        assert_eq!(layout.resident_skipped, 0);
        for scene in [0, 1] {
            assert_eq!(
                layout
                    .scene_ids
                    .iter()
                    .zip(&layout.view.tiles)
                    .filter(|(id, m)| **id == scene && m.tile.primary_ifd == 0)
                    .count(),
                16
            );
        }
    }

    #[test]
    fn resident_coverage_across_utm_zones_compares_projected_resolution() {
        let (lon, lat) = (-120., 37.);
        let center = project(3857, lon, lat);
        let at = |epsg, size, step| {
            let [e, n] = project(epsg, lon, lat);
            let half = f64::from(size) * step * 0.5;
            scene(epsg, [e - half, n + half], size, 32, [step, step])
        };
        let camera = Camera3857 {
            bounds: [
                center[0] - 900.,
                center[1] - 900.,
                center[0] + 900.,
                center[1] + 900.,
            ],
            width: 512,
            height: 512,
        };
        let keys = |side| {
            (0..side)
                .flat_map(|x| (0..side).map(move |y| key(0, x, y)))
                .collect()
        };
        let covered = resident_layout([at(32610, 32, 10.), at(32611, 128, 5.)], camera, keys(4));
        assert_eq!(covered.resident_skipped, 1);
        let too_coarse = resident_layout([at(32610, 32, 10.), at(32611, 64, 20.)], camera, keys(2));
        assert_eq!(too_coarse.resident_skipped, 0);
    }
    fn rows(mask: &ClipMask, w: u32, h: u32) -> Vec<Vec<Range<u32>>> {
        (0..h as usize)
            .map(|y| match mask {
                ClipMask::Empty => vec![],
                ClipMask::Full => std::slice::from_ref(&(0..w)).to_vec(),
                ClipMask::Rows(r) => r.row(y).to_vec(),
            })
            .collect()
    }

    fn cached_masks(
        cache: &mut MaskCache,
        layout: &MosaicLayout,
        camera: Camera3857,
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
    ) -> (Vec<ClipMask>, u64) {
        let mut job = MosaicMasks::new(layout, camera, sources, scenes).unwrap();
        while !job
            .advance_with_cache(layout, sources, scenes, Some(cache))
            .unwrap()
        {}
        job.finish()
    }

    fn paged_layout(
        sources: &BTreeMap<SourceId, SourceIndex>,
        scenes: &[MosaicScene],
        camera: Camera3857,
    ) -> MosaicLayout {
        let mut planner = MosaicPlanner::paged(scenes, camera, true).unwrap();
        while !planner
            .step_paged(sources, scenes, u64::MAX)
            .unwrap()
            .fitted
        {}
        let PlannerStage::Masks { layout, .. } = planner.stage else {
            panic!()
        };
        layout
    }

    #[test]
    fn warm_and_edited_stack_reuses_only_unchanged_occlusion() {
        let camera = Camera3857 {
            bounds: [0., 0., 128., 64.],
            width: 128,
            height: 64,
        };
        let sources = (0..67)
            .map(|id| {
                let x = if id == 66 { 90. } else { f64::from(id % 20) };
                let mut cog = scene(3857, [x, 40.], 32, 32, [1., 1.]);
                let SourceIndex::Tiff(index) = &mut cog else {
                    unreachable!()
                };
                index.nodata = Some(0.);
                (SourceId(id), cog)
            })
            .collect();
        let mut scenes: Vec<_> = (0..67)
            .map(|id| MosaicScene {
                inputs: vec![InputBinding::auto(SourceId(id), 0)],
                bounds: None,
            })
            .collect();
        let separate = scenes.pop().unwrap();
        let middle = scenes.pop().unwrap();
        let bottom = scenes.pop().unwrap();
        let mut cache = MaskCache::default();
        let mut check = |stack: &[MosaicScene], expected| {
            let mut layout = paged_layout(&sources, stack, camera);
            assert_eq!(layout.view.tiles.len(), stack.len());
            let reference = layout
                .clip_masks_with(
                    camera,
                    &sources,
                    stack,
                    crate::occlusion::exclude_occluded_reference,
                )
                .unwrap();
            assert_eq!(
                reference,
                layout.clip_masks(camera, &sources, stack).unwrap()
            );
            let before = cache.misses;
            let (actual, points) = cached_masks(&mut cache, &layout, camera, &sources, stack);
            assert_eq!(actual, reference);
            assert_eq!(cache.misses - before, expected);
            if expected == 0 {
                assert_eq!(points, 0);
            }
        };
        check(&scenes, 64);
        check(&scenes, 0);
        scenes.insert(0, bottom);
        check(&scenes, 1);
        scenes.insert(3, middle);
        check(&scenes, 4);
        scenes.push(separate);
        check(&scenes, 1);
        scenes.swap(0, 1);
        check(&scenes, 2);
        check(&scenes, 0);
    }

    #[test]
    #[ignore = "release timing of the mask stage only"]
    fn measure_warm_masks() {
        let [x, y] = project(3857, -120., 39.);
        let camera = Camera3857 {
            bounds: [x - 5000., y - 5000., x + 5000., y + 5000.],
            width: 1024,
            height: 1024,
        };
        for (count, side, spacing, added) in [(64, 8, 1000., 0), (97, 10, 800., 3)] {
            let sources: BTreeMap<_, _> = (0..count)
                .map(|id| {
                    let epsg = 32610 + (id % 2) as u16;
                    let [e, n] = project(epsg, -120., 39.);
                    (
                        SourceId(id),
                        scene(
                            epsg,
                            [
                                e - 4700. + f64::from(id % side) * spacing,
                                n + 4700. - f64::from(id / side) * spacing,
                            ],
                            256,
                            256,
                            [10., 10.],
                        ),
                    )
                })
                .collect();
            let scenes: Vec<_> = sources
                .keys()
                .map(|&source| MosaicScene {
                    inputs: vec![InputBinding::auto(source, 0)],
                    bounds: None,
                })
                .collect();
            let mut layout = paged_layout(&sources, &scenes, camera);
            let mut cache = MaskCache::default();
            let expected = layout.clip_masks(camera, &sources, &scenes).unwrap();
            assert_eq!(expected.len(), count as usize);
            let previous = &scenes[added..];
            let old = paged_layout(&sources, previous, camera);
            assert_eq!(old.view.tiles.len(), previous.len());
            let mut times = [Vec::new(), Vec::new()];
            for _ in 0..15 {
                cache.clear();
                cached_masks(&mut cache, &old, camera, &sources, previous);
                let misses = cache.misses;
                for (i, t) in times.iter_mut().enumerate() {
                    let start = std::time::Instant::now();
                    let masks = if i == 0 {
                        layout.clip_masks(camera, &sources, &scenes).unwrap()
                    } else {
                        cached_masks(&mut cache, &layout, camera, &sources, &scenes).0
                    };
                    t.push(start.elapsed());
                    assert_eq!(masks, expected);
                }
                assert_eq!(cache.misses - misses, added);
            }
            eprintln!(
                "{} -> {} tiles, {} bytes, uncached/warm medians {:?}",
                previous.len(),
                expected.len(),
                cache.retained_bytes(),
                times.map(|mut t| {
                    t.sort();
                    t[7]
                })
            );
        }
    }

    /// Plan a mosaic and compare its masks with the per-center reference.
    /// Returns the number of lower centers removed by occlusion.
    fn differential(cogs: Vec<SourceIndex>, center: [f64; 2], half: f64, px: u32) -> u64 {
        let sources: BTreeMap<_, _> = cogs
            .into_iter()
            .enumerate()
            .map(|(i, c)| (SourceId(i as u32), c))
            .collect();
        let scenes: Vec<_> = sources
            .keys()
            .map(|&source| MosaicScene {
                inputs: (0..2)
                    .map(|band| InputBinding::auto(source, band))
                    .collect(),
                bounds: None,
            })
            .collect();
        let camera = Camera3857 {
            bounds: [
                center[0] - half,
                center[1] - half,
                center[0] + half,
                center[1] + half,
            ],
            width: px,
            height: px,
        };
        let layout = || {
            MosaicLayout::build(
                &sources,
                &scenes,
                camera,
                1 << 32,
                false,
                &Default::default(),
            )
            .unwrap()
        };
        let mut fast = layout();
        let mut reference = layout();
        let a = fast.clip_masks(camera, &sources, &scenes).unwrap();
        let b = reference
            .clip_masks_with(
                camera,
                &sources,
                &scenes,
                crate::occlusion::exclude_occluded_reference,
            )
            .unwrap();
        let mut cache = MaskCache::default();
        assert_eq!(
            cached_masks(&mut cache, &fast, camera, &sources, &scenes).0,
            b
        );
        let misses = cache.misses;
        let (warm, points) = cached_masks(&mut cache, &fast, camera, &sources, &scenes);
        assert_eq!(warm, b);
        assert_eq!((cache.misses, points), (misses, 0));
        assert_eq!(a.len(), b.len());
        let mut unoccluded = layout();
        let c = unoccluded
            .clip_masks_with(camera, &sources, &scenes, |m, _, _, _, _, _| Ok(m))
            .unwrap();
        let mut removed = 0;
        let mut counted = 0;
        let mut partial = 0;
        for (i, mesh) in fast.view.tiles.iter().enumerate() {
            let r = mesh.tile.valid_rect;
            let (w, h) = (r.width(), r.height());
            assert_eq!(rows(&a[i], w, h), rows(&b[i], w, h), "tile {i}");
            let area = |m: &ClipMask| -> u64 {
                rows(m, w, h)
                    .iter()
                    .flatten()
                    .map(|s| u64::from(s.end - s.start))
                    .sum()
            };
            removed += area(&c[i]) - area(&a[i]);
            counted += area(&a[i]);
            // Footprint edges cross this tile: some but not all centers removed.
            partial += usize::from(area(&a[i]) > 0 && area(&a[i]) < area(&c[i]));
        }
        assert!(
            counted > 0 && partial > 0,
            "no footprint edge crosses a tile"
        );
        removed
    }

    #[test]
    fn bounded_occlusion_matches_reference_across_utm_zones() {
        // Four scenes straddling 120°W: two in UTM 10N, two in 11N, with upper
        // footprint edges and corners inside the view.
        let (lon, lat) = (-120., 37.);
        let at = |zone: u16, de: f64, dn: f64, size: u32| {
            let [e, n] = project(32600 + zone, lon, lat);
            let corner = [
                ((e + de) / RES).round() * RES,
                ((n + dn) / RES).round() * RES + f64::from(size) * RES,
            ];
            scene(32600 + zone, corner, size, 64, [RES, RES])
        };
        let center = project(3857, lon, lat);
        let half = 1_600.;
        let heavy = vec![
            at(10, -2_000., -2_300., 512),
            at(11, -3_400., -1_500., 512),
            at(10, -4_500., -900., 512),
            at(11, -700., -4_400., 512),
        ];
        assert!(differential(heavy, center, half, 256) > 0);
        // A narrow slanted overlap where only the strip between the zones counts twice.
        let narrow = vec![
            at(10, -5_120. + 150., -2_560., 512),
            at(11, -150., -2_560., 512),
        ];
        assert!(differential(narrow, center, half, 256) > 0);
    }

    #[test]
    fn bounded_occlusion_matches_reference_for_mixed_crs_and_odd_grids() {
        let (lon, lat) = (-120., 37.);
        let center = project(3857, lon, lat);
        // Geographic and Mercator uppers over a UTM lower; non-square pixels,
        // ragged last tiles and tiles smaller than a leaf.
        let [e, n] = project(32610, lon, lat);
        let lower = scene(32610, [e - 3_000., n + 3_000.], 600, 48, [RES, RES]);
        let g = project(4326, lon - 0.01, lat + 0.013);
        let geo = scene(4326, g, 333, 100, [6e-5, 4.5e-5]);
        let m = project(3857, lon - 0.005, lat - 0.004);
        let merc = scene(3857, [m[0] - 2_000., m[1] + 1_000.], 270, 30, [11.7, 13.1]);
        assert!(differential(vec![lower, geo, merc], center, 2_500., 300) > 0);
    }

    #[test]
    fn bounded_occlusion_matches_reference_across_the_antimeridian() {
        // UTM zones 60N and 1N meet at 180°; the camera is unwrapped east of it.
        let (lon, lat) = (179.99, 64.);
        let center = project(3857, lon, lat);
        let at = |zone: u16, lon: f64, de: f64, dn: f64| {
            let [e, n] = project(32600 + zone, lon, lat);
            scene(32600 + zone, [e + de, n + dn], 400, 64, [RES, RES])
        };
        let cogs = vec![
            at(60, lon, -2_000., 1_500.),
            at(1, -179.99, -1_500., 1_000.),
        ];
        let mut moved = center;
        moved[0] += 300.;
        assert!(differential(cogs, moved, 3_000., 256) > 0);
    }

    #[test]
    fn occlusion_footprints_are_padded_by_the_measured_mesh_error() {
        // Coarse camera: projected UTM edges bow between mesh vertices.
        let (lon, lat) = (-120., 37.);
        let [e, n] = project(32610, lon, lat);
        let cog = scene(32610, [e - 40_000., n + 40_000.], 8000, 512, [RES, RES]);
        let sources = BTreeMap::from([(SourceId(0), cog)]);
        let scenes = [MosaicScene {
            inputs: (0..2)
                .map(|band| InputBinding::auto(SourceId(0), band))
                .collect(),
            bounds: None,
        }];
        let c = project(3857, lon, lat);
        let camera = Camera3857 {
            bounds: [
                c[0] - 60_000.,
                c[1] - 60_000.,
                c[0] + 60_000.,
                c[1] + 60_000.,
            ],
            width: 256,
            height: 256,
        };
        let layout = MosaicLayout::build(
            &sources,
            &scenes,
            camera,
            1 << 32,
            false,
            &Default::default(),
        )
        .unwrap();
        let (rx, ry) = (120_000. / 256., 120_000. / 256.);
        let mut bowed = 0;
        for mesh in &layout.view.tiles {
            let b = mesh_box(mesh, Conservativeness::Footprint(camera));
            let v = mesh_bounds(mesh);
            assert!(b[0] <= v[0] - mesh.error * rx && b[2] >= v[2] + mesh.error * rx);
            assert!(b[1] <= v[1] - mesh.error * ry && b[3] >= v[3] + mesh.error * ry);
            bowed += usize::from(mesh.error > 0.);
        }
        assert!(bowed > 0, "a curved footprint needs a positive margin");
    }

    #[test]
    fn bounded_occlusion_matches_reference_in_polar_stereographic() {
        let center = project(3857, 15., 78.);
        let p = project(3413, 15., 78.);
        let lower = scene(3413, [p[0] - 3_000., p[1] + 3_000.], 600, 64, [RES, RES]);
        let upper = scene(3413, [p[0] - 1_234.5, p[1] + 777.7], 300, 64, [RES, RES]);
        let u = project(32633, 15.02, 78.01);
        let utm = scene(32633, [u[0] - 1_000., u[1] + 900.], 250, 64, [RES, RES]);
        assert!(differential(vec![lower, upper, utm], center, 4_000., 300) > 0);
    }

    fn flat_camera() -> Camera3857 {
        Camera3857 {
            bounds: [0., 0., 1_000., 1_000.],
            width: 100,
            height: 100,
        }
    }

    #[test]
    fn empty_mosaic_is_ready_without_a_step_of_repair() {
        let sources = BTreeMap::new();
        let mut fit = MosaicFit::new(&[], flat_camera(), 1 << 20, false).unwrap();
        let Step::Done(layout) = fit.advance(&sources, &[], &Default::default()).unwrap() else {
            panic!("an empty mosaic needs no fitting");
        };
        assert_eq!(fit.steps, 0);
        assert!(layout.view.tiles.is_empty() && layout.scene_ids.is_empty());
        assert!(layout.resolved.is_empty());

        // The planner publishes at once and needs one more step for empty masks.
        let mut planner = MosaicPlanner::new(
            &[],
            flat_camera(),
            1 << 20,
            false,
            true,
            true,
            CompositeKind::FirstValid,
        )
        .unwrap();
        let out = planner.step(&sources, &[], &Default::default(), 1).unwrap();
        assert!(out.fitted && out.ready.is_none());
        let out = planner.step(&sources, &[], &Default::default(), 1).unwrap();
        let ready = out.ready.expect("masks of nothing are done in one step");
        assert!(!out.fitted && ready.overlap.is_none());
        assert!(ready.masks.is_some_and(|m| m.is_empty()));
    }

    #[test]
    fn reductions_preserve_duplicate_scenes_and_disable_painter_ownership() {
        let camera = flat_camera();
        let source = SourceId(4);
        let inputs = vec![InputBinding::auto(source, 0)];
        let scenes = vec![
            MosaicScene {
                inputs: inputs.clone(),
                bounds: None
            };
            3
        ];
        let sources = BTreeMap::from([(source, raster(3857, [0., 1000.], 64, 16, 15.625, 1))]);
        let have = BTreeMap::from([(inputs, BTreeSet::from([key(0, 0, 0)]))]);
        let pixels = ResidentPixels {
            opaque: have.clone(),
            bilinear: true,
        };
        for kind in [
            CompositeKind::Count,
            CompositeKind::Mean,
            CompositeKind::Min,
            CompositeKind::Max,
            CompositeKind::BestByKey { maximize: false },
        ] {
            let mut planner =
                MosaicPlanner::new(&scenes, camera, 1 << 30, true, true, true, kind).unwrap();
            let mut ready = loop {
                let step = planner
                    .step_with_resident_pixels(&sources, &scenes, &have, &pixels, 1)
                    .unwrap();
                if let Some(ready) = step.ready {
                    break ready;
                }
            };
            assert_eq!(
                ready.layout.resolved.keys().copied().collect::<Vec<_>>(),
                vec![0, 1, 2]
            );
            assert_eq!(ready.layout.resident_skipped, 0);
            assert!(!ready.layout.filter_donors_omitted && !ready.layout.needs_draw_floor);
            assert!(ready.overlap.is_none() && ready.masks.is_none());
            // The public path cannot build painter footprint masks for a reduction.
            assert!(ready.layout.clip_masks(camera, &sources, &scenes).is_err());
        }
    }

    #[test]
    fn a_layout_exists_only_once_the_fit_is_complete() {
        let sources: BTreeMap<_, _> = (0..2)
            .map(|i| {
                let corner = [f64::from(i) * 100., 3_000.];
                (SourceId(i), scene(3857, corner, 64, 32, [RES, RES]))
            })
            .collect();
        let scenes: Vec<_> = sources
            .keys()
            .map(|&source| MosaicScene {
                inputs: (0..2)
                    .map(|band| InputBinding::auto(source, band))
                    .collect(),
                bounds: None,
            })
            .collect();
        let camera = Camera3857 {
            bounds: [0., 2_000., 2_000., 4_000.],
            width: 100,
            height: 100,
        };
        let have = Default::default();
        let mut fit = MosaicFit::new(&scenes, camera, 1 << 32, false).unwrap();
        // The first build of two scenes cannot complete the fit.
        assert!(matches!(
            fit.advance(&sources, &scenes, &have).unwrap(),
            Step::Pending
        ));
        assert_eq!(fit.steps, 1);
        let layout = loop {
            if let Step::Done(layout) = fit.advance(&sources, &scenes, &have).unwrap() {
                break layout;
            }
        };
        let built = MosaicLayout::build(&sources, &scenes, camera, 1 << 32, false, &have).unwrap();
        assert_eq!(layout.scene_ids, built.scene_ids);
        assert_eq!(layout.view, built.view);
    }

    #[test]
    fn paged_planner_recomputes_derived_flags_and_panics_distinctly_after_finish() {
        let camera = flat_camera();
        let sources = BTreeMap::from([
            (SourceId(0), raster(3857, [0., 1000.], 64, 16, 15.625, 2)),
            (SourceId(1), raster(3857, [0., 1000.], 64, 16, 15.625, 1)),
        ]);
        // Single-IFD upper scene has fine tiles with no underlay -> coarse_preview must be false.
        let scenes_no_underlay = vec![
            MosaicScene {
                inputs: vec![InputBinding::auto(SourceId(0), 0)],
                bounds: None,
            },
            MosaicScene {
                inputs: vec![InputBinding::auto(SourceId(1), 0)],
                bounds: None,
            },
        ];
        let run_paged = |scenes: &[MosaicScene], analytics: bool, use_step_paged: bool| {
            let mut planner = MosaicPlanner::paged(scenes, camera, analytics).unwrap();
            let have = Default::default();
            let ready = loop {
                let out = if use_step_paged {
                    planner.step_paged(&sources, scenes, 1).unwrap()
                } else {
                    planner.step(&sources, scenes, &have, 1).unwrap()
                };
                if let Some(ready) = out.ready {
                    break ready;
                }
            };
            (planner, ready)
        };

        for use_step_paged in [true, false] {
            // Analytics populates fine tiles with no underlay -> coarse_preview must be false.
            let (mut planner, ready) = run_paged(&scenes_no_underlay, true, use_step_paged);
            assert!(!ready.layout.view.tiles.is_empty());
            assert!(!ready.layout.needs_draw_floor);
            assert!(!ready.layout.coarse_preview);

            // Stepping after completion panics with the distinct post-finish message.
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = planner.step_paged(&sources, &scenes_no_underlay, 1);
            }))
            .expect_err("step_paged after completion must panic");
            let msg = panic
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("");
            assert!(
                msg.contains("after completion"),
                "unexpected panic message: {msg}"
            );

            // Without analytics, paged layout carries no fine tiles -> coarse_preview stays true.
            let (_, no_analytics) = run_paged(&scenes_no_underlay, false, use_step_paged);
            assert!(no_analytics.layout.view.tiles.is_empty());
            assert!(!no_analytics.layout.needs_draw_floor);
            assert!(no_analytics.layout.coarse_preview);
        }

        // Calling step_paged on a non-paged planner still panics with the non-paged message.
        let mut non_paged = MosaicPlanner::new(
            &scenes_no_underlay,
            camera,
            1 << 20,
            false,
            false,
            false,
            CompositeKind::FirstValid,
        )
        .unwrap();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = non_paged.step_paged(&sources, &scenes_no_underlay, 1);
        }))
        .expect_err("step_paged on non-paged planner must panic");
        let msg = panic
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(msg.contains("non-paged"), "unexpected panic message: {msg}");

        // Empty mosaic keeps coarse_preview = true.
        let (_, empty_ready) = run_paged(&[], true, true);
        assert!(!empty_ready.layout.needs_draw_floor);
        assert!(empty_ready.layout.coarse_preview);
    }

    #[test]
    fn step_cached_mask_cache_matches_uncached_clip_masks() {
        let camera = flat_camera();
        let sources = BTreeMap::from([
            // Lower scene covers [0, 1000] x [0, 1000]
            (SourceId(0), raster(3857, [0., 1000.], 64, 16, 15.625, 1)),
            // Upper scene 1 overlaps the left half
            (SourceId(1), raster(3857, [0., 1000.], 32, 16, 15.625, 1)),
            // Upper scene 2 is disjoint to the right-bottom corner
            (SourceId(2), raster(3857, [600., 400.], 16, 16, 15.625, 1)),
        ]);
        let scenes = vec![
            MosaicScene {
                inputs: vec![InputBinding::auto(SourceId(0), 0)],
                bounds: None,
            },
            MosaicScene {
                inputs: vec![InputBinding::auto(SourceId(1), 0)],
                bounds: None,
            },
            MosaicScene {
                inputs: vec![InputBinding::auto(SourceId(2), 0)],
                bounds: None,
            },
        ];
        let have = Default::default();
        let pixels = ResidentPixels::default();
        let mut cache = MaskCache::default();

        for pass in 0..2 {
            let mut planner = MosaicPlanner::new(
                &scenes,
                camera,
                1 << 30,
                false,
                true,
                false,
                CompositeKind::FirstValid,
            )
            .unwrap();
            let mut ready = loop {
                let out = planner
                    .step_cached(&sources, &scenes, &have, &pixels, 1, Some(&mut cache))
                    .unwrap();
                if let Some(ready) = out.ready {
                    break ready;
                }
            };
            let cached_masks = ready.masks.expect("analytics masks");
            let uncached_masks = ready.layout.clip_masks(camera, &sources, &scenes).unwrap();
            assert_eq!(
                cached_masks, uncached_masks,
                "cached vs uncached masks differed on pass {pass}"
            );
        }
    }
}
