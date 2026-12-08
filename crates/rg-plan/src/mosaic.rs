//! Native mosaic geometry, shared GPU level selection and tile execution order.
use super::*;
use std::collections::VecDeque;

/// One scene in bottom-to-top painter order. Bounds, when supplied by a catalog,
/// must enclose the entire scene in EPSG:3857 (unwrapped X at the dateline).
#[derive(Clone, Debug)]
pub struct MosaicScene {
    pub inputs: Vec<InputBinding>,
    pub bounds: Option<[f64; 4]>,
}

/// Completed textures for the submitted expression, grouped by ordered input bindings.
pub type MosaicResidency = BTreeMap<Vec<InputBinding>, BTreeSet<(u16, u32, u32)>>;

impl MosaicScene {
    pub fn intersects(&self, camera: Camera3857) -> Result<bool, PlanError> {
        self.bounds.map_or(Ok(true), |b| camera.intersects(b))
    }
}

pub struct MosaicPlan {
    pub plan: Plan,
    pub view: NativeView,
    pub scene_ids: Vec<usize>,
    pub coarse_units: usize,
}

fn opaque(cog: &CogIndex) -> bool {
    use cogzilla_raster::SampleType::*;
    cog.nodata.is_none()
        && cog.nodata_f64.is_none()
        && cog.nodata_i64.is_none()
        && cog.nodata_u64.is_none()
        && cog.nodata_raw.is_none()
        && cog.ifds.iter().all(|i| {
            matches!(
                i.sample_type,
                Bool | Uint1
                    | Uint4
                    | Uint8
                    | Int8
                    | Uint12
                    | Uint16
                    | Int16
                    | Uint32
                    | Int32
                    | Uint64
                    | Int64
            ) && i.extra_samples.is_empty()
                && i.mask_ifd.is_none()
                && !i.tile_byte_counts.contains(&0)
                && !i.tile_offsets.contains(&0)
        })
}

type Point = [f64; 2];
type Bounds = [f64; 4];

fn mesh_bounds(mesh: &TileMesh) -> Bounds {
    let [x, y] = mesh.origin;
    let [l, b, r, t] = mesh.bounds.map(f64::from);
    [x + l, y + b, x + r, y + t]
}

fn touches(a: Bounds, b: Bounds) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

/// Boundaries of the *fine* mesh. Match edges by native pixel topology; a
/// different packed position for a shared vertex leaves both edges as barriers.
/// Coarse and fine have independent tessellations and must never cancel edges.
struct Coverage {
    barriers: Vec<Bounds>,
    screen_pixel: Point,
}

impl Coverage {
    fn new(view: &NativeView, camera: Camera3857) -> Self {
        let mut edges = BTreeMap::new();
        let mut barriers = Vec::new();
        let mut barrier = |a: Point, b: Point| {
            barriers.push([
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[0].max(b[0]),
                a[1].max(b[1]),
            ]);
        };
        for m in view.tiles.iter().filter(|m| m.level == MeshLevel::Fine) {
            let r = m.tile.valid_rect;
            let vertices: Vec<_> = m
                .vertices
                .iter()
                .map(|&[x, y, u, v]| {
                    let uv = [
                        (f64::from(r.x0) + f64::from(u)).to_bits(),
                        (f64::from(r.y0) + f64::from(v)).to_bits(),
                    ];
                    (uv, [m.origin[0] + f64::from(x), m.origin[1] + f64::from(y)])
                })
                .collect();
            for tri in m.indices.chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| vertices[usize::from(i)]);
                for ((u, p), (v, q)) in [(a, b), (b, c), (c, a)] {
                    if let Some((prev_q, prev_p)) = edges.remove(&(v, u)) {
                        if p != prev_p || q != prev_q {
                            barrier(p, q);
                            barrier(prev_p, prev_q);
                        }
                    } else if let Some((old_p, old_q)) = edges.insert((u, v), (p, q)) {
                        barrier(old_p, old_q);
                    }
                }
            }
        }
        for (a, b) in edges.into_values() {
            barrier(a, b);
        }
        Self {
            barriers,
            screen_pixel: [
                (camera.bounds[2] - camera.bounds[0]) / f64::from(camera.width),
                (camera.bounds[3] - camera.bounds[1]) / f64::from(camera.height),
            ],
        }
    }

    fn covers(&self, upper: &NativeView, bounds: Bounds) -> bool {
        // Include one screen pixel on all sides for raster subpixel rounding.
        let [x0, y0, x1, y1] = bounds;
        let [dx, dy] = self.screen_pixel;
        let b = [x0 - dx, y0 - dy, x1 + dx, y1 + dy];
        if self.barriers.iter().any(|&edge| touches(edge, b)) {
            return false;
        }
        // With no boundary entering the box the oriented triangle multiplicity
        // is constant throughout. Certify a nonzero multiplicity at an interior
        // point directly, avoiding ray crossings on horizontal edges/vertex rows.
        let p = [b[0] + (b[2] - b[0]) * 0.37, b[1] + (b[3] - b[1]) * 0.61];
        let mut multiplicity = 0i64;
        for m in upper.tiles.iter().filter(|m| {
            m.level == MeshLevel::Fine && touches(mesh_bounds(m), [p[0], p[1], p[0], p[1]])
        }) {
            for tri in m.indices.chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| {
                    let v = m.vertices[usize::from(i)];
                    [m.origin[0] + f64::from(v[0]), m.origin[1] + f64::from(v[1])]
                });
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
    rank: usize,
    scales: Vec<f64>,
    footprint: Bounds,
    weight: f64,
}

impl SceneView {
    fn occludes(&self, tile: &TileMesh) -> bool {
        self.coverage.as_ref().is_some_and(|c| {
            c.covers(&self.view, mesh_bounds(tile))
                || self.view.tiles.iter().any(|upper| {
                    upper.origin == tile.origin
                        && upper.vertices == tile.vertices
                        && upper.indices == tile.indices
                })
        })
    }
}

/// Project a retained tile's bilinear sampling strip (or diagonal corner).
/// Every sample that can read its neighbour lies in a triangle touching this
/// one-texel band. Whole triangle bounds conservatively enclose its projection.
fn gutter_footprint(mesh: &TileMesh, dx: i32, dy: i32) -> Option<Bounds> {
    let r = mesh.tile.valid_rect;
    let band = |length: u32, dir| match dir {
        -1 => (0., 1.),
        1 => (f64::from(length.saturating_sub(1)), f64::from(length)),
        _ => (0., f64::from(length)),
    };
    let (u0, u1) = band(r.width(), dx);
    let (v0, v1) = band(r.height(), dy);
    let mut bounds: Option<Bounds> = None;
    for tri in mesh.indices.chunks_exact(3) {
        let v = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[usize::from(i)]);
        if v.iter().all(|p| f64::from(p[2]) < u0)
            || v.iter().all(|p| f64::from(p[2]) > u1)
            || v.iter().all(|p| f64::from(p[3]) < v0)
            || v.iter().all(|p| f64::from(p[3]) > v1)
        {
            continue;
        }
        for [x, y, ..] in v {
            let (x, y) = (mesh.origin[0] + f64::from(x), mesh.origin[1] + f64::from(y));
            let b = bounds.get_or_insert([x, y, x, y]);
            *b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
    }
    bounds
}

struct UpperViews<'a>(&'a [SceneView]);

impl camera::MeshOcclusion for UpperViews<'_> {
    fn hidden(&self, tile: &TileMesh) -> bool {
        self.0.iter().any(|s| s.occludes(tile))
    }

    fn needs_gutter(&self, tile: &TileMesh, dx: i32, dy: i32) -> bool {
        gutter_footprint(tile, dx, dy).is_some_and(|b| {
            !self
                .0
                .iter()
                .any(|s| s.coverage.as_ref().is_some_and(|c| c.covers(&s.view, b)))
        })
    }
}

/// Weight visible area by distance from the viewport center. Normalize in
/// viewport units so the decision is independent of zoom and output size.
fn priority(view: &NativeView, camera: Camera3857) -> (Bounds, f64) {
    let [x0, y0, x1, y1] = camera.bounds;
    let (w, h) = (x1 - x0, y1 - y0);
    let mut area = 0.;
    let mut footprint = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for mesh in view.tiles.iter().filter(|m| m.level == MeshLevel::Fine) {
        let [l, b, r, t] = mesh_bounds(mesh);
        let world = 2. * camera::CAP;
        let shift = (((x0 + x1 - l - r) * 0.5) / world).round() * world;
        let (l, r) = (
            ((l + shift - x0) / w).clamp(0., 1.),
            ((r + shift - x0) / w).clamp(0., 1.),
        );
        let (b, t) = (((b - y0) / h).clamp(0., 1.), ((t - y0) / h).clamp(0., 1.));
        footprint = [
            footprint[0].min(l),
            footprint[1].min(b),
            footprint[2].max(r),
            footprint[3].max(t),
        ];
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

fn fit_views(
    sources: &BTreeMap<SourceId, CogIndex>,
    scenes: &[MosaicScene],
    camera: Camera3857,
    gpu: u64,
    identity_band: bool,
) -> Result<Vec<SceneView>, PlanError> {
    // Equal bindings evaluate to identical values and validity everywhere. In
    // A/B/A the last A owns every valid A pixel; its holes also occur in the
    // first A. Plan that physical layer once, retaining its last painter index.
    let mut last_occurrence = BTreeMap::new();
    for (id, scene) in scenes.iter().enumerate() {
        if scene.intersects(camera)? {
            last_occurrence.insert(scene.inputs.as_slice(), id);
        }
    }
    let mut visible_ids: Vec<_> = last_occurrence.into_values().collect();
    visible_ids.sort_unstable();
    let build =
        |id: usize, min_rank, max_rank, upper: &[SceneView]| -> Result<SceneView, PlanError> {
            let scene = &scenes[id];
            let occluders = UpperViews(upper);
            let culling = upper
                .iter()
                .any(|s| s.coverage.is_some())
                .then_some(&occluders as &dyn camera::MeshOcclusion);
            let (view, rank, scales) = camera::plan_native_view_from_rank(
                sources,
                &scene.inputs,
                camera,
                gpu,
                min_rank,
                max_rank,
                culling,
            )?;
            let can_cover = id != visible_ids[0]
                && !view.tiles.is_empty()
                && identity_band
                && scene.inputs.len() == 1
                && opaque(&sources[&scene.inputs[0].source]);
            let coverage = can_cover.then(|| Coverage::new(&view, camera));
            let (footprint, weight) = priority(&view, camera);
            Ok(SceneView {
                id,
                view,
                coverage,
                rank,
                scales,
                footprint,
                weight,
            })
        };
    // The top layer establishes coverage before lower levels are tested
    // against the GPU cap. Fully hidden tiles need no texture or mesh storage.
    let mut views = Vec::new();
    for &id in visible_ids.iter().rev() {
        views.push(build(id, 0, usize::MAX, &views)?);
    }
    views.reverse();
    // Keep established scale ceilings when a change in tessellation shifts
    // a footprint by a fraction of a pixel. Each repair then tightens a
    // ceiling or advances a rank, including across missing overview levels.
    let mut last: Vec<_> = views.iter().map(|s| s.scales.len() - 1).collect();
    loop {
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
        if too_coarse.is_none() && behind.is_none() && costs.iter().sum::<u64>() <= gpu {
            return Ok(views);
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
        let was_opaque = views[i].coverage.is_some();
        views[i] = build(views[i].id, min_rank, last[i], &views[i + 1..])?;
        // A changed opaque footprint can expose or hide tiles at any lower
        // layer. Re-evaluate them in painter order at the selected ranks.
        if was_opaque || views[i].coverage.is_some() {
            for j in (0..i).rev() {
                views[j] = build(views[j].id, views[j].rank, last[j], &views[j + 1..])?;
            }
        }
    }
}

impl MosaicPlan {
    pub fn build(
        sources: &BTreeMap<SourceId, CogIndex>,
        scenes: &[MosaicScene],
        camera: Camera3857,
        gpu: u64,
        arena: usize,
        rows: u32,
        identity_band: bool,
        have: &MosaicResidency,
    ) -> Result<Self, PlanError> {
        let views = fit_views(sources, scenes, camera, gpu, identity_band)?;
        let mut view = NativeView {
            tiles: vec![],
            mesh_cells: 0,
            max_err_micro_px: 0,
            row_streaming: true,
            resolved_ifd: 0,
            proj_points: 0,
        };
        let mut scene_ids = Vec::new();
        let mut queues = Vec::new();
        for SceneView { id, view: v, .. } in views {
            view.proj_points += v.proj_points;
            view.max_err_micro_px = view.max_err_micro_px.max(v.max_err_micro_px);
            view.row_streaming &= v.row_streaming;
            view.mesh_cells = view.mesh_cells.max(v.mesh_cells);
            let mut stages = [VecDeque::new(), VecDeque::new()];
            let has_underlay = v.tiles.iter().any(|t| t.level == MeshLevel::Underlay);
            let resident = have.get(&scenes[id].inputs);
            for mut mesh in v.tiles {
                mesh.tile.tile_id = view.tiles.len() as u32;
                let t = mesh.tile;
                if !resident.is_some_and(|keys| keys.contains(&(t.primary_ifd, t.tx, t.ty))) {
                    stages[usize::from(has_underlay && mesh.level == MeshLevel::Fine)].push_back(t);
                }
                scene_ids.push(id);
                view.tiles.push(mesh);
            }
            queues.push((id, stages));
        }
        let mut plan = Plan::row_plan(Rect::new(0, 0, 0, 0));
        let mut coarse_units = 0;
        let mut levels = BTreeMap::new();
        for stage in 0..2 {
            loop {
                let mut progress = false;
                for (id, stages) in &mut queues {
                    if let Some(t) = stages[stage].pop_front() {
                        let level = match levels.entry((*id, t.primary_ifd)) {
                            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                            std::collections::btree_map::Entry::Vacant(e) => e.insert(
                                resolve_common_grid(sources, &scenes[*id].inputs, t.primary_ifd)?,
                            ),
                        };
                        let r = t.valid_rect;
                        plan.append_tile_rows(
                            sources,
                            &level.bindings,
                            t.tx,
                            t.ty,
                            r,
                            (r.x0, r.y0),
                            rows.max(1),
                            PixelFormat::Rg32f,
                            arena,
                            Some(t),
                        )?;
                        progress = true;
                    }
                }
                if !progress {
                    break;
                }
            }
            if stage == 0 {
                coarse_units = plan.units.len();
            }
        }
        Ok(Self {
            plan,
            view,
            scene_ids,
            coarse_units,
        })
    }
}
