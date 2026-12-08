//! Native mosaic geometry, shared GPU level selection and tile execution order.
use super::*;
use std::collections::VecDeque;

/// One scene in bottom-to-top painter order. Bounds, when supplied by a catalog,
/// must enclose the entire scene in EPSG:3857 (unwrapped X at the dateline).
#[derive(Clone, Debug)]
pub struct MosaicScene {
    pub input: InputBinding,
    pub bounds: Option<[f64; 4]>,
    pub have: BTreeSet<(u16, u32, u32)>,
}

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

/// Oriented boundary of the actual indexed triangles. Opposing edges cancel
/// only when their projected endpoints agree exactly. Cracks, holes, clipped
/// polar meshes and nonconvex scene outlines therefore remain in the test.
struct Coverage {
    edges: Vec<(Point, Point, i32)>,
}

impl Coverage {
    fn new(view: &NativeView) -> Self {
        let mut counts = BTreeMap::new();
        for m in &view.tiles {
            let points: Vec<_> = m
                .vertices
                .iter()
                .map(|v| {
                    [m.origin[0] + f64::from(v[0]), m.origin[1] + f64::from(v[1])].map(f64::to_bits)
                })
                .collect();
            for tri in m.indices.chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| points[i as usize]);
                for (a, b) in [(a, b), (b, c), (c, a)] {
                    if a < b {
                        *counts.entry((a, b)).or_default() += 1;
                    }
                    if b < a {
                        *counts.entry((b, a)).or_default() -= 1;
                    }
                }
            }
        }
        let edges = counts
            .into_iter()
            .filter(|(_, n)| *n != 0)
            .map(|((a, b), n)| (a.map(f64::from_bits), b.map(f64::from_bits), n))
            .collect();
        Self { edges }
    }

    fn covers(&self, lower: &TileMesh) -> bool {
        let b = lower.bounds;
        let [x0, y0, x1, y1] = [
            lower.origin[0] + f64::from(b[0]),
            lower.origin[1] + f64::from(b[1]),
            lower.origin[0] + f64::from(b[2]),
            lower.origin[1] + f64::from(b[3]),
        ];
        let mut winding = 0;
        for &(a, b, n) in &self.edges {
            // Reject even tangency. If no boundary can enter the lower bounding
            // box, the winding number at one corner holds everywhere inside.
            if a[0].min(b[0]) <= x1
                && a[0].max(b[0]) >= x0
                && a[1].min(b[1]) <= y1
                && a[1].max(b[1]) >= y0
            {
                return false;
            }
            let cross = (b[0] - a[0]) * (y0 - a[1]) - (b[1] - a[1]) * (x0 - a[0]);
            if a[1] <= y0 && b[1] > y0 && cross > 0. {
                winding += n;
            }
            if b[1] <= y0 && a[1] > y0 && cross < 0. {
                winding -= n;
            }
        }
        winding != 0
    }
}

struct SceneView {
    id: usize,
    view: NativeView,
    coverage: Option<Coverage>,
    coarsest: bool,
}

impl SceneView {
    fn occludes(&self, tile: &TileMesh) -> bool {
        self.coverage.as_ref().is_some_and(|c| {
            c.covers(tile)
                || self.view.tiles.iter().any(|upper| {
                    upper.origin == tile.origin
                        && upper.vertices == tile.vertices
                        && upper.indices == tile.indices
                })
        })
    }
}

/// Select all levels together. Charge only kept textures and meshes. When
/// over budget, downgrade the largest remaining contributor and retest coverage.
fn fit_views(
    sources: &BTreeMap<SourceId, CogIndex>,
    scenes: &[MosaicScene],
    camera: Camera3857,
    gpu: u64,
    identity_band: bool,
) -> Result<Vec<SceneView>, PlanError> {
    let mut views = Vec::new();
    for (id, scene) in scenes.iter().enumerate() {
        if !scene.intersects(camera)? {
            continue;
        }
        let view = plan_native_view_with_budget(sources, &[scene.input], camera, gpu)?;
        if !view.tiles.is_empty() {
            let can_cover =
                !views.is_empty() && identity_band && opaque(&sources[&scene.input.source]);
            let coverage = can_cover.then(|| Coverage::new(&view));
            views.push(SceneView {
                id,
                view,
                coverage,
                coarsest: false,
            });
        }
    }
    loop {
        let mut keep = Vec::new();
        let mut costs = Vec::new();
        for (i, scene) in views.iter().enumerate() {
            let kept: Vec<_> = scene
                .view
                .tiles
                .iter()
                .map(|t| !views[i + 1..].iter().any(|v| v.occludes(t)))
                .collect();
            costs.push(
                scene
                    .view
                    .tiles
                    .iter()
                    .zip(&kept)
                    .filter(|(_, k)| **k)
                    .map(|(t, _)| t.gpu_bytes())
                    .sum::<u64>(),
            );
            keep.push(kept);
        }
        if costs.iter().sum::<u64>() <= gpu {
            for (scene, kept) in views.iter_mut().zip(keep) {
                let mut keep = kept.into_iter();
                scene.view.tiles.retain(|_| keep.next().unwrap());
            }
            return Ok(views);
        }
        let i = (0..views.len())
            .filter(|&i| costs[i] != 0 && !views[i].coarsest)
            .max_by_key(|&i| costs[i])
            .ok_or(PlanError::GpuBudget)?;
        let scene = &mut views[i];
        let size = scene
            .view
            .tiles
            .iter()
            .map(TileMesh::gpu_bytes)
            .sum::<u64>();
        match plan_native_view_with_budget(sources, &[scenes[scene.id].input], camera, size - 1) {
            Ok(next) => {
                if scene.coverage.is_some() {
                    scene.coverage = Some(Coverage::new(&next));
                }
                scene.view = next;
            }
            Err(PlanError::GpuBudget) => scene.coarsest = true,
            Err(e) => return Err(e),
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
            for mut mesh in v.tiles {
                mesh.tile.tile_id = view.tiles.len() as u32;
                let t = mesh.tile;
                if !scenes[id].have.contains(&(t.primary_ifd, t.tx, t.ty)) {
                    stages[usize::from(has_underlay && mesh.level == MeshLevel::Fine)].push_back(t);
                }
                scene_ids.push(id);
                view.tiles.push(mesh);
            }
            queues.push((id, stages));
        }
        let mut plan = Plan::row_plan(Rect::new(0, 0, 0, 0));
        let mut coarse_units = 0;
        for stage in 0..2 {
            loop {
                let mut progress = false;
                for (id, stages) in &mut queues {
                    if let Some(t) = stages[stage].pop_front() {
                        let input = scenes[*id].input;
                        let binding = InputBinding::fixed(input.source, t.primary_ifd, input.band);
                        let r = t.valid_rect;
                        plan.append_tile_rows(
                            sources,
                            &[binding],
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
