//! `PixelGrid2D` scene planning, residency integration, row-plan assembly, and analytics.
//!
//! Converges on the existing page pool (`plan_paged_view` with `display: None`),
//! `NativeRowPlanner` (seeded with `resolve_pixel_grid`), `NativeHistogram`,
//! and bounded execution without calling any geographic projection code.

use crate::native::{HistogramCache, NativeHistogram};
use crate::page_residency::{LevelGeometry, PagedTile};
use crate::planning::pixel_tile_mode;
use crate::query::{PagedTiles, StagedView};
use crate::residency::{self, ResidencyLedger};
use crate::{Action, NativeStats, OutputSpec, QueryProgram};
use rg_core::{PixelFormat, QueryId, SourceId, TileCoord};
use rg_format::SourceIndex;
use rg_plan::{ClipMask, InputBinding, NativeTileSpec, PixelCamera, Plan, PlanError};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct PixelPlanCtx<'a> {
    pub sources: &'a BTreeMap<SourceId, SourceIndex>,
    pub residency: &'a mut ResidencyLedger,
    pub native_stats: &'a mut NativeStats,
    pub histogram_cache: &'a mut HistogramCache,
    pub native_gpu_bytes: u64,
    pub ledger_residency: bool,
    pub page_readback: bool,
    pub streaming_band_rows: u32,
    pub arena_budget: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_pixel_target(
    ctx: &mut PixelPlanCtx<'_>,
    query_id: QueryId,
    inputs: &[InputBinding],
    program: &QueryProgram,
    output: &OutputSpec,
    rendered_levels: Option<&mut Vec<Vec<InputBinding>>>,
    camera: PixelCamera,
    have: &[TileCoord],
    analytics: bool,
    staged: &mut Option<StagedView>,
    retained_rows: &mut BTreeMap<u32, u32>,
    paged_tiles: &mut Option<PagedTiles>,
    manifest: &mut Option<(u16, Option<Action>)>,
    native_hist: &mut Option<NativeHistogram>,
    underlay_units: &mut usize,
) -> Result<Option<Plan>, PlanError> {
    let cap = ctx.residency.cap_or(ctx.native_gpu_bytes);
    let paged = cfg!(target_arch = "wasm32") || (ctx.ledger_residency && ctx.residency.is_paged());
    let layer = paged.then(|| {
        let primary = inputs.first().map(|i| i.source);
        let cog = primary.and_then(|id| ctx.sources.get(&id));
        cog.map_or_else(Vec::new, |cog| {
            cog.iter()
                .map(|ifd| LevelGeometry {
                    dims: [ifd.width, ifd.height],
                    tile: [ifd.tile_width, ifd.tile_height],
                })
                .collect()
        })
    });
    let page_budget = layer.as_ref().map_or(ctx.native_gpu_bytes, |layer| {
        let rgba = output.format == PixelFormat::Rgba8;
        ctx.residency
            .paged_capacity(cap, layer, rgba)
            .map_or(ctx.native_gpu_bytes, |pool| ctx.native_gpu_bytes.min(pool))
    });

    let view = match staged.take() {
        Some(StagedView::Camera(view)) => Some(view),
        _ => {
            let (view, mesh) = if let Some(layer) = &layer {
                let limits = ctx.residency.paged_limits(cap);
                let log2 = limits.page_log2(layer);
                let page_size = 1u32 << log2;
                let window_side =
                    crate::page_table::PageTableGeometry::choose(log2, limits.max_texture).side();
                let max_pages =
                    (page_budget / crate::page_pool::PoolGeometry::page_bytes(log2)) as usize;
                let primary_id = inputs.first().ok_or(PlanError::NoInputs)?.source;
                let base = ctx
                    .sources
                    .get(&primary_id)
                    .ok_or(PlanError::MissingSource(primary_id))?
                    .level(0)
                    .ok_or(PlanError::InvalidIfd(primary_id, 0))?;
                let base_dims = [base.width, base.height];

                let mut rank = 0usize;
                loop {
                    let (v, m, chosen_rank, total_levels) = rg_plan::plan_pixel_scene_from_rank(
                        ctx.sources,
                        inputs,
                        camera,
                        page_budget,
                        rank,
                        true,
                    )?;
                    let Some(scene) = m else {
                        break (v, None);
                    };
                    match rg_plan::pixel_wanted_pages(
                        &scene,
                        camera,
                        base_dims,
                        page_size,
                        window_side,
                        max_pages,
                        false,
                    ) {
                        Ok(_) => break (v, Some(scene)),
                        Err(PlanError::GpuBudget) if chosen_rank + 1 < total_levels => {
                            rank = chosen_rank + 1;
                        }
                        Err(err) => return Err(err),
                    }
                }
            } else {
                rg_plan::plan_pixel_scene_with_budget(
                    ctx.sources,
                    inputs,
                    camera,
                    page_budget,
                    true,
                )?
            };
            ctx.native_stats.observe_camera_view(&view);
            let overflow = |o: residency::Overflow| PlanError::ResidencyOverflow {
                needed: o.needed,
                cap: o.cap,
            };
            let blob = if let Some(layer) = &layer {
                let tiles: Vec<_> = view
                    .tiles
                    .iter()
                    .map(|m| PagedTile {
                        id: m.tile.tile_id,
                        coord: m.tile.coord(),
                        rect: m.tile.valid_rect,
                        root: m.level == rg_plan::MeshLevel::Underlay,
                    })
                    .collect();
                let group = ctx.residency.group(inputs);
                // Pass `display: None` so the residency ledger derives demand from
                // explicit `PagedTile` rectangles without calling Mercator `fit_camera_pages`.
                let plan = ctx
                    .residency
                    .plan_paged_view(
                        query_id,
                        cap,
                        group,
                        &tiles,
                        mesh.as_ref(),
                        None,
                        layer,
                        view.row_streaming,
                    )
                    .map_err(overflow)?;
                ctx.native_stats.observe_scene_mesh(mesh.as_ref());
                let extra = plan.extra.iter().map(|t| NativeTileSpec {
                    tile_id: t.id,
                    primary_ifd: t.coord.ifd,
                    tx: t.coord.tx,
                    ty: t.coord.ty,
                    valid_rect: t.rect,
                });
                *paged_tiles = Some(PagedTiles {
                    root_ifd: mesh
                        .as_ref()
                        .and_then(|m| m.levels.last())
                        .map(|l| l.ifd)
                        .filter(|&ifd| ifd != view.resolved_ifd),
                    extra: extra.collect(),
                    settled: ctx.residency.settled_tiles().collect(),
                });
                Action::NativeView(plan.manifest)
            } else {
                Action::PlannedGeometry(view.tiles.iter().cloned().map(|m| (0, m)).collect())
            };
            if let Some(levels) = rendered_levels {
                let resolved =
                    if let Ok(lvl) = rg_plan::resolve_pixel_grid(ctx.sources, inputs, view.resolved_ifd) {
                        lvl.bindings
                            .iter()
                            .map(|b| InputBinding::fixed(b.source, b.ifd, b.band))
                            .collect()
                    } else {
                        inputs.to_vec()
                    };
                *levels = vec![resolved];
            }
            *manifest = Some((view.resolved_ifd, Some(blob)));
            if ctx.ledger_residency {
                *retained_rows = ctx.residency.resumed().collect();
                if ctx.page_readback {
                    retained_rows.extend(ctx.residency.pages().readable_tiles());
                }
            }
            if analytics && program.scalar().is_some() {
                *staged = Some(StagedView::Camera(view));
                None
            } else {
                Some(view)
            }
        }
    };

    let Some(view) = view else {
        return Ok(None);
    };

    let mut tiles = view.tiles.iter().map(|m| m.tile).collect::<Vec<_>>();
    let resident: BTreeSet<_> = match paged_tiles {
        Some(paged) => {
            tiles.extend_from_slice(&paged.extra);
            paged.settled.clone()
        }
        None => have.iter().copied().collect(),
    };
    ctx.native_stats.tiles_visible = tiles.len() as u64;

    if let (true, Some(prog)) = (analytics, program.scalar()) {
        let mut masks =
            rg_plan::pixel_clip_masks(&view, camera, &ctx.sources[&inputs[0].source])?;
        masks.resize_with(tiles.len(), || ClipMask::Empty);
        let layer = masks
            .iter()
            .any(|m| !matches!(m, ClipMask::Empty))
            .then(|| {
                ctx.histogram_cache.select(
                    inputs,
                    prog,
                    output.histogram,
                    ctx.streaming_band_rows,
                )
            });
        let mut hist = NativeHistogram::grouped(
            masks,
            &tiles,
            vec![0; tiles.len()],
            layer.map(|id| (0, id)).into_iter().collect(),
            ctx.histogram_cache,
            |_, t| {
                NativeHistogram::canonical_bands(
                    t,
                    retained_rows,
                    ctx.streaming_band_rows,
                    output.histogram.is_some(),
                    || resident.contains(&t.coord()),
                )
            },
        );
        if ctx.ledger_residency && ctx.page_readback {
            hist.queue_shadows(&tiles, |t| {
                retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
            });
        } else if !ctx.ledger_residency {
            hist.queue_shadows(&tiles, |t| {
                retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                    && resident.contains(&t.coord())
            });
        }
        *native_hist = Some(hist);
    }

    ctx.native_stats.proj_points = view.proj_points;
    ctx.native_stats.retained_rows = tiles
        .iter()
        .filter(|t| !resident.contains(&t.coord()))
        .filter_map(|t| {
            let h = t.valid_rect.height();
            let rows = *retained_rows.get(&t.tile_id)?;
            (h > 1).then(|| u64::from(rows.min(h - 1)))
        })
        .sum();

    let root_ifd = paged_tiles.as_ref().and_then(|p| p.root_ifd);
    if let Some(root) = root_ifd {
        tiles.sort_by_key(|tile| tile.primary_ifd != root);
    }

    let plan = Plan::build_selected_pixel_rows(
        ctx.sources,
        inputs,
        &tiles,
        ctx.streaming_band_rows,
        output.format,
        ctx.arena_budget,
        |t| {
            pixel_tile_mode(
                t,
                resident.contains(&t.coord()),
                retained_rows,
                native_hist.as_ref(),
            )
        },
    )?;

    *underlay_units = plan
        .units
        .iter()
        .take_while(|u| {
            u.native_tile().is_some_and(|t| {
                root_ifd.map_or(t.primary_ifd != view.resolved_ifd, |root| {
                    t.primary_ifd == root
                })
            })
        })
        .count();
    manifest.get_or_insert((view.resolved_ifd, None));
    Ok(Some(plan))
}
