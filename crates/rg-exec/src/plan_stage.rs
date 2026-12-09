//! Query planning: geometry staging, schedule construction and plan adoption.
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::{
    ActiveQuery, BlockState, Config, Engine, HistogramCache, MosaicFrontier, MosaicReady,
    NativeHistogram, NativeStats, StagedView, Target, ValidityCache, coverage,
};
use cogzilla_tiff::CogIndex;
use rg_core::{PixelFormat, SourceId};
use rg_geo::ClipMask;
use rg_plan::{MinSimReport, NativeTileMode, NativeTileSpec, Plan, PlanError};

fn camera_tile_mode(
    tile: &NativeTileSpec,
    complete: bool,
    retained_rows: &BTreeMap<u32, u32>,
    histogram: Option<&NativeHistogram>,
) -> NativeTileMode {
    let analytics =
        histogram.is_some_and(|h| !matches!(h.masks[tile.tile_id as usize], ClipMask::Empty));
    if complete {
        if analytics && retained_rows.get(&tile.tile_id) != Some(&tile.valid_rect.height()) {
            NativeTileMode::HistogramOnly
        } else {
            NativeTileMode::Skip
        }
    } else if let Some(&rows) = retained_rows.get(&tile.tile_id)
        && rows > 0
        && tile.valid_rect.height() > 1
    {
        NativeTileMode::Resume {
            rows,
            histogram_prefix: analytics,
        }
    } else {
        NativeTileMode::Display
    }
}

fn physical_level_boundaries(cog: &CogIndex) -> Vec<u64> {
    if cog.ifds.len() < 2 {
        return Vec::new();
    }
    // Most COGs store each level in a disjoint region. For those, keep only
    // one boundary per level and avoid allocating a second full tile index.
    let mut extents: Vec<_> = cog
        .ifds
        .iter()
        .filter_map(|meta| {
            let mut offsets = meta
                .tile_offsets
                .iter()
                .zip(&meta.tile_byte_counts)
                .filter(|(_, len)| **len > 0)
                .map(|(&offset, _)| offset);
            let first = offsets.next()?;
            Some(offsets.fold((first, first), |(lo, hi), off| (lo.min(off), hi.max(off))))
        })
        .collect();
    extents.sort_unstable();
    if extents.windows(2).all(|pair| pair[0].1 < pair[1].0) {
        return extents.into_iter().skip(1).map(|(lo, _)| lo).collect();
    }

    let mut offsets: Vec<_> = cog
        .ifds
        .iter()
        .enumerate()
        .flat_map(|(ifd, meta)| {
            meta.tile_offsets
                .iter()
                .zip(&meta.tile_byte_counts)
                .filter(|(_, len)| **len > 0)
                .map(move |(&offset, _)| (offset, ifd))
        })
        .collect();
    offsets.sort_unstable();
    offsets
        .windows(2)
        .filter(|pair| pair[0].1 != pair[1].1)
        .map(|pair| pair[1].0)
        .collect()
}

/// Disjoint engine state the per-target planning steps read and write while the
/// active query is borrowed.
struct PlanCtx<'a> {
    cfg: &'a Config,
    sources: &'a BTreeMap<SourceId, CogIndex>,
    native_gpu_bytes: u64,
    native_stats: &'a mut NativeStats,
    histogram_cache: &'a mut HistogramCache,
    validity: &'a ValidityCache,
}

/// What one planning step publishes besides its plan.
#[derive(Default)]
struct PlanStep {
    /// Resolved IFD and, when newly built, the packed geometry manifest.
    manifest: Option<(u16, Option<Vec<u8>>)>,
    /// Work units (native pixels touched) charged against the poll budget.
    cost: u64,
    /// Mosaic units already proven hidden by resident upper textures.
    preloaded: Vec<Range<usize>>,
}

impl Engine {
    /// One planning step. Returns its work units (native pixels touched), so a
    /// poll budget bounds staged planning the way it bounds decoding.
    pub(super) fn prepare_plan(&mut self) -> u64 {
        let Some(q) = self.query.as_mut() else {
            return 0;
        };
        let mut step = PlanStep::default();
        let adaptive = !self.fixed_coalescing
            && q.inputs
                .iter()
                .any(|i| self.network.origin(i.source).is_some());
        q.prioritize_levels = matches!(q.target, Target::Camera { .. } | Target::Mosaic { .. })
            || adaptive && matches!(q.target, Target::Native { .. });
        let mut ctx = PlanCtx {
            cfg: &self.cfg,
            sources: &self.sources,
            native_gpu_bytes: self.native_gpu_bytes,
            native_stats: &mut self.native_stats,
            histogram_cache: &mut self.histogram_cache,
            validity: &self.validity,
        };
        // Phase one stops after publishing geometry (`Ok(None)`).
        let plan_res: Result<Option<Plan>, PlanError> = match q.target {
            Target::Mosaic { .. } => ctx.plan_mosaic(q, &mut step),
            Target::Camera { .. } => ctx.plan_camera(q, &mut step),
            Target::Native { .. } => ctx.plan_native(q, adaptive),
            Target::Window { .. } => ctx.plan_window(q),
            Target::Probe => Ok(Some(Plan::empty())),
        };
        let plan_res = plan_res.and_then(|plan| {
            plan.map(|plan| {
                let sim = plan.simulate_min(self.cfg.arena_bytes)?;
                Ok((plan, sim))
            })
            .transpose()
        });
        let (plan, sim) = match plan_res {
            Ok(Some(planned)) => planned,
            Ok(None) => {
                // Phase one: publish the geometry now, plan on the next poll.
                if let Some((ifd, Some(blob))) = step.manifest {
                    q.stats.resolved_ifd = ifd;
                    q.pending_view = Some(blob);
                }
                return step.cost;
            }
            Err(e) => {
                q.failed = Some(e.into());
                return step.cost;
            }
        };
        self.adopt_plan(plan, sim, step.manifest, adaptive);
        // Resident upper textures can already prove tiles hidden.
        if !step.preloaded.is_empty() {
            self.skip_units(step.preloaded);
        }
        step.cost
    }

    /// Install a finished plan on the active query: telemetry, block liveness,
    /// physical-level indexes, resident candidates and the final manifest.
    fn adopt_plan(
        &mut self,
        plan: Plan,
        sim: MinSimReport,
        manifest: Option<(u16, Option<Vec<u8>>)>,
        adaptive: bool,
    ) {
        let Some(q) = self.query.as_mut() else {
            return;
        };
        self.native_stats.tiles_scheduled = plan
            .units
            .iter()
            .filter(|u| {
                u.native_tile
                    .is_some_and(|t| u.output_rect.y1 == t.valid_rect.height())
            })
            .count() as u64;
        q.stats.total_planned_block_bytes = sim.total_compressed_bytes;
        q.stats.min_sim = Some(sim);
        q.stats.resolved_ifd = q
            .reproj_meta
            .as_ref()
            .and_then(|m| m.resolved_ifds.first().copied())
            .unwrap_or_else(|| q.inputs.first().map_or(0, |i| i.ifd));
        // GPU-resident and off-screen tiles have no plan units. Keep a
        // sparse index of physical IFD transitions for those gaps too.
        if adaptive {
            for input in &q.inputs {
                if let Some(cog) = self.sources.get(&input.source) {
                    self.level_boundaries
                        .entry(input.source)
                        .or_insert_with(|| physical_level_boundaries(cog));
                }
            }
        }
        for (key, pb) in &plan.blocks {
            if q.prioritize_levels {
                q.physical_offsets.insert((key.source, pb.offset));
            }
            if let Some(cb) = self.blocks.get_mut(key) {
                cb.remaining_uses = pb.total_uses;
                // An in-flight block adopted from an earlier query keeps decoding up to
                // max(existing, new) rows. One that already stopped short is re-fetched
                // at admission.
                if let BlockState::Decoding { decoder, .. } = &mut cb.state {
                    decoder.extend_stop_row(self.cfg.early_stop.then_some(pb.needed_rows));
                }
            }
        }
        q.coarse_units = q.underlay_units;
        q.coarse_left = q.underlay_units;
        if !self.blocks.is_empty() {
            q.resident_candidates.extend(
                plan.units
                    .iter()
                    .enumerate()
                    .filter(|(_, unit)| {
                        unit.deps.iter().all(|dep| {
                            self.blocks
                                .get(&dep.block)
                                .is_some_and(|cb| cb.state.dep_ready(dep))
                        })
                    })
                    .map(|(index, _)| index),
            );
        }
        q.plan = Some(plan);
        if let Some((ifd, blob)) = manifest {
            q.stats.resolved_ifd = ifd;
            if blob.is_some() {
                q.pending_view = blob;
            }
        }
    }
}

impl PlanCtx<'_> {
    /// Mosaic planning: one bounded step per call (see [`Self::mosaic_step`]),
    /// then the schedule once the layout, masks and overlap DAG are ready.
    fn plan_mosaic(
        &mut self,
        q: &mut ActiveQuery,
        step: &mut PlanStep,
    ) -> Result<Option<Plan>, PlanError> {
        let Some(ready) = self.mosaic_step(q, step)? else {
            return Ok(None);
        };
        self.schedule_mosaic(q, ready, step).map(Some)
    }

    /// One bounded step per call: one scene fit, then (with analytics)
    /// a couple of tiles of masks, then the schedule. An unfinished
    /// step parks its state in `q.staged` and the poll yields.
    fn mosaic_step(
        &mut self,
        q: &mut ActiveQuery,
        step: &mut PlanStep,
    ) -> Result<Option<MosaicReady>, PlanError> {
        let Target::Mosaic { camera, scenes, .. } = &q.target else {
            unreachable!("mosaic planning requires a mosaic target");
        };
        match q.staged.take() {
            Some(StagedView::MosaicOverlap {
                layout,
                masks,
                mut builder,
            }) => {
                // Charge a full poll slice so every overlap batch yields cleanly.
                step.cost = 1_000_000;
                if builder.advance(&layout.view) {
                    let dag = builder.finish();
                    Ok(Some((layout, masks, dag)))
                } else {
                    q.staged = Some(StagedView::MosaicOverlap {
                        layout,
                        masks,
                        builder,
                    });
                    Ok(None)
                }
            }
            Some(StagedView::MosaicLayout(layout)) => Ok(Some((layout, None, None))),
            Some(StagedView::MosaicMasks(mut job)) => {
                let advanced = job.advance(self.sources, scenes);
                step.cost = job.last_step_cost();
                match advanced {
                    Err(e) => Err(e),
                    Ok(false) => {
                        q.staged = Some(StagedView::MosaicMasks(job));
                        Ok(None)
                    }
                    Ok(true) => {
                        let (layout, masks) = job.finish();
                        if q.output.format == PixelFormat::R32ui && self.cfg.dynamic_coverage {
                            if let Some(builder) = rg_geo::OverlapDagBuilder::new(
                                &layout.view,
                                &layout.scene_ids,
                                *camera,
                            ) {
                                q.staged = Some(StagedView::MosaicOverlap {
                                    layout,
                                    masks: Some(masks),
                                    builder,
                                });
                                return Ok(None);
                            }
                        }
                        Ok(Some((layout, Some(masks), None)))
                    }
                }
            }
            staged => self.advance_mosaic_fit(q, staged, step),
        }
    }

    /// Advance (or start) the incremental scene fit; publish its layout once it finishes.
    fn advance_mosaic_fit(
        &mut self,
        q: &mut ActiveQuery,
        staged: Option<StagedView>,
        step: &mut PlanStep,
    ) -> Result<Option<MosaicReady>, PlanError> {
        let Target::Mosaic {
            analytics,
            camera,
            scenes,
            have,
            pixels,
        } = &q.target
        else {
            unreachable!("mosaic planning requires a mosaic target");
        };
        // Opaque occlusion is exact only when validity is the input's own.
        let identity = matches!(
            q.program.scalar().map(|p| p.insns.as_slice()),
            Some([rg_expr::Insn::LoadBand {
                scale: 1.,
                add_offset: 0.,
                ..
            }])
        );
        let mut fit = match staged {
            Some(StagedView::MosaicFit(fit)) => fit,
            _ => rg_geo::MosaicFit::new(scenes, *camera, self.native_gpu_bytes, identity)?
                .with_analytics(*analytics),
        };
        let advanced = fit.advance_with_resident_pixels(self.sources, scenes, have, pixels);
        step.cost = fit.last_step_cost();
        match advanced {
            Err(e) => Err(e),
            Ok(false) => {
                q.staged = Some(StagedView::MosaicFit(fit));
                Ok(None)
            }
            Ok(true) => {
                let layout = fit.finish();
                self.publish_mosaic_layout(q, layout, step)
            }
        }
    }

    /// Publish a fitted layout's geometry and stage its masks, overlap DAG or
    /// schedule for the following polls.
    fn publish_mosaic_layout(
        &mut self,
        q: &mut ActiveQuery,
        layout: rg_geo::MosaicLayout,
        step: &mut PlanStep,
    ) -> Result<Option<MosaicReady>, PlanError> {
        let Target::Mosaic {
            analytics,
            camera,
            scenes,
            have,
            ..
        } = &q.target
        else {
            unreachable!("mosaic planning requires a mosaic target");
        };
        self.native_stats.observe_view(&layout.view);
        self.native_stats.filter_donors_omitted = layout.filter_donors_omitted;
        let exact = layout
            .scene_ids
            .iter()
            .zip(&layout.view.tiles)
            .filter(|(id, m)| {
                let t = m.tile;
                have.get(&scenes[**id].inputs)
                    .is_some_and(|keys| keys.contains(&(t.primary_ifd, t.tx, t.ty)))
            })
            .count();
        self.native_stats.resident_hidden_tiles = layout.resident_skipped as u64;
        self.native_stats.resident_tiles_skipped = (layout.resident_skipped + exact) as u64;
        step.manifest = Some((0, Some(layout.view.pack_scenes(&layout.scene_ids))));
        // Until a possible overlap DAG is built, its
        // screen-grid edges must be assumed.
        let dag_possible = q.output.format == PixelFormat::R32ui
            && self.cfg.dynamic_coverage
            && rg_geo::OverlapDagBuilder::applies(&layout.view, &layout.scene_ids, *camera);
        self.native_stats.mosaic_needs_draw_floor = layout.needs_draw_floor || dag_possible;
        self.native_stats.mosaic_coarse_preview = layout.coarse_preview;
        if *analytics {
            // Publish the geometry now; masks follow in later polls.
            rg_geo::MosaicMasks::new(layout, *camera, self.sources, scenes).map(|job| {
                q.staged = Some(StagedView::MosaicMasks(job));
                None
            })
        } else if q.output.format == PixelFormat::R32ui && self.cfg.dynamic_coverage {
            self.native_stats.tiles_scheduled = (layout.view.tiles.len() - exact) as u64;
            if let Some(builder) =
                rg_geo::OverlapDagBuilder::new(&layout.view, &layout.scene_ids, *camera)
            {
                q.staged = Some(StagedView::MosaicOverlap {
                    layout,
                    masks: None,
                    builder,
                });
                Ok(None)
            } else {
                q.staged = Some(StagedView::MosaicLayout(layout));
                Ok(None)
            }
        } else {
            // Without analytics each nonresident tile has display work.
            // Publish its known count along with geometry, before the
            // host supplies partial frontiers for that work.
            self.native_stats.tiles_scheduled = (layout.view.tiles.len() - exact) as u64;
            q.staged = Some(StagedView::MosaicLayout(layout));
            Ok(None)
        }
    }

    /// Build the mosaic's analytics histogram, schedule and coverage frontier
    /// from a ready layout.
    fn schedule_mosaic(
        &mut self,
        q: &mut ActiveQuery,
        (layout, masks, dag): MosaicReady,
        step: &mut PlanStep,
    ) -> Result<Plan, PlanError> {
        let Target::Mosaic { scenes, have, .. } = &q.target else {
            unreachable!("mosaic planning requires a mosaic target");
        };
        let program = q.program.scalar().expect("mosaics are scalar-only");
        if let Some(masks) = masks {
            // Clipping adds its checked projections to the view's count.
            self.native_stats.proj_points = layout.view.proj_points;
            let tiles: Vec<_> = layout.view.tiles.iter().map(|m| m.tile).collect();
            let mut layers = BTreeMap::new();
            for (mask, &id) in masks.iter().zip(&layout.scene_ids) {
                if matches!(mask, ClipMask::Full) && !layers.contains_key(&id) {
                    let layer = self.histogram_cache.select(
                        &scenes[id].inputs,
                        program,
                        q.output.histogram,
                        self.cfg.streaming_band_rows,
                    );
                    layers.insert(id, layer);
                }
            }
            let mut hist = NativeHistogram::grouped(
                masks,
                &tiles,
                layout.scene_ids.clone(),
                layers,
                self.histogram_cache,
            );
            hist.queue_shadows(&tiles, |t| {
                let id = layout.scene_ids[t.tile_id as usize];
                q.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                    && have
                        .get(&scenes[id].inputs)
                        .is_some_and(|keys| keys.contains(&(t.primary_ifd, t.tx, t.ty)))
            });
            q.native_hist = Some(hist);
        }
        let resident = |id: usize, t: &NativeTileSpec| {
            have.get(&scenes[id].inputs)
                .is_some_and(|keys| keys.contains(&(t.primary_ifd, t.tx, t.ty)))
        };
        let (plan, coarse_units) = layout.schedule(
            self.sources,
            scenes,
            self.cfg.arena_bytes,
            self.cfg.streaming_band_rows,
            q.output.format,
            |id, t| camera_tile_mode(t, resident(id, t), &q.retained_rows, q.native_hist.as_ref()),
        )?;
        q.underlay_units = coarse_units;
        // Strip validity is read from the R32UI nodata word.
        let mut dynamic_floor = false;
        if let Some(dag) = dag {
            let masks = q.native_hist.as_ref().map(|h| &h.masks);
            let validity = self.validity;
            let tiles = &layout.view.tiles;
            let ids = &layout.scene_ids;
            q.frontier = MosaicFrontier::new_with_resumed(
                dag,
                &plan,
                // Footprint-precedence analytics still count
                // these tiles. Never cancel their units.
                |t| masks.is_some_and(|m| !matches!(m[t], ClipMask::Empty)),
                |t| {
                    let s = tiles[t].tile;
                    resident(ids[t], &s)
                        .then(|| {
                            validity.get(
                                &scenes[ids[t]].inputs,
                                program,
                                (s.primary_ifd, s.tx, s.ty),
                            )
                        })
                        .flatten()
                },
                |t| {
                    let s = tiles[t].tile;
                    !resident(ids[t], &s)
                        && s.valid_rect.height() > 1
                        && q.retained_rows.get(&s.tile_id).is_some_and(|&r| r > 0)
                },
                // The host reports the coarse tiles it drops when
                // it receives the manifest, before this poll, even
                // when it drops none. A host that never reports
                // gets no coarse witnesses (PR #34 behavior).
                coverage::Host {
                    dropped: &q.dropped_tiles,
                    coarse_preview: layout.coarse_preview,
                    drops_unreported: !q.coarse_drop_ack,
                },
                coarse_units,
            );
            if let Some(f) = &mut q.frontier {
                dynamic_floor = f.needs_draw_floor();
                step.preloaded = f.preload(&plan);
            }
        }
        // The DAG is final: keep the floor only for padded proofs.
        self.native_stats.mosaic_needs_draw_floor = layout.needs_draw_floor || dynamic_floor;
        step.manifest.get_or_insert((0, None));
        Ok(plan)
    }

    /// Native camera planning: publish the visible view first, then build its
    /// analytics masks and row schedule on the next step.
    fn plan_camera(
        &mut self,
        q: &mut ActiveQuery,
        step: &mut PlanStep,
    ) -> Result<Option<Plan>, PlanError> {
        let Target::Camera {
            camera,
            have,
            analytics,
        } = &q.target
        else {
            unreachable!("camera planning requires a camera target");
        };
        let staged = match q.staged.take() {
            Some(StagedView::Camera(view)) => Ok(Some(view)),
            _ => rg_geo::plan_native_view_with_residency(
                self.sources,
                &q.inputs,
                *camera,
                self.native_gpu_bytes,
                have,
            )
            .map(|view| {
                self.native_stats.tiles_visible = view.tiles.len() as u64;
                self.native_stats.mesh_verts =
                    view.tiles.iter().map(|t| t.vertices.len() as u64).sum();
                self.native_stats.mesh_tris = view
                    .tiles
                    .iter()
                    .map(|t| (t.indices.len() / 3) as u64)
                    .sum();
                self.native_stats.max_err_micro_px = view.max_err_micro_px.into();
                step.manifest = Some((view.resolved_ifd, Some(view.pack())));
                q.staged = Some(StagedView::Camera(view));
                None
            }),
        };
        staged.and_then(|view| {
            let Some(mut view) = view else {
                return Ok(None);
            };
            let tiles = view.tiles.iter().map(|m| m.tile).collect::<Vec<_>>();
            let resident: BTreeSet<_> = have.iter().copied().collect();
            if let (true, Some(program)) = (*analytics, q.program.scalar()) {
                // Underlay tiles get empty masks, so coarse units never count.
                let masks =
                    rg_geo::clip_masks(&mut view, *camera, &self.sources[&q.inputs[0].source])?;
                let layer = masks.iter().any(|m| matches!(m, ClipMask::Full)).then(|| {
                    self.histogram_cache.select(
                        &q.inputs,
                        program,
                        q.output.histogram,
                        self.cfg.streaming_band_rows,
                    )
                });
                let mut hist = NativeHistogram::new(masks, &tiles, self.histogram_cache, layer);
                hist.queue_shadows(&tiles, |t| {
                    q.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                        && resident.contains(&(t.primary_ifd, t.tx, t.ty))
                });
                q.native_hist = Some(hist);
            }
            self.native_stats.proj_points = view.proj_points;
            let plan = rg_geo::build_selected_native_rows(
                self.sources,
                &q.inputs,
                &tiles,
                self.cfg.streaming_band_rows,
                q.output.format,
                self.cfg.arena_bytes,
                |t| {
                    camera_tile_mode(
                        t,
                        resident.contains(&(t.primary_ifd, t.tx, t.ty)),
                        &q.retained_rows,
                        q.native_hist.as_ref(),
                    )
                },
            )?;
            q.underlay_units = plan
                .units
                .iter()
                .take_while(|u| {
                    u.native_tile
                        .is_some_and(|t| t.primary_ifd != view.resolved_ifd)
                })
                .count();
            step.manifest.get_or_insert((view.resolved_ifd, None));
            Ok(Some(plan))
        })
    }

    /// Host-selected native tiles, coarse levels first when the origin is adaptive.
    fn plan_native(
        &mut self,
        q: &mut ActiveQuery,
        adaptive: bool,
    ) -> Result<Option<Plan>, PlanError> {
        let Target::Native {
            tiles,
            have,
            band_rows,
        } = &mut q.target
        else {
            unreachable!("native planning requires a native target");
        };
        // Establish coarse-first admission before computing liveness. Preserve
        // caller order within each level, even when IFD indices are unordered.
        if let Some(cog) = q
            .inputs
            .first()
            .filter(|_| adaptive)
            .and_then(|i| self.sources.get(&i.source))
        {
            tiles.sort_by_key(|tile| {
                let area = cog
                    .ifds
                    .get(usize::from(tile.primary_ifd))
                    .map(|ifd| u64::from(ifd.width) * u64::from(ifd.height));
                (area, tile.primary_ifd)
            });
        }
        self.native_stats.tiles_visible = tiles.len() as u64;
        let plan = rg_geo::build_native_rows(
            self.sources,
            &q.inputs,
            tiles,
            have,
            *band_rows,
            q.output.format,
            self.cfg.arena_bytes,
        );
        if adaptive {
            if let (Ok(plan), Some(finest)) = (&plan, tiles.last()) {
                q.underlay_units = plan
                    .units
                    .iter()
                    .take_while(|unit| {
                        unit.native_tile
                            .is_some_and(|t| t.primary_ifd != finest.primary_ifd)
                    })
                    .count();
            }
        }
        plan.map(Some)
    }

    /// Screen windows: reprojected into a target grid, or pixel-aligned.
    fn plan_window(&self, q: &mut ActiveQuery) -> Result<Option<Plan>, PlanError> {
        match &q.target {
            Target::Window {
                reproj: Some(target),
                ..
            } => rg_geo::build_reprojected_with_format(
                self.sources,
                &q.inputs,
                target,
                q.output.format,
                self.cfg.arena_bytes,
            )
            .map(|(plan, meta)| {
                q.reproj_meta = Some(meta);
                Some(plan)
            }),
            Target::Window {
                window,
                reproj: None,
            } => rg_geo::validate_aligned_geo_grids(self.sources, &q.inputs)
                .and_then(|()| {
                    Plan::build_pixel_aligned_with_format(
                        self.sources,
                        &q.inputs,
                        *window,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        self.cfg.arena_bytes,
                    )
                })
                .map(Some),
            _ => unreachable!("window planning requires a window target"),
        }
    }
}
