//! Moved verbatim from `lib.rs`.

use super::*;

impl Engine {
    /// Planning steps worth up to `budget` work units. Returns the units spent
    /// (native pixels touched), so a poll budget bounds staged planning the way
    /// it bounds decoding.
    pub(crate) fn prepare_plan(&mut self, budget: u64) -> u64 {
        let Some(q) = self.query.as_mut() else { return 0 };
        let mut manifest = None;
        let mut step_cost = 0u64;
        let mut preloaded = Vec::new();
        let adaptive = !self.fixed_coalescing
            && q.inputs
                .iter()
                .any(|i| self.network.origin(i.source).is_some());
        q.prioritize_levels = matches!(q.target, Target::Camera { .. } | Target::Mosaic { .. })
            || adaptive && matches!(q.target, Target::Native { .. });
        // Phase one stops after publishing geometry (`Ok(None)`).
        let plan_res: Result<Option<Plan>, PlanError> = match &mut q.target {
            Target::Mosaic {
                analytics,
                camera,
                scenes,
                have,
            } => {
                // Opaque occlusion is exact only when validity is the input's own.
                let identity = matches!(
                    q.program.scalar().map(|p| p.insns()),
                    Some([rg_expr::Insn {
                        op: rg_expr::Op::Band { scale, add_offset, .. },
                        ..
                    }]) if scale.get() == 1. && add_offset.get() == 0.
                );
                // Budgeted steps: one scene fit, then (with analytics) a couple
                // of tiles of masks, then the overlap DAG. An unfinished step
                // parks the planner in `q.staged` and the poll yields.
                let ready: Result<Option<rg_plan::MosaicReady>, PlanError> = 'step: {
                    let mut planner = match q.staged.take() {
                        Some(StagedView::Mosaic(planner)) => planner,
                        _ => match rg_plan::MosaicPlanner::new(
                            scenes,
                            *camera,
                            self.native_gpu_bytes,
                            identity,
                            *analytics,
                            q.output.format == PixelFormat::R32ui,
                        ) {
                            Ok(planner) => planner,
                            Err(e) => break 'step Err(e),
                        },
                    };
                    let outcome = match planner.step(&self.sources, scenes, have, budget) {
                        Ok(outcome) => outcome,
                        Err(e) => break 'step Err(e),
                    };
                    step_cost = outcome.cost;
                    if outcome.fitted {
                        // Publish the geometry now; later steps plan the rest.
                        let layout = outcome
                            .ready
                            .as_ref()
                            .map(|r| &r.layout)
                            .or_else(|| planner.layout())
                            .expect("a fitted mosaic has a layout");
                        self.native_stats.observe_view(&layout.view);
                        manifest = Some((0, Some(layout.view.pack_scenes(&layout.scene_ids))));
                    }
                    if outcome.ready.is_none() {
                        q.staged = Some(StagedView::Mosaic(planner));
                    }
                    Ok(outcome.ready)
                };
                ready.and_then(|ready| {
                    let Some(rg_plan::MosaicReady {
                        layout,
                        masks,
                        overlap: dag,
                    }) = ready
                    else {
                        return Ok(None);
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
                        q.native_hist = Some(NativeHistogram::grouped(
                            masks,
                            &tiles,
                            layout.scene_ids.clone(),
                            layers,
                            &mut self.histogram_cache,
                        ));
                    }
                    let resident = |id: usize, t: &NativeTileSpec| {
                        have.get(&scenes[id].inputs)
                            .is_some_and(|keys| keys.contains(&t.coord()))
                    };
                    let (plan, coarse_units) = layout.schedule(
                        &self.sources,
                        scenes,
                        self.cfg.arena_bytes,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        |id, t| {
                            if !resident(id, t) {
                                NativeTileMode::Display
                            } else if q.native_hist.as_ref().is_some_and(|h| {
                                !matches!(h.masks[t.tile_id as usize], ClipMask::Empty)
                            }) {
                                NativeTileMode::HistogramOnly
                            } else {
                                NativeTileMode::Skip
                            }
                        },
                    )?;
                    q.underlay_units = coarse_units;
                    // Strip validity is read from the R32UI nodata word.
                    if let Some(dag) = dag {
                        let masks = q.native_hist.as_ref().map(|h| &h.masks);
                        // Lookups refresh recency, from within an `Fn` callback.
                        let validity = RefCell::new(&mut self.validity);
                        let tiles = &layout.view.tiles;
                        let ids = &layout.scene_ids;
                        q.frontier = MosaicFrontier::new(
                            dag,
                            &plan,
                            // Footprint-precedence analytics still count
                            // these tiles. Never cancel their units.
                            |t| masks.is_some_and(|m| !matches!(m[t], ClipMask::Empty)),
                            |t| {
                                let s = tiles[t].tile;
                                resident(ids[t], &s)
                                    .then(|| {
                                        validity.borrow_mut().get(
                                            &scenes[ids[t]].inputs,
                                            program,
                                            s.coord(),
                                        )
                                    })
                                    .flatten()
                            },
                            coarse_units,
                        );
                        if let Some(f) = &mut q.frontier {
                            preloaded = f.preload(&plan);
                        }
                    }
                    manifest.get_or_insert((0, None));
                    Ok(Some(plan))
                })
            }
            Target::Camera {
                camera,
                have,
                analytics,
            } => {
                let staged = match q.staged.take() {
                    Some(StagedView::Camera(view)) => Ok(Some(view)),
                    _ => rg_plan::plan_native_view_with_residency(
                        &self.sources,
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
                        manifest = Some((view.resolved_ifd, Some(view.pack())));
                        if *analytics && q.program.scalar().is_some() {
                            q.staged = Some(StagedView::Camera(view));
                            None
                        } else {
                            Some(view)
                        }
                    }),
                };
                staged.and_then(|view| {
                    let Some(mut view) = view else {
                        return Ok(None);
                    };
                    let tiles = view.tiles.iter().map(|m| m.tile).collect::<Vec<_>>();
                    if let (true, Some(program)) = (*analytics, q.program.scalar()) {
                        // Underlay tiles get empty masks, so coarse units never count.
                        let masks = view.clip_masks(*camera, &self.sources[&q.inputs[0].source])?;
                        let layer = masks.iter().any(|m| matches!(m, ClipMask::Full)).then(|| {
                            self.histogram_cache.select(
                                &q.inputs,
                                program,
                                q.output.histogram,
                                self.cfg.streaming_band_rows,
                            )
                        });
                        q.native_hist = Some(NativeHistogram::new(
                            masks,
                            &tiles,
                            &mut self.histogram_cache,
                            layer,
                        ));
                    }
                    self.native_stats.proj_points = view.proj_points;
                    let resident: BTreeSet<_> = have.iter().copied().collect();
                    let plan = Plan::build_selected_native_rows(
                        &self.sources,
                        &q.inputs,
                        &tiles,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        self.cfg.arena_bytes,
                        |t| {
                            if !resident.contains(&t.coord()) {
                                NativeTileMode::Display
                            } else if q.native_hist.as_ref().is_some_and(|h| {
                                !matches!(h.masks[t.tile_id as usize], ClipMask::Empty)
                            }) {
                                NativeTileMode::HistogramOnly
                            } else {
                                NativeTileMode::Skip
                            }
                        },
                    )?;
                    q.underlay_units = plan
                        .units
                        .iter()
                        .take_while(|u| {
                            u.native_tile()
                                .is_some_and(|t| t.primary_ifd != view.resolved_ifd)
                        })
                        .count();
                    manifest.get_or_insert((view.resolved_ifd, None));
                    Ok(Some(plan))
                })
            }
            Target::Native {
                tiles,
                have,
                band_rows,
            } => {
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
                let plan = Plan::build_native_rows(
                    &self.sources,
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
                                unit.native_tile()
                                    .is_some_and(|t| t.primary_ifd != finest.primary_ifd)
                            })
                            .count();
                    }
                }
                plan.map(Some)
            }
            Target::Window {
                reproj: Some(target),
                ..
            } => Plan::build_reprojected_with_format(
                &self.sources,
                &q.inputs,
                target,
                q.output.format,
                self.cfg.arena_bytes,
            )
            .map(Some),
            Target::Probe => Ok(Some(Plan::empty())),
            Target::Window {
                window,
                reproj: None,
            } => q
                .inputs
                .iter()
                .map(InputBinding::resolved)
                .collect::<Result<Vec<_>, _>>()
                .and_then(|inputs| {
                    Plan::build_with_format(
                        &self.sources,
                        &inputs,
                        *window,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        self.cfg.arena_bytes,
                    )
                })
                .map(Some),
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
                if let Some((ifd, Some(blob))) = manifest {
                    q.stats.resolved_ifd = ifd;
                    q.pending_view = Some(blob);
                }
                return step_cost;
            }
            Err(e) => {
                q.failed = Some(e.into());
                return step_cost;
            }
        };
        self.native_stats.tiles_scheduled = plan
            .units
            .iter()
            .filter(|u| u.native_tile().is_some() && u.output_rect.y0 == 0)
            .count() as u64;
        q.stats.total_planned_block_bytes = sim.total_compressed_bytes;
        q.stats.min_sim = Some(sim);
        let reprojected_ifd = match &plan.kind {
            PlanKind::Reprojected(meta) => meta.resolved_ifds.first().copied(),
            PlanKind::Rows | PlanKind::Native => None,
        };
        // Native manifests overwrite this below with the level they selected.
        q.stats.resolved_ifd = reprojected_ifd.unwrap_or_else(|| {
            q.inputs
                .first()
                .and_then(|i| i.resolved().ok())
                .map_or(0, |i| i.ifd)
        });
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
            }
        }
        if !self.blocks.is_empty() {
            q.resident_candidates.extend(
                plan.units
                    .iter()
                    .enumerate()
                    .filter(|(_, unit)| {
                        unit.deps.iter().all(|dep| {
                            self.blocks
                                .get(&dep.block)
                                .is_some_and(|cb| cb.state.watermark() >= dep.row_end)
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
        // Resident upper textures can already prove tiles hidden.
        if !preloaded.is_empty() {
            self.skip_units(preloaded);
        }
        step_cost
    }
}
