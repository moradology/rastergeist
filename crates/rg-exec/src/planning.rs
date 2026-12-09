//! Moved verbatim from `lib.rs`.

use super::*;

/// Result of one bounded planning step. A `manifest` is the packed geometry
/// the host draws from; the caller turns it into `Action::NativeView`.
pub(crate) enum StepOutcome {
    /// Planning continues on the next step. `cost` is the budget spent.
    Pending {
        cost: u64,
        manifest: Option<Vec<u8>>,
    },
    /// The plan is installed and the query is `Running`.
    Planned { manifest: Option<Vec<u8>> },
    /// Planning failed; the caller moves the query to `QueryPhase::Failed`
    /// (see [`Engine::apply_step_failure`]).
    Failed(PlanError),
}

impl Engine {
    /// Record a failed planning step in the query's phase.
    pub(crate) fn apply_step_failure(&mut self, err: PlanError) {
        if let Some(q) = self.query.as_mut() {
            q.fail(err.into());
        }
    }

    /// One planning step worth up to `budget` work units. Reports the units
    /// spent (native pixels touched), so a poll budget bounds staged planning
    /// the way it bounds decoding.
    pub(crate) fn prepare_plan(&mut self, budget: u64) -> StepOutcome {
        const IDLE: StepOutcome = StepOutcome::Pending {
            cost: 0,
            manifest: None,
        };
        let Some(q) = self.query.as_mut() else {
            return IDLE;
        };
        if matches!(q.phase, QueryPhase::Discovering(_)) {
            let QueryPhase::Discovering(target) =
                std::mem::replace(&mut q.phase, QueryPhase::Discovering(Target::Probe))
            else {
                unreachable!()
            };
            q.phase = QueryPhase::Planning(PlanStage {
                target,
                staged: None,
            });
        }
        let QueryPhase::Planning(stage) = &mut q.phase else {
            return IDLE;
        };
        let mut native_hist: Option<NativeHistogram> = None;
        let mut frontier: Option<MosaicFrontier> = None;
        let mut underlay_units = 0usize;
        let mut manifest = None;
        let mut step_cost = 0u64;
        let mut preloaded = Vec::new();
        let adaptive = self.link.is_adaptive()
            && q.inputs
                .iter()
                .any(|i| self.network.origin(i.source).is_some());
        q.prioritize_levels = matches!(stage.target, Target::Camera { .. } | Target::Mosaic { .. })
            || adaptive && matches!(stage.target, Target::Native { .. });
        // Phase one stops after publishing geometry (`Ok(None)`).
        let plan_res: Result<Option<Plan>, PlanError> = match &mut stage.target {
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
                let ready: Result<Option<rg_mosaic::MosaicReady>, PlanError> = 'step: {
                    let mut planner = match stage.staged.take() {
                        Some(StagedView::Mosaic(planner)) => planner,
                        _ => match rg_mosaic::MosaicPlanner::new(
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
                    let outcome = match planner.step(self.sources.indices(), scenes, have, budget) {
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
                        let blob = layout.view.pack_scenes(&layout.scene_ids);
                        let entries: Vec<_> = layout
                            .view
                            .tiles
                            .iter()
                            .zip(&layout.scene_ids)
                            .map(|(m, &scene)| {
                                let group = self.residency.group(&scenes[scene].inputs);
                                residency::ViewEntry::from_mesh(group, m)
                            })
                            .collect();
                        let cap = self.residency.cap_or(self.native_gpu_bytes);
                        let v3 = self.ledger_residency;
                        match self.residency.plan_view(q.id, cap, &entries, v3, blob) {
                            Ok(blob) => manifest = Some((0, Some(blob))),
                            Err(o) => {
                                break 'step Err(PlanError::ResidencyOverflow {
                                    needed: o.needed,
                                    cap: o.cap,
                                });
                            }
                        }
                    }
                    if outcome.ready.is_none() {
                        stage.staged = Some(StagedView::Mosaic(planner));
                    }
                    Ok(outcome.ready)
                };
                ready.and_then(|ready| {
                    let Some(rg_mosaic::MosaicReady {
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
                        native_hist = Some(NativeHistogram::grouped(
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
                        self.sources.indices(),
                        scenes,
                        self.arena.budget(),
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        |id, t| {
                            if !resident(id, t) {
                                NativeTileMode::Display
                            } else if native_hist.as_ref().is_some_and(|h| {
                                !matches!(h.masks[t.tile_id as usize], ClipMask::Empty)
                            }) {
                                NativeTileMode::HistogramOnly
                            } else {
                                NativeTileMode::Skip
                            }
                        },
                    )?;
                    underlay_units = coarse_units;
                    // Strip validity is read from the R32UI nodata word.
                    if let Some(dag) = dag {
                        let masks = native_hist.as_ref().map(|h| &h.masks);
                        // Lookups refresh recency, from within an `Fn` callback.
                        let validity = RefCell::new(&mut self.validity);
                        let tiles = &layout.view.tiles;
                        let ids = &layout.scene_ids;
                        frontier = MosaicFrontier::new(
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
                        if let Some(f) = &mut frontier {
                            // No strip has executed yet: every tile's count is its full size.
                            preloaded = f.preload(
                                &plan,
                                &crate::query::UnitTable::for_plan(&plan, false, 0),
                            );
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
                let staged = match stage.staged.take() {
                    Some(StagedView::Camera(view)) => Ok(Some(view)),
                    _ => rg_plan::plan_native_view_with_residency(
                        self.sources.indices(),
                        &q.inputs,
                        *camera,
                        self.native_gpu_bytes,
                        have,
                    )
                    .and_then(|view| {
                        self.native_stats.observe_camera_view(&view);
                        let blob = view.pack();
                        let group = self.residency.group(&q.inputs);
                        let entries: Vec<_> = view
                            .tiles
                            .iter()
                            .map(|m| residency::ViewEntry::from_mesh(group, m))
                            .collect();
                        let cap = self.residency.cap_or(self.native_gpu_bytes);
                        let v3 = self.ledger_residency;
                        let blob = self
                            .residency
                            .plan_view(q.id, cap, &entries, v3, blob)
                            .map_err(|o| PlanError::ResidencyOverflow {
                                needed: o.needed,
                                cap: o.cap,
                            })?;
                        manifest = Some((view.resolved_ifd, Some(blob)));
                        Ok(if *analytics && q.program.scalar().is_some() {
                            stage.staged = Some(StagedView::Camera(view));
                            None
                        } else {
                            Some(view)
                        })
                    }),
                };
                staged.and_then(|view| {
                    let Some(mut view) = view else {
                        return Ok(None);
                    };
                    let tiles = view.tiles.iter().map(|m| m.tile).collect::<Vec<_>>();
                    if let (true, Some(program)) = (*analytics, q.program.scalar()) {
                        // Underlay tiles get empty masks, so coarse units never count.
                        let masks =
                            view.clip_masks(*camera, &self.sources.indices()[&q.inputs[0].source])?;
                        let layer = masks.iter().any(|m| matches!(m, ClipMask::Full)).then(|| {
                            self.histogram_cache.select(
                                &q.inputs,
                                program,
                                q.output.histogram,
                                self.cfg.streaming_band_rows,
                            )
                        });
                        native_hist = Some(NativeHistogram::new(
                            masks,
                            &tiles,
                            &mut self.histogram_cache,
                            layer,
                        ));
                    }
                    self.native_stats.proj_points = view.proj_points;
                    let resident: BTreeSet<_> = have.iter().copied().collect();
                    let plan = Plan::build_selected_native_rows(
                        self.sources.indices(),
                        &q.inputs,
                        &tiles,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        self.arena.budget(),
                        |t| {
                            if !resident.contains(&t.coord()) {
                                NativeTileMode::Display
                            } else if native_hist.as_ref().is_some_and(|h| {
                                !matches!(h.masks[t.tile_id as usize], ClipMask::Empty)
                            }) {
                                NativeTileMode::HistogramOnly
                            } else {
                                NativeTileMode::Skip
                            }
                        },
                    )?;
                    underlay_units = plan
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
                    .and_then(|i| self.sources.index(i.source))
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
                    self.sources.indices(),
                    &q.inputs,
                    tiles,
                    have,
                    *band_rows,
                    q.output.format,
                    self.arena.budget(),
                );
                if adaptive {
                    if let (Ok(plan), Some(finest)) = (&plan, tiles.last()) {
                        underlay_units = plan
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
                self.sources.indices(),
                &q.inputs,
                target,
                q.output.format,
                self.arena.budget(),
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
                        self.sources.indices(),
                        &inputs,
                        *window,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        self.arena.budget(),
                    )
                })
                .map(Some),
        };
        let plan_res = plan_res.and_then(|plan| {
            plan.map(|plan| {
                let sim = plan.simulate_min(self.arena.budget())?;
                Ok((plan, sim))
            })
            .transpose()
        });
        let (plan, sim) = match plan_res {
            Ok(Some(planned)) => planned,
            Ok(None) => {
                // Phase one: publish the geometry now, plan on the next poll.
                let manifest = match manifest {
                    Some((ifd, Some(blob))) => {
                        q.stats.resolved_ifd = ifd;
                        Some(blob)
                    }
                    _ => None,
                };
                return StepOutcome::Pending {
                    cost: step_cost,
                    manifest,
                };
            }
            Err(e) => return StepOutcome::Failed(e),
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
                self.sources.ensure_level_boundaries(input.source);
            }
        }
        for (key, pb) in &plan.blocks {
            if q.prioritize_levels {
                q.physical_offsets.insert((key.source, pb.offset));
            }
        }
        // Planning-only inputs (`have`, camera) die with the stage; mosaic
        // scenes survive in the run state to key the validity cache.
        let ordered = matches!(stage.target, Target::Camera { .. } | Target::Mosaic { .. });
        let QueryPhase::Planning(PlanStage { target, .. }) =
            std::mem::replace(&mut q.phase, QueryPhase::Discovering(Target::Probe))
        else {
            unreachable!()
        };
        let scenes = match target {
            Target::Mosaic { scenes, .. } => scenes,
            _ => Vec::new(),
        };
        let analytics = native_hist.map_or(Analytics::None, Analytics::Native);
        let mut run = RunState::new(
            plan,
            analytics,
            frontier,
            scenes,
            Admission::from_underlay(underlay_units),
            ordered,
        );
        if !self.blocks.is_empty() {
            // An in-flight block adopted from an earlier query keeps decoding up to
            // max(existing, new) rows. One that already stopped short is replaced at
            // admission.
            for (key, pb) in &run.plan.blocks {
                if let Some(BlockState::Decoding { decoder, .. }) =
                    self.blocks.get_mut(key).map(|cb| &mut cb.state)
                {
                    decoder.extend_stop_row(self.cfg.early_stop.then_some(pb.needed_rows));
                }
            }
            for pos in run.units.eligible_positions() {
                if deps_ready(&self.blocks, &run.plan.units[pos]) {
                    run.units.mark_resident(pos);
                }
            }
        }
        q.phase = QueryPhase::Running(Box::new(run));
        let mut published = None;
        if let Some((ifd, blob)) = manifest {
            q.stats.resolved_ifd = ifd;
            published = blob;
        }
        // Resident upper textures can already prove tiles hidden.
        if !preloaded.is_empty() {
            self.skip_units(preloaded);
        }
        StepOutcome::Planned {
            manifest: published,
        }
    }
}
