//! Moved verbatim from `lib.rs`.

use super::*;

/// Work for one camera or mosaic tile: `complete` textures are skipped (or
/// evaluated for analytics unless the host supplies their words), and a
/// partial texture whose prefix the host retained resumes after it.
fn camera_tile_mode(
    tile: &NativeTileSpec,
    complete: bool,
    retained_rows: &BTreeMap<u32, u32>,
    histogram: Option<&NativeHistogram>,
) -> NativeTileMode {
    let analytics =
        histogram.is_some_and(|h| !matches!(h.masks[tile.tile_id as usize], ClipMask::Empty));
    let height = tile.valid_rect.height();
    if complete {
        if analytics && retained_rows.get(&tile.tile_id) != Some(&height) {
            NativeTileMode::HistogramOnly
        } else {
            NativeTileMode::Skip
        }
    } else if let Some(&rows) = retained_rows.get(&tile.tile_id)
        && rows > 0
        && height > 1
    {
        NativeTileMode::Resume {
            rows,
            histogram_prefix: analytics,
        }
    } else {
        NativeTileMode::Display
    }
}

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
            q.drops = DropProtocol::Unpublished;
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
        self.restart_stale_plan();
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
                pixels,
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
                            q.output.format == PixelFormat::R32ui && self.cfg.dynamic_coverage,
                        ) {
                            Ok(planner) => planner,
                            Err(e) => break 'step Err(e),
                        },
                    };
                    let outcome = match planner.step_with_resident_pixels(
                        self.sources.indices(),
                        scenes,
                        have,
                        pixels,
                        budget,
                    ) {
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
                        let exact = layout
                            .view
                            .tiles
                            .iter()
                            .zip(&layout.scene_ids)
                            .filter(|(m, id)| {
                                have.get(&scenes[**id].inputs)
                                    .is_some_and(|keys| keys.contains(&m.tile.coord()))
                            })
                            .count();
                        q.drops = DropProtocol::published();
                        // Until a possible overlap DAG is built, its
                        // screen-grid edges must be assumed.
                        let dag_possible = q.output.format == PixelFormat::R32ui
                            && self.cfg.dynamic_coverage
                            && rg_mosaic::OverlapDagBuilder::applies(
                                &layout.view.tiles,
                                &layout.scene_ids,
                                *camera,
                            );
                        let stats = &mut self.native_stats;
                        stats.mosaic_needs_draw_floor = layout.needs_draw_floor || dag_possible;
                        stats.mosaic_coarse_preview = layout.coarse_preview;
                        stats.filter_donors_omitted = layout.filter_donors_omitted;
                        stats.resident_hidden_tiles = layout.resident_skipped as u64;
                        stats.resident_tiles_skipped = (layout.resident_skipped + exact) as u64;
                        if self.ledger_residency {
                            q.retained_rows = self.residency.resumed().collect();
                            if q.resident_words {
                                for id in self.residency.complete_visible() {
                                    let t = layout.view.tiles[id as usize].tile;
                                    q.retained_rows.insert(id, t.valid_rect.height());
                                }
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
                        let mut hist = NativeHistogram::grouped(
                            masks,
                            &tiles,
                            layout.scene_ids.clone(),
                            layers,
                            &mut self.histogram_cache,
                        );
                        hist.queue_shadows(&tiles, |t| {
                            let id = layout.scene_ids[t.tile_id as usize];
                            q.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                                && have
                                    .get(&scenes[id].inputs)
                                    .is_some_and(|keys| keys.contains(&t.coord()))
                        });
                        native_hist = Some(hist);
                    }
                    let resident = |id: usize, t: &NativeTileSpec| {
                        have.get(&scenes[id].inputs)
                            .is_some_and(|keys| keys.contains(&t.coord()))
                    };
                    let retained = &q.retained_rows;
                    self.native_stats.retained_rows = layout
                        .view
                        .tiles
                        .iter()
                        .zip(&layout.scene_ids)
                        .filter(|(m, id)| !resident(**id, &m.tile))
                        .filter_map(|(m, _)| {
                            let h = m.tile.valid_rect.height();
                            let rows = *retained.get(&m.tile.tile_id)?;
                            (h > 1).then(|| u64::from(rows.min(h - 1)))
                        })
                        .sum();
                    let (plan, coarse_units) = layout.schedule(
                        self.sources.indices(),
                        scenes,
                        self.arena.budget(),
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        |id, t| {
                            camera_tile_mode(t, resident(id, t), retained, native_hist.as_ref())
                        },
                    )?;
                    underlay_units = coarse_units;
                    // Strip validity is read from the R32UI nodata word.
                    let mut dynamic_floor = false;
                    if let Some(dag) = dag {
                        let masks = native_hist.as_ref().map(|h| &h.masks);
                        // Lookups refresh recency, from within an `Fn` callback.
                        let validity = RefCell::new(&mut self.validity);
                        let tiles = &layout.view.tiles;
                        let ids = &layout.scene_ids;
                        // The frontier consumes the host's drop reports.
                        let (dropped, acked) = q.drops.take_for_frontier();
                        let unprimed = rg_mosaic::UnprimedFrontier::new_with_resumed(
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
                            // A resumed tile's prefix was never observed here.
                            |t| {
                                let s = tiles[t].tile;
                                !resident(ids[t], &s)
                                    && s.valid_rect.height() > 1
                                    && retained.get(&s.tile_id).is_some_and(|&r| r > 0)
                            },
                            // The host reports the coarse tiles it drops when
                            // it receives the manifest, before its next poll,
                            // even when it drops none. A host that never
                            // reports gets no coarse witnesses.
                            rg_mosaic::Host {
                                dropped: &dropped,
                                coarse_preview: layout.coarse_preview,
                                drops_unreported: !acked,
                            },
                            coarse_units,
                        );
                        if let Some(u) = unprimed {
                            dynamic_floor = u.needs_draw_floor();
                            // No strip has executed yet: every tile's count is its full size.
                            let (f, released) = u.preload(
                                &plan,
                                &crate::query::UnitTable::for_plan(&plan, false, 0),
                            );
                            preloaded = released;
                            frontier = Some(f);
                        }
                    }
                    // The DAG is final: keep the floor only for padded proofs.
                    self.native_stats.mosaic_needs_draw_floor =
                        layout.needs_draw_floor || dynamic_floor;
                    manifest.get_or_insert((0, None));
                    Ok(Some(plan))
                })
            }
            Target::Camera {
                display,
                have,
                analytics,
            } => {
                let camera = &display.camera;
                // A paged single view (Manifest v4) plans against the page
                // pool: its budget is what the pool can hold of this layer.
                let cap = self.residency.cap_or(self.native_gpu_bytes);
                let layer = (self.ledger_residency && self.residency.is_paged()).then(|| {
                    let primary = q.inputs.first().map(|i| i.source);
                    let cog = primary.and_then(|id| self.sources.indices().get(&id));
                    cog.map_or_else(Vec::new, |cog| {
                        cog.ifds
                            .iter()
                            .map(|ifd| LevelGeometry {
                                dims: [ifd.width, ifd.height],
                                tile: [ifd.tile_width, ifd.tile_height],
                            })
                            .collect()
                    })
                });
                let budget = layer.as_ref().map_or(self.native_gpu_bytes, |layer| {
                    let rgba = q.output.format == PixelFormat::Rgba8;
                    // The pool bounds the view only when it is smaller than the layer.
                    self.residency
                        .paged_capacity(cap, layer, rgba)
                        .map_or(self.native_gpu_bytes, |pool| {
                            self.native_gpu_bytes.min(pool)
                        })
                });
                let staged = match stage.staged.take() {
                    Some(StagedView::Camera(view)) => Ok(Some(view)),
                    _ => (|| {
                        if layer.is_some() && !*analytics {
                            return rg_plan::plan_paged_scene(
                                self.sources.indices(),
                                &q.inputs,
                                *camera,
                            );
                        }
                        // Exact native-resolution analytics still need the visible
                        // reference tile masks. Display-only paged views skip them.
                        let view = rg_plan::plan_native_view_with_residency(
                            self.sources.indices(),
                            &q.inputs,
                            *camera,
                            budget,
                            have,
                        )?;
                        let mesh = if layer.is_some() {
                            rg_plan::plan_scene_mesh(
                                self.sources.indices(),
                                &q.inputs,
                                *camera,
                                &view,
                            )?
                        } else {
                            None
                        };
                        Ok((view, mesh))
                    })()
                    .and_then(|(view, mesh)| {
                        self.native_stats.observe_camera_view(&view);
                        let group = self.residency.group(&q.inputs);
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
                            let plan = self
                                .residency
                                .plan_paged_view(
                                    q.id,
                                    cap,
                                    group,
                                    &tiles,
                                    mesh.as_ref(),
                                    Some((*display, budget)),
                                    layer,
                                    view.row_streaming,
                                )
                                .map_err(overflow)?;
                            // One mesh per scene replaces the per-tile meshes.
                            self.native_stats.observe_scene_mesh(mesh.as_ref());
                            let extra = plan.extra.iter().map(|t| NativeTileSpec {
                                tile_id: t.id,
                                primary_ifd: t.coord.ifd,
                                tx: t.coord.tx,
                                ty: t.coord.ty,
                                valid_rect: t.rect,
                            });
                            q.paged = Some(PagedTiles {
                                extra: extra.collect(),
                                settled: self.residency.settled_tiles().collect(),
                            });
                            plan.manifest
                        } else {
                            let entries: Vec<_> = view
                                .tiles
                                .iter()
                                .map(|m| residency::ViewEntry::from_mesh(group, m))
                                .collect();
                            let v3 = self.ledger_residency;
                            self.residency
                                .plan_view(q.id, cap, &entries, v3, view.pack())
                                .map_err(overflow)?
                        };
                        manifest = Some((view.resolved_ifd, Some(blob)));
                        if self.ledger_residency {
                            q.retained_rows = self.residency.resumed().collect();
                            // The page pool keeps no CPU mirror of its texels.
                            if q.resident_words && layer.is_none() {
                                for id in self.residency.complete_visible() {
                                    let t = view.tiles[id as usize].tile;
                                    q.retained_rows.insert(id, t.valid_rect.height());
                                }
                            }
                        }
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
                    let mut tiles = view.tiles.iter().map(|m| m.tile).collect::<Vec<_>>();
                    let resident: BTreeSet<_> = match &q.paged {
                        // A paged view streams what its manifest left incomplete:
                        // also the tiles that share a page with a visible one,
                        // and none whose pages stay unmapped.
                        Some(paged) => {
                            tiles.extend_from_slice(&paged.extra);
                            paged.settled.clone()
                        }
                        None => have.iter().copied().collect(),
                    };
                    self.native_stats.tiles_visible = tiles.len() as u64;
                    if let (true, Some(program)) = (*analytics, q.program.scalar()) {
                        // Underlay tiles get empty masks, so coarse units never count.
                        let mut masks =
                            view.clip_masks(*camera, &self.sources.indices()[&q.inputs[0].source])?;
                        // Neither do tiles outside the view.
                        masks.resize_with(tiles.len(), || ClipMask::Empty);
                        let layer = masks.iter().any(|m| matches!(m, ClipMask::Full)).then(|| {
                            self.histogram_cache.select(
                                &q.inputs,
                                program,
                                q.output.histogram,
                                self.cfg.streaming_band_rows,
                            )
                        });
                        let mut hist =
                            NativeHistogram::new(masks, &tiles, &mut self.histogram_cache, layer);
                        hist.queue_shadows(&tiles, |t| {
                            q.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                                && resident.contains(&t.coord())
                        });
                        native_hist = Some(hist);
                    }
                    self.native_stats.proj_points = view.proj_points;
                    let retained = &q.retained_rows;
                    self.native_stats.retained_rows = tiles
                        .iter()
                        .filter(|t| !resident.contains(&t.coord()))
                        .filter_map(|t| {
                            let h = t.valid_rect.height();
                            let rows = *retained.get(&t.tile_id)?;
                            (h > 1).then(|| u64::from(rows.min(h - 1)))
                        })
                        .sum();
                    let plan = Plan::build_selected_native_rows(
                        self.sources.indices(),
                        &q.inputs,
                        &tiles,
                        self.cfg.streaming_band_rows,
                        q.output.format,
                        self.arena.budget(),
                        |t| {
                            camera_tile_mode(
                                t,
                                resident.contains(&t.coord()),
                                retained,
                                native_hist.as_ref(),
                            )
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
            // A resumed tile has no strip at row 0: count each tile's last strip.
            .filter(|u| {
                u.native_tile().is_some_and(|t| {
                    !u.histogram_only() && u.output_rect.y1 == t.valid_rect.height()
                })
            })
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
                    && !decoder.extend_stop_row(self.cfg.early_stop.then_some(pb.needed_rows))
                {
                    // Already stopped short of the new horizon: its discarded input is
                    // gone, so `can_reach` fails and admission replaces it.
                    debug_assert!(decoder.is_stopped());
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
