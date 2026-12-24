//! Moved verbatim from `lib.rs`.

use super::*;
use crate::block_stats::StatsInputs;
use rg_plan::{ProvisionalStretch, PruneReport};

fn apply_stats(
    plan: &mut Plan,
    program: &QueryProgram,
    resample: ResampleMode,
    inputs: StatsInputs<'_>,
    witnesses: Option<&mut BTreeSet<u32>>,
) -> (PruneReport, Option<ProvisionalStretch>) {
    // One program proves and estimates the whole plan.
    let usable = !program.per_scene() && inputs.sources.has_stats();
    let Some(program) = program.scalar(0).filter(|_| usable) else {
        return (PruneReport::default(), None);
    };
    // The sketch footprint needs the original block graph, including soon-to-be fills.
    let stretch = plan.provisional_stretch(program, &inputs, &|_| {
        program
            .linear_form()
            .map_or_else(rg_kernel::Affine1::default, |form| rg_kernel::Affine1 {
                scale: form.left.scale.get(),
                offset: form.left.offset.get(),
                ..Default::default()
            })
    });
    (
        plan.prune_with_witnesses(program, &inputs, resample, witnesses),
        stretch,
    )
}

#[cfg(feature = "pixel-grid")]
pub(crate) fn pixel_tile_mode(
    tile: &NativeTileSpec,
    complete: bool,
    retained_rows: &BTreeMap<u32, u32>,
    histogram: Option<&NativeHistogram>,
) -> NativeTileMode {
    camera_tile_mode(tile, complete, retained_rows, histogram)
}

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
    CodecHeaders,
    OverviewBegin,
    /// Planning continues on the next step. `cost` is the budget spent.
    Pending {
        cost: u64,
        manifest: Option<Action>,
    },
    /// The plan is installed and the query is `Running`.
    Planned {
        manifest: Option<Action>,
    },
    /// Planning failed; the caller moves the query to `QueryPhase::Failed`
    /// (see [`Engine::apply_step_failure`]).
    Failed(PlanError),
}

/// Fit the displayed scenes to a single allocation. Wire order is front to back.
fn paged_mosaic(
    ledger: &mut ResidencyLedger,
    meshes: &[(usize, rg_plan::SceneMesh)],
    qid: QueryId,
    scenes: &[MosaicScene],
    camera: rg_plan::PageCamera,
    layout: &rg_mosaic::MosaicLayout,
    limits: crate::page_residency::PagedLimits,
    skip_hidden: bool,
) -> Result<(Vec<u8>, Vec<(usize, bool, NativeTileSpec)>), PlanError> {
    let mut geometries = Vec::new();
    let mut records = Vec::new();
    let mut by_group = BTreeMap::new();
    let mut tiles = BTreeMap::<usize, Vec<PagedTile>>::new();
    for (&id, m) in layout.scene_ids.iter().zip(&layout.view.tiles) {
        tiles.entry(id).or_default().push(PagedTile {
            id: m.tile.tile_id,
            coord: m.tile.coord(),
            rect: m.tile.valid_rect,
            root: m.level == rg_plan::MeshLevel::Underlay,
        });
    }
    for (index, mesh) in meshes.iter().rev() {
        let index = *index;
        let inputs = &scenes[index].inputs;
        let group = ledger.evaluated_group(inputs, index);
        geometries.extend(mesh.levels.iter().map(|l| LevelGeometry {
            dims: l.dims,
            tile: l.tile,
        }));
        by_group.insert(group, index);
        records.push((index, group, mesh));
    }
    let log2 = limits.page_log2(&geometries);
    let side = crate::page_table::PageTableGeometry::for_levels(
        log2,
        limits.max_texture,
        geometries.len(),
    )
    .side();
    let wanted: Vec<_> = records
        .iter()
        .map(|(_, _, m)| rg_plan::wanted_pages(m, camera, 1 << log2, side, 0))
        .collect();
    let reaches: Vec<_> = records
        .iter()
        .map(|(_, _, m)| rg_plan::filter_reach(m, camera))
        .collect();
    let views: Vec<_> = records
        .iter()
        .zip(&wanted)
        .zip(&reaches)
        .map(|(((index, group, mesh), pages), reach)| {
            (
                *index,
                crate::page_residency::PagedView {
                    group: *group,
                    tiles: tiles.get(index).map_or(&[], Vec::as_slice),
                    mesh: (!pages.is_empty()).then_some(*mesh),
                    filter_reach: skip_hidden.then_some(reach),
                    footprint: Some(pages),
                },
            )
        })
        .collect();
    let plan = ledger
        .plan_paged_scenes(
            qid,
            limits,
            &geometries,
            &views,
            layout.view.row_streaming,
            true,
        )
        .map_err(|o| PlanError::ResidencyOverflow {
            needed: o.needed,
            cap: o.cap,
        })?;
    let extra = plan
        .extra
        .into_iter()
        .map(|t| {
            let group = ledger
                .pages()
                .strip_group(t.id)
                .expect("installed page tile");
            (
                by_group[&group],
                t.root,
                NativeTileSpec {
                    tile_id: t.id,
                    primary_ifd: t.coord.ifd,
                    tx: t.coord.tx,
                    ty: t.coord.ty,
                    valid_rect: t.rect,
                },
            )
        })
        .collect();
    Ok((plan.manifest, extra))
}

/// Native pixels of a single view whose analytics masks one step clips.
const MASK_STEP_PIXELS: u64 = 1 << 24;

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
    /// One planning step (see [`Self::plan_step`]). Publishing the query's
    /// [`Rendered`] and any staged [`CompositeInstall`] is deferred to the
    /// caller so manifests withheld for packed-source identity verification
    /// never mutate displayed state before verification passes.
    pub(crate) fn prepare_plan(&mut self, budget: u64) -> StepOutcome {
        let mut rollback = None;
        let outcome = self.plan_step(budget, &mut rollback);
        // Only an installed plan keeps the derived-layer reset it made.
        if !matches!(outcome, StepOutcome::Planned { .. })
            && let Some((derived, generation)) = rollback
        {
            self.residency.restore_derived(derived);
            if let Some(q) = self.query.as_mut() {
                q.residency_gen = generation;
            }
        }
        outcome
    }

    /// Commit a completed plan's staged [`CompositeInstall`] and [`Rendered`]
    /// view once its manifest is eligible for release (after any packed-source
    /// identity verification has passed).
    pub(crate) fn commit_planned(&mut self) {
        let staged = self.query.as_mut().and_then(|q| {
            q.pending_publish = false;
            q.composite_install.take()
        });
        if let Some(install) = staged {
            self.install_composite(install);
        }
        self.publish_rendered();
    }

    /// The active view query published: its layers and levels replace the
    /// previous view's together. A non-composite view also retires the
    /// previous composite's readout state; a composite installed its own
    /// ([`CompositeInstall`]) when its plan succeeded.
    pub(crate) fn publish_rendered(&mut self) {
        let Some(rendered) = self.query.as_mut().and_then(|q| {
            if q.overview.is_some() {
                return None;
            }
            let rendered = q.rendered.clone()?;
            q.published = true;
            Some(rendered)
        }) else {
            return;
        };
        if !matches!(rendered.program, QueryProgram::Composite { .. }) {
            self.install_composite_state(&CompositeInstall::default());
        }
        self.last_rendered = Some(rendered);
    }

    /// Install a successful composite plan's staged inspect/prefetch state.
    fn install_composite(&mut self, install: CompositeInstall) {
        self.install_composite_state(&install);
        self.prefetch.reset_scene_predictions();
        self.prefetch.native = install.combined.is_some();
        self.prefetch.combined_grid = install.combined.is_some();
        if let Some(combined) = &install.combined {
            self.prefetch.set_combined_bindings(combined);
        }
    }

    fn install_composite_state(&mut self, install: &CompositeInstall) {
        self.composite_viewport = install.viewport;
        self.composite_key_first = install.key_first.unwrap_or(false);
        self.composite_key_first_skipped.clear();
        self.readout_cache.trim(&mut self.arena, 0);
        self.readout_cache.enabled = install.readout_cache;
        self.composite_mask_only = install.mask_only;
    }

    /// Leaves the ledger state from before a derived-layer reset in `residency_rollback`.
    fn plan_step(
        &mut self,
        budget: u64,
        residency_rollback: &mut Option<(residency::DerivedRollback, ResidencyGeneration)>,
    ) -> StepOutcome {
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
            q.phase = QueryPhase::Planning(PlanStage::new(target));
        }
        let QueryPhase::Planning(stage) = &mut q.phase else {
            return IDLE;
        };
        #[cfg(not(feature = "pixel-grid"))]
        if self.ledger_residency
            && !self.residency.is_paged()
            && matches!(stage.target, Target::Camera { .. } | Target::Mosaic { .. })
        {
            return StepOutcome::Failed(PlanError::NativeRendererDisabled);
        }
        #[cfg(feature = "pixel-grid")]
        if self.ledger_residency
            && !self.residency.is_paged()
            && matches!(
                stage.target,
                Target::Camera { .. } | Target::Mosaic { .. } | Target::Pixel { .. }
            )
        {
            return StepOutcome::Failed(PlanError::NativeRendererDisabled);
        }
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        let mut analysis = None;
        let mut native_hist: Option<NativeHistogram> = None;
        let mut series_slots = Vec::new();
        let mut frontier: Option<MosaicFrontier> = None;
        let mut underlay_units = 0usize;
        let mut manifest = None;
        let mut step_cost = 0u64;
        let mut preloaded: Vec<std::ops::Range<usize>> = Vec::new();
        let mut acceleration = None;
        let adaptive = self.link.is_adaptive()
            && q.inputs
                .iter()
                .any(|i| self.network.origin(i.source).is_some());
        q.prioritize_levels = matches!(stage.target, Target::Camera { .. } | Target::Mosaic { .. })
            || adaptive && matches!(stage.target, Target::Native { .. });
        #[cfg(feature = "pixel-grid")]
        if matches!(stage.target, Target::Pixel { .. }) {
            q.prioritize_levels = true;
        }
        // Phase one stops after publishing geometry (`Ok(None)`).
        let mut composite_install: Option<CompositeInstall> = None;
        let plan_res: Result<Option<Plan>, PlanError> = match &mut stage.target {
            Target::Mosaic {
                analytics,
                camera,
                scenes,
                have,
                pixels,
                projection,
                admitted_from,
                strategy,
            } => {
                if matches!(strategy, MosaicStrategy::Overview { .. })
                    && !(self.ledger_residency && self.residency.is_paged())
                {
                    return StepOutcome::Failed(PlanError::NativeRendererDisabled);
                }
                let paged = cfg!(target_arch = "wasm32")
                    || (self.ledger_residency && self.residency.is_paged());
                let display = rg_plan::PageCamera {
                    camera: *camera,
                    nearest: !pixels.bilinear,
                    projection: *projection,
                };
                // Opaque occlusion is exact only when validity is the input's own.
                let identity = matches!(
                    q.program.programs(),
                    [p] if matches!(p.insns(), [rg_expr::Insn {
                        op: rg_expr::Op::Band { scale, add_offset, .. },
                        ..
                    }] if scale.get() == 1. && add_offset.get() == 0.)
                );
                // Budgeted steps: one scene fit, then (with analytics) a couple
                // of tiles of masks, then the overlap DAG. An unfinished step
                // parks the planner in `q.staged` and the poll yields.
                let ready: Result<Option<rg_mosaic::MosaicReady>, PlanError> = 'step: {
                    let mut planner = match stage.staged.take() {
                        Some(StagedView::Mosaic(planner)) => planner,
                        _ if paged => {
                            if let Some(c) = &q.overview {
                                rg_mosaic::MosaicPlanner::paged_batch(
                                    c.batch().to_vec(),
                                    *camera,
                                    false,
                                )
                            } else {
                                match rg_mosaic::MosaicPlanner::paged_indices(
                                    scenes,
                                    *camera,
                                    q.program.per_scene(),
                                ) {
                                    Ok(ids) => rg_mosaic::MosaicPlanner::paged_batch(
                                        ids, *camera, *analytics,
                                    )
                                    .with_min_scene(*admitted_from),
                                    Err(e) => break 'step Err(e),
                                }
                            }
                        }
                        _ => match rg_mosaic::MosaicPlanner::new(
                            scenes,
                            *camera,
                            self.native_gpu_bytes,
                            identity,
                            *analytics,
                            q.output.format == PixelFormat::R32ui && self.cfg.dynamic_coverage,
                            rg_core::CompositeKind::FirstValid,
                        )
                        .and_then(|planner| {
                            if !q.program.per_scene() {
                                return Ok(planner);
                            }
                            // The host reports textures, and their opacity, by binding. That
                            // does not tell apart scenes that evaluate one binding differently,
                            // so evaluate them again. Opacity counts for reported textures only.
                            let mut programs = BTreeMap::new();
                            for (id, scene) in scenes.iter().enumerate() {
                                let program = q.program.at(id);
                                if *programs.entry(&scene.inputs).or_insert(program) != program {
                                    have.remove(&scene.inputs);
                                }
                            }
                            planner.with_scene_programs(scenes)
                        }) {
                            Ok(planner) => planner.with_min_scene(*admitted_from),
                            Err(e) => break 'step Err(e),
                        },
                    };
                    let outcome = match if paged {
                        let sources = self.sources.indices();
                        planner.step_paged_cached(
                            sources,
                            scenes,
                            budget,
                            Some(&mut self.mask_cache),
                            |fit, inputs, _, masks| {
                                self.scene_fits
                                    .advance(fit, sources, inputs, display, masks, q.resample)
                            },
                        )
                    } else {
                        planner.step_cached(
                            self.sources.indices(),
                            scenes,
                            have,
                            pixels,
                            budget,
                            Some(&mut self.mask_cache),
                        )
                    } {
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
                        if let Some(rendered) = q.rendered.as_mut() {
                            rendered.levels.resize_with(scenes.len(), Vec::new);
                            let resolve = |i: usize| {
                                if rendered.groups[i].is_empty() {
                                    return;
                                }
                                rendered.levels[i] = series::at_render_level(
                                    self.sources.indices(),
                                    &scenes[i].inputs,
                                    layout.resolved.get(&i).copied(),
                                );
                            };
                            if let Some(c) = &q.overview {
                                c.batch().iter().copied().for_each(resolve);
                            } else {
                                (0..scenes.len()).for_each(resolve);
                            }
                        }
                        if paged {
                            let mut limits = self
                                .residency
                                .paged_limits(self.residency.cap_or(self.native_gpu_bytes));
                            if let Some(c) = &q.overview {
                                limits.ephemeral = true;
                                limits.cap =
                                    limits.cap.min(limits.fixed.saturating_add(c.scratch_cap()));
                            }
                            let geometry_confirmed = self.cfg.dynamic_coverage
                                && layout.kind == rg_core::CompositeKind::FirstValid
                                && planner
                                    .meshes()
                                    .iter()
                                    .flat_map(|(id, _)| &scenes[*id].inputs)
                                    .all(|b| self.sources.geometry_confirmed(b.source));
                            // The same shader signature serves the whole instanced scene pass.
                            // Per-scene nodata, physical windows and textures are rebound for each draw.
                            let views = if self.cfg.gpu_expr && !planner.meshes().is_empty() {
                                let lut_opaque = limits.lut_opaque;
                                let views: Option<Vec<_>> = planner
                                    .meshes()
                                    .iter()
                                    .rev()
                                    .map(|(id, mesh)| {
                                        let inputs = &scenes[*id].inputs;
                                        let expr = crate::gpu_layer::Expression::resolve(
                                            &self.sources,
                                            inputs,
                                            &q.program,
                                            *id,
                                            Some(mesh),
                                            display.nearest,
                                        )?;
                                        let group = self.residency.group(inputs);
                                        let tiles = layout
                                            .scene_ids
                                            .iter()
                                            .zip(&layout.view.tiles)
                                            .filter(|(i, _)| **i == *id)
                                            .map(|(_, m)| PagedTile {
                                                id: m.tile.tile_id,
                                                coord: m.tile.coord(),
                                                rect: m.tile.valid_rect,
                                                root: m.level == rg_plan::MeshLevel::Underlay,
                                            })
                                            .collect();
                                        let levels = mesh
                                            .levels
                                            .iter()
                                            .map(|l| LevelGeometry {
                                                dims: l.dims,
                                                tile: l.tile,
                                            })
                                            .collect();
                                        // Only display pages are pruned. HistogramOnly work
                                        // is scheduled separately from the full layout below.
                                        let can_occlude = crate::occlusion::decide_occlusion(
                                            crate::occlusion::OcclusionContext {
                                                first_valid: layout.kind
                                                    == rg_core::CompositeKind::FirstValid,
                                                dynamic_coverage: self.cfg.dynamic_coverage,
                                                lut_opaque: lut_opaque || expr.rgb(),
                                                nearest_sampling: expr.nearest_only()
                                                    || expr.opaque_by_domain(),
                                                geometry_confirmed,
                                                analytics_needs_tile: false,
                                                evidence: Some(
                                                    crate::occlusion::OpacityEvidence::RawBandEval,
                                                ),
                                            },
                                        )
                                        .should_prune();
                                        Some(crate::band_pool::BandScene {
                                            can_occlude,
                                            index: *id as u32,
                                            group,
                                            mesh: Some(mesh),
                                            expr,
                                            tiles,
                                            levels,
                                        })
                                    })
                                    .collect();
                                views.filter(|views| {
                                    views.iter().all(|v| {
                                        v.expr.inputs.iter().map(|b| b.dtype).eq(views[0]
                                            .expr
                                            .inputs
                                            .iter()
                                            .map(|b| b.dtype))
                                    }) && views
                                        .iter()
                                        .map(|v| v.group)
                                        .collect::<BTreeSet<_>>()
                                        .len()
                                        == views.len()
                                })
                            } else {
                                None
                            };
                            if *strategy == MosaicStrategy::Auto {
                                let wide = !*analytics
                                    && projection.is_none()
                                    && self.ledger_residency
                                    && self.residency.is_paged()
                                    && overview::exceeds_native_budget(
                                        planner.meshes(),
                                        views.as_deref(),
                                        limits,
                                        display,
                                        self.last_rendered.as_ref().is_some_and(|r| r.overview),
                                        self.native_gpu_bytes,
                                    );
                                *strategy = if wide {
                                    MosaicStrategy::Overview {
                                        // Fixed bytes can change at OverviewBegin. Let the live
                                        // device limit alone bound automatic singletons.
                                        scratch_cap: u64::MAX,
                                        max_batch_scenes: 16,
                                    }
                                } else {
                                    MosaicStrategy::Native
                                };
                                if let Some(Target::Mosaic {
                                    strategy: retry, ..
                                }) = &mut q.retry_target
                                {
                                    *retry = *strategy;
                                }
                                if wide {
                                    let fitted =
                                        planner.meshes().iter().map(|(id, _)| *id).collect();
                                    let cursor =
                                        overview::Cursor::new(&mut stage.target, false, Some(fitted))
                                            .expect("eligible mosaic");
                                    q.overview = Some(cursor);
                                    if let Some(rendered) = &mut q.rendered {
                                        rendered.overview = true;
                                    }
                                    self.residency.clear();
                                    // Generation change restarts the fit on the first range.
                                    return StepOutcome::OverviewBegin;
                                }
                            }
                            if let Some(views) = views {
                                let raw = match self.residency.plan_bands(
                                    q.id,
                                    views,
                                    true,
                                    limits,
                                    display,
                                    self.native_gpu_bytes,
                                    layout.view.row_streaming,
                                ) {
                                    Ok(raw) => raw,
                                    Err(e) => {
                                        break 'step Err(PlanError::ResidencyOverflow {
                                            needed: e.needed,
                                            cap: e.cap,
                                        });
                                    }
                                };
                                stage.mosaic_raw_work = Some(raw.work);
                                manifest = Some((0, Some(Action::GpuLayer(raw.manifest))));
                            }
                            if stage.mosaic_raw_work.is_none() {
                                limits.deferred_scenes = stage.deferred_scenes;
                                match paged_mosaic(
                                    &mut self.residency,
                                    planner.meshes(),
                                    q.id,
                                    scenes,
                                    display,
                                    layout,
                                    limits,
                                    self.cfg.dynamic_coverage
                                        && geometry_confirmed
                                        && layout.kind == rg_core::CompositeKind::FirstValid,
                                ) {
                                    Ok((bytes, extra)) => {
                                        manifest = Some((0, Some(Action::NativeView(bytes))));
                                        self.native_stats.mesh_verts = planner
                                            .meshes()
                                            .iter()
                                            .map(|(_, m)| m.vertices.len() as u64)
                                            .sum();
                                        self.native_stats.mesh_tris = planner
                                            .meshes()
                                            .iter()
                                            .map(|(_, m)| (m.indices.len() / 3) as u64)
                                            .sum();
                                        self.native_stats.tiles_visible += extra.len() as u64;
                                        stage.mosaic_extra = extra;
                                    }
                                    Err(e) => break 'step Err(e),
                                }
                            }
                        } else {
                            let geometry = layout
                                .scene_ids
                                .iter()
                                .copied()
                                .zip(layout.view.tiles.iter().cloned())
                                .collect();
                            manifest = Some((0, Some(Action::PlannedGeometry(geometry))));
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
                        // Until a possible overlap DAG is built, its
                        // screen-grid edges must be assumed.
                        let dag_possible = !paged
                            && q.output.format == PixelFormat::R32ui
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
                        stats.resident_hidden_tiles = if paged {
                            self.residency.pages().hidden_tiles()
                        } else {
                            layout.resident_skipped
                        } as u64;
                        stats.resident_tiles_skipped = stats.resident_hidden_tiles + exact as u64;
                        if self.ledger_residency {
                            stage.retained_rows = self.residency.resumed().collect();
                            if self.page_readback {
                                stage
                                    .retained_rows
                                    .extend(self.residency.pages().readable_tiles());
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
                    if let Some(masks) = &masks {
                        self.native_stats.exclude_occluded_calls += masks.len() as u64;
                        q.stats.analytics_scope = Some(AnalyticsScope::TopFootprint);
                    }
                    let settled: BTreeSet<_> = if paged {
                        self.residency.pages().settled_ids().collect()
                    } else {
                        BTreeSet::new()
                    };
                    let resident = |id: usize, t: &NativeTileSpec| {
                        if paged {
                            return settled.contains(&t.tile_id);
                        }
                        have.get(&scenes[id].inputs)
                            .is_some_and(|keys| keys.contains(&t.coord()))
                    };
                    let retained = &stage.retained_rows;
                    // Only scalar programs plan masks.
                    if let Some(mut masks) = masks {
                        // Clipping adds its checked projections to the view's count.
                        self.native_stats.proj_points = layout.view.proj_points;
                        let mut tiles: Vec<_> = layout.view.tiles.iter().map(|m| m.tile).collect();
                        tiles.extend(stage.mosaic_extra.iter().map(|e| e.2));
                        masks.resize_with(tiles.len(), || ClipMask::Empty);
                        let mut groups = layout.scene_ids.clone();
                        groups.extend(stage.mosaic_extra.iter().map(|e| e.0));
                        let mut layers = BTreeMap::new();
                        for (mask, &id) in masks.iter().zip(&layout.scene_ids) {
                            if !matches!(mask, ClipMask::Empty)
                                && !layers.contains_key(&id)
                                && let Some(program) = q.program.scalar(id)
                            {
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
                            groups,
                            layers,
                            &mut self.histogram_cache,
                            |id, t| {
                                stage.mosaic_raw_work.is_some()
                                    || NativeHistogram::canonical_bands(
                                        t,
                                        retained,
                                        self.cfg.streaming_band_rows,
                                        q.output.histogram.is_some(),
                                        || resident(id, t),
                                    )
                            },
                        );
                        if stage.mosaic_raw_work.is_none()
                            && self.ledger_residency
                            && self.page_readback
                        {
                            hist.queue_shadows(&tiles, |t| {
                                stage.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                            });
                        } else if !self.ledger_residency {
                            hist.queue_shadows(&tiles, |t| {
                                let id = layout.scene_ids[t.tile_id as usize];
                                stage.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                                    && have
                                        .get(&scenes[id].inputs)
                                        .is_some_and(|keys| keys.contains(&t.coord()))
                            });
                        }
                        native_hist = Some(hist);
                    }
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
                    let used_raw_work = stage.mosaic_raw_work.is_some();
                    let (mut plan, coarse_units) = if let Some(raw_work) =
                        stage.mosaic_raw_work.take()
                    {
                        let mut planner = rg_plan::NativeRowPlanner::new(
                            self.sources.indices(),
                            self.cfg.streaming_band_rows,
                            q.output.format,
                            self.arena.budget(),
                        );
                        for w in raw_work {
                            w.append(&mut planner, &scenes[w.scene].inputs)?;
                        }
                        if let Some(hist) = &native_hist {
                            for (m, &scene_id) in layout.view.tiles.iter().zip(&layout.scene_ids) {
                                let tile = m.tile;
                                if !matches!(hist.masks[tile.tile_id as usize], ClipMask::Empty) {
                                    let resident = self.residency.bands().resident_inputs(
                                        q.id,
                                        scene_id as u32,
                                        tile,
                                    );
                                    planner.push_scene_output(
                                        rg_core::SceneIndex(scene_id as u16),
                                        &scenes[scene_id].inputs,
                                        tile,
                                        NativeTileMode::HistogramOnly,
                                        rg_plan::NativeOutput::HistogramOnly,
                                        &resident,
                                    )?;
                                }
                            }
                        }
                        (planner.finish(), 0)
                    } else {
                        layout.schedule_with_extra(
                            &stage.mosaic_extra,
                            self.sources.indices(),
                            scenes,
                            self.arena.budget(),
                            self.cfg.streaming_band_rows,
                            q.output.format,
                            |id, t| {
                                camera_tile_mode(t, resident(id, t), retained, native_hist.as_ref())
                            },
                        )?
                    };
                    let mut confirmed = BTreeSet::new();
                    let confirmed_scene = |scene: &MosaicScene| {
                        scene
                            .inputs
                            .iter()
                            .all(|b| self.sources.geometry_confirmed(b.source))
                    };
                    let geometry_confirmed = match &q.overview {
                        Some(c) => c.batch().iter().all(|&id| confirmed_scene(&scenes[id])),
                        None => scenes.iter().all(confirmed_scene),
                    };
                    let witness =
                        crate::occlusion::decide_occlusion(crate::occlusion::OcclusionContext {
                            first_valid: layout.kind == rg_core::CompositeKind::FirstValid,
                            dynamic_coverage: self.cfg.dynamic_coverage,
                            lut_opaque: true,
                            nearest_sampling: true,
                            geometry_confirmed,
                            analytics_needs_tile: false,
                            evidence: (!used_raw_work
                                && self.cfg.predecode_occlusion
                                && q.output.format == PixelFormat::R32ui)
                                .then_some(crate::occlusion::OpacityEvidence::BlockStats),
                        })
                        .should_prune();
                    acceleration = Some(apply_stats(
                        &mut plan,
                        &q.program,
                        q.resample,
                        StatsInputs {
                            sources: &self.sources,
                            external_jpeg: self.external_jpeg,
                        },
                        witness.then_some(&mut confirmed),
                    ));
                    if paged && !confirmed.is_empty() {
                        let hidden = self.residency.pages().predecode_hidden(&confirmed);
                        // The cold admission barrier streams the underlay before
                        // fine donors can complete. Its actual rows are observable
                        // as COMMITs and parked pages in the next manifest.
                        let protected = if coarse_units < plan.units.len() {
                            coarse_units
                        } else {
                            0
                        };
                        for (i, unit) in plan.units.iter().enumerate().skip(protected) {
                            if let Some(tile) = unit.native_tile() {
                                let analytics_needs_tile = native_hist.as_ref().is_some_and(|h| {
                                    !matches!(h.masks[tile.tile_id as usize], ClipMask::Empty)
                                });
                                if crate::occlusion::decide_occlusion(
                                    crate::occlusion::OcclusionContext {
                                        first_valid: layout.kind
                                            == rg_core::CompositeKind::FirstValid,
                                        dynamic_coverage: self.cfg.dynamic_coverage,
                                        lut_opaque: true,
                                        nearest_sampling: true,
                                        geometry_confirmed,
                                        analytics_needs_tile,
                                        evidence: hidden.contains(&tile.tile_id).then_some(
                                            crate::occlusion::OpacityEvidence::BlockStats,
                                        ),
                                    },
                                )
                                .should_prune()
                                {
                                    if let Some(last) = preloaded.last_mut()
                                        && last.end == i
                                    {
                                        last.end = i + 1;
                                    } else {
                                        preloaded.push(i..i + 1);
                                    }
                                }
                            }
                        }
                    }
                    underlay_units = coarse_units;
                    // Strip validity is read from the R32UI nodata word.
                    let mut dynamic_floor = false;
                    if !paged && let Some(dag) = dag {
                        let masks = native_hist.as_ref().map(|h| &h.masks);
                        // Lookups refresh recency, from within an `Fn` callback.
                        let validity = RefCell::new(&mut self.validity);
                        let tiles = &layout.view.tiles;
                        let ids = &layout.scene_ids;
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
                                            q.program.scalar(ids[t])?,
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
                            rg_mosaic::Host {
                                coarse_preview: layout.coarse_preview,
                            },
                            coarse_units,
                        );
                        if let Some(mut u) = unprimed {
                            u.seed_all_valid(&confirmed);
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
                    q.stats.initial_hidden_units = preloaded.iter().map(|r| r.len() as u64).sum();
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
                let paged = cfg!(target_arch = "wasm32")
                    || (self.ledger_residency && self.residency.is_paged());
                let layer = paged.then(|| {
                    let primary = q.inputs.first().map(|i| i.source);
                    let cog = primary.and_then(|id| self.sources.indices().get(&id));
                    cog.map_or_else(Vec::new, |cog| {
                        cog.iter()
                            .map(|ifd| LevelGeometry {
                                dims: [ifd.width, ifd.height],
                                tile: [ifd.tile_width, ifd.tile_height],
                            })
                            .collect()
                    })
                });
                let page_budget = layer.as_ref().map_or(self.native_gpu_bytes, |layer| {
                    let rgba = q.output.format == PixelFormat::Rgba8;
                    // The pool bounds the view only when it is smaller than the layer.
                    self.residency
                        .paged_capacity(cap, layer, rgba)
                        .map_or(self.native_gpu_bytes, |pool| {
                            self.native_gpu_bytes.min(pool)
                        })
                });
                let mut raw_work = stage.mosaic_raw_work.take();
                let staged = match stage.staged.take() {
                    Some(StagedView::Camera(view)) => Ok(Some(view)),
                    _ => (|| {
                        if paged {
                            return stage.fit.step(
                                self.sources.indices(),
                                &q.inputs,
                                *camera,
                                *analytics,
                            );
                        }
                        let view = rg_plan::plan_native_view_with_residency(
                            self.sources.indices(),
                            &q.inputs,
                            *camera,
                            self.native_gpu_bytes,
                            have,
                        )?;
                        Ok(Some((view, None)))
                    })()
                    .and_then(|fitted| {
                        let Some((view, mesh)) = fitted else {
                            step_cost = rg_mosaic::FULL_STEP_COST;
                            return Ok(None);
                        };
                        self.native_stats.observe_camera_view(&view);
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
                            let bitmap = self.bitmap_upload
                                && self.external_jpeg
                                && !*analytics
                                && crate::remote::bitmap_layer(
                                    &q.program,
                                    &q.inputs,
                                    &self.sources,
                                    view.resolved_ifd,
                                );
                            if let Some(expr) = (self.cfg.gpu_expr && !bitmap)
                                .then(|| {
                                    crate::gpu_layer::Expression::resolve(
                                        &self.sources,
                                        &q.inputs,
                                        &q.program,
                                        0,
                                        mesh.as_ref(),
                                        display.nearest,
                                    )
                                })
                                .flatten()
                            {
                                let plan = self
                                    .residency
                                    .plan_bands(
                                        q.id,
                                        vec![crate::band_pool::BandScene {
                                            can_occlude: false,
                                            index: 0,
                                            group: crate::residency::GroupId::ZERO,
                                            expr,
                                            levels: layer.clone(),
                                            mesh: mesh.as_ref(),
                                            tiles,
                                        }],
                                        false,
                                        self.residency.paged_limits(cap),
                                        *display,
                                        self.native_gpu_bytes,
                                        view.row_streaming,
                                    )
                                    .map_err(overflow)?;
                                raw_work = Some(plan.work);
                                self.native_stats.observe_scene_mesh(mesh.as_ref());
                                Action::GpuLayer(plan.manifest)
                            } else {
                                if self.cfg.gpu_expr {
                                    #[cfg(feature = "stencils")]
                                    if let QueryProgram::Spatial(sp) = &q.program {
                                        self.residency.select_spatial_layer(
                                            &q.inputs,
                                            sp,
                                            q.output.format == PixelFormat::Rgba8,
                                        );
                                        q.residency_gen = self.residency.generation();
                                    } else {
                                        let stretch = match &q.program {
                                            QueryProgram::Rgb { stretch, .. } => Some(stretch),
                                            _ => None,
                                        };
                                        self.residency.select_layer(
                                            false,
                                            &q.inputs,
                                            q.program.programs(),
                                            stretch,
                                            q.output.format == PixelFormat::Rgba8,
                                        );
                                        q.residency_gen = self.residency.generation();
                                    }
                                    #[cfg(not(feature = "stencils"))]
                                    {
                                        let stretch = match &q.program {
                                            QueryProgram::Rgb { stretch, .. } => Some(stretch),
                                            _ => None,
                                        };
                                        self.residency.select_layer(
                                            false,
                                            &q.inputs,
                                            q.program.programs(),
                                            stretch,
                                            q.output.format == PixelFormat::Rgba8,
                                        );
                                        q.residency_gen = self.residency.generation();
                                    }
                                }
                                let group = self.residency.group(&q.inputs);
                                let plan = self
                                    .residency
                                    .plan_paged_view(
                                        q.id,
                                        cap,
                                        group,
                                        &tiles,
                                        mesh.as_ref(),
                                        Some((*display, page_budget)),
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
                                stage.paged = Some(PagedTiles {
                                    root_ifd: mesh
                                        .as_ref()
                                        .and_then(|m| m.levels.last())
                                        .map(|l| l.ifd)
                                        .filter(|&ifd| ifd != view.resolved_ifd),
                                    extra: extra.collect(),
                                    settled: self.residency.settled_tiles().collect(),
                                });
                                Action::NativeView(plan.manifest)
                            }
                        } else {
                            Action::PlannedGeometry(
                                view.tiles.iter().cloned().map(|m| (0, m)).collect(),
                            )
                        };
                        let levels = vec![series::at_render_level(
                            self.sources.indices(),
                            &q.inputs,
                            Some(view.resolved_ifd),
                        )];
                        if let Some(rendered) = q.rendered.as_mut() {
                            rendered.levels = levels;
                        }
                        manifest = Some((view.resolved_ifd, Some(blob)));
                        if self.ledger_residency {
                            stage.retained_rows = self.residency.resumed().collect();
                            if self.page_readback {
                                stage
                                    .retained_rows
                                    .extend(self.residency.pages().readable_tiles());
                            }
                        }
                        Ok(
                            {
                                #[cfg(feature = "stencils")]
                                let scalar_analytics = q.program.is_scalar_analytics();
                                #[cfg(not(feature = "stencils"))]
                                let scalar_analytics = q.program.scalar(0).is_some();
                                if raw_work.is_none() && *analytics && scalar_analytics {
                                    stage.staged = Some(StagedView::Camera(view));
                                    None
                                } else {
                                    Some(view)
                                }
                            },
                        )
                    }),
                };
                staged.and_then(|view| {
                    let Some(mut view) = view else {
                        return Ok(None);
                    };
                    let mut tiles = view.tiles.iter().map(|m| m.tile).collect::<Vec<_>>();
                    let resident: BTreeSet<_> = match &stage.paged {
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
                    #[cfg(feature = "stencils")]
                    let run_camera_analytics = *analytics && q.program.is_scalar_analytics();
                    #[cfg(not(feature = "stencils"))]
                    let run_camera_analytics = *analytics && q.program.scalar(0).is_some();
                    if run_camera_analytics {
                        // Underlay tiles get empty masks, so coarse units never count.
                        // An ordinary viewport takes one step. A larger one yields in between.
                        let mut area = 0;
                        let done = stage.masks.len();
                        let mut end = done;
                        while end < view.tiles.len() && area < MASK_STEP_PIXELS {
                            area += view.tiles[end].tile.valid_rect.area();
                            end += 1;
                        }
                        let (step, points) = rg_plan::clip_masks(
                            &view.tiles[done..end],
                            view.resolved_ifd,
                            *camera,
                            &self.sources.indices()[&q.inputs[0].source],
                        )?;
                        stage.masks.extend(step);
                        view.proj_points += points;
                        if end < view.tiles.len() {
                            stage.mosaic_raw_work = raw_work;
                            stage.staged = Some(StagedView::Camera(view));
                            step_cost = rg_mosaic::FULL_STEP_COST;
                            return Ok(None);
                        }
                        let mut masks = std::mem::take(&mut stage.masks);
                        // Neither do tiles outside the view.
                        masks.resize_with(tiles.len(), || ClipMask::Empty);
                        #[cfg(feature = "stencils")]
                        let layer = q.program.scalar(0).and_then(|program| {
                            masks
                                .iter()
                                .any(|m| !matches!(m, ClipMask::Empty))
                                .then(|| {
                                    self.histogram_cache.select(
                                        &q.inputs,
                                        program,
                                        q.output.histogram,
                                        self.cfg.streaming_band_rows,
                                    )
                                })
                        });
                        #[cfg(not(feature = "stencils"))]
                        let layer = {
                            let program = q.program.scalar(0).unwrap();
                            masks
                                .iter()
                                .any(|m| !matches!(m, ClipMask::Empty))
                                .then(|| {
                                    self.histogram_cache.select(
                                        &q.inputs,
                                        program,
                                        q.output.histogram,
                                        self.cfg.streaming_band_rows,
                                    )
                                })
                        };
                        let mut hist = NativeHistogram::grouped(
                            masks,
                            &tiles,
                            vec![0; tiles.len()],
                            layer.map(|id| (0, id)).into_iter().collect(),
                            &mut self.histogram_cache,
                            |_, t| {
                                raw_work.is_some()
                                    || NativeHistogram::canonical_bands(
                                        t,
                                        &stage.retained_rows,
                                        self.cfg.streaming_band_rows,
                                        q.output.histogram.is_some(),
                                        || resident.contains(&t.coord()),
                                    )
                            },
                        );
                        if raw_work.is_none() && self.ledger_residency && self.page_readback {
                            hist.queue_shadows(&tiles, |t| {
                                stage.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                            });
                        } else if !self.ledger_residency {
                            hist.queue_shadows(&tiles, |t| {
                                stage.retained_rows.get(&t.tile_id) == Some(&t.valid_rect.height())
                                    && resident.contains(&t.coord())
                            });
                        }
                        native_hist = Some(hist);
                    }
                    self.native_stats.proj_points = view.proj_points;
                    let retained = &stage.retained_rows;
                    self.native_stats.retained_rows = tiles
                        .iter()
                        .filter(|t| !resident.contains(&t.coord()))
                        .filter_map(|t| {
                            let h = t.valid_rect.height();
                            let rows = *retained.get(&t.tile_id)?;
                            (h > 1).then(|| u64::from(rows.min(h - 1)))
                        })
                        .sum();
                    // Histogram masks already use stable manifest tile ids. Reorder
                    // only the decode queue so the root paints before refinement.
                    let root_ifd = stage.paged.as_ref().and_then(|p| p.root_ifd);
                    if let Some(root) = root_ifd {
                        tiles.sort_by_key(|tile| tile.primary_ifd != root);
                    }
                    let plan = if let Some(work) = raw_work {
                        let mut planner = rg_plan::NativeRowPlanner::new(
                            self.sources.indices(),
                            self.cfg.streaming_band_rows,
                            q.output.format,
                            self.arena.budget(),
                        );
                        for w in work {
                            w.append(&mut planner, &q.inputs)?;
                        }
                        if let Some(hist) = &native_hist {
                            for tile in &tiles {
                                if !matches!(hist.masks[tile.tile_id as usize], ClipMask::Empty) {
                                    let resident =
                                        self.residency.bands().resident_inputs(q.id, 0, *tile);
                                    planner.push_output(
                                        &q.inputs,
                                        *tile,
                                        NativeTileMode::HistogramOnly,
                                        rg_plan::NativeOutput::HistogramOnly,
                                        &resident,
                                    )?;
                                }
                            }
                        }
                        planner.finish()
                    } else {
                        #[cfg(feature = "stencils")]
                        let spatial_plan = if let QueryProgram::Spatial(sp) = &q.program {
                            acceleration = Some((PruneReport::default(), None));
                            let mut planner = rg_plan::NativeRowPlanner::new(
                                self.sources.indices(),
                                self.cfg.streaming_band_rows,
                                q.output.format,
                                self.arena.budget(),
                            );
                            for tile in &tiles {
                                let mode = camera_tile_mode(
                                    tile,
                                    resident.contains(&tile.coord()),
                                    retained,
                                    native_hist.as_ref(),
                                );
                                planner.push_stencil(&q.inputs, sp, *tile, mode)?;
                            }
                            Some(planner.finish())
                        } else {
                            None
                        };
                        #[cfg(not(feature = "stencils"))]
                        let spatial_plan: Option<Plan> = None;

                        if let Some(p) = spatial_plan {
                            p
                        } else {
                            Plan::build_selected_native_rows(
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
                            )?
                        }
                    };
                    underlay_units = plan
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
                })
            }
            #[cfg(feature = "pixel-grid")]
            Target::Pixel {
                camera,
                have,
                analytics,
            } => {
                let mut ctx = crate::pixel::PixelPlanCtx {
                    sources: self.sources.indices(),
                    residency: &mut self.residency,
                    native_stats: &mut self.native_stats,
                    histogram_cache: &mut self.histogram_cache,
                    native_gpu_bytes: self.native_gpu_bytes,
                    ledger_residency: self.ledger_residency,
                    page_readback: self.page_readback,
                    streaming_band_rows: self.cfg.streaming_band_rows,
                    arena_budget: self.arena.budget(),
                };
                crate::pixel::plan_pixel_target(
                    &mut ctx,
                    q.id,
                    &q.inputs,
                    &q.program,
                    &q.output,
                    q.rendered.as_mut().map(|r| &mut r.levels),
                    *camera,
                    have,
                    *analytics,
                    &mut stage.staged,
                    &mut stage.retained_rows,
                    &mut stage.paged,
                    &mut manifest,
                    &mut native_hist,
                    &mut underlay_units,
                )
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
                            .level(tile.primary_ifd)
                            .map(|ifd| u64::from(ifd.width) * u64::from(ifd.height));
                        (area, tile.primary_ifd)
                    });
                }
                self.native_stats.tiles_visible = tiles.len() as u64;
                #[cfg(feature = "stencils")]
                let plan = if let QueryProgram::Spatial(sp) = &q.program {
                    acceleration = Some((PruneReport::default(), None));
                    let have_set: BTreeSet<TileCoord> = have.iter().copied().collect();
                    let mut planner = rg_plan::NativeRowPlanner::new(
                        self.sources.indices(),
                        *band_rows,
                        q.output.format,
                        self.arena.budget(),
                    );
                    let mut res = Ok(());
                    for tile in tiles.iter() {
                        let mode = if have_set.contains(&tile.coord()) {
                            NativeTileMode::Skip
                        } else {
                            NativeTileMode::Display
                        };
                        if let Err(err) = planner.push_stencil(&q.inputs, sp, *tile, mode) {
                            res = Err(err);
                            break;
                        }
                    }
                    res.map(|()| planner.finish())
                } else {
                    Plan::build_native_rows(
                        self.sources.indices(),
                        &q.inputs,
                        tiles,
                        have,
                        *band_rows,
                        q.output.format,
                        self.arena.budget(),
                    )
                };
                #[cfg(not(feature = "stencils"))]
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
            Target::Composite {
                scenes,
                camera,
                force_viewport,
                analytics,
            } => (|| {
                let QueryProgram::Composite { op, .. } = &q.program else {
                    unreachable!()
                };
                q.stats.analytics_scope = analytics.then_some(AnalyticsScope::Composite);
                let stack: Vec<_> = scenes.iter().map(|s| s.inputs.clone()).collect();
                let primary = stack
                    .first()
                    .and_then(|s| s.first())
                    .ok_or(PlanError::NoInputs)?;
                let sources = self.sources.indices();
                let combined: Vec<_> = stack.iter().flatten().copied().collect();
                let native = if *force_viewport {
                    None
                } else {
                    // Select the common physical level against the whole stack. A
                    // registration mismatch uses the same viewport warp as a single image.
                    match stage.fit.step(sources, &combined, *camera, true) {
                        Ok(None) => {
                            step_cost = rg_mosaic::FULL_STEP_COST;
                            return Ok(None);
                        }
                        Ok(result) => result,
                        Err(PlanError::GridMismatch { .. }) => None,
                        Err(e) => return Err(e),
                    }
                };
                // Everything a successful composite plan publishes is staged
                // here and installed only after pending page collection and
                // `simulate_min` succeed (see `CompositeInstall`).
                let install = composite_install.insert(CompositeInstall {
                    combined: native.is_some().then(|| combined.clone()),
                    ..Default::default()
                });
                let grid = if let Some((mut view, mut mesh)) = native {
                    let cog = &sources[&primary.source];
                    self.native_stats.observe_camera_view(&view);
                    let mut tiles: Vec<_> = view.tiles.iter().map(|m| m.tile).collect();
                    let mut masks = if *analytics {
                        view.clip_masks(*camera, cog)?
                    } else {
                        Vec::new()
                    };
                    let display_op = match op.kind() {
                        rg_core::CompositeKind::Min => Some((1, 0.)),
                        rg_core::CompositeKind::Max => Some((2, 0.)),
                        rg_core::CompositeKind::Count => Some((4, 0.)),
                        rg_core::CompositeKind::Median => Some((6, 0.5)),
                        rg_core::CompositeKind::Percentile { q_bits } => {
                            Some((7, f32::from_bits(q_bits)))
                        }
                        _ => None,
                    };
                    let scene_programs = q
                        .rendered
                        .as_ref()
                        .map_or(&[][..], |r| r.scene_programs.as_slice());
                    if stack.len() <= self.stack_limit
                        && scene_programs.is_empty()
                        && (!*analytics || self.page_readback)
                        && let (Some((opcode, quantile)), Some(scene)) = (display_op, mesh.as_ref())
                    {
                        let common =
                            rg_plan::resolve_common_grid(sources, &combined, view.resolved_ifd)?;
                        let mut bindings = common.bindings.iter();
                        let levels: Vec<Vec<_>> = stack
                            .iter()
                            .map(|s| {
                                bindings
                                    .by_ref()
                                    .take(s.len())
                                    .map(|b| InputBinding::fixed(b.source, b.ifd, b.band))
                                    .collect()
                            })
                            .collect();
                        if let Some(blob) = self.residency.stack_manifest(
                            q.id,
                            &stack,
                            &levels,
                            scene,
                            &tiles,
                            &q.program.programs()[0],
                            self.residency.cap_or(self.native_gpu_bytes),
                            opcode,
                            quantile,
                        ) {
                            if *analytics {
                                let mut hist = NativeHistogram::new(
                                    masks,
                                    &tiles,
                                    &mut self.histogram_cache,
                                    None,
                                );
                                hist.queue_stack(&tiles, op.kind(), stack.len() as u16);
                                native_hist = Some(hist);
                            }
                            manifest = Some((view.resolved_ifd, Some(Action::NativeView(blob))));
                            q.residency_gen = self.residency.generation();
                            if let Some(rendered) = q.rendered.as_mut() {
                                rendered.levels = levels;
                            }
                            acceleration = Some((PruneReport::default(), None));
                            return Ok(Some(Plan::empty()));
                        }
                    }
                    if q.codec_headers.needed(sources, &stack, op.kind()) {
                        let shape = rg_plan::CompositeGrid::Native {
                            tiles: tiles.clone(),
                        };
                        if q.codec_headers.prepare(
                            sources,
                            &stack,
                            shape,
                            op.kind(),
                            &self.blocks,
                        )? {
                            return Ok(None);
                        }
                    }
                    let action = if cfg!(target_arch = "wasm32") || self.ledger_residency {
                        let saved_gen = q.residency_gen;
                        let rb = self.residency.begin_derived_reset(q.program.programs());
                        *residency_rollback = Some((rb, saved_gen));
                        q.residency_gen = self.residency.generation();
                        let levels: Vec<_> = cog
                            .iter()
                            .map(|ifd| LevelGeometry {
                                dims: [ifd.width, ifd.height],
                                tile: [ifd.tile_width, ifd.tile_height],
                            })
                            .collect();
                        let pages: Vec<_> = tiles
                            .iter()
                            .map(|t| PagedTile {
                                id: t.tile_id,
                                coord: t.coord(),
                                rect: t.valid_rect,
                                root: false,
                            })
                            .collect();
                        // Only the reduced level is ever streamed. Hide the others from
                        // the shader, which would otherwise look for absent coarser pages.
                        if let Some(m) = &mut mesh {
                            m.levels = vec![m.levels[usize::from(m.ref_level)]];
                            m.ref_level = 0;
                        }
                        let group = self.residency.group(&combined);
                        let mut pages = self
                            .residency
                            .plan_paged_view(
                                q.id,
                                self.residency.cap_or(self.native_gpu_bytes),
                                group,
                                &pages,
                                mesh.as_ref(),
                                None,
                                &levels,
                                view.row_streaming,
                            )
                            .map_err(|o| PlanError::ResidencyOverflow {
                                needed: o.needed,
                                cap: o.cap,
                            })?;
                        for t in pages.extra {
                            tiles.push(NativeTileSpec {
                                tile_id: t.id,
                                primary_ifd: t.coord.ifd,
                                tx: t.coord.tx,
                                ty: t.coord.ty,
                                valid_rect: t.rect,
                            });
                            if *analytics {
                                masks.push(ClipMask::Empty);
                            }
                        }
                        pages.manifest[8] |= manifest_v4::FLAG_COMPOSITE as u8;
                        Action::NativeView(pages.manifest)
                    } else {
                        Action::PlannedGeometry(view.tiles.into_iter().map(|m| (0, m)).collect())
                    };
                    manifest = Some((view.resolved_ifd, Some(action)));
                    if *analytics {
                        native_hist = Some(NativeHistogram::new(
                            masks,
                            &tiles,
                            &mut self.histogram_cache,
                            None,
                        ));
                    }
                    rg_plan::CompositeGrid::Native { tiles }
                } else {
                    let [left, bottom, right, top] = camera.bounds;
                    camera.intersects(camera.bounds)?;
                    rg_plan::CompositeGrid::Viewport(ReprojTarget {
                        dst_crs: CrsModel::WEB_MERCATOR,
                        dst_pixel_to_crs: rg_core::Affine2D {
                            a: (right - left) / f64::from(camera.width),
                            b: 0.,
                            c: left,
                            d: 0.,
                            e: (bottom - top) / f64::from(camera.height),
                            f: top,
                        },
                        width: camera.width,
                        height: camera.height,
                        patch_size: 64,
                        resample_halo: 0,
                    })
                };
                let (scene_programs, scene_keys) =
                    q.rendered.as_ref().map_or((&[][..], &[][..]), |r| {
                        (r.scene_programs.as_slice(), r.scene_keys.as_slice())
                    });
                let identity = |p: &Program| matches!(p.insns(),[rg_expr::Insn{op:rg_expr::Op::Band{input_idx:0,scale,add_offset,..},..}] if scale.get()==1. && add_offset.get()==0.);
                let mask_only =
                    q.program.scalar(0).is_some_and(identity) && scene_programs.iter().all(identity);
                if q.codec_headers.needed(sources, &stack, op.kind())
                    && q.codec_headers.prepare(
                        sources,
                        &stack,
                        grid.clone(),
                        op.kind(),
                        &self.blocks,
                    )?
                {
                    return Ok(None);
                }
                let is_viewport = matches!(&grid, rg_plan::CompositeGrid::Viewport(_));
                let mut plan = Plan::build_composite_with_windows(
                    sources,
                    &stack,
                    grid,
                    op.kind(),
                    self.arena.budget().saturating_sub(q.codec_headers.charged),
                    self.cfg.streaming_band_rows,
                    mask_only,
                    &q.codec_headers.windows,
                )?;
                install.viewport = is_viewport.then_some(*camera);
                if self.cfg.key_first
                    && !combined.iter().any(|b| {
                        self.zarr.discovering(b.source)
                            || self.sources.zarr(b.source).is_some()
                            || !self.sources.geometry_confirmed(b.source)
                    })
                    && let QueryProgram::Composite {
                        value,
                        op: CompositeOp::BestByKey { key_expr, .. },
                    } = &q.program
                {
                    install.key_first = Some(plan.enable_key_first_with_stats(
                        sources,
                        value,
                        key_expr,
                        scene_programs,
                        scene_keys,
                        &|source, ifd| self.sources.dense_level(source, ifd),
                        Some(&StatsInputs {
                            sources: &self.sources,
                            external_jpeg: self.external_jpeg,
                        }),
                        self.cfg.retain_warm,
                        self.arena.budget().saturating_sub(q.codec_headers.charged),
                    ));
                }
                composite::reuse_whole_blocks(
                    &mut plan,
                    &self.blocks,
                    self.arena.budget().saturating_sub(q.codec_headers.charged),
                );
                install.readout_cache = self.cfg.retain_warm
                    && plan
                        .blocks
                        .values()
                        .any(|b| matches!(b.storage, rg_plan::BlockStorage::RowRing { .. }));
                install.mask_only = mask_only && op.kind().mask_only();
                if *analytics && native_hist.is_none() {
                    let tiles: Vec<_> = plan
                        .accumulators
                        .iter()
                        .map(|a| composite::patch_tile(a.id, a.rect))
                        .collect();
                    native_hist = Some(NativeHistogram::new(
                        tiles.iter().map(|_| ClipMask::Full).collect(),
                        &tiles,
                        &mut self.histogram_cache,
                        None,
                    ));
                }
                acceleration = Some((PruneReport::default(), None));
                Ok(Some(plan))
            })(),
            Target::PointSeries {
                scenes,
                x,
                y,
                level,
            } => {
                let groups: Vec<_> = scenes.iter().map(|s| s.inputs.clone()).collect();
                // The raw readout requires the primary block even for a statically constant expression.
                acceleration = Some((Default::default(), None));
                Plan::build_point_series_with_budget(
                    self.sources.indices(),
                    &groups,
                    *x,
                    *y,
                    *level,
                    self.arena.budget(),
                )
                .map(|(p, slots)| {
                    q.stats.series = Some(
                        p.units
                            .iter()
                            .map(|u| SeriesSample::empty(u.scene, SeriesStatus::NotResident))
                            .collect(),
                    );
                    series_slots = slots;
                    Some(p)
                })
            }
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            Target::Analysis(request) => request
                .plan(
                    &self.sources,
                    &q.inputs,
                    self.cfg.streaming_band_rows,
                    self.arena.budget(),
                )
                .map(|(plan, port, bytes)| {
                    analysis = Some((port, bytes));
                    Some(plan)
                }),
            Target::Probe => Ok(Some(Plan::empty())),
            Target::Window {
                window,
                reproj: None,
            } => {
                let inputs = query::window_inputs(&self.sources, &q.inputs);
                inputs
                    .and_then(|inputs| {
                        #[cfg(feature = "stencils")]
                        if let QueryProgram::Spatial(sp) = &q.program {
                            acceleration = Some((PruneReport::default(), None));
                            return Plan::build_stencil_rows(
                                self.sources.indices(),
                                &inputs,
                                sp,
                                *window,
                                self.cfg.streaming_band_rows,
                                q.output.format,
                                self.arena.budget(),
                            );
                        }
                        Plan::build_with_format(
                            self.sources.indices(),
                            &inputs,
                            *window,
                            self.cfg.streaming_band_rows,
                            q.output.format,
                            self.arena.budget(),
                        )
                    })
                    .map(Some)
            }
        };
        let plan_res = plan_res.and_then(|plan| {
            plan.map(|mut plan| {
                // Includes auto-selected overviews, companion masks and secondary
                // scenes. Check before pruning, simulation and admitting reads.
                for (key, block) in &plan.blocks {
                    rg_plan::validate_scalar_type(key.source, key.ifd, block.spec.sample_type)?;
                }
                let (report, stretch) = acceleration.unwrap_or_else(|| {
                    apply_stats(
                        &mut plan,
                        &q.program,
                        q.resample,
                        StatsInputs {
                            sources: &self.sources,
                            external_jpeg: self.external_jpeg,
                        },
                        None,
                    )
                });
                if q.inputs
                    .iter()
                    .any(|b| !matches!(self.sources.index(b.source), Some(SourceIndex::Tiff(_))))
                {
                    for (key, block) in &plan.blocks {
                        if let rg_format::BlockAddress::Pending { page } = block.address() {
                            q.directory
                                .pages
                                .entry((key.source, page))
                                .or_default()
                                .push(*key);
                        }
                    }
                }
                let budget = self.arena.budget();
                #[cfg(any(feature = "zonal-stats", feature = "contours"))]
                let budget = budget - analysis.as_ref().map_or(0, |(_, bytes)| *bytes);
                let mut sim = plan.simulate_min(budget)?;
                sim.pruned = report;
                Ok((plan, sim, stretch))
            })
            .transpose()
        });
        let (plan, sim, stretch) = match plan_res {
            Ok(Some(planned)) => planned,
            Ok(None) if !q.codec_headers.queue.is_empty() => {
                return StepOutcome::CodecHeaders;
            }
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
            Err(e) => {
                return StepOutcome::Failed(e);
            }
        };
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        let stretch = stretch.filter(|_| analysis.is_none());
        if let Some(stretch) = stretch {
            let action = Action::ProvisionalStretch {
                query: q.id,
                p02: stretch.p02,
                p98: stretch.p98,
                approx: stretch.approx,
            };
            if q.inputs
                .iter()
                .any(|i| self.sources.needs_identity(i.source))
            {
                stage.pack_actions.push_back(action);
            } else {
                self.pending_actions.push_back(action);
            }
        }
        self.native_stats.units_pruned =
            u64::from(sim.pruned.units_const) + u64::from(sim.pruned.units_nodata);
        self.native_stats.bytes_pruned = sim.pruned.bytes_dropped;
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
        q.stats.total_planned_block_bytes += sim.total_compressed_bytes;
        q.stats.min_sim = Some(sim);
        let resolved_levels = match &plan.kind {
            PlanKind::Reprojected(meta) => Some(vec![
                q.inputs
                    .iter()
                    .zip(&meta.resolved_ifds)
                    .map(|(b, &ifd)| InputBinding::fixed(b.source, ifd, b.band))
                    .collect(),
            ]),
            PlanKind::Composite { resolved, .. } => Some(
                resolved
                    .iter()
                    .map(|s| {
                        s.iter()
                            .map(|b| InputBinding::fixed(b.source, b.ifd, b.band))
                            .collect()
                    })
                    .collect(),
            ),
            PlanKind::Rows | PlanKind::Native => None,
        };
        if let (Some(levels), Some(rendered)) = (resolved_levels, q.rendered.as_mut()) {
            rendered.levels = levels;
        }
        // The composite plan fully succeeded: its staged state installs when
        // this step publishes (`prepare_plan`).
        q.composite_install = composite_install;
        let reprojected_ifd = match &plan.kind {
            PlanKind::Reprojected(meta) => meta.resolved_ifds.first().copied(),
            PlanKind::Composite { resolved, .. } => {
                resolved.first().and_then(|s| s.first()).map(|b| b.ifd)
            }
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
                if matches!(pb.address(), rg_format::BlockAddress::Range { .. }) {
                    q.physical_offsets
                        .insert((key.source, pb.object, pb.offset));
                }
            }
        }
        // Planning-only inputs (`have`, camera) and attempt scratch die with
        // the stage; mosaic scenes and deferred pack actions move into RunState.
        let ordered = matches!(stage.target, Target::Camera { .. } | Target::Mosaic { .. });
        #[cfg(feature = "pixel-grid")]
        let ordered = ordered || matches!(stage.target, Target::Pixel { .. });
        let QueryPhase::Planning(PlanStage {
            target,
            pack_actions,
            ..
        }) = std::mem::replace(&mut q.phase, QueryPhase::Discovering(Target::Probe))
        else {
            unreachable!()
        };
        let scenes = match target {
            Target::Mosaic { scenes, .. } => scenes,
            _ => Default::default(),
        };
        let analytics = native_hist.map_or(Analytics::None, Analytics::Native);
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        let (analytics, analysis_bytes) = match analysis {
            Some((port, bytes)) => (Analytics::Analysis(port), bytes),
            None => (analytics, 0),
        };
        self.native_stats.frontier_installed = frontier.is_some();
        let mut run = RunState::new(
            plan,
            analytics,
            frontier,
            scenes,
            Admission::from_underlay(underlay_units),
            ordered,
        );
        run.series_slots = series_slots;
        run.pack_actions = pack_actions;
        if let Some(install) = &q.composite_install {
            run.mask_only = install.mask_only;
            run.key_first = install.key_first == Some(true);
        }
        if !self.blocks.is_empty() {
            // An in-flight block adopted from an earlier query keeps decoding up to
            // max(existing, new) rows. One that already stopped short is replaced at
            // admission.
            for (key, pb) in &run.plan.blocks {
                if let Some(cb) = self.blocks.get_mut(key)
                    && let BlockState::Remote {
                        worker,
                        stop_row,
                        dest,
                        ..
                    } = &mut cb.state
                {
                    let wanted = if self.cfg.early_stop {
                        pb.needed_rows
                    } else {
                        dest.height
                    };
                    if wanted > *stop_row {
                        *stop_row = wanted;
                        self.pending_actions.push_back(Action::ExtendDecode {
                            worker: *worker,
                            epoch: self.epoch,
                            key: *key,
                            generation: cb.generation,
                            stop_row: wanted,
                        });
                    }
                }
                if let Some(BlockState::Decoding { decoder, .. }) =
                    self.blocks.get_mut(key).map(|cb| &mut cb.state)
                    && !decoder.extend_stop_row(
                        (self.cfg.early_stop && pb.spec.caps().early_stop)
                            .then_some(pb.needed_rows),
                    )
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
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        if analysis_bytes > 0 {
            if !self.evict_for(analysis_bytes, 0, &BTreeSet::new()) {
                return StepOutcome::Failed(PlanError::BudgetInfeasible {
                    needed: analysis_bytes,
                    budget: self.arena.free(),
                });
            }
            self.arena.charge(analysis_bytes);
            self.query.as_mut().unwrap().analysis_bytes = analysis_bytes;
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
