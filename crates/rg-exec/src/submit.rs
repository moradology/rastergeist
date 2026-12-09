//! Query submission, host residency reports and query start.
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::{
    ActiveQuery, BlockState, Engine, ExecError, FetchKind, NativeQuerySpec, NativeRgbQuerySpec,
    NativeStats, OutputSpec, QueryProgram, QuerySpec, QueryStats, SceneSlots, StagedView, Target,
};
use rg_core::{PixelFormat, QueryId, Rect};
use rg_expr::Program;
use rg_geo::{Camera3857, MosaicResidency, MosaicScene, ReprojTarget};
use rg_kernel::{ResampleMode, RgbStretch};
use rg_plan::InputBinding;

impl Engine {
    /// Submit a query, superseding prior output and reusing its in-flight physical blocks.
    pub fn submit(&mut self, mut spec: QuerySpec) -> QueryId {
        if spec.output.ramp.as_ref().is_some_and(|r| r.discrete) {
            spec.resample = ResampleMode::Nearest;
            if let Some(reproj) = spec.reproj.as_mut() {
                reproj.resample_halo = 0;
            }
        }
        self.start_query(
            spec.inputs,
            QueryProgram::Scalar(spec.program),
            spec.output,
            spec.resample,
            Target::Window {
                window: spec.window,
                reproj: spec.reproj,
            },
        )
    }

    /// Submit a 3-channel True-Color RGB query (`PixelFormat::Rgba8`), aligned or reprojected.
    pub fn submit_rgb(
        &mut self,
        inputs: Vec<InputBinding>,
        window: Rect,
        reproj: Option<ReprojTarget>,
        resample: ResampleMode,
        programs: [Program; 3],
        stretch: RgbStretch,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Rgb { programs, stretch },
            OutputSpec {
                format: PixelFormat::Rgba8,
                ramp: None,
                histogram: None,
            },
            resample,
            Target::Window { window, reproj },
        )
    }

    pub fn submit_native(&mut self, spec: NativeQuerySpec) -> QueryId {
        self.start_query(
            spec.inputs,
            QueryProgram::Scalar(spec.program),
            OutputSpec {
                format: spec.output_format,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Native {
                tiles: spec.tiles,
                have: spec.have,
                band_rows: spec.band_rows,
            },
        )
    }

    pub fn submit_native_rgb(&mut self, spec: NativeRgbQuerySpec) -> QueryId {
        self.start_query(
            spec.inputs,
            QueryProgram::Rgb {
                programs: spec.programs,
                stretch: spec.stretch,
            },
            OutputSpec {
                format: PixelFormat::Rgba8,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Native {
                tiles: spec.tiles,
                have: spec.have,
                band_rows: spec.band_rows,
            },
        )
    }

    pub fn submit_native_camera(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: Camera3857,
        program: Program,
        have: Vec<(u16, u32, u32)>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Scalar(program),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Camera {
                camera,
                have,
                analytics: false,
            },
        )
    }

    /// Optionally count expression results at visible native pixel centers of the resolved IFD.
    /// Resident tiles contribute analytics without emitting display strips.
    pub fn submit_native_camera_with_histogram(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: Camera3857,
        program: Program,
        have: Vec<(u16, u32, u32)>,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        if histogram.is_some() {
            self.submit_native_camera_with_sketch(inputs, camera, program, have, histogram)
        } else {
            self.submit_native_camera(inputs, camera, program, have)
        }
    }

    /// Enable the viewport sketch independently of optional exact fixed bins.
    pub fn submit_native_camera_with_sketch(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: Camera3857,
        program: Program,
        have: Vec<(u16, u32, u32)>,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Scalar(program),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram,
            },
            ResampleMode::Nearest,
            Target::Camera {
                camera,
                have,
                analytics: true,
            },
        )
    }

    /// Native mosaic over painter-ordered scenes (bottom to top). Each scene binds
    /// the expression's input slots independently; tiles of all scenes share one
    /// GPU budget, arena and fair HTTP schedule. Resident keys are per binding group.
    pub fn submit_native_mosaic(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        program: Program,
        have: MosaicResidency,
    ) -> QueryId {
        self.submit_native_mosaic_with_sketch(scenes, camera, program, have, false, None)
    }

    /// Mosaic analytics count each visible fine pixel center once, for the
    /// topmost scene whose raster footprint contains it (see
    /// [`rg_geo::MosaicLayout::clip_masks`]), reduced in painter order.
    pub fn submit_native_mosaic_with_sketch(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        program: Program,
        have: MosaicResidency,
        analytics: bool,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        self.submit_native_mosaic_with_pixels(
            scenes,
            camera,
            program,
            have,
            rg_geo::ResidentPixels::default(),
            analytics,
            histogram,
        )
    }

    /// Submit a mosaic with per-texture opacity certificates from the renderer.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_native_mosaic_with_pixels(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        program: Program,
        have: MosaicResidency,
        pixels: rg_geo::ResidentPixels,
        analytics: bool,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        let mut inputs: Vec<InputBinding> = Vec::new();
        for input in scenes
            .iter()
            .filter(|s| s.intersects(camera).unwrap_or(true))
            .flat_map(|s| s.inputs.iter().copied())
        {
            if !inputs.contains(&input) {
                inputs.push(input);
            }
        }
        self.start_query(
            inputs,
            QueryProgram::Scalar(program),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram: histogram.filter(|_| analytics),
            },
            ResampleMode::Nearest,
            Target::Mosaic {
                analytics,
                camera,
                scenes,
                have,
                pixels,
            },
        )
    }

    /// Submit a 3-channel True-Color RGB camera query emitting `PixelFormat::Rgba8` native strips.
    pub fn submit_native_camera_rgb(
        &mut self,
        inputs: Vec<InputBinding>,
        camera: Camera3857,
        programs: [Program; 3],
        stretch: RgbStretch,
        have: Vec<(u16, u32, u32)>,
    ) -> QueryId {
        self.start_query(
            inputs,
            QueryProgram::Rgb { programs, stretch },
            OutputSpec {
                format: PixelFormat::Rgba8,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::Camera {
                camera,
                have,
                analytics: false,
            },
        )
    }

    /// Fully evaluated tiles whose physical inputs have finished, even if the camera
    /// query is cancelled before other tiles finish. Only completed blocks can be evicted.
    pub fn completed_native_tiles(&self) -> impl Iterator<Item = u32> + '_ {
        self.query
            .iter()
            .filter(|q| q.failed.is_none())
            .flat_map(|q| {
                q.plan.iter().flat_map(|plan| &plan.units).filter_map(|u| {
                    let t = u.native_tile?;
                    (!u.histogram_only
                        && u.output_rect.y1 == t.valid_rect.height()
                        && q.completed_units.contains(&u.id)
                        // GPU residency needs the physically complete block. A block
                        // settled at a shorter row horizon never qualifies, whatever
                        // the plan says.
                        && u.deps.iter().all(|d| {
                            self.blocks.get(&d.block).is_none_or(|b| {
                                matches!(b.state, BlockState::Complete { rows, spec, .. }
                                    if Some(rows) == spec.total_rows())
                            })
                        }))
                    .then_some(t.tile_id)
                })
            })
    }

    /// Register an uploaded prefix in the new manifest before the next budgeted poll.
    /// For a complete resident tile the host also promises to supply its displayed
    /// R32UI values on request for viewport analytics.
    pub fn resume_native_rows(&mut self, query: QueryId, tile: u32, rows: u32) -> bool {
        let Some(q) = self.query.as_mut() else {
            return false;
        };
        if q.id != query
            || q.plan.is_some()
            || rows == 0
            || u64::from(tile) >= self.native_stats.tiles_visible
        {
            return false;
        }
        q.retained_rows.insert(tile, rows);
        true
    }

    /// The host dropped these tiles of the active query's mosaic manifest (a
    /// coarse tile over its texture size or GPU budget): they are never drawn,
    /// so never coverage witnesses. Hosts report drops when they receive the
    /// manifest, before polling again; the manifest is published before its
    /// overlap DAG, so no witness has counted yet. A report before the DAG is
    /// built is recorded for the frontier; a later one revokes the tiles'
    /// evidence at once and releases the tiles waiting on them, so their units
    /// are admitted (and fetched) on the next poll. Repeated IDs are ignored.
    /// Any accepted call, even with no IDs, acknowledges the drop protocol:
    /// only then, if it came before the DAG was built, may coarse tiles
    /// witness other coarse tiles. Returns `false` (recording nothing) for another query, a query without
    /// a published mosaic manifest, or an ID outside it.
    pub fn drop_mosaic_tiles(&mut self, query: QueryId, tiles: &[u32]) -> bool {
        let Some(q) = self.query.as_mut() else {
            return false;
        };
        let published = matches!(q.target, Target::Mosaic { .. })
            && (q.plan.is_some()
                || q.pending_view.is_some()
                || matches!(
                    q.staged,
                    Some(
                        StagedView::MosaicLayout(_)
                            | StagedView::MosaicMasks(_)
                            | StagedView::MosaicOverlap { .. }
                    )
                ));
        if q.id != query
            || !published
            || tiles
                .iter()
                .any(|&t| u64::from(t) >= self.native_stats.tiles_visible)
        {
            return false;
        }
        q.coarse_drop_ack = true;
        let skipped = match (&mut q.frontier, &q.plan) {
            // The frontier ignores repeated IDs itself.
            (Some(f), Some(plan)) => f.drop_tiles(tiles, plan),
            _ => {
                q.dropped_tiles.extend_from_slice(tiles);
                q.dropped_tiles.sort_unstable();
                q.dropped_tiles.dedup();
                Vec::new()
            }
        };
        if !skipped.is_empty() {
            self.skip_units(skipped);
        }
        true
    }

    /// Next resident R32UI strip needed for viewport analytics, if any.
    pub fn resident_analytics_request(&self) -> Option<[u32; 4]> {
        self.query
            .as_ref()?
            .native_hist
            .as_ref()?
            .shadow_request(self.cfg.streaming_band_rows.max(1))
    }

    pub fn supply_resident_analytics(
        &mut self,
        query: QueryId,
        tile: u32,
        y: u32,
        words: &[u32],
    ) -> bool {
        let Some(q) = self.query.as_mut() else {
            return false;
        };
        q.id == query
            && q.native_hist.as_mut().is_some_and(|hist| {
                hist.supply_shadow(
                    self.cfg.streaming_band_rows.max(1),
                    q.output.histogram,
                    tile,
                    y,
                    words,
                )
            })
    }

    pub(super) fn start_query(
        &mut self,
        inputs: Vec<InputBinding>,
        program: QueryProgram,
        output: OutputSpec,
        resample: ResampleMode,
        target: Target,
    ) -> QueryId {
        self.detach_query();

        let id = QueryId(self.next_query_id);
        self.next_query_id += 1;

        // A complete residency hit needs neither TIFF metadata nor physical block bytes.
        let needs_sources = match &target {
            Target::Window { .. }
            | Target::Camera { .. }
            | Target::Mosaic { .. }
            | Target::Probe => true,
            Target::Native { tiles, have, .. } => {
                let resident: BTreeSet<_> = have.iter().copied().collect();
                tiles
                    .iter()
                    .any(|t| !resident.contains(&(t.primary_ifd, t.tx, t.ty)))
            }
        };
        if needs_sources {
            for inp in &inputs {
                if !self.sources.contains_key(&inp.source) {
                    self.meta_parsers.entry(inp.source).or_default();
                    self.pending_meta_sources.insert(inp.source);
                }
            }
        }
        if !matches!(target, Target::Probe) {
            let groups = match &target {
                Target::Mosaic { scenes, .. } => scenes.iter().map(|s| s.inputs.clone()).collect(),
                _ => vec![inputs.clone()],
            };
            self.inspect_ctx = Some((groups, program.clone()));
        }
        let mut stats = QueryStats::default();
        stats.peak_arena_bytes = self.arena_used;

        self.native_stats = NativeStats::default();
        let invalid = match &target {
            Target::Mosaic { scenes, .. } => scenes.iter().any(|s| {
                s.inputs.is_empty() || s.inputs.len() > 256 || s.inputs.len() < program.max_inputs()
            }),
            _ => inputs.len() < program.max_inputs() || inputs.len() > 256,
        };
        let failed = if invalid {
            Some(ExecError::InvalidInputs)
        } else if output.format == PixelFormat::R16ui {
            Some(ExecError::UnsupportedFormat(output.format))
        } else {
            None
        };
        let mosaic_slots = match &target {
            Target::Mosaic { scenes, camera, .. } => Some(
                SceneSlots::new(
                    scenes
                        .iter()
                        .filter(|scene| scene.intersects(*camera).unwrap_or(true)),
                )
                .with_probe_shares(scenes, *camera),
            ),
            _ => None,
        };
        let input_slots = match &target {
            Target::Mosaic { scenes, .. } => {
                scenes.iter().map(|s| s.inputs.len()).max().unwrap_or(0)
            }
            _ => inputs.len(),
        };
        self.query = Some(ActiveQuery {
            id,
            input_slots,
            inputs,
            program,
            output,
            resample,
            target,
            mosaic_slots,
            frontier: None,
            dropped_tiles: Vec::new(),
            coarse_drop_ack: false,
            largest_admitted_output: 0,
            plan: None,
            reproj_meta: None,
            pending_view: None,
            staged: None,
            retained_rows: BTreeMap::new(),
            next_admit_idx: 0,
            resident_candidates: BTreeSet::new(),
            prioritize_levels: false,
            admitted_units: BTreeSet::new(),
            physical_offsets: BTreeSet::new(),
            underlay_units: 0,
            awaiting_first_headers: None,
            completed_units: BTreeSet::new(),
            ready_queue: VecDeque::new(),
            native_hist: None,
            hist_partials: BTreeMap::new(),
            stats,
            failed,
            submitted_ms: self.clock_ms,
            coarse_units: 0,
            coarse_left: 0,
        });
        if self.fetches.values().any(FetchKind::is_background) {
            if self.pending_meta_sources.is_empty()
                && self.query.as_ref().is_some_and(|q| q.failed.is_none())
            {
                self.prepare_plan();
            }
            // A staged (geometry-only) query adopts in-flight ranges once its
            // plan exists, on the poll after its manifest.
            if self
                .query
                .as_ref()
                .is_none_or(|q| q.plan.is_some() || q.staged.is_none())
            {
                self.reconcile_ranges();
            }
        }
        id
    }
}
