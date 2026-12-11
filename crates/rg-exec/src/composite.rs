//! CPU reduction sink shared by derived native tiles and viewport patches.
mod readout;
use super::*;
pub(crate) use readout::ReadoutCache;
use rg_core::{CompositeKind, SceneIndex, Summary, r32ui};
use rg_kernel::composite::Reduction;
use rg_plan::{AccRead, FoldOrder, PlannedUnit};

#[derive(Clone, Debug)]
pub enum CompositeOp {
    FirstValid,
    Min,
    Max,
    Mean,
    Count,
    Median,
    Percentile(f32),
    BestByKey { key_expr: Program, maximize: bool },
}

impl CompositeOp {
    pub fn kind(&self) -> CompositeKind {
        match self {
            Self::FirstValid => CompositeKind::FirstValid,
            Self::Min => CompositeKind::Min,
            Self::Max => CompositeKind::Max,
            Self::Mean => CompositeKind::Mean,
            Self::Median => CompositeKind::Median,
            Self::Percentile(q) => CompositeKind::Percentile {
                q_bits: q.to_bits(),
            },
            Self::Count => CompositeKind::Count,
            Self::BestByKey { maximize, .. } => CompositeKind::BestByKey {
                maximize: *maximize,
            },
        }
    }
    pub fn prunable(&self) -> bool {
        self.kind().prunable()
    }
    pub(super) fn key(&self) -> Option<&Program> {
        if let Self::BestByKey { key_expr, .. } = self {
            Some(key_expr)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalyticsScope {
    TopFootprint,
    Composite,
}

/// Keep existing whole tiles when their combined liveness fits the new
/// composite. Otherwise admission replaces oversized warm entries with the
/// rings used in the budget proof.
pub(super) fn reuse_whole_blocks(plan: &mut Plan, blocks: &BlockStore, budget: usize) {
    let mut promoted = Vec::new();
    for (key, planned) in &mut plan.blocks {
        if matches!(planned.storage, rg_plan::BlockStorage::RowRing { .. })
            && blocks.get(key).is_some_and(|b| {
                b.state.row_window().is_none() && b.state.can_reach(planned.needed_rows)
            })
        {
            promoted.push((*key, planned.storage));
            planned.storage = rg_plan::BlockStorage::Whole;
        }
    }
    if !promoted.is_empty() && plan.simulate_min(budget).is_err() {
        for (key, storage) in promoted {
            plan.blocks.get_mut(&key).unwrap().storage = storage;
        }
    }
}

struct LiveAcc {
    state: Reduction,
    folded: u16,
    next: u16,
    pending: BTreeMap<SceneIndex, Vec<u32>>,
}

/// Opening and charging an accumulator is atomic with admission of its first read.
/// A later region cannot take memory needed by the current region's last scene.
#[derive(Default)]
pub struct AccPool {
    active: Option<(usize, LiveAcc)>,
    bytes: usize,
}

impl AccPool {
    pub(super) fn charged(&self) -> usize {
        self.bytes
    }
    pub(super) fn admission(&self, unit: &PlannedUnit, plan: &Plan) -> Option<usize> {
        let Some(id) = unit.kind.acc_id() else {
            return Some(0);
        };
        let spec = &plan.accumulators[id];
        let Some((live_id, acc)) = &self.active else {
            return Some(spec.bytes);
        };
        if *live_id != id {
            return None;
        }
        match (&unit.kind, spec.fold) {
            (UnitKind::Finalize { .. }, _) if acc.folded != spec.contributors => None,
            (UnitKind::Accumulate { .. }, FoldOrder::Canonical { window })
                if usize::from(unit.scene.0) >= usize::from(acc.next) + usize::from(window) =>
            {
                None
            }
            _ => Some(0),
        }
    }
    pub(super) fn open(
        &mut self,
        unit: &PlannedUnit,
        plan: &Plan,
        kind: CompositeKind,
        arena: &mut Arena,
    ) {
        let id = unit.kind.acc_id().unwrap();
        let spec = &plan.accumulators[id];
        arena.charge(spec.bytes);
        self.bytes = spec.bytes;
        self.active = Some((
            id,
            LiveAcc {
                state: Reduction::with_scenes(kind, spec.rect.area() as usize, spec.contributors)
                    .expect("validated composite"),
                folded: 0,
                next: 0,
                pending: BTreeMap::new(),
            },
        ));
    }
}

fn present(frame: &Frame, reg: usize, i: usize) -> bool {
    match frame.s[reg] {
        Summary::AllValid => true,
        Summary::Mixed => frame.m[reg].0[i] != 0,
        Summary::NoneValid => false,
    }
}

/// Gather nearest neighbours directly from the already admitted physical blocks.
/// The planner registers dependencies in (input, tile row, tile column) order,
/// leaving holes for sparse tiles. No source window or viewport-sized grid is copied.
fn warped_cells(
    blocks: &BlockStore,
    deps: &[rg_plan::BlockDep],
    meta: &rg_plan::ReprojPlanMeta,
    warps: &[rg_plan::UnitInputWarp],
    rect: Rect,
    stats: &mut NativeStats,
    mut visit: impl FnMut(Rect, &[RowView<'_>], &[u8]),
) {
    let capacity = rg_plan::composite_cell_pixels(rect);
    let mut u = vec![0.0; capacity];
    let mut v = vec![0.0; capacity];
    let mut footprint = vec![0; capacity];
    let mut values = vec![0.0; capacity * warps.len()];
    let mut masks = vec![0; capacity * warps.len()];
    for cell in rg_plan::composite_cells(rect) {
        let len = cell.area() as usize;
        footprint[..len].fill(0);
        for (slot, warp) in warps.iter().enumerate() {
            let start = slot * capacity;
            let valid = &mut masks[start..start + len];
            valid.fill(0);
            if warp.src_rect.is_empty() {
                continue;
            }
            let src = warp.src_rect;
            let (_, points) =
                meta.fill_patch(slot, cell, [src.x0, src.y0], &mut u[..len], &mut v[..len]);
            stats.warp_calls += 1;
            stats.warp_px += len as u64;
            stats.proj_points += points;
            let (tw, th) = meta.tile_shape(slot);
            let mut previous_origin = None;
            let mut tile = None;
            for i in 0..len {
                if !u[i].is_finite() || !v[i].is_finite() {
                    continue;
                }
                if slot == 0 {
                    footprint[i] = 1;
                }
                let x = src.x0 + u[i] as u32;
                let y = src.y0 + v[i] as u32;
                let origin = (warp.input_idx, y / th * th, x / tw * tw);
                if previous_origin != Some(origin) {
                    previous_origin = Some(origin);
                    tile = deps
                        .binary_search_by_key(&origin, |d| {
                            (d.input_idx, d.block_origin_y, d.block_origin_x)
                        })
                        .ok()
                        .map(|pos| {
                            let dep = &deps[pos];
                            let spec = BlockRows::spec(blocks, &dep.block);
                            let band = blocks.plane_rows(
                                &dep.block,
                                dep.row_start..dep.row_end,
                                dep.band_offset,
                                spec,
                            );
                            (dep, spec, band)
                        });
                }
                let Some((dep, spec, band)) = tile else {
                    continue;
                };
                let row = (y - dep.block_origin_y - dep.row_start) as usize;
                let sample = row * spec.width as usize + (x - dep.block_origin_x) as usize;
                let bps = spec.bytes_per_sample();
                let offset = band.byte_offset(sample, bps);
                let raw = decode_sample_f64(
                    &band.bytes[offset..offset + bps],
                    spec.sample_type,
                    spec.byte_order,
                );
                if !spec
                    .nodata
                    .is_some_and(|nd| raw == nd || (raw.is_nan() && nd.is_nan()))
                {
                    values[start + i] = raw as f32;
                    valid[i] = 0xff;
                }
            }
        }
        let mut views = Vec::with_capacity(warps.len());
        for (values, valid) in values
            .chunks_exact(capacity)
            .zip(masks.chunks_exact(capacity))
        {
            views.push(RowView::ResampledF32 {
                values: &values[..len],
                valid: &valid[..len],
            });
        }
        visit(cell, &views, &footprint[..len]);
    }
}

#[allow(clippy::too_many_arguments)]
fn contribute(
    blocks: &BlockStore,
    frame: &mut Frame,
    stats: &mut NativeStats,
    meta: &[rg_plan::ReprojPlanMeta],
    scene: SceneIndex,
    rect: Rect,
    deps: &[rg_plan::BlockDep],
    read: &AccRead,
    value: &Program,
    key: Option<&Program>,
    op: &CompositeOp,
    acc: &mut LiveAcc,
) {
    let w = rect.width() as usize;
    let delayed = matches!(op, CompositeOp::Mean) && scene.0 != acc.next;
    let mut buffer = delayed.then(|| vec![r32ui::NODATA; rect.area() as usize]);
    let mut evaluate =
        |chunk: Rect, views: &[RowView<'_>], offset: usize, coverage: Option<&[u8]>| {
            let len = chunk.area() as usize;
            let reg = frame.eval_chunk(value, views, offset, len);
            if frame.s[reg] == Summary::NoneValid {
                return;
            }
            let values = frame.f[reg];
            let valid = frame.m[reg];
            let summary = frame.s[reg];
            let k = key.map(|key| frame.eval_chunk(key, views, offset, len));
            for (i, (x, y)) in (chunk.y0..chunk.y1)
                .flat_map(|y| (chunk.x0..chunk.x1).map(move |x| (x, y)))
                .enumerate()
            {
                if coverage.is_some_and(|mask| mask[i] == 0)
                    || (summary == Summary::Mixed && valid.0[i] == 0)
                {
                    continue;
                }
                let key = match k {
                    Some(r) if present(frame, r, i) => frame.f[r].0[i],
                    Some(_) => continue,
                    None => 0.,
                };
                let pixel = (y - rect.y0) as usize * w + (x - rect.x0) as usize;
                if let Some(words) = &mut buffer {
                    words[pixel] = r32ui::encode(values.0[i]);
                } else {
                    acc.state.fold(pixel, scene, values.0[i], key);
                }
            }
        };
    match read {
        AccRead::Aligned { .. } => {
            let slots = usize::from(value.num_inputs())
                .max(key.map_or(0, |k| usize::from(k.num_inputs())))
                .max(
                    deps.iter()
                        .map(|d| usize::from(d.input_idx) + 1)
                        .max()
                        .unwrap_or(0),
                );
            let mut views = vec![RowView::Invalid; slots];
            for y in 0..rect.height() {
                for dep in deps {
                    let spec = BlockRows::spec(blocks, &dep.block);
                    let first = dep.row_start + y;
                    let mut band =
                        blocks.plane_rows(&dep.block, first..first + 1, dep.band_offset, spec);
                    band.bytes = &band.bytes[dep.tile_x_off as usize
                        * usize::from(band.stride)
                        * spec.bytes_per_sample()..];
                    views[dep.input_idx as usize] =
                        band.view(spec.sample_type, spec.byte_order, spec.nodata);
                }
                for x in (0..rect.width()).step_by(LANES) {
                    let end = x.saturating_add(LANES as u32).min(rect.width());
                    let chunk = Rect::new(rect.x0 + x, rect.y0 + y, rect.x0 + end, rect.y0 + y + 1);
                    evaluate(chunk, &views, x as usize, None);
                }
            }
        }
        AccRead::Warped(warps) => warped_cells(
            blocks,
            deps,
            &meta[usize::from(scene.0)],
            warps,
            rect,
            stats,
            |chunk, views, coverage| evaluate(chunk, views, 0, Some(coverage)),
        ),
    }
    stats.evaluated_lanes += rect.area();
    if let Some(words) = buffer {
        acc.pending.insert(scene, words);
        return;
    }
    acc.folded += 1;
    if matches!(op, CompositeOp::Mean) {
        acc.next += 1;
        while let Some(words) = acc.pending.remove(&SceneIndex(acc.next)) {
            for (i, word) in words.into_iter().enumerate() {
                if let Some(value) = r32ui::decode(word) {
                    acc.state.fold(i, SceneIndex(acc.next), value, 0.);
                }
            }
            acc.next += 1;
            acc.folded += 1;
        }
    }
}

enum DerivedOutput {
    Native(StripData),
    Viewport(Vec<u8>),
}
impl DerivedOutput {
    fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Native(strip) => strip.bytes_mut(),
            Self::Viewport(patch) => patch,
        }
    }
}
impl Engine {
    pub fn submit_composite(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        value: Program,
        op: CompositeOp,
        force_viewport: bool,
        analytics: bool,
        histogram: Option<(f32, f32, usize)>,
    ) -> QueryId {
        self.submit_composite_calibrated(
            scenes,
            camera,
            value,
            op,
            force_viewport,
            analytics,
            histogram,
            Vec::new(),
            Vec::new(),
        )
    }

    /// Submit the reduction and its calibrated value/key programs as one operation.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_composite_calibrated(
        &mut self,
        scenes: Vec<MosaicScene>,
        camera: Camera3857,
        value: Program,
        op: CompositeOp,
        force_viewport: bool,
        analytics: bool,
        histogram: Option<(f32, f32, usize)>,
        values: Vec<Program>,
        keys: Vec<Program>,
    ) -> QueryId {
        if op.prunable() && values.is_empty() && keys.is_empty() {
            return self.submit_native_mosaic_with_sketch(
                scenes,
                camera,
                value,
                Default::default(),
                analytics,
                histogram,
            );
        }
        // The painter reuses a single expression and GPU layer across all scenes.
        // With per-scene calibration, select the highest valid canonical index in
        // the CPU reduction sink (the constant-key equivalence in Lemma 1).
        let op = if op.prunable() {
            CompositeOp::BestByKey {
                key_expr: Program::compile(&Expr::constant(0.)).expect("constant key"),
                maximize: true,
            }
        } else {
            op
        };
        let inputs = scenes
            .iter()
            .flat_map(|s| s.inputs.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let program = QueryProgram::Composite { value, op };
        let target = Target::Composite {
            scenes,
            camera,
            force_viewport,
            analytics,
        };
        self.start_stack_query(
            inputs,
            program,
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram: histogram.filter(|_| analytics),
            },
            ResampleMode::Nearest,
            target,
            (values, keys),
        )
    }

    pub(super) fn execute_composite(
        &mut self,
        pos: usize,
        remaining: &mut u64,
        out_size: usize,
    ) -> Option<Action> {
        let q = self.query.as_mut()?;
        let QueryProgram::Composite { value, op } = &q.program else {
            unreachable!()
        };
        let run = q.phase.run_mut()?;
        let unit = &run.plan.units[pos];
        let id = unit.kind.acc_id()?;
        let spec = &run.plan.accumulators[id];
        let PlanKind::Composite { warps, .. } = &run.plan.kind else {
            unreachable!()
        };
        let (_, acc) = q.accumulators.active.as_mut()?;
        let mut fold = |scene: SceneIndex, read, deps: &[rg_plan::BlockDep]| {
            contribute(
                &self.blocks,
                &mut self.frame,
                &mut self.native_stats,
                warps,
                scene,
                unit.output_rect,
                deps,
                read,
                self.scene_programs
                    .get(usize::from(scene.0))
                    .unwrap_or(value),
                self.scene_keys.get(usize::from(scene.0)).or(op.key()),
                op,
                acc,
            )
        };
        match &unit.kind {
            UnitKind::Accumulate { read, .. } => fold(unit.scene, read, &unit.deps),
            UnitKind::Fused { reads, .. } => {
                for (t, read, range) in reads {
                    fold(*t, read, &unit.deps[range.clone()]);
                }
            }
            UnitKind::Finalize { .. } => {}
            _ => unreachable!(),
        }
        let rect = unit.output_rect;
        let deps = unit.block_keys();
        let emit = !matches!(unit.kind, UnitKind::Accumulate { .. });
        run.units.pop_ready();
        run.units.transition(pos, UnitState::Done);
        *remaining = remaining.saturating_sub(rect.area());
        let output = if emit {
            let tile = spec.tile;
            self.arena.charge(out_size);
            let mut data = if tile.is_some() {
                DerivedOutput::Native(StripData::new(out_size))
            } else {
                DerivedOutput::Viewport(vec![0; out_size])
            };
            let bytes = data.bytes_mut();
            acc.state.write_words(bytes);
            if self.readout_cache.enabled
                && let Some(counts) = acc.state.order_counts()
            {
                self.readout_cache
                    .insert(&mut self.arena, tile, rect, bytes, counts);
            }
            if let Analytics::Native(hist) = &mut run.analytics {
                let t = tile.unwrap_or_else(|| patch_tile(id, rect));
                let mask = &hist.masks[t.tile_id as usize];
                if !matches!(mask, ClipMask::Empty) {
                    let mut partial = TileAnalytics {
                        histogram: q
                            .output
                            .histogram
                            .map(|(lo, hi, n)| Histogram::new(lo, hi, n)),
                        ..Default::default()
                    };
                    let mut strip = rg_kernel::HistogramStrip::with_sketch(
                        &mut partial.sketch,
                        partial.histogram.as_mut(),
                    );
                    let w = rect.width() as usize;
                    let mut words = [0u32; LANES];
                    let mut count_bytes = |bytes: &[u8]| {
                        for chunk in bytes.chunks(4 * LANES) {
                            for (word, pixel) in words.iter_mut().zip(chunk.chunks_exact(4)) {
                                *word = u32::from_le_bytes(pixel.try_into().unwrap());
                            }
                            strip.accumulate_r32ui(&words[..chunk.len() / 4]);
                        }
                    };
                    for (y, row) in bytes.chunks_exact(w * 4).enumerate() {
                        match mask {
                            ClipMask::Rows(rows) => {
                                for span in rows.row(rect.y0 as usize + y) {
                                    count_bytes(
                                        &row[4 * span.start as usize..4 * span.end as usize],
                                    );
                                }
                            }
                            ClipMask::Full => count_bytes(row),
                            ClipMask::Empty => {}
                        }
                    }
                    strip.finish();
                    hist.add_strip(t, rect.y0, partial, 0);
                }
            }
            self.arena.release(q.accumulators.bytes);
            q.accumulators = Default::default();
            q.stats.units_emitted += 1;
            if q.stats.first_emit_at_block_bytes.is_none() {
                q.stats.first_emit_at_block_bytes = Some(q.stats.bytes_ingested_blocks);
                q.stats.timeline.first_emit_ms = Self::since(self.clock_ms, q.submitted_ms);
            }
            Some((q.id, tile, data))
        } else {
            None
        };
        if run.units.none_live() {
            q.largest_admitted_output = 0;
        }
        for key in deps {
            if let Err(e) = self.release_ring_rows(key) {
                if emit {
                    self.arena.release(out_size);
                }
                return Some(self.fail_query(e.into()));
            }
            if let Some(cb) = self.blocks.get_mut(&key) {
                self.tick += 1;
                cb.last_touch = self.tick;
            }
            if !self.cfg.retain_warm {
                self.drop_if(&key, |r| r == Residency::Warm);
            }
        }
        let Some((query, tile, data)) = output else {
            return Some(Action::Yield);
        };
        let token = self.alloc_frag_token();
        self.unreleased_frags.insert(token, out_size);
        match (tile, data) {
            (Some(t), DerivedOutput::Native(data)) => {
                self.native_stats.strips += 1;
                self.native_stats.rows += u64::from(rect.height());
                self.residency.observe_strip(
                    query,
                    t.tile_id,
                    rect.y0,
                    rect.y1,
                    crate::eval::invalid_bounds(rect, &data, PixelFormat::R32ui),
                );
                Some(Action::NativeStrip {
                    query,
                    tile_id: t.tile_id,
                    ifd: t.primary_ifd,
                    tx: t.tx,
                    ty: t.ty,
                    row_start: rect.y0,
                    row_count: rect.height(),
                    tile_w: t.valid_rect.width(),
                    tile_h: t.valid_rect.height(),
                    format: PixelFormat::R32ui,
                    data,
                    token,
                })
            }
            (None, DerivedOutput::Viewport(data)) => Some(Action::Emit {
                query,
                rect,
                format: PixelFormat::R32ui,
                data,
                token,
            }),
            _ => unreachable!(),
        }
    }
}

pub(super) fn patch_tile(id: usize, rect: Rect) -> NativeTileSpec {
    NativeTileSpec {
        tile_id: id as u32,
        primary_ifd: 0,
        tx: rect.x0,
        ty: rect.y0,
        valid_rect: rect,
    }
}

impl Engine {
    pub(super) fn inspect_composite(
        &mut self,
        mut x: f64,
        mut y: f64,
        op: CompositeOp,
    ) -> Option<PointInspection> {
        let mut viewport_pixel = None;
        if let Some(camera) = self.composite_viewport {
            let [left, bottom, right, top] = camera.bounds;
            if x < left || x >= right {
                x = rg_core::mercator::wrap_near(
                    x,
                    left + (right - left) * 0.5,
                    rg_core::mercator::WORLD,
                );
            }
            let dx = (right - left) / f64::from(camera.width);
            let dy = (top - bottom) / f64::from(camera.height);
            let (col, row) = (((x - left) / dx).floor(), ((top - y) / dy).floor());
            if col < 0.
                || row < 0.
                || col >= f64::from(camera.width)
                || row >= f64::from(camera.height)
            {
                return None;
            }
            viewport_pixel = Some((col as u32, row as u32));
            x = left + (col + 0.5) * dx;
            y = top - (row + 0.5) * dy;
        }
        if self.readout_cache.bytes != 0 {
            for inputs in &self.last_rendered_levels {
                let rg_plan::SeriesSlot::Covered(locs) = rg_plan::SeriesSlot::locate(
                    self.sources.indices(),
                    inputs,
                    x,
                    y,
                    SeriesLevel::Render,
                ) else {
                    continue;
                };
                let primary = locs[0]?;
                let (level, (col, row)) = viewport_pixel
                    .map_or((Some(primary.ifd), (primary.px, primary.py)), |pixel| {
                        (None, pixel)
                    });
                if let Some((word, contributors)) = self.readout_cache.get(level, col, row) {
                    let value = r32ui::decode(word);
                    return Some(PointInspection {
                        valid: value.is_some(),
                        value: value.map_or(f64::NAN, f64::from),
                        src_x: primary.px,
                        src_y: primary.py,
                        ifd: primary.ifd,
                        contributors,
                        scene: u32::MAX,
                        raw: f64::NAN,
                        rgb: None,
                        rgba: None,
                    });
                }
                break;
            }
        }
        let mut values = self.inspect_series_3857(x, y, SeriesLevel::Render);
        if self.composite_mask_only {
            for (s, inputs) in values.iter_mut().zip(&self.last_rendered_levels) {
                let mut slot = rg_plan::SeriesSlot::locate(
                    self.sources.indices(),
                    inputs,
                    x,
                    y,
                    SeriesLevel::Render,
                );
                let rg_plan::SeriesSlot::Covered(locs) = &mut slot else {
                    continue;
                };
                let Some(read) = locs[0].as_mut().and_then(|p| p.block.as_mut()) else {
                    continue;
                };
                let cog = self.sources.index(read.key.source)?;
                if inputs.len() == 1
                    && let Some((mask, ifd)) = rg_plan::count_mask_block(cog, read.key)
                {
                    if ifd
                        .tile_byte_range((mask.block_idx & 0x7fff_ffff) as usize)
                        .is_some_and(|(o, n)| o != 0 && n != 0)
                    {
                        read.key = mask;
                        read.band_offset = 0;
                    } else {
                        locs[0].as_mut().unwrap().block = None;
                    }
                    *s = series::sample_slot(
                        &self.blocks,
                        &mut self.frame,
                        &slot,
                        s.scene,
                        &QueryProgram::Scalar(self.identity_program.clone()),
                    );
                }
            }
        }
        let keys = if let Some(program) = op.key() {
            let scenes: Vec<_> = self
                .last_rendered_levels
                .iter()
                .cloned()
                .map(|inputs| MosaicScene {
                    inputs,
                    bounds: None,
                })
                .collect();
            if self.scene_keys.is_empty() {
                self.inspect_stack_3857(&scenes, x, y, SeriesLevel::Render, program)
            } else {
                self.inspect_stack_programs_3857(
                    &scenes,
                    x,
                    y,
                    SeriesLevel::Render,
                    &self.scene_keys.clone(),
                )
            }
        } else {
            Vec::new()
        };
        let mut state = Reduction::with_scenes(op.kind(), 1, u16::try_from(values.len()).ok()?)?;
        let mut contributors = 0;
        let mut covering = None;
        for (i, s) in values.iter().enumerate() {
            match s.status {
                SeriesStatus::Error | SeriesStatus::NotResident => return None,
                SeriesStatus::Outside => continue,
                _ => {
                    covering.get_or_insert(*s);
                }
            }
            if s.valid {
                if let Some(k) = keys.get(i)
                    && matches!(k.status, SeriesStatus::NotResident | SeriesStatus::Error)
                {
                    return None;
                }
                let value = s.value as f32;
                let key = keys.get(i).map_or(0., |k| k.value as f32);
                if value.is_finite() && key.is_finite() {
                    contributors += 1;
                    state.fold(0, s.scene, value, key);
                }
            }
        }
        let winner = state.winner(0);
        let s = winner.map(|t| values[usize::from(t.0)]).or(covering)?;
        let value = r32ui::decode(state.word(0));
        Some(PointInspection {
            scene: winner.map_or(u32::MAX, |t| u32::from(t.0)),
            contributors,
            valid: value.is_some(),
            value: value.map_or(f64::NAN, f64::from),
            raw: winner.map_or(f64::NAN, |_| s.raw),
            ifd: s.ifd,
            src_x: s.src_x,
            src_y: s.src_y,
            rgb: None,
            rgba: None,
        })
    }
}
