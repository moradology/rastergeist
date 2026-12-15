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
    scanning_keys: bool,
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
        if *live_id != id
            || (acc.scanning_keys
                && unit.order_idx >= spec.first_use + usize::from(spec.contributors))
        {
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
                scanning_keys: spec.key_first,
                state: Reduction::with_scenes(kind, spec.rect.area() as usize, spec.contributors)
                    .expect("validated composite"),
                folded: 0,
                next: 0,
                pending: BTreeMap::new(),
            },
        ));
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
    value_footprint: Option<u8>,
    mut visit: impl FnMut(Rect, &[RowView<'_>], &[u8]),
) {
    let (value_deps, mask_deps): (Vec<_>, Vec<_>) = deps
        .iter()
        .copied()
        .partition(|d| d.role == rg_plan::DepRole::Value);
    let capacity = rg_plan::composite_cell_pixels(rect);
    let mut u = vec![0.0; capacity];
    let mut v = vec![0.0; capacity];
    let mut footprint = vec![0; capacity];
    let mut values = vec![0.0; capacity * warps.len()];
    let mut masks = vec![0; capacity * warps.len()];
    // Group slots by `(uv_class, origin)` in first-appearance order so interleaved
    // classes reuse the single `(u, v)` scratch once per distinct key while slot 0
    // still runs first (before any `value_footprint` slot clears `footprint`).
    let key_of = |slot: usize| {
        let src = warps[slot].src_rect;
        (meta.uv_class(slot), [src.x0, src.y0])
    };
    let mut order: Vec<usize> = (0..warps.len()).collect();
    order.sort_by_key(|&slot| {
        let key = key_of(slot);
        (0..slot).find(|&prev| key_of(prev) == key).unwrap_or(slot)
    });
    for cell in rg_plan::composite_cells(rect) {
        let len = cell.area() as usize;
        footprint[..len].fill(0);
        // `u`/`v` hold this cell's coordinates for (class, origin); only `fill_patch` writes them.
        let mut computed = None;
        for &slot in &order {
            let warp = &warps[slot];
            let start = slot * capacity;
            let valid = &mut masks[start..start + len];
            valid.fill(0);
            let check_value = value_footprint == Some(warp.input_idx);
            if warp.src_rect.is_empty() {
                if check_value {
                    footprint[..len].fill(0);
                }
                continue;
            }
            let src = warp.src_rect;
            let key = key_of(slot);
            if computed != Some(key) {
                let (_, points) = meta.fill_patch(key.0, cell, key.1, &mut u[..len], &mut v[..len]);
                stats.warp_calls += 1;
                stats.warp_px += len as u64;
                stats.proj_points += points;
                computed = Some(key);
            }
            let (tw, th) = meta.tile_shape(slot);
            let mut previous_origin = None;
            let mut tile = None;
            let mut mask_tile = None;
            for i in 0..len {
                if !u[i].is_finite() || !v[i].is_finite() {
                    if check_value {
                        footprint[i] = 0;
                    }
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
                    tile = value_deps
                        .binary_search_by_key(&origin, |d| {
                            (d.input_idx, d.block_origin_y, d.block_origin_x)
                        })
                        .ok()
                        .map(|pos| {
                            let dep = &value_deps[pos];
                            let spec = BlockRows::spec(blocks, &dep.block);
                            let band = blocks.plane_rows(
                                &dep.block,
                                dep.row_start..dep.row_end,
                                dep.band_offset,
                                spec,
                            );
                            (dep, spec, band)
                        });
                    mask_tile = if !mask_deps.is_empty() {
                        mask_deps
                            .binary_search_by_key(&origin, |d| {
                                (d.input_idx, d.block_origin_y, d.block_origin_x)
                            })
                            .ok()
                            .map(|pos| {
                                let dep = &mask_deps[pos];
                                let spec = BlockRows::spec(blocks, &dep.block);
                                let band = blocks.plane_rows(
                                    &dep.block,
                                    dep.row_start..dep.row_end,
                                    dep.band_offset,
                                    spec,
                                );
                                (dep, spec, band)
                            })
                    } else {
                        None
                    };
                }
                let Some((dep, spec, band)) = tile else {
                    continue;
                };
                if let Some((mdep, mspec, mband)) = mask_tile {
                    let mrow = (y - mdep.block_origin_y - mdep.row_start) as usize;
                    let msample = mrow * mspec.width as usize + (x - mdep.block_origin_x) as usize;
                    let mbps = mspec.bytes_per_sample();
                    let moff = mband.byte_offset(msample, mbps);
                    let mraw = decode_sample_f64(
                        &mband.bytes[moff..moff + mbps],
                        mspec.sample_type,
                        mspec.byte_order,
                    );
                    if mraw == 0.0 {
                        continue;
                    }
                }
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
    key_only: bool,
    value: &Program,
    key: Option<&Program>,
    op: &CompositeOp,
    acc: &mut LiveAcc,
) {
    let value_footprint = if key_only && matches!(read, AccRead::Warped(_)) {
        value.insns().iter().find_map(|i| match i.op {
            rg_expr::Op::Band { input_idx, .. } => Some(input_idx),
            _ => None,
        })
    } else {
        None
    };
    let value = if key_only {
        key.expect("key sweep")
    } else {
        value
    };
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
            let mut valid = frame.m[reg];
            let mut summary = frame.s[reg];
            let k = key.map(|key| {
                if std::ptr::eq(value, key) {
                    reg
                } else {
                    frame.eval_chunk(key, views, offset, len)
                }
            });
            if k.is_some_and(|r| frame.s[r] == Summary::NoneValid) {
                return;
            }
            let key_mask = k.filter(|&r| frame.s[r] == Summary::Mixed);
            if coverage.is_some() || key_mask.is_some() {
                for (i, bit) in valid.0[..len].iter_mut().enumerate() {
                    let present = (summary == Summary::AllValid || *bit != 0)
                        && key_mask.is_none_or(|r| frame.m[r].0[i] != 0)
                        && coverage.is_none_or(|c| c[i] != 0);
                    *bit = if present { 0xff } else { 0 };
                }
                summary = Summary::from_mask(&valid, len);
            }
            let row_len = chunk.width() as usize;
            for row in 0..chunk.height() as usize {
                let dst = ((chunk.y0 - rect.y0) as usize + row) * w + (chunk.x0 - rect.x0) as usize;
                let lanes = row * row_len..(row + 1) * row_len;
                if let Some(words) = &mut buffer {
                    for (word, i) in words[dst..dst + row_len].iter_mut().zip(lanes) {
                        if summary == Summary::AllValid || valid.0[i] != 0 {
                            *word = r32ui::encode(values.0[i]);
                        }
                    }
                } else {
                    acc.state.fold_chunk(
                        dst,
                        scene,
                        &values,
                        &valid,
                        summary,
                        k.map(|r| &frame.f[r]),
                        lanes,
                    );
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
            let has_masks = deps
                .iter()
                .any(|d| d.role == rg_plan::DepRole::ValidityMask);
            if !has_masks {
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
                        let chunk =
                            Rect::new(rect.x0 + x, rect.y0 + y, rect.x0 + end, rect.y0 + y + 1);
                        evaluate(chunk, &views, x as usize, None);
                    }
                }
            } else {
                let mut value_deps: Vec<Option<&rg_plan::BlockDep>> = vec![None; slots];
                let mut mask_deps: Vec<Option<&rg_plan::BlockDep>> = vec![None; slots];
                for dep in deps {
                    let slot = dep.input_idx as usize;
                    match dep.role {
                        rg_plan::DepRole::Value => value_deps[slot] = Some(dep),
                        rg_plan::DepRole::ValidityMask => mask_deps[slot] = Some(dep),
                        rg_plan::DepRole::Alpha { .. } => unreachable!("render-only alpha"),
                    }
                }
                let mut masked_values = vec![0.0f32; slots * w];
                let mut masked_valid = vec![0u8; slots * w];
                for y in 0..rect.height() {
                    for slot in 0..slots {
                        let (Some(vdep), Some(mdep)) = (value_deps[slot], mask_deps[slot]) else {
                            continue;
                        };
                        let vspec = BlockRows::spec(blocks, &vdep.block);
                        let vfirst = vdep.row_start + y;
                        let mut vband = blocks.plane_rows(
                            &vdep.block,
                            vfirst..vfirst + 1,
                            vdep.band_offset,
                            vspec,
                        );
                        let vbps = vspec.bytes_per_sample();
                        vband.bytes =
                            &vband.bytes[vdep.tile_x_off as usize * usize::from(vband.stride) * vbps..];

                        let mspec = BlockRows::spec(blocks, &mdep.block);
                        let mfirst = mdep.row_start + y;
                        let mut mband = blocks.plane_rows(
                            &mdep.block,
                            mfirst..mfirst + 1,
                            mdep.band_offset,
                            mspec,
                        );
                        let mbps = mspec.bytes_per_sample();
                        mband.bytes =
                            &mband.bytes[mdep.tile_x_off as usize * usize::from(mband.stride) * mbps..];

                        let dst_v = &mut masked_values[slot * w..(slot + 1) * w];
                        let dst_m = &mut masked_valid[slot * w..(slot + 1) * w];
                        rg_kernel::composite::load_masked_row(
                            (vband, vspec.sample_type, vspec.byte_order),
                            (mband, mspec.sample_type, mspec.byte_order),
                            vspec.nodata,
                            dst_v,
                            dst_m,
                        );
                    }
                    let mut views = vec![RowView::Invalid; slots];
                    for slot in 0..slots {
                        if let Some(vdep) = value_deps[slot] {
                            if mask_deps[slot].is_some() {
                                views[slot] = RowView::ResampledF32 {
                                    values: &masked_values[slot * w..(slot + 1) * w],
                                    valid: &masked_valid[slot * w..(slot + 1) * w],
                                };
                            } else {
                                let spec = BlockRows::spec(blocks, &vdep.block);
                                let first = vdep.row_start + y;
                                let mut band = blocks.plane_rows(
                                    &vdep.block,
                                    first..first + 1,
                                    vdep.band_offset,
                                    spec,
                                );
                                band.bytes = &band.bytes[vdep.tile_x_off as usize
                                    * usize::from(band.stride)
                                    * spec.bytes_per_sample()..];
                                views[slot] =
                                    band.view(spec.sample_type, spec.byte_order, spec.nodata);
                            }
                        }
                    }
                    for x in (0..rect.width()).step_by(LANES) {
                        let end = x.saturating_add(LANES as u32).min(rect.width());
                        let chunk =
                            Rect::new(rect.x0 + x, rect.y0 + y, rect.x0 + end, rect.y0 + y + 1);
                        evaluate(chunk, &views, x as usize, None);
                    }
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
            value_footprint,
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
        if !force_viewport && op.prunable() && values.is_empty() && keys.is_empty() {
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
            scenes: scenes.into(),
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
        let (scene_programs, scene_keys) = q.rendered.as_ref().map_or((&[][..], &[][..]), |r| {
            (r.scene_programs.as_slice(), r.scene_keys.as_slice())
        });
        let (_, acc) = q.accumulators.active.as_mut()?;
        let mut fold = |scene: SceneIndex, read, key_only, deps: &[rg_plan::BlockDep]| {
            contribute(
                &self.blocks,
                &mut self.frame,
                &mut self.native_stats,
                warps,
                scene,
                unit.output_rect,
                deps,
                read,
                key_only,
                scene_programs
                    .get(usize::from(scene.0))
                    .unwrap_or(value),
                scene_keys.get(usize::from(scene.0)).or(op.key()),
                op,
                acc,
            )
        };
        match &unit.kind {
            UnitKind::Accumulate { read, key_only, .. } => {
                fold(unit.scene, read, *key_only, &unit.deps)
            }
            UnitKind::Fused { reads, .. } => {
                for (t, read, range) in reads {
                    fold(*t, read, false, &unit.deps[range.clone()]);
                }
            }
            UnitKind::Finalize { .. } => {}
            _ => unreachable!(),
        }
        let mut cancelled_inflight = BTreeSet::new();
        if acc.scanning_keys && acc.folded == spec.contributors {
            let Reduction::Best { ranks, words, .. } = &mut acc.state else {
                unreachable!()
            };
            let mut winners = vec![false; usize::from(spec.contributors)];
            for &rank in ranks.iter().filter(|&&r| r != 0) {
                winners[usize::from(rank as u16)] = true;
            }
            // Reuse the already-charged rank and output planes in the value sweep.
            ranks.fill(0);
            words.fill(r32ui::NODATA);
            acc.scanning_keys = false;
            acc.folded = 0;
            let first_value = spec.first_use + usize::from(spec.contributors);
            for (t, won) in winners.into_iter().enumerate() {
                if won {
                    continue;
                }
                let skip = first_value + t;
                run.units.transition(skip, UnitState::Skipped);
                acc.folded += 1;
                for key in run.plan.units[skip].block_keys() {
                    // A shared source block counts once, when its final outstanding
                    // consumer was skipped and no consumer executed or was resident.
                    if run.units.liveness().cancelled(&key) {
                        self.composite_key_first_skipped.insert(key);
                        if self.blocks.contains_key(&key) {
                            // The block may belong to a GET adopted from a previous view.
                            cancelled_inflight.insert(key);
                        } else if !self.prefetch.store.entries().contains_key(&key) {
                            q.stats.key_first_value_blocks_skipped += 1;
                            q.stats.key_first_bytes_saved +=
                                u64::from(run.plan.blocks[&key].compressed_len);
                        }
                    }
                }
            }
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
                DerivedOutput::Native(Self::take_strip_buf_from(
                    &mut self.strip_buf_pool,
                    &mut self.pool_bytes,
                    &mut self.arena,
                    out_size,
                ))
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
        self.release_dead_blocks(&cancelled_inflight);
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

fn has_internal_mask(sources: &sources::SourceTable, inputs: &[InputBinding]) -> bool {
    inputs.iter().any(|b| {
        let Some(cog) = sources.index(b.source) else {
            return false;
        };
        match b.ifd {
            rg_georef::IfdChoice::Fixed(ifd) => cog
                .ifds
                .get(usize::from(ifd))
                .is_some_and(|d| d.mask_ifd.is_some()),
            rg_georef::IfdChoice::Auto => cog.ifds.iter().any(|d| d.mask_ifd.is_some()),
        }
    })
}

/// Apply resident internal TIFF validity masks to point locations.
/// Returns `false` if a non-sparse mask block is required but not resident.
fn apply_internal_masks(
    sources: &sources::SourceTable,
    blocks: &BlockStore,
    locs: &mut [Option<rg_georef::PointBlock>],
) -> bool {
    for loc in locs.iter_mut().flatten() {
        let Some(read) = loc.block else { continue };
        let Some(cog) = sources.index(read.key.source) else {
            continue;
        };
        let Some((mask_key, mask_ifd)) = rg_plan::internal_mask_block(cog, read.key) else {
            continue;
        };
        let idx = (mask_key.block_idx & 0x7fff_ffff) as usize;
        if mask_ifd
            .tile_byte_range(idx)
            .is_none_or(|(o, n)| o == 0 || n == 0)
        {
            loc.block = None;
            continue;
        }
        let mask_loc = rg_georef::PointBlock {
            block: Some(rg_georef::PointRead {
                key: mask_key,
                band_offset: 0,
                ..read
            }),
            ..*loc
        };
        if !inspect::resident(blocks, &mask_loc) {
            return false;
        }
        let mspec = BlockRows::spec(blocks, &mask_key);
        let mbps = mspec.bytes_per_sample();
        let mband = blocks.plane_rows(&mask_key, read.row..read.row + 1, 0, mspec);
        let moff = read.col as usize * usize::from(mband.stride) * mbps;
        let mraw = decode_sample_f64(
            &mband.bytes[moff..moff + mbps],
            mspec.sample_type,
            mspec.byte_order,
        );
        if mraw == 0.0 {
            loc.block = None;
        }
    }
    true
}

impl Engine {
    /// Reconstruct contributors from warm keys and value validity at this cursor.
    /// A proof for the local block can replace reading that scene's value. The
    /// winner still needs its raw sample to produce the inspection record.
    fn inspect_key_first(&mut self, x: f64, y: f64, op: CompositeOp) -> Option<PointInspection> {
        let value = &self.last_rendered.as_ref()?.program;
        let key = op.key()?;
        let uses_key = |slot: usize| {
            key.insns().iter().any(|i| {
                matches!(
                    i.op, rg_expr::Op::Band { input_idx, .. } if usize::from(input_idx) == slot
                )
            })
        };

        let mut ranking = Reduction::new(op.kind(), 1)?;
        let mut covering = None;
        let mut contributors = 0;
        for (t, inputs) in levels_of(&self.last_rendered).iter().enumerate() {
            let mut locs = match rg_plan::SeriesSlot::locate(
                self.sources.indices(),
                inputs,
                x,
                y,
                SeriesLevel::Render,
            ) {
                rg_plan::SeriesSlot::Covered(locs) => locs,
                rg_plan::SeriesSlot::Outside => continue,
                _ => return None,
            };
            if !apply_internal_masks(&self.sources, &self.blocks, &mut locs) {
                return None;
            }
            let primary = locs[0]?;
            for (i, loc) in locs.iter().enumerate() {
                let Some(loc) = loc else { continue };
                if !inspect::resident(&self.blocks, loc)
                    && (uses_key(i)
                        || !loc.block.is_some_and(|read| {
                            self.composite_key_first_skipped.contains(&read.key)
                        }))
                {
                    return None;
                }
            }
            covering.get_or_insert(primary);
            let mut key_locs = locs.clone();
            for (slot, loc) in key_locs.iter_mut().enumerate() {
                if !uses_key(slot) {
                    *loc = None;
                }
            }
            let key_program = QueryProgram::Scalar(
                self.last_rendered
                    .as_ref()
                    .and_then(|r| r.scene_keys.get(t))
                    .unwrap_or(key)
                    .clone(),
            );
            let sample = inspect::evaluate_point(
                &self.blocks,
                &mut self.frame,
                &key_locs,
                primary,
                &key_program,
                t,
            );
            if !sample.valid {
                continue;
            }
            // The value proof covers the planned blocks. A native cursor can
            // also address warm samples beyond that view. Confirm those at
            // their actual block and fall back to their pixels when necessary.
            {
                let program = self
                    .last_rendered
                    .as_ref()
                    .and_then(|r| r.scene_programs.get(t))
                    .unwrap_or(value.scalar()?);
                let stats = crate::block_stats::StatsInputs {
                    sources: &self.sources,
                    external_jpeg: self.external_jpeg,
                };
                let mut bounds = vec![rg_expr::AbsVal::INVALID; inputs.len()];
                for (i, loc) in locs.iter().enumerate().filter(|(i, _)| !uses_key(*i)) {
                    if let Some(read) = loc.and_then(|p| p.block) {
                        let cog = self.sources.index(read.key.source)?;
                        bounds[i] = rg_plan::key_first_input_bound(
                            cog.ifds[usize::from(read.key.ifd)].sample_type,
                            cog.nodata_f64.or_else(|| cog.nodata.map(f64::from)),
                            read.key,
                            read.band_offset,
                            Some(&stats),
                        )
                        .unwrap_or(rg_expr::AbsVal::UNKNOWN);
                    }
                }
                let proof = program.eval_interval_refined(&bounds);
                if !proof.is_all_valid_finite() {
                    if !locs
                        .iter()
                        .flatten()
                        .all(|l| inspect::resident(&self.blocks, l))
                    {
                        return None;
                    }
                    if !inspect::evaluate_point(
                        &self.blocks,
                        &mut self.frame,
                        &locs,
                        primary,
                        &QueryProgram::Scalar(program.clone()),
                        t,
                    )
                    .valid
                    {
                        continue;
                    }
                }
            }
            contributors += 1;
            ranking.fold(0, SceneIndex(t as u16), 0., sample.value as f32);
        }
        if let Some(scene) = ranking.winner(0) {
            let inputs = &levels_of(&self.last_rendered)[usize::from(scene.0)];
            let rg_plan::SeriesSlot::Covered(mut locs) = rg_plan::SeriesSlot::locate(
                self.sources.indices(),
                inputs,
                x,
                y,
                SeriesLevel::Render,
            ) else {
                return None;
            };
            if !apply_internal_masks(&self.sources, &self.blocks, &mut locs) {
                return None;
            }
            if !locs
                .iter()
                .flatten()
                .all(|l| inspect::resident(&self.blocks, l))
            {
                return None;
            }
            let calibrated = self
                .last_rendered
                .as_ref()
                .and_then(|r| r.scene_programs.get(usize::from(scene.0)))
                .map(|p| QueryProgram::Scalar(p.clone()));
            let mut hit = inspect::evaluate_point(
                &self.blocks,
                &mut self.frame,
                &locs,
                locs[0]?,
                calibrated.as_ref().unwrap_or(value),
                usize::from(scene.0),
            );
            hit.scene = u32::from(scene.0);
            hit.contributors = contributors;
            Some(hit)
        } else {
            let p = covering?;
            Some(PointInspection {
                valid: false,
                value: f64::NAN,
                raw: f64::NAN,
                src_x: p.px,
                src_y: p.py,
                ifd: p.ifd,
                contributors: 0,
                scene: u32::MAX,
                rgb: None,
                rgba: None,
            })
        }
    }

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
        if self.composite_key_first {
            return self.inspect_key_first(x, y, op);
        }
        if self.readout_cache.bytes != 0 {
            for inputs in levels_of(&self.last_rendered) {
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
        let mut values = self.inspect_series_with(x, y, SeriesLevel::Render, false);
        if self.composite_mask_only {
            for (s, inputs) in values.iter_mut().zip(levels_of(&self.last_rendered)) {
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
                        &[],
                        s.scene,
                        &QueryProgram::Scalar(self.identity_program.clone()),
                    );
                }
            }
        } else if let Some(Rendered {
            program: ref base_program,
            scene_programs: ref rendered_programs,
            ..
        }) = self.last_rendered
        {
            for (t, (s, inputs)) in values
                .iter_mut()
                .zip(levels_of(&self.last_rendered))
                .enumerate()
            {
                if !has_internal_mask(&self.sources, inputs) {
                    continue;
                }
                let mut slot = rg_plan::SeriesSlot::locate(
                    self.sources.indices(),
                    inputs,
                    x,
                    y,
                    SeriesLevel::Render,
                );
                if let rg_plan::SeriesSlot::Covered(ref mut locs) = slot {
                    if !apply_internal_masks(&self.sources, &self.blocks, locs) {
                        return None;
                    }
                    let calibrated = rendered_programs
                        .get(t)
                        .map(|p| QueryProgram::Scalar(p.clone()));
                    *s = series::sample_slot(
                        &self.blocks,
                        &mut self.frame,
                        &slot,
                        &[],
                        s.scene,
                        calibrated.as_ref().unwrap_or(base_program),
                    );
                }
            }
        }
        let mut keys = if let Some(program) = op.key() {
            let scenes: Vec<_> = levels_of(&self.last_rendered)
                .iter()
                .cloned()
                .map(|inputs| MosaicScene {
                    inputs,
                    bounds: None,
                })
                .collect();
            let scene_keys = self
                .last_rendered
                .as_ref()
                .map(|r| r.scene_keys.clone())
                .unwrap_or_default();
            if scene_keys.is_empty() {
                self.inspect_stack_with(&scenes, x, y, SeriesLevel::Render, program, false)
            } else {
                self.inspect_stack_programs_with(
                    &scenes,
                    x,
                    y,
                    SeriesLevel::Render,
                    &scene_keys,
                    false,
                )
            }
        } else {
            Vec::new()
        };
        if let Some(base_key) = op.key() {
            for (t, (k, inputs)) in keys
                .iter_mut()
                .zip(levels_of(&self.last_rendered))
                .enumerate()
            {
                if !has_internal_mask(&self.sources, inputs) {
                    continue;
                }
                let mut slot = rg_plan::SeriesSlot::locate(
                    self.sources.indices(),
                    inputs,
                    x,
                    y,
                    SeriesLevel::Render,
                );
                if let rg_plan::SeriesSlot::Covered(ref mut locs) = slot {
                    if !apply_internal_masks(&self.sources, &self.blocks, locs) {
                        return None;
                    }
                    let key_prog = QueryProgram::Scalar(
                        self.last_rendered
                            .as_ref()
                            .and_then(|r| r.scene_keys.get(t))
                            .unwrap_or(base_key)
                            .clone(),
                    );
                    *k = series::sample_slot(
                        &self.blocks,
                        &mut self.frame,
                        &slot,
                        &[],
                        k.scene,
                        &key_prog,
                    );
                }
            }
        }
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
