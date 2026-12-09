//! Unit execution: SIMD VM evaluation, reprojection, analytics and emission.
use std::collections::{BTreeMap, BTreeSet};

use super::{
    Action, ActiveQuery, BlockState, CachedBlock, Engine, NativeStats, QueryProgram, StripData,
    Target, TileAnalytics,
};
use rg_core::{BlockKey, LANES, PixelFormat, Rect, UnitId};
use rg_geo::ClipMask;
use rg_kernel::{
    ColorRamp, DdSketch, Frame, Histogram, R32uiPlan, RowView, SourceWindow, decode_sample_f64,
    pack_rgb_rgba8,
};
use rg_plan::{NativeTileSpec, PlannedUnit, UnitInputWarp};

/// Disjoint engine state one unit evaluation reads and writes while the active query is
/// borrowed, plus the per-unit evaluation settings and analytics accumulators.
struct UnitEval<'a> {
    q: &'a ActiveQuery,
    unit: &'a PlannedUnit,
    blocks: &'a BTreeMap<BlockKey, CachedBlock>,
    frame: &'a mut Frame,
    native_stats: &'a mut NativeStats,
    warp_u_scratch: &'a mut Vec<f32>,
    warp_v_scratch: &'a mut Vec<f32>,
    w: usize,
    h: usize,
    bpp: usize,
    histogram_only: bool,
    ramp: Option<ColorRamp>,
    fused: Option<R32uiPlan>,
    unit_hist: Option<Histogram>,
    unit_sketch: Option<DdSketch>,
}

/// Results of evaluating one unit, consumed by completion and emission.
struct Evaluated {
    qid: rg_core::QueryId,
    out_rect: Rect,
    format: PixelFormat,
    deps_keys: BTreeSet<BlockKey>,
    unit_hist: Option<Histogram>,
    unit_sketch: Option<DdSketch>,
}

impl Engine {
    pub(super) fn execute_next_ready_unit(&mut self, remaining: &mut u64) -> Option<Action> {
        let unit_id = *self.query.as_ref()?.ready_queue.front()?;
        let out_size = {
            let q = self.query.as_ref()?;
            let plan = q.plan.as_ref()?;
            let unit = &plan.units[unit_id.0 as usize];
            unit.output_bytes(q.output.format)
        };
        // Held tokens can occupy the output headroom between polls. Keep the unit queued
        // while waiting for release, and reclaim only unpinned blocks and idle pooled buffers.
        if !self.evict_for(out_size, unit_id.0 as usize, &BTreeSet::new()) {
            return None;
        }
        let q = self.query.as_mut()?;
        q.ready_queue.pop_front();
        let unit = &q.plan.as_ref()?.units[unit_id.0 as usize];
        let tile = unit.native_tile;
        let histogram_only = unit.histogram_only;
        let mut strip = tile
            .filter(|_| !histogram_only)
            .map(|_| StripData::new(out_size));
        let mut fragment = Vec::new();
        let out = match strip.as_mut() {
            Some(data) => data.bytes_mut(),
            None if histogram_only => &mut [][..],
            None => {
                fragment = self.take_frag_buf(out_size);
                fragment.as_mut_slice()
            }
        };
        self.arena_used += out_size;
        self.arena_peak = self.arena_peak.max(self.arena_used);
        let q = self.query.as_mut()?;
        q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
        let Evaluated {
            qid,
            out_rect,
            format,
            deps_keys,
            unit_hist,
            unit_sketch,
        } = self.evaluate_unit(unit_id, tile, histogram_only, out)?;

        self.release_unit_deps(deps_keys);
        self.record_unit_completion(
            unit_id,
            tile,
            histogram_only,
            out_rect,
            unit_hist,
            unit_sketch,
        );

        if histogram_only {
            *remaining = remaining.saturating_sub(out_rect.area());
            return Some(Action::Yield);
        }
        let token = self.alloc_frag_token();
        self.unreleased_frags.insert(token, out_size);
        if let (Some(tile), Some(data)) = (tile, strip) {
            return self.emit_native_strip(qid, tile, out_rect, format, data, token);
        }
        Some(Action::Emit {
            query: qid,
            rect: out_rect,
            format,
            data: fragment,
            token,
        })
    }

    /// Evaluate the unit's expression into `out` (empty for histogram-only units),
    /// accumulating its histogram and sketch partials.
    fn evaluate_unit(
        &mut self,
        unit_id: UnitId,
        tile: Option<NativeTileSpec>,
        histogram_only: bool,
        out: &mut [u8],
    ) -> Option<Evaluated> {
        let q = self.query.as_ref()?;
        let plan = q.plan.as_ref()?;
        let unit = &plan.units[unit_id.0 as usize];
        let w = unit.output_rect.width() as usize;
        let h = unit.output_rect.height() as usize;
        let bpp = q.output.format.bytes_per_pixel();

        debug_assert_eq!(out.len(), if histogram_only { 0 } else { h * w * bpp });
        let ramp = (q.output.format == PixelFormat::Rgba8).then(|| {
            q.output
                .ramp
                .unwrap_or_else(|| ColorRamp::grayscale(0.0, 1.0))
        });
        let clip = tile.and_then(|t| q.native_hist.as_ref().map(|h| &h.masks[t.tile_id as usize]));
        let unit_sketch = clip
            .filter(|m| !matches!(m, ClipMask::Empty))
            .map(|_| DdSketch::new());
        let unit_hist = q
            .output
            .histogram
            .filter(|_| !matches!(clip, Some(ClipMask::Empty)))
            .map(|(lo, hi, bins)| Histogram::new(lo, hi, bins));

        // Histogram units always run the VM so every counted lane is the value the
        // VM would display. The fused path serves display-only scalar R32UI strips.
        let r32ui_only = q.output.format == PixelFormat::R32ui
            && unit_hist.is_none()
            && unit_sketch.is_none()
            && !histogram_only;
        let fused = match &q.program {
            QueryProgram::Scalar(prog) if r32ui_only => R32uiPlan::compile(prog),
            _ => None,
        };
        // A sketch exists exactly for camera units with a non-empty clip mask.
        let camera_hist = unit_sketch.is_some();
        debug_assert!(!histogram_only || camera_hist);
        let mut eval = UnitEval {
            q,
            unit,
            blocks: &self.blocks,
            frame: &mut self.frame,
            native_stats: &mut self.native_stats,
            warp_u_scratch: &mut self.warp_u_scratch,
            warp_v_scratch: &mut self.warp_v_scratch,
            w,
            h,
            bpp,
            histogram_only,
            ramp,
            fused,
            unit_hist,
            unit_sketch,
        };

        if let Some(ref warps) = unit.warps {
            eval.reprojected(warps, out);
        } else if let Some(clip) = clip.filter(|_| camera_hist) {
            eval.camera_analytics(clip, out);
        } else {
            eval.aligned_rows(out);
        }
        let UnitEval {
            unit_hist,
            unit_sketch,
            ..
        } = eval;

        if !histogram_only && tile.is_some() && self.native_stats.first_strip_block_len == 0 {
            if let Some(dep) = unit
                .deps
                .iter()
                .max_by_key(|d| self.blocks[&d.block].last_ingest)
            {
                self.native_stats.first_strip_bytes_seen = self.blocks[&dep.block].bytes_seen;
                self.native_stats.first_strip_block_len =
                    plan.blocks[&dep.block].compressed_len as u64;
            }
        }

        let deps_keys = unit.block_keys();
        Some(Evaluated {
            qid: q.id,
            out_rect: unit.output_rect,
            format: q.output.format,
            deps_keys,
            unit_hist,
            unit_sketch,
        })
    }

    /// Unpin & decrement exact liveness. Completed blocks stay warm in the engine-wide LRU
    /// cache when `cfg.retain_warm == true` (evicted only under arena pressure by `evict_for`).
    fn release_unit_deps(&mut self, deps_keys: BTreeSet<BlockKey>) {
        for key in deps_keys {
            if let Some(f) = self.query.as_mut().and_then(|q| q.frontier.as_mut()) {
                let uses = f.uses.get_mut(&key).unwrap();
                *uses = uses.saturating_sub(1);
            }
            let mut drop_now = false;
            if let Some(cb) = self.blocks.get_mut(&key) {
                cb.pins = cb.pins.saturating_sub(1);
                cb.remaining_uses = cb.remaining_uses.saturating_sub(1);
                self.tick += 1;
                cb.last_touch = self.tick;
                if !self.cfg.retain_warm
                    && cb.pins == 0
                    && cb.remaining_uses == 0
                    && matches!(cb.state, BlockState::Complete { .. })
                {
                    drop_now = true;
                }
            }
            if drop_now {
                if let Some(removed) = self.blocks.remove(&key) {
                    Self::release_arena_bytes(
                        &mut self.arena_used,
                        removed.state.allocated_bytes(),
                    );
                }
            }
        }
    }

    /// Mark the unit executed and fold its analytics partials into the query.
    fn record_unit_completion(
        &mut self,
        unit_id: UnitId,
        tile: Option<NativeTileSpec>,
        histogram_only: bool,
        out_rect: Rect,
        unit_hist: Option<Histogram>,
        unit_sketch: Option<DdSketch>,
    ) {
        if let Some(q) = self.query.as_mut() {
            q.admitted_units.remove(&unit_id);
            if q.admitted_units.is_empty() {
                q.largest_admitted_output = 0;
            }
            q.completed_units.insert(unit_id);
            q.resolve_coarse(
                usize::from((unit_id.0 as usize) < q.coarse_units),
                self.clock_ms,
            );
            q.stats.units_emitted += u32::from(!histogram_only);
            q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
            if let (Some(native), Some(t), Some(sketch)) = (&mut q.native_hist, tile, unit_sketch) {
                native.add_strip(
                    t,
                    out_rect.y0,
                    out_rect.y1,
                    TileAnalytics {
                        histogram: unit_hist,
                        sketch,
                    },
                );
            } else if let Some(h) = unit_hist {
                q.hist_partials.insert(unit_id, h);
            }
            if !histogram_only && q.stats.first_emit_at_block_bytes.is_none() {
                q.stats.first_emit_at_block_bytes = Some(q.stats.bytes_ingested_blocks);
                q.stats.timeline.first_emit_ms = Self::since(self.clock_ms, q.submitted_ms);
            }
        }
    }

    /// Feed a finished native strip to the mosaic coverage frontier, then emit it.
    fn emit_native_strip(
        &mut self,
        qid: rg_core::QueryId,
        tile: NativeTileSpec,
        out_rect: Rect,
        format: PixelFormat,
        data: StripData,
        token: rg_core::FragToken,
    ) -> Option<Action> {
        let q = self.query.as_mut()?;
        if let (Some(f), Some(plan)) = (&mut q.frontier, &q.plan) {
            let t = tile.tile_id as usize;
            let skipped = f.observe(t, out_rect, &data, plan);
            if let (Some((scene, spec, invalid)), Target::Mosaic { scenes, .. }, Some(program)) =
                (f.completed(t), &q.target, q.program.scalar())
            {
                let key = (spec.primary_ifd, spec.tx, spec.ty);
                self.validity
                    .insert(&scenes[scene].inputs, program, key, invalid);
            }
            if !skipped.is_empty() {
                self.skip_units(skipped);
            }
        }
        self.native_stats.strips += 1;
        self.native_stats.rows += u64::from(out_rect.height());
        Some(Action::NativeStrip {
            query: qid,
            tile_id: tile.tile_id,
            ifd: tile.primary_ifd,
            tx: tile.tx,
            ty: tile.ty,
            row_start: out_rect.y0,
            row_count: out_rect.height(),
            tile_w: tile.valid_rect.width(),
            tile_h: tile.valid_rect.height(),
            format,
            data,
            token,
        })
    }
}

impl UnitEval<'_> {
    /// Evaluate one row (or contiguous run of rows) of bound input views into `row`.
    fn evaluate(&mut self, views: &[RowView<'_>], x0: usize, row: &mut [u8]) {
        let bpp = self.bpp;
        if self
            .fused
            .as_ref()
            .is_some_and(|p| p.write_row(views, x0, row))
        {
            return;
        }
        for (chunk, dst) in row.chunks_mut(LANES * bpp).enumerate() {
            let len = dst.len() / bpp;
            let cx0 = x0 + chunk * LANES;
            match &self.q.program {
                QueryProgram::Scalar(prog) => {
                    let reg = self.frame.eval_chunk(prog, views, cx0, len);
                    if let Some(hist) = &mut self.unit_hist {
                        self.frame.accumulate_histogram(reg, len, hist);
                    }
                    match self.q.output.format {
                        PixelFormat::Rgba8 => {
                            self.frame
                                .pack_rgba8(reg, len, self.ramp.as_ref().unwrap(), dst)
                        }
                        PixelFormat::R32ui => self.frame.pack_r32ui(reg, len, dst),
                        PixelFormat::F32 => self.frame.pack_f32(reg, len, dst),
                        PixelFormat::R16ui => {
                            unreachable!("R16ui passthrough is handled outside scalar VM")
                        }
                    }
                }
                QueryProgram::Rgb { programs, stretch } => {
                    let reg_r = self.frame.eval_chunk(&programs[0], views, cx0, len);
                    let (r_f, r_m, r_s) = (
                        self.frame.f[reg_r],
                        self.frame.m[reg_r],
                        self.frame.s[reg_r],
                    );
                    let reg_g = self.frame.eval_chunk(&programs[1], views, cx0, len);
                    let (g_f, g_m, g_s) = (
                        self.frame.f[reg_g],
                        self.frame.m[reg_g],
                        self.frame.s[reg_g],
                    );
                    let reg_b = self.frame.eval_chunk(&programs[2], views, cx0, len);
                    let (b_f, b_m, b_s) = (
                        self.frame.f[reg_b],
                        self.frame.m[reg_b],
                        self.frame.s[reg_b],
                    );
                    pack_rgb_rgba8(
                        &r_f, &r_m, r_s, &g_f, &g_m, g_s, &b_f, &b_m, b_s, len, stretch, dst,
                    );
                }
            }
        }
    }

    /// Reprojected path: assemble halo-padded SourceWindow per input, compute
    /// on-the-fly adaptive (u, v) coordinates into reusable patch scratch (zero
    /// viewport-sized warp arrays!), resample rows, and feed into the 256-lane SIMD VM.
    fn reprojected(&mut self, warps: &[UnitInputWarp], out: &mut [u8]) {
        let (q, unit, blocks) = (self.q, self.unit, self.blocks);
        let (w, h, bpp) = (self.w, self.h, self.bpp);
        let meta = q
            .reproj_meta
            .as_ref()
            .expect("reprojected plan must have reproj_meta");
        let mut windows: Vec<SourceWindow> = Vec::with_capacity(warps.len());
        for warp in warps {
            let sw = warp.src_rect.width() as usize;
            let sh = warp.src_rect.height() as usize;
            let mut win = SourceWindow::new(
                0, // fill_patch returns window-local pixel edges
                0, sw, sh,
            );
            if sw > 0 && sh > 0 {
                for dep in unit.deps.iter().filter(|d| d.input_idx == warp.input_idx) {
                    let cb = &blocks[&dep.block];
                    let spec = cb.state.spec();
                    let bx0 = dep.block_origin_x;
                    let by0 = dep.block_origin_y;
                    let bx1 = bx0 + spec.width;
                    let by1 = by0 + spec.height;
                    let ix0 = warp.src_rect.x0.max(bx0);
                    let iy0 = warp.src_rect.y0.max(by0);
                    let ix1 = warp.src_rect.x1.min(bx1);
                    let iy1 = warp.src_rect.y1.min(by1);
                    if ix0 >= ix1 || iy0 >= iy1 {
                        continue;
                    }
                    let spp = spec.samples_per_pixel as usize;
                    let boff = dep.band_offset as usize;
                    let bps = spec.sample_type.bytes_per_sample();
                    for sy in iy0..iy1 {
                        let row_bytes = cb.state.row_bytes(sy - by0);
                        let dst_y = (sy - warp.src_rect.y0) as usize;
                        for sx in ix0..ix1 {
                            let sample_idx = ((sx - bx0) as usize) * spp + boff;
                            let byte_off = sample_idx * bps;
                            let raw = decode_sample_f64(
                                &row_bytes[byte_off..byte_off + bps],
                                spec.sample_type,
                                spec.byte_order,
                            );
                            let is_nd = match spec.nodata {
                                Some(nd) if nd.is_nan() => raw.is_nan(),
                                Some(nd) => raw == nd,
                                None => false,
                            };
                            let dst_idx = dst_y * sw + ((sx - warp.src_rect.x0) as usize);
                            if !is_nd {
                                win.values[dst_idx] = raw as f32;
                                win.valid[dst_idx] = 0xFF;
                            }
                        }
                    }
                }
            }
            windows.push(win);
        }

        // Compute on-the-fly (u, v) grids per input for this patch (`w * h` pixels).
        let patch_px = w * h;
        let total_uv = patch_px * warps.len();
        self.warp_u_scratch.resize(total_uv, f32::NAN);
        self.warp_v_scratch.resize(total_uv, f32::NAN);

        for (i, warp) in warps.iter().enumerate() {
            let u_slice = &mut self.warp_u_scratch[i * patch_px..(i + 1) * patch_px];
            let v_slice = &mut self.warp_v_scratch[i * patch_px..(i + 1) * patch_px];
            u_slice.fill(f32::NAN);
            v_slice.fill(f32::NAN);
            if warp.src_rect.is_empty() {
                continue;
            }
            self.native_stats.warp_calls += 1;
            self.native_stats.warp_px += patch_px as u64;
            let (_, points) = meta.fill_patch(
                usize::from(warp.input_idx),
                unit.output_rect,
                [warp.src_rect.x0, warp.src_rect.y0],
                u_slice,
                v_slice,
            );
            self.native_stats.proj_points += points;
        }

        let mut resampled_f: Vec<Vec<f32>> = vec![vec![0.0; w]; warps.len()];
        let mut resampled_m: Vec<Vec<u8>> = vec![vec![0; w]; warps.len()];

        for local_y in 0..h {
            let row_off = local_y * w;
            for i in 0..warps.len() {
                let base = i * patch_px + row_off;
                windows[i].resample_row(
                    q.resample,
                    &self.warp_u_scratch[base..base + w],
                    &self.warp_v_scratch[base..base + w],
                    &mut resampled_f[i],
                    &mut resampled_m[i],
                );
            }
            let row_views: Vec<RowView<'_>> = (0..warps.len())
                .map(|i| RowView::ResampledF32 {
                    values: &resampled_f[i],
                    valid: &resampled_m[i],
                })
                .collect();

            self.evaluate(
                &row_views,
                0,
                &mut out[local_y * w * bpp..(local_y + 1) * w * bpp],
            );
        }
    }

    /// Native camera analytics: count only the clip mask's visible pixel
    /// centres, one row at a time in left-to-right order, so each strip's
    /// fixed-bin f64 sum is independent of how its bytes arrived. The
    /// sketch and its moments are integer accumulators and need no order.
    fn camera_analytics(&mut self, clip: &ClipMask, out: &mut [u8]) {
        let (q, unit, blocks) = (self.q, self.unit, self.blocks);
        let (w, h, bpp, histogram_only) = (self.w, self.h, self.bpp, self.histogram_only);
        let frame = &mut *self.frame;
        let ramp = self.ramp.as_ref();
        let sketch = self.unit_sketch.as_mut().expect("camera analytics unit");
        let tile_x = unit.deps.first().map_or(0, |dep| dep.tile_x_off as usize);
        let mut strip_hist =
            rg_kernel::HistogramStrip::with_sketch(sketch, self.unit_hist.as_mut());
        let mut row_views = vec![RowView::Invalid; q.input_slots];
        for local_y in 0..h {
            let full = [0..w as u32];
            let mut spans = match clip {
                ClipMask::Rows(rows) => rows.row(unit.output_rect.y0 as usize + local_y),
                ClipMask::Empty => &[],
                ClipMask::Full => &full[..],
            };
            if histogram_only && spans.is_empty() {
                continue;
            }
            for dep in &unit.deps {
                let cb = &blocks[&dep.block];
                let spec = cb.state.spec();
                let row = dep.row_start + local_y as u32;
                row_views[dep.input_idx as usize] = RowView::Raw {
                    bytes: cb.state.dep_rows_bytes(dep, row..row + 1),
                    sample_type: spec.sample_type,
                    byte_order: spec.byte_order,
                    samples_per_pixel: spec.samples_per_pixel,
                    band_offset: dep.band_offset,
                    nodata: spec.nodata,
                };
            }
            let row_out_base = local_y * w * bpp;
            let mut x = 0usize;
            while x < w {
                let end = (x + LANES).min(w);
                while spans.first().is_some_and(|s| s.end as usize <= x) {
                    spans = &spans[1..];
                }
                if histogram_only && spans.first().is_none_or(|s| s.start as usize >= end) {
                    x = end;
                    continue;
                }
                let len = end - x;
                let program = q
                    .program
                    .scalar()
                    .expect("camera histograms are scalar-only");
                let reg = frame.eval_chunk(program, &row_views, tile_x + x, len);
                let ranges = spans
                    .iter()
                    .take_while(|s| (s.start as usize) < end)
                    .map(|s| (s.start as usize).saturating_sub(x)..(s.end as usize).min(end) - x);
                if histogram_only {
                    for span in ranges {
                        strip_hist.accumulate(frame, reg, span.start, span.end);
                    }
                    x = end;
                    continue;
                }
                let dst = &mut out[row_out_base + x * bpp..row_out_base + end * bpp];
                match q.output.format {
                    PixelFormat::R32ui => {
                        strip_hist.pack_r32ui(frame, reg, len, ranges, dst);
                    }
                    format => {
                        for span in ranges {
                            strip_hist.accumulate(frame, reg, span.start, span.end);
                        }
                        match format {
                            PixelFormat::Rgba8 => frame.pack_rgba8(reg, len, ramp.unwrap(), dst),
                            PixelFormat::F32 => frame.pack_f32(reg, len, dst),
                            PixelFormat::R32ui => unreachable!(),
                            PixelFormat::R16ui => {
                                unreachable!("R16ui passthrough is handled outside scalar VM")
                            }
                        }
                    }
                }
                x = end;
            }
        }
    }

    /// Pixel-aligned path: bind each dependency's source rows and evaluate them.
    fn aligned_rows(&mut self, out: &mut [u8]) {
        let (q, unit, blocks) = (self.q, self.unit, self.blocks);
        let (w, h, bpp) = (self.w, self.h, self.bpp);
        let tile_x = unit.deps.first().map_or(0, |dep| dep.tile_x_off as usize);
        let mut row_views = vec![RowView::Invalid; q.input_slots];
        // A full-width strip has no gaps between source rows. Bind and evaluate
        // its contiguous pixels once. Cropped tiles still advance by source stride.
        let full_width = self.fused.is_some()
            && unit.deps.iter().all(|dep| {
                dep.tile_x_off == 0 && blocks[&dep.block].state.spec().width as usize == w
            });
        let rows = if full_width { h } else { 1 };
        for y in (0..h).step_by(rows.max(1)) {
            let dst = &mut out[y * w * bpp..(y + rows) * w * bpp];
            for dep in &unit.deps {
                let cb = &blocks[&dep.block];
                let spec = cb.state.spec();
                let first = dep.row_start + y as u32;
                let bytes = cb.state.dep_rows_bytes(dep, first..first + rows as u32);
                row_views[dep.input_idx as usize] = RowView::Raw {
                    bytes,
                    sample_type: spec.sample_type,
                    byte_order: spec.byte_order,
                    samples_per_pixel: spec.samples_per_pixel,
                    band_offset: dep.band_offset,
                    nodata: spec.nodata,
                };
            }

            self.evaluate(&row_views, tile_x, dst);
        }
    }
}
