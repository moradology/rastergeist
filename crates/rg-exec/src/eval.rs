//! Moved verbatim from `lib.rs`.

use super::*;

impl Engine {
    pub(crate) fn complete_unit(&mut self, unit_pos: usize, deps_keys: BTreeSet<BlockKey>) {
        // Unpin & decrement exact liveness. Completed blocks stay warm in the engine-wide LRU
        // cache when `cfg.retain_warm == true` (evicted only under arena pressure by `evict_for`).
        // `Done` consumes this unit's uses in the liveness ledger, so residency
        // below already sees them gone.
        if let Some(run) = self.query.as_mut().and_then(|q| q.phase.run_mut()) {
            run.units.transition(unit_pos, UnitState::Done);
        }
        self.stamp_coarse_coverage();
        for key in deps_keys {
            if let Some(cb) = self.blocks.get_mut(&key) {
                self.tick += 1;
                cb.last_touch = self.tick;
            }
            if !self.cfg.retain_warm {
                self.drop_if(&key, |r| r == Residency::Warm);
            }
        }
    }
    pub(crate) fn execute_next_ready_unit(&mut self, remaining: &mut u64) -> Option<Action> {
        #[cfg(feature = "stencils")]
        if self
            .query
            .as_ref()
            .and_then(|q| q.phase.run())
            .is_some_and(|run| run.stencil_cursor.is_some())
        {
            return self.step_stencil_cursor(remaining);
        }
        let unit_pos = self.query.as_ref()?.phase.run()?.units.front_ready()?;
        let unit_id = UnitId(unit_pos as u32);
        let out_size = {
            let q = self.query.as_ref()?;
            let plan = q.plan()?;
            let unit = &plan.units[unit_id.0 as usize];
            unit.output_bytes(q.output.format)
        };
        #[cfg(feature = "stencils")]
        if self.query.as_ref()?.plan()?.units[unit_pos].is_stencil() {
            return self.start_stencil_unit(unit_pos, remaining, out_size);
        }
        // Held tokens can occupy the output headroom between polls. Keep the unit queued
        // while waiting for release, and reclaim only unpinned blocks and idle pooled buffers.
        if !self.evict_for(out_size, unit_id.0 as usize, &BTreeSet::new()) {
            return None;
        }
        if self.query.as_ref()?.plan()?.units[unit_pos]
            .kind
            .acc_id()
            .is_some()
        {
            return self.execute_composite(unit_pos, remaining, out_size);
        }
        let q = self.query.as_mut()?;
        let run = q.phase.run_mut()?;
        run.units.pop_ready();
        let unit = &run.plan.units[unit_id.0 as usize];
        if let Some(slot) = run.series_slots.get(unit_pos) {
            // Mask and alpha deps follow their value, as in render tile rows.
            let mut companions = Vec::new();
            if let rg_plan::SeriesSlot::Covered(_) = slot {
                for dep in &unit.deps {
                    if dep.role != rg_plan::DepRole::Value {
                        let block = &run.plan.blocks[&dep.block];
                        companions.push(rg_plan::PointCompanion {
                            input_idx: dep.input_idx,
                            role: dep.role,
                            read: rg_georef::PointRead {
                                key: dep.block,
                                row: dep.row_start,
                                col: dep.tile_x_off,
                                band_offset: dep.band_offset,
                                address: block.address(),
                            },
                            spec: block.spec,
                        });
                    }
                }
            }
            let calibrated = q
                .series_programs
                .get(usize::from(unit.scene.0))
                .map(|p| QueryProgram::Scalar(p.clone()));
            let sample = series::sample_slot(
                &self.blocks,
                &mut self.frame,
                slot,
                &companions,
                unit.scene,
                calibrated.as_ref().unwrap_or(&q.program),
            );
            q.stats.series.as_mut().expect("point-series records")[unit.scene.0 as usize] = sample;
            q.stats.units_emitted += 1;
            if q.stats.first_emit_at_block_bytes.is_none() {
                q.stats.first_emit_at_block_bytes = Some(q.stats.bytes_ingested_blocks);
                q.stats.timeline.first_emit_ms = Self::since(self.clock_ms, q.submitted_ms);
            }
            let action = Action::SeriesSample {
                query: q.id,
                sample,
            };
            let keys = unit.block_keys();
            self.complete_unit(unit_pos, keys);
            if let Some(q) = self.query.as_mut()
                && q.phase.run().is_some_and(|run| run.units.none_live())
            {
                q.largest_admitted_output = 0
            }
            *remaining = remaining.saturating_sub(1);
            return Some(action);
        }
        let tile = unit.native_tile();
        let histogram_only = unit.histogram_only();
        let raw_band = match unit.kind {
            UnitKind::Native {
                output:
                    rg_plan::NativeOutput::Band {
                        pool, sample_type, ..
                    },
                ..
            } => Some((pool, sample_type)),
            _ => None,
        };
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        let analyzing = matches!(run.analytics, Analytics::Analysis(_));
        let mut strip = tile
            .filter(|_| !histogram_only)
            .map(|_| self.take_strip_buf(out_size));
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        if analyzing {
            strip = Some(self.take_strip_buf(out_size));
        }
        let mut fragment = Vec::new();
        let out = match strip.as_mut() {
            Some(data) => data.bytes_mut(),
            None if histogram_only => &mut [][..],
            None => {
                fragment = self.take_frag_buf(out_size);
                fragment.as_mut_slice()
            }
        };
        self.arena.charge(out_size);
        let q = self.query.as_ref()?;
        let run = q.phase.run()?;
        let evaluated = (|| -> Result<_, rg_kernel::SampleError> {
            let (plan, analytics) = (&run.plan, &run.analytics);
            let unit = &plan.units[unit_id.0 as usize];
            let w = unit.output_rect.width() as usize;
            let h = unit.output_rect.height() as usize;
            let bpp = q.output.format.bytes_per_pixel();

            debug_assert_eq!(out.len(), unit.output_bytes(q.output.format));
            let ramp = (q.output.format == PixelFormat::Rgba8).then(|| {
                q.output
                    .ramp
                    .unwrap_or_else(|| ColorRamp::grayscale(0.0, 1.0))
            });
            let clip = tile
                .filter(|_| raw_band.is_none())
                .and_then(|t| analytics.native().map(|h| &h.masks[t.tile_id as usize]));
            let mut unit_sketch = clip
                .filter(|m| !matches!(m, ClipMask::Empty))
                .map(|_| DdSketch::new());
            let mut unit_hist = q
                .output
                .histogram
                .filter(|_| raw_band.is_none())
                .filter(|_| !matches!(clip, Some(ClipMask::Empty)))
                .map(|(lo, hi, bins)| Histogram::new(lo, hi, bins));

            // Populate one frame register for the entire fill. All output packers,
            // clip-masked reductions and validity observers below consume it normally.
            let fill_reg = match unit.kind {
                UnitKind::Fill {
                    fill: rg_expr::Prune::Const(value),
                    ..
                } => {
                    self.frame.f[0].0.fill(value);
                    self.frame.s[0] = rg_core::Summary::AllValid;
                    Some(0)
                }
                UnitKind::Fill {
                    fill: rg_expr::Prune::Nodata,
                    ..
                } => {
                    self.frame.s[0] = rg_core::Summary::NoneValid;
                    Some(0)
                }
                _ => None,
            };

            // Display-only fusion. Camera analytics consume fused bytes below.
            let r32ui_only = q.output.format == PixelFormat::R32ui
                && unit_hist.is_none()
                && unit_sketch.is_none()
                && !histogram_only;
            let scalar = q.program.scalar(usize::from(unit.scene.0));
            let fused = scalar
                .filter(|_| r32ui_only && fill_reg.is_none())
                .and_then(rg_kernel::R32uiPlan::compile);
            // A sketch exists exactly for camera units with a non-empty clip mask.
            let camera_hist = unit_sketch.is_some();
            debug_assert!(!histogram_only || camera_hist);
            let mut evaluated_lanes = 0u64;
            let mut evaluate = |views: &[RowView<'_>],
                                x0: usize,
                                opacity: &[f32],
                                row: &mut [u8]|
             -> Result<(), rg_kernel::SampleError> {
                if fill_reg.is_none() {
                    evaluated_lanes += (row.len() / bpp) as u64;
                }
                if opacity.is_empty()
                    && fused.as_ref().is_some_and(|p| {
                        p.write_row(views, x0, row) == rg_kernel::WriteRowOutcome::Written
                    })
                {
                    return Ok(());
                }
                for (chunk, dst) in row.chunks_mut(LANES * bpp).enumerate() {
                    let len = dst.len() / bpp;
                    let cx0 = x0 + chunk * LANES;
                    // Empty without source alpha.
                    let alpha = opacity.get(chunk * LANES..chunk * LANES + len);
                    match &q.program {
                        QueryProgram::Scalar(_)
                        | QueryProgram::SceneScalar(_)
                        | QueryProgram::Composite { .. } => {
                            let reg = match fill_reg {
                                Some(reg) => reg,
                                None => self.frame.eval_chunk(
                                    scalar.expect("validated scalar scene"),
                                    views,
                                    cx0,
                                    len,
                                )?,
                            };
                            if let Some(alpha) = alpha {
                                mask_transparent(&mut self.frame, reg, alpha);
                            }
                            if let Some(hist) = &mut unit_hist {
                                self.frame.accumulate_histogram(reg, len, hist);
                            }
                            match q.output.format {
                                PixelFormat::Rgba8 => {
                                    self.frame.pack_rgba8(reg, len, ramp.as_ref().unwrap(), dst)
                                }
                                PixelFormat::R32ui => self.frame.pack_r32ui(reg, len, dst),
                                PixelFormat::F32 => self.frame.pack_f32(reg, len, dst),
                            }
                        }
                        QueryProgram::Rgb { stretch, .. }
                        | QueryProgram::SceneRgb { stretch, .. } => {
                            let programs = q
                                .program
                                .rgb_at(usize::from(unit.scene.0))
                                .expect("validated RGB scene");
                            let reg_r = self.frame.eval_chunk(&programs[0], views, cx0, len)?;
                            let (r_f, r_m, r_s) = (
                                self.frame.f[reg_r],
                                self.frame.m[reg_r],
                                self.frame.s[reg_r],
                            );
                            let reg_g = self.frame.eval_chunk(&programs[1], views, cx0, len)?;
                            let (g_f, g_m, g_s) = (
                                self.frame.f[reg_g],
                                self.frame.m[reg_g],
                                self.frame.s[reg_g],
                            );
                            let reg_b = self.frame.eval_chunk(&programs[2], views, cx0, len)?;
                            let (b_f, b_m, b_s) = (
                                self.frame.f[reg_b],
                                self.frame.m[reg_b],
                                self.frame.s[reg_b],
                            );
                            pack_rgb_rgba8(
                                &r_f, &r_m, r_s, &g_f, &g_m, g_s, &b_f, &b_m, b_s, len, stretch,
                                dst,
                            );
                        }
                        #[cfg(feature = "stencils")]
                        QueryProgram::Spatial(_) => unreachable!("spatial unit handled by stencil executor"),
                    }
                    if let (PixelFormat::Rgba8, Some(alpha)) = (q.output.format, alpha) {
                        rg_kernel::apply_opacity(dst, alpha);
                    }
                }
                Ok(())
            };

            // The alpha of an input that the expression never reads cannot hide its result.
            let companion = |d: &rg_plan::BlockDep| d.role != rg_plan::DepRole::Value;
            let mut read = Vec::new();
            let deps = if unit.deps.iter().any(companion) {
                read.extend(unit.deps.iter().copied().filter(|d| {
                    !matches!(d.role, rg_plan::DepRole::Alpha { .. })
                        || q.program.reads(usize::from(unit.scene.0), d.input_idx)
                }));
                &read
            } else {
                &unit.deps
            };
            let companions = deps.iter().any(companion);
            let mut opacity = Vec::new();
            let aligned = |slots: usize| -> Vec<_> {
                (0..if companions { slots } else { 0 })
                    .map(|_| InputWindow::new(w, 1))
                    .collect()
            };
            if let Some((_, sample)) = raw_band {
                let dep = &unit.deps[0];
                let spec = BlockRows::spec(&self.blocks, &dep.block);
                let bytes = sample.bytes_per_sample();
                for (y, dst) in out.chunks_exact_mut(w * bytes).enumerate() {
                    let y = dep.row_start + y as u32;
                    let band = self
                        .blocks
                        .plane_rows(&dep.block, y..y + 1, dep.band_offset, spec);
                    let stride = usize::from(band.stride) * bytes;
                    let offset = band.byte_offset(dep.tile_x_off as usize, bytes);
                    let row = band.bytes;
                    if stride == bytes
                        && (bytes == 1 || spec.byte_order == rg_core::ByteOrder::Little)
                    {
                        dst.copy_from_slice(&row[offset..offset + w * bytes]);
                    } else {
                        for (x, pixel) in dst.chunks_exact_mut(bytes).enumerate() {
                            let start = offset + x * stride;
                            pixel.copy_from_slice(&row[start..start + bytes]);
                            if spec.byte_order == rg_core::ByteOrder::Big {
                                pixel.reverse();
                            }
                        }
                    }
                }
            } else if let (PlanKind::Reprojected(meta), UnitKind::Warped(warps)) =
                (&plan.kind, &unit.kind)
            {
                warped_rows(
                    &self.blocks,
                    deps,
                    meta,
                    warps,
                    unit.output_rect,
                    q.resample,
                    #[cfg(feature = "contours")]
                    analyzing,
                    &mut self.warp_u_scratch,
                    &mut self.warp_v_scratch,
                    &mut self.native_stats,
                    |y, views, alpha| {
                        let row = &mut out[y * w * bpp..(y + 1) * w * bpp];
                        evaluate(views, 0, alpha.unwrap_or(&[]), row)
                    },
                )?;
            } else if let Some(clip) = clip.filter(|_| camera_hist) {
                // A mosaic scene's slots can alias one physical binding, which the
                // query's deduplicated input list holds only once: size by slot index,
                // program arity and the scene's declared logical bindings so mirrored
                // band slots never index out of bounds.
                let scene =
                    tile.map(|t| analytics.native().map_or(0, |h| h.group(t.tile_id) as u32));
                let declared_slots =
                    scene.map_or(0, |s| self.residency.bands().declared_inputs(q.id, s));
                let slots = deps
                    .iter()
                    .map(|d| d.input_idx as usize + 1)
                    .max()
                    .unwrap_or(0)
                    .max(q.inputs.len())
                    .max(q.program.max_inputs(usize::from(unit.scene.0)))
                    .max(declared_slots);
                let needs_mirrors =
                    !companions && fill_reg.is_none() && histogram_only && deps.len() < slots;
                // Evicting an unrelated warm pool also advances the generation.
                // An installed scene for this query still owns its mirrors.
                let stale_mirrors = needs_mirrors
                    && declared_slots == 0
                    && q.residency_gen != self.residency.generation();
                if stale_mirrors {
                    unit_sketch = None;
                    unit_hist = None;
                } else {
                    let sketch = unit_sketch.as_mut().expect("camera analytics unit");
                    // Native camera analytics: count only the clip mask's visible pixel
                    // centres, one row at a time in left-to-right order, so each strip's
                    // fixed-bin f64 sum is independent of how its bytes arrived. The
                    // sketch and its moments are integer accumulators and need no order.
                    let mut strip_hist =
                        rg_kernel::HistogramStrip::with_sketch(sketch, unit_hist.as_mut());
                    let program = scalar.expect("camera histograms are scalar-only");
                    let fused_camera = if fill_reg.is_none()
                        && (histogram_only || q.output.format == PixelFormat::R32ui)
                    {
                        rg_kernel::R32uiPlan::compile(program)
                    } else {
                        None
                    };
                    let raw_deps: &[_] = if companions { &[] } else { deps };
                    let dep_specs: Vec<_> = raw_deps
                        .iter()
                        .map(|dep| BlockRows::spec(&self.blocks, &dep.block))
                        .collect();
                    let mut scratch = if histogram_only && fused_camera.is_some() {
                        vec![0; w * 4]
                    } else {
                        Vec::new()
                    };
                    let mut windows = aligned(slots);
                    let mut physical = vec![RowView::Invalid; if companions { 0 } else { slots }];
                    let mut mirrored = if needs_mirrors {
                        self.residency.bands().analytics_rows(
                            q.id,
                            scene.unwrap_or(0),
                            tile.unwrap(),
                            deps,
                        )
                    } else {
                        Vec::new()
                    };
                    let mut masked = Vec::with_capacity(windows.len());
                    for local_y in 0..h {
                        let full = [0..w as u32];
                        let mut spans = match clip {
                            ClipMask::Rows(rows) => {
                                rows.row(unit.output_rect.y0 as usize + local_y)
                            }
                            ClipMask::Empty => &[],
                            ClipMask::Full => &full[..],
                        };
                        if histogram_only && spans.is_empty() {
                            continue;
                        }
                        for (dep, &spec) in raw_deps.iter().zip(&dep_specs) {
                            let row = dep.row_start + local_y as u32;
                            let mut band = self.blocks.plane_rows(
                                &dep.block,
                                row..row + 1,
                                dep.band_offset,
                                spec,
                            );
                            band.bytes = &band.bytes[dep.tile_x_off as usize
                                * usize::from(band.stride)
                                * spec.bytes_per_sample()..];
                            physical[dep.input_idx as usize] =
                                band.view(spec.sample_type, spec.byte_order, spec.nodata);
                        }
                        let row_views = if companions {
                            read_aligned(&mut windows, &self.blocks, deps, local_y)?;
                            row_opacity(&windows, &mut opacity);
                            masked.extend(windows.iter().map(InputWindow::view));
                            &masked
                        } else if !mirrored.is_empty() {
                            masked.extend_from_slice(&physical);
                            for input in &mut mirrored {
                                if let Some(view) = masked.get_mut(input.slot) {
                                    *view = input.view(unit.output_rect.y0 + local_y as u32);
                                }
                            }
                            &masked
                        } else {
                            &physical
                        };
                        let row_out_base = local_y * w * bpp;
                        if let Some(plan) = fused_camera.as_ref().filter(|_| opacity.is_empty()) {
                            let row = if histogram_only {
                                &mut scratch[..]
                            } else {
                                &mut out[row_out_base..row_out_base + w * 4]
                            };
                            let writes = if histogram_only { spans } else { &full };
                            if let Some(lanes) = write_camera_row(plan, row_views, writes, row) {
                                evaluated_lanes += lanes;
                                for span in spans {
                                    let start = span.start as usize;
                                    let end = (span.end as usize).min(w);
                                    if start < end {
                                        strip_hist.accumulate_r32ui_bytes(&row[start * 4..end * 4]);
                                    }
                                }
                                masked = reset_views(masked);
                                continue;
                            }
                        }
                        let mut x = 0usize;
                        while x < w {
                            let end = (x + LANES).min(w);
                            while spans.first().is_some_and(|s| s.end as usize <= x) {
                                spans = &spans[1..];
                            }
                            if histogram_only
                                && spans.first().is_none_or(|s| s.start as usize >= end)
                            {
                                x = end;
                                continue;
                            }
                            let len = end - x;
                            if fill_reg.is_none() {
                                evaluated_lanes += len as u64;
                            }
                            let reg = match fill_reg {
                                Some(reg) => reg,
                                None => self.frame.eval_chunk(program, row_views, x, len)?,
                            };
                            if let Some(alpha) = opacity.get(x..end) {
                                mask_transparent(&mut self.frame, reg, alpha);
                            }
                            let ranges =
                                spans
                                    .iter()
                                    .take_while(|s| (s.start as usize) < end)
                                    .map(|s| {
                                        (s.start as usize).saturating_sub(x)
                                            ..(s.end as usize).min(end) - x
                                    });
                            if histogram_only {
                                for span in ranges {
                                    strip_hist.accumulate(&self.frame, reg, span.start, span.end);
                                }
                                x = end;
                                continue;
                            }
                            let dst = &mut out[row_out_base + x * bpp..row_out_base + end * bpp];
                            match q.output.format {
                                PixelFormat::R32ui => {
                                    strip_hist.pack_r32ui(&self.frame, reg, len, ranges, dst);
                                }
                                format => {
                                    for span in ranges {
                                        strip_hist.accumulate(
                                            &self.frame,
                                            reg,
                                            span.start,
                                            span.end,
                                        );
                                    }
                                    match format {
                                        PixelFormat::Rgba8 => self.frame.pack_rgba8(
                                            reg,
                                            len,
                                            ramp.as_ref().unwrap(),
                                            dst,
                                        ),
                                        PixelFormat::F32 => self.frame.pack_f32(reg, len, dst),
                                        PixelFormat::R32ui => unreachable!(),
                                    }
                                }
                            }
                            x = end;
                        }
                        masked = reset_views(masked);
                        if !histogram_only
                            && q.output.format == PixelFormat::Rgba8
                            && !opacity.is_empty()
                        {
                            rg_kernel::apply_opacity(
                                &mut out[row_out_base..row_out_base + w * 4],
                                &opacity,
                            );
                        }
                    }
                    strip_hist.finish();
                }
            } else {
                debug_assert!(!matches!(unit.kind, UnitKind::Warped(_)));
                let tile_x = deps.first().map_or(0, |dep| dep.tile_x_off as usize);
                // A mosaic scene's slots can alias one physical binding, which the
                // query's deduplicated input list holds only once: size by slot index.
                let slots = deps
                    .iter()
                    .map(|d| d.input_idx as usize + 1)
                    .max()
                    .unwrap_or(0)
                    .max(q.inputs.len());
                let mut row_views = vec![RowView::Invalid; slots];
                let mut windows = aligned(slots);
                // Full-width unmasked strips can bind contiguous rows once.
                let full_width = !companions
                    && fused.is_some()
                    && deps.iter().all(|dep| {
                        dep.tile_x_off == 0
                            && BlockRows::spec(&self.blocks, &dep.block).width as usize == w
                    });
                let rows = if full_width { h } else { 1 };
                for y in (0..h).step_by(rows.max(1)) {
                    let dst = &mut out[y * w * bpp..(y + rows) * w * bpp];
                    if companions {
                        read_aligned(&mut windows, &self.blocks, deps, y)?;
                        row_opacity(&windows, &mut opacity);
                        row_views.clear();
                        row_views.extend(windows.iter().map(InputWindow::view));
                        evaluate(&row_views, 0, &opacity, dst)?;
                        row_views = reset_views(row_views);
                        continue;
                    }
                    for dep in deps {
                        let spec = BlockRows::spec(&self.blocks, &dep.block);
                        let first = dep.row_start + y as u32;
                        row_views[dep.input_idx as usize] = self
                            .blocks
                            .plane_rows(
                                &dep.block,
                                first..first + rows as u32,
                                dep.band_offset,
                                spec,
                            )
                            .view(spec.sample_type, spec.byte_order, spec.nodata);
                    }

                    evaluate(&row_views, tile_x, &[], dst)?;
                }
            }

            self.native_stats.evaluated_lanes += evaluated_lanes;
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
            Ok((
                q.id,
                unit.output_rect,
                q.output.format,
                deps_keys,
                unit_hist,
                unit_sketch,
            ))
        })();
        let (qid, out_rect, format, deps_keys, unit_hist, unit_sketch) = match evaluated {
            Ok(result) => result,
            Err(err) => {
                self.arena.release(out_size);
                return Some(self.fail_query(err.into()));
            }
        };

        self.complete_unit(unit_pos, deps_keys);
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        if let Analytics::Analysis(port) = &mut self.query.as_mut()?.phase.run_mut()?.analytics {
            let mut data = strip.expect("aligned analysis output");
            let result = port.push(out_rect, data.f32_values());
            self.arena.release(out_size);
            self.recycle_strip(data);
            *remaining = remaining.saturating_sub(out_rect.area());
            return Some(match result {
                Ok(()) => Action::Yield,
                Err(err) => self.fail_query(err),
            });
        }

        if let Some(q) = self.query.as_mut() {
            let none_live = q.phase.run().is_some_and(|run| run.units.none_live());
            if none_live {
                q.largest_admitted_output = 0;
            }
            q.stats.units_emitted += u32::from(!histogram_only);
            let strips_left =
                tile.and_then(|t| q.phase.run().map(|r| r.units.strips_left(t.tile_id)));
            let analytics = q.phase.run_mut().map(|run| &mut run.analytics);
            if let (Some(Analytics::Native(native)), Some(t), Some(strips_left)) =
                (analytics, tile, strips_left)
            {
                if let Some(sketch) = unit_sketch {
                    native.add_strip(
                        t,
                        out_rect.y0,
                        TileAnalytics {
                            histogram: unit_hist,
                            sketch,
                        },
                        strips_left,
                    );
                } else if q.residency_gen != self.residency.generation() {
                    native.invalidate();
                }
            } else if let (Some(h), Some(run)) = (unit_hist, q.phase.run_mut()) {
                run.analytics.record_partial(unit_id, h);
            }
            if !histogram_only && q.stats.first_emit_at_block_bytes.is_none() {
                q.stats.first_emit_at_block_bytes = Some(q.stats.bytes_ingested_blocks);
                q.stats.timeline.first_emit_ms = Self::since(self.clock_ms, q.submitted_ms);
            }
        }

        if histogram_only {
            *remaining = remaining.saturating_sub(out_rect.area());
            return Some(Action::Yield);
        }
        let token = self.alloc_frag_token();
        self.unreleased_frags.insert(token, out_size);
        if let (Some(tile), Some(data)) = (tile, strip) {
            if let Some((pool, sample)) = raw_band {
                self.native_stats.strips += 1;
                self.native_stats.rows += u64::from(out_rect.height());
                return Some(Action::NativeBandStrip {
                    query: qid,
                    pool,
                    tile,
                    row_start: out_rect.y0,
                    row_count: out_rect.height(),
                    dtype: crate::gpu_layer::native_type(sample).unwrap().0,
                    data,
                    token,
                });
            }
            let q = self.query.as_mut()?;
            if let Some(run) = q.phase.run_mut()
                && let (Some(f), plan) = (&mut run.frontier, &run.plan)
            {
                let t = tile.tile_id as usize;
                let skipped = f.observe(t, out_rect, &data, plan, &run.units);
                if let Some((scene, spec, invalid)) = f.completed(t, &run.units)
                    && let Some(program) = q.program.scalar(scene)
                {
                    self.validity.insert(
                        &run.scenes[scene].inputs,
                        program,
                        spec.coord(),
                        invalid,
                    );
                }
                let released = f.take_released();
                self.release_units(released);
                if !skipped.is_empty() {
                    self.skip_units(skipped);
                }
            }
            self.native_stats.strips += 1;
            self.native_stats.rows += u64::from(out_rect.height());
            return Some(Action::NativeStrip {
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
            });
        }
        Some(Action::Emit {
            query: qid,
            rect: out_rect,
            format,
            data: fragment,
            token,
        })
    }
}

/// Bounds of pixels that cannot certify opaque coverage over a lower tile.
pub(super) fn invalid_bounds(r: Rect, data: &[u8], format: PixelFormat) -> Option<Rect> {
    let width = r.width() as usize;
    let mut invalid: Option<Rect> = None;
    for (dy, row) in data.chunks_exact(width * 4).enumerate() {
        let mut bad = row
            .chunks_exact(4)
            .enumerate()
            .filter(|(_, p)| match format {
                PixelFormat::R32ui => **p == rg_core::r32ui::NODATA.to_le_bytes(),
                PixelFormat::Rgba8 => p[3] < 255,
                PixelFormat::F32 => false,
            });
        let Some((first, _)) = bad.next() else {
            continue;
        };
        let last = bad.next_back().map_or(first, |(x, _)| x);
        let y = r.y0 + dy as u32;
        let (x0, x1) = (r.x0 + first as u32, r.x0 + last as u32 + 1);
        let b = invalid.get_or_insert(Rect::new(x0, y, x1, y + 1));
        *b = Rect::new(b.x0.min(x0), b.y0.min(y), b.x1.max(x1), b.y1.max(y + 1));
    }
    invalid
}

/// Scratch for one warped input, or a single row on the aligned companion path.
struct InputWindow {
    samples: SourceWindow,
    alpha: Option<Vec<f32>>,
}

impl InputWindow {
    fn new(width: usize, height: usize) -> Self {
        Self {
            samples: SourceWindow::new(0, 0, width, height),
            alpha: None,
        }
    }
    fn view(&self) -> RowView<'_> {
        RowView::ResampledF32 {
            values: &self.samples.values,
            valid: &self.samples.valid,
        }
    }

    fn read_point(
        &mut self,
        blocks: &BlockStore,
        deps: &[rg_plan::BlockDep],
        src: Rect,
        u: f32,
        v: f32,
    ) -> Result<(), rg_kernel::SampleError> {
        // One neighbor on either side covers all bilinear taps.
        // Slide inward at edges to retain the kernel's edge clamping.
        let win = &mut self.samples;
        let (sw, sh) = (win.width as u32, win.height as u32);
        let dx = (u as u32).saturating_sub(1).min(src.width() - sw);
        let dy = (v as u32).saturating_sub(1).min(src.height() - sh);
        win.src_x0 = dx as i32;
        win.src_y0 = dy as i32;
        win.valid.fill(0);
        if let Some(alpha) = &mut self.alpha {
            alpha.fill(1.);
        }
        let (sx, sy) = (src.x0 + dx, src.y0 + dy);
        let taps = Rect::new(sx, sy, sx + sw, sy + sh);
        for dep in deps {
            self.read(blocks, dep, taps)?;
        }
        Ok(())
    }

    // register_input emits each tile's value first, then its mask and alpha.
    // Sparse tiles have no entries and retain the initial zero validity, which
    // hides nothing by itself: their opacity stays one.
    fn read(
        &mut self,
        blocks: &BlockStore,
        dep: &rg_plan::BlockDep,
        rect: Rect,
    ) -> Result<(), rg_kernel::SampleError> {
        use rg_plan::DepRole;
        let spec = BlockRows::spec(blocks, &dep.block);
        let (bx, by) = (dep.block_origin_x, dep.block_origin_y);
        let Some(area) = rect.intersect(Rect::new(
            bx,
            by,
            bx.saturating_add(spec.width),
            by.saturating_add(spec.height),
        )) else {
            return Ok(());
        };
        let win = &mut self.samples;
        if matches!(dep.role, DepRole::Alpha { .. }) && self.alpha.is_none() {
            self.alpha = Some(vec![1.; win.values.len()]);
        }
        for sy in area.y0..area.y1 {
            let row = sy - by;
            let band = blocks.plane_rows(&dep.block, row..row + 1, dep.band_offset, spec);
            let start = (sy - rect.y0) as usize * win.width;
            for sx in area.x0..area.x1 {
                let raw = band.decode((sx - bx) as usize, spec.sample_type, spec.byte_order)?;
                let i = start + (sx - rect.x0) as usize;
                match dep.role {
                    DepRole::Value => {
                        win.values[i] = raw as f32;
                        win.valid[i] =
                            if rg_kernel::nodata_matches(spec.sample_type, spec.nodata, raw) {
                                0
                            } else {
                                255
                            };
                    }
                    DepRole::ValidityMask => {
                        if !raw.is_finite() || raw <= 0. {
                            win.valid[i] = 0;
                        }
                    }
                    DepRole::Alpha { associated } => {
                        let a = rg_kernel::source_opacity(raw, spec.sample_type);
                        self.alpha.as_mut().unwrap()[i] = a;
                        if associated && a > 0. {
                            win.values[i] /= a;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Invalidate the evaluated lanes that source alpha hides, before statistics or
/// packing sees them. Inspection reports exactly these samples as invalid.
fn mask_transparent(frame: &mut Frame, reg: usize, opacity: &[f32]) {
    let mask = &mut frame.m[reg];
    match frame.s[reg] {
        rg_core::Summary::NoneValid => return,
        rg_core::Summary::AllValid => mask.0.fill(0xFF),
        rg_core::Summary::Mixed => {}
    }
    for (m, &a) in mask.0.iter_mut().zip(opacity) {
        if inspect::transparent(a) {
            *m = 0;
        }
    }
    frame.s[reg] = rg_core::Summary::from_mask(mask, opacity.len());
}

// Shared alpha accompanies each color channel. Take the intersection once,
// so repeated bindings never multiply the source opacity by itself.
// Leaves `scratch` empty when no input carries alpha.
fn row_opacity(windows: &[InputWindow], scratch: &mut Vec<f32>) {
    scratch.clear();
    let mut alphas = windows.iter().filter_map(|win| win.alpha.as_deref());
    let Some(first) = alphas.next() else {
        return;
    };
    scratch.extend_from_slice(first);
    for alpha in alphas {
        for (a, &b) in scratch.iter_mut().zip(alpha) {
            *a = a.min(b);
        }
    }
}

// End the row borrow while retaining the allocation via Vec's in-place collect.
fn reset_views(mut views: Vec<RowView<'_>>) -> Vec<RowView<'static>> {
    let capacity = views.capacity();
    views.clear();
    let empty: Vec<_> = views.into_iter().map(|_| RowView::Invalid).collect();
    debug_assert_eq!(empty.capacity(), capacity);
    empty
}

fn read_aligned(
    windows: &mut [InputWindow],
    blocks: &BlockStore,
    deps: &[rg_plan::BlockDep],
    y: usize,
) -> Result<(), rg_kernel::SampleError> {
    for dep in deps {
        let window = &mut windows[dep.input_idx as usize];
        let x = dep.block_origin_x + dep.tile_x_off;
        let row = dep.block_origin_y + dep.row_start + y as u32;
        window.read(
            blocks,
            dep,
            Rect::new(x, row, x + window.samples.width as u32, row + 1),
        )?;
    }
    Ok(())
}

/// Sample inputs onto one output patch before running either expression.
#[allow(clippy::too_many_arguments)]
pub(super) fn warped_rows(
    blocks: &BlockStore,
    deps: &[rg_plan::BlockDep],
    meta: &rg_plan::ReprojPlanMeta,
    warps: &[rg_plan::UnitInputWarp],
    rect: Rect,
    resample: ResampleMode,
    #[cfg(feature = "contours")] vector: bool,
    u_scratch: &mut Vec<f32>,
    v_scratch: &mut Vec<f32>,
    stats: &mut NativeStats,
    mut visit: impl FnMut(usize, &[RowView<'_>], Option<&[f32]>) -> Result<(), rg_kernel::SampleError>,
) -> Result<(), rg_kernel::SampleError> {
    let (w, h) = (rect.width() as usize, rect.height() as usize);
    // Keep dense patches on the bulk path. Without overviews even one
    // vector row can span the entire source (e.g. a rotated grid).
    #[cfg(not(feature = "contours"))]
    let vector = false;
    // At most four taps per output pixel, even for bilinear interpolation.
    let point_sample = |src: Rect| vector && src.area() > 4 * rect.area();
    let mut windows: Vec<_> = warps
        .iter()
        .map(|warp| {
            let src = warp.src_rect;
            let limit = if point_sample(src) { 3 } else { u32::MAX };
            InputWindow::new(
                src.width().min(limit) as usize,
                src.height().min(limit) as usize,
            )
        })
        .collect();
    for dep in deps {
        let i = usize::from(dep.input_idx);
        if !point_sample(warps[i].src_rect) {
            windows[i].read(blocks, dep, warps[i].src_rect)?;
        } else if matches!(dep.role, rg_plan::DepRole::Alpha { .. }) && windows[i].alpha.is_none() {
            windows[i].alpha = Some(vec![1.; windows[i].samples.values.len()]);
        }
    }

    // Compute on-the-fly (u, v) grids for this patch (`w * h` pixels), once per
    // bit-identical (grid, CRS, window origin). Values, masks and alpha stay per input.
    let patch_px = w * h;
    let mut keys: Vec<Option<(usize, [u32; 2])>> = Vec::with_capacity(warps.len());
    let uv_slot: Vec<usize> = warps
        .iter()
        .map(|warp| {
            let key = (!warp.src_rect.is_empty()).then(|| {
                (
                    meta.uv_class(usize::from(warp.input_idx)),
                    [warp.src_rect.x0, warp.src_rect.y0],
                )
            });
            keys.iter().position(|&k| k == key).unwrap_or_else(|| {
                keys.push(key);
                keys.len() - 1
            })
        })
        .collect();
    let total_uv = patch_px * keys.len();
    u_scratch.resize(total_uv, f32::NAN);
    v_scratch.resize(total_uv, f32::NAN);

    for (slot, key) in keys.iter().enumerate() {
        let u_slice = &mut u_scratch[slot * patch_px..(slot + 1) * patch_px];
        let v_slice = &mut v_scratch[slot * patch_px..(slot + 1) * patch_px];
        u_slice.fill(f32::NAN);
        v_slice.fill(f32::NAN);
        let Some((class, origin)) = *key else {
            continue;
        };
        stats.warp_calls += 1;
        stats.warp_px += patch_px as u64;
        let (_, points) = meta.fill_patch(class, rect, origin, u_slice, v_slice);
        stats.proj_points += points;
    }

    let mut resampled_f: Vec<Vec<f32>> = vec![vec![0.0; w]; warps.len()];
    let mut resampled_m: Vec<Vec<u8>> = vec![vec![0; w]; warps.len()];

    let mut opacity = windows
        .iter()
        .any(|win| win.alpha.is_some())
        .then(|| vec![1.; w]);
    let mut alpha_row = vec![0.; if opacity.is_some() { w } else { 0 }];
    for local_y in 0..h {
        if let Some(a) = &mut opacity {
            a.fill(1.);
        }
        let row_off = local_y * w;
        for i in 0..warps.len() {
            let base = uv_slot[i] * patch_px + row_off;
            let src = warps[i].src_rect;
            let window = &mut windows[i];
            let u = &u_scratch[base..base + w];
            let v = &v_scratch[base..base + w];
            let mut sample = |window: &InputWindow, x: usize, end: usize| {
                window.samples.resample_with_alpha(
                    resample,
                    &u[x..end],
                    &v[x..end],
                    &mut resampled_f[i][x..end],
                    &mut resampled_m[i][x..end],
                    window.alpha.as_deref().map(|a| (a, &mut alpha_row[x..end])),
                );
            };
            if point_sample(src) {
                // Reprojected planning registers tiles in input order.
                let start = deps.partition_point(|d| usize::from(d.input_idx) < i);
                let end = deps.partition_point(|d| usize::from(d.input_idx) <= i);
                for x in 0..w {
                    window.read_point(blocks, &deps[start..end], src, u[x], v[x])?;
                    sample(window, x, x + 1);
                }
            } else {
                sample(window, 0, w);
            }
            if window.alpha.is_some() {
                for (a, &b) in opacity.as_mut().unwrap().iter_mut().zip(&alpha_row) {
                    *a = f32::min(*a, b);
                }
            }
        }
        let row_views: Vec<RowView<'_>> = (0..warps.len())
            .map(|i| RowView::ResampledF32 {
                values: &resampled_f[i],
                valid: &resampled_m[i],
            })
            .collect();

        visit(local_y, &row_views, opacity.as_deref())?;
    }
    Ok(())
}

/// Stage the entire row before committing analytics or lane counts. On fallback
/// the VM replays the row, overwriting any partial display output.
fn write_camera_row(
    plan: &rg_kernel::R32uiPlan,
    views: &[RowView<'_>],
    spans: &[std::ops::Range<u32>],
    row: &mut [u8],
) -> Option<u64> {
    let mut lanes = 0;
    for span in spans {
        let start = span.start as usize;
        let end = (span.end as usize).min(row.len() / 4);
        if start < end {
            if plan.write_row(views, start, &mut row[start * 4..end * 4])
                == rg_kernel::WriteRowOutcome::FallbackToVm
            {
                return None;
            }
            lanes += (end - start) as u64;
        }
    }
    Some(lanes)
}

#[test]
fn late_camera_fallback_discards_staged_lane_count() {
    let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
    let plan = rg_kernel::R32uiPlan::compile(&program).unwrap();
    // Only the first span fits the loader. A partial write must never commit.
    let views = [RowView::ResampledF32 {
        values: &[1.0],
        valid: &[255],
    }];
    let mut row = [0; 12];
    assert_eq!(
        write_camera_row(&plan, &views, &[0..1, 2..3], &mut row),
        None
    );
    assert_ne!(&row[..4], &[0; 4]);
    assert_eq!(&row[8..], &[0; 4]);
}

#[cfg(test)]
mod validity_tests;

#[cfg(test)]
mod series_companion_tests;

#[cfg(test)]
mod scalar_alpha_tests;
