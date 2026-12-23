//! Bounded streaming row-ring executor for spatial stencil expressions (`#63`).
//!
//! Evaluates `UnitKind::Stencil` units row-by-row over circular producer rings
//! of height `2 * required_halo + 1`, honoring `WorkBudget` via a resumable
//! [`StencilCursor`], charging/releasing arena scratch cleanly on completion,
//! cancellation, failure, or supersession, and leaving the pointwise execution
//! path completely untouched.

use std::collections::BTreeSet;
use std::sync::Arc;

use rg_core::{LANES, PixelFormat, Rect, Summary, UnitId};
use rg_expr::{SpatialProgram, StageId, StageInput, StageKind, Stencil};
use rg_georef::{NativeTileSpec, SpacingModel, resolve_spacing};
use rg_kernel::focal::{
    PlaneScratch, Radius, SpatialOp, TerrainSpacing, WindowStat, eval_slope_aspect_per_row,
    mask_to_nan_plane, nan_to_mask_plane,
};
use rg_kernel::speckle::{Looks, SpeckleScratch, eval_gamma_map_with_scratch, eval_lee_with_scratch};
use rg_kernel::terrain::{eval_roughness, eval_tpi, eval_tri};
use rg_kernel::{ColorRamp, DdSketch, Frame, Histogram, RowView, Validity};
use rg_plan::{BlockDep, DepRole, StencilOutput, UnitKind};

use crate::blocks::{BlockRows, BlockStore};
use crate::native::StripData;
use crate::{Action, Analytics, ClipMask, Engine, ExecError, QueryProgram, TileAnalytics};

/// Circular row buffer holding at most `capacity` (`2 * required_halo + 1`) consecutive
/// global rows of a single stage's output (`f32` values + `u8` validity mask).
struct RowRing {
    width: usize,
    capacity: usize,
    next_row: Option<i64>,
    filled: usize,
    values: Vec<f32>,
    valid: Vec<u8>,
}

impl RowRing {
    fn new(width: usize, capacity: usize) -> Self {
        let capacity = capacity.max(1);
        let len = width.saturating_mul(capacity);
        Self {
            width,
            capacity,
            next_row: None,
            filled: 0,
            values: vec![0.0; len],
            valid: vec![0; len],
        }
    }

    #[inline]
    fn slot(&self, global_y: i64) -> usize {
        global_y.rem_euclid(self.capacity as i64) as usize
    }

    #[inline]
    fn contains(&self, global_y: i64) -> bool {
        if let Some(nr) = self.next_row {
            global_y < nr && global_y >= nr - self.filled as i64
        } else {
            false
        }
    }

    #[inline]
    fn row(&self, global_y: i64) -> (&[f32], &[u8]) {
        debug_assert!(self.contains(global_y));
        let base = self.slot(global_y) * self.width;
        (
            &self.values[base..base + self.width],
            &self.valid[base..base + self.width],
        )
    }

    #[inline]
    fn row_mut(&mut self, global_y: i64) -> (&mut [f32], &mut [u8]) {
        let base = self.slot(global_y) * self.width;
        (
            &mut self.values[base..base + self.width],
            &mut self.valid[base..base + self.width],
        )
    }
}

/// Reusable streaming scratch owned by an active [`StencilCursor`].
struct StencilScratch {
    rings: Vec<RowRing>,
    /// Reusable per-local-input row buffers for pointwise stages reading physical bands.
    band_vals: Vec<Vec<f32>>,
    band_valid: Vec<Vec<u8>>,
    /// Per stage, whether it reads each band at its own pixel, directly or through other
    /// pointwise stages, and the band has source alpha. Empty without alpha.
    alpha_bands: Vec<[bool; 256]>,
    /// Reusable per-row flags of pixels that source alpha hides. Empty without alpha.
    hidden: Vec<bool>,
    /// Reusable contiguous `NaN`-masked input plane for stencil kernel evaluation.
    nan_plane: Vec<f32>,
    /// Reusable single-row `NaN`-masked output buffer for stencil kernel evaluation.
    out_nan: Vec<f32>,
    /// Reusable single-row slope/aspect buffers for `eval_slope_aspect_per_row`.
    slope_buf: Vec<f32>,
    aspect_buf: Vec<f32>,
    /// Reusable `rastermath` scratch for separable focal and gradient kernels.
    plane_scratch: PlaneScratch,
    /// Reusable SAR speckle moments scratch.
    speckle_scratch: SpeckleScratch,
}

impl StencilScratch {
    fn new(program: &SpatialProgram, core_width: u32, deps: &[BlockDep]) -> Self {
        let core_w = core_width as usize;
        let mut rings = Vec::with_capacity(program.stages().len());
        let has_alpha = deps.iter().any(|d| matches!(d.role, DepRole::Alpha { .. }));
        let alpha_stages = if has_alpha { program.stages().len() } else { 0 };
        let mut alpha_bands = Vec::<[bool; 256]>::with_capacity(alpha_stages);
        let mut max_pw_inputs = 0usize;
        let mut max_pw_width = core_w;
        let mut max_plane_px = 0usize;
        let mut max_out_w = core_w;
        let mut needs_slope_aspect = false;

        for stage in program.stages() {
            let h = stage.required_halo as usize;
            let out_w = core_w + 2 * h;
            let cap = 2 * h + 1;
            rings.push(RowRing::new(out_w, cap));
            max_out_w = max_out_w.max(out_w);

            let mut alpha = [false; 256];
            match &stage.kind {
                StageKind::Pointwise { inputs, .. } => {
                    for &inp in inputs {
                        match inp {
                            StageInput::Band(b) => {
                                alpha[usize::from(b)] = deps.iter().any(|d| {
                                    d.input_idx == b && matches!(d.role, DepRole::Alpha { .. })
                                });
                            }
                            StageInput::Stage(id) if has_alpha => {
                                for (a, &through) in alpha.iter_mut().zip(&alpha_bands[id.0 as usize]) {
                                    *a |= through;
                                }
                            }
                            StageInput::Stage(_) => {}
                        }
                    }
                    max_pw_inputs = max_pw_inputs.max(inputs.len());
                    max_pw_width = max_pw_width.max(out_w);
                }
                StageKind::Stencil { op, .. } => {
                    let r = usize::from(op.radius());
                    let in_w = out_w + 2 * r;
                    let in_h = 2 * r + 1;
                    max_plane_px = max_plane_px.max(in_w * in_h);
                    if matches!(op, Stencil::Slope | Stencil::Aspect) {
                        needs_slope_aspect = true;
                    }
                }
            }
            if has_alpha {
                alpha_bands.push(alpha);
            }
        }

        let band_vals = (0..max_pw_inputs).map(|_| vec![0.0; max_pw_width]).collect();
        let band_valid = (0..max_pw_inputs).map(|_| vec![0u8; max_pw_width]).collect();

        Self {
            rings,
            band_vals,
            band_valid,
            alpha_bands,
            hidden: Vec::with_capacity(if has_alpha { max_pw_width } else { 0 }),
            nan_plane: vec![0.0; max_plane_px],
            out_nan: vec![0.0; max_out_w],
            slope_buf: if needs_slope_aspect {
                vec![0.0; max_out_w]
            } else {
                Vec::new()
            },
            aspect_buf: if needs_slope_aspect {
                vec![0.0; max_out_w]
            } else {
                Vec::new()
            },
            plane_scratch: PlaneScratch::new(),
            speckle_scratch: SpeckleScratch::new(),
        }
    }
}

/// Resumable execution state for one active `UnitKind::Stencil` unit.
pub(crate) struct StencilCursor {
    unit_pos: usize,
    next_y: u32,
    core: Rect,
    out_rect: Rect,
    tile: Option<NativeTileSpec>,
    histogram_only: bool,
    out_size: usize,
    scratch_bytes: usize,
    work_per_row: u64,
    strip: Option<StripData>,
    fragment: Vec<u8>,
    unit_hist: Option<Histogram>,
    unit_sketch: Option<DdSketch>,
    spacing: Option<SpacingModel>,
    ifd_dims: Vec<(u32, u32)>,
    primary_ifd_height: u32,
    state: StencilScratch,
}

/// Assemble one physical input row at `(global_y, x_start..x_start + width)` from the unit's
/// planned `BlockDep`s into `dst_vals` and `dst_valid`. Out-of-bounds pixels outside the
/// physical IFD extent remain invalid (`valid = 0`). Transparent pixels are flagged in `hidden`.
#[allow(clippy::too_many_arguments)]
fn assemble_physical_row(
    blocks: &BlockStore,
    deps: &[BlockDep],
    input_idx: u8,
    ifd_w: u32,
    ifd_h: u32,
    global_y: i64,
    x_start: i64,
    width: usize,
    dst_vals: &mut [f32],
    dst_valid: &mut [u8],
    hidden: &mut Vec<bool>,
) -> Result<(), ExecError> {
    dst_vals[..width].fill(0.0);
    dst_valid[..width].fill(0);

    if global_y < 0 || global_y >= i64::from(ifd_h) || width == 0 {
        return Ok(());
    }
    let gy = global_y as u32;
    let x_end = x_start + width as i64;
    let req_x0 = x_start.max(0);
    let req_x1 = x_end.min(i64::from(ifd_w));
    if req_x0 >= req_x1 {
        return Ok(());
    }

    let row_rect = Rect::new(req_x0 as u32, gy, req_x1 as u32, gy + 1);
    let dst_base = (req_x0 - x_start) as usize;

    for dep in deps {
        if dep.input_idx != input_idx {
            continue;
        }
        let spec = BlockRows::spec(blocks, &dep.block);
        let (bx, by) = (dep.block_origin_x, dep.block_origin_y);
        let Some(area) = row_rect.intersect(Rect::new(
            bx,
            by,
            bx.saturating_add(spec.width),
            by.saturating_add(spec.height),
        )) else {
            continue;
        };

        if matches!(dep.role, DepRole::Alpha { .. }) {
            hidden.resize(width, false);
        }

        let local_row = gy - by;
        let band = blocks.plane_rows(&dep.block, local_row..local_row + 1, dep.band_offset, spec);

        for sx in area.x0..area.x1 {
            let raw = band.decode((sx - bx) as usize, spec.sample_type, spec.byte_order)?;
            let i = dst_base + (sx - row_rect.x0) as usize;
            match dep.role {
                DepRole::Value => {
                    dst_vals[i] = raw as f32;
                    dst_valid[i] =
                        if rg_kernel::nodata_matches(spec.sample_type, spec.nodata, raw) {
                            0
                        } else {
                            0xFF
                        };
                }
                DepRole::ValidityMask => {
                    if !raw.is_finite() || raw <= 0.0 {
                        dst_valid[i] = 0;
                    }
                }
                DepRole::Alpha { associated } => {
                    let a = rg_kernel::source_opacity(raw, spec.sample_type);
                    hidden[i] |= crate::inspect::transparent(a);
                    if associated && a > 0.0 {
                        dst_vals[i] /= a;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Demand-driven recursive row evaluation for stage `stage_id` at `global_y`.
///
/// Advances `stage_id`'s [`RowRing`] monotonically through `global_y`, ensuring every
/// stage row is computed at most once per strip.
#[allow(clippy::too_many_arguments)]
fn ensure_stage_row(
    program: &SpatialProgram,
    stage_id: StageId,
    global_y: i64,
    core: Rect,
    blocks: &BlockStore,
    deps: &[BlockDep],
    ifd_dims: &[(u32, u32)],
    primary_ifd_height: u32,
    spacing: Option<&SpacingModel>,
    frame: &mut Frame,
    scratch: &mut StencilScratch,
) -> Result<(), ExecError> {
    let idx = stage_id.0 as usize;
    if scratch.rings[idx].contains(global_y) {
        return Ok(());
    }

    let start_y = match scratch.rings[idx].next_row {
        Some(nr) => {
            debug_assert!(global_y >= nr, "non-monotonic row request for stage {idx}");
            nr
        }
        None => {
            let init_y = i64::from(core.y0) - i64::from(program.stages()[idx].required_halo);
            init_y.min(global_y)
        }
    };

    for y in start_y..=global_y {
        compute_stage_row(
            program,
            idx,
            y,
            core,
            blocks,
            deps,
            ifd_dims,
            primary_ifd_height,
            spacing,
            frame,
            scratch,
        )?;
        let ring = &mut scratch.rings[idx];
        ring.next_row = Some(y + 1);
        ring.filled = (ring.filled + 1).min(ring.capacity);
    }
    Ok(())
}

/// Clip a computed stage row's validity to the physical raster extent `[0, raster_w)`
/// so out-of-bounds halo cells outside the dataset never manufacture valid samples
/// (e.g. via `is_valid(b0)` or nested `focal_mean(focal_mean(b0, 3), 3)`).
#[inline]
fn clip_row_to_raster_bounds(
    x_start: i64,
    raster_w: u32,
    dst_vals: &mut [f32],
    dst_valid: &mut [u8],
) {
    let out_w = dst_vals.len();
    if x_start < 0 {
        let left_oob = ((-x_start) as usize).min(out_w);
        dst_vals[..left_oob].fill(0.0);
        dst_valid[..left_oob].fill(0);
    }
    let x_end = x_start + out_w as i64;
    if x_end > i64::from(raster_w) {
        let valid_end = (i64::from(raster_w) - x_start).max(0) as usize;
        let valid_end = valid_end.min(out_w);
        dst_vals[valid_end..out_w].fill(0.0);
        dst_valid[valid_end..out_w].fill(0);
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_stage_row(
    program: &SpatialProgram,
    stage_idx: usize,
    global_y: i64,
    core: Rect,
    blocks: &BlockStore,
    deps: &[BlockDep],
    ifd_dims: &[(u32, u32)],
    primary_ifd_height: u32,
    spacing: Option<&SpacingModel>,
    frame: &mut Frame,
    scratch: &mut StencilScratch,
) -> Result<(), ExecError> {
    let stage = &program.stages()[stage_idx];
    let out_halo = stage.required_halo as usize;
    let out_w = core.width() as usize + 2 * out_halo;
    let x_start = i64::from(core.x0) - i64::from(stage.required_halo);
    let primary_w = ifd_dims.first().map_or(0, |&(w, _)| w);

    // Rows outside the physical raster extent `[0, primary_ifd_height)` are unconditionally invalid
    // for every stage (never manufacture valid pixels outside the dataset boundary).
    if global_y < 0 || global_y >= i64::from(primary_ifd_height) {
        let (dst_vals, dst_valid) = scratch.rings[stage_idx].row_mut(global_y);
        dst_vals.fill(0.0);
        dst_valid.fill(0);
        return Ok(());
    }

    match &stage.kind {
        StageKind::Pointwise {
            program: pw_prog,
            inputs,
        } => {
            // 1. Ensure all producer stage rows exist at `global_y`.
            for &inp in inputs {
                if let StageInput::Stage(dep_id) = inp {
                    ensure_stage_row(
                        program,
                        dep_id,
                        global_y,
                        core,
                        blocks,
                        deps,
                        ifd_dims,
                        primary_ifd_height,
                        spacing,
                        frame,
                        scratch,
                    )?;
                }
            }

            // 2. Assemble any physical band inputs into reusable scratch row buffers.
            // An earlier stage's row replaces its own bands, which are read for `hidden` only.
            scratch.hidden.clear();
            for (slot, &inp) in inputs.iter().enumerate() {
                let bands = match inp {
                    StageInput::Band(b) => usize::from(b)..usize::from(b) + 1,
                    StageInput::Stage(_) if scratch.alpha_bands.is_empty() => continue,
                    StageInput::Stage(_) => 0..ifd_dims.len(),
                };
                for b in bands {
                    if let StageInput::Stage(id) = inp
                        && !scratch.alpha_bands[id.0 as usize][b]
                    {
                        continue;
                    }
                    let (ifd_w, ifd_h) = ifd_dims[b];
                    assemble_physical_row(
                        blocks,
                        deps,
                        b as u8,
                        ifd_w,
                        ifd_h,
                        global_y,
                        x_start,
                        out_w,
                        &mut scratch.band_vals[slot],
                        &mut scratch.band_valid[slot],
                        &mut scratch.hidden,
                    )?;
                }
            }

            // 3. Evaluate pointwise bytecode in `LANES`-wide chunks using `Frame::eval_chunk`.
            // Build `RowView`s referencing either `band_vals/band_valid` or earlier rings.
            // Since `dep_id.0 < stage_idx`, split `scratch.rings` to borrow earlier rings immutably
            // and `rings[stage_idx]` mutably at the same time.
            let (prev_rings, tail_rings) = scratch.rings.split_at_mut(stage_idx);
            let dst_ring = &mut tail_rings[0];
            let (dst_vals, dst_valid) = dst_ring.row_mut(global_y);

            let mut views: Vec<RowView<'_>> = Vec::with_capacity(inputs.len());
            for (slot, &inp) in inputs.iter().enumerate() {
                match inp {
                    StageInput::Band(_) => {
                        views.push(RowView::ResampledF32 {
                            values: &scratch.band_vals[slot][..out_w],
                            valid: &scratch.band_valid[slot][..out_w],
                        });
                    }
                    StageInput::Stage(dep_id) => {
                        let dep_idx = dep_id.0 as usize;
                        let dep_halo = program.stages()[dep_idx].required_halo as usize;
                        let col_off = dep_halo - out_halo;
                        let (rv, rm) = prev_rings[dep_idx].row(global_y);
                        views.push(RowView::ResampledF32 {
                            values: &rv[col_off..col_off + out_w],
                            valid: &rm[col_off..col_off + out_w],
                        });
                    }
                }
            }

            let mut x = 0usize;
            while x < out_w {
                let len = (out_w - x).min(LANES);
                let reg = frame.eval_chunk(pw_prog, &views, x, len)?;
                dst_vals[x..x + len].copy_from_slice(&frame.f[reg].0[..len]);
                match frame.validity(reg) {
                    Validity::All => dst_valid[x..x + len].fill(0xFF),
                    Validity::None => dst_valid[x..x + len].fill(0x00),
                    Validity::Mixed(mask) => dst_valid[x..x + len].copy_from_slice(&mask[..len]),
                }
                x += len;
            }
            // A transparent pixel is neither a neighbor nor an output, even where the
            // expression replaces invalid samples.
            for (valid, &hidden) in dst_valid.iter_mut().zip(&scratch.hidden) {
                if hidden {
                    *valid = 0;
                }
            }
            clip_row_to_raster_bounds(x_start, primary_w, dst_vals, dst_valid);
            Ok(())
        }
        StageKind::Stencil { op, input } => {
            let r = usize::from(op.radius());
            let r_i64 = r as i64;
            let in_w = out_w + 2 * r;
            let in_h = 2 * r + 1;
            let in_len = in_w * in_h;

            // 1. Ensure all `2r + 1` producer rows `[global_y - r, global_y + r]` exist.
            for py in (global_y - r_i64)..=(global_y + r_i64) {
                ensure_stage_row(
                    program,
                    *input,
                    py,
                    core,
                    blocks,
                    deps,
                    ifd_dims,
                    primary_ifd_height,
                    spacing,
                    frame,
                    scratch,
                )?;
            }

            // 2. Pack the `2r + 1` producer rows into a contiguous NaN-masked stripe plane.
            let dep_idx = input.0 as usize;
            let dep_halo = program.stages()[dep_idx].required_halo as usize;
            let col_off = dep_halo - (out_halo + r);
            if scratch.nan_plane.len() < in_len {
                scratch.nan_plane.resize(in_len, f32::NAN);
            }
            let nan_plane = &mut scratch.nan_plane[..in_len];
            for row_i in 0..in_h {
                let py = global_y - r_i64 + row_i as i64;
                let (rv, rm) = scratch.rings[dep_idx].row(py);
                let src_v = &rv[col_off..col_off + in_w];
                let src_m = &rm[col_off..col_off + in_w];
                let dst = &mut nan_plane[row_i * in_w..(row_i + 1) * in_w];
                mask_to_nan_plane(src_v, src_m, dst)
                    .map_err(|e| ExecError::Stencil(e.to_string()))?;
            }

            if scratch.out_nan.len() < out_w {
                scratch.out_nan.resize(out_w, f32::NAN);
            }
            let out_nan = &mut scratch.out_nan[..out_w];

            // 3. Evaluate the stencil kernel on the contiguous `(in_w × (2r + 1))` plane.
            match *op {
                Stencil::Mean { radius }
                | Stencil::Min { radius }
                | Stencil::Max { radius }
                | Stencil::Std { radius } => {
                    let stat = match op {
                        Stencil::Mean { .. } => WindowStat::Mean,
                        Stencil::Min { .. } => WindowStat::Min,
                        Stencil::Max { .. } => WindowStat::Max,
                        Stencil::Std { .. } => WindowStat::Std,
                        _ => unreachable!(),
                    };
                    let rad = u8::try_from(radius)
                        .ok()
                        .and_then(Radius::new)
                        .ok_or_else(|| ExecError::Stencil("invalid stencil radius".into()))?;
                    SpatialOp::Window { stat, radius: rad }
                        .eval_with_scratch(
                            nan_plane,
                            in_w,
                            in_h,
                            &mut scratch.plane_scratch,
                            out_nan,
                        )
                        .map_err(|e| ExecError::Stencil(e.to_string()))?;
                }
                Stencil::Slope | Stencil::Aspect => {
                    if global_y < 0 || global_y >= i64::from(primary_ifd_height) {
                        out_nan.fill(f32::NAN);
                    } else {
                        let model = spacing.ok_or_else(|| {
                            ExecError::Stencil(
                                "slope/aspect requires georeferenced physical spacing".into(),
                            )
                        })?;
                        let sp = model
                            .spacing_for_row(global_y as u32)
                            .map_err(|e| ExecError::Stencil(e.to_string()))?;
                        let ts = TerrainSpacing::new(sp.dx_m as f32, sp.dy_m as f32).ok_or_else(
                            || ExecError::Stencil("non-positive physical spacing".into()),
                        )?;
                        if scratch.slope_buf.len() < out_w {
                            scratch.slope_buf.resize(out_w, f32::NAN);
                        }
                        if scratch.aspect_buf.len() < out_w {
                            scratch.aspect_buf.resize(out_w, f32::NAN);
                        }
                        let slope_out = &mut scratch.slope_buf[..out_w];
                        let aspect_out = &mut scratch.aspect_buf[..out_w];
                        eval_slope_aspect_per_row(
                            nan_plane,
                            in_w,
                            in_h,
                            &[ts],
                            &mut scratch.plane_scratch,
                            slope_out,
                            aspect_out,
                        )
                        .map_err(|e| ExecError::Stencil(e.to_string()))?;
                        if matches!(op, Stencil::Slope) {
                            out_nan.copy_from_slice(slope_out);
                        } else {
                            out_nan.copy_from_slice(aspect_out);
                        }
                    }
                }
                Stencil::Tri => {
                    eval_tri(nan_plane, in_w, in_h, out_nan)
                        .map_err(|e| ExecError::Stencil(e.to_string()))?;
                }
                Stencil::Tpi { radius } => {
                    let rad = u8::try_from(radius)
                        .ok()
                        .and_then(Radius::new)
                        .ok_or_else(|| ExecError::Stencil("invalid TPI radius".into()))?;
                    eval_tpi(nan_plane, in_w, in_h, rad, out_nan)
                        .map_err(|e| ExecError::Stencil(e.to_string()))?;
                }
                Stencil::Roughness => {
                    eval_roughness(nan_plane, in_w, in_h, out_nan)
                        .map_err(|e| ExecError::Stencil(e.to_string()))?;
                }
                Stencil::Lee { radius, looks } => {
                    let rad = u8::try_from(radius)
                        .ok()
                        .and_then(Radius::new)
                        .ok_or_else(|| ExecError::Stencil("invalid Lee radius".into()))?;
                    let looks = Looks::from_f32(looks.get())
                        .ok_or_else(|| ExecError::Stencil("invalid Lee looks".into()))?;
                    eval_lee_with_scratch(
                        nan_plane,
                        in_w,
                        in_h,
                        rad,
                        looks,
                        &mut scratch.speckle_scratch,
                        out_nan,
                    )
                    .map_err(|e| ExecError::Stencil(e.to_string()))?;
                }
                Stencil::GammaMap { radius, looks } => {
                    let rad = u8::try_from(radius)
                        .ok()
                        .and_then(Radius::new)
                        .ok_or_else(|| ExecError::Stencil("invalid Gamma-MAP radius".into()))?;
                    let looks = Looks::from_f32(looks.get())
                        .ok_or_else(|| ExecError::Stencil("invalid Gamma-MAP looks".into()))?;
                    eval_gamma_map_with_scratch(
                        nan_plane,
                        in_w,
                        in_h,
                        rad,
                        looks,
                        &mut scratch.speckle_scratch,
                        out_nan,
                    )
                    .map_err(|e| ExecError::Stencil(e.to_string()))?;
                }
            }

            // 4. Convert NaN-masked output back to `(values, valid)` in this stage's ring.
            let (dst_vals, dst_valid) = scratch.rings[stage_idx].row_mut(global_y);
            nan_to_mask_plane(out_nan, dst_vals, dst_valid)
                .map_err(|e| ExecError::Stencil(e.to_string()))?;
            clip_row_to_raster_bounds(x_start, primary_w, dst_vals, dst_valid);
            Ok(())
        }
    }
}

/// Pack one evaluated core output row `(vals, valid)` into `dst` using the exact same
/// `Frame` packers, histogram, and `DdSketch` clip-mask accumulators as the pointwise path.
#[allow(clippy::too_many_arguments)]
fn pack_output_row(
    frame: &mut Frame,
    vals: &[f32],
    valid: &[u8],
    format: PixelFormat,
    ramp: Option<&ColorRamp>,
    histogram_only: bool,
    clip_row: Option<&[std::ops::Range<usize>]>,
    unit_hist: &mut Option<Histogram>,
    unit_sketch: &mut Option<DdSketch>,
    dst: &mut [u8],
) {
    let w = vals.len();
    let bpp = format.bytes_per_pixel();

    let mut x = 0usize;
    while x < w {
        let len = (w - x).min(LANES);
        let mut any_valid = false;
        let mut any_invalid = false;
        for i in 0..len {
            let v = vals[x + i];
            let m = valid[x + i];
            if m != 0 && v.is_finite() {
                frame.f[0].0[i] = v;
                frame.m[0].0[i] = 0xFF;
                any_valid = true;
            } else {
                frame.f[0].0[i] = 0.0;
                frame.m[0].0[i] = 0x00;
                any_invalid = true;
            }
        }
        frame.s[0] = match (any_valid, any_invalid) {
            (true, false) | (false, false) => Summary::AllValid,
            (false, true) => Summary::NoneValid,
            (true, true) => Summary::Mixed,
        };

        if let Some(sketch) = unit_sketch.as_mut() {
            // Clip-masked native camera analytics (histogram + DdSketch).
            let chunk_end = x + len;
            let mut strip_hist =
                rg_kernel::HistogramStrip::with_sketch(sketch, unit_hist.as_mut());
            let mut local_ranges: Vec<std::ops::Range<usize>> = Vec::new();
            if let Some(spans) = clip_row {
                for sp in spans {
                    let s = sp.start.max(x);
                    let e = sp.end.min(chunk_end);
                    if s < e {
                        local_ranges.push((s - x)..(e - x));
                    }
                }
            }
            let ranges = local_ranges.as_slice();
            if histogram_only {
                for r in ranges {
                    strip_hist.accumulate(frame, 0, r.start, r.end);
                }
            } else {
                let out_slice = &mut dst[x * bpp..chunk_end * bpp];
                match format {
                    PixelFormat::R32ui => {
                        strip_hist.pack_r32ui(frame, 0, len, ranges.iter().cloned(), out_slice)
                    }
                    PixelFormat::Rgba8 => {
                        for r in ranges {
                            strip_hist.accumulate(frame, 0, r.start, r.end);
                        }
                        frame.pack_rgba8(0, len, ramp.unwrap(), out_slice);
                    }
                    PixelFormat::F32 => {
                        for r in ranges {
                            strip_hist.accumulate(frame, 0, r.start, r.end);
                        }
                        frame.pack_f32(0, len, out_slice);
                    }
                }
            }
            strip_hist.finish();
        } else {
            if let Some(hist) = unit_hist.as_mut() {
                frame.accumulate_histogram(0, len, hist);
            }
            if !histogram_only {
                let out_slice = &mut dst[x * bpp..(x + len) * bpp];
                match format {
                    PixelFormat::Rgba8 => frame.pack_rgba8(0, len, ramp.unwrap(), out_slice),
                    PixelFormat::R32ui => frame.pack_r32ui(0, len, out_slice),
                    PixelFormat::F32 => frame.pack_f32(0, len, out_slice),
                }
            }
        }
        x += len;
    }
}

/// Estimate per-row CPU work units for charging `WorkBudget`.
fn row_work_cost(program: &SpatialProgram, core_width: u32) -> u64 {
    let mut mult = 0u64;
    for stage in program.stages() {
        match stage.kind {
            StageKind::Pointwise { .. } => mult = mult.saturating_add(1),
            StageKind::Stencil { op, .. } => {
                let d = u64::from(op.radius()) * 2 + 1;
                mult = mult.saturating_add(d);
            }
        }
    }
    u64::from(core_width).saturating_mul(mult.max(1))
}

impl Engine {
    /// True when the active query has an in-progress resumable [`StencilCursor`] mid-strip.
    #[inline]
    pub fn has_active_stencil_cursor(&self) -> bool {
        self.query
            .as_ref()
            .and_then(|q| q.phase.run())
            .is_some_and(|run| run.stencil_cursor.is_some())
    }

    /// Start executing a ready `UnitKind::Stencil` unit by installing a resumable
    /// [`StencilCursor`] on `RunState`, then stepping it under `remaining`.
    pub(crate) fn start_stencil_unit(
        &mut self,
        unit_pos: usize,
        remaining: &mut u64,
        out_size: usize,
    ) -> Option<Action> {
        let scratch_bytes = {
            let plan = self.query.as_ref()?.plan()?;
            match &plan.units[unit_pos].kind {
                UnitKind::Stencil(su) => su.scratch_bytes,
                _ => return None,
            }
        };

        let total_charge = out_size.saturating_add(scratch_bytes);
        if !self.evict_for(total_charge, unit_pos, &BTreeSet::new()) {
            return None;
        }

        let (
            program,
            core,
            out_rect,
            tile,
            histogram_only,
            ifd_dims,
            primary_ifd_height,
            spacing_res,
            unit_hist,
            unit_sketch,
        ) = {
            let q = self.query.as_mut()?;
            let program: Arc<SpatialProgram> = match &q.program {
                QueryProgram::Spatial(sp) => Arc::clone(sp),
                _ => return None,
            };
            let run = q.phase.run_mut()?;
            run.units.pop_ready();
            let unit = &run.plan.units[unit_pos];
            let UnitKind::Stencil(su) = &unit.kind else {
                unreachable!("start_stencil_unit called on non-stencil unit");
            };
            let tile = match su.output {
                StencilOutput::Aligned => None,
                StencilOutput::Native { tile, .. } => Some(tile),
            };
            let histogram_only = unit.histogram_only();

            let mut ifd_dims = Vec::with_capacity(su.inputs.len());
            for si in &su.inputs {
                let binding = q.inputs.get(usize::from(si.input_idx))?;
                let cog = self.sources.index(binding.source)?;
                let ifd = cog.level(si.ifd)?;
                ifd_dims.push((ifd.width, ifd.height));
            }
            let primary_ifd_height = ifd_dims.first().map_or(0, |&(_, h)| h);

            let spacing_res = if program.requires_spacing() {
                let primary_si = su.inputs.first()?;
                let primary_binding = q.inputs.get(usize::from(primary_si.input_idx))?;
                let primary_cog = self.sources.index(primary_binding.source)?;
                Some(resolve_spacing(primary_cog, primary_si.ifd))
            } else {
                None
            };

            let clip = tile.and_then(|t| {
                run.analytics
                    .native()
                    .map(|h| &h.masks[t.tile_id as usize])
            });
            let unit_sketch = clip
                .filter(|m| !matches!(m, ClipMask::Empty))
                .map(|_| DdSketch::new());
            let unit_hist = q
                .output
                .histogram
                .filter(|_| !matches!(clip, Some(ClipMask::Empty)))
                .map(|(lo, hi, bins)| Histogram::new(lo, hi, bins));

            (
                program,
                su.core,
                unit.output_rect,
                tile,
                histogram_only,
                ifd_dims,
                primary_ifd_height,
                spacing_res,
                unit_hist,
                unit_sketch,
            )
        };

        let spacing = match spacing_res {
            Some(Ok(model)) => Some(model),
            Some(Err(err)) => {
                // Unit was popped from ready queue; fail query cleanly (finish_query drops pins).
                return Some(self.fail_query(ExecError::Stencil(err.to_string())));
            }
            None => None,
        };

        let deps = &self.query.as_ref()?.plan()?.units[unit_pos].deps;
        let state = StencilScratch::new(&program, core.width(), deps);
        let strip = tile
            .filter(|_| !histogram_only)
            .map(|_| self.take_strip_buf(out_size));
        let fragment = if strip.is_none() && !histogram_only {
            self.take_frag_buf(out_size)
        } else {
            Vec::new()
        };

        self.arena.charge(total_charge);
        if let Some(q) = self.query.as_mut() {
            q.stencil_charged = q.stencil_charged.saturating_add(total_charge);
        }

        let work_per_row = row_work_cost(&program, core.width());
        let cursor = Box::new(StencilCursor {
            unit_pos,
            next_y: 0,
            core,
            out_rect,
            tile,
            histogram_only,
            out_size,
            scratch_bytes,
            work_per_row,
            strip,
            fragment,
            unit_hist,
            unit_sketch,
            spacing,
            ifd_dims,
            primary_ifd_height,
            state,
        });

        if let Some(run) = self.query.as_mut().and_then(|q| q.phase.run_mut()) {
            run.stencil_cursor = Some(cursor);
        }

        self.step_stencil_cursor(remaining)
    }

    /// Advance the active [`StencilCursor`] row-by-row within `remaining` work budget.
    pub(crate) fn step_stencil_cursor(&mut self, remaining: &mut u64) -> Option<Action> {
        let mut cursor = self
            .query
            .as_mut()?
            .phase
            .run_mut()?
            .stencil_cursor
            .take()?;

        let eval_result: Result<(), ExecError> = {
            let q = self.query.as_ref()?;
            let QueryProgram::Spatial(program) = &q.program else {
                unreachable!("stencil cursor without spatial program");
            };
            let run = q.phase.run()?;
            let unit = &run.plan.units[cursor.unit_pos];
            let w = cursor.core.width() as usize;
            let bpp = q.output.format.bytes_per_pixel();
            let ramp = (q.output.format == PixelFormat::Rgba8).then(|| {
                q.output
                    .ramp
                    .unwrap_or_else(|| ColorRamp::grayscale(0.0, 1.0))
            });
            let clip = cursor.tile.and_then(|t| {
                run.analytics
                    .native()
                    .map(|h| &h.masks[t.tile_id as usize])
            });
            let root_id = program.root();
            let root_idx = root_id.0 as usize;

            let mut res = Ok(());
            while cursor.next_y < cursor.core.height() {
                let local_y = cursor.next_y;
                let global_y = i64::from(cursor.core.y0 + local_y);

                if let Err(err) = ensure_stage_row(
                    program,
                    root_id,
                    global_y,
                    cursor.core,
                    &self.blocks,
                    &unit.deps,
                    &cursor.ifd_dims,
                    cursor.primary_ifd_height,
                    cursor.spacing.as_ref(),
                    &mut self.frame,
                    &mut cursor.state,
                ) {
                    res = Err(err);
                    break;
                }

                let (root_vals, root_valid) = cursor.state.rings[root_idx].row(global_y);
                let out_row_slice: &mut [u8] = if cursor.histogram_only {
                    &mut []
                } else {
                    let row_off = local_y as usize * w * bpp;
                    let buf = match cursor.strip.as_mut() {
                        Some(s) => s.bytes_mut(),
                        None => cursor.fragment.as_mut_slice(),
                    };
                    &mut buf[row_off..row_off + w * bpp]
                };

                let clip_row_buf;
                let clip_row = if let Some(c) = clip {
                    let tile_y = cursor.out_rect.y0 as usize + local_y as usize;
                    clip_row_buf = match c {
                        ClipMask::Empty => Vec::new(),
                        ClipMask::Full => vec![0..w],
                        ClipMask::Rows(rows) => rows
                            .row(tile_y)
                            .iter()
                            .map(|s| s.start as usize..s.end as usize)
                            .collect(),
                    };
                    Some(clip_row_buf.as_slice())
                } else {
                    None
                };

                pack_output_row(
                    &mut self.frame,
                    root_vals,
                    root_valid,
                    q.output.format,
                    ramp.as_ref(),
                    cursor.histogram_only,
                    clip_row,
                    &mut cursor.unit_hist,
                    &mut cursor.unit_sketch,
                    out_row_slice,
                );

                cursor.next_y += 1;
                *remaining = remaining.saturating_sub(cursor.work_per_row);
                if *remaining == 0 && cursor.next_y < cursor.core.height() {
                    break;
                }
            }
            res
        };

        if let Err(err) = eval_result {
            // Reinstall cursor isn't needed: `q.stencil_charged` still holds all charged bytes,
            // so `fail_query` -> `finish_query_keeping` releases them cleanly.
            return Some(self.fail_query(err));
        }

        // Mid-strip budget exhaustion: keep cursor alive and unit pinned, yield without emitting.
        if cursor.next_y < cursor.core.height() {
            if let Some(run) = self.query.as_mut().and_then(|q| q.phase.run_mut()) {
                run.stencil_cursor = Some(cursor);
            }
            return Some(Action::Yield);
        }

        // Strip finished: release scratch bytes, transfer output bytes to unreleased_frags (unless
        // histogram_only), complete unit, and emit.
        let unit_pos = cursor.unit_pos;
        let unit_id = UnitId(unit_pos as u32);
        let out_rect = cursor.out_rect;
        let tile = cursor.tile;
        let histogram_only = cursor.histogram_only;
        let out_size = cursor.out_size;
        let scratch_bytes = cursor.scratch_bytes;

        self.arena.release(scratch_bytes);
        if histogram_only {
            self.arena.release(out_size);
        }
        if let Some(q) = self.query.as_mut() {
            q.stencil_charged = q
                .stencil_charged
                .saturating_sub(scratch_bytes.saturating_add(out_size));
        }

        let (qid, format, deps_keys) = {
            let q = self.query.as_ref()?;
            let plan = q.plan()?;
            let unit = &plan.units[unit_pos];
            (q.id, q.output.format, unit.block_keys())
        };

        self.complete_unit(unit_pos, deps_keys);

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
                if let Some(sketch) = cursor.unit_sketch {
                    native.add_strip(
                        t,
                        out_rect.y0,
                        TileAnalytics {
                            histogram: cursor.unit_hist,
                            sketch,
                        },
                        strips_left,
                    );
                } else if q.residency_gen != self.residency.generation() {
                    native.invalidate();
                }
            } else if let (Some(h), Some(run)) = (cursor.unit_hist, q.phase.run_mut()) {
                run.analytics.record_partial(unit_id, h);
            }
            if !histogram_only && q.stats.first_emit_at_block_bytes.is_none() {
                q.stats.first_emit_at_block_bytes = Some(q.stats.bytes_ingested_blocks);
                q.stats.timeline.first_emit_ms = Self::since(self.clock_ms, q.submitted_ms);
            }
        }

        if histogram_only {
            return Some(Action::Yield);
        }

        let token = self.alloc_frag_token();
        self.unreleased_frags.insert(token, out_size);
        if let (Some(tile), Some(data)) = (tile, cursor.strip) {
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
            data: cursor.fragment,
            token,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};

    /// The planner charges a unit for everything its cursor allocates up front.
    #[test]
    fn scratch_fits_the_planned_bound_with_and_without_alpha() {
        let mut dag = rg_expr::SpatialDag::new();
        let b0 = dag.band(0);
        let mean = dag.focal_mean(b0, 1);
        let root = dag.add(b0, mean);
        let programs = [mean, root].map(|root| dag.compile(root).unwrap().as_spatial().unwrap().clone());
        for (program, alpha) in programs.iter().flat_map(|p| [(p, false), (p, true)]) {
            let ifd = IfdMetaBuilder::new(8, 8).tile_size(8, 8).bands(2);
            let ifd = ifd.extra_samples(vec![if alpha { 2 } else { 0 }]).build();
            let source = rg_core::SourceId(0);
            let sources = [(source, CogIndexBuilder::from_ifd(ifd).build().into())].into();
            let input = rg_plan::ResolvedBinding { source, ifd: 0, band: 0 };
            let column = Rect::new(3, 0, 4, 8);
            let format = PixelFormat::F32;
            let plan = rg_plan::Plan::build_stencil_rows(&sources, &[input], program, column, 8, format, 1 << 20)
                .unwrap();
            let unit = &plan.units[0];
            assert_eq!(unit.deps.len(), 1 + usize::from(alpha));
            let s = StencilScratch::new(program, column.width(), &unit.deps);
            let rings: usize = s.rings.iter().map(|r| 4 * r.values.len() + r.valid.len()).sum();
            let floats = s.band_vals.iter().map(Vec::len).sum::<usize>() + s.nan_plane.len() + s.out_nan.len();
            let masks = size_of_val(&s.alpha_bands[..]) + s.hidden.capacity();
            let used = rings + 4 * floats + s.band_valid.iter().map(Vec::len).sum::<usize>() + masks;
            let planned = unit.stencil_scratch_bytes();
            assert!(used <= planned, "alpha {alpha}: {used} bytes, {planned} planned");
            assert_eq!(masks > 0, alpha, "{masks} bytes of masks");
        }
    }
}
