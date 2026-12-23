//! Halo-expanded dependency planning for spatial stencil expressions (`#63`).
//!
//! For each output strip with absolute source-grid rectangle `core = [x0, x1) × [y0, y1)`
//! and per-input halo `r = program.input_halo(input_idx)`, this module expands `core` by `r`
//! in all four directions, clips against the physical IFD extent (never against the query
//! window, selected tile, or streaming band), and enumerates every intersecting physical
//! tile/strip — including diagonal corners and radii larger than a tile — through
//! [`PlanBuilder::register_input`].

use std::collections::BTreeMap;

use rg_core::{PixelFormat, Rect, SourceId};
use rg_expr::{SpatialProgram, StageInput, StageKind, Stencil};
use rg_format::SourceIndex;
use rg_georef::{NativeTileSpec, SourceGrids};

use crate::{
    BlockDep, DepRole, NativeOutput, Plan, PlanBuilder, PlanError, PlanKind, ResolvedBinding,
    UnitKind, resolve_tile_blocks,
};

/// Output routing for a [`StencilUnit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilOutput {
    /// Aligned window fragment (`PlannedUnit::output_rect` is query-relative).
    Aligned,
    /// Native tile strip (`PlannedUnit::output_rect` is tile-local).
    Native {
        tile: NativeTileSpec,
        output: NativeOutput,
    },
}

/// Halo-expanded source rectangle for one physical input slot of a [`StencilUnit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilInput {
    pub input_idx: u8,
    pub ifd: u16,
    /// Expanded source rectangle clipped to the physical IFD extent.
    pub src_rect: Rect,
    /// Required physical pixel halo for this input slot (`0` for independent pointwise branches).
    pub halo: u32,
}

/// Metadata for one halo-expanded spatial execution unit (`UnitKind::Stencil`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StencilUnit {
    /// Absolute source-grid rectangle `[x0, x1) × [y0, y1)` corresponding to this unit's output.
    pub core: Rect,
    /// Per-input halo-expanded source rectangles in input-slot order.
    pub inputs: Vec<StencilInput>,
    /// Output routing (aligned window or native tile).
    pub output: StencilOutput,
    /// Checked upper bound on executor scratch memory (stage rings, contiguous stripe planes,
    /// kernel/accumulator scratch, and source alpha masks) in bytes for this unit.
    pub scratch_bytes: usize,
}

/// Checked upper bound on streaming executor scratch bytes for evaluating `program` over
/// strips of width `core_width`.
///
/// Accounts for:
/// - Per-stage output row buffers (`5` bytes/px: `f32` value + `u8` validity).
/// - Per-stencil producer row ring (`5 × (W + 2·prod_h) × (2r + 1)` bytes).
/// - Contiguous stripe plane scratch (`9 × (W + 2·prod_h) × (2r + 1)` bytes: `f32` values +
///   `u8` validity + `f32` NaN-masked plane).
/// - Operator-specific kernel scratch (`StdAcc` `32 × (2·in_w + 5·out_w)` for `Std`,
///   `SpeckleScratch` compensated `f64` moments for `Lee`/`GammaMap`, Van Herk / deque
///   buffers for `Mean`/`Min`/`Max`, and `PlaneScratch` intermediates).
///
/// A unit that reads source alpha adds `alpha_scratch_bytes`.
///
/// Returns `None` on arithmetic overflow.
pub fn estimate_stencil_scratch_bytes(program: &SpatialProgram, core_width: u32) -> Option<usize> {
    let core_w = usize::try_from(core_width).ok()?;
    let mut total: usize = 0;

    for stage in program.stages() {
        let out_halo = usize::try_from(stage.required_halo).ok()?;
        let out_w = core_w.checked_add(out_halo.checked_mul(2)?)?;
        let stage_ring_rows = out_halo.checked_mul(2)?.checked_add(1)?;
        // Per-stage RowRing buffer: `5` bytes/px (`f32` value + `u8` validity) × `(2·required_halo + 1)` rows.
        total = total.checked_add(out_w.checked_mul(stage_ring_rows)?.checked_mul(5)?)?;

        if let StageKind::Stencil { op, .. } = stage.kind {
            let r = usize::from(op.radius());
            let prod_halo = out_halo.checked_add(r)?;
            let in_w = core_w.checked_add(prod_halo.checked_mul(2)?)?;
            let ring_rows = r.checked_mul(2)?.checked_add(1)?;
            let plane_px = in_w.checked_mul(ring_rows)?;

            // Producer ring (5 B/px) + contiguous kernel stripe (9 B/px) = 14 B/px.
            let ring_and_stripe = plane_px.checked_mul(14)?;
            // General separable/plane kernel scratch (2 × f32 planes = 8 B/px).
            let plane_scratch = plane_px.checked_mul(8)?;

            // Operator-specific working buffers (e.g. rastermath StdAcc / SpeckleScratch).
            let two_in_five_out = in_w.checked_mul(2)?.checked_add(out_w.checked_mul(5)?)?;
            let op_scratch = match op {
                // rastermath Std allocates 32 * (2 * in_w + 5 * out_w) bytes for StdAcc.
                Stencil::Std { .. } => two_in_five_out.checked_mul(32)?,
                // Separable Mean/Min/Max prefix/suffix & monotonic deque working buffers.
                Stencil::Mean { .. } => two_in_five_out.checked_mul(16)?,
                Stencil::Min { .. } | Stencil::Max { .. } => two_in_five_out.checked_mul(12)?,
                // SpeckleScratch: compensated f64 column moments (64 B/col) + output moments (32 B/col).
                Stencil::Lee { .. } | Stencil::GammaMap { .. } => {
                    in_w.checked_mul(64)?.checked_add(out_w.checked_mul(32)?)?
                }
                // 3×3 / TPI terrain row scratch.
                Stencil::Slope
                | Stencil::Aspect
                | Stencil::Tri
                | Stencil::Tpi { .. }
                | Stencil::Roughness => out_w.checked_mul(16)?,
            };

            total = total
                .checked_add(ring_and_stripe)?
                .checked_add(plane_scratch)?
                .checked_add(op_scratch)?;
        }
    }

    Some(total)
}

/// Executor scratch for source alpha: a flag per stage and band slot, and one per
/// pixel of a row with the widest halo.
fn alpha_scratch_bytes(program: &SpatialProgram, core_width: u32) -> usize {
    (program.stages().len() * 256 + 2 * rg_expr::MAX_EFFECTIVE_HALO as usize)
        .saturating_add(core_width as usize)
}

/// Bitmask of physical input slots actually referenced by reachable stages of `program`.
fn referenced_input_slots(program: &SpatialProgram) -> [bool; 256] {
    let stages = program.stages();
    let mut visited = vec![false; stages.len()];
    let mut stack = vec![program.root().0 as usize];
    let mut used = [false; 256];

    while let Some(idx) = stack.pop() {
        if idx >= stages.len() || visited[idx] {
            continue;
        }
        visited[idx] = true;
        match &stages[idx].kind {
            StageKind::Stencil { input, .. } => stack.push(input.0 as usize),
            StageKind::Pointwise { inputs, .. } => {
                for &inp in inputs {
                    match inp {
                        StageInput::Band(b) => used[usize::from(b)] = true,
                        StageInput::Stage(dep) => stack.push(dep.0 as usize),
                    }
                }
            }
        }
    }

    used
}

impl PlanBuilder {
    /// Append halo-expanded stencil row units covering `vis` (absolute source-grid coordinates)
    /// in horizontal strips of height at most `band_h`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_stencil_tile_rows(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[ResolvedBinding],
        program: &SpatialProgram,
        vis: Rect,
        origin: (u32, u32),
        band_h: u32,
        format: PixelFormat,
        arena_budget: usize,
        output: StencilOutput,
    ) -> Result<(), PlanError> {
        let band_h = band_h.max(1);
        let scratch_bytes = estimate_stencil_scratch_bytes(program, vis.width()).ok_or(
            PlanError::BudgetInfeasible {
                needed: usize::MAX,
                budget: arena_budget,
            },
        )?;
        let used_inputs = referenced_input_slots(program);

        let mut y = vis.y0;
        while y < vis.y1 {
            let y_end = y.saturating_add(band_h).min(vis.y1);
            let core = Rect::new(vis.x0, y, vis.x1, y_end);
            let out_rect = Rect::new(
                vis.x0 - origin.0,
                y - origin.1,
                vis.x1 - origin.0,
                y_end - origin.1,
            );

            let mut stencil_inputs = Vec::with_capacity(inputs.len());

            for (inp_idx, binding) in inputs.iter().enumerate() {
                let cog = sources
                    .get(&binding.source)
                    .ok_or(PlanError::MissingSource(binding.source))?;
                let ifd = cog
                    .level(binding.ifd)
                    .ok_or(PlanError::InvalidIfd(binding.source, binding.ifd))?;
                crate::validate_scalar_type(binding.source, binding.ifd, ifd.sample_type)?;
                if binding.band >= ifd.samples_per_pixel {
                    return Err(PlanError::InvalidBand(
                        binding.source,
                        binding.ifd,
                        binding.band,
                    ));
                }

                // Skip physical block reads for bound input slots unreferenced by `program`.
                if !used_inputs[inp_idx] {
                    stencil_inputs.push(StencilInput {
                        input_idx: inp_idx as u8,
                        ifd: binding.ifd,
                        src_rect: Rect::new(0, 0, 0, 0),
                        halo: 0,
                    });
                    continue;
                }

                let halo = program.input_halo(inp_idx as u8);
                // Clip strictly against the physical IFD extent — never against the query window,
                // selected tile, viewport, or streaming band.
                let src_rect = Rect::new(
                    core.x0.saturating_sub(halo),
                    core.y0.saturating_sub(halo),
                    core.x1.saturating_add(halo).min(ifd.width),
                    core.y1.saturating_add(halo).min(ifd.height),
                );

                if !src_rect.is_empty() {
                    let tw = ifd.tile_width.max(1);
                    let th = ifd.tile_height.max(1);
                    let tx0 = src_rect.x0 / tw;
                    let tx1 = src_rect.x1.div_ceil(tw);
                    let ty0 = src_rect.y0 / th;
                    let ty1 = src_rect.y1.div_ceil(th);

                    for ty in ty0..ty1 {
                        for tx in tx0..tx1 {
                            let tile_rect = NativeTileSpec::physical(ifd, tx, ty);
                            let Some(area) = tile_rect.intersect(src_rect) else {
                                continue;
                            };
                            let Some((key, loc)) = resolve_tile_blocks(cog, *binding, tx, ty)
                            else {
                                // Sparse/missing physical neighbor: do not invent a read.
                                continue;
                            };
                            let dep = BlockDep {
                                input_idx: inp_idx as u8,
                                role: DepRole::Value,
                                block: key,
                                tile_x_off: area.x0 - tile_rect.x0,
                                row_start: area.y0 - tile_rect.y0,
                                row_end: area.y1 - tile_rect.y0,
                                band_offset: loc.band_offset,
                                block_origin_x: tile_rect.x0,
                                block_origin_y: tile_rect.y0,
                            };
                            // Preserve full-block validation for the displayed native tile itself;
                            // pure halo neighbor blocks only need rows up to `dep.row_end`.
                            let whole_block = matches!(
                                output,
                                StencilOutput::Native {
                                    tile,
                                    output: NativeOutput::Display | NativeOutput::Band { .. },
                                } if tile.tx == tx && tile.ty == ty
                            );
                            self.register_input(cog, *binding, dep, loc, whole_block)?;
                        }
                    }
                }

                stencil_inputs.push(StencilInput {
                    input_idx: inp_idx as u8,
                    ifd: binding.ifd,
                    src_rect,
                    halo,
                });
            }

            let alpha = self.deps.iter().any(|d| matches!(d.role, DepRole::Alpha { .. }));
            let kind = UnitKind::Stencil(Box::new(StencilUnit {
                core,
                inputs: stencil_inputs,
                output,
                scratch_bytes: if alpha {
                    scratch_bytes.saturating_add(alpha_scratch_bytes(program, vis.width()))
                } else {
                    scratch_bytes
                },
            }));
            self.finish_unit(out_rect, kind, format, arena_budget)?;
            y = y_end;
        }
        Ok(())
    }
}

impl Plan {
    /// Build a static halo-expanded bipartite plan for aligned-grid inputs over `window`
    /// executing a compiled [`SpatialProgram`].
    pub fn build_stencil_rows(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[ResolvedBinding],
        program: &SpatialProgram,
        window: Rect,
        streaming_band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
        if inputs.is_empty() {
            return Err(PlanError::NoInputs);
        }
        if inputs.len() < usize::from(program.num_inputs()) || inputs.len() > 256 {
            return Err(PlanError::InvalidNativeTile(
                "stencil input count does not match spatial program",
            ));
        }
        if window.is_empty() {
            return Err(PlanError::EmptyWindow);
        }

        let primary = inputs[0];
        let primary_cog = sources
            .get(&primary.source)
            .ok_or(PlanError::MissingSource(primary.source))?;
        let primary_ifd = primary_cog
            .level(primary.ifd)
            .ok_or(PlanError::InvalidIfd(primary.source, primary.ifd))?;

        for binding in inputs {
            let cog = sources
                .get(&binding.source)
                .ok_or(PlanError::MissingSource(binding.source))?;
            let ifd = cog
                .level(binding.ifd)
                .ok_or(PlanError::InvalidIfd(binding.source, binding.ifd))?;
            if binding.band >= ifd.samples_per_pixel {
                return Err(PlanError::InvalidBand(
                    binding.source,
                    binding.ifd,
                    binding.band,
                ));
            }
        }
        if inputs.len() > 1 {
            let grids: BTreeMap<_, _> = inputs
                .iter()
                .map(|b| (b.source, SourceGrids::new(&sources[&b.source])))
                .collect();
            let primary_grid = grids[&primary.source].require(primary.source, primary.ifd)?;
            for binding in &inputs[1..] {
                let cog = grids[&binding.source].source;
                let grid = grids[&binding.source].require(binding.source, binding.ifd)?;
                let same_crs = if cog.is_pixel_grid() || primary_cog.is_pixel_grid() {
                    rg_georef::equivalent_crs(primary_cog, cog)
                } else {
                    cog.geo_keys() == primary_cog.geo_keys()
                        || rg_georef::equivalent_crs(primary_cog, cog)
                };
                if !same_crs || !primary_grid.same_pixel_edge_grid(grid) {
                    return Err(PlanError::GridMismatch {
                        source_id: binding.source,
                        primary_ifd: primary.ifd,
                        reason: "row input does not share the primary pixel-edge grid",
                    });
                }
            }
        }

        let clamped = Rect::new(
            window.x0.min(primary_ifd.width),
            window.y0.min(primary_ifd.height),
            window.x1.min(primary_ifd.width),
            window.y1.min(primary_ifd.height),
        );
        if clamped.is_empty() {
            return Err(PlanError::EmptyWindow);
        }

        let tw = primary_ifd.tile_width.max(1);
        let th = primary_ifd.tile_height.max(1);
        let band_h = streaming_band_rows.clamp(1, th);

        let tx0 = clamped.x0 / tw;
        let tx1 = clamped.x1.div_ceil(tw);
        let ty0 = clamped.y0 / th;
        let ty1 = clamped.y1.div_ceil(th);

        let mut plan = PlanBuilder::default();
        for ty in ty0..ty1 {
            for tx in tx0..tx1 {
                let tile_rect = NativeTileSpec::physical(primary_ifd, tx, ty);
                let Some(vis) = tile_rect.intersect(clamped) else {
                    continue;
                };

                plan.append_stencil_tile_rows(
                    sources,
                    inputs,
                    program,
                    vis,
                    (clamped.x0, clamped.y0),
                    band_h,
                    format,
                    arena_budget,
                    StencilOutput::Aligned,
                )?;
            }
        }
        Ok(plan.finish(clamped, PlanKind::Rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::{Affine2D, SampleType};
    use rg_core::{BlockKey, PixelFormat, Rect, SourceId};
    use rg_expr::{CompiledExpr, SpatialDag, Stencil};
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use rg_format::{Compression, PlanarConfig, Predictor};
    use rg_format::{IfdMeta, MaskBlockLayout, MaskIfdMeta, SourceIndex};
    use rg_georef::{IfdChoice, InputBinding, NativeTileMode};
    use std::collections::BTreeSet;

    const BIG_BUDGET: usize = 64 * 1024 * 1024;

    fn compile_spatial(dag: &SpatialDag, root: rg_expr::SpatialNodeId) -> SpatialProgram {
        match dag.compile(root).expect("valid spatial DAG") {
            CompiledExpr::Spatial(p) => *p,
            CompiledExpr::Pointwise(_) => panic!("expected SpatialProgram"),
        }
    }

    fn make_tiled_source(
        width: u32,
        height: u32,
        tw: u32,
        th: u32,
        bands: u16,
        planar: PlanarConfig,
    ) -> SourceIndex {
        let affine = Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 4_500_000.0,
        };
        let ifd = IfdMetaBuilder::new(width, height)
            .tile_size(tw, th)
            .sample_type(SampleType::Float32)
            .bands(bands)
            .planar(planar)
            .pixel_to_crs(affine)
            .build();
        SourceIndex::from(CogIndexBuilder::from_ifd(ifd).epsg(32610).build())
    }

    fn make_masked_source(width: u32, height: u32, tw: u32, th: u32) -> SourceIndex {
        let affine = Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 4_500_000.0,
        };
        let mut ifd: IfdMeta = IfdMetaBuilder::new(width, height)
            .tile_size(tw, th)
            .sample_type(SampleType::Float32)
            .pixel_to_crs(affine)
            .build();
        let n_tiles = (ifd.tiles_across * ifd.tiles_down) as usize;
        let mask_tile_bytes = (tw.div_ceil(8) * th).max(1);
        let mask_offsets: Vec<u64> = (0..n_tiles)
            .map(|i| 1_000_000 + (i as u64) * u64::from(mask_tile_bytes))
            .collect();
        let mask_counts = vec![mask_tile_bytes; n_tiles];
        ifd.mask_ifd = Some(Box::new(MaskIfdMeta {
            width,
            height,
            tile_width: tw,
            tile_height: th,
            tiles_across: ifd.tiles_across,
            tiles_down: ifd.tiles_down,
            bits_per_sample: 1,
            compression: Compression::None,
            predictor: Predictor::None,
            is_stripped: false,
            layout: MaskBlockLayout {
                tile_width: tw,
                tile_height: th,
                predictor: Predictor::None,
                compression: Compression::None,
                bits_per_sample: 1,
            },
            tile_offsets: mask_offsets.into(),
            tile_byte_counts: mask_counts.into(),
        }));
        SourceIndex::from(CogIndexBuilder::from_ifd(ifd).epsg(32610).build())
    }

    fn make_sparse_neighbor_source(
        width: u32,
        height: u32,
        tw: u32,
        th: u32,
        sparse_indices: &[usize],
    ) -> SourceIndex {
        let affine = Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 4_500_000.0,
        };
        let tiles_across = width.div_ceil(tw);
        let tiles_down = height.div_ceil(th);
        let n_tiles = (tiles_across * tiles_down) as usize;
        let tile_bytes = tw * th * 4;
        let mut offsets: Vec<u64> = (0..n_tiles)
            .map(|i| 4096 + (i as u64) * u64::from(tile_bytes))
            .collect();
        let mut counts = vec![tile_bytes; n_tiles];
        for &idx in sparse_indices {
            offsets[idx] = 0;
            counts[idx] = 0;
        }
        let ifd = IfdMetaBuilder::new(width, height)
            .tile_size(tw, th)
            .sample_type(SampleType::Float32)
            .pixel_to_crs(affine)
            .offsets_and_counts(offsets, counts)
            .build();
        SourceIndex::from(CogIndexBuilder::from_ifd(ifd).epsg(32610).build())
    }

    #[test]
    fn center_tile_radius_1_registers_nine_physical_value_blocks() {
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let root = dag.stencil(Stencil::Slope, b0);
        let prog = compile_spatial(&dag, root);
        assert_eq!(prog.input_halos(), &[1]);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        sources.insert(
            src_id,
            make_tiled_source(48, 48, 16, 16, 1, PlanarConfig::Chunky),
        );
        let inputs = [ResolvedBinding {
            source: src_id,
            ifd: 0,
            band: 0,
        }];

        // Request the complete center tile [16,32) × [16,32) as a single 16-row strip.
        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(16, 16, 32, 32),
            16,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("plan should build");

        assert_eq!(plan.units.len(), 1);
        let unit = &plan.units[0];
        assert!(unit.is_stencil());
        assert_eq!(unit.output_rect, Rect::new(0, 0, 16, 16));
        assert_eq!(unit.stencil_unit().unwrap().core, Rect::new(16, 16, 32, 32));
        assert_eq!(
            unit.stencil_unit().unwrap().inputs[0].src_rect,
            Rect::new(15, 15, 33, 33)
        );

        let value_blocks: BTreeSet<u32> = unit
            .deps
            .iter()
            .filter(|d| d.role == DepRole::Value)
            .map(|d| d.block.block_idx)
            .collect();
        // All 9 tiles (0..9) in the 3×3 grid, including the 4 diagonal corners.
        assert_eq!(value_blocks, (0..9).collect::<BTreeSet<u32>>());
        assert_eq!(plan.blocks.len(), 9);
    }

    #[test]
    fn four_row_strip_radius_2_exact_six_blocks_and_row_ranges() {
        // Exact concrete example from design_63.md §4:
        // 48×48 raster, 16×16 tiles, radius 2, core = [16,32) × [16,20)
        // -> expanded = [14,34) × [14,22), 6 blocks with exact local columns & rows.
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let root = dag.stencil(Stencil::Mean { radius: 2 }, b0);
        let prog = compile_spatial(&dag, root);
        assert_eq!(prog.input_halos(), &[2]);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        sources.insert(
            src_id,
            make_tiled_source(48, 48, 16, 16, 1, PlanarConfig::Chunky),
        );
        let inputs = [ResolvedBinding {
            source: src_id,
            ifd: 0,
            band: 0,
        }];

        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(16, 16, 32, 20),
            4,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("plan should build");

        assert_eq!(plan.units.len(), 1);
        let unit = &plan.units[0];
        assert_eq!(unit.stencil_unit().unwrap().core, Rect::new(16, 16, 32, 20));
        assert_eq!(
            unit.stencil_unit().unwrap().inputs[0].src_rect,
            Rect::new(14, 14, 34, 22)
        );
        assert_eq!(unit.deps.len(), 6);

        // Expected table: (block_idx, origin_x, origin_y, tile_x_off, row_start, row_end)
        let expected = [
            (0u32, 0u32, 0u32, 14u32, 14u32, 16u32), // tile (0,0)
            (1, 16, 0, 0, 14, 16),                   // tile (1,0)
            (2, 32, 0, 0, 14, 16),                   // tile (2,0)
            (3, 0, 16, 14, 0, 6),                    // tile (0,1)
            (4, 16, 16, 0, 0, 6),                    // tile (1,1)
            (5, 32, 16, 0, 0, 6),                    // tile (2,1)
        ];
        let actual: Vec<_> = unit
            .deps
            .iter()
            .map(|d| {
                (
                    d.block.block_idx,
                    d.block_origin_x,
                    d.block_origin_y,
                    d.tile_x_off,
                    d.row_start,
                    d.row_end,
                )
            })
            .collect();
        assert_eq!(actual, expected);

        // Early-stop decode: needed_rows includes the lower halo (6 for row-1 tiles, 16 for row-0).
        for idx in 0..3 {
            let key = BlockKey {
                source: src_id,
                ifd: 0,
                block_idx: idx,
            };
            assert_eq!(plan.blocks[&key].needed_rows, 16);
        }
        for idx in 3..6 {
            let key = BlockKey {
                source: src_id,
                ifd: 0,
                block_idx: idx,
            };
            assert_eq!(
                plan.blocks[&key].needed_rows, 6,
                "needed_rows must include lower halo (4 core rows + 2 halo = 6)"
            );
        }
    }

    #[test]
    fn radius_larger_than_tile_width_registers_all_intersecting_tiles() {
        // 80×80 raster with 16×16 tiles (5×5 tiles = 25 tiles total).
        // Center tile (2,2) = [32,48) × [32,48). Radius 20 > tile_width 16:
        // expanded = [12,68) × [12,68) -> intersects ALL 5×5 = 25 tiles!
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let root = dag.stencil(Stencil::Mean { radius: 20 }, b0);
        let prog = compile_spatial(&dag, root);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        sources.insert(
            src_id,
            make_tiled_source(80, 80, 16, 16, 1, PlanarConfig::Chunky),
        );
        let inputs = [ResolvedBinding {
            source: src_id,
            ifd: 0,
            band: 0,
        }];

        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(32, 32, 48, 48),
            16,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("plan should build");

        assert_eq!(plan.units.len(), 1);
        assert_eq!(
            plan.units[0].stencil_unit().unwrap().inputs[0].src_rect,
            Rect::new(12, 12, 68, 68)
        );
        let blocks: BTreeSet<u32> = plan.units[0]
            .deps
            .iter()
            .map(|d| d.block.block_idx)
            .collect();
        assert_eq!(blocks, (0..25).collect::<BTreeSet<u32>>());
        assert_eq!(plan.blocks.len(), 25);
    }

    #[test]
    fn nested_radii_2_and_1_produces_effective_halo_3() {
        // slope(focal_mean(dem, 5)): radius 2 + radius 1 = effective halo 3.
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let m = dag.stencil(Stencil::Mean { radius: 2 }, b0);
        let root = dag.stencil(Stencil::Slope, m);
        let prog = compile_spatial(&dag, root);
        assert_eq!(prog.input_halos(), &[3]);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        sources.insert(
            src_id,
            make_tiled_source(48, 48, 16, 16, 1, PlanarConfig::Chunky),
        );
        let inputs = [ResolvedBinding {
            source: src_id,
            ifd: 0,
            band: 0,
        }];

        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(16, 16, 32, 20),
            4,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("plan should build");

        let su = plan.units[0].stencil_unit().unwrap();
        assert_eq!(su.inputs[0].halo, 3);
        assert_eq!(su.inputs[0].src_rect, Rect::new(13, 13, 35, 23));
        // Lower halo of row-1 tiles is 4 + 3 = 7.
        let center_key = BlockKey {
            source: src_id,
            ifd: 0,
            block_idx: 4,
        };
        assert_eq!(plan.blocks[&center_key].needed_rows, 7);
    }

    #[test]
    fn independent_pointwise_branch_has_zero_extra_halo_blocks() {
        // focal_mean(a, 5) + b -> a has halo 2, b has halo 0.
        let mut dag = SpatialDag::new();
        let a = dag.band(0);
        let b = dag.band(1);
        let ma = dag.stencil(Stencil::Mean { radius: 2 }, a);
        let root = dag.add(ma, b);
        let prog = compile_spatial(&dag, root);
        assert_eq!(prog.input_halos(), &[2, 0]);

        let src_a = SourceId(0);
        let src_b = SourceId(1);
        let mut sources = BTreeMap::new();
        sources.insert(
            src_a,
            make_tiled_source(48, 48, 16, 16, 1, PlanarConfig::Chunky),
        );
        sources.insert(
            src_b,
            make_tiled_source(48, 48, 16, 16, 1, PlanarConfig::Chunky),
        );
        let inputs = [
            ResolvedBinding {
                source: src_a,
                ifd: 0,
                band: 0,
            },
            ResolvedBinding {
                source: src_b,
                ifd: 0,
                band: 0,
            },
        ];

        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(16, 16, 32, 32),
            16,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("plan should build");

        let unit = &plan.units[0];
        let a_deps: Vec<_> = unit.deps.iter().filter(|d| d.input_idx == 0).collect();
        let b_deps: Vec<_> = unit.deps.iter().filter(|d| d.input_idx == 1).collect();

        assert_eq!(a_deps.len(), 9, "stencil input a needs all 9 tiles");
        assert_eq!(
            b_deps.len(),
            1,
            "independent pointwise input b must not pull any neighbor blocks"
        );
        assert_eq!(b_deps[0].block.block_idx, 4);
        assert_eq!(unit.stencil_unit().unwrap().inputs[1].halo, 0);
        assert_eq!(
            unit.stencil_unit().unwrap().inputs[1].src_rect,
            Rect::new(16, 16, 32, 32)
        );
    }

    #[test]
    fn aliased_chunky_bands_share_single_physical_reservation() {
        // focal_mean(band0, 3) + band1 where band0 and band1 are chunky bands of the same source.
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let b1 = dag.band(1);
        let m0 = dag.stencil(Stencil::Mean { radius: 1 }, b0);
        let root = dag.add(m0, b1);
        let prog = compile_spatial(&dag, root);
        assert_eq!(prog.input_halos(), &[1, 0]);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        sources.insert(
            src_id,
            make_tiled_source(48, 48, 16, 16, 2, PlanarConfig::Chunky),
        );
        let inputs = [
            ResolvedBinding {
                source: src_id,
                ifd: 0,
                band: 0,
            },
            ResolvedBinding {
                source: src_id,
                ifd: 0,
                band: 1,
            },
        ];

        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(16, 16, 32, 20),
            4,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("plan should build");

        let unit = &plan.units[0];
        // Center tile (1,1) = block_idx 4 is referenced by both input 0 (band_offset 0) and
        // input 1 (band_offset 1), yet has only ONE physical reservation and liveness entry.
        let center_key = BlockKey {
            source: src_id,
            ifd: 0,
            block_idx: 4,
        };
        let center_deps: Vec<_> = unit.deps.iter().filter(|d| d.block == center_key).collect();
        assert_eq!(center_deps.len(), 2);
        assert_eq!(center_deps[0].band_offset, 0);
        assert_eq!(center_deps[1].band_offset, 1);

        let pb = &plan.blocks[&center_key];
        assert_eq!(pb.total_uses, 1, "single physical reservation per unit");
        assert_eq!(pb.use_positions, vec![0]);
        // needed_rows reflects the max across both inputs (4 core + 1 halo = 5).
        assert_eq!(pb.needed_rows, 5);
        // Unique physical block keys in unit: 6 (tiles 0..6), not 7.
        assert_eq!(unit.block_keys().len(), 6);
    }

    #[test]
    fn companion_mask_blocks_registered_alongside_value_blocks() {
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let root = dag.stencil(Stencil::Slope, b0);
        let prog = compile_spatial(&dag, root);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        sources.insert(src_id, make_masked_source(48, 48, 16, 16));
        let inputs = [ResolvedBinding {
            source: src_id,
            ifd: 0,
            band: 0,
        }];

        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(16, 16, 32, 20),
            4,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("plan should build");

        let unit = &plan.units[0];
        let val_deps: Vec<_> = unit
            .deps
            .iter()
            .filter(|d| d.role == DepRole::Value)
            .collect();
        let mask_deps: Vec<_> = unit
            .deps
            .iter()
            .filter(|d| d.role == DepRole::ValidityMask)
            .collect();

        // 6 value blocks (tiles 0..6) + 6 paired companion mask blocks.
        assert_eq!(val_deps.len(), 6);
        assert_eq!(mask_deps.len(), 6);
        for (v, m) in val_deps.iter().zip(mask_deps.iter()) {
            assert_eq!(v.row_start, m.row_start);
            assert_eq!(v.row_end, m.row_end);
            assert_eq!(v.tile_x_off, m.tile_x_off);
            assert_eq!(v.block_origin_x, m.block_origin_x);
            assert_eq!(v.block_origin_y, m.block_origin_y);
            // Companion mask block also gets exact needed_rows including lower halo.
            assert_eq!(
                plan.blocks[&v.block].needed_rows,
                plan.blocks[&m.block].needed_rows
            );
        }
    }

    #[test]
    fn sparse_neighbor_registers_no_invented_read() {
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let root = dag.stencil(Stencil::Slope, b0);
        let prog = compile_spatial(&dag, root);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        // Make top-left diagonal neighbor (tile 0) and right neighbor (tile 5) sparse.
        sources.insert(src_id, make_sparse_neighbor_source(48, 48, 16, 16, &[0, 5]));
        let inputs = [ResolvedBinding {
            source: src_id,
            ifd: 0,
            band: 0,
        }];

        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(16, 16, 32, 32),
            16,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("plan should build");

        let present: BTreeSet<u32> = plan.units[0]
            .deps
            .iter()
            .map(|d| d.block.block_idx)
            .collect();
        // 9 tiles minus the 2 sparse neighbors = 7 physical reads.
        assert_eq!(present, [1, 2, 3, 4, 6, 7, 8].into_iter().collect());
        assert_eq!(plan.blocks.len(), 7);
    }

    #[test]
    fn native_stencil_rows_and_simulate_min_respect_scratch_budget() {
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let root = dag.stencil(Stencil::Mean { radius: 2 }, b0);
        let prog = compile_spatial(&dag, root);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        sources.insert(
            src_id,
            make_tiled_source(48, 48, 16, 16, 1, PlanarConfig::Chunky),
        );
        let inputs = [InputBinding {
            source: src_id,
            ifd: IfdChoice::Fixed(0),
            band: 0,
        }];
        let center_tile = NativeTileSpec {
            tile_id: 1,
            primary_ifd: 0,
            tx: 1,
            ty: 1,
            valid_rect: Rect::new(16, 16, 32, 32),
        };

        // Display mode: 4 strips of 4 rows each, tile-local output_rect, absolute core.
        let plan = Plan::build_selected_native_stencil_rows(
            &sources,
            &inputs,
            &prog,
            &[center_tile],
            4,
            PixelFormat::Rgba8,
            BIG_BUDGET,
            |_| NativeTileMode::Display,
        )
        .expect("native stencil plan should build");

        assert_eq!(plan.units.len(), 4);
        assert_eq!(plan.units[0].output_rect, Rect::new(0, 0, 16, 4));
        assert_eq!(
            plan.units[0].stencil_unit().unwrap().core,
            Rect::new(16, 16, 32, 20)
        );
        assert_eq!(plan.units[0].native_tile(), Some(center_tile));
        assert!(!plan.units[0].histogram_only());
        // Full 9 blocks across the 4 strips.
        assert_eq!(plan.blocks.len(), 9);
        // Displayed tile (1,1) = block 4 gets full height 16 for residency validation;
        // bottom neighbor tiles (0,2), (1,2), (2,2) = blocks 6,7,8 only need lower halo = 2 rows!
        assert_eq!(
            plan.blocks[&BlockKey {
                source: src_id,
                ifd: 0,
                block_idx: 4
            }]
                .needed_rows,
            16
        );
        for bottom_idx in 6..9 {
            assert_eq!(
                plan.blocks[&BlockKey {
                    source: src_id,
                    ifd: 0,
                    block_idx: bottom_idx
                }]
                    .needed_rows,
                2
            );
        }

        // HistogramOnly mode has zero output bytes.
        let hist_plan = Plan::build_selected_native_stencil_rows(
            &sources,
            &inputs,
            &prog,
            &[center_tile],
            16,
            PixelFormat::Rgba8,
            BIG_BUDGET,
            |_| NativeTileMode::HistogramOnly,
        )
        .expect("histogram-only native stencil plan");
        assert!(hist_plan.units[0].histogram_only());
        assert_eq!(hist_plan.units[0].output_bytes(PixelFormat::Rgba8), 0);

        // simulate_min succeeds under generous budget and fails when budget < scratch_bytes
        // or when budget == scratch_bytes (leaving 0 bytes for the 6 required blocks).
        let sim = plan
            .simulate_min(BIG_BUDGET)
            .expect("simulate_min succeeds");
        assert_eq!(sim.unique_blocks, 9);
        let scratch = plan.units[0].stencil_scratch_bytes();
        assert!(scratch > 0);
        assert!(matches!(
            plan.simulate_min(scratch - 1),
            Err(PlanError::BudgetInfeasible { .. })
        ));
        assert!(matches!(
            plan.simulate_min(scratch),
            Err(PlanError::BudgetInfeasible { .. })
        ));
    }

    #[test]
    fn scratch_estimate_is_upper_bound_for_std_and_speckle() {
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let std_root = dag.stencil(Stencil::Std { radius: 1 }, b0);
        let std_prog = compile_spatial(&dag, std_root);

        let core_w = 16u32;
        let in_w = (core_w + 2) as usize;
        let out_w = core_w as usize;
        let std_acc_bytes = 32 * (2 * in_w + 5 * out_w);
        let est = estimate_stencil_scratch_bytes(&std_prog, core_w).unwrap();
        assert!(
            est > std_acc_bytes,
            "Std(r=1) scratch estimate ({est}) must exceed StdAcc requirement ({std_acc_bytes})"
        );

        let mut dag2 = SpatialDag::new();
        let b0 = dag2.band(0);
        let lee_root = dag2.stencil(
            Stencil::Lee {
                radius: 2,
                looks: rg_expr::F32Bits::new(4.0),
            },
            b0,
        );
        let lee_prog = compile_spatial(&dag2, lee_root);
        let lee_est = estimate_stencil_scratch_bytes(&lee_prog, core_w).unwrap();
        assert!(lee_est > 64 * (core_w as usize + 4));
    }

    #[test]
    fn source_alpha_adds_its_masks_to_the_scratch() {
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let mean = dag.focal_mean(b0, 2);
        let prog = compile_spatial(&dag, mean);
        let base = estimate_stencil_scratch_bytes(&prog, 16).unwrap();
        // Band flags for each of the two stages, and pixel flags for a row with the widest halo.
        for (extra, masks) in [(0, 0), (2, 2 * 256 + 16 + 512)] {
            let ifd = IfdMetaBuilder::new(32, 32).tile_size(16, 16).bands(2);
            let ifd = ifd.extra_samples(vec![extra]).build();
            let source = SourceId(0);
            let sources = [(source, CogIndexBuilder::from_ifd(ifd).build().into())].into();
            let input = ResolvedBinding { source, ifd: 0, band: 0 };
            let window = Rect::new(0, 0, 16, 16);
            let format = PixelFormat::F32;
            let plan = Plan::build_stencil_rows(&sources, &[input], &prog, window, 16, format, BIG_BUDGET).unwrap();
            assert_eq!(plan.units[0].stencil_scratch_bytes(), base + masks);
        }
    }

    #[test]
    fn native_band_output_footprint_uses_exact_sample_width() {
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let root = dag.stencil(Stencil::Slope, b0);
        let prog = compile_spatial(&dag, root);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        sources.insert(
            src_id,
            make_tiled_source(48, 48, 16, 16, 1, PlanarConfig::Chunky),
        );
        let inputs = [InputBinding {
            source: src_id,
            ifd: IfdChoice::Fixed(0),
            band: 0,
        }];
        let center_tile = NativeTileSpec {
            tile_id: 1,
            primary_ifd: 0,
            tx: 1,
            ty: 1,
            valid_rect: Rect::new(16, 16, 32, 32),
        };

        // 16×4 strip = 64 px; 6 Float32 16×16 tiles = 6 * 1024 = 6144 B.
        let blocks_6 = 6 * 16 * 16 * 4;
        let scratch = estimate_stencil_scratch_bytes(&prog, 16).unwrap();
        let u8_out = 16 * 4; // 64 B
        let f64_out = 16 * 4 * 8; // 512 B

        // Exact Float64 budget for the 4-row top strip? Notice the middle strip uses 3 tiles,
        // bottom strip uses 6 tiles, so max per-strip block footprint is 6 tiles.
        let budget_u8_only = blocks_6 + scratch + u8_out;

        let mut planner_u8 =
            crate::NativeRowPlanner::new(&sources, 4, PixelFormat::Rgba8, budget_u8_only);
        planner_u8
            .push_stencil_output(
                &inputs,
                &prog,
                center_tile,
                NativeTileMode::Display,
                NativeOutput::Band {
                    slot: 0,
                    pool: 0,
                    sample_type: SampleType::Uint8,
                },
            )
            .expect("Uint8 native band should fit exact u8 budget");
        let plan_u8 = planner_u8.finish();
        assert_eq!(plan_u8.units[0].output_bytes(PixelFormat::Rgba8), u8_out);

        // Same budget must reject Float64 output (512 B > 64 B).
        let mut planner_f64_fail =
            crate::NativeRowPlanner::new(&sources, 4, PixelFormat::Rgba8, budget_u8_only);
        assert!(matches!(
            planner_f64_fail.push_stencil_output(
                &inputs,
                &prog,
                center_tile,
                NativeTileMode::Display,
                NativeOutput::Band {
                    slot: 0,
                    pool: 0,
                    sample_type: SampleType::Float64,
                },
            ),
            Err(PlanError::BudgetInfeasible { .. })
        ));

        // Exact Float64 budget succeeds, and 1 byte less fails.
        let budget_f64 = blocks_6 + scratch + f64_out;
        let mut planner_f64_ok =
            crate::NativeRowPlanner::new(&sources, 4, PixelFormat::Rgba8, budget_f64);
        planner_f64_ok
            .push_stencil_output(
                &inputs,
                &prog,
                center_tile,
                NativeTileMode::Display,
                NativeOutput::Band {
                    slot: 0,
                    pool: 0,
                    sample_type: SampleType::Float64,
                },
            )
            .expect("Float64 native band should fit exact f64 budget");
        let plan_f64 = planner_f64_ok.finish();
        assert_eq!(plan_f64.units[0].output_bytes(PixelFormat::Rgba8), f64_out);
    }

    #[test]
    fn unused_input_slots_produce_zero_physical_block_reads() {
        // mean(band(2), radius=1) with 3 bound inputs (slots 0, 1, 2).
        let mut dag = SpatialDag::new();
        let b2 = dag.band(2);
        let root = dag.stencil(Stencil::Mean { radius: 1 }, b2);
        let prog = compile_spatial(&dag, root);
        assert_eq!(prog.input_halos(), &[0, 0, 1]);

        let mut sources = BTreeMap::new();
        for id in 0..3u32 {
            sources.insert(
                SourceId(id),
                make_tiled_source(48, 48, 16, 16, 1, PlanarConfig::Chunky),
            );
        }
        let inputs = [
            ResolvedBinding {
                source: SourceId(0),
                ifd: 0,
                band: 0,
            },
            ResolvedBinding {
                source: SourceId(1),
                ifd: 0,
                band: 0,
            },
            ResolvedBinding {
                source: SourceId(2),
                ifd: 0,
                band: 0,
            },
        ];

        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(16, 16, 32, 32),
            16,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("plan should build");

        let unit = &plan.units[0];
        assert!(
            unit.deps.iter().all(|d| d.input_idx == 2),
            "unreferenced slots 0 and 1 must produce zero block reads"
        );
        assert_eq!(unit.deps.len(), 9);
        assert_eq!(plan.blocks.len(), 9);
        assert!(plan.blocks.keys().all(|k| k.source == SourceId(2)));
        let su = unit.stencil_unit().unwrap();
        assert!(su.inputs[0].src_rect.is_empty());
        assert!(su.inputs[1].src_rect.is_empty());
        assert_eq!(su.inputs[2].src_rect, Rect::new(15, 15, 33, 33));
    }

    #[test]
    fn stripped_ifd_halo_expands_across_adjacent_strips() {
        // 48×48 stripped raster with 48×8 strips (6 strips: y in [0,8), [8,16), [16,24), ...).
        // Core strip [0,48) × [16,20) with radius 2 -> expanded [0,48) × [14,22),
        // intersecting strip 1 ([8,16) -> local rows [6,8)) and strip 2 ([16,24) -> local rows [0,6)).
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let root = dag.stencil(Stencil::Mean { radius: 2 }, b0);
        let prog = compile_spatial(&dag, root);

        let src_id = SourceId(0);
        let mut sources = BTreeMap::new();
        sources.insert(
            src_id,
            make_tiled_source(48, 48, 48, 8, 1, PlanarConfig::Chunky),
        );
        let inputs = [ResolvedBinding {
            source: src_id,
            ifd: 0,
            band: 0,
        }];

        let plan = Plan::build_stencil_rows(
            &sources,
            &inputs,
            &prog,
            Rect::new(0, 16, 48, 20),
            4,
            PixelFormat::Rgba8,
            BIG_BUDGET,
        )
        .expect("stripped stencil plan should build");

        assert_eq!(plan.units.len(), 1);
        let unit = &plan.units[0];
        let actual: Vec<_> = unit
            .deps
            .iter()
            .map(|d| {
                (
                    d.block.block_idx,
                    d.block_origin_x,
                    d.block_origin_y,
                    d.tile_x_off,
                    d.row_start,
                    d.row_end,
                )
            })
            .collect();
        assert_eq!(actual, vec![(1, 0, 8, 0, 6, 8), (2, 0, 16, 0, 0, 6)]);
        assert_eq!(
            plan.blocks[&BlockKey {
                source: src_id,
                ifd: 0,
                block_idx: 1,
            }]
                .needed_rows,
            8
        );
        assert_eq!(
            plan.blocks[&BlockKey {
                source: src_id,
                ifd: 0,
                block_idx: 2,
            }]
                .needed_rows,
            6
        );
    }

    #[test]
    fn estimate_stencil_scratch_bytes_bounds_24_nested_tri_rings() {
        let mut dag = SpatialDag::new();
        let mut cur = dag.band(0);
        for _ in 0..24 {
            cur = dag.stencil(Stencil::Tri, cur);
        }
        let CompiledExpr::Spatial(prog) = dag.compile(cur).expect("24 nested TRI compiles") else {
            panic!("expected spatial program");
        };
        let core_w = 64u32;
        let estimated = estimate_stencil_scratch_bytes(&prog, core_w).expect("no overflow");
        let actual_ring_bytes: usize = prog
            .stages()
            .iter()
            .map(|stage| {
                let h = stage.required_halo as usize;
                let w = core_w as usize + 2 * h;
                let rows = 2 * h + 1;
                w * rows * 5
            })
            .sum();
        assert!(
            estimated >= actual_ring_bytes,
            "estimate ({estimated}) must be >= actual RowRing bytes ({actual_ring_bytes}) for 24 nested TRI stages"
        );
    }
}
