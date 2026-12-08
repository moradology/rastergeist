use super::*;

/// Optional target grid for CRS reprojection / arbitrary affine warps.
#[derive(Debug, Clone)]
pub struct ReprojTarget {
    pub dst_crs: CrsModel,
    /// Destination pixel `(px, py)` -> destination CRS `(x, y)`.
    pub dst_pixel_to_crs: Affine2D,
    pub width: u32,
    pub height: u32,
    /// Compact output unit patch size (e.g. 64 or 128 pixels).
    pub patch_size: u32,
    /// Halo pixels around source footprint (`0` for nearest, `1` for bilinear).
    pub resample_halo: u32,
}

/// Plan-level reprojection context shared across all units (used by `rg-exec` to compute
/// on-the-fly `fill_adaptive_grid` coordinates per unit without retaining viewport-sized arrays).
#[derive(Debug, Clone)]
pub struct ReprojPlanMeta {
    pub dst_crs: CrsModel,
    pub dst_pixel_to_crs: Affine2D,
    pub src_crs_models: Vec<CrsModel>,
    pub(crate) src_grids: Vec<GeoGrid>,
    pub resolved_ifds: Vec<u16>,
}

/// Select the coarsest overview IFD in `cog` whose pixel scale is still `<= target_scale * 1.15`.
pub fn select_overview(cog: &CogIndex, target_scale: f64) -> u16 {
    let grids = SourceGrids::new(cog);
    cog.ifds
        .iter()
        .enumerate()
        .filter_map(|(idx, _)| {
            let grid = grids.get(idx as u16).ok()?;
            let a = grid.pixel_to_crs;
            let scale = a.a.hypot(a.d).max(a.b.hypot(a.e));
            (scale > 0. && scale <= target_scale * 1.15).then_some((scale, idx as u16))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(0, |(_, idx)| idx)
}

/// Select the coarsest compatible overview IFD in `cog` for a reprojected `target` using the
/// local Jacobian in **source IFD0 pixels per destination pixel** (CRS-agnostic: works identically
/// for EPSG:4326 degrees, UTM meters, Albers, rotated grids, and Web Mercator `cos(lat)` stretch).
pub fn select_overview_for_target(
    cog: &CogIndex,
    src_crs: &CrsModel,
    target: &ReprojTarget,
) -> u16 {
    select_cached_overview(&SourceGrids::new(cog), src_crs, target)
}

fn select_cached_overview(grids: &SourceGrids, src_crs: &CrsModel, target: &ReprojTarget) -> u16 {
    if grids.cog.ifds.len() <= 1 {
        return 0;
    }
    let Ok(grid) = grids.get(0) else {
        return 0;
    };
    let Some(inverse) = target.dst_pixel_to_crs.invert() else {
        return 0;
    };
    let view = TargetProjection {
        center_x: target
            .dst_pixel_to_crs
            .forward(
                f64::from(target.width) * 0.5,
                f64::from(target.height) * 0.5,
            )
            .0,
        grid,
        src_crs,
        target,
        inverse,
    };
    let ratio = camera::target_scale(
        &view,
        [0., 0., f64::from(target.width), f64::from(target.height)],
    );
    overview_levels(grids)
        .into_iter()
        .rfind(|&(dec, _)| dec <= ratio * 1.15)
        .map_or(0, |(_, idx)| idx)
}

struct TargetProjection<'a> {
    grid: &'a GeoGrid,
    center_x: f64,
    src_crs: &'a CrsModel,
    target: &'a ReprojTarget,
    inverse: Affine2D,
}

impl camera::ViewProjection for TargetProjection<'_> {
    fn grid(&self) -> &GeoGrid {
        self.grid
    }
    fn forward(&self, p: [f64; 2]) -> Option<[f64; 2]> {
        let (x, y) = self.grid.project_edge(p[0], p[1]);
        let (x, y) = self.src_crs.transform_point(&self.target.dst_crs, x, y)?;
        let x = grid::nearest_world_x(&self.target.dst_crs, x, self.center_x);
        Some(self.inverse.forward(x, y).into())
    }
    fn inverse(&self, p: [f64; 2]) -> Option<[f64; 2]> {
        let (x, y) = self.target.dst_pixel_to_crs.forward(p[0], p[1]);
        let (x, y) = self.target.dst_crs.transform_point(self.src_crs, x, y)?;
        Some(self.grid.unproject_in_crs(self.src_crs, x, y).into())
    }
}

fn overview_levels(grids: &SourceGrids) -> Vec<(f64, u16)> {
    let cog = grids.cog;
    let mut levels: Vec<_> = cog
        .ifds
        .iter()
        .enumerate()
        .filter(|(_, d)| d.samples_per_pixel == cog.ifds[0].samples_per_pixel)
        .filter_map(|(idx, _)| {
            grids
                .get(idx as u16)
                .ok()
                .map(|grid| (grid.decimation(), idx as u16))
        })
        .collect();
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    levels.dedup_by(|a, b| a.0 == b.0);
    levels
}

/// Build a static bipartite plan with full CRS reprojection using `cogzilla-proj::fill_adaptive_grid`.
pub fn build_reprojected(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    target: &ReprojTarget,
    arena_budget: usize,
) -> Result<(Plan, ReprojPlanMeta), PlanError> {
    build_reprojected_with_format(sources, inputs, target, PixelFormat::Rgba8, arena_budget)
}

pub fn build_reprojected_with_format(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    target: &ReprojTarget,
    format: PixelFormat,
    arena_budget: usize,
) -> Result<(Plan, ReprojPlanMeta), PlanError> {
    if inputs.is_empty() {
        return Err(PlanError::NoInputs);
    }
    if target.width == 0 || target.height == 0 {
        return Err(PlanError::EmptyWindow);
    }

    let grids = source_grids(sources, inputs)?;
    let mut src_crs_models: Vec<CrsModel> = Vec::with_capacity(inputs.len());
    let mut resolved_ifds: Vec<u16> = Vec::with_capacity(inputs.len());
    for inp in inputs {
        let cog = sources
            .get(&inp.source)
            .ok_or(PlanError::MissingSource(inp.source))?;
        let crs = CrsModel::from_geo_keys(&cog.geo_keys).map_err(|err| {
            if cog.epsg().is_none() {
                PlanError::MissingSourceCrs(inp.source)
            } else {
                PlanError::Proj(err.to_string())
            }
        })?;
        let ifd_idx = match inp.ifd_choice {
            IfdChoice::Fixed(i) => i,
            IfdChoice::Auto => select_cached_overview(&grids[&inp.source], &crs, target),
        };
        let ifd = cog
            .ifds
            .get(usize::from(ifd_idx))
            .ok_or(PlanError::InvalidIfd(inp.source, ifd_idx))?;
        if inp.band >= ifd.samples_per_pixel {
            return Err(PlanError::InvalidBand(inp.source, ifd_idx, inp.band));
        }
        src_crs_models.push(crs);
        resolved_ifds.push(ifd_idx);
    }

    // Feasibility ladder: patch 64 -> 32 -> 16, then step Auto inputs to coarser IFDs if needed.
    let mut patch_candidates = Vec::new();
    let mut p = target.patch_size.max(16);
    loop {
        patch_candidates.push(p);
        if p <= 16 {
            break;
        }
        p = (p / 2).max(16);
    }

    let mut last_err = None;
    loop {
        for &patch in &patch_candidates {
            match try_build_reprojected_with_patch(
                sources,
                inputs,
                &grids,
                &src_crs_models,
                &resolved_ifds,
                target,
                patch,
                format,
                arena_budget,
            ) {
                Ok(result) => return Ok(result),
                Err(e @ PlanError::BudgetInfeasible { .. }) => {
                    last_err = Some(e);
                }
                Err(e) => return Err(e),
            }
        }
        // Try stepping Auto inputs to their next coarser compatible overview IFD.
        let mut stepped = false;
        for (i, inp) in inputs.iter().enumerate() {
            if inp.ifd_choice != IfdChoice::Auto {
                continue;
            }
            let grids = &grids[&inp.source];
            let cur = grids.require(inp.source, resolved_ifds[i])?.decimation();
            if let Some((_, next_idx)) = overview_levels(grids)
                .into_iter()
                .find(|&(dec, _)| dec > cur)
            {
                resolved_ifds[i] = next_idx;
                stepped = true;
            }
        }
        if !stepped {
            break;
        }
    }
    Err(last_err.unwrap())
}

#[allow(clippy::too_many_arguments)]
fn try_build_reprojected_with_patch(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    grids: &BTreeMap<SourceId, SourceGrids>,
    src_crs_models: &[CrsModel],
    resolved_ifds: &[u16],
    target: &ReprojTarget,
    patch: u32,
    format: PixelFormat,
    arena_budget: usize,
) -> Result<(Plan, ReprojPlanMeta), PlanError> {
    let halo = target.resample_halo;
    let meta = ReprojPlanMeta {
        dst_crs: target.dst_crs.clone(),
        dst_pixel_to_crs: target.dst_pixel_to_crs,
        src_crs_models: src_crs_models.to_vec(),
        src_grids: inputs
            .iter()
            .zip(resolved_ifds)
            .map(|(inp, &idx)| grids[&inp.source].require(inp.source, idx).cloned())
            .collect::<Result<_, _>>()?,
        resolved_ifds: resolved_ifds.to_vec(),
    };
    let mut units: Vec<PlannedUnit> = Vec::new();
    let mut blocks: BTreeMap<BlockKey, PlannedBlock> = BTreeMap::new();
    let mut block_to_units: BTreeMap<BlockKey, Vec<UnitId>> = BTreeMap::new();

    // Reusable scratch u/v buffers for bounds discovery (never stored on PlannedUnit!).
    let max_px = (patch as usize) * (patch as usize);
    let mut u_scratch = vec![f32::NAN; max_px];
    let mut v_scratch = vec![f32::NAN; max_px];

    let py_count = target.height.div_ceil(patch);
    let px_count = target.width.div_ceil(patch);

    for py in 0..py_count {
        for px in 0..px_count {
            let x0 = px * patch;
            let y0 = py * patch;
            let x1 = (x0 + patch).min(target.width);
            let y1 = (y0 + patch).min(target.height);
            let out_rect = Rect::new(x0, y0, x1, y1);
            let uw = out_rect.width() as usize;
            let uh = out_rect.height() as usize;

            let unit_id = UnitId(units.len() as u32);
            let order_idx = units.len();

            let mut deps: Vec<BlockDep> = Vec::new();
            let mut warps: Vec<UnitInputWarp> = Vec::with_capacity(inputs.len());
            let mut min_unit_bytes = 0u128;
            let mut seen_in_unit = BTreeSet::new();

            for (inp_idx, binding) in inputs.iter().enumerate() {
                let ifd_idx = resolved_ifds[inp_idx];
                let cog = &sources[&binding.source];
                let ifd = &cog.ifds[ifd_idx as usize];
                let (bounds, _) = meta.fill_patch(
                    inp_idx,
                    out_rect,
                    [0, 0],
                    &mut u_scratch[..uw * uh],
                    &mut v_scratch[..uw * uh],
                );
                let band_offset = match ifd.planar_config {
                    PlanarConfig::Chunky => binding.band,
                    PlanarConfig::Planar => 0,
                };

                if bounds.is_empty() {
                    warps.push(UnitInputWarp {
                        input_idx: inp_idx as u8,
                        ifd: ifd_idx,
                        band_offset,
                        src_rect: Rect::new(0, 0, 0, 0),
                    });
                    continue;
                }

                let src_rect = Rect::new(
                    bounds.x0.saturating_sub(halo),
                    bounds.y0.saturating_sub(halo),
                    bounds.x1.saturating_add(halo).min(ifd.width),
                    bounds.y1.saturating_add(halo).min(ifd.height),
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
                            let Some((block_idx, loc)) =
                                tile_block_index(ifd, tx, ty, binding.band)
                            else {
                                continue;
                            };
                            let TileLocation::Data { offset, len } = loc else {
                                continue;
                            };
                            let key = BlockKey::tiff(binding.source, ifd_idx, block_idx);
                            let spec = BlockSpec::from_ifd(
                                ifd,
                                block_idx,
                                cog.nodata_f64.or_else(|| cog.nodata.map(f64::from)),
                            );
                            let pb = blocks.entry(key).or_insert_with(|| PlannedBlock {
                                key,
                                offset,
                                compressed_len: len,
                                spec,
                                total_uses: 0,
                                use_positions: Vec::new(),
                                needed_rows: 0,
                            });
                            if seen_in_unit.insert(key) {
                                pb.total_uses += 1;
                                pb.use_positions.push(order_idx);
                                block_to_units.entry(key).or_default().push(unit_id);
                                min_unit_bytes += decoded_bytes(spec);
                            }

                            let block_y0 = ty * th;
                            let row_start = src_rect.y0.saturating_sub(block_y0);
                            // src_rect already includes the resampling halo.
                            let row_end = (src_rect.y1.saturating_sub(block_y0)).min(spec.height);
                            pb.needed_rows = pb.needed_rows.max(row_end);

                            deps.push(BlockDep {
                                input_idx: inp_idx as u8,
                                block: key,
                                slice: 0,
                                tile_x_off: 0,
                                row_start,
                                row_end,
                                band_offset,
                                block_origin_x: tx * tw,
                                block_origin_y: block_y0,
                            });
                        }
                    }
                }

                warps.push(UnitInputWarp {
                    input_idx: inp_idx as u8,
                    ifd: ifd_idx,
                    band_offset,
                    src_rect,
                });
            }

            check_footprint(min_unit_bytes, out_rect, Some(format), arena_budget)?;

            units.push(PlannedUnit {
                id: unit_id,
                order_idx,
                output_rect: out_rect,
                deps,
                native_tile: None,
                histogram_only: false,
                warps: Some(warps),
            });
        }
    }

    Ok((
        Plan {
            window: Rect::new(0, 0, target.width, target.height),
            units,
            blocks,
            block_to_units,
        },
        meta,
    ))
}
