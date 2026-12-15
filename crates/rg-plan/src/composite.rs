//! Static reductions over registered tiles or a common destination grid.
use super::*;
use rg_core::{Algebra, CompositeKind, SceneIndex};

pub type AccId = usize;

/// Raw interval for a key-first value input at its physical sample plane.
/// Readout shares this proof because a warm cursor may lie outside the last render.
pub fn key_first_input_bound(
    ty: rg_core::SampleType,
    nodata: Option<f64>,
    key: BlockKey,
    plane: u16,
    stats: Option<&dyn BlockStats>,
) -> Option<rg_expr::AbsVal> {
    use rg_core::SampleType::*;
    if nodata.is_none() && matches!(ty, Uint8 | Int8 | Uint16 | Int16 | Uint32 | Int32) {
        Some(rg_expr::AbsVal {
            validity: rg_expr::Validity3::AllValid,
            nan: false,
            lo: i32::MIN as f32,
            hi: u32::MAX as f32,
        })
    } else {
        stats?.abs(key, plane.into(), nodata)
    }
}

// Preserve the original 16 × 16 scratch reservation, including clipped patches.
const CELL_EDGE: u32 = 16;

/// Group adjacent columns in the same global chunk. pure-proj's cross-CRS
/// Warp::visit_row projects all 64 points even for a partial chunk. Trading
/// rows for columns gives 64 × 4 batches without growing the VM or scratch.
pub fn composite_cells(rect: Rect) -> impl Iterator<Item = Rect> {
    const CHUNK: u32 = 64;
    let capacity = composite_cell_pixels(rect) as u32;
    // A patch under four rows tall may not have room for even one full chunk.
    let width = rect.width().min(capacity).clamp(1, CHUNK);
    let height = (capacity / width).max(1);
    (rect.y0..rect.y1)
        .step_by(height as usize)
        .flat_map(move |y| {
            let mut x = rect.x0;
            let bottom = y.saturating_add(height).min(rect.y1);
            std::iter::from_fn(move || {
                if x >= rect.x1 {
                    return None;
                }
                let end = x.saturating_add(width.min(CHUNK - x % CHUNK)).min(rect.x1);
                let cell = Rect::new(x, y, end, bottom);
                x = end;
                Some(cell)
            })
        })
}

pub fn composite_cell_pixels(rect: Rect) -> usize {
    (rect.width().min(CELL_EDGE) * rect.height().min(CELL_EDGE)) as usize
}

fn warp_scratch_bytes(rect: Rect, slots: usize) -> usize {
    // Two projection coordinates and the primary footprint, plus f32 value,
    // validity byte and VM view per input. Fused reads use the scratch serially.
    composite_cell_pixels(rect) * (9 + 5 * slots) + slots * size_of::<rg_kernel::RowView>()
}

/// Internal mask cache entries share the parent source and IFD but never its data block ID.
pub(super) const MASK_INDEX: u32 = 1 << 31;

pub fn mask_block_key(data: BlockKey, spatial: u32) -> BlockKey {
    BlockKey {
        block_idx: MASK_INDEX | spatial,
        ..data
    }
}

/// Internal mask of `ifd` covering the same raster with a decodable depth and codec.
/// Its tiling may differ from the data IFD's (see [`internal_mask_block`]).
pub(super) fn eligible_mask(ifd: &rg_format::IfdMeta) -> Option<&rg_format::MaskIfdMeta> {
    let mask = ifd.mask_ifd.as_deref()?;
    if (mask.width, mask.height) != (ifd.width, ifd.height)
        || !matches!(mask.bits_per_sample, 1 | 8)
        || (mask.bits_per_sample == 1 && mask.predictor != cogzilla_codec::Predictor::None)
        || !matches!(
            mask.compression,
            cogzilla_codec::Compression::None
                | cogzilla_codec::Compression::Deflate
                | cogzilla_codec::Compression::Lzw
                | cogzilla_codec::Compression::Zstd
        )
        || ifd.tile_offsets.len() > MASK_INDEX as usize
    {
        return None;
    }
    Some(mask)
}

/// Eligible physical internal mask IFD entry matching a data block's grid and tiling.
/// Tile-row consumers reuse the data dependency's rows and columns for the mask.
pub fn internal_mask_block(
    cog: &CogIndex,
    data: BlockKey,
) -> Option<(BlockKey, &rg_format::MaskIfdMeta)> {
    if data.block_idx & MASK_INDEX != 0 {
        return None;
    }
    let ifd = cog.ifds.get(usize::from(data.ifd))?;
    let mask = eligible_mask(ifd)?;
    if (mask.tile_width, mask.tile_height) != (ifd.tile_width, ifd.tile_height) {
        return None;
    }
    let tiles = ifd
        .tiles_across
        .checked_mul(ifd.tiles_down)
        .filter(|&n| n > 0 && n <= MASK_INDEX)?;
    Some((mask_block_key(data, data.block_idx % tiles), mask))
}

pub(super) fn mask_spec(mask: &rg_format::MaskIfdMeta, idx: u32, data: BlockSpec) -> BlockSpec {
    BlockSpec {
        width: mask.tile_width,
        height: mask.block_height(idx as usize),
        sample_type: if mask.bits_per_sample == 1 {
            rg_core::SampleType::Uint1
        } else {
            rg_core::SampleType::Uint8
        },
        layout: rg_format::SampleLayout::Interleaved { spp: 1 },
        samples_per_pixel: 1,
        compression: mask.compression,
        predictor: mask.predictor,
        planar_config: PlanarConfig::Chunky,
        photometric: 4,
        nodata: Some(0.),
        ..data
    }
}

/// Eligible physical mask entry for a Count whose expression preserves input validity.
pub fn count_mask_block(
    cog: &CogIndex,
    data: BlockKey,
) -> Option<(BlockKey, &rg_format::MaskIfdMeta)> {
    let ifd = cog.ifds.get(usize::from(data.ifd))?;
    if !matches!(
        ifd.sample_type,
        rg_core::SampleType::Uint8
            | rg_core::SampleType::Int8
            | rg_core::SampleType::Uint16
            | rg_core::SampleType::Int16
            | rg_core::SampleType::Uint32
            | rg_core::SampleType::Int32
    ) || cog.nodata.is_some()
        || cog.nodata_f64.is_some()
    {
        return None;
    }
    internal_mask_block(cog, data)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopOrder {
    #[default]
    PainterRoundRobin,
    TimeMajor,
    SpaceMajor {
        band_rows: u32,
    },
    PointSeries,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldOrder {
    Any,
    /// Includes the next canonical contributor. Only the remaining slots need staging.
    Canonical {
        window: u16,
    },
}

#[derive(Clone, Debug)]
pub enum AccRead {
    Aligned { tile: Option<NativeTileSpec> },
    Warped(Vec<UnitInputWarp>),
}

#[derive(Clone, Debug)]
pub struct AccumulatorSpec {
    pub id: AccId,
    pub rect: Rect,
    pub tile: Option<NativeTileSpec>,
    /// State, permitted out-of-order words and the largest warped read’s cell scratch.
    pub bytes: usize,
    pub contributors: u16,
    /// The first contributor sweep ranks scenes from their key blocks alone.
    pub key_first: bool,
    pub fold: FoldOrder,
    pub first_use: usize,
    pub last_use: usize,
}

#[derive(Clone, Debug)]
pub enum CompositeGrid {
    Native { tiles: Vec<NativeTileSpec> },
    Viewport(ReprojTarget),
}

fn resolution(meta: &ReprojPlanMeta, (x, y): (f64, f64)) -> Option<f64> {
    let src = &meta.src_crs_models[0];
    let grid = &meta.src_grids[0];
    let (x, y) = meta.dst_crs.transformer_to(src).point(x, y).ok()?;
    let (u, v) = grid.unproject_in_crs(src, x, y);
    let to_dst = src.transformer_to(&meta.dst_crs);
    let project = |u, v| {
        let (x, y) = grid.project_edge(u, v);
        to_dst.point(x, y).ok()
    };
    let (x, y) = project(u, v)?;
    let (xx, xy) = project(u + 1., v)?;
    let (yx, yy) = project(u, v + 1.)?;
    let dx = |xx| rg_georef::nearest_world_x(&meta.dst_crs, xx, x) - x;
    let scale = (dx(xx) * (yy - y) - dx(yx) * (xy - y)).abs().sqrt();
    (scale.is_finite() && scale > 0.).then_some(scale)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Schedule<'a> {
    /// Existing monoid policy, including its canonical reorder window.
    Adaptive,
    /// A complete output region survives a sweep of every scene.
    SceneSweep,
    /// Fuse all scene reads for one bounded band.
    Band(&'a BTreeMap<BlockKey, u32>),
}

impl Plan {
    pub fn build_composite(
        sources: &BTreeMap<SourceId, CogIndex>,
        stack: &[Vec<InputBinding>],
        grid: CompositeGrid,
        kind: CompositeKind,
        arena: usize,
        rows: u32,
    ) -> Result<Plan, PlanError> {
        Self::build_composite_with_validity(sources, stack, grid, kind, arena, rows, true)
    }

    /// For an arbitrary expression, input validity alone need not determine output validity.
    pub fn build_composite_with_validity(
        sources: &BTreeMap<SourceId, CogIndex>,
        stack: &[Vec<InputBinding>],
        grid: CompositeGrid,
        kind: CompositeKind,
        arena: usize,
        rows: u32,
        identity_validity: bool,
    ) -> Result<Plan, PlanError> {
        Self::build_composite_with_windows(
            sources,
            stack,
            grid,
            kind,
            arena,
            rows,
            identity_validity,
            &BTreeMap::new(),
        )
    }

    /// `windows` bounds Zstd frame history in bytes for the current source
    /// revision. An unknown window is conservatively costed as a whole block.
    pub fn build_composite_with_windows(
        sources: &BTreeMap<SourceId, CogIndex>,
        stack: &[Vec<InputBinding>],
        grid: CompositeGrid,
        kind: CompositeKind,
        arena: usize,
        rows: u32,
        identity_validity: bool,
        windows: &BTreeMap<BlockKey, u32>,
    ) -> Result<Plan, PlanError> {
        if matches!(kind.algebra(), Algebra::OrderStatistic) {
            if let CompositeKind::Percentile { q_bits } = kind
                && !(0.0..=1.0).contains(&f32::from_bits(q_bits))
            {
                return Err(PlanError::InvalidComposite("percentile must be in [0, 1]"));
            }
            return Self::plan_banded_composite(
                sources,
                stack,
                &grid,
                kind,
                arena,
                rows,
                identity_validity,
                windows,
            );
        }
        match Self::plan_monoid(
            sources,
            stack,
            grid.clone(),
            kind,
            arena,
            rows,
            identity_validity,
        ) {
            Err(PlanError::BudgetInfeasible { .. }) => Self::plan_banded_composite(
                sources,
                stack,
                &grid,
                kind,
                arena,
                rows,
                identity_validity,
                windows,
            ),
            result => result,
        }
    }

    fn plan_monoid(
        sources: &BTreeMap<SourceId, CogIndex>,
        stack: &[Vec<InputBinding>],
        grid: CompositeGrid,
        kind: CompositeKind,
        arena: usize,
        rows: u32,
        identity_validity: bool,
    ) -> Result<Self, PlanError> {
        // Keep complete tiles together when possible. Under a tighter cap, try
        // smaller strips / destination patches and verify physical block liveness again.
        let mut grid = grid;
        let mut native_rows = u32::MAX;
        let mut tried_viewport_sweep = false;
        let mut min_needed = usize::MAX;
        loop {
            match Self::try_composite(
                sources,
                stack,
                &grid,
                kind,
                arena,
                native_rows,
                identity_validity,
                Schedule::Adaptive,
            ) {
                Err(PlanError::BudgetInfeasible { needed, .. }) => {
                    min_needed = min_needed.min(needed);
                    match &mut grid {
                        CompositeGrid::Native { tiles } => {
                            let height = tiles
                                .iter()
                                .map(|t| t.valid_rect.height())
                                .max()
                                .unwrap_or(1)
                                .min(native_rows);
                            if height <= 1 {
                                return Err(PlanError::BudgetInfeasible {
                                    needed: min_needed,
                                    budget: arena,
                                });
                            }
                            native_rows = (height / 2).max(1).min(rows.max(1));
                        }
                        CompositeGrid::Viewport(target) if !tried_viewport_sweep => {
                            tried_viewport_sweep = true;
                            // Patches can share a block from every scene. A scene sweep over
                            // the complete output lets the decoder release each scene immediately.
                            let pixels = u64::from(target.width) * u64::from(target.height);
                            let count = u16::try_from(stack.len()).unwrap_or(u16::MAX);
                            let state = pixels.saturating_mul(kind.state_bytes(count) as u64);
                            let extent = target.width.max(target.height);
                            if state <= arena as u64 && extent > target.patch_size {
                                let mut sweep = target.clone();
                                sweep.patch_size = extent;
                                match Self::try_composite(
                                    sources,
                                    stack,
                                    &CompositeGrid::Viewport(sweep),
                                    kind,
                                    arena,
                                    native_rows,
                                    identity_validity,
                                    Schedule::Adaptive,
                                ) {
                                    Ok(plan) => return Ok(plan),
                                    Err(PlanError::BudgetInfeasible { needed, .. }) => {
                                        min_needed = min_needed.min(needed);
                                    }
                                    Err(other) => return Err(other),
                                }
                            }
                            if target.patch_size <= 16 {
                                return Err(PlanError::BudgetInfeasible {
                                    needed: min_needed,
                                    budget: arena,
                                });
                            }
                            target.patch_size = (target.patch_size / 2).max(16);
                        }
                        CompositeGrid::Viewport(target) if target.patch_size > 16 => {
                            target.patch_size = (target.patch_size / 2).max(16);
                        }
                        _ => {
                            return Err(PlanError::BudgetInfeasible {
                                needed: min_needed,
                                budget: arena,
                            });
                        }
                    }
                }
                result => return result,
            }
        }
    }

    fn plan_banded_composite(
        sources: &BTreeMap<SourceId, CogIndex>,
        stack: &[Vec<InputBinding>],
        grid: &CompositeGrid,
        kind: CompositeKind,
        arena: usize,
        rows: u32,
        identity_validity: bool,
        windows: &BTreeMap<BlockKey, u32>,
    ) -> Result<Self, PlanError> {
        // Compare the scene sweep with the whole/ring band alternatives at the
        // requested h. Only shrink h when none fits. A native output region is
        // a physical tile; viewport outputs can sweep the entire viewport.
        let mut sweep = grid.clone();
        let max_area = match &mut sweep {
            CompositeGrid::Native { tiles } => {
                tiles.iter().map(|t| t.valid_rect.area()).max().unwrap_or(0)
            }
            CompositeGrid::Viewport(target) => {
                target.patch_size = target.width.max(target.height);
                u64::from(target.width) * u64::from(target.height)
            }
        };
        let scenes = u16::try_from(stack.len())
            .map_err(|_| PlanError::InvalidComposite("scene index exceeds u16"))?;
        let sweep_state = u128::from(max_area) * kind.state_bytes(scenes) as u128;
        let mut min_needed = usize::MAX;
        let mut best = None;
        if sweep_state <= arena as u128 {
            match Self::try_composite(
                sources,
                stack,
                &sweep,
                kind,
                arena,
                u32::MAX,
                identity_validity,
                Schedule::SceneSweep,
            ) {
                Ok(plan) => best = Some(plan),
                Err(PlanError::BudgetInfeasible { needed, .. }) => min_needed = needed,
                Err(e) => return Err(e),
            }
        }
        let mut band_rows = rows.max(1);
        loop {
            match Self::try_composite(
                sources,
                stack,
                grid,
                kind,
                arena,
                band_rows,
                identity_validity,
                Schedule::Band(windows),
            ) {
                Ok(plan) => {
                    if let Some(sweep) = best
                        && sweep.composite_peaks().0 < plan.composite_peaks().0
                    {
                        return Ok(sweep);
                    }
                    return Ok(plan);
                }
                Err(PlanError::BudgetInfeasible { needed, .. }) => {
                    min_needed = min_needed.min(needed)
                }
                Err(e) => return Err(e),
            }
            if let Some(sweep) = best {
                return Ok(sweep);
            }
            if band_rows == 1 {
                return Err(PlanError::BudgetInfeasible {
                    needed: min_needed,
                    budget: arena,
                });
            }
            band_rows = (band_rows / 2).max(1);
        }
    }

    fn try_composite(
        sources: &BTreeMap<SourceId, CogIndex>,
        stack: &[Vec<InputBinding>],
        grid: &CompositeGrid,
        kind: CompositeKind,
        arena: usize,
        rows: u32,
        identity_validity: bool,
        schedule: Schedule<'_>,
    ) -> Result<Self, PlanError> {
        if stack.is_empty() || stack.iter().any(Vec::is_empty) {
            return Err(PlanError::NoInputs);
        }
        let count = u16::try_from(stack.len())
            .map_err(|_| PlanError::InvalidComposite("scene index exceeds u16"))?;
        if stack.iter().any(|inputs| inputs.len() > 256) {
            return Err(PlanError::InvalidComposite("input slot exceeds u8"));
        }
        let mut reads = Vec::with_capacity(stack.len());
        let mut warps = Vec::new();
        let mut resolved = Vec::with_capacity(stack.len());
        // A level number is local to a TIFF. Resolve the entire stack against
        // each actual reference grid, including optional coarser GPU pages.
        let mut native_levels = BTreeMap::new();
        if let CompositeGrid::Native { tiles } = grid {
            let mut tile_ids = BTreeSet::new();
            let mut coords = BTreeSet::new();
            for tile in tiles {
                if !tile_ids.insert(tile.tile_id) || !coords.insert(tile.coord()) {
                    return Err(PlanError::InvalidNativeTile(
                        "duplicate derived tile ID or coordinates",
                    ));
                }
            }
            let mut levels: BTreeSet<_> = tiles.iter().map(|t| t.primary_ifd).collect();
            if levels.is_empty() {
                levels.insert(match stack[0][0].ifd {
                    IfdChoice::Fixed(i) => i,
                    IfdChoice::Auto => 0,
                });
            }
            let combined: Vec<_> = stack.iter().flatten().copied().collect();
            for level in levels {
                let bindings = resolve_common_grid(sources, &combined, level)?.bindings;
                let mut offset = 0;
                let groups = stack
                    .iter()
                    .map(|scene| {
                        let end = offset + scene.len();
                        let group = bindings[offset..end]
                            .iter()
                            .map(|b| InputBinding::fixed(b.source, b.ifd, b.band))
                            .collect::<Vec<_>>();
                        offset = end;
                        group
                    })
                    .collect::<Vec<_>>();
                native_levels.insert(level, groups);
            }
        }
        for (scene, inputs) in stack.iter().enumerate() {
            let mut plan = match grid {
                CompositeGrid::Native { tiles } => {
                    let reference = tiles.first().map_or_else(
                        || *native_levels.first_key_value().unwrap().0,
                        |t| t.primary_ifd,
                    );
                    resolved.push(
                        native_levels[&reference][scene]
                            .iter()
                            .map(InputBinding::resolved)
                            .collect::<Result<_, _>>()?,
                    );
                    let mut builder =
                        NativeRowPlanner::new(sources, rows, PixelFormat::R32ui, usize::MAX);
                    // Composite plans attach masks after the Count substitution.
                    builder.plan.composite = true;
                    for &tile in tiles {
                        let bindings = &native_levels[&tile.primary_ifd][scene];
                        let physical = NativeTileSpec {
                            primary_ifd: bindings[0].resolved()?.ifd,
                            ..tile
                        };
                        builder.push(bindings, physical, NativeTileMode::Display)?;
                    }
                    builder.finish()
                }
                CompositeGrid::Viewport(target) => {
                    let plan = Plan::build_reprojected_internal(
                        sources,
                        inputs,
                        target,
                        PixelFormat::R32ui,
                        usize::MAX,
                        Some(rows),
                    )?;
                    let PlanKind::Reprojected(meta) = &plan.kind else {
                        unreachable!()
                    };
                    resolved.push(
                        inputs
                            .iter()
                            .zip(&meta.resolved_ifds)
                            .map(|(input, &ifd)| ResolvedBinding {
                                source: input.source,
                                ifd,
                                band: input.band,
                            })
                            .collect(),
                    );
                    warps.push(meta.clone());
                    plan
                }
            };
            if kind.mask_only() && identity_validity && inputs.len() == 1 {
                plan.use_internal_masks(sources);
            }
            plan.attach_internal_masks(sources);
            reads.push(plan);
        }
        // Compare ground resolution at the same destination location, so degrees,
        // Mercator meters and UTM meters are never compared as raw affine scales.
        if let CompositeGrid::Viewport(target) = grid {
            let center = target.dst_pixel_to_crs.forward(
                f64::from(target.width) * 0.5,
                f64::from(target.height) * 0.5,
            );
            let mut lo = f64::INFINITY;
            let mut hi = 0.0_f64;
            for (scene, meta) in warps.iter().enumerate() {
                if let Some(scale) = resolution(meta, center) {
                    lo = lo.min(scale);
                    hi = hi.max(scale);
                    if hi > lo * 1.15 {
                        return Err(PlanError::GridMismatch {
                            source_id: stack[scene][0].source,
                            primary_ifd: meta.resolved_ifds[0],
                            reason: "composite levels differ in resolution by more than 15 percent",
                        });
                    }
                }
            }
        }
        let mut graph = PlanBuilder::default();
        let mut accumulators = Vec::new();
        let window = reads[0].window;
        for region in 0..reads[0].units.len() {
            let unit = &reads[0].units[region];
            let rect = unit.output_rect;
            let tile = unit.native_tile();
            let acc = accumulators.len();
            let first_use = graph.units.len();
            let area = u128::from(rect.area());
            let scratch = if warps.is_empty() {
                0
            } else {
                warp_scratch_bytes(rect, stack.iter().map(Vec::len).max().unwrap())
            };
            let state = area * kind.state_bytes(count) as u128 + scratch as u128;
            let out = area * 4;
            let mut unique = BTreeSet::new();
            let mut all = 0u128;
            let mut largest = 0u128;
            for plan in &reads {
                let u = &plan.units[region];
                debug_assert_eq!(u.output_rect, rect);
                let mut bytes = 0;
                for key in u.block_keys() {
                    let size = decoded_bytes(plan.blocks[&key].spec);
                    bytes += size;
                    if unique.insert(key) {
                        all += size;
                    }
                }
                largest = largest.max(bytes);
            }
            let fused = match schedule {
                Schedule::Adaptive => state + out + all <= arena as u128,
                Schedule::SceneSweep => false,
                Schedule::Band(_) => true,
            };
            let ordered = matches!(kind, CompositeKind::Mean | CompositeKind::FirstValid);
            let window_size = if !fused
                && matches!(kind, CompositeKind::Mean)
                && count > 1
                && state + out + largest.max(out) <= arena as u128
            {
                2
            } else {
                1
            };
            let reserved = state + u128::from(window_size - 1u16) * out;
            let needed = reserved + if fused { all + out } else { largest.max(out) };
            // The final liveness walk costs band blocks after their row spans
            // are known. An individual scene sweep still needs its full block.
            if (!matches!(schedule, Schedule::Band(_)) && needed > arena as u128)
                || reserved > usize::MAX as u128
            {
                return Err(PlanError::BudgetInfeasible {
                    needed: usize::try_from(needed).unwrap_or(usize::MAX),
                    budget: arena,
                });
            }
            let mut fused_reads = Vec::new();
            for (t, plan) in reads.iter().enumerate() {
                let u = &plan.units[region];
                let read = match &u.kind {
                    UnitKind::Native { tile, .. } => AccRead::Aligned { tile: Some(*tile) },
                    UnitKind::Warped(w) => AccRead::Warped(w.clone()),
                    _ => unreachable!(),
                };
                let scene = SceneIndex(t as u16);
                let start = graph.deps.len();
                for &dep in &u.deps {
                    let b = &plan.blocks[&dep.block];
                    graph.register(dep, b.offset, b.compressed_len, b.spec, false);
                }
                if fused {
                    fused_reads.push((scene, read, start..graph.deps.len()));
                } else {
                    graph.finish_unit(
                        rect,
                        UnitKind::Accumulate {
                            acc,
                            read,
                            key_only: false,
                        },
                        PixelFormat::R32ui,
                        usize::MAX,
                    )?;
                    graph.units.last_mut().unwrap().scene = scene;
                }
            }
            let output = if fused {
                UnitKind::Fused {
                    acc,
                    reads: fused_reads,
                }
            } else {
                UnitKind::Finalize { acc }
            };
            // No full-block sum here: on wasm32 the sum alone can exceed
            // address space even when every admitted ring and the band fit.
            graph.close_unit(rect, output);
            accumulators.push(AccumulatorSpec {
                id: acc,
                rect,
                tile,
                bytes: reserved as usize,
                contributors: count,
                key_first: false,
                fold: if ordered {
                    FoldOrder::Canonical {
                        window: window_size,
                    }
                } else {
                    FoldOrder::Any
                },
                first_use,
                last_use: graph.units.len() - 1,
            });
        }
        let mut plan = graph.finish(window, PlanKind::Composite { warps, resolved });
        plan.order =
            if !accumulators.is_empty() && accumulators.iter().all(|a| a.first_use == a.last_use) {
                LoopOrder::SpaceMajor {
                    band_rows: accumulators
                        .iter()
                        .map(|a| a.rect.height())
                        .max()
                        .unwrap_or(rows),
                }
            } else {
                LoopOrder::TimeMajor
            };
        plan.accumulators = accumulators;
        if let Schedule::Band(windows) = schedule {
            plan.select_band_storage(windows);
        }
        plan.simulate_min(arena)?;
        Ok(plan)
    }

    /// Split each region into key reads, gated value reads and a final emission.
    /// A scene may be discarded on key alone only if its value is finite and
    /// valid everywhere within its primary footprint. In particular the next
    /// best scene might otherwise win a hole in the provisional winner.
    #[allow(clippy::too_many_arguments)]
    pub fn enable_key_first(
        &mut self,
        sources: &BTreeMap<SourceId, CogIndex>,
        value: &rg_expr::Program,
        key: &rg_expr::Program,
        calibrated_values: &[rg_expr::Program],
        calibrated_keys: &[rg_expr::Program],
        dense: &dyn Fn(SourceId, u16) -> bool,
        budget: usize,
    ) -> bool {
        self.enable_key_first_with_stats(
            sources,
            value,
            key,
            calibrated_values,
            calibrated_keys,
            dense,
            None,
            true,
            budget,
        )
    }

    /// Also accept verified value intervals and account for the caller's warm-readout policy.
    #[allow(clippy::too_many_arguments)]
    pub fn enable_key_first_with_stats(
        &mut self,
        sources: &BTreeMap<SourceId, CogIndex>,
        value: &rg_expr::Program,
        key: &rg_expr::Program,
        calibrated_values: &[rg_expr::Program],
        calibrated_keys: &[rg_expr::Program],
        dense: &dyn Fn(SourceId, u16) -> bool,
        stats: Option<&dyn BlockStats>,
        retain_warm: bool,
        budget: usize,
    ) -> bool {
        let PlanKind::Composite { resolved, warps } = &self.kind else {
            return false;
        };
        if !self.accumulators.is_empty() && self.accumulators.iter().all(|spec| spec.key_first) {
            return true;
        }
        if self.accumulators.iter().any(|spec| spec.key_first) {
            return false;
        }
        let slots = |p: &rg_expr::Program| {
            p.insns()
                .iter()
                .filter_map(|i| match i.op {
                    rg_expr::Op::Band { input_idx, .. } => Some(input_idx),
                    _ => None,
                })
                .collect::<BTreeSet<_>>()
        };
        let keys = slots(key);
        let values = slots(value);
        if keys.is_empty()
            || values.is_empty()
            || !keys.is_disjoint(&values)
            || calibrated_values.iter().any(|p| slots(p) != values)
            || calibrated_keys.iter().any(|p| slots(p) != keys)
            || resolved.len() < 2
            || self.accumulators.is_empty()
            || self
                .blocks
                .values()
                .any(|b| b.storage != BlockStorage::Whole)
        {
            return false;
        }
        // Prove physical dependencies once, including levels used only by
        // native underlays. Aggregate intervals over the planned footprint.
        let mut physical = BTreeSet::new();
        let mut intervals = BTreeMap::new();
        for dep in self.units.iter().flat_map(|u| &u.deps) {
            if dep.role != DepRole::Value
                || !values.contains(&dep.input_idx)
                || !physical.insert((dep.block, dep.band_offset, dep.input_idx))
            {
                continue;
            }
            let b = &self.blocks[&dep.block];
            let interval = key_first_input_bound(
                b.spec.sample_type,
                b.spec.nodata,
                dep.block,
                dep.band_offset,
                stats,
            )
            .unwrap_or(rg_expr::AbsVal::UNKNOWN);
            intervals
                .entry((dep.block.source, dep.input_idx))
                .and_modify(|v: &mut rg_expr::AbsVal| *v = v.join(interval))
                .or_insert(interval);
        }
        if warps.is_empty() {
            let exact_grid = |binding: ResolvedBinding| {
                let cog = sources.get(&binding.source)?;
                let g = rg_georef::GeoGrid::new(cog, usize::from(binding.ifd)).ok()?;
                let a = g.pixel_to_crs;
                Some((
                    g.width,
                    g.height,
                    [
                        a.a.to_bits(),
                        a.b.to_bits(),
                        a.c.to_bits(),
                        a.d.to_bits(),
                        a.e.to_bits(),
                        a.f.to_bits(),
                    ],
                ))
            };
            let Some(reference) = resolved
                .first()
                .and_then(|s| s.first())
                .and_then(|&b| exact_grid(b))
            else {
                return false;
            };
            if resolved
                .iter()
                .flatten()
                .any(|&b| exact_grid(b) != Some(reference))
            {
                return false;
            }
        }
        let mut inspected = BTreeSet::new();
        let mut key_only = Vec::with_capacity(resolved.len());
        for (t, scene) in resolved.iter().enumerate() {
            if scene.len() != keys.len() + values.len()
                || keys
                    .iter()
                    .chain(&values)
                    .any(|&slot| usize::from(slot) >= scene.len())
            {
                return false;
            }
            let program = calibrated_values.get(t).unwrap_or(value);
            let mut bounds = vec![rg_expr::AbsVal::INVALID; scene.len()];
            for &slot in &values {
                let binding = scene[usize::from(slot)];
                if !warps.is_empty()
                    && (binding.source, binding.ifd) != (scene[0].source, scene[0].ifd)
                    && (values.len() != 1
                        || program.eval_interval_refined(&bounds).validity
                            != rg_expr::Validity3::NoneValid)
                {
                    // For a separately warped value, the key sweep also intersects
                    // its projected footprint. Outside it the expression must be invalid.
                    return false;
                }
                let cog = &sources[&binding.source];
                if inspected.insert(binding.source)
                    && cog.ifds.iter().enumerate().any(|(ifd, d)| {
                        let planes = if d.planar_config == PlanarConfig::Planar {
                            d.samples_per_pixel
                        } else {
                            1
                        };
                        let expected = u128::from(d.tiles_across)
                            * u128::from(d.tiles_down)
                            * u128::from(planes);
                        d.mask_ifd.is_some()
                            || d.tile_byte_counts.len() as u128 != expected
                            || d.tile_offsets.len() as u128 != expected
                            || !u16::try_from(ifd)
                                .ok()
                                .is_some_and(|i| dense(binding.source, i))
                    })
                {
                    return false;
                }
                let Some(&bound) = intervals.get(&(binding.source, slot)) else {
                    return false;
                };
                bounds[usize::from(slot)] = bound;
            }
            let proof = program.eval_interval_refined(&bounds);
            key_only.push(proof.is_all_valid_finite());
        }
        if !key_only.iter().any(|&proven| proven) {
            return false;
        }

        let mut key_blocks = BTreeSet::new();
        let mut value_blocks = BTreeSet::new();
        for unit in &self.units {
            for d in &unit.deps {
                if keys.contains(&d.input_idx) {
                    key_blocks.insert(d.block);
                }
                if values.contains(&d.input_idx) {
                    value_blocks.insert(d.block);
                }
            }
        }
        let bytes = |set: &BTreeSet<BlockKey>| {
            set.iter()
                .map(|k| u64::from(self.blocks[k].compressed_len))
                .sum::<u64>()
        };
        if key_blocks.is_empty()
            || !key_blocks.is_disjoint(&value_blocks)
            || bytes(&key_blocks) >= bytes(&value_blocks)
        {
            return false;
        }

        let mut graph = PlanBuilder::default();
        let mut specs = self.accumulators.clone();
        for spec in &mut specs {
            let mut reads = Vec::with_capacity(usize::from(spec.contributors));
            for u in &self.units[spec.first_use..=spec.last_use] {
                match &u.kind {
                    UnitKind::Fused { reads: fused, .. } => {
                        reads.extend(
                            fused
                                .iter()
                                .map(|(s, r, range)| (*s, r, &u.deps[range.clone()])),
                        );
                    }
                    UnitKind::Accumulate { read, .. } => reads.push((u.scene, read, &u.deps)),
                    UnitKind::Finalize { .. } => {}
                    _ => return false,
                }
            }
            if reads.len() != usize::from(spec.contributors) {
                return false;
            }
            spec.first_use = graph.units.len();
            spec.key_first = true;
            let Some(bytes) = spec.bytes.checked_add(usize::from(spec.contributors)) else {
                return false;
            };
            spec.bytes = bytes;
            for scan in [true, false] {
                for &(scene, read, deps) in &reads {
                    let key_only = scan && key_only[usize::from(scene.0)];
                    for &d in deps {
                        if key_only && !keys.contains(&d.input_idx) {
                            continue;
                        }
                        let b = &self.blocks[&d.block];
                        graph.register(d, b.offset, b.compressed_len, b.spec, false);
                    }
                    graph.close_unit(
                        spec.rect,
                        UnitKind::Accumulate {
                            acc: spec.id,
                            key_only,
                            read: read.clone(),
                        },
                    );
                    graph.units.last_mut().unwrap().scene = scene;
                }
            }
            spec.last_use = graph.units.len();
            graph.close_unit(spec.rect, UnitKind::Finalize { acc: spec.id });
        }
        let mut candidate = graph.finish(self.window, self.kind.clone());
        candidate.accumulators = specs;
        candidate.order = LoopOrder::TimeMajor;
        // Split execution changes eviction order. D7 needs every key and each
        // winning value after the final emission. In the worst case every scene
        // wins somewhere, so reserve room for all distinct physical blocks.
        if retain_warm {
            let decoded: u128 = candidate
                .blocks
                .values()
                .map(|b| b.storage_bytes() as u128)
                .sum();
            let mut held = 0;
            let mut working = 0;
            for acc in &candidate.accumulators {
                held += u128::from(acc.rect.area()) * 4;
                working = working.max(held + acc.bytes as u128);
            }
            if decoded + working > budget as u128 {
                return false;
            }
        }
        if candidate.simulate_min(budget).is_err() {
            return false;
        }
        *self = candidate;
        true
    }

    /// Work backwards so each block knows the earliest row that any later
    /// read could still need. A backwards warp may require retaining most of
    /// a tile. A monotone warp only retains the current footprint with halos.
    fn select_band_storage(&mut self, windows: &BTreeMap<BlockKey, u32>) {
        let mut spans: BTreeMap<BlockKey, (u32, u32)> = BTreeMap::new();
        for unit in self.units.iter().rev() {
            for dep in &unit.deps {
                let (earliest, _) = spans.entry(dep.block).or_insert((u32::MAX, 0));
                *earliest = (*earliest).min(dep.row_start);
            }
            for dep in &unit.deps {
                let (earliest, rows) = spans.get_mut(&dep.block).unwrap();
                *rows = (*rows).max(dep.row_end - *earliest);
            }
        }
        for (key, (_, rows)) in spans {
            let block = self.blocks.get_mut(&key).unwrap();
            let spec = block.spec;
            if spec.zarr_codec.is_some()
                || spec.packed_mask()
                || !matches!(spec.layout, rg_format::SampleLayout::Interleaved { .. })
                || block.fill.is_some()
                || rows == 0
                || rows >= spec.height
            {
                continue;
            }
            let zstd_window = windows
                .get(&key)
                .copied()
                .filter(|n| (1..=1 << 20).contains(n));
            let state = match spec.compression {
                cogzilla_codec::Compression::None => 0usize,
                cogzilla_codec::Compression::Deflate => 64 << 10,
                cogzilla_codec::Compression::Zstd => {
                    let Some(window) = zstd_window else { continue };
                    let Some(state) = rg_format::zstd_scratch_bytes(
                        window as usize,
                        block.compressed_len as usize,
                    ) else {
                        continue;
                    };
                    state + (2 << 10)
                }
                _ => continue,
            };
            let predictor = if spec.predictor == cogzilla_codec::Predictor::FloatingPoint {
                spec.row_stride_bytes().unwrap_or(usize::MAX)
            } else {
                0
            };
            let Some(inflate_state) = state
                .checked_add(predictor)
                .and_then(|v| u32::try_from(v).ok())
            else {
                continue;
            };
            let whole = block.storage_bytes();
            block.storage = BlockStorage::RowRing {
                rows,
                inflate_state,
                lookahead: block.compressed_len.min(16 << 10),
            };
            if block.storage_bytes() >= whole {
                block.storage = BlockStorage::Whole;
            } else if spec.compression == cogzilla_codec::Compression::Zstd {
                block.zstd_window = zstd_window;
            }
        }
    }

    fn use_internal_masks(&mut self, sources: &BTreeMap<SourceId, CogIndex>) {
        let mut replacements = BTreeMap::new();
        for block in self.blocks.values() {
            let cog = &sources[&block.key.source];
            let Some((key, mask)) = count_mask_block(cog, block.key) else {
                continue;
            };
            let idx = key.block_idx & !MASK_INDEX;
            let mut physical = block.clone();
            physical.key = key;
            let byte_range = mask
                .tile_byte_range(idx as usize)
                .filter(|&(off, _)| off != 0);
            if let Some((offset, len)) = byte_range {
                physical.offset = offset;
                physical.compressed_len = len;
                physical.spec = mask_spec(mask, idx, block.spec);
                replacements.insert(block.key, Some(physical));
            } else {
                replacements.insert(block.key, None);
            }
        }
        for u in &mut self.units {
            u.deps.retain_mut(|dep| match replacements.get(&dep.block) {
                Some(Some(b)) => {
                    dep.block = b.key;
                    dep.band_offset = 0;
                    true
                }
                Some(None) => false,
                None => true,
            });
        }
        for (key, b) in replacements {
            self.blocks.remove(&key);
            if let Some(b) = b {
                self.blocks.insert(b.key, b);
            }
        }
    }

    /// Attach companion `DepRole::ValidityMask` dependencies for any data block whose
    /// TIFF IFD carries a matching internal mask IFD. Sparse (all-zero) mask tiles
    /// drop the corresponding `Value` dep (and orphan data block) without fetching it.
    fn attach_internal_masks(&mut self, sources: &BTreeMap<SourceId, CogIndex>) {
        let mut masks = BTreeMap::new();
        for block in self.blocks.values() {
            let cog = &sources[&block.key.source];
            let Some((key, mask)) = internal_mask_block(cog, block.key) else {
                continue;
            };
            let idx = key.block_idx & !MASK_INDEX;
            let byte_range = mask
                .tile_byte_range(idx as usize)
                .filter(|&(off, len)| off != 0 && len != 0);
            if let Some((offset, len)) = byte_range {
                let mut physical = block.clone();
                physical.key = key;
                physical.offset = offset;
                physical.compressed_len = len;
                physical.spec = mask_spec(mask, idx, block.spec);
                masks.insert(block.key, Some(physical));
            } else {
                masks.insert(block.key, None);
            }
        }
        if masks.is_empty() {
            return;
        }
        let mut live_blocks = BTreeSet::new();
        for u in &mut self.units {
            let mut companion_deps = Vec::new();
            u.deps.retain(|dep| {
                if dep.role != DepRole::Value {
                    live_blocks.insert(dep.block);
                    return true;
                }
                match masks.get(&dep.block) {
                    Some(Some(mask_block)) => {
                        live_blocks.insert(dep.block);
                        live_blocks.insert(mask_block.key);
                        companion_deps.push(BlockDep {
                            role: DepRole::ValidityMask,
                            block: mask_block.key,
                            band_offset: 0,
                            ..*dep
                        });
                        true
                    }
                    Some(None) => false,
                    None => {
                        live_blocks.insert(dep.block);
                        true
                    }
                }
            });
            u.deps.extend(companion_deps);
        }
        self.blocks.retain(|key, _| live_blocks.contains(key));
        for (_, maybe_mask) in masks {
            if let Some(mask_block) = maybe_mask
                && live_blocks.contains(&mask_block.key)
            {
                self.blocks.entry(mask_block.key).or_insert(mask_block);
            }
        }
    }

    /// Exact peak required for zero refetches: each unique block is pinned between its
    /// first and last use. Accumulators retain their charge through emission. Contiguous
    /// contributor groups make the static admission order satisfy invariant 7.
    fn composite_peaks(&self) -> (u128, u128, usize) {
        let mut decoded = 0u128;
        let mut peak_decoded = 0u128;
        let mut peak_acc = 0usize;
        let mut peak = 0u128;
        for acc in &self.accumulators {
            peak_acc = peak_acc.max(acc.bytes);
            for unit in &self.units[acc.first_use..=acc.last_use] {
                let keys = unit.block_keys();
                for key in &keys {
                    let b = &self.blocks[key];
                    if b.use_positions.first() == Some(&unit.order_idx) {
                        decoded += b.storage_bytes() as u128;
                    }
                }
                peak_decoded = peak_decoded.max(decoded);
                let output = if matches!(
                    unit.kind,
                    UnitKind::Finalize { .. } | UnitKind::Fused { .. }
                ) {
                    u128::from(unit.output_rect.area()) * 4
                } else {
                    0
                };
                peak = peak.max(decoded + acc.bytes as u128 + output);
                for key in keys {
                    let b = &self.blocks[&key];
                    if b.use_positions.last() == Some(&unit.order_idx) {
                        decoded -= b.storage_bytes() as u128;
                    }
                }
            }
        }
        (peak, peak_decoded, peak_acc)
    }

    pub(super) fn simulate_composite(&self, budget: usize) -> Result<MinSimReport, PlanError> {
        let (peak, peak_decoded, peak_acc) = self.composite_peaks();
        if peak > budget as u128 {
            return Err(PlanError::BudgetInfeasible {
                needed: usize::try_from(peak).unwrap_or(usize::MAX),
                budget,
            });
        }
        Ok(MinSimReport {
            pruned: PruneReport::default(),
            unique_blocks: self.blocks.len(),
            total_compressed_bytes: self
                .blocks
                .values()
                .map(|b| u64::from(b.compressed_len))
                .sum(),
            peak_decoded_bytes: peak_decoded as usize,
            peak_accumulator_bytes: peak_acc,
            predicted_refetches: 0,
            loop_order: self.order,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};

    #[test]
    fn composite_batches_cover_each_chunk_once_within_scratch() {
        for rect in [
            Rect::new(0, 0, 256, 16),
            Rect::new(17, 5, 151, 24),
            Rect::new(63, 1, 71, 6),
            Rect::new(7, 0, 136, 3),
            Rect::new(0, 0, 65, 1),
        ] {
            let mut hits = vec![0; rect.area() as usize];
            let mut chunks = 0;
            for cell in composite_cells(rect) {
                assert!(cell.area() as usize <= composite_cell_pixels(rect));
                assert_eq!(cell.x0 / 64, (cell.x1 - 1) / 64);
                chunks += cell.height();
                for y in cell.y0..cell.y1 {
                    for x in cell.x0..cell.x1 {
                        hits[((y - rect.y0) * rect.width() + x - rect.x0) as usize] += 1;
                    }
                }
            }
            assert!(hits.iter().all(|&n| n == 1));
            if rect.height() >= 4 {
                assert_eq!(
                    chunks,
                    (rect.x1.div_ceil(64) - rect.x0 / 64) * rect.height()
                );
            }
        }
    }

    fn level(n: u32) -> rg_format::IfdMeta {
        let scale = 64.0 / f64::from(n);
        IfdMetaBuilder::new(n, n)
            .tile_size(16, 16)
            .pixel_to_crs(Affine2D {
                a: scale,
                b: 0.,
                c: 0.,
                d: 0.,
                e: -scale,
                f: 64.,
            })
            .offsets_and_counts(
                vec![4096; n.div_ceil(16).pow(2) as usize],
                vec![77; n.div_ceil(16).pow(2) as usize],
            )
            .build()
    }

    #[test]
    fn band_height_shrinks_until_the_complete_reservation_fits() {
        let side = 1024;
        let mut ifd = IfdMetaBuilder::new(side, side)
            .tile_size(side, side)
            .offsets_and_counts(vec![4096], vec![5000])
            .build();
        ifd.compression = cogzilla_codec::Compression::Deflate;
        ifd.sample_type = rg_core::SampleType::Uint16;
        let cog = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
        let sources: BTreeMap<_, _> = (0..4).map(|t| (SourceId(t), cog.clone())).collect();
        let stack: Vec<_> = sources
            .keys()
            .map(|&s| vec![InputBinding::auto(s, 0)])
            .collect();
        let grid = CompositeGrid::Native {
            tiles: vec![NativeTileSpec {
                tile_id: 0,
                primary_ifd: 0,
                tx: 0,
                ty: 0,
                valid_rect: Rect::new(0, 0, side, side),
            }],
        };
        // Exactly eight rows fit, including four inflaters, four staged suffixes,
        // decoded source rows, the four-scene stack and the output fragment.
        let expected = 4 * ((64 << 10) + 5000 + 2 * 1024 * 8)
            + 1024 * 8 * (CompositeKind::Median.state_bytes(4) + 4);
        let plan =
            Plan::build_composite(&sources, &stack, grid, CompositeKind::Median, expected, 64)
                .unwrap();
        assert_eq!(plan.order, LoopOrder::SpaceMajor { band_rows: 8 });
        assert_eq!(plan.simulate_min(expected).unwrap().predicted_refetches, 0);
        assert!(
            matches!(plan.simulate_min(expected-1), Err(PlanError::BudgetInfeasible{needed,..}) if needed == expected)
        );
    }

    #[test]
    fn only_verified_bounded_zstd_windows_receive_ring_storage() {
        let side = 1024;
        let mut ifd = IfdMetaBuilder::new(side, side)
            .tile_size(side, side)
            .offsets_and_counts(vec![4096], vec![5000])
            .build();
        ifd.compression = cogzilla_codec::Compression::Zstd;
        let cog = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
        let sources: BTreeMap<_, _> = (0..12).map(|t| (SourceId(t), cog.clone())).collect();
        let stack: Vec<_> = sources
            .keys()
            .map(|&s| vec![InputBinding::auto(s, 0)])
            .collect();
        let grid = CompositeGrid::Native {
            tiles: vec![NativeTileSpec {
                tile_id: 0,
                primary_ifd: 0,
                tx: 0,
                ty: 0,
                valid_rect: Rect::new(0, 0, side, side),
            }],
        };
        let budget = 8 << 20;
        for cap in [None, Some(8 << 20), Some(16 << 10)] {
            let windows = sources
                .keys()
                .filter_map(|&source| {
                    cap.map(|window| {
                        (
                            BlockKey {
                                source,
                                ifd: 0,
                                block_idx: 0,
                            },
                            window,
                        )
                    })
                })
                .collect();
            let result = Plan::build_composite_with_windows(
                &sources,
                &stack,
                grid.clone(),
                CompositeKind::Median,
                budget,
                16,
                true,
                &windows,
            );
            if cap == Some(16 << 10) {
                let plan = result.unwrap();
                assert!(
                    plan.blocks
                        .values()
                        .all(|b| matches!(b.storage, BlockStorage::RowRing { .. })
                            && b.zstd_window == cap)
                );
                assert_eq!(plan.simulate_min(budget).unwrap().predicted_refetches, 0);
            } else {
                assert!(matches!(result, Err(PlanError::BudgetInfeasible { .. })));
            }
        }
    }

    #[test]
    fn native_scene_bindings_follow_grid_not_tiff_directory_number() {
        let sources = BTreeMap::from([
            (
                SourceId(9),
                CogIndexBuilder::from_ifds(vec![level(64), level(32), level(16)])
                    .epsg(3857)
                    .build(),
            ),
            (
                SourceId(2),
                CogIndexBuilder::from_ifds(vec![level(64), level(16), level(32)])
                    .epsg(3857)
                    .build(),
            ),
        ]);
        let stack = [
            vec![InputBinding::auto(SourceId(9), 0)],
            vec![InputBinding::auto(SourceId(2), 0)],
        ];
        let tile = NativeTileSpec {
            tile_id: 3,
            primary_ifd: 1,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 16, 16),
        };
        let underlay = NativeTileSpec {
            tile_id: 4,
            primary_ifd: 2,
            ..tile
        };
        let plan = Plan::build_composite(
            &sources,
            &stack,
            CompositeGrid::Native {
                tiles: vec![tile, underlay],
            },
            CompositeKind::Mean,
            1 << 20,
            4,
        )
        .unwrap();
        let PlanKind::Composite { resolved, .. } = &plan.kind else {
            panic!("missing composite readout levels")
        };
        assert_eq!([resolved[0][0].ifd, resolved[1][0].ifd], [1, 2]);
        for (unit, ifds) in plan.units.iter().zip([[1, 2], [2, 1]]) {
            let UnitKind::Fused { acc, reads } = &unit.kind else {
                panic!("two tiles fit")
            };
            for ((scene, _, deps), ifd) in reads.iter().zip(ifds) {
                let block = unit.deps[deps.clone()][0].block;
                assert_eq!(
                    (block.source, block.ifd),
                    (stack[usize::from(scene.0)][0].source, ifd)
                );
            }
            assert_eq!(plan.accumulators[*acc].tile.unwrap().primary_ifd, ifds[0]);
        }
    }

    #[test]
    fn native_strip_fallback_uses_smallest_fitting_state_without_refetch() {
        let sources = BTreeMap::from([(
            SourceId(3),
            CogIndexBuilder::from_ifd(level(16)).epsg(3857).build(),
        )]);
        let stack = [vec![InputBinding::auto(SourceId(3), 0)]; 1];
        let tile = NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 16, 16),
        };
        let plan = Plan::build_composite(
            &sources,
            &stack,
            CompositeGrid::Native { tiles: vec![tile] },
            CompositeKind::Mean,
            1500,
            2,
        )
        .unwrap();
        assert!(plan.accumulators.len() > 1);
        let sim = plan.simulate_min(1500).unwrap();
        assert_eq!(sim.predicted_refetches, 0);
        assert!(sim.peak_accumulator_bytes <= 16 * 2 * 12);
        assert!(matches!(
            plan.simulate_min(4),
            Err(PlanError::BudgetInfeasible { .. })
        ));
    }
}
