//! Static bipartite query planner (`source blocks <-> output units`), exact liveness
//! analysis, streaming range coalescing, overview selection, `cogzilla-proj` reprojection
//! planning, and offline Belady's MIN memory/refetch simulator.

use std::collections::{BTreeMap, BTreeSet};

use cogzilla_codec::PlanarConfig;
use cogzilla_proj::{AdaptiveGridConfig, CrsModel, fill_adaptive_grid};
use cogzilla_raster::Affine2D;
use cogzilla_tiff::{CogIndex, TileLocation};
use rg_core::{BlockKey, PixelFormat, Rect, SourceId, UnitId};
use rg_format::{BlockSpec, tile_block_index};
use thiserror::Error;

mod coalescing;
pub use coalescing::{NetworkCost, Transport, optimize_block_ranges};

mod camera;
pub use camera::{
    Camera3857, ClipMask, ClipRows, DEFAULT_GPU_BYTES, MeshLevel, MeshVertex, NativeView, TileMesh,
    plan_native_view, plan_native_view_with_budget, plan_native_view_with_residency,
};
mod grid;
pub use grid::source_point_to_pixel;
mod mosaic;
pub use mosaic::{
    MOSAIC_MIN_DRAW_FRACTION, MosaicFit, MosaicLayout, MosaicMasks, MosaicPlan, MosaicResidency,
    MosaicScene, OverlapDag, OverlapDagBuilder, ResidentPixels, ScreenMask,
};
mod warp;
use grid::{GeoGrid, SourceGrids, source_grids};
mod native;
pub use native::{NativeLevel, NativeTileMode, NativeTileSpec, resolve_common_grid};

#[derive(Debug, Error)]
pub enum PlanError {
    #[error("query has no input bands")]
    NoInputs,
    #[error("source {0:?} metadata missing")]
    MissingSource(SourceId),
    #[error("source {0:?} IFD {1} out of range")]
    InvalidIfd(SourceId, u16),
    #[error("source {0:?} missing recognizable EPSG/CRS for reprojection")]
    MissingSourceCrs(SourceId),
    #[error("CRS error: {0}")]
    Proj(#[from] cogzilla_proj::ProjError),
    #[error("native grid mismatch for source {source_id:?} at primary IFD {primary_ifd}: {reason}")]
    GridMismatch {
        source_id: SourceId,
        primary_ifd: u16,
        reason: &'static str,
    },
    #[error("source {0:?} IFD {1} has no band {2}")]
    InvalidBand(SourceId, u16, u16),
    #[error("invalid native tile: {0}")]
    InvalidNativeTile(&'static str),
    #[error("invalid native camera")]
    InvalidCamera,
    #[error("native mesh exceeds the 0.25 framebuffer-pixel geometry limit")]
    GeometryLimit,
    #[error("no common IFD fits the native GPU budget")]
    GpuBudget,
    #[error("query window is empty")]
    EmptyWindow,
    #[error("minimum unit footprint ({needed} bytes) exceeds arena budget ({budget} bytes)")]
    BudgetInfeasible { needed: usize, budget: usize },
}

/// How to select an overview IFD for an input source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum IfdChoice {
    Fixed(u16),
    Auto,
}

/// Binding of one expression input slot (`0, 1, ...`) to a `(source, ifd, band)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct InputBinding {
    pub source: SourceId,
    pub ifd: u16,
    pub ifd_choice: IfdChoice,
    /// 0-based band index within the source IFD.
    pub band: u16,
}

impl InputBinding {
    pub const fn fixed(source: SourceId, ifd: u16, band: u16) -> Self {
        Self {
            source,
            ifd,
            ifd_choice: IfdChoice::Fixed(ifd),
            band,
        }
    }

    pub const fn auto(source: SourceId, band: u16) -> Self {
        Self {
            source,
            ifd: 0,
            ifd_choice: IfdChoice::Auto,
            band,
        }
    }
}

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

/// Dependency of an output unit on a specific row range `[row_start, row_end)` inside a source block.
#[derive(Debug, Clone, Copy)]
pub struct BlockDep {
    pub input_idx: u8,
    pub block: BlockKey,
    pub tile_x_off: u32,
    pub row_start: u32,
    pub row_end: u32,
    pub band_offset: u16,
    /// Block's top-left pixel origin in source IFD coordinates (used for reprojected window assembly).
    pub block_origin_x: u32,
    pub block_origin_y: u32,
}

/// Lightweight per-input reprojection metadata for one output unit.
/// Does NOT store `u`/`v` arrays (computed on-the-fly during unit execution into a single
/// reusable `patch²` scratch buffer so planning memory is O(units), not O(viewport pixels)).
#[derive(Debug, Clone, Copy)]
pub struct UnitInputWarp {
    pub input_idx: u8,
    pub ifd: u16,
    pub band_offset: u16,
    /// Required source pixel rectangle `[x0, x1) × [y0, y1)` in the selected IFD.
    pub src_rect: Rect,
}

/// Plan-level reprojection context shared across all units (used by `rg-exec` to compute
/// on-the-fly `fill_adaptive_grid` coordinates per unit without retaining viewport-sized arrays).
#[derive(Debug, Clone)]
pub struct ReprojPlanMeta {
    pub dst_crs: CrsModel,
    pub dst_pixel_to_crs: Affine2D,
    pub src_crs_models: Vec<CrsModel>,
    src_grids: Vec<GeoGrid>,
    pub resolved_ifds: Vec<u16>,
}

/// One schedulable output rectangle.
#[derive(Debug, Clone)]
pub struct PlannedUnit {
    pub id: UnitId,
    /// Position in the static execution order `π`.
    pub order_idx: usize,
    /// Output rectangle in query-relative pixel coordinates `[0..out_w) × [0..out_h)`.
    pub output_rect: Rect,
    /// Exact block-row dependencies.
    pub deps: Vec<BlockDep>,
    pub native_tile: Option<NativeTileSpec>,
    pub histogram_only: bool,
    /// Present for reprojected/warped units; `None` for aligned zero-copy streaming units.
    pub warps: Option<Vec<UnitInputWarp>>,
}

impl PlannedUnit {
    pub fn output_bytes(&self, format: PixelFormat) -> usize {
        if self.histogram_only {
            0
        } else {
            self.output_rect.area() as usize * format.bytes_per_pixel()
        }
    }

    /// Chunky inputs can bind distinct VM slots to the same physical block.
    pub fn block_keys(&self) -> BTreeSet<BlockKey> {
        self.deps.iter().map(|dep| dep.block).collect()
    }
}

/// Metadata and exact liveness schedule for one physical source block.
#[derive(Debug, Clone)]
pub struct PlannedBlock {
    pub key: BlockKey,
    pub offset: u64,
    pub compressed_len: u32,
    pub spec: BlockSpec,
    /// Total number of units that reference this block.
    pub total_uses: u32,
    /// Sorted list of `order_idx` positions in `π` that use this block (for Belady's MIN).
    pub use_positions: Vec<usize>,
    /// Exact row horizon: `max(dep.row_end)` over every unit that reads this block,
    /// including resampling halos. Rows at or past it are never read by this plan, so a
    /// decoder may stop there. Blocks of displayed native tiles (which also source the
    /// GPU gutters) use the whole block height: GPU residency is granted only to
    /// physically complete, validated blocks. `HistogramOnly` units of already-resident
    /// tiles read their valid rows only.
    pub needed_rows: u32,
}

/// Offline Belady's MIN simulation report computed *before* fetching a single byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinSimReport {
    pub unique_blocks: usize,
    pub total_compressed_bytes: u64,
    pub peak_decoded_bytes: usize,
    pub predicted_refetches: usize,
}

/// One physical block slice inside a coalesced HTTP byte-range fetch.
#[derive(Debug, Clone, Copy)]
pub struct CoalescedBlock {
    pub key: BlockKey,
    pub offset: u64,
    pub len: u32,
}

/// A merged contiguous HTTP byte range `[start, end)` covering 1 or more nearby blocks
/// from the same source. Gap bytes between blocks are streamed through and discarded in O(1).
#[derive(Debug, Clone)]
pub struct CoalescedRange {
    pub source: SourceId,
    pub start: u64,
    pub end: u64,
    pub blocks: Vec<CoalescedBlock>,
}

/// Coalesce nearby byte ranges per source (mirrored from `cogzilla-io::coalesce_ranges`
/// without async/`wasm-bindgen` dependencies). A compressed block is indivisible, so a
/// block larger than the cap can serve contained blocks without extending the range.
pub fn coalesce_block_ranges(
    reqs: Vec<CoalescedBlock>,
    gap_threshold: u64,
    max_span_bytes: u64,
) -> Vec<CoalescedRange> {
    coalesce_block_ranges_where(reqs, gap_threshold, max_span_bytes, u64::MAX, |_, _, _| {
        true
    })
}

/// Also bound total discarded gap bytes per coalesced response and let the
/// caller fence off byte ranges belonging to undecided tiles.
pub fn coalesce_block_ranges_where(
    mut reqs: Vec<CoalescedBlock>,
    gap_threshold: u64,
    max_span_bytes: u64,
    max_gap_bytes_per_span: u64,
    allow_gap: impl Fn(SourceId, u64, u64) -> bool,
) -> Vec<CoalescedRange> {
    if reqs.is_empty() {
        return Vec::new();
    }
    // Process the outer block first even when a shorter alias has the smaller key.
    reqs.sort_unstable_by_key(|r| (r.key.source, r.offset, std::cmp::Reverse(r.len), r.key));

    let mut spans: Vec<CoalescedRange> = Vec::with_capacity(reqs.len());
    let mut gap_bytes: u64 = 0;
    for r in reqs {
        let r_end = r.offset.saturating_add(r.len as u64);
        if let Some(last) = spans.last_mut() {
            if last.source == r.key.source {
                let new_end = last.end.max(r_end);
                let contained = r.offset >= last.start && r_end <= last.end;
                let total_gap = gap_bytes.saturating_add(r.offset.saturating_sub(last.end));
                let extends_within_cap = r.offset <= last.end.saturating_add(gap_threshold)
                    && new_end.saturating_sub(last.start) <= max_span_bytes
                    && total_gap <= max_gap_bytes_per_span
                    && (last.end >= r.offset || allow_gap(r.key.source, last.end, r.offset));
                if contained || extends_within_cap {
                    if !contained {
                        gap_bytes = total_gap;
                    }
                    last.end = new_end;
                    last.blocks.push(r);
                    continue;
                }
            }
        }
        gap_bytes = 0;
        spans.push(CoalescedRange {
            source: r.key.source,
            start: r.offset,
            end: r_end,
            blocks: vec![r],
        });
    }
    spans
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

/// Static bipartite execution plan (`blocks <-> units`) with exact liveness.
#[derive(Debug, Clone)]
pub struct Plan {
    pub window: Rect,
    pub units: Vec<PlannedUnit>,
    pub blocks: BTreeMap<BlockKey, PlannedBlock>,
    /// Reverse index: `block -> list of UnitIds waiting on it`.
    pub block_to_units: BTreeMap<BlockKey, Vec<UnitId>>,
    /// Present for reprojected plans; enables on-the-fly coordinate grid evaluation in `rg-exec`.
    pub reproj_meta: Option<ReprojPlanMeta>,
}

/// Compute footprints before narrowing to wasm32 pointer-sized arithmetic.
fn decoded_bytes(spec: BlockSpec) -> u128 {
    u128::from(spec.width)
        * u128::from(spec.height)
        * u128::from(spec.samples_per_pixel)
        * spec.bytes_per_sample() as u128
}

fn check_footprint(
    block_bytes: u128,
    rect: Rect,
    format: Option<PixelFormat>,
    budget: usize,
) -> Result<(), PlanError> {
    let needed = block_bytes
        + u128::from(rect.area()) * format.map_or(0, PixelFormat::bytes_per_pixel) as u128;
    if needed > budget as u128 {
        return Err(PlanError::BudgetInfeasible {
            needed: usize::try_from(needed).unwrap_or(usize::MAX),
            budget,
        });
    }
    Ok(())
}

impl Plan {
    /// Build a static bipartite plan for aligned-grid inputs over `window`.
    pub fn build(
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        window: Rect,
        streaming_band_rows: u32,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
        Self::build_with_format(
            sources,
            inputs,
            window,
            streaming_band_rows,
            PixelFormat::Rgba8,
            arena_budget,
        )
    }

    pub fn build_with_format(
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        window: Rect,
        streaming_band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
        if inputs.is_empty() {
            return Err(PlanError::NoInputs);
        }
        if window.is_empty() {
            return Err(PlanError::EmptyWindow);
        }
        let primary = inputs[0];
        let primary_cog = sources
            .get(&primary.source)
            .ok_or(PlanError::MissingSource(primary.source))?;
        let primary_ifd = primary_cog
            .ifds
            .get(primary.ifd as usize)
            .ok_or(PlanError::InvalidIfd(primary.source, primary.ifd))?;

        for binding in inputs {
            let cog = sources
                .get(&binding.source)
                .ok_or(PlanError::MissingSource(binding.source))?;
            let ifd = cog
                .ifds
                .get(usize::from(binding.ifd))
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
            let grids = source_grids(sources, inputs)?;
            let primary_grid = grids[&primary.source].require(primary.source, primary.ifd)?;
            for binding in &inputs[1..] {
                let cog = grids[&binding.source].cog;
                let grid = grids[&binding.source].require(binding.source, binding.ifd)?;
                let same_crs = (cog.geo_keys == primary_cog.geo_keys)
                    || native::equivalent_crs(primary_cog, cog);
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

        let mut plan = Self::row_plan(clamped);
        for ty in ty0..ty1 {
            for tx in tx0..tx1 {
                let tile_rect = Rect::new(
                    tx * tw,
                    ty * th,
                    (tx * tw).saturating_add(tw).min(primary_ifd.width),
                    (ty * th).saturating_add(th).min(primary_ifd.height),
                );
                let Some(vis) = tile_rect.intersect(clamped) else {
                    continue;
                };

                plan.append_tile_rows(
                    sources,
                    inputs,
                    tx,
                    ty,
                    vis,
                    (clamped.x0, clamped.y0),
                    band_h,
                    Some(format),
                    arena_budget,
                    None,
                )?;
            }
        }
        Ok(plan)
    }

    /// A plan with no units or blocks (metadata-only probes complete as soon as headers load).
    pub fn empty() -> Self {
        Self::row_plan(Rect::new(0, 0, 0, 0))
    }

    fn row_plan(window: Rect) -> Self {
        Self {
            window,
            units: Vec::new(),
            blocks: BTreeMap::new(),
            block_to_units: BTreeMap::new(),
            reproj_meta: None,
        }
    }

    fn append_tile_rows(
        &mut self,
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        tx: u32,
        ty: u32,
        vis: Rect,
        origin: (u32, u32),
        band_h: u32,
        format: Option<PixelFormat>,
        arena_budget: usize,
        native_tile: Option<NativeTileSpec>,
    ) -> Result<(), PlanError> {
        let primary = &sources[&inputs[0].source].ifds[inputs[0].ifd as usize];
        let (tw, th) = (primary.tile_width, primary.tile_height);
        let mut y = vis.y0;
        while y < vis.y1 {
            let y_end = y.saturating_add(band_h).min(vis.y1);
            let unit_id = UnitId(self.units.len() as u32);
            let order_idx = self.units.len();
            let out_rect = Rect::new(
                vis.x0 - origin.0,
                y - origin.1,
                vis.x1 - origin.0,
                y_end - origin.1,
            );

            let mut deps = Vec::with_capacity(inputs.len());
            let mut min_unit_bytes = 0u128;
            let mut seen_in_unit = BTreeSet::new();

            for (inp_idx, binding) in inputs.iter().enumerate() {
                let cog = sources
                    .get(&binding.source)
                    .ok_or(PlanError::MissingSource(binding.source))?;
                let ifd = cog
                    .ifds
                    .get(binding.ifd as usize)
                    .ok_or(PlanError::InvalidIfd(binding.source, binding.ifd))?;
                if binding.band >= ifd.samples_per_pixel {
                    return Err(PlanError::InvalidBand(
                        binding.source,
                        binding.ifd,
                        binding.band,
                    ));
                }
                let Some((block_idx, loc)) = tile_block_index(ifd, tx, ty, binding.band) else {
                    continue;
                };
                let TileLocation::Data { offset, len } = loc else {
                    continue;
                };

                let key = BlockKey {
                    source: binding.source,
                    ifd: binding.ifd,
                    block_idx,
                };
                let spec = BlockSpec::from_ifd(
                    ifd,
                    block_idx,
                    cog.nodata_f64.or_else(|| cog.nodata.map(f64::from)),
                );
                let pb = self.blocks.entry(key).or_insert_with(|| PlannedBlock {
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
                    self.block_to_units.entry(key).or_default().push(unit_id);
                    min_unit_bytes += decoded_bytes(spec);
                }
                let row_end = y_end - ty * th;
                // A native GPU tile becomes resident across queries only once its block is
                // physically complete and validated (trailer and checksum included), so a
                // displayed tile's horizon is the whole block (gutters sample those same
                // textures). A HistogramOnly unit serves a tile that is already resident and
                // reads only its valid rows, never the TIFF padding below them.
                let horizon = if native_tile.is_some() && format.is_some() {
                    spec.height
                } else {
                    row_end
                };
                pb.needed_rows = pb.needed_rows.max(horizon);

                let band_offset = match ifd.planar_config {
                    PlanarConfig::Chunky => binding.band,
                    PlanarConfig::Planar => 0,
                };
                deps.push(BlockDep {
                    input_idx: inp_idx as u8,
                    block: key,
                    tile_x_off: vis.x0 - tx * tw,
                    row_start: y - ty * th,
                    row_end,
                    band_offset,
                    block_origin_x: tx * tw,
                    block_origin_y: ty * th,
                });
            }

            check_footprint(min_unit_bytes, out_rect, format, arena_budget)?;

            self.units.push(PlannedUnit {
                id: unit_id,
                order_idx,
                output_rect: out_rect,
                deps,
                warps: None,
                native_tile,
                histogram_only: format.is_none(),
            });
            y = y_end;
        }
        Ok(())
    }

    /// Build a static bipartite plan with full CRS reprojection using `cogzilla-proj::fill_adaptive_grid`.
    ///
    /// - Resolves `IfdChoice::Auto` per input via CRS-agnostic Jacobian overview selection.
    /// - Uses a patch-size feasibility ladder (`patch_size -> 32 -> 16`) so zoomed-out or tight-arena
    ///   queries degrade gracefully instead of failing unnecessarily.
    /// - Stores only lightweight `src_rect` per unit (no viewport-sized `u`/`v` buffers in `Plan`).
    pub fn build_reprojected(
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        target: &ReprojTarget,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
        Self::build_reprojected_with_format(
            sources,
            inputs,
            target,
            PixelFormat::Rgba8,
            arena_budget,
        )
    }

    pub fn build_reprojected_with_format(
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        target: &ReprojTarget,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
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
                    PlanError::Proj(err)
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
                match Self::try_build_reprojected_with_patch(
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
                    Ok(plan) => return Ok(plan),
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
    ) -> Result<Self, PlanError> {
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
                                let key = BlockKey {
                                    source: binding.source,
                                    ifd: ifd_idx,
                                    block_idx,
                                };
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
                                let row_end =
                                    (src_rect.y1.saturating_sub(block_y0)).min(spec.height);
                                pb.needed_rows = pb.needed_rows.max(row_end);

                                deps.push(BlockDep {
                                    input_idx: inp_idx as u8,
                                    block: key,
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

        Ok(Self {
            window: Rect::new(0, 0, target.width, target.height),
            units,
            blocks,
            block_to_units,
            reproj_meta: Some(meta),
        })
    }

    /// Offline Belady's MIN simulation over `π`: predicts exact peak decoded bytes and refetches
    /// before issuing a single network request.
    pub fn simulate_min(&self, budget_bytes: usize) -> Result<MinSimReport, PlanError> {
        let overflow = || PlanError::BudgetInfeasible {
            needed: usize::MAX,
            budget: budget_bytes,
        };
        let mut resident: BTreeMap<BlockKey, usize> = BTreeMap::new();
        let mut resident_bytes = 0usize;
        let mut peak_decoded_bytes = 0usize;
        let mut fetches = 0usize;
        let mut fetched_once: BTreeSet<BlockKey> = BTreeSet::new();

        for unit in &self.units {
            let needed = unit.block_keys();
            for &key in &needed {
                if resident.contains_key(&key) {
                    continue;
                }
                let size = self.blocks[&key]
                    .spec
                    .total_decoded_bytes()
                    .map_err(|_| overflow())?;
                while size > budget_bytes.saturating_sub(resident_bytes) {
                    let victim = resident
                        .keys()
                        .filter(|k| !needed.contains(k))
                        .max_by_key(|k| self.next_use_after(**k, unit.order_idx))
                        .copied();
                    let Some(v) = victim else {
                        break;
                    };
                    if let Some(sz) = resident.remove(&v) {
                        resident_bytes -= sz;
                    }
                }
                resident.insert(key, size);
                resident_bytes = resident_bytes.checked_add(size).ok_or_else(overflow)?;
                peak_decoded_bytes = peak_decoded_bytes.max(resident_bytes);
                if !fetched_once.insert(key) {
                    fetches += 1;
                }
            }
            for &key in &needed {
                if self.next_use_after(key, unit.order_idx) == usize::MAX {
                    if let Some(sz) = resident.remove(&key) {
                        resident_bytes -= sz;
                    }
                }
            }
        }

        let total_compressed_bytes = self.blocks.values().map(|b| b.compressed_len as u64).sum();

        Ok(MinSimReport {
            unique_blocks: self.blocks.len(),
            total_compressed_bytes,
            peak_decoded_bytes,
            predicted_refetches: fetches,
        })
    }

    /// Next `order_idx > after` that uses `key`, or `usize::MAX` if no future use exists.
    pub fn next_use_after(&self, key: BlockKey, after: usize) -> usize {
        let Some(pb) = self.blocks.get(&key) else {
            return usize::MAX;
        };
        let pos = pb.use_positions.partition_point(|&idx| idx <= after);
        pb.use_positions.get(pos).copied().unwrap_or(usize::MAX)
    }
}
