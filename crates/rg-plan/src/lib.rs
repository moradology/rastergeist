//! Static bipartite query planner (`source blocks <-> output units`), exact liveness
//! analysis, overview selection, `pure-proj` reprojection planning, and offline Belady's MIN memory/refetch simulator.

use std::collections::{BTreeMap, BTreeSet};

use pure_proj::CrsModel;
use rg_core::Affine2D;
use rg_core::{BlockKey, PixelFormat, Rect, SourceId, UnitId};

use rg_format::{BlockAddress, BlockSpec, LocatedBlock, SourceIndex};

#[cfg(feature = "pixel-grid")]
pub use rg_mesh::{
    pixel_clip_mask, pixel_clip_masks, pixel_compatible_levels, plan_pixel_scene,
    plan_pixel_scene_from_rank, plan_pixel_scene_with_budget,
};
pub use rg_mesh::{
    Camera3857, ClipMask, ClipRows, ClipRowsBuilder, DEFAULT_GPU_BYTES, GeometryKey, MeshLevel,
    MeshTopology, MeshVertex, NativeView, SceneFit, SceneLevel, SceneMesh, TileMesh, clip_masks,
    plan_native_view, plan_native_view_with_budget, plan_native_view_with_residency,
    plan_paged_scene, plan_paged_scene_with_masks, plan_scene_mesh,
};
mod composite;
pub use composite::{
    AccId, AccRead, AccumulatorSpec, CompositeGrid, FoldOrder, LoopOrder, composite_cell_pixels,
    composite_cells, count_mask_block, internal_mask_block, key_first_input_bound, mask_block_key,
};
mod native;
#[cfg(feature = "pixel-grid")]
mod pixel;
#[cfg(feature = "pixel-grid")]
pub use pixel::{PixelPageDemand, pixel_wanted_pages};
mod point_series;
pub mod predict;
pub use point_series::{PointCompanion, SeriesLevel, SeriesSlot};
pub mod prune;
pub use prune::{BlockStats, ProvisionalStretch, PruneReport};
#[cfg(feature = "stencils")]
mod stencil;
#[cfg(feature = "stencils")]
pub use stencil::{StencilInput, StencilOutput, StencilUnit, estimate_stencil_scratch_bytes};
mod wanted;
mod warp;
pub use native::NativeRowPlanner;
pub use wanted::{GroundProjection, LOD_BIAS, PageCamera, WantedPage, filter_reach, wanted_pages};
// Georeferencing lives in `rg-georef`; re-exported so downstream crates keep their paths.
use rg_georef::{GeoGrid, SourceGrids, overview_levels, source_grids};
#[cfg(feature = "pixel-grid")]
pub use rg_georef::{
    PixelCamera, pixel_decimation, point_block_at_pixel, rescale_pixel, resolve_pixel_grid,
};
pub use rg_georef::{
    IfdChoice, InputBinding, NativeLevel, NativeTileMode, NativeTileSpec, PlanError,
    ResolvedBinding, TargetCamera, TargetGrid, resolve_common_grid, select_overview,
    source_point_to_pixel,
};
#[cfg(feature = "stencils")]
pub use rg_georef::{PixelSpacing, SpacingError, SpacingModel, resolve_spacing};

/// Validate the actual selected level, including sparse tiles with no block.
pub fn validate_scalar_type(
    source: SourceId,
    ifd: u16,
    ty: rg_core::SampleType,
) -> Result<(), PlanError> {
    rg_kernel::ScalarSampleType::try_from(ty)
        .map(|_| ())
        .map_err(|_| PlanError::UnsupportedSampleType(source, ifd, ty))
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

/// Role of a block dependency within an output unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepRole {
    /// Pixel sample values feeding an expression input slot.
    #[default]
    Value,
    /// Per-pixel validity mask paired with the `Value` deps of the same `input_idx`.
    ValidityMask,
    /// TIFF ExtraSamples 1 or 2, paired with a non-alpha input. `associated` divides its value.
    Alpha { associated: bool },
}

/// Dependency of an output unit on a specific row range `[row_start, row_end)` inside a source block.
///
/// Field meaning depends on the owning unit's [`UnitKind`]:
///
/// - **Aligned** ([`UnitKind::Aligned`] and [`UnitKind::Native`]): source pixels map 1:1 onto
///   output pixels. There is at most one `Value` dep (and at most one `ValidityMask` dep) per
///   input slot and an optional alpha dependency (none for a sparse block).
/// - **Warped** ([`UnitKind::Warped`]): the block is one of possibly several that cover an
///   input's [`UnitInputWarp::src_rect`], which execution copies into a window and resamples.
///
/// In both cases the unit can run once the block has decoded `row_end` rows.
#[derive(Debug, Clone, Copy)]
pub struct BlockDep {
    /// Expression input slot this dependency feeds.
    pub input_idx: u8,
    /// Whether this block supplies sample values or a per-pixel validity mask.
    pub role: DepRole,
    pub block: BlockKey,
    /// Aligned: block-local column of the unit's leftmost output pixel.
    /// Warped: unused, always 0.
    pub tile_x_off: u32,
    /// First required block-local row. Aligned: the source row of output row 0, with later
    /// output rows following consecutively. Warped: first row overlapping `src_rect`
    /// (window assembly does not read it; it clips by `block_origin_*` and `src_rect`).
    pub row_start: u32,
    /// Exclusive end of the required block-local rows. Aligned: `row_start` plus the unit
    /// height. Warped: last row overlapping `src_rect`, plus one.
    pub row_end: u32,
    /// Sample index of the band within a pixel (0 for planar sources).
    pub band_offset: u16,
    /// Block's left pixel column in source IFD coordinates. Read only for warped units.
    pub block_origin_x: u32,
    /// Block's top pixel row in source IFD coordinates. Read only for warped units.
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
    /// The first slot whose reprojection coordinates are bit-identical to this slot's.
    uv_class: Vec<usize>,
    /// Coordinate grids and exact projections evaluated while discovering source bounds.
    pub planning_warp_calls: u64,
    pub planning_proj_points: u64,
}

/// Whether a native tile strip is emitted or only counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeOutput {
    Display,
    /// A strip from one physical band, before the expression and calibration.
    Band {
        /// Logical VM binding, retained even when the physical planner takes one input.
        slot: u8,
        pool: u32,
        sample_type: rg_core::SampleType,
    },
    /// The texture is already resident: evaluate for analytics, write no output.
    HistogramOnly,
}

/// How a unit reads its inputs and what it produces.
#[derive(Debug, Clone)]
pub enum UnitKind {
    /// Zero-copy streaming over source rows into a window fragment.
    Aligned,
    /// A row strip of one native tile, read the same way as `Aligned`.
    Native {
        tile: NativeTileSpec,
        output: NativeOutput,
    },
    /// Reprojected: resample one source window per input.
    Warped(Vec<UnitInputWarp>),
    Accumulate {
        /// A ranking pass may use the key as a proxy for a proven finite value.
        key_only: bool,
        acc: AccId,
        read: AccRead,
    },
    /// Dependency ranges address this unit's flat dependency vector, preserving scene-local slots.
    Fused {
        acc: AccId,
        reads: Vec<(rg_core::SceneIndex, AccRead, std::ops::Range<usize>)>,
    },
    Finalize {
        acc: AccId,
    },
    /// The expression is proven uniform. Keep the original output and analytics routing.
    Fill {
        fill: rg_expr::Prune,
        inner: Box<UnitKind>,
    },
    /// Halo-expanded spatial stencil unit (aligned window or native tile strip).
    #[cfg(feature = "stencils")]
    Stencil(Box<StencilUnit>),
}

impl UnitKind {
    pub fn acc_id(&self) -> Option<AccId> {
        match self {
            Self::Accumulate { acc, .. } | Self::Fused { acc, .. } | Self::Finalize { acc } => {
                Some(*acc)
            }
            _ => None,
        }
    }
}

/// One schedulable output rectangle.
#[derive(Debug, Clone)]
pub struct PlannedUnit {
    pub scene: rg_core::SceneIndex,
    pub id: UnitId,
    /// Position in the static execution order `π`.
    pub order_idx: usize,
    /// Output rectangle in query-relative pixel coordinates `[0..out_w) × [0..out_h)`.
    pub output_rect: Rect,
    /// Exact block-row dependencies.
    pub deps: Vec<BlockDep>,
    pub kind: UnitKind,
}

impl PlannedUnit {
    pub fn output_kind(&self) -> &UnitKind {
        if let UnitKind::Fill { inner, .. } = &self.kind {
            inner
        } else {
            &self.kind
        }
    }

    #[cfg(feature = "stencils")]
    pub fn is_stencil(&self) -> bool {
        matches!(self.output_kind(), UnitKind::Stencil(_))
    }

    #[cfg(feature = "stencils")]
    pub fn stencil_unit(&self) -> Option<&StencilUnit> {
        match self.output_kind() {
            UnitKind::Stencil(unit) => Some(unit),
            _ => None,
        }
    }

    #[cfg(feature = "stencils")]
    pub fn stencil_scratch_bytes(&self) -> usize {
        self.stencil_unit().map_or(0, |u| u.scratch_bytes)
    }

    pub fn native_tile(&self) -> Option<NativeTileSpec> {
        match self.output_kind() {
            UnitKind::Native { tile, .. } => Some(*tile),
            #[cfg(feature = "stencils")]
            UnitKind::Stencil(unit) => match unit.output {
                StencilOutput::Native { tile, .. } => Some(tile),
                StencilOutput::Aligned => None,
            },
            _ => None,
        }
    }

    pub fn histogram_only(&self) -> bool {
        match self.output_kind() {
            UnitKind::Native {
                output: NativeOutput::HistogramOnly,
                ..
            } => true,
            #[cfg(feature = "stencils")]
            UnitKind::Stencil(unit) => matches!(
                unit.output,
                StencilOutput::Native {
                    output: NativeOutput::HistogramOnly,
                    ..
                }
            ),
            _ => false,
        }
    }

    pub fn output_bytes(&self, format: PixelFormat) -> usize {
        if let UnitKind::Native {
            output: NativeOutput::Band { sample_type, .. },
            ..
        } = self.kind
        {
            return self.output_rect.area() as usize * sample_type.bytes_per_sample();
        }
        #[cfg(feature = "stencils")]
        if let UnitKind::Stencil(unit) = self.output_kind()
            && let StencilOutput::Native {
                output: NativeOutput::Band { sample_type, .. },
                ..
            } = unit.output
        {
            return self.output_rect.area() as usize * sample_type.bytes_per_sample();
        }
        if self.histogram_only() || matches!(self.kind, UnitKind::Accumulate { .. }) {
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

/// Decoded storage retained between the first and last band that uses a block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BlockStorage {
    #[default]
    Whole,
    RowRing {
        rows: u32,
        /// Codec state and any predictor reversal scratch.
        inflate_state: u32,
        /// Maximum unread compressed suffix in the engine.
        lookahead: u32,
    },
}

/// Metadata and exact liveness schedule for one physical source block.
#[derive(Debug, Clone)]
pub struct PlannedBlock {
    /// Uses padding beside the storage flags. Exceptional addresses reuse the
    /// object and length slots, never entering the byte range scheduler.
    pub delivery: Delivery,
    pub storage: BlockStorage,
    /// Verified maximum frame history, enforced when admitting a Zstd row ring.
    pub zstd_window: Option<u32>,
    /// Range object or directory page for a pending or resolved address.
    pub object: rg_core::ObjectId,
    /// A missing chunk is materialized locally from its typed fill sample.
    pub fill: Option<f64>,
    /// A pending page resolved to absence. Remove its dependencies before admission.
    pub sparse: bool,
    pub key: BlockKey,
    pub offset: u64,
    pub compressed_len: u32,
    pub spec: BlockSpec,
    /// Total number of units that reference this block.
    pub total_uses: u32,
    /// Sorted list of `order_idx` positions in `π` that use this block (for Belady's MIN).
    pub use_positions: Vec<usize>,
    /// Row horizon: `max(dep.row_end)` over every unit that reads this block, resampling
    /// halos included. Rows at or past it are never read by this plan, so a decoder may
    /// stop there. Blocks of displayed native tiles (which also source the GPU gutters)
    /// use the whole block height: GPU residency is granted only to physically complete,
    /// validated blocks. `HistogramOnly` units of already-resident tiles read their valid
    /// rows only. Whole-chunk codecs and plane-sequential layouts always require full height.
    pub needed_rows: u32,
}

/// A physical companion tile read alongside a value: an internal mask or an alpha sample.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompanionBlock {
    pub key: BlockKey,
    pub offset: u64,
    pub len: u32,
    pub spec: BlockSpec,
    pub band_offset: u16,
}

/// A companion of one value tile. Render and point-series planning share these
/// lookups so both register identical `ValidityMask` and `Alpha` dependencies.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Companion {
    /// No stored companion tile: every paired value is invalid and need not be read.
    Sparse,
    Block(CompanionBlock),
}

impl Companion {
    pub(crate) fn block(self) -> Option<CompanionBlock> {
        match self {
            Self::Sparse => None,
            Self::Block(b) => Some(b),
        }
    }
}

/// Internal-mask tile `idx` (in the mask IFD's own tile grid) paired with `data`.
pub(crate) fn mask_companion(
    mask: &rg_format::MaskIfdMeta,
    data: BlockKey,
    idx: u32,
    data_spec: BlockSpec,
) -> Companion {
    match mask
        .tile_byte_range(idx as usize)
        .filter(|&(off, _)| off != 0)
    {
        Some((offset, len)) => Companion::Block(CompanionBlock {
            key: mask_block_key(data, idx),
            offset,
            len,
            spec: composite::mask_spec(mask, idx, data_spec),
            band_offset: 0,
        }),
        None => Companion::Sparse,
    }
}

/// Alpha sample tile `(tx, ty)` paired with a non-alpha `binding`, and whether it
/// premultiplies that band. `None` when the band carries no source opacity.
pub(crate) fn alpha_companion(
    cog: &SourceIndex,
    binding: ResolvedBinding,
    tx: u32,
    ty: u32,
) -> Option<(Companion, bool)> {
    let (band, associated) = cog.alpha(binding.ifd, binding.band)?;
    let companion = match resolve_tile_blocks(cog, ResolvedBinding { band, ..binding }, tx, ty) {
        Some((
            key,
            LocatedBlock {
                address: BlockAddress::Range { offset, len, .. },
                spec,
                band_offset,
                ..
            },
        )) => Companion::Block(CompanionBlock {
            key,
            offset,
            len,
            spec,
            band_offset,
        }),
        _ => Companion::Sparse,
    };
    Some((companion, associated))
}

/// Resolve a physical source tile through the same sparse/planar/chunky lookup
/// used for both foreground admission and compressed-byte prediction.
fn resolve_tile_blocks(
    cog: &SourceIndex,
    binding: ResolvedBinding,
    tx: u32,
    ty: u32,
) -> Option<(BlockKey, LocatedBlock)> {
    let loc = cog.locate(binding.ifd, tx, ty, binding.band)?;
    if matches!(loc.address, BlockAddress::Sparse) {
        return None;
    }
    Some((
        BlockKey {
            source: binding.source,
            ifd: binding.ifd,
            block_idx: loc.block_idx,
        },
        loc,
    ))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delivery {
    Range,
    Whole,
    Inline,
}
impl PlannedBlock {
    /// Resolve a page before admission. Sparse results have no storage or consumers
    /// and must be removed from the dependency graph by the caller.
    pub fn resolve_address(
        &mut self,
        page: rg_format::PageId,
        address: BlockAddress,
    ) -> Result<(), PlanError> {
        if self.address() != (BlockAddress::Pending { page }) {
            return Err(PlanError::InvalidNativeTile("unexpected directory page"));
        }
        match address {
            BlockAddress::Range {
                object,
                offset,
                len,
            } if len != 0 && offset.checked_add(u64::from(len)).is_some() => {
                self.object = object;
                self.offset = offset;
                self.compressed_len = len;
            }
            BlockAddress::Whole { object, max_bytes } if max_bytes > 0 => {
                self.delivery = Delivery::Whole;
                self.object = object;
                self.compressed_len = max_bytes;
            }
            BlockAddress::Inline { payload } => {
                self.delivery = Delivery::Inline;
                self.object = rg_core::ObjectId(payload.0);
            }
            BlockAddress::Pending { page: next } if next != page => {
                self.object = rg_core::ObjectId(next.0)
            }
            BlockAddress::Fill { value } => self.fill = Some(value),
            BlockAddress::Sparse => self.sparse = true,
            _ => {
                return Err(PlanError::InvalidNativeTile(
                    "invalid resolved block address",
                ));
            }
        }
        Ok(())
    }
    pub fn address(&self) -> BlockAddress {
        if self.sparse {
            BlockAddress::Sparse
        } else if let Some(value) = self.fill {
            BlockAddress::Fill { value }
        } else if self.delivery == Delivery::Whole {
            BlockAddress::Whole {
                object: self.object,
                max_bytes: self.compressed_len,
            }
        } else if self.delivery == Delivery::Inline {
            BlockAddress::Inline {
                payload: rg_format::PayloadId(self.object.0),
            }
        } else if self.compressed_len == 0 {
            BlockAddress::Pending {
                page: rg_format::PageId(self.object.0),
            }
        } else {
            BlockAddress::Range {
                object: self.object,
                offset: self.offset,
                len: self.compressed_len,
            }
        }
    }

    /// The same reservation is used by admission and by the zero-refetch simulation.
    pub fn storage_bytes(&self) -> usize {
        if self.sparse {
            return 0;
        }
        match self.storage {
            BlockStorage::Whole => self.spec.total_decoded_bytes().unwrap_or(usize::MAX),
            BlockStorage::RowRing {
                rows,
                inflate_state,
                lookahead,
            } => self
                .spec
                .row_stride_bytes()
                .unwrap_or(usize::MAX)
                .saturating_mul(rows as usize)
                .saturating_add(inflate_state as usize)
                .saturating_add(lookahead as usize),
        }
    }
}

/// Offline Belady's MIN simulation report computed *before* fetching a single byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinSimReport {
    pub peak_accumulator_bytes: usize,
    pub loop_order: LoopOrder,
    pub pruned: PruneReport,
    pub unique_blocks: usize,
    pub total_compressed_bytes: u64,
    pub peak_decoded_bytes: usize,
    pub predicted_refetches: usize,
}

/// Select the coarsest compatible overview IFD in `cog` for a reprojected `target` using the
/// local Jacobian in **source IFD0 pixels per destination pixel** (CRS-agnostic: works identically
/// for EPSG:4326 degrees, UTM meters, Albers, rotated grids, and Web Mercator `cos(lat)` stretch).
pub fn select_overview_for_target(
    cog: &SourceIndex,
    src_crs: &CrsModel,
    target: &ReprojTarget,
) -> u16 {
    select_cached_overview(&SourceGrids::new(cog), src_crs, target)
}

fn select_cached_overview(grids: &SourceGrids, src_crs: &CrsModel, target: &ReprojTarget) -> u16 {
    if grids.source.levels() <= 1 {
        return 0;
    }
    let Some(ratio) = overview_scale(grids, src_crs, target) else {
        return 0;
    };
    overview_levels(grids)
        .into_iter()
        .rfind(|&(dec, _)| dec <= ratio * 1.15)
        .map_or(0, |(_, idx)| idx)
}

// Local Jacobian over the target footprint, in source pixels per target pixel.
fn overview_scale(grids: &SourceGrids, src_crs: &CrsModel, target: &ReprojTarget) -> Option<f64> {
    let grid = grids.get(0).ok()?;
    let inverse = target.dst_pixel_to_crs.invert()?;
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
    Some(rg_georef::target_scale(
        &view,
        [0., 0., f64::from(target.width), f64::from(target.height)],
    ))
}

struct TargetProjection<'a> {
    grid: &'a GeoGrid,
    center_x: f64,
    src_crs: &'a CrsModel,
    target: &'a ReprojTarget,
    inverse: Affine2D,
}

impl rg_georef::ViewProjection for TargetProjection<'_> {
    fn grid(&self) -> &GeoGrid {
        self.grid
    }
    fn forward(&self, p: [f64; 2]) -> Option<[f64; 2]> {
        let (x, y) = self.grid.project_edge(p[0], p[1]);
        let (x, y) = self
            .src_crs
            .transformer_to(&self.target.dst_crs)
            .point(x, y)
            .ok()?;
        let x = rg_georef::nearest_world_x(&self.target.dst_crs, x, self.center_x);
        Some(self.inverse.forward(x, y).into())
    }
    fn inverse(&self, p: [f64; 2]) -> Option<[f64; 2]> {
        let (x, y) = self.target.dst_pixel_to_crs.forward(p[0], p[1]);
        let (x, y) = self
            .target
            .dst_crs
            .transformer_to(self.src_crs)
            .point(x, y)
            .ok()?;
        Some(self.grid.unproject_in_crs(self.src_crs, x, y).into())
    }
}

/// Which builder produced a plan, with any plan-wide execution context.
#[derive(Debug, Clone)]
// One per plan, so boxing the reprojection context would save nothing worthwhile.
#[allow(clippy::large_enum_variant)]
pub enum PlanKind {
    /// Aligned window rows (also the empty probe plan).
    Rows,
    /// Native tile strips, single-scene or mosaic.
    Native,
    /// Warped units; the context enables on-the-fly coordinate grid evaluation in `rg-exec`.
    Reprojected(ReprojPlanMeta),
    Composite {
        warps: Vec<ReprojPlanMeta>,
        resolved: Vec<Vec<ResolvedBinding>>,
    },
}

/// Static bipartite execution plan (`blocks <-> units`) with exact liveness.
#[derive(Debug, Clone)]
pub struct Plan {
    pub accumulators: Vec<AccumulatorSpec>,
    pub order: LoopOrder,
    pub window: Rect,
    pub units: Vec<PlannedUnit>,
    pub blocks: BTreeMap<BlockKey, PlannedBlock>,
    /// Reverse index: `block -> list of UnitIds waiting on it`.
    pub block_to_units: BTreeMap<BlockKey, Vec<UnitId>>,
    pub kind: PlanKind,
}

/// Compute footprints before narrowing to wasm32 pointer-sized arithmetic.
fn decoded_bytes(spec: BlockSpec) -> u128 {
    u128::from(spec.width)
        * u128::from(spec.height)
        * u128::from(spec.samples_per_pixel())
        * spec.bytes_per_sample() as u128
}

#[cfg(not(feature = "stencils"))]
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
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[ResolvedBinding],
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
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[ResolvedBinding],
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
            // Every source was looked up above.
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

                plan.append_tile_rows(
                    sources,
                    inputs,
                    tx,
                    ty,
                    vis,
                    (clamped.x0, clamped.y0),
                    band_h,
                    format,
                    arena_budget,
                    UnitKind::Aligned,
                    &[],
                )?;
            }
        }
        Ok(plan.finish(clamped, PlanKind::Rows))
    }

    /// A plan with no units or blocks (metadata-only probes complete as soon as headers load).
    pub fn empty() -> Self {
        PlanBuilder::default().finish(Rect::new(0, 0, 0, 0), PlanKind::Rows)
    }
}

/// Accumulates units and their block liveness. Each unit is a run of
/// [`Self::register`] calls closed by [`Self::finish_unit`].
#[derive(Default)]
struct PlanBuilder {
    composite: bool,
    units: Vec<PlannedUnit>,
    blocks: BTreeMap<BlockKey, PlannedBlock>,
    block_to_units: BTreeMap<BlockKey, Vec<UnitId>>,
    /// Dependencies of the open unit.
    deps: Vec<BlockDep>,
    /// Total decoded size of distinct physical blocks in the open unit.
    unit_block_bytes: u128,
    /// Open transaction (see [`Self::begin`]): the unit count at its start and
    /// each touched block's prior `needed_rows` (`None` if it was new).
    txn: Option<(usize, BTreeMap<BlockKey, Option<u32>>)>,
}

impl PlanBuilder {
    /// Start a transaction; [`Self::rollback`] undoes every unit and block
    /// mutation made since, so a failed multi-unit append leaves no trace.
    fn begin(&mut self) {
        debug_assert!(self.deps.is_empty());
        self.txn = Some((self.units.len(), BTreeMap::new()));
    }

    fn commit(&mut self) {
        self.txn = None;
    }

    fn rollback(&mut self) {
        let Some((units_len, touched)) = self.txn.take() else {
            return;
        };
        self.units.truncate(units_len);
        self.deps.clear();
        self.unit_block_bytes = 0;
        for (key, prior) in touched {
            match prior {
                None => {
                    self.blocks.remove(&key);
                    self.block_to_units.remove(&key);
                }
                Some(rows) => {
                    if let Some(pb) = self.blocks.get_mut(&key) {
                        pb.needed_rows = rows;
                        pb.use_positions.retain(|&p| p < units_len);
                        pb.total_uses = pb.use_positions.len() as _;
                    }
                    if let Some(v) = self.block_to_units.get_mut(&key) {
                        v.retain(|u| (u.0 as usize) < units_len);
                    }
                }
            }
        }
    }

    /// Register a value followed by its companions, in evaluation order. A sparse
    /// companion makes the whole tile invalid, so skip the data read as well.
    fn register_input(
        &mut self,
        cog: &SourceIndex,
        binding: ResolvedBinding,
        dep: BlockDep,
        loc: LocatedBlock,
        whole: bool,
    ) -> Result<(), PlanError> {
        let ifd = cog.level(binding.ifd).unwrap();
        let spec = loc.spec;
        if self.composite || (cog.mask(binding.ifd).is_none() && cog.extras(binding.ifd).is_empty())
        {
            self.register(dep, loc.address, spec, whole);
            return Ok(());
        }
        let mask = if cog.mask(binding.ifd).is_some() {
            let (key, meta) =
                internal_mask_block(cog, dep.block).ok_or(PlanError::GridMismatch {
                    source_id: binding.source,
                    primary_ifd: binding.ifd,
                    reason: "unsupported internal mask layout or codec",
                })?;
            let idx = key.block_idx & !composite::MASK_INDEX;
            Some((
                DepRole::ValidityMask,
                mask_companion(meta, dep.block, idx, spec),
            ))
        } else {
            None
        };
        let alpha = alpha_companion(
            cog,
            binding,
            dep.block_origin_x / ifd.tile_width,
            dep.block_origin_y / ifd.tile_height,
        )
        .map(|(c, associated)| (DepRole::Alpha { associated }, c));
        let mut companions = [None, None];
        for (slot, companion) in companions.iter_mut().zip([mask, alpha]) {
            if let Some((role, c)) = companion {
                let Some(block) = c.block() else {
                    return Ok(());
                };
                *slot = Some((role, block));
            }
        }
        self.register(dep, loc.address, spec, whole);
        for (role, c) in companions.into_iter().flatten() {
            self.register(
                BlockDep {
                    role,
                    block: c.key,
                    band_offset: c.band_offset,
                    ..dep
                },
                BlockAddress::Range {
                    object: rg_core::ObjectId::ROOT,
                    offset: c.offset,
                    len: c.len,
                },
                c.spec,
                whole,
            );
        }
        Ok(())
    }

    /// Add `dep` to the open unit. Liveness and footprint count each physical block once
    /// per unit, even when several input slots read it.
    ///
    /// `whole_block` raises the block's `needed_rows` to its full height (displayed
    /// native tiles); otherwise it is the unit's `dep.row_end`.
    fn register(
        &mut self,
        dep: BlockDep,
        address: BlockAddress,
        spec: BlockSpec,
        whole_block: bool,
    ) {
        let key = dep.block;
        let order_idx = self.units.len();
        if let Some((_, touched)) = &mut self.txn {
            let prior = self.blocks.get(&key).map(|b| b.needed_rows);
            touched.entry(key).or_insert(prior);
        }
        let pb = self.blocks.entry(key).or_insert_with(|| {
            let (object, offset, compressed_len, fill) = match address {
                BlockAddress::Range {
                    object,
                    offset,
                    len,
                } => (object, offset, len, None),
                BlockAddress::Pending { page } => (rg_core::ObjectId(page.0), 0, 0, None),
                BlockAddress::Inline { payload } => (rg_core::ObjectId(payload.0), 0, 0, None),
                BlockAddress::Whole { object, max_bytes } => (object, 0, max_bytes, None),
                BlockAddress::Fill { value } => (rg_core::ObjectId::ROOT, 0, 0, Some(value)),
                BlockAddress::Sparse => unreachable!("sparse blocks have no dependencies"),
            };
            PlannedBlock {
                delivery: match address {
                    BlockAddress::Inline { .. } => Delivery::Inline,
                    BlockAddress::Whole { .. } => Delivery::Whole,
                    _ => Delivery::Range,
                },
                storage: BlockStorage::Whole,
                zstd_window: None,
                object,
                fill,
                sparse: false,
                key,
                offset,
                compressed_len,
                spec,
                total_uses: 0,
                use_positions: Vec::new(),
                needed_rows: 0,
            }
        });
        pb.needed_rows = pb
            .needed_rows
            .max(if whole_block || spec.caps().whole_chunk {
                spec.height
            } else {
                dep.row_end
            });
        // Units are appended in order and rollback truncates use_positions.
        // Aliased planes therefore need just one liveness entry and reservation.
        if pb.use_positions.last() != Some(&order_idx) {
            pb.total_uses += 1;
            pb.use_positions.push(order_idx);
            self.block_to_units
                .entry(key)
                .or_default()
                .push(UnitId(order_idx as u32));
            self.unit_block_bytes += decoded_bytes(spec);
        }
        self.deps.push(dep);
    }

    /// Close the open unit, rejecting it if it cannot fit in the arena on its own.
    fn finish_unit(
        &mut self,
        output_rect: Rect,
        kind: UnitKind,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Result<(), PlanError> {
        #[cfg(feature = "stencils")]
        {
            let output_bytes: u128 = match &kind {
                UnitKind::Native {
                    output: NativeOutput::Band { sample_type, .. },
                    ..
                } => u128::from(output_rect.area()) * sample_type.bytes_per_sample() as u128,
                UnitKind::Stencil(unit) => match unit.output {
                    StencilOutput::Native {
                        output: NativeOutput::Band { sample_type, .. },
                        ..
                    } => u128::from(output_rect.area()) * sample_type.bytes_per_sample() as u128,
                    StencilOutput::Native {
                        output: NativeOutput::HistogramOnly,
                        ..
                    } => 0,
                    _ => u128::from(output_rect.area()) * format.bytes_per_pixel() as u128,
                },
                UnitKind::Native {
                    output: NativeOutput::HistogramOnly,
                    ..
                }
                | UnitKind::Accumulate { .. } => 0,
                _ => u128::from(output_rect.area()) * format.bytes_per_pixel() as u128,
            };
            let scratch_bytes = match &kind {
                UnitKind::Stencil(unit) => unit.scratch_bytes as u128,
                _ => 0,
            };
            let needed = self
                .unit_block_bytes
                .saturating_add(scratch_bytes)
                .saturating_add(output_bytes);
            if needed > arena_budget as u128 {
                return Err(PlanError::BudgetInfeasible {
                    needed: usize::try_from(needed).unwrap_or(usize::MAX),
                    budget: arena_budget,
                });
            }
            self.close_unit(output_rect, kind);
            Ok(())
        }
        #[cfg(not(feature = "stencils"))]
        {
            let histogram_only = matches!(
                kind,
                UnitKind::Native {
                    output: NativeOutput::HistogramOnly,
                    ..
                }
            );
            check_footprint(
                self.unit_block_bytes,
                output_rect,
                (!histogram_only).then_some(format),
                arena_budget,
            )?;
            self.close_unit(output_rect, kind);
            Ok(())
        }
    }

    fn close_unit(&mut self, output_rect: Rect, kind: UnitKind) {
        let order_idx = self.units.len();
        self.units.push(PlannedUnit {
            scene: rg_core::SceneIndex(0),
            id: UnitId(order_idx as u32),
            order_idx,
            output_rect,
            deps: std::mem::take(&mut self.deps),
            kind,
        });
        self.unit_block_bytes = 0;
    }

    fn finish(self, window: Rect, kind: PlanKind) -> Plan {
        Plan {
            accumulators: Vec::new(),
            order: LoopOrder::PainterRoundRobin,
            window,
            units: self.units,
            blocks: self.blocks,
            block_to_units: self.block_to_units,
            kind,
        }
    }

    fn append_tile_rows(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[ResolvedBinding],
        tx: u32,
        ty: u32,
        vis: Rect,
        origin: (u32, u32),
        band_h: u32,
        format: PixelFormat,
        arena_budget: usize,
        kind: UnitKind,
        resident: &[bool],
    ) -> Result<(), PlanError> {
        let primary = sources[&inputs[0].source]
            .level_at(inputs[0].ifd as usize)
            .unwrap();
        let (tw, th) = (primary.tile_width, primary.tile_height);
        let mut y = vis.y0;
        while y < vis.y1 {
            let y_end = y.saturating_add(band_h).min(vis.y1);
            let out_rect = Rect::new(
                vis.x0 - origin.0,
                y - origin.1,
                vis.x1 - origin.0,
                y_end - origin.1,
            );

            for (inp_idx, binding) in inputs.iter().enumerate() {
                if resident.get(inp_idx) == Some(&true) {
                    continue;
                }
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
                validate_scalar_type(binding.source, binding.ifd, ifd.sample_type)?;
                let Some((key, loc)) = resolve_tile_blocks(cog, *binding, tx, ty) else {
                    continue;
                };
                let band_offset = loc.band_offset;
                let dep = BlockDep {
                    input_idx: match kind {
                        UnitKind::Native {
                            output: NativeOutput::Band { slot, .. },
                            ..
                        } => slot,
                        _ => inp_idx as u8,
                    },
                    role: DepRole::Value,
                    block: key,
                    tile_x_off: vis.x0 - tx * tw,
                    row_start: y - ty * th,
                    row_end: y_end - ty * th,
                    band_offset,
                    block_origin_x: tx * tw,
                    block_origin_y: ty * th,
                };
                let whole_block = matches!(
                    kind,
                    UnitKind::Native {
                        output: NativeOutput::Display | NativeOutput::Band { .. },
                        ..
                    }
                );
                self.register_input(cog, *binding, dep, loc, whole_block)?;
            }

            self.finish_unit(out_rect, kind.clone(), format, arena_budget)?;
            y = y_end;
        }
        Ok(())
    }
}

impl Plan {
    /// Build a static bipartite plan with full CRS reprojection using `pure-proj` scanline `Warp`.
    ///
    /// - Resolves `IfdChoice::Auto` per input via CRS-agnostic Jacobian overview selection.
    /// - Uses a patch-size feasibility ladder (`patch_size -> 32 -> 16`) so zoomed-out or tight-arena
    ///   queries degrade gracefully instead of failing unnecessarily.
    /// - Stores only lightweight `src_rect` per unit (no viewport-sized `u`/`v` buffers in `Plan`).
    pub fn build_reprojected(
        sources: &BTreeMap<SourceId, SourceIndex>,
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
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        target: &ReprojTarget,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
        Self::build_reprojected_internal(sources, inputs, target, format, arena_budget, None)
    }

    fn build_reprojected_internal(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        target: &ReprojTarget,
        format: PixelFormat,
        arena_budget: usize,
        composite_rows: Option<u32>,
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
            let crs = rg_georef::crs_from_geo_keys(cog.geo_keys()).map_err(|err| {
                if cog.epsg().is_none() {
                    PlanError::MissingSourceCrs(inp.source)
                } else {
                    PlanError::Proj(err)
                }
            })?;
            let ifd_idx = match inp.ifd {
                IfdChoice::Fixed(i) => i,
                IfdChoice::Auto => select_cached_overview(&grids[&inp.source], &crs, target),
            };
            let ifd = cog
                .level(ifd_idx)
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
            // Budget fallback can change the chosen IFD between attempts.
            for (input, &idx) in inputs.iter().zip(&resolved_ifds) {
                let level = sources[&input.source]
                    .level(idx)
                    .ok_or(PlanError::InvalidIfd(input.source, idx))?;
                validate_scalar_type(input.source, idx, level.sample_type)?;
            }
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
                    composite_rows,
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
                if inp.ifd != IfdChoice::Auto {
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
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        grids: &BTreeMap<SourceId, SourceGrids>,
        src_crs_models: &[CrsModel],
        resolved_ifds: &[u16],
        target: &ReprojTarget,
        patch: u32,
        format: PixelFormat,
        arena_budget: usize,
        composite_rows: Option<u32>,
    ) -> Result<Self, PlanError> {
        let composite = composite_rows.is_some();
        let patch_height = composite_rows.unwrap_or(patch).min(patch).max(1);
        let halo = target.resample_halo;
        let mut meta = ReprojPlanMeta::new(
            target.dst_crs.clone(),
            target.dst_pixel_to_crs,
            src_crs_models.to_vec(),
            inputs
                .iter()
                .zip(resolved_ifds)
                .map(|(inp, &idx)| grids[&inp.source].require(inp.source, idx).cloned())
                .collect::<Result<_, _>>()?,
            resolved_ifds.to_vec(),
        );
        let mut plan = PlanBuilder {
            composite,
            ..Default::default()
        };

        let (mut warp_calls, mut proj_points) = (0, 0);
        let py_count = target.height.div_ceil(patch_height);
        let px_count = target.width.div_ceil(patch);

        for py in 0..py_count {
            for px in 0..px_count {
                let x0 = px * patch;
                let y0 = py * patch_height;
                let x1 = x0.saturating_add(patch).min(target.width);
                let y1 = y0.saturating_add(patch_height).min(target.height);
                let out_rect = Rect::new(x0, y0, x1, y1);
                let mut warps: Vec<UnitInputWarp> = Vec::with_capacity(inputs.len());
                // Owning-texel bounds per bit-identical coordinate class (origin is always 0).
                let mut class_bounds: Vec<Option<Rect>> = vec![None; inputs.len()];

                for (inp_idx, binding) in inputs.iter().enumerate() {
                    let ifd_idx = resolved_ifds[inp_idx];
                    let cog = &sources[&binding.source];
                    let ifd = cog.level(ifd_idx).unwrap();
                    let class = meta.uv_class(inp_idx);
                    let bounds = if let Some(bounds) = class_bounds[class] {
                        bounds
                    } else {
                        // Global pixel centers make the union over execution cells exact.
                        let bounds = meta.patch_bounds(inp_idx, out_rect);
                        warp_calls += 1;
                        proj_points += out_rect.area();
                        class_bounds[class] = Some(bounds);
                        bounds
                    };
                    let band_offset =
                        cog.band_offset(ifd_idx, binding.band)
                            .ok_or(PlanError::InvalidBand(
                                binding.source,
                                ifd_idx,
                                binding.band,
                            ))?;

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
                                let physical = ResolvedBinding {
                                    source: binding.source,
                                    band: binding.band,
                                    ifd: ifd_idx,
                                };
                                let Some((key, loc)) = resolve_tile_blocks(cog, physical, tx, ty)
                                else {
                                    continue;
                                };
                                let block_y0 = ty * th;
                                let row_start = src_rect.y0.saturating_sub(block_y0);
                                let row_end =
                                    (src_rect.y1.saturating_sub(block_y0)).min(loc.spec.height);

                                let dep = BlockDep {
                                    input_idx: inp_idx as u8,
                                    role: DepRole::Value,
                                    block: key,
                                    tile_x_off: 0,
                                    row_start,
                                    row_end,
                                    band_offset,
                                    block_origin_x: tx * tw,
                                    block_origin_y: block_y0,
                                };
                                plan.register_input(cog, physical, dep, loc, false)?;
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

                plan.finish_unit(out_rect, UnitKind::Warped(warps), format, arena_budget)?;
            }
        }

        meta.planning_warp_calls = warp_calls;
        meta.planning_proj_points = proj_points;
        Ok(plan.finish(
            Rect::new(0, 0, target.width, target.height),
            PlanKind::Reprojected(meta),
        ))
    }

    /// Offline Belady's MIN simulation over `π`: predicts exact peak decoded bytes and refetches
    /// before issuing a single network request.
    pub fn simulate_min(&self, budget_bytes: usize) -> Result<MinSimReport, PlanError> {
        if matches!(self.kind, PlanKind::Composite { .. }) {
            return self.simulate_composite(budget_bytes);
        }
        let overflow = || PlanError::BudgetInfeasible {
            needed: usize::MAX,
            budget: budget_bytes,
        };
        // Size and next use of each block held. A use between now and then would update it.
        let mut resident: BTreeMap<BlockKey, (usize, usize)> = BTreeMap::new();
        let mut resident_bytes = 0usize;
        let mut peak_decoded_bytes = 0usize;
        let mut fetches = 0usize;
        let mut fetched_once: BTreeSet<BlockKey> = BTreeSet::new();

        for unit in &self.units {
            #[cfg(feature = "stencils")]
            let (unit_scratch, unit_budget) = {
                let scratch = unit.stencil_scratch_bytes();
                if scratch > budget_bytes {
                    return Err(PlanError::BudgetInfeasible {
                        needed: scratch,
                        budget: budget_bytes,
                    });
                }
                (scratch, budget_bytes - scratch)
            };
            #[cfg(not(feature = "stencils"))]
            let unit_budget = budget_bytes;

            let needed = unit.block_keys();
            for &key in &needed {
                let next_use = self.next_use_after(key, unit.order_idx);
                if let Some(held) = resident.get_mut(&key) {
                    held.1 = next_use;
                    continue;
                }
                let size = self.blocks[&key]
                    .spec
                    .total_decoded_bytes()
                    .map_err(|_| overflow())?;
                while size > unit_budget.saturating_sub(resident_bytes) {
                    let victim = resident
                        .iter()
                        .filter(|(k, _)| !needed.contains(k))
                        .max_by_key(|(_, (_, next_use))| *next_use)
                        .map(|(k, _)| *k);
                    let Some(v) = victim else {
                        break;
                    };
                    if let Some((sz, _)) = resident.remove(&v) {
                        resident_bytes -= sz;
                    }
                }
                #[cfg(feature = "stencils")]
                if unit.is_stencil()
                    && resident_bytes
                        .checked_add(size)
                        .is_none_or(|t| t > unit_budget)
                {
                    return Err(PlanError::BudgetInfeasible {
                        needed: resident_bytes
                            .saturating_add(size)
                            .saturating_add(unit_scratch),
                        budget: budget_bytes,
                    });
                }
                resident.insert(key, (size, next_use));
                resident_bytes = resident_bytes.checked_add(size).ok_or_else(overflow)?;
                peak_decoded_bytes = peak_decoded_bytes.max(resident_bytes);
                if !fetched_once.insert(key) {
                    fetches += 1;
                }
            }
            #[cfg(feature = "stencils")]
            if unit.is_stencil() {
                while resident_bytes > unit_budget {
                    let victim = resident
                        .iter()
                        .filter(|(k, _)| !needed.contains(k))
                        .max_by_key(|(_, (_, next_use))| *next_use)
                        .map(|(k, _)| *k);
                    let Some(v) = victim else {
                        return Err(PlanError::BudgetInfeasible {
                            needed: resident_bytes.saturating_add(unit_scratch),
                            budget: budget_bytes,
                        });
                    };
                    if let Some((sz, _)) = resident.remove(&v) {
                        resident_bytes -= sz;
                    }
                }
            }
            for &key in &needed {
                if let Some(&(sz, usize::MAX)) = resident.get(&key) {
                    resident.remove(&key);
                    resident_bytes -= sz;
                }
            }
        }

        let total_compressed_bytes = self.blocks.values().map(|b| b.compressed_len as u64).sum();

        Ok(MinSimReport {
            loop_order: self.order,
            peak_accumulator_bytes: 0,
            pruned: PruneReport::default(),
            unique_blocks: self.blocks.len(),
            total_compressed_bytes,
            peak_decoded_bytes,
            predicted_refetches: fetches,
        })
    }

    /// Next `order_idx > after` that uses `key`, or `usize::MAX` if no future use exists.
    pub fn next_use_after(&self, key: BlockKey, after: usize) -> usize {
        #[cfg(test)]
        min_sim_tests::LOOKUPS.with(|n| n.set(n.get() + 1));
        let Some(pb) = self.blocks.get(&key) else {
            return usize::MAX;
        };
        let pos = pb.use_positions.partition_point(|&idx| idx <= after);
        pb.use_positions.get(pos).copied().unwrap_or(usize::MAX)
    }
}

#[cfg(test)]
mod min_sim_tests {
    use super::*;
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use std::cell::Cell;

    thread_local!(pub(super) static LOOKUPS: Cell<usize> = const { Cell::new(0) });

    #[test]
    fn a_full_arena_does_not_look_up_every_held_block_again() {
        // One-row strips, shown first and reduced afterwards.
        let rows = 1_000;
        let ifd = IfdMetaBuilder::new(64, rows)
            .tile_size(64, 1)
            .bbox([0., 0., 64., 1_000.])
            .offsets_and_counts(vec![4096; rows as usize], vec![64; rows as usize])
            .build();
        let cog = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
        let sources = BTreeMap::from([(SourceId(1), cog.into())]);
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        let mut planner = NativeRowPlanner::new(&sources, 64, PixelFormat::R32ui, 1 << 30);
        for mode in [NativeTileMode::Display, NativeTileMode::HistogramOnly] {
            for ty in 0..rows {
                let tile = NativeTileSpec {
                    tile_id: ty,
                    primary_ifd: 0,
                    tx: 0,
                    ty,
                    valid_rect: Rect::new(0, ty, 64, ty + 1),
                };
                planner.push(&inputs, tile, mode).unwrap();
            }
        }
        let plan = planner.finish();
        assert_eq!(plan.units.len(), 2 * rows as usize);
        let size = plan
            .blocks
            .values()
            .next()
            .unwrap()
            .spec
            .total_decoded_bytes()
            .unwrap();
        LOOKUPS.with(|n| n.set(0));
        let sim = plan.simulate_min(100 * size).unwrap();
        // A hundred strips stay for their second use, and the others are read twice.
        assert_eq!(sim.peak_decoded_bytes, 100 * size);
        assert_eq!(sim.predicted_refetches, rows as usize - 100);
        let lookups = LOOKUPS.with(Cell::get);
        assert!(lookups <= 2 * plan.units.len(), "{lookups}");
    }
}
