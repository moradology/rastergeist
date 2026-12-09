//! Static bipartite query planner (`source blocks <-> output units`), exact liveness
//! analysis, streaming range coalescing, container-agnostic GPU view types, and offline
//! Belady's MIN memory/refetch simulator.

use std::collections::{BTreeMap, BTreeSet};

use cogzilla_codec::PlanarConfig;
use cogzilla_tiff::{CogIndex, TileLocation};
use rg_core::{BlockKey, ObjectId, PixelFormat, Rect, SourceId, UnitId};
use rg_format::{BlockSpec, tile_block_index};
use thiserror::Error;

mod coalescing;
pub use coalescing::{NetworkCost, Transport, optimize_block_ranges};

mod native;
pub use native::{NativeLevel, NativeTileMode, NativeTileSpec};

mod view;
pub use view::{
    DEFAULT_GPU_BYTES, MOSAIC_MAGIC, MOSAIC_VERSION, MeshLevel, MeshVertex, NativeView, Point,
    TileMesh,
};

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
    Proj(String),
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

/// Binding of one expression input slot (`0, 1, ...`) to a `(source, ifd, band, plane)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct InputBinding {
    pub source: SourceId,
    pub ifd: u16,
    pub ifd_choice: IfdChoice,
    /// 0-based band index within the source IFD.
    pub band: u16,
    /// 0-based non-spatial `(T, C, Z)` plane index (`0` for single-plane COGs).
    pub plane: u32,
}

impl InputBinding {
    pub const fn fixed(source: SourceId, ifd: u16, band: u16) -> Self {
        Self {
            source,
            ifd,
            ifd_choice: IfdChoice::Fixed(ifd),
            band,
            plane: 0,
        }
    }

    pub const fn auto(source: SourceId, band: u16) -> Self {
        Self {
            source,
            ifd: 0,
            ifd_choice: IfdChoice::Auto,
            band,
            plane: 0,
        }
    }
}

/// Dependency of an output unit on a specific row range `[row_start, row_end)` inside a
/// 2D slice (`slice`) of a physical source block/chunk.
#[derive(Debug, Clone, Copy)]
pub struct BlockDep {
    pub input_idx: u8,
    pub block: BlockKey,
    /// 0-based 2D slice index within a 3D chunk (`0` for 2D TIFF tiles).
    pub slice: u32,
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
    /// Fetchable HTTP object containing this byte range (`ObjectId(source.0)` for single-file TIFFs).
    pub object: ObjectId,
    pub offset: u64,
    pub len: u32,
}

/// A merged contiguous HTTP byte range `[start, end)` covering 1 or more nearby blocks
/// from the same HTTP object. Gap bytes between blocks are streamed through and discarded in O(1).
#[derive(Debug, Clone)]
pub struct CoalescedRange {
    pub source: SourceId,
    pub object: ObjectId,
    pub start: u64,
    pub end: u64,
    pub blocks: Vec<CoalescedBlock>,
}

/// Coalesce nearby byte ranges per HTTP object (mirrored from `cogzilla-io::coalesce_ranges`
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
    reqs.sort_unstable_by_key(|r| {
        (
            r.key.source,
            r.object,
            r.offset,
            std::cmp::Reverse(r.len),
            r.key,
        )
    });

    let mut spans: Vec<CoalescedRange> = Vec::with_capacity(reqs.len());
    let mut gap_bytes: u64 = 0;
    for r in reqs {
        let r_end = r.offset.saturating_add(r.len as u64);
        if let Some(last) = spans.last_mut() {
            if last.source == r.key.source && last.object == r.object {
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
            object: r.object,
            start: r.offset,
            end: r_end,
            blocks: vec![r],
        });
    }
    spans
}

/// Static bipartite execution plan (`blocks <-> units`) with exact liveness.
#[derive(Debug, Clone)]
pub struct Plan {
    pub window: Rect,
    pub units: Vec<PlannedUnit>,
    pub blocks: BTreeMap<BlockKey, PlannedBlock>,
    /// Reverse index: `block -> list of UnitIds waiting on it`.
    pub block_to_units: BTreeMap<BlockKey, Vec<UnitId>>,
}

/// Compute footprints before narrowing to wasm32 pointer-sized arithmetic.
#[doc(hidden)]
pub fn decoded_bytes(spec: BlockSpec) -> u128 {
    u128::from(spec.width)
        * u128::from(spec.height)
        * u128::from(spec.depth.max(1))
        * u128::from(spec.samples_per_pixel)
        * spec.bytes_per_sample() as u128
}

#[doc(hidden)]
pub fn check_footprint(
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
    /// Build a static bipartite plan for pixel-aligned inputs over `window`.
    ///
    /// **Precondition:** this neutral planner checks only pixel dimensions and tile shape,
    /// not CRS or geotransform alignment. Geo callers must use `rg_geo::build_aligned`
    /// or call `rg_geo::validate_aligned_geo_grids` first.
    pub fn build_pixel_aligned(
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        window: Rect,
        streaming_band_rows: u32,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
        Self::build_pixel_aligned_with_format(
            sources,
            inputs,
            window,
            streaming_band_rows,
            PixelFormat::Rgba8,
            arena_budget,
        )
    }

    pub fn build_pixel_aligned_with_format(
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
            if binding.plane != 0 {
                return Err(PlanError::InvalidNativeTile(
                    "non-zero plane on single-plane COG",
                ));
            }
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
            for binding in &inputs[1..] {
                let ifd = &sources[&binding.source].ifds[usize::from(binding.ifd)];
                if ifd.width != primary_ifd.width
                    || ifd.height != primary_ifd.height
                    || ifd.tile_width != primary_ifd.tile_width
                    || ifd.tile_height != primary_ifd.tile_height
                {
                    return Err(PlanError::GridMismatch {
                        source_id: binding.source,
                        primary_ifd: primary.ifd,
                        reason: "row input does not share the primary pixel grid",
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

    #[doc(hidden)]
    pub fn row_plan(window: Rect) -> Self {
        Self {
            window,
            units: Vec::new(),
            blocks: BTreeMap::new(),
            block_to_units: BTreeMap::new(),
        }
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn append_tile_rows(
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
        // Every planner (pixel-aligned, native rows, rg-geo mosaic) funnels through
        // here, so this is where single-plane COG bindings are enforced.
        if inputs.iter().any(|b| b.plane != 0) {
            return Err(PlanError::InvalidNativeTile(
                "non-zero plane on single-plane COG",
            ));
        }
        let primary = &sources[&inputs[0].source].ifds[inputs[0].ifd as usize];
        let (tw, th) = (primary.tile_width, primary.tile_height);
        let band_h = band_h.max(1);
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

                let key = BlockKey::tiff(binding.source, binding.ifd, block_idx);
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
                    slice: 0,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_groups_by_object_id_not_source_id() {
        let s = SourceId(1);
        let reqs = vec![
            CoalescedBlock {
                key: BlockKey {
                    source: s,
                    level: 0,
                    chunk: 0,
                },
                object: ObjectId(100),
                offset: 0,
                len: 100,
            },
            CoalescedBlock {
                key: BlockKey {
                    source: s,
                    level: 0,
                    chunk: 1,
                },
                object: ObjectId(100),
                offset: 120,
                len: 100,
            },
            // Same SourceId, adjacent byte offsets, but different ObjectId (e.g. second Zarr v3 shard):
            // must NOT coalesce with ObjectId(100).
            CoalescedBlock {
                key: BlockKey {
                    source: s,
                    level: 0,
                    chunk: 2,
                },
                object: ObjectId(101),
                offset: 220,
                len: 100,
            },
        ];
        let spans = coalesce_block_ranges(reqs, 64, 4096);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].object, ObjectId(100));
        assert_eq!(spans[0].blocks.len(), 2);
        assert_eq!((spans[0].start, spans[0].end), (0, 220));
        assert_eq!(spans[1].object, ObjectId(101));
        assert_eq!(spans[1].blocks.len(), 1);
        assert_eq!((spans[1].start, spans[1].end), (220, 320));
    }
}
