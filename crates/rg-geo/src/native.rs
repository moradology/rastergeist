use super::*;
use cogzilla_codec::Compression;

pub(crate) fn equivalent_crs(primary: &CogIndex, other: &CogIndex) -> bool {
    // Projection models may approximate two distinct datums by the same formula.
    // Preserve EPSG identity when both files supply it (3785 is the legacy Web Mercator code).
    let canonical = |code| if code == 3785 { 3857 } else { code };
    if let (Some(a), Some(b)) = (primary.epsg(), other.epsg()) {
        if canonical(a) != canonical(b) {
            return false;
        }
    }
    let a = &primary.geo_keys;
    let b = &other.geo_keys;
    if a.vertical_type != b.vertical_type
        || matches!((a.geodetic_datum, b.geodetic_datum),
        (Some(x), Some(y)) if x != y)
    {
        return false;
    }
    matches!((CrsModel::from_geo_keys(a), CrsModel::from_geo_keys(b)), (Ok(x), Ok(y)) if x == y)
}

/// Resolve an explicit primary image level to actual compatible IFDs in input-slot order.
pub fn resolve_common_grid(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    primary_ifd: u16,
) -> Result<NativeLevel, PlanError> {
    resolve_cached_grid(&source_grids(sources, inputs)?, inputs, primary_ifd)
}

pub(crate) fn resolve_cached_grid(
    grids: &BTreeMap<SourceId, SourceGrids>,
    inputs: &[InputBinding],
    primary_ifd: u16,
) -> Result<NativeLevel, PlanError> {
    let first = inputs.first().ok_or(PlanError::NoInputs)?;
    let primary = grids[&first.source].cog;
    let grid = grids[&first.source].require(first.source, primary_ifd)?;
    let mut bindings = Vec::with_capacity(inputs.len());
    let mut row_streaming = true;
    for (slot, input) in inputs.iter().enumerate() {
        let cog = grids[&input.source].cog;
        let mismatch = |reason| PlanError::GridMismatch {
            source_id: input.source,
            primary_ifd,
            reason,
        };
        if !equivalent_crs(primary, cog) || !cog.has_geo_transform() {
            return Err(mismatch("missing or incompatible affine CRS"));
        }

        let (idx, ifd) = cog
            .ifds
            .iter()
            .enumerate()
            .find(|(idx, ifd)| {
                (slot != 0 || *idx == primary_ifd as usize)
                    && match input.ifd_choice {
                        IfdChoice::Fixed(i) => *idx == i as usize,
                        IfdChoice::Auto => true,
                    }
                    && input.band < ifd.samples_per_pixel
                    && grids[&input.source]
                        .get(*idx as u16)
                        .is_ok_and(|candidate| grid.same_pixel_edge_grid(candidate))
            })
            .ok_or_else(|| {
                mismatch("no matching IFD with requested band, dimensions, affine and tile shape")
            })?;
        bindings.push(InputBinding {
            plane: input.plane,
            ..InputBinding::fixed(input.source, idx as u16, input.band)
        });
        row_streaming &= matches!(
            ifd.compression,
            Compression::None | Compression::Deflate | Compression::Lzw | Compression::Zstd
        );
    }
    Ok(NativeLevel {
        bindings,
        row_streaming,
    })
}

/// Validate that multi-source aligned row inputs share a CRS and pixel-edge affine grid.
pub fn validate_aligned_geo_grids(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
) -> Result<(), PlanError> {
    if inputs.len() <= 1 {
        return Ok(());
    }
    let primary = &inputs[0];
    let primary_cog = sources
        .get(&primary.source)
        .ok_or(PlanError::MissingSource(primary.source))?;
    let grids = source_grids(sources, inputs)?;
    let primary_grid = grids[&primary.source].require(primary.source, primary.ifd)?;
    for binding in &inputs[1..] {
        let cog = grids[&binding.source].cog;
        let grid = grids[&binding.source].require(binding.source, binding.ifd)?;
        let same_crs =
            (cog.geo_keys == primary_cog.geo_keys) || equivalent_crs(primary_cog, cog);
        if !same_crs || !primary_grid.same_pixel_edge_grid(grid) {
            return Err(PlanError::GridMismatch {
                source_id: binding.source,
                primary_ifd: primary.ifd,
                reason: "row input does not share the primary pixel-edge grid",
            });
        }
    }
    Ok(())
}

/// Build a geo-validated aligned row plan over `window`.
pub fn build_aligned(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    window: Rect,
    streaming_band_rows: u32,
    arena_budget: usize,
) -> Result<Plan, PlanError> {
    validate_aligned_geo_grids(sources, inputs)?;
    Plan::build_pixel_aligned(sources, inputs, window, streaming_band_rows, arena_budget)
}

/// Build one graph across all requested geo-registered native tiles and levels.
pub fn build_native_rows(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    tiles: &[NativeTileSpec],
    have: &[(u16, u32, u32)],
    band_rows: u32,
    format: PixelFormat,
    arena_budget: usize,
) -> Result<Plan, PlanError> {
    let resident: BTreeSet<_> = have.iter().copied().collect();
    build_selected_native_rows(
        sources,
        inputs,
        tiles,
        band_rows,
        format,
        arena_budget,
        |t| {
            if resident.contains(&(t.primary_ifd, t.tx, t.ty)) {
                NativeTileMode::Skip
            } else {
                NativeTileMode::Display
            }
        },
    )
}

pub fn build_selected_native_rows(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    tiles: &[NativeTileSpec],
    band_rows: u32,
    format: PixelFormat,
    arena_budget: usize,
    select: impl Fn(&NativeTileSpec) -> NativeTileMode,
) -> Result<Plan, PlanError> {
    let mut grids = None;
    Plan::build_native_rows_with_resolver(
        sources,
        inputs,
        tiles,
        band_rows,
        format,
        arena_budget,
        select,
        |primary_ifd| {
            let cache = match &mut grids {
                Some(cache) => cache,
                None => grids.insert(source_grids(sources, inputs)?),
            };
            resolve_cached_grid(cache, inputs, primary_ifd)
        },
    )
}
