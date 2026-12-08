use super::*;
use cogzilla_codec::Compression;
use cogzilla_tiff::IfdMeta;

/// Pixel-edge coordinates in the primary IFD. The rectangle excludes TIFF padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeTileSpec {
    pub tile_id: u32,
    pub primary_ifd: u16,
    pub tx: u32,
    pub ty: u32,
    pub valid_rect: Rect,
}

#[derive(Clone, Debug)]
pub struct NativeLevel {
    pub bindings: Vec<InputBinding>,
    pub row_streaming: bool,
}

fn equivalent_crs(primary: &CogIndex, other: &CogIndex) -> bool {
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

fn same_affine_grid(primary: &IfdMeta, other: &IfdMeta) -> bool {
    if (
        primary.width,
        primary.height,
        primary.tile_width,
        primary.tile_height,
    ) != (
        other.width,
        other.height,
        other.tile_width,
        other.tile_height,
    ) || (primary.is_stripped != other.is_stripped
        && primary.height % primary.tile_height.max(1) != 0)
        || primary.gcp_poly.is_some()
        || other.gcp_poly.is_some()
    {
        return false;
    }
    // Both TIFF mappings already include the PixelIsPoint half-cell normalization.
    let Some(inverse) = primary.pixel_to_crs.invert() else {
        return false;
    };
    // Subtract origins before applying the inverse linear part. Transforming a large
    // world coordinate back to pixels can lose more than the entire tolerance.
    let a = primary.pixel_to_crs;
    let b = other.pixel_to_crs;
    [0.0, primary.width as f64].into_iter().all(|x| {
        [0.0, primary.height as f64].into_iter().all(|y| {
            let dx = (b.c - a.c) + (b.a - a.a) * x + (b.b - a.b) * y;
            let dy = (b.f - a.f) + (b.d - a.d) * x + (b.e - a.e) * y;
            (inverse.a * dx + inverse.b * dy).hypot(inverse.d * dx + inverse.e * dy) <= 1e-6
        })
    })
}

/// Resolve an explicit primary image level to actual compatible IFDs in input-slot order.
pub fn resolve_common_grid(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    primary_ifd: u16,
) -> Result<NativeLevel, PlanError> {
    let first = inputs.first().ok_or(PlanError::NoInputs)?;
    let primary = sources
        .get(&first.source)
        .ok_or(PlanError::MissingSource(first.source))?;
    let grid = primary
        .ifds
        .get(primary_ifd as usize)
        .ok_or(PlanError::InvalidIfd(first.source, primary_ifd))?;
    let mut bindings = Vec::with_capacity(inputs.len());
    let mut row_streaming = true;
    for (slot, input) in inputs.iter().enumerate() {
        let cog = sources
            .get(&input.source)
            .ok_or(PlanError::MissingSource(input.source))?;
        let mismatch = |reason| PlanError::GridMismatch {
            source_id: input.source,
            primary_ifd,
            reason,
        };
        if !equivalent_crs(primary, cog) || !cog.has_geo_transform() {
            return Err(mismatch("missing or incompatible affine CRS"));
        }
        let registration = cog.geo_keys.raster_type.unwrap_or(1);
        if !matches!(registration, 1 | 2)
            || registration != primary.geo_keys.raster_type.unwrap_or(1)
        {
            return Err(mismatch("pixel registration differs"));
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
                    && same_affine_grid(grid, ifd)
            })
            .ok_or_else(|| {
                mismatch("no matching IFD with requested band, dimensions, affine and tile shape")
            })?;
        bindings.push(InputBinding::fixed(input.source, idx as u16, input.band));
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

/// Work required for a tile in the native manifest.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NativeTileMode {
    Skip,
    Display,
    HistogramOnly,
}

impl Plan {
    /// Build one graph across all requested tiles and levels. Output rectangles are tile-local.
    pub fn build_native_rows(
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        tiles: &[NativeTileSpec],
        have: &[(u16, u32, u32)],
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
        let resident: BTreeSet<_> = have.iter().copied().collect();
        Self::build_selected_native_rows(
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
    ) -> Result<Self, PlanError> {
        let primary = inputs.first().ok_or(PlanError::NoInputs)?;
        let mut plan = Self::row_plan(Rect::new(0, 0, 0, 0));
        let mut levels = BTreeMap::new();
        let mut ids = BTreeSet::new();
        let mut keys = BTreeSet::new();
        for &tile in tiles {
            let key = (tile.primary_ifd, tile.tx, tile.ty);
            if !ids.insert(tile.tile_id) || !keys.insert(key) {
                return Err(PlanError::InvalidNativeTile(
                    "duplicate tile ID or coordinates",
                ));
            }
            let mode = select(&tile);
            if mode == NativeTileMode::Skip {
                continue;
            }
            let level = match levels.entry(tile.primary_ifd) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(resolve_common_grid(sources, inputs, tile.primary_ifd)?)
                }
            };
            let ifd = &sources[&primary.source].ifds[tile.primary_ifd as usize];
            if tile.tx >= ifd.tiles_across || tile.ty >= ifd.tiles_down {
                return Err(PlanError::InvalidNativeTile("coordinates outside IFD"));
            }
            let x = tile.tx * ifd.tile_width;
            let y = tile.ty * ifd.tile_height;
            let rect = Rect::new(
                x,
                y,
                x.saturating_add(ifd.tile_width).min(ifd.width),
                y.saturating_add(ifd.tile_height).min(ifd.height),
            );
            if tile.valid_rect != rect || rect.is_empty() {
                return Err(PlanError::InvalidNativeTile(
                    "valid_rect differs from physical tile extent",
                ));
            }
            plan.append_tile_rows(
                sources,
                &level.bindings,
                tile.tx,
                tile.ty,
                rect,
                (x, y),
                band_rows.max(1),
                (mode == NativeTileMode::Display).then_some(format),
                arena_budget,
                Some(tile),
            )?;
        }
        Ok(plan)
    }
}
