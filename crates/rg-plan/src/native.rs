use super::*;
use cogzilla_codec::Compression;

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

pub(super) fn equivalent_crs(primary: &CogIndex, other: &CogIndex) -> bool {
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

pub(super) fn resolve_cached_grid(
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeTileMode {
    Skip,
    Display,
    HistogramOnly,
    /// A replacement camera already owns the initial display rows of this tile.
    Resume {
        rows: u32,
        histogram_prefix: bool,
    },
}

impl Plan {
    pub(super) fn append_native_tile(
        &mut self,
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        tile: NativeTileSpec,
        band_rows: u32,
        mode: NativeTileMode,
        format: PixelFormat,
        arena: usize,
    ) -> Result<(), PlanError> {
        let rect = tile.valid_rect;
        let mut append = |y0, y1, output| {
            self.append_tile_rows(
                sources,
                inputs,
                tile.tx,
                tile.ty,
                Rect::new(rect.x0, y0, rect.x1, y1),
                (rect.x0, rect.y0),
                band_rows.max(1),
                output,
                arena,
                Some(tile),
            )
        };
        match mode {
            NativeTileMode::Skip => Ok(()),
            NativeTileMode::Display => append(rect.y0, rect.y1, Some(format)),
            NativeTileMode::HistogramOnly => append(rect.y0, rect.y1, None),
            NativeTileMode::Resume {
                rows,
                histogram_prefix,
            } => {
                // Rows at the end may have arrived before compressed padding was
                // validated. Always keep a physical dependency for incomplete tiles.
                let height = rect.height();
                if rows == 0 || height <= 1 {
                    return append(rect.y0, rect.y1, Some(format));
                }
                let split = rect.y0 + rows.min(height - 1);
                if histogram_prefix {
                    append(rect.y0, split, None)?;
                }
                append(split, rect.y1, Some(format))
            }
        }
    }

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
        let mut grids = None;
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
                    let cache = match &mut grids {
                        Some(cache) => cache,
                        None => grids.insert(source_grids(sources, inputs)?),
                    };
                    e.insert(resolve_cached_grid(cache, inputs, tile.primary_ifd)?)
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
            plan.append_native_tile(
                sources,
                &level.bindings,
                tile,
                band_rows,
                mode,
                format,
                arena_budget,
            )?;
        }
        Ok(plan)
    }
}
