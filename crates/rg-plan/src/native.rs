use super::*;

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
    #[doc(hidden)]
    pub fn append_native_tile(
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

    /// Build one graph across all requested tiles and levels using a caller-supplied
    /// level resolver (geo CRS-checked in `rg-geo`, or pixel-grid in flat/bio planners).
    pub fn build_native_rows_with_resolver(
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        tiles: &[NativeTileSpec],
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
        select: impl Fn(&NativeTileSpec) -> NativeTileMode,
        mut resolve_level: impl FnMut(u16) -> Result<NativeLevel, PlanError>,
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
                    e.insert(resolve_level(tile.primary_ifd)?)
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
