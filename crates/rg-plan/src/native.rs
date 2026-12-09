use super::*;
use cogzilla_codec::Compression;
use cogzilla_tiff::IfdMeta;
use std::collections::btree_map::Entry;

/// Pixel-edge coordinates in the primary IFD. The rectangle excludes TIFF padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeTileSpec {
    pub tile_id: u32,
    pub primary_ifd: u16,
    pub tx: u32,
    pub ty: u32,
    pub valid_rect: Rect,
}

impl NativeTileSpec {
    /// Pixel extent of tile `(tx, ty)` in `ifd`, clipped to the image.
    pub fn physical(ifd: &IfdMeta, tx: u32, ty: u32) -> Rect {
        let (tw, th) = (ifd.tile_width.max(1), ifd.tile_height.max(1));
        let (x, y) = (tx.saturating_mul(tw), ty.saturating_mul(th));
        Rect::new(
            x,
            y,
            x.saturating_add(tw).min(ifd.width),
            y.saturating_add(th).min(ifd.height),
        )
    }

    /// Identity of the tile's texture, independent of the query's `tile_id`.
    pub fn coord(&self) -> TileCoord {
        TileCoord {
            ifd: self.primary_ifd,
            tx: self.tx,
            ty: self.ty,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NativeLevel {
    pub bindings: Vec<ResolvedBinding>,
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
                    && match input.ifd {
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
        bindings.push(ResolvedBinding {
            source: input.source,
            band: input.band,
            ifd: idx as u16,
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

/// Work required for a tile in the native manifest.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NativeTileMode {
    Skip,
    Display,
    HistogramOnly,
}

impl NativeTileMode {
    /// Unit kind for a scheduled tile; callers drop `Skip` tiles first.
    pub(super) fn unit_kind(self, tile: NativeTileSpec) -> UnitKind {
        let output = if self == Self::Display {
            NativeOutput::Display
        } else {
            NativeOutput::HistogramOnly
        };
        UnitKind::Native { tile, output }
    }
}

/// Appends native tiles to one row-streaming plan in call order. Output
/// rectangles are tile-local. Grids and resolved levels are built on first use
/// and shared by every later tile.
pub struct NativeRowPlanner<'a> {
    sources: &'a BTreeMap<SourceId, CogIndex>,
    band_rows: u32,
    format: PixelFormat,
    arena_budget: usize,
    grids: BTreeMap<SourceId, SourceGrids<'a>>,
    levels: BTreeMap<(&'a [InputBinding], u16), NativeLevel>,
    plan: PlanBuilder,
}

impl<'a> NativeRowPlanner<'a> {
    pub fn new(
        sources: &'a BTreeMap<SourceId, CogIndex>,
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Self {
        Self {
            sources,
            band_rows: band_rows.max(1),
            format,
            arena_budget,
            grids: BTreeMap::new(),
            levels: BTreeMap::new(),
            plan: PlanBuilder::default(),
        }
    }

    /// Append the row units of `tile` evaluated over `inputs`. `Skip` adds nothing.
    pub fn push(
        &mut self,
        inputs: &'a [InputBinding],
        tile: NativeTileSpec,
        mode: NativeTileMode,
    ) -> Result<(), PlanError> {
        if mode == NativeTileMode::Skip {
            return Ok(());
        }
        let level = match self.levels.entry((inputs, tile.primary_ifd)) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                for input in inputs {
                    if let Entry::Vacant(g) = self.grids.entry(input.source) {
                        let cog = self
                            .sources
                            .get(&input.source)
                            .ok_or(PlanError::MissingSource(input.source))?;
                        g.insert(SourceGrids::new(cog));
                    }
                }
                e.insert(resolve_cached_grid(&self.grids, inputs, tile.primary_ifd)?)
            }
        };
        // Slot 0 of a resolved level is the primary at `tile.primary_ifd`.
        let primary = level.bindings[0];
        let ifd = &self.sources[&primary.source].ifds[usize::from(primary.ifd)];
        if tile.tx >= ifd.tiles_across || tile.ty >= ifd.tiles_down {
            return Err(PlanError::InvalidNativeTile("coordinates outside IFD"));
        }
        let rect = NativeTileSpec::physical(ifd, tile.tx, tile.ty);
        if tile.valid_rect != rect || rect.is_empty() {
            return Err(PlanError::InvalidNativeTile(
                "valid_rect differs from physical tile extent",
            ));
        }
        self.plan.append_tile_rows(
            self.sources,
            &level.bindings,
            tile.tx,
            tile.ty,
            rect,
            (rect.x0, rect.y0),
            self.band_rows,
            self.format,
            self.arena_budget,
            mode.unit_kind(tile),
        )
    }

    /// Units appended so far.
    pub fn unit_count(&self) -> usize {
        self.plan.units.len()
    }

    pub fn finish(self) -> Plan {
        self.plan.finish(Rect::new(0, 0, 0, 0), PlanKind::Native)
    }
}

impl Plan {
    /// Build one graph across all requested tiles and levels. Output rectangles are tile-local.
    pub fn build_native_rows(
        sources: &BTreeMap<SourceId, CogIndex>,
        inputs: &[InputBinding],
        tiles: &[NativeTileSpec],
        have: &[TileCoord],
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
                if resident.contains(&t.coord()) {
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
        if inputs.is_empty() {
            return Err(PlanError::NoInputs);
        }
        let mut planner = NativeRowPlanner::new(sources, band_rows, format, arena_budget);
        let mut ids = BTreeSet::new();
        let mut keys = BTreeSet::new();
        for &tile in tiles {
            if !ids.insert(tile.tile_id) || !keys.insert(tile.coord()) {
                return Err(PlanError::InvalidNativeTile(
                    "duplicate tile ID or coordinates",
                ));
            }
            planner.push(inputs, tile, select(&tile))?;
        }
        Ok(planner.finish())
    }
}
