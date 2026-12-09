//! Native-level resolution: which IFD of each input matches the primary pixel-edge grid.
use crate::{IfdChoice, InputBinding, PlanError, ResolvedBinding, SourceGrids, source_grids};
use cogzilla_codec::Compression;
use cogzilla_proj::CrsModel;
use cogzilla_tiff::IfdMeta;
use rg_core::{Rect, SourceId, TileCoord};
use rg_format::SourceIndex;
use std::collections::BTreeMap;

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

pub fn equivalent_crs(primary: &SourceIndex, other: &SourceIndex) -> bool {
    let (primary, other) = (primary.tiff(), other.tiff());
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
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    primary_ifd: u16,
) -> Result<NativeLevel, PlanError> {
    resolve_cached_grid(&source_grids(sources, inputs)?, inputs, primary_ifd)
}

pub fn resolve_cached_grid(
    grids: &BTreeMap<SourceId, SourceGrids>,
    inputs: &[InputBinding],
    primary_ifd: u16,
) -> Result<NativeLevel, PlanError> {
    let first = inputs.first().ok_or(PlanError::NoInputs)?;
    let primary = grids[&first.source].source;
    let grid = grids[&first.source].require(first.source, primary_ifd)?;
    let mut bindings = Vec::with_capacity(inputs.len());
    let mut row_streaming = true;
    for (slot, input) in inputs.iter().enumerate() {
        let source = grids[&input.source].source;
        let cog = source.tiff();
        let mismatch = |reason| PlanError::GridMismatch {
            source_id: input.source,
            primary_ifd,
            reason,
        };
        if !equivalent_crs(primary, source) || !cog.has_geo_transform() {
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
