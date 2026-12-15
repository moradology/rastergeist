//! Registration and physical block address of one pixel.
use crate::{InputBinding, source_point_to_pixel};
use pure_proj::CrsModel;
use rg_core::BlockKey;
use rg_format::{BlockAddress, SourceIndex};

#[derive(Clone, Copy, Debug)]
pub struct PointRead {
    pub key: BlockKey,
    pub row: u32,
    pub col: u32,
    pub band_offset: u16,
    pub address: BlockAddress,
}

#[derive(Clone, Copy, Debug)]
pub struct PointBlock {
    pub ifd: u16,
    pub px: u32,
    pub py: u32,
    /// None for a covered pixel in a sparse tile.
    pub block: Option<PointRead>,
}

/// Locate a source-CRS point on the canonical pixel-edge grid used by render planning.
pub fn point_block(
    cog: &SourceIndex,
    crs: &CrsModel,
    binding: &InputBinding,
    ifd: u16,
    sx: f64,
    sy: f64,
) -> Option<PointBlock> {
    let dir = cog.level(ifd)?;
    let (u, v) = source_point_to_pixel(cog, ifd, crs, sx, sy)?;
    if !(u >= 0.0 && v >= 0.0 && u < f64::from(dir.width) && v < f64::from(dir.height)) {
        return None;
    }
    let (px, py) = (u as u32, v as u32);
    let (tw, th) = (dir.tile_width.max(1), dir.tile_height.max(1));
    let loc = cog.locate(ifd, px / tw, py / th, binding.band)?;
    let block = (!matches!(loc.address, BlockAddress::Sparse)).then_some(PointRead {
        key: BlockKey {
            source: binding.source,
            ifd,
            block_idx: loc.block_idx,
        },
        row: py % th,
        col: px % tw,
        band_offset: loc.band_offset,
        address: loc.address,
    });
    Some(PointBlock { ifd, px, py, block })
}

/// Locate an already-resolved fractional pixel-edge coordinate `(u, v)` in `ifd`.
#[cfg(feature = "pixel-grid")]
#[inline(always)]
pub fn point_block_at_pixel(
    cog: &SourceIndex,
    binding: &InputBinding,
    ifd: u16,
    u: f64,
    v: f64,
) -> Option<PointBlock> {
    let dir = cog.level(ifd)?;
    if !(u >= 0.0 && v >= 0.0 && u < f64::from(dir.width) && v < f64::from(dir.height)) {
        return None;
    }
    let (px, py) = (u as u32, v as u32);
    let (tw, th) = (dir.tile_width.max(1), dir.tile_height.max(1));
    let loc = cog.locate(ifd, px / tw, py / th, binding.band)?;
    let block = (!matches!(loc.address, BlockAddress::Sparse)).then_some(PointRead {
        key: BlockKey {
            source: binding.source,
            ifd,
            block_idx: loc.block_idx,
        },
        row: py % th,
        col: px % tw,
        band_offset: loc.band_offset,
        address: loc.address,
    });
    Some(PointBlock { ifd, px, py, block })
}
