//! Registration and physical block address of one pixel.
use crate::{InputBinding, source_point_to_pixel};
use cogzilla_codec::PlanarConfig;
use cogzilla_proj::CrsModel;
use cogzilla_tiff::{CogIndex, TileLocation};
use rg_core::BlockKey;
use rg_format::source::geometry_tile_block_index;

#[derive(Clone, Copy, Debug)]
pub struct PointRead {
    pub key: BlockKey,
    pub row: u32,
    pub col: u32,
    pub band_offset: u16,
    pub offset: u64,
    pub len: u32,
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
    cog: &CogIndex,
    crs: &CrsModel,
    binding: &InputBinding,
    ifd: u16,
    sx: f64,
    sy: f64,
) -> Option<PointBlock> {
    let dir = cog.ifds.get(usize::from(ifd))?;
    let (u, v) = source_point_to_pixel(cog, ifd, crs, sx, sy)?;
    if !(u >= 0.0 && v >= 0.0 && u < f64::from(dir.width) && v < f64::from(dir.height)) {
        return None;
    }
    let (px, py) = (u as u32, v as u32);
    let (tw, th) = (dir.tile_width.max(1), dir.tile_height.max(1));
    let block = geometry_tile_block_index(dir, px / tw, py / th, binding.band).and_then(
        |(block_idx, loc)| match loc {
            TileLocation::Data { offset, len } if binding.band < dir.samples_per_pixel => {
                Some(PointRead {
                    key: BlockKey {
                        source: binding.source,
                        ifd,
                        block_idx,
                    },
                    row: py % th,
                    col: px % tw,
                    band_offset: if dir.planar_config == PlanarConfig::Chunky {
                        binding.band
                    } else {
                        0
                    },
                    offset,
                    len,
                })
            }
            _ => None,
        },
    );
    Some(PointBlock { ifd, px, py, block })
}
