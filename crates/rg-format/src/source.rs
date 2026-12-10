//! Format-independent access to logical levels and physical object ranges.
use crate::{BlockSpec, TiffIfdMeta, TiffIndex, TiffTileLocation, tile_block_index};
use rg_core::Affine2D;
pub use rg_core::ObjectId;

#[derive(Debug, Clone, PartialEq)]
pub enum BlockLocation {
    Data {
        object: ObjectId,
        offset: u64,
        len: u32,
    },
    Fill {
        value: Option<f64>,
    },
    Unresolved {
        shard_key: String,
        object: ObjectId,
    },
}

/// Indices of the non-spatial axes in their metadata order (zero-based).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlaneSel(pub Vec<u32>);

#[derive(Debug, Clone)]
pub enum SourceIndex {
    Tiff(TiffIndex),
    #[cfg(feature = "zarr")]
    Zarr(crate::zarr::ZarrIndex),
}

impl SourceIndex {
    pub fn geometry(&self) -> &TiffIndex {
        match self {
            Self::Tiff(index) => index,
            #[cfg(feature = "zarr")]
            Self::Zarr(index) => index.geometry(),
        }
    }

    pub fn levels(&self) -> usize {
        self.geometry().ifds.len()
    }

    pub fn level(&self, level: u16) -> Option<&TiffIfdMeta> {
        self.geometry().ifds.get(usize::from(level))
    }

    pub fn epsg(&self) -> Option<u16> {
        self.geometry().epsg()
    }

    pub fn geotransform(&self, level: u16) -> Option<Affine2D> {
        self.geometry()
            .has_geo_transform()
            .then(|| self.level(level).map(|l| l.pixel_to_crs))?
    }

    pub fn block(
        &self,
        level: u16,
        bx: u32,
        by: u32,
        plane: &PlaneSel,
    ) -> Option<(u32, BlockLocation)> {
        match self {
            Self::Tiff(_) => {
                let band = match plane.0.as_slice() {
                    [] => 0,
                    [b] => u16::try_from(*b).ok()?,
                    _ => return None,
                };
                let ifd = self.level(level)?;
                if band >= ifd.samples_per_pixel {
                    return None;
                }
                let (idx, location) = tile_block_index(ifd, bx, by, band)?;
                Some((
                    idx,
                    match location {
                        TiffTileLocation::Sparse => BlockLocation::Fill { value: None },
                        TiffTileLocation::Data { offset, len } => BlockLocation::Data {
                            object: ObjectId::ROOT,
                            offset,
                            len,
                        },
                    },
                ))
            }
            #[cfg(feature = "zarr")]
            Self::Zarr(index) => index.block(level, bx, by, index.band(level, &plane.0)?),
        }
    }

    pub fn block_spec(&self, level: u16, idx: u32, nodata: Option<f64>) -> Option<BlockSpec> {
        match self {
            Self::Tiff(_) => {
                let ifd = self.level(level)?;
                ifd.tile_byte_counts.get(idx as usize)?;
                Some(BlockSpec::from_ifd(ifd, idx, nodata))
            }
            #[cfg(feature = "zarr")]
            Self::Zarr(index) => index.block_spec(level, idx, nodata),
        }
    }
}

/// Geometry-only planning represents a visible Zarr tile with a unit-length
/// placeholder until the shard index is available. A real TIFF always has
/// matching offset and count tables. Its lookup stays on the TIFF path.
pub fn geometry_tile_block_index(
    ifd: &TiffIfdMeta,
    tx: u32,
    ty: u32,
    band: u16,
) -> Option<(u32, TiffTileLocation)> {
    if ifd.tile_byte_counts.is_empty() && ifd.tile_offsets.as_ref() == [0] {
        if tx >= ifd.tiles_across || ty >= ifd.tiles_down || band >= ifd.samples_per_pixel {
            return None;
        }
        let idx = u32::try_from(ifd.tile_index(tx, ty, band)).ok()?;
        return Some((idx, TiffTileLocation::Data { offset: 0, len: 1 }));
    }
    tile_block_index(ifd, tx, ty, band)
}
