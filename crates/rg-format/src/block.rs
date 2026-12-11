use crate::FormatError;
use cogzilla_codec::{Compression, PlanarConfig, Predictor};
use cogzilla_raster::SampleType;
use rg_core::ByteOrder;

/// Sample order in the decoded buffer. Zarr bytes retain their native C axis order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleLayout {
    Interleaved { spp: u16 },
    PlaneSequential { planes: u16 },
}

impl SampleLayout {
    /// Linear C-order sample index, before multiplying by bytes per sample.
    pub fn plane_offset(self, plane: u16, pixel: usize, pixels: usize) -> Option<usize> {
        if pixel >= pixels {
            return None;
        }
        match self {
            Self::Interleaved { spp } if plane < spp => {
                pixel.checked_mul(spp.into())?.checked_add(plane.into())
            }
            Self::PlaneSequential { planes } if plane < planes => {
                usize::from(plane).checked_mul(pixels)?.checked_add(pixel)
            }
            _ => None,
        }
    }
}

/// Descriptor for a TIFF tile, strip, or Zarr inner chunk.
#[derive(Debug, Clone, Copy)]
pub struct BlockSpec {
    pub width: u32,
    pub height: u32,
    pub sample_type: SampleType,
    pub layout: SampleLayout,
    pub zarr_codec: Option<crate::zarr::ChunkCodec>,
    pub samples_per_pixel: u16,
    pub planar_config: PlanarConfig,
    pub compression: Compression,
    pub predictor: Predictor,
    pub byte_order: ByteOrder,
    pub photometric: u16,
    pub nodata: Option<f64>,
}

impl BlockSpec {
    /// Packed, MSB-first TIFF internal mask. The consumer sees a normalized byte per texel.
    pub fn packed_mask(self) -> bool {
        self.photometric == 4 && self.sample_type == SampleType::Uint1
    }

    #[inline]
    pub fn bytes_per_sample(&self) -> usize {
        self.sample_type.bytes_per_sample()
    }

    /// Byte range for the selected rows of a contiguous plane in an admitted block.
    pub(crate) fn plane_range(
        &self,
        plane: u16,
        rows: std::ops::Range<u32>,
    ) -> std::ops::Range<usize> {
        let SampleLayout::PlaneSequential { planes } = self.layout else {
            unreachable!()
        };
        assert!(plane < planes && rows.start <= rows.end && rows.end <= self.height);
        let stride = self.width as usize * self.bytes_per_sample();
        let first = usize::from(plane) * self.height as usize;
        (first + rows.start as usize) * stride..(first + rows.end as usize) * stride
    }

    /// Size of one row across all samples, checked against the target address width.
    #[inline]
    pub fn row_stride_bytes(&self) -> Result<usize, FormatError> {
        (self.width as usize)
            .checked_mul(self.samples_per_pixel as usize)
            .and_then(|n| n.checked_mul(self.bytes_per_sample()))
            .ok_or(FormatError::BlockTooLarge)
    }

    /// Size of the complete decoded block, or an error if either product overflows.
    #[inline]
    pub fn total_decoded_bytes(&self) -> Result<usize, FormatError> {
        self.row_stride_bytes()?
            .checked_mul(self.height as usize)
            .ok_or(FormatError::BlockTooLarge)
    }
}
