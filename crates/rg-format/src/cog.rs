use cogzilla_codec::{Compression, PlanarConfig, Predictor};
use cogzilla_raster::SampleType;
use cogzilla_tiff::{CogIndex, IfdMeta, SparseParseResult, TileLocation, parse_cog_sparse_batch};
use rg_core::ByteOrder;

use crate::{FormatError, TiffByteOrder};

/// Sans-IO state machine for parsing COG/TIFF headers and IFD chains from sparse range fetches.
#[derive(Debug, Default)]
pub struct SparseCogParser {
    chunks: Vec<(u64, Vec<u8>)>,
    initial_probe_requested: bool,
}

impl SparseCogParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a completed byte range `(offset, bytes)`.
    pub fn push_chunk(&mut self, offset: u64, bytes: Vec<u8>) {
        self.chunks.push((offset, bytes));
    }

    /// Attempt to parse the COG index. Returns `Ok(SparseParseResult::NeedsRanges(..))`
    /// with the next byte ranges to fetch, or `Ok(SparseParseResult::Complete(index))`.
    pub fn poll_parse(
        &mut self,
        initial_probe_bytes: u64,
    ) -> Result<SparseParseResult, FormatError> {
        if self.chunks.is_empty() && !self.initial_probe_requested {
            self.initial_probe_requested = true;
            return Ok(SparseParseResult::NeedsRanges(vec![(
                0,
                initial_probe_bytes,
            )]));
        }
        Ok(parse_cog_sparse_batch(&self.chunks)?)
    }
}

fn from_tiff_byte_order(order: TiffByteOrder) -> ByteOrder {
    match order {
        TiffByteOrder::Little => ByteOrder::Little,
        TiffByteOrder::Big => ByteOrder::Big,
    }
}

/// Descriptor for decoding a single TIFF tile or strip.
#[derive(Debug, Clone, Copy)]
pub struct BlockSpec {
    pub width: u32,
    pub height: u32,
    pub sample_type: SampleType,
    pub samples_per_pixel: u16,
    pub planar_config: PlanarConfig,
    pub compression: Compression,
    pub predictor: Predictor,
    pub byte_order: ByteOrder,
    pub photometric: u16,
    pub nodata: Option<f64>,
}

impl BlockSpec {
    pub fn from_ifd(ifd: &IfdMeta, block_idx: u32, nodata: Option<f64>) -> Self {
        let samples_per_block = match ifd.planar_config {
            PlanarConfig::Chunky => ifd.samples_per_pixel,
            PlanarConfig::Planar => 1,
        };
        Self {
            width: ifd.tile_width,
            height: ifd.block_height(block_idx),
            sample_type: ifd.sample_type,
            samples_per_pixel: samples_per_block,
            planar_config: ifd.planar_config,
            compression: ifd.compression,
            predictor: ifd.predictor,
            byte_order: from_tiff_byte_order(ifd.layout.byte_order),
            photometric: ifd.photometric,
            nodata,
        }
    }

    #[inline]
    pub fn bytes_per_sample(&self) -> usize {
        self.sample_type.bytes_per_sample()
    }

    /// Size of a decoded row, checked against the target address width.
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

/// Helper to query a block's byte range `(offset, len)` from a `CogIndex`.
pub fn block_byte_range(index: &CogIndex, ifd_idx: usize, block_idx: u32) -> Option<(u64, u32)> {
    let ifd = index.ifds.get(ifd_idx)?;
    let offset = *ifd.tile_offsets.get(block_idx as usize)?;
    let len = *ifd.tile_byte_counts.get(block_idx as usize)?;
    if len == 0 { None } else { Some((offset, len)) }
}

/// Helper matching `IfdMeta::tile` for `(tx, ty, band_0based)` -> `(block_idx, TileLocation)`.
pub fn tile_block_index(ifd: &IfdMeta, tx: u32, ty: u32, band: u16) -> Option<(u32, TileLocation)> {
    if tx >= ifd.tiles_across || ty >= ifd.tiles_down {
        return None;
    }
    let idx = match ifd.planar_config {
        PlanarConfig::Chunky => ty * ifd.tiles_across + tx,
        PlanarConfig::Planar => {
            (band as u32) * (ifd.tiles_across * ifd.tiles_down) + ty * ifd.tiles_across + tx
        }
    };
    let len = *ifd.tile_byte_counts.get(idx as usize)?;
    let offset = *ifd.tile_offsets.get(idx as usize)?;
    let loc = if len == 0 {
        TileLocation::Sparse
    } else {
        TileLocation::Data { offset, len }
    };
    Some((idx, loc))
}
