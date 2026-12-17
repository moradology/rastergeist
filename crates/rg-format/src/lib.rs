//! Sans-IO COG/TIFF metadata parsing (via `cog-header`) and push-incremental
//! `BlockDecoder` implementations with monotone row watermarks.

mod block;
mod codec;
#[cfg(feature = "metadata")]
mod cog;
#[cfg(all(feature = "metadata", any(test, feature = "test-util")))]
pub mod fixture;
#[cfg(feature = "metadata")]
pub mod probe;
mod sink;
#[cfg(feature = "metadata")]
pub mod source;
#[cfg(feature = "metadata")]
mod tiff_layout;
pub mod zarr;
#[cfg(feature = "metadata")]
pub use source::*;
#[cfg(feature = "zarr")]
pub use zarr::{VirtualArrayLayout, VirtualChunkRef, ZarrIndex};

pub use block::*;
pub use codec::{
    JpegInfo, MAX_DECODED_TILE_BYTES, StreamBlockDecoder, jpeg_fits_worker, jpeg_sniff,
    splice_jpeg_tables, zstd_frame_window, zstd_scratch_bytes,
};
#[cfg(feature = "metadata")]
pub use cog::{
    CogIndex, GcpPoly, GeoKeys, Georef, IfdMeta, MaskIfdMeta, ParseLimits, PolyOrder, Rpc,
    SparseCogParser, SparseParseResult, TiffError, TileLocation, block_byte_range,
    open_cog_blocking, open_cog_with, parse_cog, parse_cog_with_limits, tile_block_index,
};
pub use sink::{DecodedBlock, SinkMode, undo_float_predictor, undo_horizontal_predictor};

use rg_core::SampleType;
use thiserror::Error;

#[cfg(feature = "metadata")]
pub use cog::{CogIndex as TiffIndex, IfdMeta as TiffIfdMeta, TileLocation as TiffTileLocation};
#[cfg(feature = "metadata")]
pub use tiff_layout::{
    ByteOrder as TiffByteOrder, Compression, Compression as TiffCompression, MaskBlockLayout,
    PlanarConfig, Predictor, Predictor as TiffPredictor,
};

/// Fixed dictionary and pending phrase storage for incremental TIFF LZW.
pub const LZW_STREAM_BYTES: usize = size_of::<tifflzw::StreamingDecoder>();

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("Zarr format error: {0}")]
    Zarr(&'static str),
    #[cfg(feature = "metadata")]
    #[error("TIFF metadata error: {0}")]
    Tiff(#[from] cog_header::TiffError),
    #[error("TIFF metadata ranges exceed retention limit")]
    RetentionLimit,
    #[error("TIFF metadata exceeded max_rounds limit ({rounds} > {max})")]
    MaxRoundsExceeded { rounds: usize, max: usize },
    #[error("unsupported TIFF compression code: {0}")]
    UnsupportedCompression(u16),
    #[error("unsupported TIFF sample type: {0}")]
    UnsupportedSampleType(&'static str),
    #[error("unsupported TIFF predictor code: {0}")]
    UnsupportedPredictor(u16),
    #[error("tile coordinates out of range: tx={tx}, ty={ty}, band={band}")]
    TileOutOfRange { tx: u32, ty: u32, band: u16 },
    /// JPEG block decode failure (message from `zune-jpeg` or the shape checks around it).
    #[error("codec error: JPEG decompression failed: {0}")]
    Codec(String),
    #[error("DEFLATE decompression error: {0}")]
    Deflate(#[from] flate2::DecompressError),
    #[error("TIFF block dimensions exceed available memory")]
    BlockTooLarge,
    #[error("invalid row window for this codec or operation")]
    InvalidWindow,
    #[error("JPEG exceeds the decode worker scratch reservation")]
    JpegNeedsLocal,
    #[error("decoder cannot continue after an invalid block")]
    FailedBlock,
    #[error("invalid TIFF LZW stream: {0}")]
    Lzw(&'static str),
    #[error("invalid Zstandard stream: {0}")]
    Zstd(&'static str),
    #[error("Zstandard decompression error: {0}")]
    ZstdDecode(#[from] ruzstd::decoding::errors::FrameDecoderError),
    #[error("Blosc decompression error: {0}")]
    Blosc(#[from] blosc_decode::Error),
    #[error("Blosc block working memory {requested} exceeds limit {max}")]
    BloscWorkingBudget { requested: u64, max: u64 },
    #[cfg(feature = "zarr")]
    #[error("virtual Zarr store error: {0}")]
    VirtualStore(#[from] zarr_virtual::Error),
    #[error(
        "unsupported streaming codec configuration: compression={compression:?}, predictor={predictor:?}, sample_type={sample_type:?}"
    )]
    UnsupportedCodec {
        compression: BlockEncoding,
        predictor: SampleEncoding,
        sample_type: SampleType,
    },
    #[error("truncated compressed block: decoded {decoded_rows}/{expected_rows} rows")]
    TruncatedBlock {
        decoded_rows: u32,
        expected_rows: u32,
    },
}

impl FormatError {
    /// The frame's history requirement and the configured ceiling, when admission
    /// must be retried on a decoder with a larger memory budget.
    pub fn exceeded_zstd_window(&self) -> Option<(u64, u64)> {
        match self {
            Self::ZstdDecode(ruzstd::decoding::errors::FrameDecoderError::WindowSizeTooBig {
                requested,
                max,
            }) => Some((*requested, *max)),
            _ => None,
        }
    }

    /// The Blosc block's working-memory requirement and configured ceiling, when
    /// admission must be retried on a decoder with a larger memory budget.
    pub fn exceeded_blosc_budget(&self) -> Option<(u64, u64)> {
        match self {
            Self::BloscWorkingBudget { requested, max } => Some((*requested, *max)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod stream_tests;

pub mod pack;
pub mod stats;
mod wire;
pub use stats::BlockStatsTable;
pub use wire::{WireError, crc32c};
