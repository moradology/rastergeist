//! Sans-IO COG/TIFF metadata parsing (via `cogzilla-tiff`) and push-incremental
//! `BlockDecoder` implementations with monotone row watermarks.

mod codec;
mod cog;
mod predictor;
mod sink;
mod source;

pub use codec::StreamBlockDecoder;
pub use cog::{BlockSpec, SparseCogParser, block_byte_range, tile_block_index};
pub use predictor::{undo_float_predictor, undo_horizontal_predictor};
pub use sink::DecodedBlock;
pub use source::{ProbeReq, ProbeStep, SourceIndex, SourceKind, SourceProbe};

use cogzilla_codec::{Compression, Predictor};
use cogzilla_raster::SampleType;
use thiserror::Error;

pub use cogzilla_codec::{
    ByteOrder as TiffByteOrder, Compression as TiffCompression, Predictor as TiffPredictor,
};
pub use cogzilla_tiff::{
    CogIndex as TiffIndex, IfdMeta as TiffIfdMeta, TileLocation as TiffTileLocation,
};

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("TIFF metadata error: {0}")]
    Tiff(#[from] cogzilla_tiff::TiffError),
    #[error("codec error: {0}")]
    Codec(#[from] cogzilla_codec::CodecError),
    #[error("DEFLATE decompression error: {0}")]
    Deflate(#[from] flate2::DecompressError),
    #[error("TIFF block dimensions exceed available memory")]
    BlockTooLarge,
    #[error("decoder cannot continue after an invalid block")]
    FailedBlock,
    #[error("invalid TIFF LZW stream: {0}")]
    Lzw(&'static str),
    #[error("invalid Zstandard stream: {0}")]
    Zstd(&'static str),
    #[error("Zstandard decompression error: {0}")]
    ZstdDecode(#[from] ruzstd::decoding::errors::FrameDecoderError),
    #[error(
        "unsupported streaming codec configuration: compression={compression:?}, predictor={predictor:?}, sample_type={sample_type:?}"
    )]
    UnsupportedCodec {
        compression: Compression,
        predictor: Predictor,
        sample_type: SampleType,
    },
    #[error("truncated compressed block: decoded {decoded_rows}/{expected_rows} rows")]
    TruncatedBlock {
        decoded_rows: u32,
        expected_rows: u32,
    },
}

#[cfg(test)]
mod stream_tests;
