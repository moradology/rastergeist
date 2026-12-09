mod deflate;
mod jpeg;
mod lzw;
mod raw;
mod zstd;

pub use deflate::DeflateDecoder;
pub use jpeg::JpegBlockDecoder;
pub use lzw::LzwBlockDecoder;
pub use raw::UncompressedDecoder;
pub use zstd::ZstdDecoder;

use cogzilla_codec::{Compression, Predictor};
use cogzilla_raster::SampleType;
use flate2::Decompress;

use crate::sink::BlockOutput;
use crate::{BlockSpec, FormatError};

/// Push-incremental block decoder with a **monotone row watermark**.
///
/// As arbitrary network byte chunks arrive, `push_bytes` advances `watermark` (number of
/// fully decoded, predictor-reversed rows available via `row_bytes`). LZW and Zstd strictly
/// reject streams that expand beyond `spec.total_decoded_bytes()`.
pub enum StreamBlockDecoder {
    Uncompressed(UncompressedDecoder),
    Deflate(DeflateDecoder),
    Zstd(ZstdDecoder),
    Lzw(LzwBlockDecoder),
    Jpeg(JpegBlockDecoder),
}

impl StreamBlockDecoder {
    /// Create a streaming decoder for `spec`, using a pre-allocated output buffer (or allocating one).
    pub fn new(spec: BlockSpec) -> Result<Self, FormatError> {
        Self::with_buffer(spec, Vec::new())
    }

    pub fn with_buffer(spec: BlockSpec, buf: Vec<u8>) -> Result<Self, FormatError> {
        Self::with_buffer_and_jpeg_tables(spec, buf, None)
    }

    pub fn with_buffer_and_jpeg_tables(
        spec: BlockSpec,
        mut buf: Vec<u8>,
        jpeg_tables: Option<&[u8]>,
    ) -> Result<Self, FormatError> {
        let total = spec.total_decoded_bytes()?;
        let stride = spec.row_stride_bytes()?;
        buf.try_reserve_exact(total.saturating_sub(buf.len()))
            .map_err(|_| FormatError::BlockTooLarge)?;
        buf.resize(total, 0);
        let mut scratch = Vec::new();
        if spec.predictor == Predictor::FloatingPoint && total != 0 {
            scratch
                .try_reserve_exact(stride)
                .map_err(|_| FormatError::BlockTooLarge)?;
            scratch.resize(stride, 0);
        }
        let output = BlockOutput {
            stride,
            spec,
            buf,
            written: 0,
            watermark: 0,
            failed: false,
            scratch,
        };
        match spec.compression {
            Compression::None => Ok(Self::Uncompressed(UncompressedDecoder { output })),
            Compression::Deflate => Ok(Self::Deflate(DeflateDecoder {
                decompressor: Decompress::new(true),
                output,
            })),
            Compression::Zstd => Ok(Self::Zstd(ZstdDecoder::new(output))),
            Compression::Lzw => Ok(Self::Lzw(LzwBlockDecoder::new(output))),
            Compression::Jpeg => {
                if spec.sample_type != SampleType::Uint8
                    || !matches!(spec.samples_per_pixel, 1 | 3 | 4)
                {
                    return Err(FormatError::UnsupportedCodec {
                        compression: spec.compression,
                        predictor: spec.predictor,
                        sample_type: spec.sample_type,
                    });
                }
                Ok(Self::Jpeg(JpegBlockDecoder {
                    jpeg_tables: jpeg_tables.map(|t| t.to_vec().into_boxed_slice()),
                    compressed: Vec::new(),
                    output,
                }))
            }
            _ => Err(FormatError::UnsupportedCodec {
                compression: spec.compression,
                predictor: spec.predictor,
                sample_type: spec.sample_type,
            }),
        }
    }

    /// Push a slice of compressed (or raw) bytes from the network stream.
    /// Returns the updated monotone row watermark (`0..=spec.height`).
    pub fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        if self.output().failed {
            return Err(FormatError::FailedBlock);
        }
        let (result, output) = match self {
            Self::Uncompressed(d) => (d.push_bytes(input), &mut d.output),
            Self::Deflate(d) => (d.push_bytes(input), &mut d.output),
            Self::Zstd(d) => (d.push_bytes(input), &mut d.output),
            Self::Lzw(d) => (d.push_bytes(input), &mut d.output),
            Self::Jpeg(d) => (d.push_bytes(input), &mut d.output),
        };
        output.failed = result.is_err();
        result
    }

    /// Signal end-of-block bytes and validate all rows were decoded.
    pub fn finish(&mut self) -> Result<u32, FormatError> {
        if self.output().failed {
            return Err(FormatError::FailedBlock);
        }
        let (result, output) = match self {
            Self::Uncompressed(d) => (d.finish(), &mut d.output),
            Self::Deflate(d) => (d.finish(), &mut d.output),
            Self::Zstd(d) => (d.finish(), &mut d.output),
            Self::Lzw(d) => (d.finish(), &mut d.output),
            Self::Jpeg(d) => (d.finish(), &mut d.output),
        };
        output.failed = result.is_err();
        result
    }

    fn output(&self) -> &BlockOutput {
        match self {
            Self::Uncompressed(d) => &d.output,
            Self::Deflate(d) => &d.output,
            Self::Zstd(d) => &d.output,
            Self::Lzw(d) => &d.output,
            Self::Jpeg(d) => &d.output,
        }
    }

    #[inline]
    pub fn watermark(&self) -> u32 {
        self.output().watermark
    }

    #[inline]
    pub fn spec(&self) -> BlockSpec {
        self.output().spec
    }

    /// Borrow decoded, predictor-reversed bytes for `row` (`row < watermark()`).
    #[inline]
    pub fn row_bytes(&self, row: u32) -> &[u8] {
        self.rows_bytes(row..row + 1)
    }

    /// Borrow consecutive complete rows from a partially decoded block.
    #[inline]
    pub fn rows_bytes(&self, rows: std::ops::Range<u32>) -> &[u8] {
        assert!(rows.end <= self.watermark());
        let out = self.output();
        &out.buf[rows.start as usize * out.stride..rows.end as usize * out.stride]
    }

    /// Consume the decoder and take ownership of the decoded byte buffer.
    pub fn into_buffer(self) -> Vec<u8> {
        match self {
            Self::Uncompressed(d) => d.output.buf,
            Self::Deflate(d) => d.output.buf,
            Self::Zstd(d) => d.output.buf,
            Self::Lzw(d) => d.output.buf,
            Self::Jpeg(d) => d.output.buf,
        }
    }
}
