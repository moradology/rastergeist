mod deflate;
mod jpeg;
mod lzw;
mod raw;
mod zstd;

use deflate::DeflateDecoder;
use jpeg::JpegBlockDecoder;
use lzw::LzwBlockDecoder;
use raw::UncompressedDecoder;
use zstd::ZstdDecoder;

use cogzilla_codec::{Compression, Predictor};
use cogzilla_raster::SampleType;

use crate::sink::RowSink;
use crate::{BlockSpec, DecodedBlock, FormatError};

/// What a codec does with input following the end of its compressed stream.
///
/// This is separate from oversized output (a stream expanding past the block):
/// raw and Deflate stop at the block size and drop the excess, while LZW, Zstd
/// and JPEG fail.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Trailing {
    Reject,
    Ignore,
}

pub(crate) trait BlockCodec {
    /// Declared policy, implemented by `push`/`finish` and pinned by tests.
    #[cfg_attr(not(test), allow(dead_code))]
    const TRAILING: Trailing;

    /// Decode the next compressed bytes into `sink`. An error poisons the block.
    fn push(&mut self, input: &[u8], sink: &mut RowSink) -> Result<(), FormatError>;

    /// Flush and validate the stream at end of input. The caller then checks
    /// that `sink` received every row.
    fn finish(&mut self, sink: &mut RowSink) -> Result<(), FormatError>;
}

enum Codec {
    Uncompressed(UncompressedDecoder),
    Deflate(DeflateDecoder),
    Zstd(ZstdDecoder),
    Lzw(LzwBlockDecoder),
    Jpeg(JpegBlockDecoder),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lifecycle {
    Active,
    Failed,
}

/// Push-incremental block decoder with a **monotone row watermark**.
///
/// As arbitrary network byte chunks arrive, `push_bytes` advances `watermark` (number of
/// fully decoded, predictor-reversed rows available via `row_bytes`). LZW and Zstd strictly
/// reject streams that expand beyond `spec.total_decoded_bytes()`.
pub struct StreamBlockDecoder {
    sink: RowSink,
    codec: Codec,
    state: Lifecycle,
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
        buf: Vec<u8>,
        jpeg_tables: Option<&[u8]>,
    ) -> Result<Self, FormatError> {
        let sink = RowSink::new(spec, buf)?;
        let unsupported = || FormatError::UnsupportedCodec {
            compression: spec.compression,
            predictor: spec.predictor,
            sample_type: spec.sample_type,
        };
        let codec = match spec.compression {
            Compression::None => Codec::Uncompressed(UncompressedDecoder),
            Compression::Deflate => Codec::Deflate(DeflateDecoder::new()),
            Compression::Zstd => Codec::Zstd(ZstdDecoder::new()),
            Compression::Lzw => Codec::Lzw(LzwBlockDecoder::new()),
            Compression::Jpeg => {
                if spec.sample_type != SampleType::Uint8
                    || !matches!(spec.samples_per_pixel, 1 | 3 | 4)
                    || spec.predictor != Predictor::None
                {
                    return Err(unsupported());
                }
                Codec::Jpeg(JpegBlockDecoder::new(jpeg_tables))
            }
            _ => return Err(unsupported()),
        };
        Ok(Self {
            sink,
            codec,
            state: Lifecycle::Active,
        })
    }

    /// Push a slice of compressed (or raw) bytes from the network stream.
    /// Returns the updated monotone row watermark (`0..=spec.height`).
    pub fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        self.step(|codec, sink| {
            match codec {
                Codec::Uncompressed(c) => c.push(input, sink),
                Codec::Deflate(c) => c.push(input, sink),
                Codec::Zstd(c) => c.push(input, sink),
                Codec::Lzw(c) => c.push(input, sink),
                Codec::Jpeg(c) => c.push(input, sink),
            }?;
            Ok(sink.watermark())
        })
    }

    /// Signal end-of-block bytes, validate all rows were decoded and take the block.
    ///
    /// Consumes the decoder, so nothing can be pushed or finished afterwards.
    pub fn finish(mut self) -> Result<DecodedBlock, FormatError> {
        self.step(|codec, sink| {
            match codec {
                Codec::Uncompressed(c) => c.finish(sink),
                Codec::Deflate(c) => c.finish(sink),
                Codec::Zstd(c) => c.finish(sink),
                Codec::Lzw(c) => c.finish(sink),
                Codec::Jpeg(c) => c.finish(sink),
            }?;
            Ok(sink.watermark())
        })?;
        self.sink.finish()
    }

    // Any error is permanent: later calls report `FailedBlock`.
    fn step(
        &mut self,
        run: impl FnOnce(&mut Codec, &mut RowSink) -> Result<u32, FormatError>,
    ) -> Result<u32, FormatError> {
        if self.state == Lifecycle::Failed {
            return Err(FormatError::FailedBlock);
        }
        let result = run(&mut self.codec, &mut self.sink);
        if result.is_err() {
            self.state = Lifecycle::Failed;
        }
        result
    }

    #[inline]
    pub fn watermark(&self) -> u32 {
        self.sink.watermark()
    }

    #[inline]
    pub fn spec(&self) -> BlockSpec {
        self.sink.spec()
    }

    /// Borrow decoded, predictor-reversed bytes for `row` (`row < watermark()`).
    #[inline]
    pub fn row_bytes(&self, row: u32) -> &[u8] {
        self.rows_bytes(row..row + 1)
    }

    /// Borrow consecutive complete rows from a partially decoded block.
    #[inline]
    pub fn rows_bytes(&self, rows: std::ops::Range<u32>) -> &[u8] {
        self.sink.rows(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The behaviour behind each value is pinned in stream_tests.rs and jpeg.rs.
    #[test]
    fn declared_trailing_policies() {
        assert_eq!(UncompressedDecoder::TRAILING, Trailing::Ignore);
        assert_eq!(DeflateDecoder::TRAILING, Trailing::Ignore);
        assert_eq!(ZstdDecoder::TRAILING, Trailing::Reject);
        assert_eq!(LzwBlockDecoder::TRAILING, Trailing::Ignore);
        assert_eq!(JpegBlockDecoder::TRAILING, Trailing::Ignore);
    }
}
