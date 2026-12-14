mod deflate;
mod jpeg;
mod lzw;
mod raw;
mod zarr;
mod zstd;

use deflate::DeflateDecoder;
use jpeg::JpegBlockDecoder;
pub use jpeg::{JpegInfo, jpeg_fits_worker, jpeg_sniff, splice_jpeg_tables};
use lzw::LzwBlockDecoder;
use raw::UncompressedDecoder;
use zstd::ZstdDecoder;
pub use zstd::{zstd_frame_window, zstd_scratch_bytes};

use cogzilla_codec::{Compression, Predictor};
use cogzilla_raster::SampleType;

use crate::sink::RowSink;
use crate::{BlockSpec, DecodedBlock, FormatError, SinkMode};

/// Fixed ceiling on unpacked decoded block bytes (128 MiB), enforced before any
/// output buffer allocation or reservation.
pub const MAX_DECODED_TILE_BYTES: usize = 128 * 1024 * 1024;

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
    Zarr(Box<zarr::ZarrDecoder>),
    Uncompressed(UncompressedDecoder),
    Deflate(DeflateDecoder),
    Zstd(ZstdDecoder),
    Lzw(LzwBlockDecoder),
    Jpeg(JpegBlockDecoder),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lifecycle {
    Decoding,
    Failed,
    Finished,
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
        Self::with_mode(spec, buf, jpeg_tables, SinkMode::Full)
    }

    /// Validate that `spec` and `mode` are supported without allocating decoder buffers.
    pub fn validate_mode(spec: BlockSpec, mode: SinkMode) -> Result<(), FormatError> {
        if matches!(mode, SinkMode::Window { .. })
            && matches!(spec.compression, Compression::Lzw | Compression::Jpeg)
        {
            return Err(FormatError::InvalidWindow);
        }
        if spec.packed_mask()
            && (mode != SinkMode::Full || spec.predictor != Predictor::None || spec.width == 0)
        {
            return Err(FormatError::InvalidWindow);
        }
        let resident_bytes = match mode {
            SinkMode::Full => spec.total_decoded_bytes()?,
            SinkMode::Window { rows: 0 } => return Err(FormatError::InvalidWindow),
            SinkMode::Window { rows } => {
                let _ = spec.total_decoded_bytes()?;
                (rows.min(spec.height) as usize)
                    .checked_mul(spec.row_stride_bytes()?)
                    .ok_or(FormatError::BlockTooLarge)?
            }
        };
        if resident_bytes > MAX_DECODED_TILE_BYTES {
            return Err(FormatError::BlockTooLarge);
        }
        let unsupported = || FormatError::UnsupportedCodec {
            compression: spec.compression,
            predictor: spec.predictor,
            sample_type: spec.sample_type,
        };
        if !crate::sink::supports_predictor(spec.predictor, spec.sample_type) {
            return Err(unsupported());
        }
        if spec.zarr_codec.is_some() {
            if mode != SinkMode::Full {
                return Err(FormatError::InvalidWindow);
            }
        } else {
            match spec.compression {
                Compression::None
                | Compression::Deflate
                | Compression::Zstd
                | Compression::Lzw => {}
                Compression::Jpeg => {
                    if spec.sample_type != SampleType::Uint8
                        || !matches!(spec.samples_per_pixel, 1 | 3 | 4)
                        || spec.predictor != Predictor::None
                    {
                        return Err(unsupported());
                    }
                }
                _ => return Err(unsupported()),
            }
        }
        Ok(())
    }

    pub fn with_mode(
        spec: BlockSpec,
        buf: Vec<u8>,
        jpeg_tables: Option<&[u8]>,
        mode: SinkMode,
    ) -> Result<Self, FormatError> {
        Self::validate_mode(spec, mode)?;
        let sink = RowSink::new(spec, buf, mode)?;
        let codec = if let Some(chunk) = spec.zarr_codec {
            Codec::Zarr(Box::new(zarr::ZarrDecoder::new(chunk)?))
        } else {
            match spec.compression {
                Compression::None => Codec::Uncompressed(UncompressedDecoder),
                Compression::Deflate => Codec::Deflate(DeflateDecoder::new()),
                Compression::Zstd => Codec::Zstd(ZstdDecoder::new()),
                Compression::Lzw => Codec::Lzw(LzwBlockDecoder::new()),
                Compression::Jpeg => Codec::Jpeg(JpegBlockDecoder::new(jpeg_tables)),
                _ => unreachable!("validated by validate_mode"),
            }
        };
        Ok(Self {
            sink,
            codec,
            state: Lifecycle::Decoding,
        })
    }

    /// Set the initial row horizon before any bytes are pushed. `None`, or any value
    /// `>= spec.height`, decodes the whole block. JPEG blocks decode whole tiles at
    /// `finish` and ignore the horizon.
    pub fn with_stop_row(mut self, stop_row: Option<u32>) -> Self {
        if !self.sink.spec().packed_mask() && !matches!(self.codec, Codec::Jpeg(_) | Codec::Zarr(_))
        {
            debug_assert_eq!(
                self.sink.written(),
                0,
                "stop_row must be set before decoding starts"
            );
            self.sink
                .set_stop_row(stop_row.map(|r| r.max(self.sink.watermark())));
        }
        self
    }

    /// Grow the row horizon monotonically to `max(current, stop_row)` (`None` means the
    /// whole block). Returns `false` when the decoder already stopped short of the new
    /// horizon: its discarded input cannot be recovered, so the block must be decoded
    /// again. Never lowers the horizon.
    pub fn extend_stop_row(&mut self, stop_row: Option<u32>) -> bool {
        let wanted = stop_row.map_or(self.sink.spec().height, |r| r.min(self.sink.spec().height));
        if wanted <= self.sink.stop_row() {
            return true;
        }
        if self.is_stopped()
            || matches!(&self.codec, Codec::Zstd(c) if c.cut_at_horizon(&self.sink))
        {
            return false;
        }
        self.sink.set_stop_row(Some(wanted));
        true
    }

    /// Effective row horizon, clamped to `spec.height`.
    #[inline]
    pub fn stop_row(&self) -> u32 {
        self.sink.stop_row()
    }

    /// True once the decoder reached a horizon short of the block height. A stopped
    /// decoder ignores further input and can never publish more rows.
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.state == Lifecycle::Decoding && self.sink.is_stopped()
    }

    /// Bytes the Zstd frame decoder regenerated, or `None` for other codecs.
    #[cfg(test)]
    pub(crate) fn zstd_regenerated(&self) -> Option<usize> {
        match &self.codec {
            Codec::Zstd(c) => Some(c.regenerated),
            _ => None,
        }
    }

    /// Push a slice of compressed (or raw) bytes from the network stream.
    /// Returns the updated monotone row watermark (`0..=stop_row()`).
    pub fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        if self.sink.is_window() {
            return if self.push_partial(input)? == input.len() {
                Ok(self.watermark())
            } else {
                self.state = Lifecycle::Failed;
                Err(FormatError::InvalidWindow)
            };
        }
        if self.is_stopped() {
            return Ok(self.sink.watermark());
        }
        self.step(|codec, sink| {
            match codec {
                Codec::Zarr(c) => c.push(input, sink),
                Codec::Uncompressed(c) => c.push(input, sink),
                Codec::Deflate(c) => c.push(input, sink),
                Codec::Zstd(c) => c.push(input, sink),
                Codec::Lzw(c) => c.push(input, sink),
                Codec::Jpeg(c) => c.push(input, sink),
            }?;
            Ok(sink.watermark())
        })
        .map(|_| self.watermark())
    }

    /// Consume a prefix of input without overwriting any unacknowledged rows.
    /// A window may fill even if the compressed prefix is tiny. Keep the suffix and
    /// retry after acknowledging a strip. Empty input drains buffered codec output.
    pub fn push_partial(&mut self, input: &[u8]) -> Result<usize, FormatError> {
        self.push_partial_chunk(input, false)
    }

    /// A known final compressed chunk lets a full Deflate sink finish without
    /// saving its output as history for another network chunk.
    pub fn push_partial_chunk(&mut self, input: &[u8], last: bool) -> Result<usize, FormatError> {
        if self.is_stopped() {
            return Ok(input.len());
        }
        self.step(|codec, sink| {
            if sink.window_full() {
                return Ok(0);
            }
            match codec {
                Codec::Zarr(c) => c.push(input, sink).map(|()| input.len()),
                Codec::Uncompressed(c) => {
                    let n = sink.spare().len().min(input.len());
                    c.push(&input[..n], sink)?;
                    Ok(if sink.horizon_room() == 0 {
                        input.len()
                    } else {
                        n
                    })
                }
                Codec::Deflate(c) => c.push_partial(input, sink, last),
                Codec::Zstd(c) => c.push_partial(input, sink),
                Codec::Lzw(c) => c.push_partial(input, sink, last).map(|()| input.len()),
                Codec::Jpeg(c) => c.push(input, sink).map(|()| input.len()),
            }
        })
    }

    /// Whether a window has no more output space until a strip is acknowledged.
    pub fn window_full(&self) -> bool {
        self.sink.window_full()
    }

    /// Release the rows strictly before `upto` for reuse in a windowed decoder.
    pub fn ack_rows(&mut self, upto: u32) {
        self.sink.ack_rows(upto)
    }

    /// All complete rows currently addressable in one borrowed slice.
    pub fn exportable_rows(&self) -> std::ops::Range<u32> {
        let rows = self.sink.exportable_rows();
        rows.start..rows.end.min(self.watermark())
    }

    /// Gate zune coefficient and scanline allocations on the geometry reserved by
    /// the worker. Local TIFF decoding deliberately supports a broader envelope.
    pub fn bound_jpeg_scratch(&mut self) {
        if let Codec::Jpeg(c) = &mut self.codec {
            c.bound_scratch = true;
        }
    }

    /// Constrain frame history before the worker decodes the first Zstd header.
    pub fn set_zstd_window_limit(&mut self, bytes: u64) {
        match &mut self.codec {
            Codec::Zstd(c) => c.window_limit = bytes,
            Codec::Zarr(c) => c.set_zstd_window_limit(bytes),
            _ => {}
        }
    }

    /// Constrain per-block working memory before the worker decodes a Blosc header.
    pub fn set_blosc_working_limit(&mut self, bytes: u64) {
        if let Codec::Zarr(c) = &mut self.codec {
            c.set_blosc_working_limit(bytes);
        }
    }

    /// Recover an admitted destination buffer when moving decode to another actor.
    pub fn into_buffer(self) -> Vec<u8> {
        self.sink.into_buffer()
    }

    /// Signal end-of-block bytes, validate all rows were decoded and take the block.
    ///
    /// Consumes the decoder, so nothing can be pushed or finished afterwards.
    ///
    /// A decoder stopped at its row horizon finishes without reading the stream's trailer.
    pub fn finish(mut self) -> Result<DecodedBlock, FormatError> {
        self.finish_in_place()?;
        self.sink.finish()
    }

    /// Validate end-of-input while retaining the final rows for strip export.
    pub fn finish_in_place(&mut self) -> Result<(), FormatError> {
        if self.is_stopped() || self.state == Lifecycle::Finished {
            return self.sink.validate();
        }
        self.step(|codec, sink| {
            match codec {
                Codec::Zarr(c) => c.finish(sink),
                Codec::Uncompressed(c) => c.finish(sink),
                Codec::Deflate(c) => c.finish(sink),
                Codec::Zstd(c) => c.finish(sink),
                Codec::Lzw(c) => c.finish(sink),
                Codec::Jpeg(c) => c.finish(sink),
            }?;
            Ok(sink.watermark())
        })?;
        if let Err(e) = self.sink.validate() {
            self.state = Lifecycle::Failed;
            return Err(e);
        }
        if self.sink.spec().packed_mask() {
            self.sink.unpack_mask();
        }
        self.state = Lifecycle::Finished;
        Ok(())
    }

    // Any error is permanent: later calls report `FailedBlock`.
    fn step<T>(
        &mut self,
        run: impl FnOnce(&mut Codec, &mut RowSink) -> Result<T, FormatError>,
    ) -> Result<T, FormatError> {
        if matches!(self.state, Lifecycle::Failed | Lifecycle::Finished) {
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
        let spec = self.sink.spec();
        if self.state != Lifecycle::Finished
            && (spec.packed_mask() || spec.zarr_codec.is_some_and(|c| c.has_crc32c()))
        {
            return 0;
        }
        self.sink.complete_spatial_rows()
    }

    /// Published rows from one selected plane, in native byte order.
    pub fn plane_rows_bytes(&self, plane: u16, rows: std::ops::Range<u32>) -> &[u8] {
        assert!(rows.end <= self.watermark());
        self.sink.plane_rows(plane, rows)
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
        assert!(rows.end <= self.watermark(), "rows have not been published");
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
