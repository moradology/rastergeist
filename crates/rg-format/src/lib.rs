//! Sans-IO COG/TIFF metadata parsing (via `cogzilla-tiff`) and push-incremental
//! `BlockDecoder` implementations with monotone row watermarks.

pub mod locate;
mod lzw;
pub mod tiff;
mod zstd;

pub use locate::{CogLocator, Locator, cog_to_image_meta};
pub use tiff::OmeLocator;
pub use lzw::LzwBlockDecoder;
pub use zstd::ZstdDecoder;

use cogzilla_codec::{
    BandData, BlockLayout, ByteOrder, Compression, PlanarConfig, Predictor,
    decode_tile_rows_exact_unmasked,
};
use cogzilla_raster::SampleType;
use cogzilla_tiff::{CogIndex, IfdMeta, SparseParseResult, TileLocation, parse_cog_sparse_batch};
use flate2::{Decompress, FlushDecompress, Status};
use thiserror::Error;

pub use cogzilla_codec::{
    ByteOrder as TiffByteOrder, Compression as TiffCompression, PlanarConfig as TiffPlanarConfig,
    Predictor as TiffPredictor,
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
    #[error("invalid TIFF DEFLATE stream: {0}")]
    DeflateStream(&'static str),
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

/// Descriptor for decoding a single physical tile, strip, or 3D chunk.
#[derive(Debug, Clone, Copy)]
pub struct BlockSpec {
    pub width: u32,
    pub height: u32,
    /// Number of 2D slices per decoded chunk (`1` for 2D TIFF tiles, `> 1` for 3D Zarr chunks).
    pub depth: u32,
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
            depth: 1,
            sample_type: ifd.sample_type,
            samples_per_pixel: samples_per_block,
            planar_config: ifd.planar_config,
            compression: ifd.compression,
            predictor: ifd.predictor,
            byte_order: ifd.layout.byte_order,
            photometric: ifd.photometric,
            nodata,
        }
    }

    #[inline]
    pub fn bytes_per_sample(&self) -> usize {
        self.sample_type.bytes_per_sample()
    }

    /// Total 2D rows across all slices in this block (`height * depth`).
    #[inline]
    pub fn total_rows(&self) -> Option<u32> {
        self.height.checked_mul(self.depth.max(1))
    }

    /// Size of a decoded row, checked against the target address width.
    #[inline]
    pub fn row_stride_bytes(&self) -> Result<usize, FormatError> {
        (self.width as usize)
            .checked_mul(self.samples_per_pixel as usize)
            .and_then(|n| n.checked_mul(self.bytes_per_sample()))
            .ok_or(FormatError::BlockTooLarge)
    }

    /// Size of the complete decoded block (all slices), or an error if any product overflows.
    #[inline]
    pub fn total_decoded_bytes(&self) -> Result<usize, FormatError> {
        let rows = self.total_rows().ok_or(FormatError::BlockTooLarge)?;
        self.row_stride_bytes()?
            .checked_mul(rows as usize)
            .ok_or(FormatError::BlockTooLarge)
    }
}

/// Push-incremental block decoder with a **monotone row watermark**.
///
/// As arbitrary network byte chunks arrive, `push_bytes` advances `watermark` (number of
/// fully decoded, predictor-reversed rows available via `row_bytes`). LZW and Zstd strictly
/// reject streams that expand beyond `spec.total_decoded_bytes()`.
///
/// ## Early stop
///
/// A decoder may carry a row horizon (`stop_row`, see [`Self::with_stop_row`]). Once
/// `watermark() >= stop_row` it stops inflating and predictor-reversing: later input is
/// ignored, no byte past `stop_row * stride` is ever un-predicted, and `finish` accepts the
/// truncated stream (trailing bytes, including checksums, are never read). A horizon at or
/// beyond `spec.height` behaves exactly like `None`. The horizon may only grow
/// ([`Self::extend_stop_row`]); a decoder that has already stopped cannot resume, so the
/// caller must decode the block again from its first byte.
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
        let total_rows = spec.total_rows().ok_or(FormatError::BlockTooLarge)?;
        let output = BlockOutput {
            stride,
            total_rows,
            spec,
            buf,
            written: 0,
            watermark: 0,
            stop_row: total_rows,
            limit: total,
            failed: false,
            scratch,
        };
        match spec.compression {
            Compression::None => Ok(Self::Uncompressed(UncompressedDecoder { output })),
            Compression::Deflate => Ok(Self::Deflate(DeflateDecoder {
                decompressor: Decompress::new(true),
                output,
                stream_end: false,
            })),
            Compression::Zstd => Ok(Self::Zstd(ZstdDecoder::new(output))),
            Compression::Lzw => Ok(Self::Lzw(LzwBlockDecoder::new(output))),
            Compression::Jpeg => {
                if spec.depth > 1
                    || spec.sample_type != SampleType::Uint8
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

    /// Set the initial row horizon before any bytes are pushed. `None`, or any value
    /// `>= spec.height`, decodes the whole block. JPEG blocks decode whole tiles at
    /// `finish` and ignore the horizon.
    pub fn with_stop_row(mut self, stop_row: Option<u32>) -> Self {
        if !matches!(self, Self::Jpeg(_)) {
            let out = self.output_mut();
            debug_assert_eq!(
                out.written, 0,
                "stop_row must be set before decoding starts"
            );
            let clamped = stop_row.map(|r| r.max(out.watermark));
            out.set_stop_row(clamped);
        }
        self
    }

    /// Grow the row horizon monotonically to `max(current, stop_row)` (`None` means the
    /// whole block). Returns `false` when the decoder already stopped short of the new
    /// horizon: its discarded input cannot be recovered, so the block must be decoded
    /// again. Never lowers the horizon.
    pub fn extend_stop_row(&mut self, stop_row: Option<u32>) -> bool {
        let out = self.output_mut();
        let wanted = stop_row.map_or(out.total_rows, |r| r.min(out.total_rows));
        if wanted <= out.stop_row {
            return true;
        }
        if out.is_stopped() {
            return false;
        }
        out.set_stop_row(Some(wanted));
        true
    }

    /// Effective row horizon, clamped to `height * depth`.
    #[inline]
    pub fn stop_row(&self) -> u32 {
        self.output().stop_row
    }

    /// True once the decoder reached a horizon short of the block height. A stopped
    /// decoder ignores further input and can never publish more rows.
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.output().is_stopped()
    }

    /// Push a slice of compressed (or raw) bytes from the network stream.
    /// Returns the updated monotone row watermark (`0..=stop_row()`).
    pub fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        if self.output().failed {
            return Err(FormatError::FailedBlock);
        }
        if self.output().is_stopped() {
            return Ok(self.output().watermark);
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

    /// Signal end-of-block bytes and validate all rows up to the horizon were decoded.
    pub fn finish(&mut self) -> Result<u32, FormatError> {
        if self.output().failed {
            return Err(FormatError::FailedBlock);
        }
        // The codec stopped reading at the horizon. Its trailer was never consumed.
        if self.output().is_stopped() {
            return Ok(self.output().watermark);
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

    fn output_mut(&mut self) -> &mut BlockOutput {
        match self {
            Self::Uncompressed(d) => &mut d.output,
            Self::Deflate(d) => &mut d.output,
            Self::Zstd(d) => &mut d.output,
            Self::Lzw(d) => &mut d.output,
            Self::Jpeg(d) => &mut d.output,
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

pub struct JpegBlockDecoder {
    jpeg_tables: Option<Box<[u8]>>,
    compressed: Vec<u8>,
    output: BlockOutput,
}

impl JpegBlockDecoder {
    fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        self.compressed.extend_from_slice(input);
        Ok(self.output.watermark)
    }

    fn finish(&mut self) -> Result<u32, FormatError> {
        let spec = self.output.spec;
        let spp = spec.samples_per_pixel as usize;
        let layout = BlockLayout {
            tile_width: spec.width,
            tile_height: spec.height,
            sample_type: SampleType::Uint8,
            samples_per_pixel: spec.samples_per_pixel,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jpeg,
            predictor: Predictor::None,
            byte_order: spec.byte_order,
            photometric: spec.photometric,
            extra_samples: Vec::new(),
            jpeg_tables: self.jpeg_tables.take(),
            is_stripped: false,
            ycbcr: None,
        };
        let decoded =
            decode_tile_rows_exact_unmasked(&self.compressed, &layout, None, spec.height)?;
        self.compressed.clear();
        self.compressed.shrink_to_fit();

        let pixels = (spec.width as usize) * (spec.height as usize);
        if decoded.bands.len() < spp {
            return Err(FormatError::Codec(cogzilla_codec::CodecError::Jpeg(
                format!("JPEG decoded {} bands, expected {spp}", decoded.bands.len()),
            )));
        }

        if spp == 1 {
            match &decoded.bands[0].data {
                BandData::U8 { data, .. } => {
                    if data.len() < pixels {
                        return Err(FormatError::TruncatedBlock {
                            decoded_rows: (data.len() / spec.width.max(1) as usize) as u32,
                            expected_rows: spec.height,
                        });
                    }
                    self.output.buf[..pixels].copy_from_slice(&data[..pixels]);
                }
                _ => {
                    return Err(FormatError::UnsupportedCodec {
                        compression: spec.compression,
                        predictor: spec.predictor,
                        sample_type: spec.sample_type,
                    });
                }
            }
        } else if spp == 3
            && let BandData::RgbU8Channel { rgb, .. } = &decoded.bands[0].data
        {
            let expected = pixels * 3;
            if rgb.len() < expected {
                return Err(FormatError::TruncatedBlock {
                    decoded_rows: (rgb.len() / self.output.stride.max(1)) as u32,
                    expected_rows: spec.height,
                });
            }
            self.output.buf[..expected].copy_from_slice(&rgb[..expected]);
        } else {
            let mut band_slices: Vec<&[u8]> = Vec::with_capacity(spp);
            for b in 0..spp {
                match &decoded.bands[b].data {
                    BandData::U8 { data, .. } => {
                        if data.len() < pixels {
                            return Err(FormatError::TruncatedBlock {
                                decoded_rows: (data.len() / spec.width.max(1) as usize) as u32,
                                expected_rows: spec.height,
                            });
                        }
                        band_slices.push(&data[..pixels]);
                    }
                    _ => {
                        return Err(FormatError::UnsupportedCodec {
                            compression: spec.compression,
                            predictor: spec.predictor,
                            sample_type: spec.sample_type,
                        });
                    }
                }
            }
            for i in 0..pixels {
                let off = i * spp;
                for (c, slice) in band_slices.iter().enumerate() {
                    self.output.buf[off + c] = slice[i];
                }
            }
        }

        self.output.written = self.output.buf.len();
        self.output.watermark = spec.height;
        Ok(self.output.watermark)
    }
}

struct BlockOutput {
    stride: usize,
    /// `height * depth`: rows across every Z slice of the block.
    total_rows: u32,
    spec: BlockSpec,
    buf: Vec<u8>,
    written: usize,
    watermark: u32,
    /// Row horizon, `<= total_rows`. Rows at or past it are never published.
    stop_row: u32,
    /// `stop_row * stride`: codecs never need to produce output past this byte.
    limit: usize,
    scratch: Vec<u8>,
    failed: bool,
}

pub struct UncompressedDecoder {
    output: BlockOutput,
}

impl UncompressedDecoder {
    fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        let remaining = self.output.limit.saturating_sub(self.output.written);
        let to_copy = input.len().min(remaining);
        self.output.buf[self.output.written..self.output.written + to_copy]
            .copy_from_slice(&input[..to_copy]);
        self.output.written += to_copy;
        self.output.advance_watermark()
    }

    fn finish(&mut self) -> Result<u32, FormatError> {
        self.output.finish()
    }
}

pub struct DeflateDecoder {
    output: BlockOutput,
    decompressor: Decompress,
    stream_end: bool,
}

impl DeflateDecoder {
    fn push_bytes(&mut self, mut input: &[u8]) -> Result<u32, FormatError> {
        // The output window ends at the horizon, so inflate never runs past `stop_row`.
        while !input.is_empty() && self.output.written < self.output.limit {
            let before_in = self.decompressor.total_in();
            let before_out = self.decompressor.total_out();
            let status = self.decompressor.decompress(
                input,
                &mut self.output.buf[self.output.written..self.output.limit],
                FlushDecompress::None,
            )?;
            let consumed = (self.decompressor.total_in() - before_in) as usize;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            input = &input[consumed..];
            self.output.written += produced;
            if produced > 0 {
                self.output.advance_watermark()?;
            }
            if status == Status::StreamEnd {
                self.stream_end = true;
                break;
            }
            if consumed == 0 && produced == 0 {
                break;
            }
        }
        // For full-height blocks, continue consuming the zlib trailer (Adler-32)
        // regardless of chunk boundaries; reject any extra decompressed output.
        if self.output.stop_row >= self.output.total_rows
            && self.output.written == self.output.limit
            && !self.stream_end
        {
            while !input.is_empty() && !self.stream_end {
                let before_in = self.decompressor.total_in();
                let before_out = self.decompressor.total_out();
                let mut probe = [0u8; 1];
                let status =
                    self.decompressor
                        .decompress(input, &mut probe, FlushDecompress::None)?;
                let consumed = (self.decompressor.total_in() - before_in) as usize;
                let produced = (self.decompressor.total_out() - before_out) as usize;
                if produced > 0 {
                    return Err(FormatError::DeflateStream(
                        "DEFLATE stream produced bytes beyond block size",
                    ));
                }
                input = &input[consumed..];
                if status == Status::StreamEnd {
                    self.stream_end = true;
                    break;
                }
                if consumed == 0 {
                    break;
                }
            }
        }
        Ok(self.output.watermark)
    }

    fn finish(&mut self) -> Result<u32, FormatError> {
        if self.output.written < self.output.limit {
            let before_out = self.decompressor.total_out();
            let status = self.decompressor.decompress(
                &[],
                &mut self.output.buf[self.output.written..self.output.limit],
                FlushDecompress::Finish,
            )?;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            self.output.written += produced;
            if produced > 0 {
                self.output.advance_watermark()?;
            }
            if status == Status::StreamEnd {
                self.stream_end = true;
            }
        }
        if self.output.stop_row >= self.output.total_rows && !self.stream_end {
            let before_out = self.decompressor.total_out();
            let mut probe = [0u8; 1];
            let status = self
                .decompressor
                .decompress(&[], &mut probe, FlushDecompress::Finish)?;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            if produced > 0 {
                return Err(FormatError::DeflateStream(
                    "DEFLATE stream produced bytes beyond block size",
                ));
            }
            if status == Status::StreamEnd {
                self.stream_end = true;
            }
        }
        let rows = self.output.finish()?;
        if self.output.stop_row >= self.output.total_rows && !self.stream_end {
            return Err(FormatError::DeflateStream(
                "truncated DEFLATE stream (missing trailer before EOF)",
            ));
        }
        Ok(rows)
    }
}

impl BlockOutput {
    fn set_stop_row(&mut self, stop_row: Option<u32>) {
        self.stop_row = stop_row.map_or(self.total_rows, |r| r.min(self.total_rows));
        // stop_row <= total_rows, so this never exceeds the checked total size.
        self.limit = self.stop_row as usize * self.stride;
    }

    #[inline]
    fn is_stopped(&self) -> bool {
        self.stop_row < self.total_rows && self.watermark >= self.stop_row
    }

    /// True once a codec has produced every byte a short horizon needs. Codecs check
    /// this before decoding more input; a whole-block horizon must still read its trailer.
    #[inline]
    pub(crate) fn past_horizon(&self) -> bool {
        self.stop_row < self.total_rows && self.written >= self.limit
    }

    fn finish(&self) -> Result<u32, FormatError> {
        if self.watermark < self.stop_row {
            return Err(FormatError::TruncatedBlock {
                decoded_rows: self.watermark,
                expected_rows: self.stop_row,
            });
        }
        Ok(self.watermark)
    }

    fn advance_watermark(&mut self) -> Result<u32, FormatError> {
        let spec = &self.spec;
        let stride = self.stride;
        if stride == 0 {
            return Ok(self.watermark);
        }
        // Never un-predict rows at or past the horizon, even if a codec wrote them.
        let completed_rows = ((self.written / stride) as u32).min(self.stop_row);
        if completed_rows > self.watermark {
            let spp = spec.samples_per_pixel as usize;
            match spec.predictor {
                Predictor::None => {}
                Predictor::HorizontalInt => {
                    for row in self.watermark..completed_rows {
                        let start = (row as usize) * stride;
                        let row_slice = &mut self.buf[start..start + stride];
                        undo_horizontal_predictor(
                            row_slice,
                            spec.sample_type,
                            spp,
                            spec.byte_order,
                        )?;
                    }
                }
                Predictor::FloatingPoint => {
                    for row in self.watermark..completed_rows {
                        let start = (row as usize) * stride;
                        let row_slice = &mut self.buf[start..start + stride];
                        undo_float_predictor(
                            row_slice,
                            &mut self.scratch,
                            spec.sample_type,
                            spp,
                            spec.byte_order,
                        )?;
                    }
                }
            }
            self.watermark = completed_rows;
        }
        Ok(self.watermark)
    }
}

// Predictor 3 with one channel is an inclusive scan of the row's bytes.
fn prefix_sum_bytes(input: &[u8], output: &mut [u8]) {
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let mut sum = 0u8;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (input, output, mut sum) = {
        use std::arch::aarch64::*;
        let (groups, tail) = input.as_chunks::<16>();
        let (dst, dst_tail) = output.as_chunks_mut::<16>();
        // SAFETY: NEON is enabled and each load and store spans a complete group.
        unsafe {
            let zero = vdupq_n_u8(0);
            let mut carry = zero;
            for (src, dst) in groups.iter().zip(dst) {
                let mut v = vld1q_u8(src.as_ptr());
                v = vaddq_u8(v, vextq_u8::<15>(zero, v));
                v = vaddq_u8(v, vextq_u8::<14>(zero, v));
                v = vaddq_u8(v, vextq_u8::<12>(zero, v));
                v = vaddq_u8(v, vextq_u8::<8>(zero, v));
                v = vaddq_u8(v, carry);
                vst1q_u8(dst.as_mut_ptr(), v);
                carry = vdupq_laneq_u8::<15>(v);
            }
            (tail, dst_tail, vgetq_lane_u8::<0>(carry))
        }
    };
    for (&delta, byte) in input.iter().zip(output) {
        sum = sum.wrapping_add(delta);
        *byte = sum;
    }
}

/// Reverse TIFF Predictor=3 (floating-point horizontal byte-plane differencing) per row.
pub fn undo_float_predictor(
    row: &mut [u8],
    scratch: &mut [u8],
    sample_type: SampleType,
    spp: usize,
    byte_order: ByteOrder,
) -> Result<(), FormatError> {
    let bps = sample_type.bytes_per_sample();
    if bps < 2 || row.len() % bps != 0 || scratch.len() < row.len() {
        return Err(FormatError::UnsupportedCodec {
            compression: Compression::Deflate,
            predictor: Predictor::FloatingPoint,
            sample_type,
        });
    }
    let scratch = &mut scratch[..row.len()];
    if spp == 1 {
        prefix_sum_bytes(row, scratch);
    } else {
        scratch.copy_from_slice(row);
        for i in spp..scratch.len() {
            scratch[i] = scratch[i].wrapping_add(scratch[i - spp]);
        }
    }

    // TIFF stores planes MSB first. Hand the unshuffler planes in output byte order.
    let count = row.len() / bps;
    let plane = |b: usize| {
        let b = if byte_order == ByteOrder::Little {
            bps - 1 - b
        } else {
            b
        };
        &scratch[b * count..(b + 1) * count]
    };
    use cogzilla_codec::unshuffle::{unshuffle_planes_2, unshuffle_planes_4, unshuffle_planes_8};
    match bps {
        2 => unshuffle_planes_2(plane(0), plane(1), row),
        4 => unshuffle_planes_4(plane(0), plane(1), plane(2), plane(3), row),
        8 => unshuffle_planes_8(std::array::from_fn(plane), row),
        _ => {
            for (i, sample) in row.chunks_exact_mut(bps).enumerate() {
                for (b, byte) in sample.iter_mut().enumerate() {
                    *byte = plane(b)[i];
                }
            }
        }
    }
    Ok(())
}

/// Reverse TIFF Predictor=2 (horizontal differencing) in-place on a single decoded row.
pub fn undo_horizontal_predictor(
    row: &mut [u8],
    sample_type: SampleType,
    spp: usize,
    byte_order: ByteOrder,
) -> Result<(), FormatError> {
    match sample_type {
        SampleType::Uint8 | SampleType::Int8 => {
            for i in spp..row.len() {
                row[i] = row[i].wrapping_add(row[i - spp]);
            }
        }
        SampleType::Uint16 | SampleType::Int16 => {
            let step = spp * 2;
            let mut i = step;
            while i + 1 < row.len() {
                let prev = match byte_order {
                    ByteOrder::Little => u16::from_le_bytes([row[i - step], row[i - step + 1]]),
                    ByteOrder::Big => u16::from_be_bytes([row[i - step], row[i - step + 1]]),
                };
                let cur = match byte_order {
                    ByteOrder::Little => u16::from_le_bytes([row[i], row[i + 1]]),
                    ByteOrder::Big => u16::from_be_bytes([row[i], row[i + 1]]),
                };
                let sum = cur.wrapping_add(prev);
                let out = match byte_order {
                    ByteOrder::Little => sum.to_le_bytes(),
                    ByteOrder::Big => sum.to_be_bytes(),
                };
                row[i] = out[0];
                row[i + 1] = out[1];
                i += 2;
            }
        }
        SampleType::Uint32 | SampleType::Int32 | SampleType::Float32 => {
            let step = spp * 4;
            let mut i = step;
            while i + 3 < row.len() {
                let prev = match byte_order {
                    ByteOrder::Little => u32::from_le_bytes([
                        row[i - step],
                        row[i - step + 1],
                        row[i - step + 2],
                        row[i - step + 3],
                    ]),
                    ByteOrder::Big => u32::from_be_bytes([
                        row[i - step],
                        row[i - step + 1],
                        row[i - step + 2],
                        row[i - step + 3],
                    ]),
                };
                let cur = match byte_order {
                    ByteOrder::Little => {
                        u32::from_le_bytes([row[i], row[i + 1], row[i + 2], row[i + 3]])
                    }
                    ByteOrder::Big => {
                        u32::from_be_bytes([row[i], row[i + 1], row[i + 2], row[i + 3]])
                    }
                };
                let sum = cur.wrapping_add(prev);
                let out = match byte_order {
                    ByteOrder::Little => sum.to_le_bytes(),
                    ByteOrder::Big => sum.to_be_bytes(),
                };
                row[i..i + 4].copy_from_slice(&out);
                i += 4;
            }
        }
        _ => {
            return Err(FormatError::UnsupportedCodec {
                compression: Compression::Deflate,
                predictor: Predictor::HorizontalInt,
                sample_type,
            });
        }
    }
    Ok(())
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

#[cfg(test)]
mod stream_tests;

#[cfg(test)]
mod jpeg_tests {
    use super::*;

    fn make_dc_jpeg(width: u16, height: u16, comps: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let n_comp = comps.len() as u8;
        assert!(n_comp == 1 || n_comp == 3);
        let bx = (width as usize).div_ceil(8);
        let by = (height as usize).div_ceil(8);

        let mut dqt = vec![0xFF, 0xDB, 0x00, 67, 0x00];
        dqt.extend_from_slice(&[1u8; 64]);

        let mut dht_dc = vec![0xFF, 0xC4, 0x00, 31, 0x00];
        let mut dc_counts = [0u8; 16];
        dc_counts[3] = 12;
        dht_dc.extend_from_slice(&dc_counts);
        dht_dc.extend(0u8..12);

        let mut dht_ac = vec![0xFF, 0xC4, 0x00, 20, 0x10];
        let mut ac_counts = [0u8; 16];
        ac_counts[0] = 1;
        dht_ac.extend_from_slice(&ac_counts);
        dht_ac.push(0x00);

        let sof_len = (8 + 3 * n_comp as u16).to_be_bytes();
        let mut sof = vec![0xFF, 0xC0, sof_len[0], sof_len[1], 8];
        sof.extend_from_slice(&height.to_be_bytes());
        sof.extend_from_slice(&width.to_be_bytes());
        sof.push(n_comp);
        for c in 0..n_comp {
            sof.extend_from_slice(&[c + 1, 0x11, 0x00]);
        }

        let sos_len = (6 + 2 * n_comp as u16).to_be_bytes();
        let mut sos = vec![0xFF, 0xDA, sos_len[0], sos_len[1], n_comp];
        for c in 0..n_comp {
            sos.extend_from_slice(&[c + 1, 0x00]);
        }
        sos.extend_from_slice(&[0x00, 0x3F, 0x00]);

        let mut bits = Vec::new();
        let mut bit_buf = 0u32;
        let mut bit_cnt = 0u8;
        let mut push_bits = |val: u32, len: u8| {
            bit_buf = (bit_buf << len) | (val & ((1u32 << len) - 1));
            bit_cnt += len;
            while bit_cnt >= 8 {
                bit_cnt -= 8;
                let byte = ((bit_buf >> bit_cnt) & 0xFF) as u8;
                bits.push(byte);
                if byte == 0xFF {
                    bits.push(0x00);
                }
            }
        };

        let mut prev_dc = [0i32; 3];
        for _ in 0..(bx * by) {
            for (c, &val) in comps.iter().enumerate() {
                let dc = (val as i32 - 128) * 8;
                let diff = dc - prev_dc[c];
                prev_dc[c] = dc;
                if diff == 0 {
                    push_bits(0, 4);
                } else {
                    let abs = diff.unsigned_abs();
                    let cat = (32 - abs.leading_zeros()) as u8;
                    push_bits(cat as u32, 4);
                    let mag = if diff > 0 {
                        diff as u32
                    } else {
                        ((1i32 << cat) - 1 + diff) as u32
                    };
                    push_bits(mag, cat);
                }
                push_bits(0, 1);
            }
        }
        drop(push_bits);
        if bit_cnt > 0 {
            let pad = 8 - bit_cnt;
            let byte = (((bit_buf << pad) | ((1u32 << pad) - 1)) & 0xFF) as u8;
            bits.push(byte);
            if byte == 0xFF {
                bits.push(0x00);
            }
        }

        let mut standalone = vec![0xFF, 0xD8];
        standalone.extend_from_slice(&dqt);
        standalone.extend_from_slice(&dht_dc);
        standalone.extend_from_slice(&dht_ac);
        standalone.extend_from_slice(&sof);
        standalone.extend_from_slice(&sos);
        standalone.extend_from_slice(&bits);
        standalone.extend_from_slice(&[0xFF, 0xD9]);

        let mut tables = vec![0xFF, 0xD8];
        tables.extend_from_slice(&dqt);
        tables.extend_from_slice(&dht_dc);
        tables.extend_from_slice(&dht_ac);
        tables.extend_from_slice(&[0xFF, 0xD9]);

        let mut abbrev = vec![0xFF, 0xD8];
        abbrev.extend_from_slice(&sof);
        abbrev.extend_from_slice(&sos);
        abbrev.extend_from_slice(&bits);
        abbrev.extend_from_slice(&[0xFF, 0xD9]);

        (standalone, tables, abbrev)
    }

    #[test]
    fn jpeg_1band_grayscale_with_and_without_tables() {
        let (standalone, tables, abbrev) = make_dc_jpeg(16, 16, &[180]);
        let spec = BlockSpec {
            width: 16,
            height: 16,
            depth: 1,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jpeg,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            nodata: None,
        };

        for (payload, jt) in [
            (standalone.as_slice(), None),
            (abbrev.as_slice(), Some(tables.as_slice())),
        ] {
            let mut dec =
                StreamBlockDecoder::with_buffer_and_jpeg_tables(spec, Vec::new(), jt).unwrap();
            let mid = payload.len() / 2;
            assert_eq!(dec.push_bytes(&payload[..mid]).unwrap(), 0);
            assert_eq!(dec.push_bytes(&payload[mid..]).unwrap(), 0);
            assert_eq!(dec.finish().unwrap(), 16);
            for row in 0..16 {
                let bytes = dec.row_bytes(row);
                assert_eq!(bytes.len(), 16);
                assert!(bytes.iter().all(|&v| v.abs_diff(180) <= 1));
            }
        }
    }

    #[test]
    fn jpeg_3band_ycbcr_rgb_with_and_without_tables() {
        let (standalone, tables, abbrev) = make_dc_jpeg(16, 16, &[128, 128, 200]);
        let spec = BlockSpec {
            width: 16,
            height: 16,
            depth: 1,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 3,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jpeg,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 6,
            nodata: None,
        };

        for (payload, jt) in [
            (standalone.as_slice(), None),
            (abbrev.as_slice(), Some(tables.as_slice())),
        ] {
            let mut dec =
                StreamBlockDecoder::with_buffer_and_jpeg_tables(spec, Vec::new(), jt).unwrap();
            assert_eq!(dec.push_bytes(payload).unwrap(), 0);
            assert_eq!(dec.finish().unwrap(), 16);
            let row = dec.row_bytes(0);
            assert_eq!(row.len(), 16 * 3);
            for px in row.chunks_exact(3) {
                assert!(px[0].abs_diff(229) <= 2, "R={}", px[0]);
                assert!(px[1].abs_diff(77) <= 2, "G={}", px[1]);
                assert!(px[2].abs_diff(128) <= 2, "B={}", px[2]);
            }
        }
    }
}
