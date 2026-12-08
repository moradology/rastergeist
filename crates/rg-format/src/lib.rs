//! Sans-IO COG/TIFF metadata parsing (via `cogzilla-tiff`) and push-incremental
//! `BlockDecoder` implementations with monotone row watermarks.

use cogzilla_codec::{ByteOrder, Compression, PlanarConfig, Predictor};
use cogzilla_raster::SampleType;
use cogzilla_tiff::{CogIndex, IfdMeta, SparseParseResult, TileLocation, parse_cog_sparse_batch};
use flate2::{Decompress, FlushDecompress, Status};
use thiserror::Error;

pub use cogzilla_codec::{ByteOrder as TiffByteOrder, Compression as TiffCompression, Predictor as TiffPredictor};
pub use cogzilla_tiff::{CogIndex as TiffIndex, IfdMeta as TiffIfdMeta, TileLocation as TiffTileLocation};

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("TIFF metadata error: {0}")]
    Tiff(#[from] cogzilla_tiff::TiffError),
    #[error("codec error: {0}")]
    Codec(#[from] cogzilla_codec::CodecError),
    #[error("DEFLATE decompression error: {0}")]
    Deflate(#[from] flate2::DecompressError),
    #[error("unsupported streaming codec configuration: compression={compression:?}, predictor={predictor:?}, sample_type={sample_type:?}")]
    UnsupportedCodec {
        compression: Compression,
        predictor: Predictor,
        sample_type: SampleType,
    },
    #[error("truncated compressed block: decoded {decoded_rows}/{expected_rows} rows")]
    TruncatedBlock { decoded_rows: u32, expected_rows: u32 },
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
    pub fn poll_parse(&mut self, initial_probe_bytes: u64) -> Result<SparseParseResult, FormatError> {
        if self.chunks.is_empty() && !self.initial_probe_requested {
            self.initial_probe_requested = true;
            return Ok(SparseParseResult::NeedsRanges(vec![(0, initial_probe_bytes)]));
        }
        Ok(parse_cog_sparse_batch(&self.chunks)?)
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
            byte_order: ifd.layout.byte_order,
            nodata,
        }
    }

    #[inline]
    pub fn bytes_per_sample(&self) -> usize {
        self.sample_type.bytes_per_sample()
    }

    #[inline]
    pub fn row_stride_bytes(&self) -> usize {
        (self.width as usize) * (self.samples_per_pixel as usize) * self.bytes_per_sample()
    }

    #[inline]
    pub fn total_decoded_bytes(&self) -> usize {
        self.row_stride_bytes() * (self.height as usize)
    }
}

/// Push-incremental block decoder with a **monotone row watermark**.
///
/// As arbitrary network byte chunks arrive, `push_bytes` advances `watermark` (number of
/// fully decoded, predictor-reversed rows available in `decoded_bytes`).
/// - Streaming codecs (Uncompressed, DEFLATE + predictor 1/2) advance `watermark` mid-block.
/// - Whole-block codecs jump `watermark` from `0` to `height` on `finish()`.
pub enum StreamBlockDecoder {
    Uncompressed(UncompressedDecoder),
    Deflate(DeflateDecoder),
    Zstd(ZstdDecoder),
    Lzw(LzwBlockDecoder),
}

impl StreamBlockDecoder {
    /// Create a streaming decoder for `spec`, using a pre-allocated output buffer (or allocating one).
    pub fn new(spec: BlockSpec) -> Result<Self, FormatError> {
        let total = spec.total_decoded_bytes();
        let buf = vec![0u8; total];
        Self::with_buffer(spec, buf)
    }

    pub fn with_buffer(spec: BlockSpec, mut buf: Vec<u8>) -> Result<Self, FormatError> {
        let total = spec.total_decoded_bytes();
        buf.resize(total, 0);
        match spec.compression {
            Compression::None => Ok(Self::Uncompressed(UncompressedDecoder {
                spec,
                buf,
                written: 0,
                watermark: 0,
            })),
            Compression::Deflate => Ok(Self::Deflate(DeflateDecoder {
                spec,
                decompressor: Decompress::new(true),
                buf,
                written: 0,
                watermark: 0,
            })),
            Compression::Zstd => Ok(Self::Zstd(ZstdDecoder {
                spec,
                compressed: Vec::new(),
                buf,
                watermark: 0,
            })),
            Compression::Lzw => Ok(Self::Lzw(LzwBlockDecoder {
                spec,
                compressed: Vec::new(),
                buf,
                watermark: 0,
            })),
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
        match self {
            Self::Uncompressed(d) => d.push_bytes(input),
            Self::Deflate(d) => d.push_bytes(input),
            Self::Zstd(d) => d.push_bytes(input),
            Self::Lzw(d) => d.push_bytes(input),
        }
    }

    /// Signal end-of-block bytes and validate all rows were decoded.
    pub fn finish(&mut self) -> Result<u32, FormatError> {
        match self {
            Self::Uncompressed(d) => d.finish(),
            Self::Deflate(d) => d.finish(),
            Self::Zstd(d) => d.finish(),
            Self::Lzw(d) => d.finish(),
        }
    }

    #[inline]
    pub fn watermark(&self) -> u32 {
        match self {
            Self::Uncompressed(d) => d.watermark,
            Self::Deflate(d) => d.watermark,
            Self::Zstd(d) => d.watermark,
            Self::Lzw(d) => d.watermark,
        }
    }

    #[inline]
    pub fn spec(&self) -> BlockSpec {
        match self {
            Self::Uncompressed(d) => d.spec,
            Self::Deflate(d) => d.spec,
            Self::Zstd(d) => d.spec,
            Self::Lzw(d) => d.spec,
        }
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
        let stride = self.spec().row_stride_bytes();
        let buf = match self {
            Self::Uncompressed(d) => &d.buf,
            Self::Deflate(d) => &d.buf,
            Self::Zstd(d) => &d.buf,
            Self::Lzw(d) => &d.buf,
        };
        &buf[rows.start as usize * stride..rows.end as usize * stride]
    }

    /// Consume the decoder and take ownership of the decoded byte buffer.
    pub fn into_buffer(self) -> Vec<u8> {
        match self {
            Self::Uncompressed(d) => d.buf,
            Self::Deflate(d) => d.buf,
            Self::Zstd(d) => d.buf,
            Self::Lzw(d) => d.buf,
        }
    }
}

pub struct UncompressedDecoder {
    spec: BlockSpec,
    buf: Vec<u8>,
    written: usize,
    watermark: u32,
}

impl UncompressedDecoder {
    fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        let remaining = self.buf.len().saturating_sub(self.written);
        let to_copy = input.len().min(remaining);
        self.buf[self.written..self.written + to_copy].copy_from_slice(&input[..to_copy]);
        self.written += to_copy;
        advance_watermark(&self.spec, &mut self.buf, self.written, &mut self.watermark)?;
        Ok(self.watermark)
    }

    fn finish(&mut self) -> Result<u32, FormatError> {
        if self.watermark < self.spec.height {
            return Err(FormatError::TruncatedBlock {
                decoded_rows: self.watermark,
                expected_rows: self.spec.height,
            });
        }
        Ok(self.watermark)
    }
}

pub struct DeflateDecoder {
    spec: BlockSpec,
    decompressor: Decompress,
    buf: Vec<u8>,
    written: usize,
    watermark: u32,
}

impl DeflateDecoder {
    fn push_bytes(&mut self, mut input: &[u8]) -> Result<u32, FormatError> {
        while !input.is_empty() && self.written < self.buf.len() {
            let before_in = self.decompressor.total_in();
            let before_out = self.decompressor.total_out();
            let status = self.decompressor.decompress(
                input,
                &mut self.buf[self.written..],
                FlushDecompress::None,
            )?;
            let consumed = (self.decompressor.total_in() - before_in) as usize;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            input = &input[consumed..];
            self.written += produced;
            if produced > 0 {
                advance_watermark(&self.spec, &mut self.buf, self.written, &mut self.watermark)?;
            }
            if status == Status::StreamEnd || (consumed == 0 && produced == 0) {
                break;
            }
        }
        Ok(self.watermark)
    }

    fn finish(&mut self) -> Result<u32, FormatError> {
        if self.written < self.buf.len() {
            let before_out = self.decompressor.total_out();
            let _ = self.decompressor.decompress(
                &[],
                &mut self.buf[self.written..],
                FlushDecompress::Finish,
            )?;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            self.written += produced;
            if produced > 0 {
                advance_watermark(&self.spec, &mut self.buf, self.written, &mut self.watermark)?;
            }
        }
        if self.watermark < self.spec.height {
            return Err(FormatError::TruncatedBlock {
                decoded_rows: self.watermark,
                expected_rows: self.spec.height,
            });
        }
        Ok(self.watermark)
    }
}

pub struct ZstdDecoder {
    spec: BlockSpec,
    compressed: Vec<u8>,
    buf: Vec<u8>,
    watermark: u32,
}

impl ZstdDecoder {
    fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        self.compressed.extend_from_slice(input);
        Ok(self.watermark)
    }

    fn finish(&mut self) -> Result<u32, FormatError> {
        let written = cogzilla_codec::zstd_into(&self.compressed, &mut self.buf)?;
        self.compressed.clear();
        self.compressed.shrink_to_fit();
        advance_watermark(&self.spec, &mut self.buf, written, &mut self.watermark)?;
        if self.watermark < self.spec.height {
            return Err(FormatError::TruncatedBlock {
                decoded_rows: self.watermark,
                expected_rows: self.spec.height,
            });
        }
        Ok(self.watermark)
    }
}

pub struct LzwBlockDecoder {
    spec: BlockSpec,
    compressed: Vec<u8>,
    buf: Vec<u8>,
    watermark: u32,
}

impl LzwBlockDecoder {
    fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        self.compressed.extend_from_slice(input);
        Ok(self.watermark)
    }

    fn finish(&mut self) -> Result<u32, FormatError> {
        thread_local! {
            static DEC: std::cell::RefCell<Box<cogzilla_codec::lzw::LzwDecoder>> =
                std::cell::RefCell::new(Box::new(cogzilla_codec::lzw::LzwDecoder::new()));
        }
        let written = DEC.with(|cell| {
            let mut dec = cell.borrow_mut();
            dec.decode(&self.compressed, &mut self.buf)
        })?;
        self.compressed.clear();
        self.compressed.shrink_to_fit();
        advance_watermark(&self.spec, &mut self.buf, written, &mut self.watermark)?;
        if self.watermark < self.spec.height {
            return Err(FormatError::TruncatedBlock {
                decoded_rows: self.watermark,
                expected_rows: self.spec.height,
            });
        }
        Ok(self.watermark)
    }
}

/// Undo TIFF Predictor=2 (horizontal int) or Predictor=3 (floating-point) on newly completed rows.
fn advance_watermark(
    spec: &BlockSpec,
    buf: &mut [u8],
    written: usize,
    watermark: &mut u32,
) -> Result<(), FormatError> {
    let stride = spec.row_stride_bytes();
    if stride == 0 {
        return Ok(());
    }
    let completed_rows = ((written / stride) as u32).min(spec.height);
    if completed_rows > *watermark {
        let spp = spec.samples_per_pixel as usize;
        match spec.predictor {
            Predictor::None => {}
            Predictor::HorizontalInt => {
                for row in *watermark..completed_rows {
                    let start = (row as usize) * stride;
                    let row_slice = &mut buf[start..start + stride];
                    undo_horizontal_predictor(row_slice, spec.sample_type, spp, spec.byte_order)?;
                }
            }
            Predictor::FloatingPoint => {
                let mut scratch = vec![0u8; stride];
                for row in *watermark..completed_rows {
                    let start = (row as usize) * stride;
                    let row_slice = &mut buf[start..start + stride];
                    undo_float_predictor(
                        row_slice,
                        &mut scratch,
                        spec.sample_type,
                        spp,
                        spec.byte_order,
                    )?;
                }
            }
        }
        *watermark = completed_rows;
    }
    Ok(())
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
    if bps < 2 || row.len() % bps != 0 {
        return Err(FormatError::UnsupportedCodec {
            compression: Compression::Deflate,
            predictor: Predictor::FloatingPoint,
            sample_type,
        });
    }
    // Step 1: horizontal byte-level prefix sum with stride `spp`.
    for i in spp..row.len() {
        row[i] = row[i].wrapping_add(row[i - spp]);
    }
    // Step 2: de-interleave byte planes (stored MSB-first in TIFF Tech Note 3).
    let count = row.len() / bps;
    scratch[..row.len()].copy_from_slice(row);
    match byte_order {
        ByteOrder::Little => {
            for i in 0..count {
                for b in 0..bps {
                    row[i * bps + (bps - 1 - b)] = scratch[b * count + i];
                }
            }
        }
        ByteOrder::Big => {
            for i in 0..count {
                for b in 0..bps {
                    row[i * bps + b] = scratch[b * count + i];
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
                    ByteOrder::Little => u32::from_le_bytes([row[i], row[i + 1], row[i + 2], row[i + 3]]),
                    ByteOrder::Big => u32::from_be_bytes([row[i], row[i + 1], row[i + 2], row[i + 3]]),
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
    if len == 0 {
        None
    } else {
        Some((offset, len))
    }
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
