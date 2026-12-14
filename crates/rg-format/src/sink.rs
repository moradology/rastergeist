use cogzilla_codec::{Compression, Predictor};
use cogzilla_raster::SampleType;
use rg_core::ByteOrder;

use crate::{BlockSpec, FormatError};

#[inline]
fn deltiff_byte_order(order: ByteOrder) -> deltiff::ByteOrder {
    match order {
        ByteOrder::Little => deltiff::ByteOrder::Little,
        ByteOrder::Big => deltiff::ByteOrder::Big,
    }
}

pub(crate) fn supports_predictor(predictor: Predictor, sample_type: SampleType) -> bool {
    match predictor {
        Predictor::None => true,
        Predictor::HorizontalInt => matches!(
            sample_type,
            SampleType::Uint8
                | SampleType::Int8
                | SampleType::Uint16
                | SampleType::Int16
                | SampleType::Uint32
                | SampleType::Int32
                | SampleType::Float32
        ),
        Predictor::FloatingPoint => sample_type.bytes_per_sample() >= 2,
    }
}

/// Generic Predictor=3 reversal for sample widths not covered by `deltiff::FloatWidth`
/// (such as 16-byte `CFloat64`).
fn undo_float_predictor_generic(
    row: &mut [u8],
    scratch: &mut [u8],
    bps: usize,
    spp: usize,
    byte_order: ByteOrder,
) {
    let scratch = &mut scratch[..row.len()];
    scratch.copy_from_slice(row);
    for i in spp..scratch.len() {
        scratch[i] = scratch[i].wrapping_add(scratch[i - spp]);
    }
    let count = row.len() / bps;
    for (i, sample) in row.chunks_exact_mut(bps).enumerate() {
        for (b, byte) in sample.iter_mut().enumerate() {
            let plane = if byte_order == ByteOrder::Little {
                bps - 1 - b
            } else {
                b
            };
            *byte = scratch[plane * count + i];
        }
    }
}

/// Reverse TIFF Predictor=3 (floating-point horizontal byte-plane differencing) per row.
///
/// # Panics
/// If `scratch` is shorter than `row`.
pub fn undo_float_predictor(
    row: &mut [u8],
    scratch: &mut [u8],
    sample_type: SampleType,
    spp: usize,
    byte_order: ByteOrder,
    compression: Compression,
) -> Result<(), FormatError> {
    let bps = sample_type.bytes_per_sample();
    if bps < 2 || row.len() % bps != 0 {
        return Err(FormatError::UnsupportedCodec {
            compression,
            predictor: Predictor::FloatingPoint,
            sample_type,
        });
    }
    assert!(scratch.len() >= row.len(), "scratch shorter than row");
    if row.is_empty() || spp == 0 {
        return Ok(());
    }
    if let Some(float_width) = deltiff::FloatWidth::from_bytes(bps) {
        let samples = row.len() / bps;
        if samples % spp != 0 {
            return Err(FormatError::UnsupportedCodec {
                compression,
                predictor: Predictor::FloatingPoint,
                sample_type,
            });
        }
        let layout =
            deltiff::Layout::row(samples / spp, spp).map_err(|_| FormatError::BlockTooLarge)?;
        deltiff::predictor3::ChunkyRowCodec::new(
            layout,
            float_width,
            deltiff_byte_order(byte_order),
        )
        .decode_row_in_place(row, &mut scratch[..row.len()])
        .map_err(|_| FormatError::BlockTooLarge)?;
    } else {
        undo_float_predictor_generic(row, scratch, bps, spp, byte_order);
    }
    Ok(())
}

/// Reverse TIFF Predictor=2 (horizontal differencing) in-place on a single decoded row.
pub fn undo_horizontal_predictor(
    row: &mut [u8],
    sample_type: SampleType,
    spp: usize,
    byte_order: ByteOrder,
    compression: Compression,
) -> Result<(), FormatError> {
    if !supports_predictor(Predictor::HorizontalInt, sample_type) {
        return Err(FormatError::UnsupportedCodec {
            compression,
            predictor: Predictor::HorizontalInt,
            sample_type,
        });
    }
    let bps = sample_type.bytes_per_sample();
    let Some(sample_width) = deltiff::SampleWidth::from_bytes(bps) else {
        return Err(FormatError::UnsupportedCodec {
            compression,
            predictor: Predictor::HorizontalInt,
            sample_type,
        });
    };
    if row.is_empty() || spp == 0 {
        return Ok(());
    }
    let width = (row.len() / bps) / spp;
    if width > 0 {
        let layout = deltiff::Layout::row(width, spp).map_err(|_| FormatError::BlockTooLarge)?;
        deltiff::predictor2::RowCodec::new(layout, sample_width, deltiff_byte_order(byte_order))
            .decode_row_in_place(row)
            .map_err(|_| FormatError::BlockTooLarge)?;
    }
    Ok(())
}

/// Storage retained for decoded, predictor-reversed rows.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SinkMode {
    #[default]
    Full,
    /// At most this many rows can be outstanding before the producer must pause.
    Window { rows: u32 },
}

/// Predictor reversal applied to each row as it completes.
pub(crate) enum PredictorState {
    None,
    Horizontal(deltiff::predictor2::RowCodec),
    Float {
        codec: deltiff::predictor3::ChunkyRowCodec,
        scratch: Box<[u8]>,
    },
    /// Generic Predictor=3 fallback for sample widths outside `deltiff::FloatWidth`
    /// (e.g. 16-byte `CFloat64`).
    FloatGeneric {
        scratch: Box<[u8]>,
    },
}

/// A completely decoded, predictor-reversed block.
#[derive(Debug)]
pub struct DecodedBlock {
    pub spec: BlockSpec,
    /// `height` rows of `stride` bytes each.
    pub buf: Vec<u8>,
    pub stride: usize,
    pub height: u32,
    /// Rows actually decoded and predictor-reversed: `height`, or the row horizon of an
    /// early-stopped block. Bytes past `rows * stride` are unspecified and must never be read.
    pub rows: u32,
}

impl DecodedBlock {
    /// Borrow row `row` (`row < height`).
    #[inline]
    pub fn row_bytes(&self, row: u32) -> &[u8] {
        self.rows_bytes(row..row + 1)
    }

    /// Rows from one plane. Interleaved blocks retain their pixel stride.
    pub fn plane_rows_bytes(&self, plane: u16, rows: std::ops::Range<u32>) -> &[u8] {
        assert!(rows.end <= self.rows);
        match self.spec.layout {
            crate::SampleLayout::PlaneSequential { .. } => {
                &self.buf[self.spec.plane_range(plane, rows)]
            }
            crate::SampleLayout::Interleaved { .. } => self.rows_bytes(rows),
        }
    }

    /// Borrow consecutive storage rows. Use plane_rows_bytes for plane-major data.
    #[inline]
    pub fn rows_bytes(&self, rows: std::ops::Range<u32>) -> &[u8] {
        assert!(rows.end <= self.rows, "rows past the decoded horizon");
        &self.buf[rows.start as usize * self.stride..rows.end as usize * self.stride]
    }
}

/// Destination for one decoded block. Codecs write into `spare()` and `commit`
/// what they produced; completed rows are then reversed in place and published
/// through the monotone watermark.
pub(crate) struct RowSink {
    buf: Vec<u8>,
    mode: SinkMode,
    /// Absolute byte offset represented by buf[0]. Reclaimed only when writing needs it.
    base: usize,
    acked: u32,
    stride: usize,
    height: u32,
    written: usize,
    watermark: u32,
    /// Row horizon, `<= height`. Rows at or past it are never published.
    stop_row: u32,
    /// `stop_row * stride + trailer`: codecs never produce output past this byte.
    limit: usize,
    /// Trailing checksum bytes carried inside a compressed Zarr stream (0 or 4).
    trailer: usize,
    predictor: PredictorState,
    spec: BlockSpec,
}

impl RowSink {
    pub(crate) fn new(
        spec: BlockSpec,
        mut buf: Vec<u8>,
        mode: SinkMode,
    ) -> Result<Self, FormatError> {
        let trailer = if spec
            .zarr_codec
            .is_some_and(|c| c.crc32c == crate::zarr::Crc32c::Inner)
        {
            4
        } else {
            0
        };
        let total = spec
            .total_decoded_bytes()?
            .checked_add(trailer)
            .ok_or(FormatError::BlockTooLarge)?;
        // Reserve one expanded byte per mask texel. Before finalization the codec
        // uses only the packed prefix of that same allocation for its byte history.
        let stride = if spec.packed_mask() {
            spec.width.div_ceil(8) as usize
        } else {
            spec.row_stride_bytes()?
        };
        let retained = match mode {
            SinkMode::Full => total,
            SinkMode::Window { rows: 0 } => return Err(FormatError::InvalidWindow),
            SinkMode::Window { rows } => (rows.min(spec.height) as usize) * stride,
        };
        if matches!(mode, SinkMode::Window { .. }) && buf.capacity() > retained {
            buf = Vec::new();
        }
        buf.try_reserve_exact(retained.saturating_sub(buf.len()))
            .map_err(|_| FormatError::BlockTooLarge)?;
        buf.resize(retained, 0);
        let predictor = if total == 0 {
            // An empty block never completes a row, whatever its stride.
            PredictorState::None
        } else {
            let spp = spec.samples_per_pixel as usize;
            let order = deltiff_byte_order(spec.byte_order);
            match spec.predictor {
                Predictor::None => PredictorState::None,
                Predictor::HorizontalInt => {
                    let width = deltiff::SampleWidth::from_bytes(spec.bytes_per_sample()).ok_or(
                        FormatError::UnsupportedCodec {
                            compression: spec.compression,
                            predictor: spec.predictor,
                            sample_type: spec.sample_type,
                        },
                    )?;
                    let layout = deltiff::Layout::row(spec.width as usize, spp)
                        .map_err(|_| FormatError::BlockTooLarge)?;
                    PredictorState::Horizontal(deltiff::predictor2::RowCodec::new(
                        layout, width, order,
                    ))
                }
                Predictor::FloatingPoint => {
                    let bps = spec.bytes_per_sample();
                    if bps < 2 {
                        return Err(FormatError::UnsupportedCodec {
                            compression: spec.compression,
                            predictor: spec.predictor,
                            sample_type: spec.sample_type,
                        });
                    }
                    if let Some(width) = deltiff::FloatWidth::from_bytes(bps) {
                        let layout = deltiff::Layout::row(spec.width as usize, spp)
                            .map_err(|_| FormatError::BlockTooLarge)?;
                        let codec = deltiff::predictor3::ChunkyRowCodec::new(layout, width, order);
                        let mut scratch = Vec::new();
                        scratch
                            .try_reserve_exact(codec.scratch_len())
                            .map_err(|_| FormatError::BlockTooLarge)?;
                        scratch.resize(codec.scratch_len(), 0);
                        PredictorState::Float {
                            codec,
                            scratch: scratch.into_boxed_slice(),
                        }
                    } else {
                        let mut scratch = Vec::new();
                        scratch
                            .try_reserve_exact(stride)
                            .map_err(|_| FormatError::BlockTooLarge)?;
                        scratch.resize(stride, 0);
                        PredictorState::FloatGeneric {
                            scratch: scratch.into_boxed_slice(),
                        }
                    }
                }
            }
        };
        Ok(Self {
            buf,
            mode,
            base: 0,
            acked: 0,
            stride,
            height: spec.height,
            written: 0,
            watermark: 0,
            stop_row: spec.height,
            limit: if spec.packed_mask() {
                stride * spec.height as usize
            } else {
                total
            },
            trailer,
            predictor,
            spec,
        })
    }

    pub(crate) fn plane_rows(&self, plane: u16, rows: std::ops::Range<u32>) -> &[u8] {
        match self.spec.layout {
            crate::SampleLayout::PlaneSequential { .. } => {
                &self.buf[..self.written][self.spec.plane_range(plane, rows)]
            }
            crate::SampleLayout::Interleaved { .. } => self.rows(rows),
        }
    }

    pub(crate) fn complete_spatial_rows(&self) -> u32 {
        if let crate::SampleLayout::PlaneSequential { planes } = self.spec.layout {
            let stride = self.spec.width as usize * self.spec.bytes_per_sample();
            if stride == 0 || planes == 0 {
                return 0;
            }
            let first = (usize::from(planes) - 1) * self.height as usize;
            return (self.written / stride).saturating_sub(first) as u32;
        }
        self.watermark
    }

    pub(crate) fn into_buffer(self) -> Vec<u8> {
        self.buf
    }

    pub(crate) fn spec(&self) -> BlockSpec {
        self.spec
    }

    /// Size of the whole decoded block in bytes (including any inner checksum trailer).
    pub(crate) fn capacity(&self) -> usize {
        self.height as usize * self.stride + self.trailer
    }

    /// Remove the verified inner CRC32C trailer from the end of `buf`.
    pub(crate) fn strip_trailer(&mut self) {
        let payload = self.height as usize * self.stride;
        debug_assert_eq!(self.written, payload + self.trailer);
        self.written = payload;
        self.trailer = 0;
        self.limit = payload;
        self.buf.truncate(payload);
    }

    pub(crate) fn written(&self) -> usize {
        self.written
    }

    pub(crate) fn watermark(&self) -> u32 {
        self.watermark
    }

    pub(crate) fn stop_row(&self) -> u32 {
        self.stop_row
    }

    /// Set the horizon (`None` = whole block), clamped to the block height.
    pub(crate) fn set_stop_row(&mut self, stop_row: Option<u32>) {
        self.stop_row = stop_row.map_or(self.height, |r| r.min(self.height));
        self.limit = self.stop_row as usize * self.stride;
    }

    /// True when the horizon is short of the block height.
    #[inline]
    pub(crate) fn is_short(&self) -> bool {
        self.stop_row < self.height
    }

    /// True once the sink reached a horizon short of the block height.
    #[inline]
    pub(crate) fn is_stopped(&self) -> bool {
        self.is_short() && self.watermark >= self.stop_row
    }

    /// True once a codec has produced every byte a short horizon needs. A whole-block
    /// horizon must still read its trailer, so this is always false for it.
    #[inline]
    pub(crate) fn past_horizon(&self) -> bool {
        self.is_short() && self.written >= self.limit
    }

    /// Bytes still wanted before the horizon (whole block when there is no short horizon).
    #[inline]
    pub(crate) fn horizon_room(&self) -> usize {
        self.limit - self.written
    }

    pub(crate) fn is_window(&self) -> bool {
        matches!(self.mode, SinkMode::Window { .. })
    }

    pub(crate) fn exportable_rows(&self) -> std::ops::Range<u32> {
        self.acked..self.watermark
    }

    pub(crate) fn ack_rows(&mut self, upto: u32) {
        assert!(upto <= self.watermark, "acknowledged unpublished rows");
        if self.is_window() {
            self.acked = self.acked.max(upto);
        }
    }

    /// At the final horizon codecs may still consume trailers without more output room.
    pub(crate) fn window_full(&self) -> bool {
        self.is_window()
            && self.written < self.limit
            && self.written - self.acked as usize * self.stride == self.buf.len()
    }

    /// Keep the addressable arc of the ring contiguous for the borrowed strip API.
    /// A whole-window acknowledgement lets us rebase without moving any bytes.
    /// Partial acknowledgements move the live suffix only when the writer reaches the end.
    pub(crate) fn spare(&mut self) -> &mut [u8] {
        let mut pos = self.written - self.base;
        let acked = self.acked as usize * self.stride;
        if pos == self.buf.len() && acked > self.base {
            self.buf.copy_within(acked - self.base..pos, 0);
            self.base = acked;
            pos = self.written - acked;
        }
        let end = self.buf.len().min(self.limit - self.base);
        &mut self.buf[pos..end]
    }

    /// Move past `n` bytes written to `spare()` without publishing rows yet.
    /// For codecs that emit many short runs per push; follow with `commit`.
    #[inline]
    pub(crate) fn advance(&mut self, n: usize) {
        debug_assert!(n <= self.limit - self.written);
        self.written += n;
    }

    /// Accept `n` bytes written to `spare()`, reverse any rows they complete,
    /// and return the new watermark.
    pub(crate) fn commit(&mut self, n: usize) -> Result<u32, FormatError> {
        if n > self.limit - self.written {
            return Err(FormatError::BlockTooLarge);
        }
        self.written += n;
        if self.stride == 0 {
            return Ok(self.watermark);
        }
        // Never un-predict rows at or past the horizon.
        let completed = ((self.written / self.stride) as u32).min(self.stop_row);
        if completed > self.watermark {
            let rows = self.watermark as usize * self.stride..completed as usize * self.stride;
            let rows = self.buf[rows.start - self.base..rows.end - self.base]
                .chunks_exact_mut(self.stride);
            match &mut self.predictor {
                PredictorState::None => {}
                PredictorState::Horizontal(codec) => {
                    for row in rows {
                        debug_assert_eq!(row.len(), codec.row_bytes());
                        codec
                            .decode_row_in_place(row)
                            .map_err(|_| FormatError::BlockTooLarge)?;
                    }
                }
                PredictorState::Float { codec, scratch } => {
                    for row in rows {
                        debug_assert_eq!(row.len(), codec.row_bytes());
                        codec
                            .decode_row_in_place(row, scratch)
                            .map_err(|_| FormatError::BlockTooLarge)?;
                    }
                }
                PredictorState::FloatGeneric { scratch } => {
                    let bps = self.spec.bytes_per_sample();
                    let spp = self.spec.samples_per_pixel as usize;
                    let order = self.spec.byte_order;
                    for row in rows {
                        undo_float_predictor_generic(row, scratch, bps, spp, order);
                    }
                }
            }
            self.watermark = completed;
        }
        Ok(self.watermark)
    }

    /// Everything written so far, if it is still exactly what the codec wrote.
    /// `None` when a predictor rewrites completed rows in place.
    pub(crate) fn raw_history(&self) -> Option<&[u8]> {
        (!self.is_window() && matches!(self.predictor, PredictorState::None))
            .then(|| &self.buf[..self.written])
    }

    /// LZ77-style copy within `raw_history`: repeat its last `len` bytes and
    /// append `last`, without publishing. Returns `false`, writing nothing, if
    /// that would overrun the block. Only valid when `raw_history` is `Some`.
    ///
    /// Under a short horizon the repeat is cut exactly at the horizon instead.
    #[inline]
    pub(crate) fn repeat_tail(&mut self, len: usize, last: u8) -> bool {
        debug_assert!(self.raw_history().is_some_and(|h| h.len() >= len));
        let start = self.written;
        let room = self.limit - start;
        if len < room {
            self.buf.copy_within(start - len..start, start);
            self.buf[start + len] = last;
            self.written += len + 1;
            return true;
        }
        if !self.is_short() {
            return false;
        }
        // Cut at the horizon: `last`, and any tail of the repeat, are never needed.
        self.buf.copy_within(start - len..start - len + room, start);
        self.written += room;
        true
    }

    /// Validate that every row up to the horizon was decoded and hand it over.
    pub(crate) fn validate(&self) -> Result<(), FormatError> {
        if self.watermark < self.stop_row {
            return Err(FormatError::TruncatedBlock {
                decoded_rows: self.watermark,
                expected_rows: self.stop_row,
            });
        }
        Ok(())
    }

    /// Expand backward so previously unpacked pixels cannot clobber packed
    /// input. TIFF pads every row to a byte boundary, including odd edge widths.
    pub(crate) fn unpack_mask(&mut self) {
        debug_assert!(
            self.spec.packed_mask() && self.watermark == self.height && !self.is_window()
        );
        let width = self.spec.width as usize;
        expand(&mut self.buf, width, self.height as usize, self.stride);
        self.stride = width;
        self.limit = self.buf.len();
        self.written = self.limit;
    }

    pub(crate) fn finish(self) -> Result<DecodedBlock, FormatError> {
        self.validate()?;
        if self.is_window() {
            return Err(FormatError::InvalidWindow);
        }
        Ok(DecodedBlock {
            spec: self.spec,
            buf: self.buf,
            stride: self.stride,
            height: self.height,
            rows: self.watermark,
        })
    }

    /// Borrow consecutive published rows.
    pub(crate) fn rows(&self, rows: std::ops::Range<u32>) -> &[u8] {
        assert!(
            rows.start >= self.acked && rows.start <= rows.end && rows.end <= self.watermark,
            "rows outside the live decoded window"
        );
        &self.buf[rows.start as usize * self.stride - self.base
            ..rows.end as usize * self.stride - self.base]
    }
}

// Packed mask expansion is MSB first, independent of host byte order.
#[inline]
fn expand_byte(byte: u8) -> [u8; 8] {
    const BITS: u64 = 0x0102_0408_1020_4080;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    // Bias each isolated bit so a set bit reaches 0x80 without carrying.
    let biased = (u64::from_ne_bytes([byte; 8]) & BITS) + (HIGH - BITS);
    (((biased & HIGH) >> 7) * 255).to_le_bytes()
}

fn expand(buf: &mut [u8], width: usize, height: usize, stride: usize) {
    // The packed rows share the output allocation. Work backwards and read
    // every source byte for a group before overwriting any part of it.
    for y in (0..height).rev() {
        let src = y * stride;
        let dst = y * width;
        let mut n = width / 8;
        if width % 8 != 0 {
            let last = expand_byte(buf[src + n]);
            buf[dst + n * 8..dst + width].copy_from_slice(&last[..width % 8]);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        while n >= 2 {
            use core::arch::wasm32::*;
            n -= 2;
            let a = u8x16_splat(buf[src + n]);
            let b = u8x16_splat(buf[src + n + 1]);
            let pair = i64x2_shuffle::<0, 2>(a, b);
            let bits = u64x2_splat(0x0102_0408_1020_4080);
            let expanded = i8x16_eq(v128_and(pair, bits), bits);
            let out = &mut buf[dst + n * 8..dst + n * 8 + 16];
            // SAFETY: the slice bounds check guarantees 16 writable bytes.
            // v128_store permits unaligned addresses.
            unsafe { v128_store(out.as_mut_ptr().cast(), expanded) };
        }
        while n != 0 {
            n -= 1;
            let bytes = expand_byte(buf[src + n]);
            buf[dst + n * 8..dst + n * 8 + 8].copy_from_slice(&bytes);
        }
    }
}

#[cfg(test)]
mod mask_tests {
    use super::*;

    #[test]
    fn in_place_msb_rows_ignore_padding() {
        for width in [1usize, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257] {
            let stride = width.div_ceil(8);
            let height = 256;
            let packed: Vec<_> = (0..stride * height).map(|i| (i * 73) as u8).collect();
            let mut buf = vec![0xab; width * height];
            buf[..packed.len()].copy_from_slice(&packed);
            expand(&mut buf, width, height, stride);
            for (row, src) in buf.chunks_exact(width).zip(packed.chunks_exact(stride)) {
                for (x, &byte) in row.iter().enumerate() {
                    assert_eq!(byte, ((src[x / 8] >> (7 - x % 8)) & 1) * 255);
                }
            }
        }
    }
}
