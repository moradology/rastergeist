use cogzilla_codec::Predictor;

use crate::predictor::{undo_float_predictor, undo_horizontal_predictor};
use crate::{BlockSpec, FormatError};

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
    Horizontal,
    Float { scratch: Box<[u8]> },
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
        let predictor = match spec.predictor {
            Predictor::None => PredictorState::None,
            Predictor::HorizontalInt => PredictorState::Horizontal,
            Predictor::FloatingPoint => {
                // An empty block never completes a row, whatever its stride.
                let len = if total == 0 { 0 } else { stride };
                let mut scratch = Vec::new();
                scratch
                    .try_reserve_exact(len)
                    .map_err(|_| FormatError::BlockTooLarge)?;
                scratch.resize(len, 0);
                PredictorState::Float {
                    scratch: scratch.into_boxed_slice(),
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
            let spec = self.spec;
            let spp = spec.samples_per_pixel as usize;
            let rows = self.watermark as usize * self.stride..completed as usize * self.stride;
            let rows = self.buf[rows.start - self.base..rows.end - self.base]
                .chunks_exact_mut(self.stride);
            match &mut self.predictor {
                PredictorState::None => {}
                PredictorState::Horizontal => {
                    for row in rows {
                        undo_horizontal_predictor(
                            row,
                            spec.sample_type,
                            spp,
                            spec.byte_order,
                            spec.compression,
                        )?;
                    }
                }
                PredictorState::Float { scratch } => {
                    for row in rows {
                        undo_float_predictor(
                            row,
                            scratch,
                            spec.sample_type,
                            spp,
                            spec.byte_order,
                            spec.compression,
                        )?;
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
        for y in (0..self.height as usize).rev() {
            for x in (0..width).rev() {
                let packed = self.buf[y * self.stride + x / 8];
                self.buf[y * width + x] = if packed & (0x80 >> (x % 8)) != 0 {
                    255
                } else {
                    0
                };
            }
        }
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
