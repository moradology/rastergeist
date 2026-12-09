use cogzilla_codec::Predictor;

use crate::predictor::{undo_float_predictor, undo_horizontal_predictor};
use crate::{BlockSpec, FormatError};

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
}

impl DecodedBlock {
    /// Borrow row `row` (`row < height`).
    #[inline]
    pub fn row_bytes(&self, row: u32) -> &[u8] {
        self.rows_bytes(row..row + 1)
    }

    /// Borrow consecutive rows.
    #[inline]
    pub fn rows_bytes(&self, rows: std::ops::Range<u32>) -> &[u8] {
        &self.buf[rows.start as usize * self.stride..rows.end as usize * self.stride]
    }
}

/// Destination for one decoded block. Codecs write into `spare()` and `commit`
/// what they produced; completed rows are then reversed in place and published
/// through the monotone watermark.
pub(crate) struct RowSink {
    buf: Vec<u8>,
    stride: usize,
    height: u32,
    written: usize,
    watermark: u32,
    predictor: PredictorState,
    spec: BlockSpec,
}

impl RowSink {
    pub(crate) fn new(spec: BlockSpec, mut buf: Vec<u8>) -> Result<Self, FormatError> {
        let total = spec.total_decoded_bytes()?;
        let stride = spec.row_stride_bytes()?;
        buf.try_reserve_exact(total.saturating_sub(buf.len()))
            .map_err(|_| FormatError::BlockTooLarge)?;
        buf.resize(total, 0);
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
            stride,
            height: spec.height,
            written: 0,
            watermark: 0,
            predictor,
            spec,
        })
    }

    pub(crate) fn spec(&self) -> BlockSpec {
        self.spec
    }

    pub(crate) fn stride(&self) -> usize {
        self.stride
    }

    /// Size of the whole decoded block in bytes.
    pub(crate) fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub(crate) fn written(&self) -> usize {
        self.written
    }

    pub(crate) fn watermark(&self) -> u32 {
        self.watermark
    }

    /// The not yet written tail of the block.
    pub(crate) fn spare(&mut self) -> &mut [u8] {
        &mut self.buf[self.written..]
    }

    /// Move past `n` bytes written to `spare()` without publishing rows yet.
    /// For codecs that emit many short runs per push; follow with `commit`.
    #[inline]
    pub(crate) fn advance(&mut self, n: usize) {
        debug_assert!(n <= self.buf.len() - self.written);
        self.written += n;
    }

    /// Accept `n` bytes written to `spare()`, reverse any rows they complete,
    /// and return the new watermark.
    pub(crate) fn commit(&mut self, n: usize) -> Result<u32, FormatError> {
        if n > self.buf.len() - self.written {
            return Err(FormatError::BlockTooLarge);
        }
        self.written += n;
        if self.stride == 0 {
            return Ok(self.watermark);
        }
        let completed = ((self.written / self.stride) as u32).min(self.height);
        if completed > self.watermark {
            let spec = self.spec;
            let spp = spec.samples_per_pixel as usize;
            let rows = self.watermark as usize * self.stride..completed as usize * self.stride;
            let rows = self.buf[rows].chunks_exact_mut(self.stride);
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
        matches!(self.predictor, PredictorState::None).then(|| &self.buf[..self.written])
    }

    /// LZ77-style copy within `raw_history`: repeat its last `len` bytes and
    /// append `last`, without publishing. Returns `false`, writing nothing, if
    /// that would overrun the block. Only valid when `raw_history` is `Some`.
    #[inline]
    pub(crate) fn repeat_tail(&mut self, len: usize, last: u8) -> bool {
        debug_assert!(self.raw_history().is_some_and(|h| h.len() >= len));
        let start = self.written;
        if len + 1 > self.buf.len() - start {
            return false;
        }
        self.buf.copy_within(start - len..start, start);
        self.buf[start + len] = last;
        self.written += len + 1;
        true
    }

    /// Validate that every row of the block was decoded and hand it over.
    pub(crate) fn finish(self) -> Result<DecodedBlock, FormatError> {
        if self.watermark < self.height {
            return Err(FormatError::TruncatedBlock {
                decoded_rows: self.watermark,
                expected_rows: self.height,
            });
        }
        Ok(DecodedBlock {
            spec: self.spec,
            buf: self.buf,
            stride: self.stride,
            height: self.height,
        })
    }

    /// Borrow consecutive published rows.
    pub(crate) fn rows(&self, rows: std::ops::Range<u32>) -> &[u8] {
        assert!(rows.end <= self.watermark);
        &self.buf[rows.start as usize * self.stride..rows.end as usize * self.stride]
    }
}
