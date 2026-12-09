use cogzilla_codec::Predictor;

use crate::predictor::{undo_float_predictor, undo_horizontal_predictor};
use crate::{BlockSpec, FormatError};

pub(crate) struct BlockOutput {
    pub(crate) stride: usize,
    pub(crate) spec: BlockSpec,
    pub(crate) buf: Vec<u8>,
    pub(crate) written: usize,
    pub(crate) watermark: u32,
    pub(crate) scratch: Vec<u8>,
    pub(crate) failed: bool,
}

impl BlockOutput {
    pub(crate) fn finish(&self) -> Result<u32, FormatError> {
        if self.watermark < self.spec.height {
            return Err(FormatError::TruncatedBlock {
                decoded_rows: self.watermark,
                expected_rows: self.spec.height,
            });
        }
        Ok(self.watermark)
    }

    pub(crate) fn advance_watermark(&mut self) -> Result<u32, FormatError> {
        let spec = &self.spec;
        let stride = self.stride;
        if stride == 0 {
            return Ok(self.watermark);
        }
        let completed_rows = ((self.written / stride) as u32).min(spec.height);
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
                            spec.compression,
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
                            spec.compression,
                        )?;
                    }
                }
            }
            self.watermark = completed_rows;
        }
        Ok(self.watermark)
    }
}
