use flate2::{Decompress, FlushDecompress, Status};

use crate::FormatError;
use crate::sink::BlockOutput;

pub struct DeflateDecoder {
    pub(super) output: BlockOutput,
    pub(super) decompressor: Decompress,
}

impl DeflateDecoder {
    pub(super) fn push_bytes(&mut self, mut input: &[u8]) -> Result<u32, FormatError> {
        while !input.is_empty() && self.output.written < self.output.buf.len() {
            let before_in = self.decompressor.total_in();
            let before_out = self.decompressor.total_out();
            let status = self.decompressor.decompress(
                input,
                &mut self.output.buf[self.output.written..],
                FlushDecompress::None,
            )?;
            let consumed = (self.decompressor.total_in() - before_in) as usize;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            input = &input[consumed..];
            self.output.written += produced;
            if produced > 0 {
                self.output.advance_watermark()?;
            }
            if status == Status::StreamEnd || (consumed == 0 && produced == 0) {
                break;
            }
        }
        Ok(self.output.watermark)
    }

    pub(super) fn finish(&mut self) -> Result<u32, FormatError> {
        if self.output.written < self.output.buf.len() {
            let before_out = self.decompressor.total_out();
            let _ = self.decompressor.decompress(
                &[],
                &mut self.output.buf[self.output.written..],
                FlushDecompress::Finish,
            )?;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            self.output.written += produced;
            if produced > 0 {
                self.output.advance_watermark()?;
            }
        }
        self.output.finish()
    }
}
