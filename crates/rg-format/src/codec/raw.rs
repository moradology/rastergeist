use crate::FormatError;
use crate::sink::BlockOutput;

pub struct UncompressedDecoder {
    pub(super) output: BlockOutput,
}

impl UncompressedDecoder {
    pub(super) fn push_bytes(&mut self, input: &[u8]) -> Result<u32, FormatError> {
        let remaining = self.output.buf.len().saturating_sub(self.output.written);
        let to_copy = input.len().min(remaining);
        self.output.buf[self.output.written..self.output.written + to_copy]
            .copy_from_slice(&input[..to_copy]);
        self.output.written += to_copy;
        self.output.advance_watermark()
    }

    pub(super) fn finish(&mut self) -> Result<u32, FormatError> {
        self.output.finish()
    }
}
