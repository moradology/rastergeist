use flate2::{Decompress, FlushDecompress, Status};

use super::{BlockCodec, Trailing};
use crate::FormatError;
use crate::sink::RowSink;

pub(super) struct DeflateDecoder {
    decompressor: Decompress,
}

impl DeflateDecoder {
    pub(super) fn new() -> Self {
        Self {
            decompressor: Decompress::new(true),
        }
    }
}

impl BlockCodec for DeflateDecoder {
    const TRAILING: Trailing = Trailing::Ignore;

    fn push(&mut self, mut input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        while !input.is_empty() && !sink.spare().is_empty() {
            let before_in = self.decompressor.total_in();
            let before_out = self.decompressor.total_out();
            let status =
                self.decompressor
                    .decompress(input, sink.spare(), FlushDecompress::None)?;
            let consumed = (self.decompressor.total_in() - before_in) as usize;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            input = &input[consumed..];
            sink.commit(produced)?;
            if status == Status::StreamEnd || (consumed == 0 && produced == 0) {
                break;
            }
        }
        Ok(())
    }

    fn finish(&mut self, sink: &mut RowSink) -> Result<(), FormatError> {
        if !sink.spare().is_empty() {
            let before_out = self.decompressor.total_out();
            let _ = self
                .decompressor
                .decompress(&[], sink.spare(), FlushDecompress::Finish)?;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            sink.commit(produced)?;
        }
        Ok(())
    }
}
