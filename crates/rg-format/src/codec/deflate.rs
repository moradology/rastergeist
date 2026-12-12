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

    pub(super) fn push_partial(
        &mut self,
        mut input: &[u8],
        sink: &mut RowSink,
        last: bool,
    ) -> Result<usize, FormatError> {
        let len = input.len();
        let flush = if last && !sink.is_window() {
            FlushDecompress::Finish
        } else {
            FlushDecompress::None
        };
        while !sink.spare().is_empty() {
            let before_in = self.decompressor.total_in();
            let before_out = self.decompressor.total_out();
            let status = self.decompressor.decompress(input, sink.spare(), flush)?;
            let consumed = (self.decompressor.total_in() - before_in) as usize;
            let produced = (self.decompressor.total_out() - before_out) as usize;
            input = &input[consumed..];
            sink.commit(produced)?;
            if status == Status::StreamEnd {
                return Ok(len);
            }
            if consumed == 0 && produced == 0 {
                break;
            }
        }
        Ok(if sink.window_full() {
            len - input.len()
        } else {
            len
        })
    }
}

impl BlockCodec for DeflateDecoder {
    const TRAILING: Trailing = Trailing::Ignore;

    fn push(&mut self, input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        if self.push_partial(input, sink, false)? != input.len() {
            return Err(FormatError::InvalidWindow);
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
