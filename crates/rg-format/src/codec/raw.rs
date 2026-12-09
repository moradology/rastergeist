use super::{BlockCodec, Trailing};
use crate::FormatError;
use crate::sink::RowSink;

pub(super) struct UncompressedDecoder;

impl BlockCodec for UncompressedDecoder {
    const TRAILING: Trailing = Trailing::Ignore;

    fn push(&mut self, input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        let spare = sink.spare();
        let n = input.len().min(spare.len());
        spare[..n].copy_from_slice(&input[..n]);
        sink.commit(n)?;
        Ok(())
    }

    fn finish(&mut self, _sink: &mut RowSink) -> Result<(), FormatError> {
        Ok(())
    }
}
