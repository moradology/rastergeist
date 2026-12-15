use super::{BlockCodec, Trailing};
use crate::FormatError;
use crate::sink::RowSink;

pub(super) struct UncompressedDecoder;

impl BlockCodec for UncompressedDecoder {
    const TRAILING: Trailing = Trailing::Ignore;

    fn push(&mut self, input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        sink.write_bytes(input)?;
        Ok(())
    }

    fn finish(&mut self, _sink: &mut RowSink) -> Result<(), FormatError> {
        Ok(())
    }
}
