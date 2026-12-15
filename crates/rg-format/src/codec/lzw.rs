use super::{BlockCodec, Trailing};
use crate::FormatError;
use crate::sink::RowSink;
use tifflzw::{EoiPolicy, Error, LzwDecoder, Status, StreamingDecoder};

pub(super) enum LzwBlockDecoder {
    Idle,
    // Keep the dictionary out of every other codec's footprint. A decoder
    // belongs to one block, including across all window acknowledgements.
    Streaming(Box<StreamingDecoder>),
    Done,
}

fn map_error(err: Error) -> FormatError {
    match err {
        Error::InvalidStream(msg) => FormatError::Lzw(msg),
        Error::OutputOverflow { .. } => FormatError::Lzw("phrase exceeds TIFF block size"),
        Error::MissingEoi => FormatError::Lzw("missing EOI code"),
        _ => FormatError::Lzw("LZW decode error"),
    }
}

#[inline(never)]
fn decode_whole(input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
    let mut decoder = LzwDecoder::new();
    let written = if sink.is_short() {
        decoder.decode_prefix(input, sink.spare())
    } else {
        decoder.decode_complete_tolerant(input, sink.spare())
    }
    .map_err(map_error)?;
    sink.commit(written)?;
    Ok(())
}

impl LzwBlockDecoder {
    pub(super) fn push_partial(
        &mut self,
        input: &[u8],
        sink: &mut RowSink,
        last: bool,
    ) -> Result<usize, FormatError> {
        if matches!(self, Self::Idle) {
            if last && !sink.is_window() {
                decode_whole(input, sink)?;
                *self = Self::Done;
                return Ok(input.len());
            }
            *self = Self::Streaming(Box::default());
        }
        let Self::Streaming(decoder) = self else {
            return Ok(input.len());
        };
        let progress = decoder.push(input, sink.spare()).map_err(map_error)?;
        let mut consumed = progress.consumed;
        if progress.status == Status::NeedOutput && progress.written == sink.horizon_room() {
            // A full final row can still leave a pending phrase or more codes.
            // Probe before publishing rows so a failing push stays atomic.
            if !sink.is_short() {
                let tail = decoder
                    .push(&input[consumed..], &mut [])
                    .map_err(map_error)?;
                if tail.status == Status::NeedOutput {
                    return Err(FormatError::Lzw("phrase exceeds TIFF block size"));
                }
            }
            consumed = input.len();
        } else if progress.status == Status::EndOfStream {
            consumed = input.len();
        }
        sink.commit(progress.written)?;
        Ok(consumed)
    }
}

impl BlockCodec for LzwBlockDecoder {
    const TRAILING: Trailing = Trailing::Ignore;

    fn push(&mut self, input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        self.push_partial(input, sink, false).map(|_| ())
    }

    fn finish(&mut self, _sink: &mut RowSink) -> Result<(), FormatError> {
        if let Self::Streaming(decoder) = self {
            decoder.finish(EoiPolicy::Tolerant).map_err(map_error)?;
        }
        Ok(())
    }
}
