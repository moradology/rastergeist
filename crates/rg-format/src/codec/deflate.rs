use flate2::{Decompress, FlushDecompress, Status};

use super::{BlockCodec, Trailing};
use crate::FormatError;
use crate::sink::RowSink;

/// RFC 1950 zlib header check (CM == 8, CINFO <= 7, FDICT == 0, FCHECK % 31 == 0).
fn is_zlib_header(cmf: u8, flg: u8) -> bool {
    let cm = cmf & 0x0f;
    let cinfo = cmf >> 4;
    let fdict = (flg & 0x20) != 0;
    cm == 8 && cinfo <= 7 && !fdict && ((u16::from(cmf) << 8) | u16::from(flg)) % 31 == 0
}

enum State {
    /// Buffers up to the first 2 bytes so split chunks can validate the zlib
    /// header and fall back to raw deflate without losing bytes.
    Probe { buf: [u8; 2], len: usize },
    Active(Decompress),
}

pub(super) struct DeflateDecoder {
    state: State,
}

fn pump(
    decompressor: &mut Decompress,
    mut input: &[u8],
    sink: &mut RowSink,
    flush: FlushDecompress,
) -> Result<(usize, bool), FormatError> {
    let total = input.len();
    while !sink.spare().is_empty() {
        let before_in = decompressor.total_in();
        let before_out = decompressor.total_out();
        let status = decompressor.decompress(input, sink.spare(), flush)?;
        let consumed = (decompressor.total_in() - before_in) as usize;
        let produced = (decompressor.total_out() - before_out) as usize;
        input = &input[consumed..];
        sink.commit(produced)?;
        if status == Status::StreamEnd {
            return Ok((total, true));
        }
        if consumed == 0 && produced == 0 {
            break;
        }
    }
    Ok((total - input.len(), false))
}

impl DeflateDecoder {
    pub(super) fn new() -> Self {
        Self {
            state: State::Probe {
                buf: [0; 2],
                len: 0,
            },
        }
    }

    pub(super) fn push_partial(
        &mut self,
        input: &[u8],
        sink: &mut RowSink,
        last: bool,
    ) -> Result<usize, FormatError> {
        let len = input.len();
        if sink.spare().is_empty() {
            return Ok(if sink.window_full() { 0 } else { len });
        }
        let flush = if last && !sink.is_window() {
            FlushDecompress::Finish
        } else {
            FlushDecompress::None
        };

        let mut rest = input;
        let mut prefix_consumed = 0usize;

        if let State::Probe { buf, len: held } = &mut self.state {
            let old_held = *held;
            if old_held == 0 && input.len() >= 2 {
                let zlib = is_zlib_header(input[0], input[1]);
                self.state = State::Active(Decompress::new(zlib));
            } else {
                let take = (2 - old_held).min(input.len());
                buf[old_held..old_held + take].copy_from_slice(&input[..take]);
                *held += take;
                if *held < 2 && !last {
                    return Ok(take);
                }
                if *held == 0 {
                    return Ok(0);
                }
                let header = *buf;
                let header_len = *held;
                let zlib = header_len == 2 && is_zlib_header(header[0], header[1]);
                let mut decompressor = Decompress::new(zlib);
                let header_flush = if last && take == input.len() && !sink.is_window() {
                    FlushDecompress::Finish
                } else {
                    FlushDecompress::None
                };
                let (consumed, ended) =
                    pump(&mut decompressor, &header[..header_len], sink, header_flush)?;
                self.state = State::Active(decompressor);
                if ended {
                    return Ok(len);
                }
                if sink.window_full() {
                    return Ok(consumed.saturating_sub(old_held));
                }
                if sink.spare().is_empty() {
                    return Ok(len);
                }
                prefix_consumed = take;
                rest = &input[take..];
            }
        }

        let State::Active(decompressor) = &mut self.state else {
            unreachable!()
        };
        let (consumed, ended) = pump(decompressor, rest, sink, flush)?;
        if ended {
            return Ok(len);
        }
        Ok(if sink.window_full() {
            prefix_consumed + consumed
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
            match &mut self.state {
                State::Probe { buf, len: held } => {
                    if *held > 0 {
                        let header = *buf;
                        let header_len = *held;
                        let mut decompressor = Decompress::new(false);
                        let _ = pump(
                            &mut decompressor,
                            &header[..header_len],
                            sink,
                            FlushDecompress::Finish,
                        )?;
                        self.state = State::Active(decompressor);
                    }
                }
                State::Active(decompressor) => {
                    let before_out = decompressor.total_out();
                    let _ = decompressor.decompress(&[], sink.spare(), FlushDecompress::Finish)?;
                    let produced = (decompressor.total_out() - before_out) as usize;
                    sink.commit(produced)?;
                }
            }
        }
        Ok(())
    }
}
