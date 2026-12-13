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

/// Maximum compressed bytes retained while verifying a provisional zlib header
/// before any decoded output byte is produced.
const MAX_TRIAL_BUF: usize = 4096;

enum State {
    /// Buffers up to the first 2 bytes so split chunks can validate the zlib
    /// header and fall back to raw deflate without losing bytes.
    Probe { buf: [u8; 2], len: usize },
    /// Provisional zlib decode: the first 2 bytes matched RFC 1950, so we feed
    /// `Decompress::new(true)` while retaining compressed input bytes until at
    /// least one decoded output byte is produced (or the stream ends cleanly).
    /// If zlib errors while `total_out() == 0`, we fall back to raw deflate and
    /// replay the buffered compressed bytes.
    ZlibTrial {
        decompressor: Decompress,
        buf: Vec<u8>,
    },
    /// Replaying buffered compressed bytes into raw deflate after a provisional
    /// zlib trial failed before producing any output.
    Replay {
        decompressor: Decompress,
        buf: Vec<u8>,
        pos: usize,
    },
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
                if is_zlib_header(input[0], input[1]) {
                    self.state = State::ZlibTrial {
                        decompressor: Decompress::new(true),
                        buf: Vec::new(),
                    };
                } else {
                    self.state = State::Active(Decompress::new(false));
                }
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
                let header_flush = if last && take == input.len() && !sink.is_window() {
                    FlushDecompress::Finish
                } else {
                    FlushDecompress::None
                };
                if header_len == 2 && is_zlib_header(header[0], header[1]) {
                    let mut decompressor = Decompress::new(true);
                    match pump(&mut decompressor, &header[..2], sink, header_flush) {
                        Ok((_, true)) => {
                            self.state = State::Active(decompressor);
                            return Ok(len);
                        }
                        Ok((consumed, false)) => {
                            if decompressor.total_out() > 0 {
                                self.state = State::Active(decompressor);
                                if sink.window_full() {
                                    return Ok(consumed.saturating_sub(old_held));
                                }
                                if sink.spare().is_empty() {
                                    return Ok(len);
                                }
                            } else if header_flush == FlushDecompress::Finish {
                                // At EOF zlib produced nothing; fall back to raw deflate.
                                self.state = State::Replay {
                                    decompressor: Decompress::new(false),
                                    buf: header[..2].to_vec(),
                                    pos: 0,
                                };
                            } else {
                                self.state = State::ZlibTrial {
                                    decompressor,
                                    buf: header[..consumed].to_vec(),
                                };
                            }
                        }
                        Err(e) => {
                            if decompressor.total_out() > 0 {
                                self.state = State::Active(decompressor);
                                return Err(e);
                            }
                            self.state = State::Replay {
                                decompressor: Decompress::new(false),
                                buf: header[..2].to_vec(),
                                pos: 0,
                            };
                        }
                    }
                    prefix_consumed = take;
                    rest = &input[take..];
                    if rest.is_empty() && matches!(self.state, State::ZlibTrial { .. }) {
                        return Ok(len);
                    }
                } else {
                    let mut decompressor = Decompress::new(false);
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
        }

        if matches!(self.state, State::ZlibTrial { .. }) {
            let State::ZlibTrial {
                mut decompressor,
                mut buf,
            } = std::mem::replace(
                &mut self.state,
                State::Probe {
                    buf: [0; 2],
                    len: 0,
                },
            )
            else {
                unreachable!()
            };
            match pump(&mut decompressor, rest, sink, flush) {
                Ok((consumed, ended)) => {
                    if ended {
                        self.state = State::Active(decompressor);
                        return Ok(len);
                    }
                    if decompressor.total_out() > 0 {
                        self.state = State::Active(decompressor);
                        return Ok(if sink.window_full() {
                            prefix_consumed + consumed
                        } else {
                            len
                        });
                    }
                    if flush == FlushDecompress::Finish {
                        // Zlib reached EOF without producing any output or StreamEnd;
                        // fall back to raw deflate and replay.
                        self.state = if buf.is_empty() {
                            State::Active(Decompress::new(false))
                        } else {
                            State::Replay {
                                decompressor: Decompress::new(false),
                                buf,
                                pos: 0,
                            }
                        };
                    } else if buf.len() + consumed <= MAX_TRIAL_BUF {
                        buf.extend_from_slice(&rest[..consumed]);
                        self.state = State::ZlibTrial { decompressor, buf };
                        return Ok(if sink.window_full() {
                            prefix_consumed + consumed
                        } else {
                            len
                        });
                    } else {
                        self.state = State::Active(decompressor);
                        return Ok(if sink.window_full() {
                            prefix_consumed + consumed
                        } else {
                            len
                        });
                    }
                }
                Err(e) => {
                    if decompressor.total_out() > 0 {
                        self.state = State::Active(decompressor);
                        return Err(e);
                    }
                    self.state = if buf.is_empty() {
                        State::Active(Decompress::new(false))
                    } else {
                        State::Replay {
                            decompressor: Decompress::new(false),
                            buf,
                            pos: 0,
                        }
                    };
                }
            }
        }

        if matches!(self.state, State::Replay { .. }) {
            let State::Replay {
                mut decompressor,
                buf,
                mut pos,
            } = std::mem::replace(
                &mut self.state,
                State::Probe {
                    buf: [0; 2],
                    len: 0,
                },
            )
            else {
                unreachable!()
            };
            let replay_flush = if rest.is_empty() {
                flush
            } else {
                FlushDecompress::None
            };
            let (consumed, ended) = pump(&mut decompressor, &buf[pos..], sink, replay_flush)?;
            pos += consumed;
            if ended {
                self.state = State::Active(decompressor);
                return Ok(len);
            }
            if pos < buf.len() {
                self.state = State::Replay {
                    decompressor,
                    buf,
                    pos,
                };
                return Ok(if sink.window_full() {
                    prefix_consumed
                } else {
                    len
                });
            }
            self.state = State::Active(decompressor);
            if sink.window_full() {
                return Ok(prefix_consumed);
            }
            if sink.spare().is_empty() {
                return Ok(len);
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
            let state = std::mem::replace(
                &mut self.state,
                State::Probe {
                    buf: [0; 2],
                    len: 0,
                },
            );
            match state {
                State::Probe { buf, len: held } => {
                    if held > 0 {
                        let mut decompressor = Decompress::new(false);
                        let _ = pump(
                            &mut decompressor,
                            &buf[..held],
                            sink,
                            FlushDecompress::Finish,
                        )?;
                        self.state = State::Active(decompressor);
                    }
                }
                State::ZlibTrial {
                    mut decompressor,
                    buf,
                } => {
                    let before_out = decompressor.total_out();
                    match decompressor.decompress(&[], sink.spare(), FlushDecompress::Finish) {
                        Ok(status) if decompressor.total_out() > 0 || status == Status::StreamEnd => {
                            let produced = (decompressor.total_out() - before_out) as usize;
                            sink.commit(produced)?;
                            self.state = State::Active(decompressor);
                        }
                        Ok(_) => {
                            let mut raw = Decompress::new(false);
                            let _ = pump(&mut raw, &buf, sink, FlushDecompress::Finish)?;
                            self.state = State::Active(raw);
                        }
                        Err(e) => {
                            if decompressor.total_out() > 0 {
                                self.state = State::Active(decompressor);
                                return Err(e.into());
                            }
                            let mut raw = Decompress::new(false);
                            let _ = pump(&mut raw, &buf, sink, FlushDecompress::Finish)?;
                            self.state = State::Active(raw);
                        }
                    }
                }
                State::Replay {
                    mut decompressor,
                    buf,
                    pos,
                } => {
                    let _ = pump(
                        &mut decompressor,
                        &buf[pos..],
                        sink,
                        FlushDecompress::Finish,
                    )?;
                    self.state = State::Active(decompressor);
                }
                State::Active(mut decompressor) => {
                    let before_out = decompressor.total_out();
                    let res = decompressor.decompress(&[], sink.spare(), FlushDecompress::Finish);
                    let produced = (decompressor.total_out() - before_out) as usize;
                    self.state = State::Active(decompressor);
                    res?;
                    sink.commit(produced)?;
                }
            }
        }
        Ok(())
    }
}
