//! A Zarr checksum authenticates either the outer compressed representation
//! (`[bytes, zstd/gzip/blosc, crc32c]`) or the inner uncompressed representation
//! (`[bytes, crc32c, zstd/gzip/blosc]`). Keep the decoded destination private until EOF.

use super::{BlockCodec, UncompressedDecoder, ZstdDecoder};
use crate::{
    FormatError,
    sink::RowSink,
    wire::{crc32c, crc32c_extend},
    zarr::{ChunkCodec, ChunkCompression, Crc32c},
};
use blosc_decode::{DecodeLimits, Encoding, Header, StreamingBloscDecoder};
use flate2::{Decompress, FlushDecompress, Status};

pub(super) struct ZarrDecoder {
    codec: Inner,
    outer_crc: Option<u32>,
    inner_crc: bool,
    tail: [u8; 4],
    held: usize,
}
enum Inner {
    Raw,
    Zstd(ZstdDecoder),
    Gzip { stream: Decompress, done: bool },
    Blosc(Box<BloscStreamDecoder>),
}

#[derive(Default)]
struct BloscStreamDecoder {
    prefix: [u8; Header::LEN],
    received: usize,
    header: Option<Header>,
    compressed: Option<StreamingBloscDecoder>,
    working_limit: Option<u64>,
}

impl BloscStreamDecoder {
    fn push(&mut self, mut bytes: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        let start = self.received;
        self.received = start
            .checked_add(bytes.len())
            .ok_or(FormatError::BlockTooLarge)?;
        let header = if let Some(header) = self.header {
            header
        } else {
            let end = self.received.min(Header::LEN);
            self.prefix[start..end].copy_from_slice(&bytes[..end - start]);
            bytes = &bytes[end - start..];
            if end < Header::LEN {
                return Ok(());
            }
            let header = Header::parse(&self.prefix)?;
            if header.nbytes() != sink.capacity() {
                return Err(FormatError::Zarr("blosc decoded size mismatch"));
            }
            // Stored chunks can go straight to the row sink, even when fragmented.
            if matches!(header.encoding(), Encoding::Compressed { .. }) {
                let limit = self
                    .working_limit
                    .and_then(|n| usize::try_from(n).ok())
                    .unwrap_or(usize::MAX);
                let mut decoder = StreamingBloscDecoder::new(
                    DecodeLimits::new(header.nbytes()).with_max_working_bytes(limit),
                );
                decoder
                    .push_into(&self.prefix, sink.spare())
                    .map_err(blosc_error)?;
                self.compressed = Some(decoder);
            }
            self.header = Some(header);
            header
        };
        if self.received > header.cbytes() {
            return Err(FormatError::Zarr("trailing blosc bytes"));
        }
        let Some(decoder) = &mut self.compressed else {
            return UncompressedDecoder.push(bytes, sink);
        };

        // A single block cannot publish partial rows. Keep the entire destination
        // available across fragments until finish proves the block is complete.
        if header.nblocks() == 1 {
            decoder
                .push_into(bytes, sink.spare())
                .map_err(blosc_error)?;
            return Ok(());
        }

        // Zarr always owns the full destination. Scatter physical blocks into
        // its unpublished suffix, publishing only the contiguous logical prefix.
        let base = sink.written();
        let mut ready = base;
        let spare = sink.spare();
        let consumed = decoder
            .push(bytes, |range, block| {
                if range.start == ready {
                    ready = range.end;
                } else if let Some(limit) = self.working_limit {
                    // Preserve worker fallback for non-monotone tables.
                    return Err(blosc_decode::Error::WorkingLimitExceeded {
                        required: header.cbytes(),
                        limit: usize::try_from(limit).unwrap_or(usize::MAX),
                    });
                }
                spare[range.start - base..range.end - base].copy_from_slice(block);
                Ok(())
            })
            .map_err(blosc_error)?;
        if consumed != bytes.len() {
            return Err(FormatError::Zarr("trailing blosc bytes"));
        }
        sink.commit(ready - base)?;
        Ok(())
    }

    fn finish(&self, sink: &mut RowSink) -> Result<(), FormatError> {
        if self.header.is_none_or(|h| self.received != h.cbytes()) {
            return Err(FormatError::Zarr("incomplete blosc stream"));
        }
        if let Some(decoder) = &self.compressed {
            // Completion proves any holes left by permuted blocks are filled.
            sink.commit(decoder.finish()? - sink.written())?;
        }
        Ok(())
    }
}

fn blosc_error(error: blosc_decode::Error) -> FormatError {
    match error {
        blosc_decode::Error::WorkingLimitExceeded { required, limit } => {
            FormatError::BloscWorkingBudget {
                requested: required as u64,
                max: limit as u64,
            }
        }
        other => other.into(),
    }
}

impl Inner {
    fn push(&mut self, mut bytes: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        match self {
            Self::Raw => {
                if bytes.len() > sink.horizon_room() {
                    return Err(FormatError::Zarr("oversized raw chunk"));
                }
                UncompressedDecoder.push(bytes, sink)
            }
            Self::Zstd(codec) => codec.push(bytes, sink),
            Self::Gzip { stream, done } => {
                while !bytes.is_empty() {
                    if *done {
                        return Err(FormatError::Zarr("trailing gzip bytes"));
                    }
                    let (i, o) = (stream.total_in(), stream.total_out());
                    let status = if sink.horizon_room() == 0 {
                        stream.decompress(bytes, &mut [0], FlushDecompress::None)?
                    } else {
                        stream.decompress(bytes, sink.spare(), FlushDecompress::None)?
                    };
                    let consumed = (stream.total_in() - i) as usize;
                    let produced = (stream.total_out() - o) as usize;
                    sink.commit(produced)?;
                    bytes = &bytes[consumed..];
                    *done = status == Status::StreamEnd;
                    if consumed == 0 && produced == 0 && !*done {
                        return Err(FormatError::Zarr("invalid gzip stream"));
                    }
                }
                Ok(())
            }
            Self::Blosc(codec) => codec.push(bytes, sink),
        }
    }
}
impl ZarrDecoder {
    pub(super) fn new(codec: ChunkCodec) -> Result<Self, FormatError> {
        let inner = match codec.compression {
            ChunkCompression::None => Inner::Raw,
            ChunkCompression::Zstd => Inner::Zstd(ZstdDecoder::new()),
            ChunkCompression::Gzip => Inner::Gzip {
                stream: Decompress::new_gzip(15),
                done: false,
            },
            ChunkCompression::Blosc => Inner::Blosc(Box::default()),
        };
        Ok(Self {
            codec: inner,
            outer_crc: (codec.crc32c == Crc32c::Outer).then_some(0),
            inner_crc: codec.crc32c == Crc32c::Inner,
            tail: [0; 4],
            held: 0,
        })
    }

    pub(super) fn set_zstd_window_limit(&mut self, bytes: u64) {
        if let Inner::Zstd(codec) = &mut self.codec {
            codec.window_limit = bytes;
        }
    }

    pub(super) fn set_blosc_working_limit(&mut self, bytes: u64) {
        if let Inner::Blosc(codec) = &mut self.codec {
            codec.working_limit = Some(bytes);
        }
    }

    pub(super) fn push(&mut self, input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        let Some(crc) = &mut self.outer_crc else {
            return self.codec.push(input, sink);
        };
        // Emit the prefix of (previous tail || input) preceding its last four bytes.
        let total = self
            .held
            .checked_add(input.len())
            .ok_or(FormatError::BlockTooLarge)?;
        let emit = total.saturating_sub(4);
        let old = emit.min(self.held);
        let new = emit - old;
        for bytes in [&self.tail[..old], &input[..new]] {
            if !bytes.is_empty() {
                *crc = crc32c_extend(*crc, bytes);
                self.codec.push(bytes, sink)?;
            }
        }
        self.tail.copy_within(old..self.held, 0);
        self.held -= old;
        self.tail[self.held..total.min(4)].copy_from_slice(&input[new..]);
        self.held = total.min(4);
        Ok(())
    }

    pub(super) fn finish(&mut self, sink: &mut RowSink) -> Result<(), FormatError> {
        if self
            .outer_crc
            .is_some_and(|crc| self.held != 4 || self.tail != crc.to_le_bytes())
        {
            return Err(FormatError::Zarr("crc32c mismatch"));
        }
        match &mut self.codec {
            Inner::Zstd(codec) => codec.finish(sink)?,
            Inner::Gzip { done: false, .. } => {
                return Err(FormatError::Zarr("incomplete gzip stream"));
            }
            Inner::Blosc(codec) => codec.finish(sink)?,
            _ => {}
        }
        if self.inner_crc {
            let Some(all) = sink.raw_history() else {
                return Err(FormatError::Zarr("missing crc32c"));
            };
            let payload_len = sink.spec().total_decoded_bytes()?;
            if all.len() != payload_len + 4 {
                return Err(FormatError::Zarr("missing crc32c"));
            }
            let (payload, trailer) = all.split_at(payload_len);
            if crc32c(payload).to_le_bytes() != trailer {
                return Err(FormatError::Zarr("crc32c mismatch"));
            }
            sink.strip_trailer();
        }
        sink.validate()
    }
}

#[cfg(test)]
impl super::StreamBlockDecoder {
    pub(crate) fn blosc_heap_bytes(&self) -> usize {
        let super::Codec::Zarr(codec) = &self.codec else {
            unreachable!()
        };
        let Inner::Blosc(stream) = &codec.codec else {
            unreachable!()
        };
        stream
            .compressed
            .as_ref()
            .map_or(0, StreamingBloscDecoder::allocated_bytes)
    }
}
