//! A Zarr checksum authenticates either the outer compressed representation
//! (`[bytes, zstd/gzip, crc32c]`) or the inner uncompressed representation
//! (`[bytes, crc32c, zstd/gzip]`). Keep the decoded destination private until EOF.
use super::{BlockCodec, UncompressedDecoder, ZstdDecoder};
use crate::{
    FormatError,
    sink::RowSink,
    wire::{crc32c, crc32c_extend},
    zarr::{ChunkCodec, Crc32c},
};
use cogzilla_codec::Compression;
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
        }
    }
}
impl ZarrDecoder {
    pub(super) fn new(codec: ChunkCodec) -> Result<Self, FormatError> {
        let inner = match codec.compression {
            Compression::None => Inner::Raw,
            Compression::Zstd => Inner::Zstd(ZstdDecoder::new()),
            Compression::Deflate => Inner::Gzip {
                stream: Decompress::new_gzip(15),
                done: false,
            },
            _ => return Err(FormatError::Zarr("unsupported chunk codec")),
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
