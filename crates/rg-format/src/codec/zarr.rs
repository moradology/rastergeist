//! A Zarr checksum authenticates either the outer compressed representation
//! (`[bytes, zstd/gzip/blosc, crc32c]`) or the inner uncompressed representation
//! (`[bytes, crc32c, zstd/gzip/blosc]`). Keep the decoded destination private until EOF.
use std::ops::Range;

use super::{BlockCodec, UncompressedDecoder, ZstdDecoder};
use crate::{
    FormatError,
    sink::RowSink,
    wire::{crc32c, crc32c_extend},
    zarr::{ChunkCodec, ChunkCompression, Crc32c},
};
use blosc_decode::{Encoding, Header, Scratch};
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

enum BloscPhase {
    Header,
    Empty {
        header: Header,
    },
    Stored {
        header: Header,
    },
    Table {
        header: Header,
    },
    Blocks {
        header: Header,
        ranges: Vec<Range<usize>>,
        min_remaining_start: Vec<usize>,
        next_block: usize,
        scratch: Scratch,
    },
}

struct BloscStreamDecoder {
    phase: BloscPhase,
    buf: Vec<u8>,
    stream_pos: usize,
    total_in: usize,
    working_limit: Option<u64>,
}

impl BloscStreamDecoder {
    fn new() -> Self {
        Self {
            phase: BloscPhase::Header,
            buf: Vec::new(),
            stream_pos: 0,
            total_in: 0,
            working_limit: None,
        }
    }

    fn push(&mut self, mut bytes: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        self.total_in = self
            .total_in
            .checked_add(bytes.len())
            .ok_or(FormatError::BlockTooLarge)?;

        if matches!(self.phase, BloscPhase::Header) {
            let need = Header::LEN - self.buf.len();
            let take = bytes.len().min(need);
            self.buf.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if self.buf.len() < Header::LEN {
                return Ok(());
            }
            let header = Header::parse(&self.buf)?;
            if header.nbytes() != sink.capacity() {
                return Err(FormatError::Zarr("blosc decoded size mismatch"));
            }
            if self.total_in > header.cbytes() {
                return Err(FormatError::Zarr("trailing blosc bytes"));
            }
            if let Some(limit) = self.working_limit {
                let meta_bytes = match header.encoding() {
                    Encoding::Compressed { .. } => header
                        .nblocks()
                        .saturating_mul(4 + size_of::<Range<usize>>() + size_of::<usize>()),
                    Encoding::Empty | Encoding::Stored => 0,
                };
                let working = header
                    .max_block_len()
                    .saturating_add(header.block_working_bytes_estimate())
                    .saturating_add(meta_bytes) as u64;
                if working > limit {
                    return Err(FormatError::BloscWorkingBudget {
                        requested: working,
                        max: limit,
                    });
                }
            }
            self.buf.clear();
            self.stream_pos = Header::LEN;
            self.phase = match header.encoding() {
                Encoding::Empty => BloscPhase::Empty { header },
                Encoding::Stored => BloscPhase::Stored { header },
                Encoding::Compressed { .. } => BloscPhase::Table { header },
            };
        }

        if let BloscPhase::Table { header } = self.phase {
            if self.total_in > header.cbytes() {
                return Err(FormatError::Zarr("trailing blosc bytes"));
            }
            let table_range = header
                .block_table_range()
                .ok_or(FormatError::Zarr("missing blosc block table"))?;
            let need = table_range.len() - self.buf.len();
            let take = bytes.len().min(need);
            self.buf.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if self.buf.len() < table_range.len() {
                return Ok(());
            }
            let mut ranges = vec![0..0; header.nblocks()];
            header.block_compressed_ranges_into(&self.buf, &mut ranges)?;
            if let Some(limit) = self.working_limit {
                let is_monotone = ranges.windows(2).all(|w| w[0].start <= w[1].start);
                if !is_monotone {
                    return Err(FormatError::BloscWorkingBudget {
                        requested: header.cbytes() as u64,
                        max: limit,
                    });
                }
                let meta_bytes = header
                    .nblocks()
                    .saturating_mul(4 + size_of::<Range<usize>>() + size_of::<usize>());
                let max_comp_block = ranges.iter().map(|r| r.len()).max().unwrap_or(0);
                let peak = header
                    .max_block_len()
                    .saturating_add(header.block_working_bytes_estimate())
                    .saturating_add(meta_bytes)
                    .saturating_add(max_comp_block) as u64;
                if peak > limit {
                    return Err(FormatError::BloscWorkingBudget {
                        requested: peak,
                        max: limit,
                    });
                }
            }
            let mut min_remaining_start = vec![header.cbytes(); ranges.len()];
            let mut cur_min = header.cbytes();
            for (dst, r) in min_remaining_start
                .iter_mut()
                .rev()
                .zip(ranges.iter().rev())
            {
                cur_min = cur_min.min(r.start);
                *dst = cur_min;
            }
            self.buf.clear();
            self.stream_pos = table_range.end;
            self.phase = BloscPhase::Blocks {
                header,
                ranges,
                min_remaining_start,
                next_block: 0,
                scratch: Scratch::new(),
            };
        }

        match &mut self.phase {
            BloscPhase::Header | BloscPhase::Table { .. } => Ok(()),
            BloscPhase::Empty { header } => {
                if !bytes.is_empty() || self.total_in > header.cbytes() {
                    return Err(FormatError::Zarr("trailing blosc bytes"));
                }
                Ok(())
            }
            BloscPhase::Stored { header } => {
                if self.total_in > header.cbytes() || bytes.len() > sink.horizon_room() {
                    return Err(FormatError::Zarr("trailing blosc bytes"));
                }
                if !bytes.is_empty() {
                    UncompressedDecoder.push(bytes, sink)?;
                    self.stream_pos += bytes.len();
                }
                Ok(())
            }
            BloscPhase::Blocks {
                header,
                ranges,
                min_remaining_start,
                next_block,
                scratch,
            } => {
                if self.total_in > header.cbytes() {
                    return Err(FormatError::Zarr("trailing blosc bytes"));
                }
                loop {
                    while *next_block < ranges.len() {
                        let r = &ranges[*next_block];
                        let avail_end = self.stream_pos + self.buf.len();
                        if avail_end < r.end {
                            break;
                        }
                        let rel_start = r
                            .start
                            .checked_sub(self.stream_pos)
                            .ok_or(FormatError::Zarr("invalid blosc block offset"))?;
                        let rel_end = r.end - self.stream_pos;
                        let (decoded, _consumed) = header.decode_block_slice_into(
                            *next_block,
                            &self.buf[rel_start..rel_end],
                            sink.spare(),
                            scratch,
                        )?;
                        sink.commit(decoded)?;
                        *next_block += 1;
                    }
                    let keep_from = if *next_block < min_remaining_start.len() {
                        min_remaining_start[*next_block]
                    } else {
                        header.cbytes()
                    };
                    let drop_bytes = keep_from.saturating_sub(self.stream_pos).min(self.buf.len());
                    if drop_bytes > 0 {
                        self.buf.drain(..drop_bytes);
                        self.stream_pos += drop_bytes;
                    }
                    if bytes.is_empty() {
                        break;
                    }
                    if *next_block >= ranges.len() {
                        self.stream_pos += bytes.len();
                        break;
                    }
                    let avail_end = self.stream_pos + self.buf.len();
                    let need = ranges[*next_block].end.saturating_sub(avail_end);
                    let take = bytes.len().min(need.max(1));
                    self.buf.extend_from_slice(&bytes[..take]);
                    bytes = &bytes[take..];
                }
                Ok(())
            }
        }
    }

    fn finish(&mut self, sink: &mut RowSink) -> Result<(), FormatError> {
        match &self.phase {
            BloscPhase::Header | BloscPhase::Table { .. } => {
                Err(FormatError::Zarr("incomplete blosc stream"))
            }
            BloscPhase::Empty { header } | BloscPhase::Stored { header } => {
                if self.total_in != header.cbytes() || sink.written() != sink.capacity() {
                    return Err(FormatError::Zarr("incomplete blosc stream"));
                }
                Ok(())
            }
            BloscPhase::Blocks {
                header,
                ranges,
                next_block,
                ..
            } => {
                if self.total_in != header.cbytes()
                    || *next_block != ranges.len()
                    || sink.written() != sink.capacity()
                {
                    return Err(FormatError::Zarr("incomplete blosc stream"));
                }
                Ok(())
            }
        }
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
            ChunkCompression::Blosc => Inner::Blosc(Box::new(BloscStreamDecoder::new())),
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
