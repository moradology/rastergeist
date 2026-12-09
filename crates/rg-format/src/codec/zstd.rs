use std::hash::Hasher;
use std::io::Read;

use ruzstd::decoding::{BlockDecodingStrategy, DEFAULT_MAX_WINDOW_SIZE, FrameDecoder};
use twox_hash::XxHash64;

use super::{BlockCodec, Trailing};
use crate::FormatError;
use crate::sink::RowSink;

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Header,
    Block,
    Raw { remaining: usize, last: bool },
    Checksum,
    Skip(usize),
}

pub(super) struct ZstdDecoder {
    frame: Box<FrameDecoder>,
    phase: Phase,
    // Only a split header, block, or checksum is staged. Whole units are borrowed.
    pending: Vec<u8>,
    needed: usize,
    frame_end: Option<usize>,
    checksum: Option<XxHash64>,
    saw_frame: bool,
}

const SKIPPABLE: std::ops::RangeInclusive<u32> = 0x184d2a50..=0x184d2a5f;

// unit_len has already established the length of each fixed-width field.
fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(*bytes.first_chunk().expect("complete Zstd field"))
}

impl ZstdDecoder {
    pub(super) fn new() -> Self {
        Self {
            frame: Box::default(),
            phase: Phase::Header,
            pending: Vec::new(),
            needed: 0,
            frame_end: None,
            checksum: None,
            saw_frame: false,
        }
    }

    // Determine the size of the next complete unit, or the header prefix needed
    // to determine it. This keeps partially consumed readers out of FrameDecoder.
    fn unit_len(&self, data: &[u8], sink: &RowSink) -> Result<usize, FormatError> {
        match self.phase {
            Phase::Header => {
                let Some(magic) = data.first_chunk::<4>() else {
                    return Ok(4);
                };
                let magic = u32::from_le_bytes(*magic);
                if SKIPPABLE.contains(&magic) {
                    return Ok(8);
                }
                // Concatenated frames each start with magic, so trailing zeros are invalid.
                if magic != 0xfd2fb528 {
                    return Err(FormatError::Zstd("bad frame magic"));
                }
                let Some(&descriptor) = data.get(4) else {
                    return Ok(5);
                };
                if descriptor & 8 != 0 {
                    return Err(FormatError::Zstd("reserved frame descriptor bit"));
                }
                let single = usize::from(descriptor & 32 != 0);
                let dict = [0, 1, 2, 4][usize::from(descriptor & 3)];
                let size = [single, 2, 4, 8][usize::from(descriptor >> 6)];
                Ok(5 + (1 - single) + dict + size)
            }
            Phase::Block => {
                let Some(&[a, b, c]) = data.first_chunk::<3>() else {
                    return Ok(3);
                };
                let size = (u32::from_le_bytes([a, b, c, 0]) >> 3) as usize;
                if size > self.frame.block_maximum_size() {
                    return Err(FormatError::Zstd("oversized block"));
                }
                let payload = match (a >> 1) & 3 {
                    0 | 1 if size > self.output_limit(sink) - sink.written() => {
                        return Err(FormatError::Zstd("decoded data exceeds output limit"));
                    }
                    0 => 0, // Consume the header, then borrow the raw payload on each push.
                    2 => size,
                    1 => 1, // RLE's size describes the output.
                    _ => return Err(FormatError::Zstd("reserved block type")),
                };
                Ok(3 + payload)
            }
            Phase::Checksum => Ok(4),
            Phase::Skip(len) | Phase::Raw { remaining: len, .. } => Ok(len),
        }
    }

    fn consume(&mut self, unit: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        match self.phase {
            Phase::Header => self.start_frame(unit, sink)?,
            Phase::Block => {
                let header = u32::from_le_bytes([unit[0], unit[1], unit[2], 0]);
                let size = header >> 3;
                if unit[0] & 6 == 0 && size != 0 {
                    self.phase = Phase::Raw {
                        remaining: size as usize,
                        last: unit[0] & 1 != 0,
                    };
                } else {
                    self.decode_block(header, &unit[3..], sink)?;
                }
            }
            Phase::Checksum => {
                let checksum = read_u32(unit);
                if self.checksum.take().map(|h| h.finish() as u32) != Some(checksum) {
                    return Err(FormatError::Zstd("frame checksum mismatch"));
                }
                self.phase = Phase::Header;
            }
            Phase::Skip(_) | Phase::Raw { .. } => {
                return Err(FormatError::Zstd("unexpected payload"));
            }
        }
        Ok(())
    }

    fn start_frame(&mut self, unit: &[u8], sink: &RowSink) -> Result<(), FormatError> {
        self.saw_frame = true;
        if SKIPPABLE.contains(&read_u32(unit)) {
            let size = read_u32(&unit[4..]) as usize;
            if size != 0 {
                self.phase = Phase::Skip(size);
            }
            return Ok(());
        }
        let descriptor = unit[4];
        let remaining = sink.capacity() - sink.written();
        // Single-segment windows are exactly the FCS. reset checks this
        // limit before creating or resetting the scratch buffers.
        let limit = if descriptor & 0x20 != 0 {
            DEFAULT_MAX_WINDOW_SIZE.min(remaining as u64)
        } else {
            DEFAULT_MAX_WINDOW_SIZE
        };
        self.frame.set_max_window_size(limit);
        self.frame
            .reset_with_reserve(unit, remaining.min(1024 * 1024))?;
        self.frame_end = if descriptor & 0xe0 != 0 {
            let size = self.frame.content_size();
            if size > remaining as u64 {
                return Err(FormatError::Zstd(
                    "frame content size exceeds TIFF block size",
                ));
            }
            Some(sink.written() + size as usize)
        } else {
            None
        };
        self.checksum = (descriptor & 4 != 0).then(XxHash64::default);
        self.phase = Phase::Block;
        Ok(())
    }

    fn output_limit(&self, sink: &RowSink) -> usize {
        self.frame_end.unwrap_or(sink.capacity())
    }

    fn decode_block(
        &mut self,
        header: u32,
        payload: &[u8],
        sink: &mut RowSink,
    ) -> Result<(), FormatError> {
        self.phase = Phase::Block;
        let (left, right) = self.frame.buffered_output();
        let retained = left.len() + right.len();
        // Feed a non-final block so ruzstd retains its match history and leaves
        // the optional checksum to our incremental frame parser.
        let last = header & 1 != 0;
        let header = (header & !1).to_le_bytes();
        self.frame.decode_blocks(
            header[..3].chain(payload),
            BlockDecodingStrategy::UptoBlocks(1),
        )?;
        let (left, right) = self.frame.buffered_output();
        let new_len = left.len() + right.len() - retained;
        if new_len > self.frame.block_maximum_size() {
            return Err(FormatError::Zstd("oversized block"));
        }
        let room = self.output_limit(sink) - sink.written();
        let dst = sink.spare()[..room]
            .get_mut(..new_len)
            .ok_or(FormatError::Zstd("decoded data exceeds output limit"))?;
        // The retained history may end in either half of the ring.
        let right = &right[retained.saturating_sub(left.len())..];
        let left = &left[retained.min(left.len())..];
        dst[..left.len()].copy_from_slice(left);
        dst[left.len()..].copy_from_slice(right);
        if let Some(checksum) = &mut self.checksum {
            checksum.write(dst);
        }
        // ruzstd matches against its own history, so rows may now be reversed in place.
        sink.commit(new_len)?;
        self.frame
            .collect_to_writer(std::io::sink())
            .map_err(|_| FormatError::Zstd("failed to discard published output"))?;
        if last {
            if self.frame_end.is_some_and(|end| sink.written() != end) {
                return Err(FormatError::Zstd("frame content size mismatch"));
            }
            self.phase = if self.checksum.is_some() {
                Phase::Checksum
            } else {
                Phase::Header
            };
        }
        Ok(())
    }
}

impl BlockCodec for ZstdDecoder {
    // Only further frames, skippable ones included, may follow a frame.
    const TRAILING: Trailing = Trailing::Reject;

    fn push(&mut self, mut input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        let mut pending = std::mem::take(&mut self.pending);
        while !input.is_empty() {
            if let Phase::Skip(remaining) = self.phase {
                let skip = remaining.min(input.len());
                input = &input[skip..];
                self.phase = if skip == remaining {
                    Phase::Header
                } else {
                    Phase::Skip(remaining - skip)
                };
                continue;
            }
            if let Phase::Raw { remaining, last } = self.phase {
                let n = remaining.min(input.len());
                let header = ((n as u32) << 3) | u32::from(last && n == remaining);
                self.decode_block(header, &input[..n], sink)?;
                if n < remaining {
                    self.phase = Phase::Raw {
                        remaining: remaining - n,
                        last,
                    };
                }
                input = &input[n..];
                continue;
            }
            if pending.is_empty() {
                let size = self.unit_len(input, sink)?;
                if input.len() >= size {
                    let (unit, rest) = input.split_at(size);
                    self.consume(unit, sink)?;
                    input = rest;
                    continue;
                }
                self.needed = size;
            }
            let take = (self.needed - pending.len()).min(input.len());
            pending.extend_from_slice(&input[..take]);
            input = &input[take..];
            if pending.len() == self.needed {
                self.needed = self.unit_len(&pending, sink)?;
                if pending.len() == self.needed {
                    self.consume(&pending, sink)?;
                    pending.clear();
                }
            }
        }
        self.pending = pending;
        Ok(())
    }

    fn finish(&mut self, _sink: &mut RowSink) -> Result<(), FormatError> {
        if !self.saw_frame || self.phase != Phase::Header || !self.pending.is_empty() {
            return Err(FormatError::Zstd("incomplete frame"));
        }
        Ok(())
    }
}
