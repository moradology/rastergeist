use std::hash::Hasher;
use std::io::Read;

use ruzstd::decoding::{BlockDecodingStrategy, DEFAULT_MAX_WINDOW_SIZE, FrameDecoder};
use twox_hash::XxHash64;

use super::{BlockOutput, FormatError};

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Header,
    Block,
    Raw { remaining: usize, last: bool },
    Checksum,
    Skip(usize),
}

pub struct ZstdDecoder {
    pub(super) output: BlockOutput,
    frame: Box<FrameDecoder>,
    phase: Phase,
    // Only a split header, block, or checksum is staged. Whole units are borrowed.
    pending: Vec<u8>,
    needed: usize,
    frame_end: Option<usize>,
    checksum: Option<XxHash64>,
    saw_frame: bool,
    /// Bytes ruzstd regenerated (raw, RLE and executed sequences). With a short row
    /// horizon this stops at the horizon, even inside a single block.
    pub(super) regenerated: usize,
}

const SKIPPABLE: std::ops::RangeInclusive<u32> = 0x184d2a50..=0x184d2a5f;

// unit_len has already established the length of each fixed-width field.
fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(*bytes.first_chunk().expect("complete Zstd field"))
}

impl ZstdDecoder {
    pub(super) fn new(output: BlockOutput) -> Self {
        Self {
            output,
            frame: Box::default(),
            phase: Phase::Header,
            pending: Vec::new(),
            needed: 0,
            frame_end: None,
            checksum: None,
            saw_frame: false,
            regenerated: 0,
        }
    }

    // Determine the size of the next complete unit, or the header prefix needed
    // to determine it. This keeps partially consumed readers out of FrameDecoder.
    fn unit_len(&self, data: &[u8]) -> Result<usize, FormatError> {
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
                    0 | 1 if size > self.output_limit() - self.output.written => {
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

    pub(super) fn push_bytes(&mut self, mut input: &[u8]) -> Result<u32, FormatError> {
        let mut pending = std::mem::take(&mut self.pending);
        // A short horizon ends decoding at the first block boundary past it.
        while !input.is_empty() && !self.output.past_horizon() {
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
                // Copy raw payload only up to the row horizon.
                let mut n = remaining.min(input.len());
                if self.output.stop_row < self.output.spec.height {
                    n = n.min(self.output.limit - self.output.written);
                }
                let header = ((n as u32) << 3) | u32::from(last && n == remaining);
                self.decode_block(header, &input[..n])?;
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
                let size = self.unit_len(input)?;
                if input.len() >= size {
                    let (unit, rest) = input.split_at(size);
                    self.consume(unit)?;
                    input = rest;
                    continue;
                }
                self.needed = size;
            }
            let take = (self.needed - pending.len()).min(input.len());
            pending.extend_from_slice(&input[..take]);
            input = &input[take..];
            if pending.len() == self.needed {
                self.needed = self.unit_len(&pending)?;
                if pending.len() == self.needed {
                    self.consume(&pending)?;
                    pending.clear();
                }
            }
        }
        self.pending = pending;
        Ok(self.output.watermark)
    }

    fn consume(&mut self, unit: &[u8]) -> Result<(), FormatError> {
        match self.phase {
            Phase::Header => self.start_frame(unit)?,
            Phase::Block => {
                let header = u32::from_le_bytes([unit[0], unit[1], unit[2], 0]);
                let size = header >> 3;
                if unit[0] & 6 == 0 && size != 0 {
                    self.phase = Phase::Raw {
                        remaining: size as usize,
                        last: unit[0] & 1 != 0,
                    };
                } else {
                    self.decode_block(header, &unit[3..])?;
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

    fn start_frame(&mut self, unit: &[u8]) -> Result<(), FormatError> {
        self.saw_frame = true;
        if SKIPPABLE.contains(&read_u32(unit)) {
            let size = read_u32(&unit[4..]) as usize;
            if size != 0 {
                self.phase = Phase::Skip(size);
            }
            return Ok(());
        }
        let descriptor = unit[4];
        let remaining = self.output.buf.len() - self.output.written;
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
            Some(self.output.written + size as usize)
        } else {
            None
        };
        self.checksum = (descriptor & 4 != 0).then(XxHash64::default);
        self.phase = Phase::Block;
        Ok(())
    }

    fn output_limit(&self) -> usize {
        self.frame_end.unwrap_or(self.output.buf.len())
    }

    fn decode_block(&mut self, header: u32, payload: &[u8]) -> Result<(), FormatError> {
        self.phase = Phase::Block;
        let (left, right) = self.frame.buffered_output();
        let retained = left.len() + right.len();
        // Feed a non-final block so ruzstd retains its match history and leaves
        // the optional checksum to our incremental frame parser.
        let last = header & 1 != 0;
        let header = (header & !1).to_le_bytes();
        // A short horizon makes ruzstd stop RLE fills, raw copies and sequence execution
        // at the horizon, even in the middle of a 128 KiB block. A whole-block horizon keeps
        // full decoding so oversized blocks are still rejected below.
        let strategy = if self.output.stop_row < self.output.spec.height {
            BlockDecodingStrategy::BlockPrefix(self.output.limit - self.output.written)
        } else {
            BlockDecodingStrategy::UptoBlocks(1)
        };
        self.frame
            .decode_blocks(header[..3].chain(payload), strategy)?;
        let (left, right) = self.frame.buffered_output();
        let new_len = left.len() + right.len() - retained;
        self.regenerated += new_len;
        if new_len > self.frame.block_maximum_size() {
            return Err(FormatError::Zstd("oversized block"));
        }
        let limit = self.output_limit();
        let written = self.output.written;
        if self.output.buf[written..limit].len() < new_len {
            return Err(FormatError::Zstd("decoded data exceeds output limit"));
        }
        // Copy only up to the row horizon. Bytes past it are never stored or un-predicted.
        let keep = new_len.min(self.output.limit.saturating_sub(written));
        let dst = &mut self.output.buf[written..written + keep];
        // The retained history may end in either half of the ring.
        let right = &right[retained.saturating_sub(left.len())..];
        let left = &left[retained.min(left.len())..];
        let (head, tail) = dst.split_at_mut(left.len().min(keep));
        head.copy_from_slice(&left[..head.len()]);
        tail.copy_from_slice(&right[..tail.len()]);
        if let Some(checksum) = &mut self.checksum {
            checksum.write(dst);
        }
        self.output.written += keep;
        self.output.advance_watermark()?;
        self.frame
            .collect_to_writer(std::io::sink())
            .map_err(|_| FormatError::Zstd("failed to discard published output"))?;
        // Stopped at the horizon: the frame trailer and checksum are never read.
        if self.output.past_horizon() {
            return Ok(());
        }
        if last {
            if self.frame_end.is_some_and(|end| self.output.written != end) {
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

    pub(super) fn finish(&self) -> Result<u32, FormatError> {
        if !self.saw_frame || self.phase != Phase::Header || !self.pending.is_empty() {
            return Err(FormatError::Zstd("incomplete frame"));
        }
        self.output.finish()
    }
}
