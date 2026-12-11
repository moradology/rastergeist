use std::hash::Hasher;
use std::io::Read;

use ruzstd::decoding::{BlockDecodingStrategy, DEFAULT_MAX_WINDOW_SIZE, FrameDecoder};
use twox_hash::XxHash64;

use super::{BlockCodec, Trailing};
use crate::FormatError;
use crate::sink::RowSink;

/// Worst-case retained and transient decoder allocations at an enforced frame
/// window. Does not include the row sink, predictor or input relay.
pub fn zstd_scratch_bytes(window: usize, compressed_len: usize) -> Option<usize> {
    let block = window.min(128 << 10);
    let compressed = compressed_len.min((128 << 10) + 3);
    // Ring growth holds old and new allocations concurrently.
    // The literal Vec can grow to 2 blocks and the sequence Vec to
    // 8 blocks (12 bytes per sequence, at least 3 output bytes).
    // Also retain the pending compressed unit and its parser copy,
    // each with amortized Vec growth, and Huffman/FSE tables.
    window
        .checked_add(block)?
        .checked_add(1)?
        .checked_mul(3)?
        .checked_add(block.checked_mul(10)?)?
        .checked_add(compressed.checked_mul(4)?)?
        .checked_add(64 << 10)
}

/// Decode the first frame's Window_Descriptor (or single-segment content
/// size). Eighteen bytes cover every standard Zstandard frame header.
pub fn zstd_frame_window(prefix: &[u8], decoded_len: usize, _compressed_len: u32) -> Option<u32> {
    let Parsed::Done(
        FrameHeader::Standard {
            bytes,
            single_segment,
            ..
        },
        _,
    ) = FrameHeader::parse(prefix).ok()?
    else {
        return None;
    };
    let len = [usize::from(single_segment), 2, 4, 8][usize::from(bytes[4] >> 6)];
    let mut word = [0u8; 8];
    word[..len].copy_from_slice(&bytes[bytes.len() - len..]);
    let content_size = u64::from_le_bytes(word) + if len == 2 { 256 } else { 0 };
    if len != 0 && content_size != decoded_len as u64 {
        // Explicit content size that does not match the block implies
        // concatenated frames whose later frames may declare a larger window.
        return None;
    }
    let window = if single_segment {
        content_size
    } else {
        let descriptor = bytes[5];
        let base = 1u64 << (10 + (descriptor >> 3));
        base + (base / 8) * u64::from(descriptor & 7)
    };
    u32::try_from(window).ok()
}

enum Phase {
    Header,
    Skip(usize),
    Frame(FrameState),
}

struct FrameState {
    unit: Unit,
    // Output position implied by the declared content size.
    end: Option<usize>,
    checksum: Option<XxHash64>,
}

/// What comes next inside a frame.
#[derive(Clone, Copy)]
enum Unit {
    BlockHeader,
    Raw {
        remaining: usize,
        last: bool,
    },
    // Unpublished output still lives in ruzstd's history, independent of the row sink.
    Drain {
        offset: usize,
        remaining: usize,
        last: bool,
    },
    Checksum,
}

/// Result of parsing a prefix of the stream.
enum Parsed<T> {
    /// Not enough input: at least this many bytes are required.
    Need(usize),
    /// A value and the number of bytes it occupies.
    Done(T, usize),
}

/// One complete piece of the stream, parsed.
enum Item<'a> {
    Frame(FrameHeader<'a>),
    Block(BlockHeader, &'a [u8]),
    Checksum(u32),
}

enum FrameHeader<'a> {
    Skippable {
        size: usize,
    },
    Standard {
        bytes: &'a [u8],
        single_segment: bool,
        has_content_size: bool,
        has_checksum: bool,
    },
}

const SKIPPABLE: std::ops::RangeInclusive<u32> = 0x184d2a50..=0x184d2a5f;

impl<'a> FrameHeader<'a> {
    fn parse(data: &'a [u8]) -> Result<Parsed<Self>, FormatError> {
        let Some(magic) = data.first_chunk::<4>() else {
            return Ok(Parsed::Need(4));
        };
        let magic = u32::from_le_bytes(*magic);
        if SKIPPABLE.contains(&magic) {
            let Some(&[.., a, b, c, d]) = data.first_chunk::<8>() else {
                return Ok(Parsed::Need(8));
            };
            let size = u32::from_le_bytes([a, b, c, d]) as usize;
            return Ok(Parsed::Done(Self::Skippable { size }, 8));
        }
        // Concatenated frames each start with magic, so trailing zeros are invalid.
        if magic != 0xfd2fb528 {
            return Err(FormatError::Zstd("bad frame magic"));
        }
        let Some(&descriptor) = data.get(4) else {
            return Ok(Parsed::Need(5));
        };
        if descriptor & 8 != 0 {
            return Err(FormatError::Zstd("reserved frame descriptor bit"));
        }
        let single_segment = descriptor & 32 != 0;
        let single = usize::from(single_segment);
        let dict = [0, 1, 2, 4][usize::from(descriptor & 3)];
        let size = [single, 2, 4, 8][usize::from(descriptor >> 6)];
        let len = 5 + (1 - single) + dict + size;
        let Some(bytes) = data.get(..len) else {
            return Ok(Parsed::Need(len));
        };
        let header = Self::Standard {
            bytes,
            single_segment,
            has_content_size: size != 0,
            has_checksum: descriptor & 4 != 0,
        };
        Ok(Parsed::Done(header, len))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum BlockKind {
    Raw,
    Rle,
    Compressed,
}

#[derive(Clone, Copy)]
struct BlockHeader {
    kind: BlockKind,
    // Output size for raw and RLE blocks, payload size for compressed blocks.
    size: usize,
    last: bool,
}

impl BlockHeader {
    fn parse([a, b, c]: [u8; 3]) -> Result<Self, FormatError> {
        let kind = match (a >> 1) & 3 {
            0 => BlockKind::Raw,
            1 => BlockKind::Rle,
            2 => BlockKind::Compressed,
            _ => return Err(FormatError::Zstd("reserved block type")),
        };
        Ok(Self {
            kind,
            size: (u32::from_le_bytes([a, b, c, 0]) >> 3) as usize,
            last: a & 1 != 0,
        })
    }

    // Serialize as a non-final block, so ruzstd retains its match history and
    // leaves the optional checksum to our incremental frame parser.
    fn non_final_bytes(self) -> [u8; 3] {
        let kind = match self.kind {
            BlockKind::Raw => 0,
            BlockKind::Rle => 1,
            BlockKind::Compressed => 2,
        };
        let [a, b, c, _] = (((self.size as u32) << 3) | (kind << 1)).to_le_bytes();
        [a, b, c]
    }
}

impl FrameState {
    fn output_limit(&self, sink: &RowSink) -> usize {
        self.end.unwrap_or(sink.capacity())
    }

    // Raw payloads are not part of the item: they are borrowed on each push.
    fn parse_block<'a>(
        &self,
        data: &'a [u8],
        block_maximum: usize,
        sink: &RowSink,
    ) -> Result<Parsed<Item<'a>>, FormatError> {
        let Some(&bytes) = data.first_chunk::<3>() else {
            return Ok(Parsed::Need(3));
        };
        let header = BlockHeader::parse(bytes)?;
        if header.size > block_maximum {
            return Err(FormatError::Zstd("oversized block"));
        }
        if header.kind != BlockKind::Compressed
            && header.size > self.output_limit(sink) - sink.written()
        {
            return Err(FormatError::Zstd("decoded data exceeds output limit"));
        }
        let len = 3 + match header.kind {
            BlockKind::Raw => 0,
            BlockKind::Rle => 1,
            BlockKind::Compressed => header.size,
        };
        Ok(match data.get(3..len) {
            Some(payload) => Parsed::Done(Item::Block(header, payload), len),
            None => Parsed::Need(len),
        })
    }

    /// Decode and publish one block. Returns whether the frame is now complete.
    fn decode_block(
        &mut self,
        decoder: &mut FrameDecoder,
        header: BlockHeader,
        payload: &[u8],
        sink: &mut RowSink,
        regenerated: &mut usize,
    ) -> Result<bool, FormatError> {
        let (left, right) = decoder.buffered_output();
        let retained = left.len() + right.len();
        // A short horizon makes ruzstd stop RLE fills, raw copies and sequence execution
        // at the horizon, even inside one 128 KiB block. A whole-block horizon keeps full
        // decoding so oversized blocks are still rejected below.
        let strategy = if sink.is_short() {
            BlockDecodingStrategy::BlockPrefix(sink.horizon_room())
        } else {
            BlockDecodingStrategy::UptoBlocks(1)
        };
        decoder.decode_blocks(header.non_final_bytes().chain(payload), strategy)?;
        let (left, right) = decoder.buffered_output();
        let new_len = left.len() + right.len() - retained;
        *regenerated += new_len;
        if new_len > decoder.block_maximum_size() {
            return Err(FormatError::Zstd("oversized block"));
        }
        let room = self.output_limit(sink) - sink.written();
        if new_len > room {
            return Err(FormatError::Zstd("decoded data exceeds output limit"));
        }
        // Store only up to the row horizon: bytes past it are never copied or un-predicted.
        let keep = new_len.min(sink.horizon_room());
        self.unit = Unit::Drain {
            offset: retained,
            remaining: keep,
            last: header.last,
        };
        self.drain(decoder, sink)
    }

    fn drain(
        &mut self,
        decoder: &mut FrameDecoder,
        sink: &mut RowSink,
    ) -> Result<bool, FormatError> {
        let Unit::Drain {
            mut offset,
            mut remaining,
            last,
        } = self.unit
        else {
            unreachable!()
        };
        let (left, right) = decoder.buffered_output();
        while remaining != 0 {
            let dst = sink.spare();
            if dst.is_empty() {
                self.unit = Unit::Drain {
                    offset,
                    remaining,
                    last,
                };
                return Ok(false);
            }
            let n = remaining.min(dst.len());
            let dst = &mut dst[..n];
            let suffix = &left[offset.min(left.len())..];
            let (head, tail) = dst.split_at_mut(n.min(suffix.len()));
            head.copy_from_slice(&suffix[..head.len()]);
            let start = offset.saturating_sub(left.len());
            tail.copy_from_slice(&right[start..start + tail.len()]);
            if let Some(checksum) = &mut self.checksum {
                checksum.write(dst);
            }
            sink.commit(n)?;
            offset += n;
            remaining -= n;
        }
        decoder
            .collect_to_writer(std::io::sink())
            .map_err(|_| FormatError::Zstd("failed to discard published output"))?;
        // Stopped at the horizon: the cut frame cannot continue, and its trailer and
        // checksum are never read.
        if sink.past_horizon() {
            return Ok(false);
        }
        if !last {
            self.unit = Unit::BlockHeader;
            return Ok(false);
        }
        if self.end.is_some_and(|end| sink.written() != end) {
            return Err(FormatError::Zstd("frame content size mismatch"));
        }
        self.unit = Unit::Checksum;
        Ok(self.checksum.is_none())
    }
}

pub(super) struct ZstdDecoder {
    frame: Box<FrameDecoder>,
    phase: Phase,
    // Only a split header, block, or checksum is staged. Whole units are borrowed.
    pending: Vec<u8>,
    saw_frame: bool,
    pub(super) window_limit: u64,
    /// Bytes ruzstd regenerated (raw, RLE and executed sequences). With a short row
    /// horizon this stops at the horizon, even inside a single block.
    pub(super) regenerated: usize,
}

impl ZstdDecoder {
    pub(super) fn new() -> Self {
        Self {
            frame: Box::default(),
            phase: Phase::Header,
            pending: Vec::new(),
            saw_frame: false,
            window_limit: DEFAULT_MAX_WINDOW_SIZE,
            regenerated: 0,
        }
    }

    /// A compressed block may already have been cut at the short horizon by ruzstd
    /// while a small output ring is still draining the preceding rows. Extending it
    /// now would skip the discarded suffix, exactly as for an already stopped sink.
    pub(super) fn cut_at_horizon(&self, sink: &RowSink) -> bool {
        sink.is_short()
            && matches!(&self.phase, Phase::Frame(FrameState {
            unit: Unit::Drain { remaining, .. }, ..
        }) if *remaining == sink.horizon_room())
    }

    // Parse the next item, or report the prefix needed to make progress. This
    // keeps partially consumed readers out of FrameDecoder.
    fn parse<'a>(&self, data: &'a [u8], sink: &RowSink) -> Result<Parsed<Item<'a>>, FormatError> {
        match &self.phase {
            Phase::Header => Ok(match FrameHeader::parse(data)? {
                Parsed::Need(len) => Parsed::Need(len),
                Parsed::Done(header, len) => Parsed::Done(Item::Frame(header), len),
            }),
            Phase::Frame(state) => match state.unit {
                Unit::BlockHeader => state.parse_block(data, self.frame.block_maximum_size(), sink),
                Unit::Checksum => Ok(match data.first_chunk::<4>() {
                    Some(&bytes) => Parsed::Done(Item::Checksum(u32::from_le_bytes(bytes)), 4),
                    None => Parsed::Need(4),
                }),
                Unit::Raw { .. } | Unit::Drain { .. } => {
                    Err(FormatError::Zstd("unexpected payload"))
                }
            },
            Phase::Skip(_) => Err(FormatError::Zstd("unexpected payload")),
        }
    }

    fn consume(&mut self, item: Item<'_>, sink: &mut RowSink) -> Result<(), FormatError> {
        match (item, &mut self.phase) {
            (Item::Frame(header), Phase::Header) => self.start_frame(header, sink)?,
            (Item::Block(header, payload), Phase::Frame(state)) => {
                if header.kind == BlockKind::Raw && header.size != 0 {
                    state.unit = Unit::Raw {
                        remaining: header.size,
                        last: header.last,
                    };
                } else if state.decode_block(
                    &mut self.frame,
                    header,
                    payload,
                    sink,
                    &mut self.regenerated,
                )? {
                    self.phase = Phase::Header;
                }
            }
            (Item::Checksum(expected), Phase::Frame(state)) => {
                if state.checksum.as_ref().map(|h| h.finish() as u32) != Some(expected) {
                    return Err(FormatError::Zstd("frame checksum mismatch"));
                }
                self.phase = Phase::Header;
            }
            _ => return Err(FormatError::Zstd("unexpected payload")),
        }
        Ok(())
    }

    fn start_frame(&mut self, header: FrameHeader, sink: &RowSink) -> Result<(), FormatError> {
        self.saw_frame = true;
        let (bytes, single_segment, has_content_size, has_checksum) = match header {
            FrameHeader::Skippable { size } => {
                if size != 0 {
                    self.phase = Phase::Skip(size);
                }
                return Ok(());
            }
            FrameHeader::Standard {
                bytes,
                single_segment,
                has_content_size,
                has_checksum,
            } => (bytes, single_segment, has_content_size, has_checksum),
        };
        let remaining = sink.capacity() - sink.written();
        // Single-segment windows are exactly the FCS. reset checks this
        // limit before creating or resetting the scratch buffers.
        let limit = if single_segment {
            DEFAULT_MAX_WINDOW_SIZE.min(remaining as u64)
        } else {
            DEFAULT_MAX_WINDOW_SIZE
        };
        self.frame.set_max_window_size(limit.min(self.window_limit));
        self.frame.reset_with_reserve(
            bytes,
            remaining
                .min(1024 * 1024)
                .min(usize::try_from(self.window_limit).unwrap_or(usize::MAX)),
        )?;
        let end = if has_content_size {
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
        self.phase = Phase::Frame(FrameState {
            unit: Unit::BlockHeader,
            end,
            checksum: has_checksum.then(XxHash64::default),
        });
        Ok(())
    }

    // Consume one header, block, or checksum, staging it if it is split across
    // pushes. Returns the number of input bytes used.
    fn push_item(&mut self, input: &[u8], sink: &mut RowSink) -> Result<usize, FormatError> {
        if self.pending.is_empty()
            && let Parsed::Done(item, len) = self.parse(input, sink)?
        {
            self.consume(item, sink)?;
            return Ok(len);
        }
        let mut pending = std::mem::take(&mut self.pending);
        let mut used = 0;
        loop {
            match self.parse(&pending, sink)? {
                Parsed::Done(item, _) => {
                    self.consume(item, sink)?;
                    pending.clear();
                    break;
                }
                Parsed::Need(len) => {
                    let take = (len - pending.len()).min(input.len() - used);
                    if take == 0 {
                        break;
                    }
                    pending.extend_from_slice(&input[used..used + take]);
                    used += take;
                }
            }
        }
        self.pending = pending;
        Ok(used)
    }
}

impl ZstdDecoder {
    pub(super) fn push_partial(
        &mut self,
        mut input: &[u8],
        sink: &mut RowSink,
    ) -> Result<usize, FormatError> {
        let len = input.len();
        loop {
            if sink.past_horizon() {
                return Ok(len);
            }
            if sink.window_full() {
                break;
            }
            if let Phase::Frame(state) = &mut self.phase
                && matches!(state.unit, Unit::Drain { .. })
            {
                if state.drain(&mut self.frame, sink)? {
                    self.phase = Phase::Header;
                }
                continue;
            }
            if input.is_empty() {
                break;
            }
            let used = match &mut self.phase {
                Phase::Skip(remaining) => {
                    let skip = (*remaining).min(input.len());
                    *remaining -= skip;
                    if *remaining == 0 {
                        self.phase = Phase::Header;
                    }
                    skip
                }
                Phase::Frame(state) => match state.unit {
                    Unit::Raw { remaining, last } => {
                        // Copy raw payload only up to the row horizon.
                        let n = remaining.min(input.len()).min(sink.spare().len());
                        let header = BlockHeader {
                            kind: BlockKind::Raw,
                            size: n,
                            last: last && n == remaining,
                        };
                        let done = state.decode_block(
                            &mut self.frame,
                            header,
                            &input[..n],
                            sink,
                            &mut self.regenerated,
                        )?;
                        if n < remaining {
                            state.unit = Unit::Raw {
                                remaining: remaining - n,
                                last,
                            };
                        } else if done {
                            self.phase = Phase::Header;
                        }
                        n
                    }
                    Unit::Drain { .. } => unreachable!(),
                    Unit::BlockHeader | Unit::Checksum => self.push_item(input, sink)?,
                },
                Phase::Header => self.push_item(input, sink)?,
            };
            input = &input[used..];
        }
        Ok(len - input.len())
    }
}

impl BlockCodec for ZstdDecoder {
    const TRAILING: Trailing = Trailing::Reject;
    fn push(&mut self, input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        if self.push_partial(input, sink)? != input.len() {
            return Err(FormatError::InvalidWindow);
        }
        Ok(())
    }

    fn finish(&mut self, _sink: &mut RowSink) -> Result<(), FormatError> {
        if !self.saw_frame || !matches!(self.phase, Phase::Header) || !self.pending.is_empty() {
            return Err(FormatError::Zstd("incomplete frame"));
        }
        Ok(())
    }
}
