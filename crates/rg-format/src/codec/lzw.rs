use super::{BlockCodec, Trailing};
use crate::FormatError;
use crate::sink::RowSink;

const CLEAR: u16 = 256;
const EOI: u16 = 257;
const FIRST: u16 = 258;
const TABLE_SIZE: usize = 4096;

// The dictionary fits in 32 KiB. Length uses the high 12 bits. Short phrases
// fit inline. Long phrases keep their first byte, up to four suffix bytes
// (right-aligned), and the 12-bit code for the preceding complete group.
#[derive(Clone, Copy, Default)]
struct Phrase(u64);

impl Phrase {
    fn len(self) -> usize {
        (self.0 >> 52) as usize
    }

    fn first(self) -> u8 {
        self.0 as u8
    }

    fn prefix(self) -> usize {
        ((self.0 >> 40) & 0xfff) as usize
    }

    fn suffix(self) -> [u8; 4] {
        ((self.0 >> 8) as u32).to_le_bytes()
    }

    fn append(self, prefix: u16, byte: u8) -> Self {
        let len = self.len();
        if len < 6 {
            return Self((self.0 + (1 << 52)) | (u64::from(byte) << (8 * len)));
        }
        let link = if (len - 6) % 4 == 0 {
            u64::from(prefix)
        } else {
            self.prefix() as u64
        };
        let suffix = ((self.0 >> 16) & 0xffffff) | (u64::from(byte) << 24);
        Self((((len + 1) as u64) << 52) | (link << 40) | (suffix << 8) | u64::from(self.first()))
    }

    fn write(mut self, dst: &mut [u8], table: &[Phrase]) -> Result<usize, FormatError> {
        let len = self.len();
        if len <= 6 && dst.len() >= 8 {
            dst[..8].copy_from_slice(&self.0.to_le_bytes());
        } else {
            let dst = dst
                .get_mut(..len)
                .ok_or(FormatError::Lzw("phrase exceeds TIFF block size"))?;
            let (inline, suffixes) = dst.split_at_mut(len.min(6));
            let (groups, partial) = suffixes.as_chunks_mut::<4>();
            if !partial.is_empty() {
                partial.copy_from_slice(&self.suffix()[4 - partial.len()..]);
                self = table[self.prefix()];
            }
            for group in groups.iter_mut().rev() {
                *group = self.suffix();
                self = table[self.prefix()];
            }
            inline.copy_from_slice(&self.0.to_le_bytes()[..inline.len()]);
        }
        Ok(len)
    }
}

enum LzwState {
    /// No bytes pushed yet; avoids allocating the 32 KiB streaming table when a
    /// whole block arrives in one shot (`push_partial(..., last: true)`).
    Idle,
    /// Whole-block fast path completed via `tifflzw::LzwDecoder`.
    Done,
    /// Incremental streaming decoder for multi-chunk network pushes.
    Streaming(Box<StreamingLzw>),
}

pub(super) struct LzwBlockDecoder {
    state: LzwState,
}

struct StreamingLzw {
    // Prefix links always point to an older entry. Never reference predictor-reversed pixels.
    table: Box<[Phrase]>,
    next: u16,
    // The last phrase written and its code. Unset at the start and after CLEAR.
    previous: Option<(Phrase, u16)>,
    width: u8,
    bits: u64,
    available: u8,
    ended: bool,
}

#[inline(never)]
fn decode_whole_tifflzw(input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
    let mut decoder = tifflzw::LzwDecoder::new();
    let is_short = sink.is_short();
    let dst = sink.spare();
    let map_err = |err: tifflzw::Error| match err {
        tifflzw::Error::InvalidStream(msg) => FormatError::Lzw(msg),
        tifflzw::Error::OutputOverflow { .. } => FormatError::Lzw("phrase exceeds TIFF block size"),
        tifflzw::Error::MissingEoi => FormatError::Lzw("missing EOI code"),
        _ => FormatError::Lzw("LZW decode error"),
    };
    let written = if is_short {
        decoder.decode_prefix(input, dst).map_err(map_err)?
    } else {
        match decoder.decode_complete(input, dst) {
            Ok(n) => n,
            Err(tifflzw::Error::MissingEoi) => {
                // TIFF readers accept a missing EOI once all expected rows are present;
                // `decode_complete` already verified there are no invalid codes or
                // output overflows, so `decode_prefix` yields the exact byte count and
                // `sink.validate()` will report `TruncatedBlock` if rows are missing.
                decoder.decode_prefix(input, dst).map_err(map_err)?
            }
            Err(err) => return Err(map_err(err)),
        }
    };
    sink.commit(written)?;
    Ok(())
}

impl LzwBlockDecoder {
    pub(super) fn new() -> Self {
        Self {
            state: LzwState::Idle,
        }
    }

    /// Decode a chunk when the caller knows whether it completes the block.
    /// A single-chunk whole block (`last == true` from `Idle`) takes the
    /// `tifflzw` fast path; multi-chunk streams use incremental row decoding.
    pub(super) fn push_partial(
        &mut self,
        input: &[u8],
        sink: &mut RowSink,
        last: bool,
    ) -> Result<(), FormatError> {
        match &mut self.state {
            LzwState::Done => Ok(()),
            LzwState::Idle if last => {
                decode_whole_tifflzw(input, sink)?;
                self.state = LzwState::Done;
                Ok(())
            }
            LzwState::Idle => {
                let mut streaming = Box::new(StreamingLzw::new());
                streaming.push(input, sink)?;
                self.state = LzwState::Streaming(streaming);
                Ok(())
            }
            LzwState::Streaming(streaming) => streaming.push(input, sink),
        }
    }
}

impl StreamingLzw {
    fn new() -> Self {
        let mut table = vec![Phrase::default(); TABLE_SIZE].into_boxed_slice();
        for (literal, entry) in table[..256].iter_mut().enumerate() {
            *entry = Phrase(1 << 52 | literal as u64);
        }
        Self {
            table,
            next: FIRST,
            previous: None,
            width: 9,
            bits: 0,
            available: 0,
            ended: false,
        }
    }

    #[inline]
    fn code(&mut self, input: &mut &[u8]) -> Option<u16> {
        if self.available < self.width {
            if let Some((word, rest)) = input.split_first_chunk::<4>() {
                self.bits = (self.bits << 32) | u64::from(u32::from_be_bytes(*word));
                self.available += 32;
                *input = rest;
            } else {
                while self.available < self.width {
                    let (&byte, rest) = input.split_first()?;
                    self.bits = (self.bits << 8) | u64::from(byte);
                    self.available += 8;
                    *input = rest;
                }
            }
        }
        self.available -= self.width;
        Some(((self.bits >> self.available) as u16) & ((1 << self.width) - 1))
    }

    #[inline]
    fn insert(&mut self, (previous, code): (Phrase, u16), byte: u8) -> Phrase {
        let entry = previous.append(code, byte);
        self.table[usize::from(self.next)] = entry;
        self.next += 1;
        if self.width < 12 && self.next == (1 << self.width) - 1 {
            self.width += 1;
        }
        entry
    }

    fn repeat_previous(
        &mut self,
        previous: (Phrase, u16),
        code: u16,
        sink: &mut RowSink,
    ) -> Result<(), FormatError> {
        // Without a predictor the previous phrase is still verbatim in the
        // output, including when it was published on an earlier push.
        let first = previous.0.first();
        if !sink.repeat_tail(previous.0.len(), first) {
            return Err(FormatError::Lzw("phrase exceeds TIFF block size"));
        }
        self.previous = Some((self.insert(previous, first), code));
        Ok(())
    }
}

impl StreamingLzw {
    /// Write `phrase` at the output cursor, never past the row horizon. Under a short
    /// horizon a crossing phrase is expanded aside and only its prefix is stored. A
    /// whole-block horizon keeps the strict "phrase exceeds TIFF block size" error.
    fn write_phrase(&self, phrase: Phrase, sink: &mut RowSink) -> Result<(), FormatError> {
        let short = sink.is_short();
        let dst = sink.spare();
        if phrase.len() <= dst.len() || !short {
            let n = phrase.write(dst, &self.table)?;
            sink.advance(n);
            return Ok(());
        }
        let room = dst.len();
        let mut whole = vec![0; phrase.len().max(8)];
        phrase.write(&mut whole, &self.table)?;
        dst.copy_from_slice(&whole[..room]);
        sink.advance(room);
        Ok(())
    }

    fn push(&mut self, mut input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        // Stop expanding codes once the horizon's rows are written.
        while !self.ended && !sink.past_horizon() {
            let Some(code) = self.code(&mut input) else {
                break;
            };
            match code {
                CLEAR => {
                    self.next = FIRST;
                    self.previous = None;
                    self.width = 9;
                    continue;
                }
                EOI => {
                    self.ended = true;
                    break;
                }
                _ => {}
            }

            let index = usize::from(code);
            let first = if code < self.next {
                self.table[index].first()
            } else if code == self.next
                && let Some(previous) = self.previous
            {
                // KwKwK refers to the entry we're about to define.
                if sink.raw_history().is_some() {
                    self.repeat_previous(previous, code, sink)?;
                    continue;
                }
                previous.0.first()
            } else {
                return Err(FormatError::Lzw("undefined dictionary code"));
            };

            if let Some(previous) = self.previous
                && usize::from(self.next) < TABLE_SIZE
            {
                self.insert(previous, first);
            }
            let phrase = self.table[index];
            self.write_phrase(phrase, sink)?;
            self.previous = Some((phrase, code));
        }
        // Publish once per push, so a failing push exposes none of its rows.
        sink.commit(0)?;
        Ok(())
    }
}

impl BlockCodec for LzwBlockDecoder {
    // Input after EOI is dropped. Without EOI, a data code past a full block is
    // oversized output and fails.
    const TRAILING: Trailing = Trailing::Ignore;

    fn push(&mut self, input: &[u8], sink: &mut RowSink) -> Result<(), FormatError> {
        self.push_partial(input, sink, false)
    }

    fn finish(&mut self, _sink: &mut RowSink) -> Result<(), FormatError> {
        // TIFF readers accept a missing EOI once all expected rows are present.
        Ok(())
    }
}
