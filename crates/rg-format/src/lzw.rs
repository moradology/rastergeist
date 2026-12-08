use super::{BlockOutput, FormatError};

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

pub struct LzwBlockDecoder {
    pub(super) output: BlockOutput,
    // Prefix links always point to an older entry. Never reference predictor-reversed pixels.
    table: Box<[Phrase]>,
    next: u16,
    previous: Phrase,
    previous_code: u16,
    width: u8,
    bits: u64,
    available: u8,
    ended: bool,
}

impl LzwBlockDecoder {
    pub(super) fn new(output: BlockOutput) -> Self {
        let mut table = vec![Phrase::default(); TABLE_SIZE].into_boxed_slice();
        for (literal, entry) in table[..256].iter_mut().enumerate() {
            *entry = Phrase(1 << 52 | literal as u64);
        }
        Self {
            output,
            table,
            next: FIRST,
            previous: Phrase(0),
            previous_code: 0,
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

    pub(super) fn push_bytes(&mut self, mut input: &[u8]) -> Result<u32, FormatError> {
        // Stop expanding codes once the horizon's rows are written. At most the phrase
        // that crossed it lands past `limit`, and those bytes are never published.
        while !self.ended && !self.output.past_horizon() {
            let Some(code) = self.code(&mut input) else {
                break;
            };
            match code {
                CLEAR => {
                    self.next = FIRST;
                    self.previous = Phrase(0);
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
            } else if code == self.next && self.previous.0 != 0 {
                // KwKwK refers to the entry we're about to define.
                if self.output.spec.predictor == super::Predictor::None {
                    self.repeat_previous(code)?;
                    continue;
                }
                self.previous.first()
            } else {
                return Err(FormatError::Lzw("undefined dictionary code"));
            };

            if self.previous.0 != 0 && usize::from(self.next) < TABLE_SIZE {
                self.insert(first);
            }
            let phrase = self.table[index];
            self.output.written +=
                phrase.write(&mut self.output.buf[self.output.written..], &self.table)?;
            self.previous = phrase;
            self.previous_code = code;
        }
        self.output.advance_watermark()
    }

    #[inline]
    fn insert(&mut self, byte: u8) -> Phrase {
        let entry = self.previous.append(self.previous_code, byte);
        self.table[usize::from(self.next)] = entry;
        self.next += 1;
        if self.width < 12 && self.next == (1 << self.width) - 1 {
            self.width += 1;
        }
        entry
    }

    fn repeat_previous(&mut self, code: u16) -> Result<(), FormatError> {
        // Without a predictor the previous phrase is still verbatim in the
        // output, including when it was published on an earlier push.
        let n = self.previous.len();
        let first = self.previous.first();
        let start = self.output.written;
        let (previous, dst) = self.output.buf.split_at_mut(start);
        let dst = dst
            .get_mut(..n + 1)
            .ok_or(FormatError::Lzw("phrase exceeds TIFF block size"))?;
        dst[..n].copy_from_slice(&previous[start - n..]);
        dst[n] = first;
        self.output.written += n + 1;
        self.previous = self.insert(first);
        self.previous_code = code;
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<u32, FormatError> {
        // TIFF readers accept a missing EOI once all expected rows are present.
        self.output.finish()
    }
}
