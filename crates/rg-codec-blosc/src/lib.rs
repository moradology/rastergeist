//! Pure-Rust, panic-free Blosc1 decoder.
//!
//! Decodes the Blosc1 container format (format version 1/2, 16-byte header) as written by
//! C-Blosc 1.x (`numcodecs.Blosc`, Zarr v2, HDF5 filter 32001, ...):
//!
//! * filters: `NOSHUFFLE`, byte `SHUFFLE`, `BITSHUFFLE` (including the C-Blosc tail rules:
//!   blocks whose element count is not a multiple of 8 are stored verbatim, and the
//!   `blocksize % typesize` leftover bytes are never shuffled),
//! * split and non-split blocks (flag `0x10` plus the legacy split heuristic),
//! * `MEMCPYED` frames,
//! * inner codecs BloscLZ, LZ4 / LZ4HC (in-crate), Zlib (`zlib` feature, zlib-rs) and
//!   Zstd (`zstd` feature, ruzstd).
//!
//! Every header field and block offset is validated against the actual input and output
//! slices before use; malformed input yields a typed [`Error`], never a panic, and the
//! decoder never allocates more than `2 * min(blocksize, nbytes)` scratch bytes plus an
//! `8 * nblocks` extent table (which is bounded by the input length).

#![forbid(unsafe_code)]

mod blosclz;
mod lz4;
mod shuffle;

pub use shuffle::{bitunshuffle, unshuffle};

/// Length of the Blosc1 header.
pub const HEADER_LEN: usize = 16;
/// Flag: byte shuffle.
pub const FLAG_SHUFFLE: u8 = 0x01;
/// Flag: the payload is stored uncompressed after the header.
pub const FLAG_MEMCPYED: u8 = 0x02;
/// Flag: bit shuffle.
pub const FLAG_BITSHUFFLE: u8 = 0x04;
/// Reserved ("compressor flags from the future"); always rejected.
const FLAG_RESERVED: u8 = 0x08;
/// Flag: blocks are not split into `typesize` streams.
pub const FLAG_DONT_SPLIT: u8 = 0x10;

// C-Blosc constants that drive the (legacy-compatible) split decision.
const MAX_SPLITS: usize = 16;
const MIN_BUFFERSIZE: usize = 128;
/// `(INT_MAX - BLOSC_MAX_TYPESIZE * sizeof(int32_t)) / 3`, as in C-Blosc.
const MAX_BLOCKSIZE: u32 = (i32::MAX as u32 - 255 * 4) / 3;
/// Largest Zstd window accepted inside a Blosc block (bounds allocation on hostile frames).
#[cfg(feature = "zstd")]
const ZSTD_MAX_WINDOW: u64 = 8 << 20;

/// Typed decode error. [`Error::code`] gives the stable negative ABI code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Error {
    /// Input shorter than the header, `cbytes`, or a referenced region.
    Truncated = -1,
    /// Unknown Blosc format version or inner-codec format version.
    BadVersion = -2,
    /// Reserved flag bits set (or a Blosc2 extended header).
    BadFlags = -3,
    /// `typesize == 0`.
    BadTypesize = -4,
    /// `blocksize` is zero, too large, or inconsistent with the split layout.
    BadBlocksize = -5,
    /// Output buffer smaller than `nbytes`.
    DstTooSmall = -6,
    /// `cbytes` inconsistent with the header or the `MEMCPYED` payload length.
    BadCbytes = -7,
    /// A block start or split length points outside the compressed buffer.
    BadOffset = -8,
    /// Two blocks claim overlapping compressed byte ranges.
    OverlappingBlocks = -9,
    /// Inner codec not supported by this build (Snappy, or a feature-disabled codec).
    UnsupportedCodec = -10,
    /// Corrupt BloscLZ stream.
    BloscLz = -11,
    /// Corrupt LZ4 / LZ4HC block.
    Lz4 = -12,
    /// Corrupt Zlib stream.
    Zlib = -13,
    /// Corrupt Zstd frame.
    Zstd = -14,
    /// Inner codec produced a different number of bytes than the split requires.
    SizeMismatch = -15,
    /// A size field exceeds the C-Blosc `int32` limits.
    TooLarge = -16,
    /// Scratch allocation failed (only reachable when the host is out of memory).
    OutOfMemory = -17,
}

impl Error {
    /// Every error, in code order (for ABI tables and tests).
    pub const ALL: [Error; 17] = [
        Error::Truncated,
        Error::BadVersion,
        Error::BadFlags,
        Error::BadTypesize,
        Error::BadBlocksize,
        Error::DstTooSmall,
        Error::BadCbytes,
        Error::BadOffset,
        Error::OverlappingBlocks,
        Error::UnsupportedCodec,
        Error::BloscLz,
        Error::Lz4,
        Error::Zlib,
        Error::Zstd,
        Error::SizeMismatch,
        Error::TooLarge,
        Error::OutOfMemory,
    ];

    /// Stable negative error code used by the WASM ABI.
    pub const fn code(self) -> i32 {
        self as i32
    }

    /// Inverse of [`Error::code`].
    pub fn from_code(code: i32) -> Option<Error> {
        Error::ALL.into_iter().find(|e| e.code() == code)
    }

    /// Short identifier (also used by the JS loader).
    pub const fn name(self) -> &'static str {
        match self {
            Error::Truncated => "Truncated",
            Error::BadVersion => "BadVersion",
            Error::BadFlags => "BadFlags",
            Error::BadTypesize => "BadTypesize",
            Error::BadBlocksize => "BadBlocksize",
            Error::DstTooSmall => "DstTooSmall",
            Error::BadCbytes => "BadCbytes",
            Error::BadOffset => "BadOffset",
            Error::OverlappingBlocks => "OverlappingBlocks",
            Error::UnsupportedCodec => "UnsupportedCodec",
            Error::BloscLz => "BloscLz",
            Error::Lz4 => "Lz4",
            Error::Zlib => "Zlib",
            Error::Zstd => "Zstd",
            Error::SizeMismatch => "SizeMismatch",
            Error::TooLarge => "TooLarge",
            Error::OutOfMemory => "OutOfMemory",
        }
    }
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "blosc: {} ({})", self.name(), self.code())
    }
}

impl std::error::Error for Error {}

/// Inner compressor, from header flag bits 5..=7.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    BloscLz,
    /// LZ4 and LZ4HC share one block format.
    Lz4,
    Snappy,
    Zlib,
    Zstd,
}

/// Parsed and validated Blosc1 header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub version: u8,
    pub versionlz: u8,
    pub flags: u8,
    pub typesize: u8,
    /// Uncompressed size.
    pub nbytes: u32,
    pub blocksize: u32,
    /// Total compressed size, header included.
    pub cbytes: u32,
}

fn le32(b: &[u8], at: usize) -> Result<u32, Error> {
    let bytes = b
        .get(at..at.checked_add(4).ok_or(Error::Truncated)?)
        .ok_or(Error::Truncated)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

impl Header {
    /// Parse and validate the header against `src` (which must hold all `cbytes`).
    pub fn parse(src: &[u8]) -> Result<Header, Error> {
        if src.len() < HEADER_LEN {
            return Err(Error::Truncated);
        }
        let h = Header {
            version: src[0],
            versionlz: src[1],
            flags: src[2],
            typesize: src[3],
            nbytes: le32(src, 4)?,
            blocksize: le32(src, 8)?,
            cbytes: le32(src, 12)?,
        };
        if h.nbytes > i32::MAX as u32 || h.blocksize > i32::MAX as u32 || h.cbytes > i32::MAX as u32
        {
            return Err(Error::TooLarge);
        }
        if (h.cbytes as usize) < HEADER_LEN {
            return Err(Error::BadCbytes);
        }
        if h.cbytes as usize > src.len() {
            return Err(Error::Truncated);
        }
        if !(1..=2).contains(&h.version) {
            return Err(Error::BadVersion);
        }
        // 0x08 is reserved; SHUFFLE|BITSHUFFLE together marks a Blosc2 extended header.
        if h.flags & FLAG_RESERVED != 0
            || h.flags & (FLAG_SHUFFLE | FLAG_BITSHUFFLE) == FLAG_SHUFFLE | FLAG_BITSHUFFLE
        {
            return Err(Error::BadFlags);
        }
        if h.nbytes == 0 {
            return Ok(h); // Empty buffer: C-Blosc returns before any further checks.
        }
        if h.typesize == 0 {
            return Err(Error::BadTypesize);
        }
        if h.blocksize == 0 || h.blocksize > MAX_BLOCKSIZE {
            return Err(Error::BadBlocksize);
        }
        if h.memcpyed() {
            if h.nbytes as u64 + HEADER_LEN as u64 != h.cbytes as u64 {
                return Err(Error::BadCbytes);
            }
        } else {
            h.codec()?;
            if h.versionlz != 1 {
                return Err(Error::BadVersion);
            }
            // The block-start table must fit inside cbytes.
            if h.nblocks() as u64 * 4 > (h.cbytes as u64 - HEADER_LEN as u64) {
                return Err(Error::Truncated);
            }
        }
        Ok(h)
    }

    pub fn memcpyed(&self) -> bool {
        self.flags & FLAG_MEMCPYED != 0
    }

    /// The inner compressor named by the header.
    pub fn codec(&self) -> Result<Codec, Error> {
        match self.flags >> 5 {
            0 => Ok(Codec::BloscLz),
            1 => Ok(Codec::Lz4),
            2 => Ok(Codec::Snappy),
            3 => Ok(Codec::Zlib),
            4 => Ok(Codec::Zstd),
            _ => Err(Error::UnsupportedCodec),
        }
    }

    /// Number of blocks (the last one may be a short "leftover" block).
    pub fn nblocks(&self) -> usize {
        if self.blocksize == 0 {
            return 0;
        }
        (self.nbytes as usize).div_ceil(self.blocksize as usize)
    }
}

/// Uncompressed size announced by a Blosc1 buffer (header validated against `src`).
pub fn decompressed_len(src: &[u8]) -> Result<usize, Error> {
    Header::parse(src).map(|h| h.nbytes as usize)
}

/// Decode a Blosc1 buffer into a freshly allocated `Vec`, refusing outputs above `max_len`.
pub fn decode(src: &[u8], max_len: usize) -> Result<Vec<u8>, Error> {
    let n = decompressed_len(src)?;
    if n > max_len {
        return Err(Error::DstTooSmall);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| Error::OutOfMemory)?;
    out.resize(n, 0);
    let written = Decoder::new().decode_into(src, &mut out)?;
    out.truncate(written);
    Ok(out)
}

/// Decode a Blosc1 buffer into `dst`, returning the number of bytes written (`nbytes`).
pub fn decode_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    Decoder::new().decode_into(src, dst)
}

/// Reusable decoder: keeps scratch buffers and inner-codec state across calls.
#[derive(Default)]
pub struct Decoder {
    scratch: Vec<u8>,
    extents: Vec<(u32, u32)>,
    #[cfg(feature = "zlib")]
    inflate: Option<flate2::Decompress>,
    #[cfg(feature = "zstd")]
    zstd: Option<Box<ruzstd::decoding::FrameDecoder>>,
}

impl Decoder {
    pub fn new() -> Decoder {
        Decoder::default()
    }

    /// Decode `src` into `dst`; returns `nbytes`. `dst` beyond `nbytes` is left untouched.
    pub fn decode_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        let h = Header::parse(src)?;
        let nbytes = h.nbytes as usize;
        if nbytes == 0 {
            return Ok(0);
        }
        if nbytes > dst.len() {
            return Err(Error::DstTooSmall);
        }
        let src = &src[..h.cbytes as usize];
        let dst = &mut dst[..nbytes];
        if h.memcpyed() {
            dst.copy_from_slice(&src[HEADER_LEN..]);
            return Ok(nbytes);
        }

        let codec = h.codec()?;
        let blocksize = (h.blocksize as usize).min(nbytes);
        let nblocks = h.nblocks();
        let data_start = HEADER_LEN + 4 * nblocks;
        let filtered = h.flags & (FLAG_SHUFFLE | FLAG_BITSHUFFLE) != 0;
        if filtered && self.scratch.len() < blocksize {
            self.scratch.clear();
            self.scratch
                .try_reserve_exact(blocksize)
                .map_err(|_| Error::OutOfMemory)?;
            self.scratch.resize(blocksize, 0);
        }
        self.extents.clear();
        self.extents
            .try_reserve_exact(nblocks)
            .map_err(|_| Error::OutOfMemory)?;

        let mut scratch = core::mem::take(&mut self.scratch);
        let mut extents = core::mem::take(&mut self.extents);
        let result = (|| {
            for (j, block) in dst.chunks_mut(h.blocksize as usize).enumerate() {
                let start = le32(src, HEADER_LEN + 4 * j)? as usize;
                if start < data_start || start >= src.len() {
                    return Err(Error::BadOffset);
                }
                let leftover = block.len() < h.blocksize as usize;
                let end =
                    self.decode_block(&h, codec, src, start, leftover, block, &mut scratch)?;
                extents.push((start as u32, end as u32));
            }
            // Blocks may be stored out of order (multi-threaded C-Blosc), never overlapping.
            if extents.windows(2).any(|w| w[0].0 > w[1].0) {
                heapsort(&mut extents);
            }
            if extents.windows(2).any(|w| w[0].1 > w[1].0) {
                return Err(Error::OverlappingBlocks);
            }
            Ok(nbytes)
        })();
        self.scratch = scratch;
        self.extents = extents;
        result
    }

    /// Decode one block starting at compressed offset `off`; returns the end offset.
    #[allow(clippy::too_many_arguments)]
    fn decode_block(
        &mut self,
        h: &Header,
        codec: Codec,
        src: &[u8],
        mut off: usize,
        leftover: bool,
        block: &mut [u8],
        scratch: &mut [u8],
    ) -> Result<usize, Error> {
        let bsize = block.len();
        let typesize = h.typesize as usize;
        let shuffle = h.flags & FLAG_SHUFFLE != 0 && typesize > 1;
        let bitshuffle = h.flags & FLAG_BITSHUFFLE != 0 && bsize >= typesize;
        let split = h.flags & FLAG_DONT_SPLIT == 0
            && typesize <= MAX_SPLITS
            && bsize / typesize >= MIN_BUFFERSIZE
            && !leftover;
        let nsplits = if split { typesize } else { 1 };
        if !bsize.is_multiple_of(nsplits) {
            return Err(Error::BadBlocksize);
        }
        let neblock = bsize / nsplits;

        let out: &mut [u8] = if shuffle || bitshuffle {
            &mut scratch[..bsize]
        } else {
            &mut *block
        };
        for part in out.chunks_exact_mut(neblock) {
            let csize = le32(src, off).map_err(|_| Error::BadOffset)?;
            off += 4;
            let csize = csize as usize;
            if csize > src.len() - off {
                return Err(Error::BadOffset);
            }
            let input = &src[off..off + csize];
            off += csize;
            if csize == neblock {
                part.copy_from_slice(input);
                continue;
            }
            let n = match codec {
                Codec::BloscLz => blosclz::decompress(input, part).ok_or(Error::BloscLz)?,
                Codec::Lz4 => lz4::decompress(input, part).ok_or(Error::Lz4)?,
                Codec::Zlib => self.inflate(input, part)?,
                Codec::Zstd => self.unzstd(input, part)?,
                Codec::Snappy => return Err(Error::UnsupportedCodec),
            };
            if n != neblock {
                return Err(Error::SizeMismatch);
            }
        }

        if shuffle {
            unshuffle(typesize, &scratch[..bsize], block);
        } else if bitshuffle {
            bitunshuffle(typesize, &scratch[..bsize], block);
        }
        Ok(off)
    }

    #[cfg(feature = "zlib")]
    fn inflate(&mut self, input: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        use flate2::{Decompress, FlushDecompress, Status};
        let z = match &mut self.inflate {
            Some(z) => {
                z.reset(true);
                z
            }
            slot => slot.insert(Decompress::new(true)),
        };
        match z.decompress(input, out, FlushDecompress::Finish) {
            Ok(Status::StreamEnd) => Ok(z.total_out() as usize),
            _ => Err(Error::Zlib),
        }
    }

    #[cfg(not(feature = "zlib"))]
    fn inflate(&mut self, _: &[u8], _: &mut [u8]) -> Result<usize, Error> {
        Err(Error::UnsupportedCodec)
    }

    #[cfg(feature = "zstd")]
    fn unzstd(&mut self, input: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        let z = self.zstd.get_or_insert_with(|| {
            let mut d = Box::new(ruzstd::decoding::FrameDecoder::new());
            d.set_max_window_size(ZSTD_MAX_WINDOW);
            d
        });
        z.decode_all(input, out).map_err(|_| Error::Zstd)
    }

    #[cfg(not(feature = "zstd"))]
    fn unzstd(&mut self, _: &[u8], _: &mut [u8]) -> Result<usize, Error> {
        Err(Error::UnsupportedCodec)
    }
}

/// In-place heapsort by start offset. Only used for out-of-order (multi-threaded) frames;
/// a few hundred bytes of wasm instead of the ~7 KiB `sort_unstable` pulls in.
fn heapsort(v: &mut [(u32, u32)]) {
    fn sift(v: &mut [(u32, u32)], mut root: usize, end: usize) {
        loop {
            let mut child = 2 * root + 1;
            if child >= end {
                return;
            }
            if child + 1 < end && v[child] < v[child + 1] {
                child += 1;
            }
            if v[root] >= v[child] {
                return;
            }
            v.swap(root, child);
            root = child;
        }
    }
    let n = v.len();
    for i in (0..n / 2).rev() {
        sift(v, i, n);
    }
    for end in (1..n).rev() {
        v.swap(0, end);
        sift(v, 0, end);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn heapsort_sorts() {
        let mut s = 7u32;
        for n in 0..70 {
            let mut v: Vec<(u32, u32)> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    (s >> 20, s & 7)
                })
                .collect();
            let mut want = v.clone();
            want.sort();
            super::heapsort(&mut v);
            assert_eq!(v, want);
        }
    }
}
