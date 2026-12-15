use crate::FormatError;
use cogzilla_raster::SampleType;
use rg_core::ByteOrder;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Crc32c {
    None,
    /// Checksum covers the outer stored bytes (`[bytes, crc32c]` or `[bytes, gzip|zstd|blosc, crc32c]`).
    Outer,
    /// Checksum covers the uncompressed bytes inside compression (`[bytes, crc32c, gzip|zstd|blosc]`).
    Inner,
}

/// Bytes-to-bytes compression stage of a framed chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkCompression {
    None,
    Gzip,
    Zstd,
    Blosc,
}

/// Framing and integrity settings for a whole chunk. Byte order belongs to BlockSpec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecParams {
    pub compression: ChunkCompression,
    pub crc32c: Crc32c,
}

/// A concrete decoder choice. Chunk framing has distinct admission and EOF rules
/// even for raw bytes or Zstd with no checksum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockEncoding {
    Raw,
    Deflate,
    Lzw,
    Zstd,
    Jpeg,
    Chunk(CodecParams),
    Unsupported(u16),
}

/// Reversible sample transform applied before compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleEncoding {
    None,
    HorizontalInt,
    FloatingPoint,
}

/// Logical band organization, independent of sample order within a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandLayout {
    Together,
    Separate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskMode {
    None,
    Byte,
    Packed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleInterpretation {
    WhiteIsZero,
    Gray,
    Rgb,
    Palette,
    Mask,
    YCbCr,
    Other(u16),
}

impl SampleInterpretation {
    pub fn from_legacy(code: u16) -> Self {
        match code {
            0 => Self::WhiteIsZero,
            1 => Self::Gray,
            2 => Self::Rgb,
            3 => Self::Palette,
            4 => Self::Mask,
            6 => Self::YCbCr,
            n => Self::Other(n),
        }
    }
    pub fn legacy_code(self) -> u16 {
        match self {
            Self::WhiteIsZero => 0,
            Self::Gray => 1,
            Self::Rgb => 2,
            Self::Palette => 3,
            Self::Mask => 4,
            Self::YCbCr => 6,
            Self::Other(n) => n,
        }
    }
}

/// Decoder capabilities for a supported sample configuration.
#[derive(Debug, Clone, Copy)]
pub struct DecodeCaps {
    pub publish_rows: bool,
    pub row_window: bool,
    pub early_stop: bool,
    pub frame_header: bool,
    pub worker: bool,
    pub verify_before_publish: bool,
    pub whole_chunk: bool,
}

impl BlockEncoding {
    #[inline]
    pub fn is_jpeg(self) -> bool {
        self == Self::Jpeg
    }
    pub fn is_lossy(self) -> bool {
        self.is_jpeg()
    }
    pub fn work_weight(self) -> u64 {
        match self {
            Self::Raw => 1,
            Self::Jpeg => 5,
            _ => 3,
        }
    }
    #[inline]
    pub fn checksum(self) -> Crc32c {
        match self {
            Self::Chunk(params) => params.crc32c,
            _ => Crc32c::None,
        }
    }
    /// Keep a separate timing estimate for each decoder, independent of framing.
    pub fn cost_class(self) -> usize {
        match self {
            Self::Raw => 0,
            Self::Deflate => 1,
            Self::Lzw => 2,
            Self::Zstd => 3,
            Self::Jpeg => 4,
            Self::Chunk(params) => match params.compression {
                ChunkCompression::None => 0,
                ChunkCompression::Gzip => 1,
                ChunkCompression::Zstd => 3,
                ChunkCompression::Blosc => 5,
            },
            Self::Unsupported(_) => 6,
        }
    }

    pub const COST_CLASSES: usize = 7;

    #[inline]
    pub fn streams_rows(self) -> bool {
        matches!(self, Self::Raw | Self::Deflate | Self::Lzw | Self::Zstd)
    }
}

/// Sample order in the decoded buffer. Zarr bytes retain their native C axis order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleLayout {
    Interleaved { spp: u16 },
    PlaneSequential { planes: u16 },
}

impl SampleLayout {
    /// Linear C-order sample index, before multiplying by bytes per sample.
    pub fn plane_offset(self, plane: u16, pixel: usize, pixels: usize) -> Option<usize> {
        if pixel >= pixels {
            return None;
        }
        match self {
            Self::Interleaved { spp } if plane < spp => {
                pixel.checked_mul(spp.into())?.checked_add(plane.into())
            }
            Self::PlaneSequential { planes } if plane < planes => {
                usize::from(plane).checked_mul(pixels)?.checked_add(pixel)
            }
            _ => None,
        }
    }
}

/// Descriptor for a TIFF tile, strip, or Zarr inner chunk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockSpec {
    pub width: u32,
    pub height: u32,
    pub sample_type: SampleType,
    pub layout: SampleLayout,
    pub band_layout: BandLayout,
    pub encoding: BlockEncoding,
    pub predictor: SampleEncoding,
    pub byte_order: ByteOrder,
    pub interpretation: SampleInterpretation,
    pub nodata: Option<f64>,
}

impl BlockSpec {
    #[inline]
    pub fn samples_per_pixel(&self) -> u16 {
        match self.layout {
            SampleLayout::Interleaved { spp } => spp,
            SampleLayout::PlaneSequential { planes } => planes,
        }
    }

    #[inline]
    pub fn mask_mode(&self) -> MaskMode {
        match (self.interpretation, self.sample_type) {
            (SampleInterpretation::Mask, SampleType::Uint1) => MaskMode::Packed,
            (SampleInterpretation::Mask, _) => MaskMode::Byte,
            _ => MaskMode::None,
        }
    }

    pub fn host_jpeg_samples(self) -> bool {
        use SampleInterpretation::*;
        matches!(
            (self.samples_per_pixel(), self.interpretation),
            (1, WhiteIsZero | Gray) | (3, Rgb | YCbCr)
        )
    }

    #[inline]
    pub fn caps(&self) -> DecodeCaps {
        let chunk_codec = matches!(self.encoding, BlockEncoding::Chunk(_));
        // A row prefix of the byte stream omits samples from later planes.
        let whole_chunk =
            chunk_codec || matches!(self.layout, SampleLayout::PlaneSequential { .. });
        let verify = self.encoding.checksum() != Crc32c::None;
        let stream = self.encoding.streams_rows() && !self.packed_mask();
        DecodeCaps {
            publish_rows: stream || (chunk_codec && !verify && !self.packed_mask()),
            row_window: stream && !whole_chunk,
            early_stop: stream && !whole_chunk,
            frame_header: self.encoding == BlockEncoding::Zstd,
            worker: !whole_chunk
                && !matches!(self.encoding, BlockEncoding::Unsupported(_))
                && matches!(self.layout, SampleLayout::Interleaved { .. }),
            verify_before_publish: verify,
            whole_chunk,
        }
    }

    /// Estimated bytes to reach a row horizon, including Deflate header slack.
    pub fn prefix_bytes(&self, len: u32, rows: u32) -> Option<u64> {
        if rows == 0 || rows >= self.height || self.caps().whole_chunk {
            return None;
        }
        let band = (u64::from(len) * u64::from(rows)).div_ceil(u64::from(self.height));
        match self.encoding {
            BlockEncoding::Raw => Some(band),
            BlockEncoding::Deflate => Some(band + band.div_ceil(4)),
            _ => None,
        }
    }

    /// Planner reservation. LZW supports worker windows but not planner rings.
    pub fn ring_scratch(&self, window: Option<u32>, len: u32) -> Option<u32> {
        if !self.caps().row_window {
            return None;
        }
        let state = match self.encoding {
            BlockEncoding::Raw => 0usize,
            BlockEncoding::Deflate => 64 << 10,
            BlockEncoding::Zstd => {
                crate::zstd_scratch_bytes(window? as usize, len as usize)?.checked_add(2 << 10)?
            }
            _ => return None,
        };
        let scratch = if self.predictor == SampleEncoding::FloatingPoint {
            self.row_stride_bytes().ok()?
        } else {
            0
        };
        state.checked_add(scratch)?.try_into().ok()
    }

    /// Packed, MSB-first TIFF internal mask. The consumer sees a normalized byte per texel.
    #[inline]
    pub fn packed_mask(&self) -> bool {
        self.mask_mode() == MaskMode::Packed
    }

    #[inline]
    pub fn bytes_per_sample(&self) -> usize {
        self.sample_type.bytes_per_sample()
    }

    /// Byte range for the selected rows of a contiguous plane in an admitted block.
    pub(crate) fn plane_range(
        &self,
        plane: u16,
        rows: std::ops::Range<u32>,
    ) -> std::ops::Range<usize> {
        let SampleLayout::PlaneSequential { planes } = self.layout else {
            unreachable!()
        };
        assert!(plane < planes && rows.start <= rows.end && rows.end <= self.height);
        let stride = self.width as usize * self.bytes_per_sample();
        let first = usize::from(plane) * self.height as usize;
        (first + rows.start as usize) * stride..(first + rows.end as usize) * stride
    }

    /// Size of one row across all samples, checked against the target address width.
    #[inline]
    pub fn row_stride_bytes(&self) -> Result<usize, FormatError> {
        (self.width as usize)
            .checked_mul(self.samples_per_pixel() as usize)
            .and_then(|n| n.checked_mul(self.bytes_per_sample()))
            .ok_or(FormatError::BlockTooLarge)
    }

    /// Size of the complete decoded block, or an error if either product overflows.
    #[inline]
    pub fn total_decoded_bytes(&self) -> Result<usize, FormatError> {
        self.row_stride_bytes()?
            .checked_mul(self.height as usize)
            .ok_or(FormatError::BlockTooLarge)
    }
}

// The pre-contract descriptor occupied 40 bytes on native and wasm32.
const _: () = assert!(size_of::<BlockSpec>() <= 40);
