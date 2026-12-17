//! TIFF block-layout vocabulary (compression, predictor, planar configuration, byte order,
//! YCbCr parameters and block layouts) owned by rastergeist.
//!
//! Moved from `cogzilla-codec` 0.15 (`layout.rs`, MIT) when rastergeist dropped its cogzilla
//! dependencies. `cog-header` parses these tags with its own `#[non_exhaustive]` types;
//! `cog.rs` maps them onto these exhaustive ones and rejects codes it cannot decode.

use rg_core::SampleType;

/// Byte order of multibyte raster samples (`II` little-endian vs `MM` big-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    Little,
    Big,
}

/// Raster block compression scheme (TIFF Tag 259).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Compression {
    #[default]
    None,
    Lzw,
    Jpeg,
    Deflate,
    PackBits,
    Zstd,
    Webp,
    Jxl,
    Lerc,
    LercDeflate,
    LercZstd,
}

impl Compression {
    /// TIFF Tag 259 (`Compression`) numeric code.
    #[inline]
    pub const fn tiff_code(self) -> u16 {
        match self {
            Self::None => 1,
            Self::Lzw => 5,
            Self::Jpeg => 7,
            Self::Deflate => 8,
            Self::PackBits => 32773,
            Self::Lerc | Self::LercDeflate | Self::LercZstd => 34887,
            Self::Zstd => 50000,
            Self::Webp => 50001,
            Self::Jxl => 50002,
        }
    }
}

/// Mathematical predictor applied before compression / undone after decompression (TIFF Tag 317).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Predictor {
    #[default]
    None,
    HorizontalInt,
    FloatingPoint,
}

impl Predictor {
    /// TIFF Tag 317 (`Predictor`) numeric code (`1`, `2`, or `3`).
    #[inline]
    pub const fn tiff_code(self) -> u16 {
        match self {
            Self::None => 1,
            Self::HorizontalInt => 2,
            Self::FloatingPoint => 3,
        }
    }

    /// Human-readable name for this TIFF predictor.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::HorizontalInt => "horizontal differencing",
            Self::FloatingPoint => "floating-point",
        }
    }

    /// Returns `true` if cogzilla's predictor reconstructors support `(self, sample_type)`.
    ///
    /// - `Predictor::None` (1) is valid for every sample type.
    /// - `Predictor::HorizontalInt` (2) is supported for byte-aligned integer, floating-point,
    ///   and complex sample types (8/16/32/64-bit), and NOT for sub-byte / packed 1-, 4-, or
    ///   12-bit samples (`Uint1`, `Uint4`, `Uint12`) or `Bool`.
    /// - `Predictor::FloatingPoint` (3) is supported ONLY for IEEE floating-point sample types
    ///   (`Float16`, `Float32`, `Float64`, `CFloat32`, `CFloat64`).
    #[inline]
    pub const fn is_supported_for(self, sample_type: SampleType) -> bool {
        match self {
            Self::None => true,
            Self::HorizontalInt => !matches!(
                sample_type,
                SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint12 | SampleType::Bool
            ),
            Self::FloatingPoint => matches!(
                sample_type,
                SampleType::Float16
                    | SampleType::Float32
                    | SampleType::Float64
                    | SampleType::CFloat32
                    | SampleType::CFloat64
            ),
        }
    }
}

/// Sample storage order within a raster block (TIFF Tag 284).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlanarConfig {
    /// Pixel-interleaved: `[b0, b1, b2, ...]` per pixel (TIFF value 1).
    Chunky,
    /// Band-separate: separate tile plane per band (TIFF value 2).
    Planar,
}

/// Optional YCbCr-to-RGB conversion parameters from TIFF tags 529 (`YCbCrCoefficients`) and 532
/// (`ReferenceBlackWhite`), stored as exact TIFF `RATIONAL` `(numerator, denominator)` pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YCbCrParams {
    /// `YCbCrCoefficients` (tag 529): `[LumaRed, LumaGreen, LumaBlue]`.
    /// Defaults to `[299/1000, 587/1000, 114/1000]` (ITU-R BT.601).
    pub coefficients: [(u32, u32); 3],
    /// `ReferenceBlackWhite` (tag 532):
    /// `[refBlackY, refWhiteY, refBlackCb, refWhiteCb, refBlackCr, refWhiteCr]`.
    /// Defaults to `[0/1, 255/1, 128/1, 255/1, 128/1, 255/1]` (8-bit full-range YCbCr).
    pub reference_black_white: [(u32, u32); 6],
}

impl YCbCrParams {
    /// TIFF 6.0 default `YCbCrCoefficients` (ITU-R BT.601: 0.299, 0.587, 0.114).
    pub const DEFAULT_COEFFICIENTS: [(u32, u32); 3] = [(299, 1000), (587, 1000), (114, 1000)];
    /// TIFF 6.0 default 8-bit YCbCr `ReferenceBlackWhite` (`[0, 255, 128, 255, 128, 255]`).
    pub const DEFAULT_REFERENCE_BLACK_WHITE: [(u32, u32); 6] =
        [(0, 1), (255, 1), (128, 1), (255, 1), (128, 1), (255, 1)];
}

impl Default for YCbCrParams {
    fn default() -> Self {
        Self {
            coefficients: Self::DEFAULT_COEFFICIENTS,
            reference_black_white: Self::DEFAULT_REFERENCE_BLACK_WHITE,
        }
    }
}

/// Self-contained block layout parameters read by [`crate::decode_tile`] and its row-bounded
/// variants. Built once per IFD at parse time and borrowed with zero per-block copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockLayout {
    pub tile_width: u32,
    pub tile_height: u32,
    pub sample_type: SampleType,
    pub samples_per_pixel: u16,
    pub planar_config: PlanarConfig,
    pub compression: Compression,
    pub predictor: Predictor,
    pub byte_order: ByteOrder,
    /// `PhotometricInterpretation` tag (262): 1=MinIsBlack, 2=RGB, 6=YCbCr, etc.
    pub photometric: u16,
    /// `ExtraSamples` tag (338): 1=AssociatedAlpha, 2=UnassociatedAlpha.
    pub extra_samples: Vec<u16>,
    /// Shared JPEG quantization/Huffman tables from tag 347 (`JPEGTables`).
    pub jpeg_tables: Option<Box<[u8]>>,
    /// True if this block comes from a strip-organized layout rather than tiled.
    pub is_stripped: bool,
    /// Optional non-default YCbCr conversion parameters from tags 529 (`YCbCrCoefficients`)
    /// and 532 (`ReferenceBlackWhite`) for non-JPEG YCbCr rasters.
    pub ycbcr: Option<YCbCrParams>,
}

/// Self-contained block layout parameters for an internal transparency mask block
/// (`NewSubfileType & 4 != 0`), borrowed by [`crate::decode_mask_tile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskBlockLayout {
    pub tile_width: u32,
    pub tile_height: u32,
    pub bits_per_sample: u16,
    pub compression: Compression,
    pub predictor: Predictor,
}
