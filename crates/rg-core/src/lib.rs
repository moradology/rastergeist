//! Core vocabulary, IDs, geometry primitives, and 256-lane SIMD chunk types for Rastergeist.

pub use pure_proj_core::{Affine2D, Bounds};
pub use sample_type::SampleType;

mod sample_type;

/// `true` for EPSG codes of geographic (longitude/latitude) CRSs: WGS84 and its 3D form, the
/// WGS84-equivalent datums, and the datum-shifted geographic CRSs `pure-proj` resolves.
#[inline]
pub fn is_geographic_epsg(code: u16) -> bool {
    pure_proj_core::geotiff::is_geographic_epsg(u32::from(code), true)
}

pub mod coarse;
pub mod composite;
pub use composite::{Algebra, CompositeKind, SceneIndex};
pub mod mercator;

/// Fixed SIMD vector chunk length (256 lanes = 1 KiB per f32 register).
/// Fits comfortably inside 32 KiB L1d (~20 KiB for 12 live registers + masks + LUT).
pub const LANES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueryId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceId(pub u32);

/// An object within one raster source. TIFF has a single root object.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectId(pub u32);

impl ObjectId {
    pub const ROOT: Self = Self(0);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FetchId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnitId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FragToken(pub u64);

/// Unique physical block identifier: `(source, ifd_index, block_index)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockKey {
    pub source: SourceId,
    pub ifd: u16,
    pub block_idx: u32,
}

/// One internal tile of one image level: column `tx`, row `ty` of IFD `ifd`.
/// Ordered column-major within a level (`ifd`, `tx`, `ty`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileCoord {
    pub ifd: u16,
    pub tx: u32,
    pub ty: u32,
}

/// Byte order of multi-byte samples in a decoded block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    Little,
    Big,
}

/// Half-open pixel rectangle `[x0, x1) × [y0, y1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl Rect {
    #[inline]
    pub const fn new(x0: u32, y0: u32, x1: u32, y1: u32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    #[inline]
    pub const fn width(self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    pub const fn height(self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    #[inline]
    pub const fn area(self) -> u64 {
        (self.width() as u64) * (self.height() as u64)
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let x0 = self.x0.max(other.x0);
        let y0 = self.y0.max(other.y0);
        let x1 = self.x1.min(other.x1);
        let y1 = self.y1.min(other.y1);
        if x0 < x1 && y0 < y1 {
            Some(Self { x0, y0, x1, y1 })
        } else {
            None
        }
    }
}

/// Deterministic work budget passed to `Engine::poll`.
/// Measures abstract work units (decoded bytes + computed pixels) so core execution
/// never depends on wall-clock time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkBudget(pub u64);

impl WorkBudget {
    pub const UNLIMITED: Self = Self(u64::MAX);
}

/// Little-endian R32UI texels preserve every finite binary32 value, including signed zero.
pub mod r32ui {
    pub const NODATA: u32 = 0;
    pub const XOR_MASK: u32 = 0x7f80_0000;

    #[inline]
    pub const fn encode(v: f32) -> u32 {
        if v.is_finite() {
            v.to_bits() ^ XOR_MASK
        } else {
            NODATA
        }
    }

    /// Decode a word produced by the encoder or a zero-initialized texture.
    #[inline]
    pub fn decode(word: u32) -> Option<f32> {
        (word != NODATA).then(|| f32::from_bits(word ^ XOR_MASK))
    }
}

/// Output fragment pixel format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum PixelFormat {
    /// Packed RGBA8 (4 bytes/pixel), invalid pixels have alpha = 0.
    Rgba8,
    /// Raw little-endian f32 scalar values (4 bytes/pixel).
    F32,
    /// Native tile word in the little-endian [`r32ui`] encoding.
    R32ui = 3, // WASM strip ABI. Tag 2 belonged to the old two-word format.
}

impl PixelFormat {
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8 | Self::F32 | Self::R32ui => 4,
        }
    }
}

/// 16-byte aligned 256-lane f32 register.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct F32Reg(pub [f32; LANES]);

impl Default for F32Reg {
    #[inline]
    fn default() -> Self {
        Self([0.0; LANES])
    }
}

/// 16-byte aligned 256-lane validity byte mask (`0x00` = invalid, `0xFF` = valid).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Mask(pub [u8; LANES]);

impl Mask {
    pub const ALL_VALID: Self = Self([0xFF; LANES]);
    pub const NONE_VALID: Self = Self([0x00; LANES]);
}

impl Default for Mask {
    #[inline]
    fn default() -> Self {
        Self::ALL_VALID
    }
}

/// 3-state validity summary per register per chunk.
/// Enables skipping all mask work on `AllValid` chunks and all compute on `NoneValid` chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Summary {
    AllValid,
    NoneValid,
    Mixed,
}

impl Summary {
    #[inline]
    pub fn from_mask(mask: &Mask, len: usize) -> Self {
        let mut all = true;
        let mut none = true;
        for &b in &mask.0[..len] {
            if b == 0 {
                all = false;
            } else {
                none = false;
            }
        }
        if all {
            Self::AllValid
        } else if none {
            Self::NoneValid
        } else {
            Self::Mixed
        }
    }

    #[inline]
    pub const fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::NoneValid, _) | (_, Self::NoneValid) => Self::NoneValid,
            (Self::AllValid, Self::AllValid) => Self::AllValid,
            _ => Self::Mixed,
        }
    }

    #[inline]
    pub const fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::AllValid, _) | (_, Self::AllValid) => Self::AllValid,
            (Self::NoneValid, Self::NoneValid) => Self::NoneValid,
            _ => Self::Mixed,
        }
    }
}

/// Selected before dispatch. Whole bodies are bounded and never range-resumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchMode {
    Range,
    Head,
    Whole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadRequest {
    pub object: ObjectId,
    pub mode: FetchMode,
    pub offset: u64,
    /// Range length or maximum whole body bytes. Zero only for HEAD.
    pub len: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectUri {
    Store(String),
    FileRelative(String),
    Absolute(String),
}
