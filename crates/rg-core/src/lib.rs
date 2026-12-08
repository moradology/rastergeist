//! Core vocabulary, IDs, geometry primitives, and 256-lane SIMD chunk types for Rastergeist.

pub use cogzilla_raster::{Affine2D, BandIndex, Bounds, ByteRange, SampleType};

/// Fixed SIMD vector chunk length (256 lanes = 1 KiB per f32 register).
/// Fits comfortably inside 32 KiB L1d (~20 KiB for 12 live registers + masks + LUT).
pub const LANES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueryId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceId(pub u32);

/// Interned handle for one HTTP-addressable byte stream (`root` + `path`).
/// Single-file containers (COG, OME-TIFF) use one object per source with an empty path;
/// multi-object containers (Zarr v2 chunks, Zarr v3 shards) assign one object per key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectId(pub u32);

/// Logical HTTP object address: a [`SourceId`] root plus a relative path.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectRef {
    pub root: SourceId,
    pub path: String,
}

impl ObjectRef {
    #[inline]
    pub const fn root(root: SourceId) -> Self {
        Self {
            root,
            path: String::new(),
        }
    }

    #[inline]
    pub fn child(root: SourceId, path: impl Into<String>) -> Self {
        Self {
            root,
            path: path.into(),
        }
    }
}

/// Identifier for a lazily-fetched metadata table (e.g. a per-level OME-TIFF tile table
/// or a Zarr v3 shard index) referenced by [`BlockLoc::Pending`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TableId(pub u32);

/// Wire-level HTTP fetch mode for an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObjectFetchMode {
    /// Explicit byte range (`206 Partial Content` required).
    Range { offset: u64, len: u64 },
    /// Entire object (`200 OK` accepted; `404`/`403` may denote fill value for sparse stores).
    Whole,
    /// Trailing byte suffix (`Range: bytes=-<len>`), e.g. Zarr v3 shard index at EOF.
    Suffix { len: u64 },
}

/// Physical location of a planned block/chunk resolved by a container locator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BlockLoc {
    /// Byte range inside an object (COG, OME-TIFF, Zarr v3 inner chunk).
    Range {
        object: ObjectId,
        offset: u64,
        len: u64,
    },
    /// Entire object (Zarr v2 chunk).
    Whole { object: ObjectId },
    /// Location depends on a lazily-fetched table part (OME-TIFF tile table or Zarr v3 shard index).
    Pending { table: TableId },
    /// Known absent / sparse fill chunk (no network I/O needed).
    Absent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FetchId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnitId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FragToken(pub u64);

/// Unique physical block/chunk identifier: `(source, level, chunk)`.
///
/// For COG/TIFF, `level` is the IFD index and `chunk` is the block index
/// (or `plane * tiles_per_plane + tile`). For Zarr, `level` is the multiscale level
/// and `chunk` is the level-local linear chunk index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockKey {
    pub source: SourceId,
    pub level: u16,
    pub chunk: u64,
}

impl BlockKey {
    /// Convenience constructor for TIFF/COG `(source, ifd, block_idx)` addressing.
    #[inline]
    pub const fn tiff(source: SourceId, ifd: u16, block_idx: u32) -> Self {
        Self {
            source,
            level: ifd,
            chunk: block_idx as u64,
        }
    }
}

/// Fixed `(T, C, Z)` non-spatial axis extents for a multiscale image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxesDesc {
    pub t: u32,
    pub c: u32,
    pub z: u32,
}

impl AxesDesc {
    pub const SINGLE: Self = Self { t: 1, c: 1, z: 1 };

    #[inline]
    pub const fn planes(self) -> u64 {
        (self.t as u64) * (self.c as u64) * (self.z as u64)
    }
}

/// Container-agnostic metadata for one resolution level (no geo keys or tile tables).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelMeta {
    pub width: u32,
    pub height: u32,
    pub block_width: u32,
    pub block_height: u32,
    /// Number of 2D slices per physical chunk (`1` for 2D TIFF tiles, `> 1` for 3D Zarr chunks).
    pub block_depth: u32,
    pub samples_per_pixel: u16,
    pub sample_type: SampleType,
    /// Physical or relative `(x, y, z)` scale at this level.
    pub scale_xyz: [f64; 3],
}

impl LevelMeta {
    #[inline]
    pub const fn tiles_across(self) -> u32 {
        self.width.div_ceil(self.block_width)
    }

    #[inline]
    pub const fn tiles_down(self) -> u32 {
        self.height.div_ceil(self.block_height)
    }
}

/// Container-agnostic multiscale image descriptor shared across COG, OME-TIFF, and OME-Zarr.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageMeta {
    pub levels: Vec<LevelMeta>,
    pub axes: AxesDesc,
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
    /// Native unsigned 16-bit integer passthrough (2 bytes/pixel) for fluorescence stacks.
    R16ui = 4,
}

impl PixelFormat {
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8 | Self::F32 | Self::R32ui => 4,
            Self::R16ui => 2,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_key_tiff_constructor_preserves_ordering() {
        let a = BlockKey::tiff(SourceId(1), 0, 2);
        let b = BlockKey::tiff(SourceId(1), 0, 10);
        let c = BlockKey::tiff(SourceId(1), 1, 0);
        assert!(a < b && b < c);
        assert_eq!(a.level, 0);
        assert_eq!(a.chunk, 2);
    }

    #[test]
    fn object_ref_root_and_child() {
        let root = ObjectRef::root(SourceId(7));
        assert!(root.path.is_empty());
        let child = ObjectRef::child(SourceId(7), "0/c/0/0/0");
        assert_eq!(child.root, SourceId(7));
        assert_eq!(child.path, "0/c/0/0/0");
        assert!(root < child);
    }

    #[test]
    fn pixel_format_bytes_per_pixel() {
        assert_eq!(PixelFormat::Rgba8.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::F32.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::R32ui.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::R16ui.bytes_per_pixel(), 2);
    }

    #[test]
    fn image_meta_and_axes_helpers() {
        let level = LevelMeta {
            width: 1000,
            height: 513,
            block_width: 512,
            block_height: 512,
            block_depth: 1,
            samples_per_pixel: 1,
            sample_type: SampleType::Uint16,
            scale_xyz: [0.5, 0.5, 1.0],
        };
        assert_eq!(level.tiles_across(), 2);
        assert_eq!(level.tiles_down(), 2);
        let meta = ImageMeta {
            levels: vec![level],
            axes: AxesDesc { t: 2, c: 4, z: 10 },
        };
        assert_eq!(meta.axes.planes(), 80);
        assert_eq!(AxesDesc::SINGLE.planes(), 1);
    }
}
