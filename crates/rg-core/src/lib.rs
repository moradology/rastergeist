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

/// Logical HTTP object address: a [`SourceId`] root plus a container-formatted relative path
/// (empty for single-file TIFFs; final separator-normalized chunk/shard key for Zarr).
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
    /// Directly fetchable from an object (`Range`, `Whole`, or `Suffix`).
    Fetch {
        object: ObjectId,
        mode: ObjectFetchMode,
    },
    /// Location depends on a lazily-fetched table part (OME-TIFF tile table or Zarr v3 shard index).
    Pending { table: TableId, entry: u64 },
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
/// `level` is always the pyramid/resolution level index (`0` = finest), and `chunk` is the
/// level-local linear block/chunk index (for COG, the TIFF block index; for OME-TIFF,
/// `plane * tiles_per_plane + tile` with IFD/SubIFD mapping owned by the locator;
/// for Zarr, the level-local N-D chunk index).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockKey {
    pub source: SourceId,
    pub level: u16,
    pub chunk: u64,
}

impl BlockKey {
    /// Convenience constructor for COG `(source, ifd, block_idx)` addressing
    /// where IFD index equals pyramid level.
    #[inline]
    pub const fn tiff(source: SourceId, ifd: u16, block_idx: u32) -> Self {
        Self {
            source,
            level: ifd,
            chunk: block_idx as u64,
        }
    }
}

/// Fixed `(T, C, Z)` non-spatial axis extents for a multiscale image at its base level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxesDesc {
    pub t: u32,
    pub c: u32,
    pub z: u32,
}

impl AxesDesc {
    pub const SINGLE: Self = Self { t: 1, c: 1, z: 1 };

    /// Total `T * C * Z` plane count, or `None` if it overflows `u64` (hostile metadata).
    #[inline]
    pub const fn checked_planes(self) -> Option<u64> {
        match (self.t as u64).checked_mul(self.c as u64) {
            Some(tc) => tc.checked_mul(self.z as u64),
            None => None,
        }
    }

    /// Total `T * C * Z` plane count, saturating at `u64::MAX` on overflow.
    /// Parsers of untrusted metadata should prefer [`Self::checked_planes`].
    #[inline]
    pub const fn planes(self) -> u64 {
        match self.checked_planes() {
            Some(n) => n,
            None => u64::MAX,
        }
    }
}

/// Container-agnostic metadata for one resolution level (no geo keys or tile tables).
///
/// Array and chunk shapes are normalized to canonical 5D `[T, C, Z, Y, X]` order
/// (with Y and X last, per OME-NGFF 0.4). Per-level `shape[2]` allows Z-downsampled pyramids,
/// and `chunk_shape[0..3]` supports 3D/4D Zarr chunks spanning T, C, or Z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelMeta {
    /// Canonical `[T, C, Z, Y, X]` array dimensions at this resolution level.
    pub shape: [u32; 5],
    /// Canonical `[T, C, Z, Y, X]` physical block/chunk dimensions.
    pub chunk_shape: [u32; 5],
    pub samples_per_pixel: u16,
    pub sample_type: SampleType,
    /// Physical or relative `(x, y, z)` scale at this level.
    pub scale_xyz: [f64; 3],
    /// Optional per-level `(x, y, z)` translation (`[0.0; 3]` when absent), e.g. NGFF `coordinateTransformations`.
    pub translation_xyz: [f64; 3],
}

impl LevelMeta {
    #[inline]
    pub const fn width(self) -> u32 {
        self.shape[4]
    }

    #[inline]
    pub const fn height(self) -> u32 {
        self.shape[3]
    }

    #[inline]
    pub const fn depth_z(self) -> u32 {
        self.shape[2]
    }

    /// Chunk columns at this level; `0` for a degenerate zero-width chunk shape
    /// (parsers must reject such metadata, but this never panics).
    #[inline]
    pub const fn tiles_across(self) -> u32 {
        match self.chunk_shape[4] {
            0 => 0,
            w => self.shape[4].div_ceil(w),
        }
    }

    /// Chunk rows at this level; `0` for a degenerate zero-height chunk shape.
    #[inline]
    pub const fn tiles_down(self) -> u32 {
        match self.chunk_shape[3] {
            0 => 0,
            h => self.shape[3].div_ceil(h),
        }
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
            shape: [2, 4, 33, 513, 1000],
            chunk_shape: [1, 1, 16, 512, 512],
            samples_per_pixel: 1,
            sample_type: SampleType::Uint16,
            scale_xyz: [0.5, 0.5, 2.0],
            translation_xyz: [0.0, 0.0, 0.0],
        };
        assert_eq!(level.width(), 1000);
        assert_eq!(level.height(), 513);
        assert_eq!(level.depth_z(), 33);
        assert_eq!(level.tiles_across(), 2);
        assert_eq!(level.tiles_down(), 2);
        let meta = ImageMeta {
            levels: vec![level],
            axes: AxesDesc { t: 2, c: 4, z: 65 },
        };
        assert_eq!(meta.axes.planes(), 520);
        assert_eq!(AxesDesc::SINGLE.planes(), 1);
        let huge = AxesDesc { t: u32::MAX, c: u32::MAX, z: u32::MAX };
        assert_eq!(huge.checked_planes(), None);
        assert_eq!(huge.planes(), u64::MAX);
        let degenerate = LevelMeta {
            chunk_shape: [1, 1, 1, 0, 0],
            ..level
        };
        assert_eq!((degenerate.tiles_across(), degenerate.tiles_down()), (0, 0));
    }
}
