//! Pixel sample types.
//!
//! Moved from `cogzilla-raster` 0.15 (MIT) when rastergeist dropped its cogzilla dependencies;
//! variants, their order and every method are unchanged.

/// Pixel sample type shared by TIFF/COG, Zarr, kernel, codec, and server layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleType {
    /// Boolean (1 byte per sample, 0 or 1; produced by Zarr stores).
    Bool,
    /// Unsigned 1-bit packed integer (TIFF `NBITS=1`, unpacked to `uint8` values `0`/`1`).
    Uint1,
    /// Unsigned 4-bit packed integer (TIFF `NBITS=4`, unpacked to `uint8` values `0..=15`).
    Uint4,
    /// Unsigned 8-bit integer (Sentinel-2 TCI, visual RGB, QA masks).
    Uint8,
    /// Signed 8-bit integer.
    Int8,
    /// Unsigned 12-bit packed integer (TIFF `NBITS=12`, unpacked to `uint16` values `0..=4095`).
    Uint12,
    /// Unsigned 16-bit integer (Landsat Collection 2, Sentinel-2 L2A).
    Uint16,
    /// Signed 16-bit integer (SRTM / Copernicus DEMs, MODIS).
    Int16,
    /// Unsigned 32-bit integer (classification / counts).
    Uint32,
    /// Signed 32-bit integer.
    Int32,
    /// Unsigned 64-bit integer.
    Uint64,
    /// Signed 64-bit integer.
    Int64,
    /// IEEE-754 16-bit half-precision float (GeoTIFF `NBITS=16` `SampleFormat=3` and Zarr stores).
    Float16,
    /// IEEE-754 32-bit float (SAR RTC, DEMs, scientific COGs).
    Float32,
    /// IEEE-754 64-bit float (scientific / geodetic rasters).
    Float64,
    /// Complex signed 16-bit integer `(re: i16, im: i16)` (TIFF `SampleFormat=5`, 32 bpp).
    CInt16,
    /// Complex signed 32-bit integer `(re: i32, im: i32)` (TIFF `SampleFormat=5`, 64 bpp).
    CInt32,
    /// Complex IEEE-754 32-bit float `(re: f32, im: f32)` (TIFF `SampleFormat=6`, 64 bpp; Zarr `complex64`).
    CFloat32,
    /// Complex IEEE-754 64-bit float `(re: f64, im: f64)` (TIFF `SampleFormat=6`, 128 bpp; Zarr `complex128`).
    CFloat64,
}

impl SampleType {
    /// True for complex `(re, im)` sample types (`CInt16`, `CInt32`, `CFloat32`, `CFloat64`).
    #[inline(always)]
    pub const fn is_complex(self) -> bool {
        matches!(
            self,
            Self::CInt16 | Self::CInt32 | Self::CFloat32 | Self::CFloat64
        )
    }

    /// Byte width of a single scalar component (`2` for `CInt16`, `4` for `CInt32`/`CFloat32`,
    /// `8` for `CFloat64`, and equal to [`Self::bytes_per_sample`] for real types).
    #[inline(always)]
    pub const fn component_bytes(self) -> usize {
        match self {
            Self::CInt16 => 2,
            Self::CInt32 | Self::CFloat32 => 4,
            Self::CFloat64 => 8,
            _ => self.bytes_per_sample(),
        }
    }

    /// Storage width of one unpacked sample in bytes.
    #[inline(always)]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Bool | Self::Uint1 | Self::Uint4 | Self::Uint8 | Self::Int8 => 1,
            Self::Uint12 | Self::Uint16 | Self::Int16 | Self::Float16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 | Self::CInt16 => 4,
            Self::Uint64 | Self::Int64 | Self::Float64 | Self::CInt32 | Self::CFloat32 => 8,
            Self::CFloat64 => 16,
        }
    }

    /// Packed byte width of one uncompressed scanline of `width` pixels × `bands_in_tile` samples.
    /// For sub-byte / packed types (`Uint1`, `Uint4`, `Uint12`), TIFF pads each row to a byte boundary.
    #[inline(always)]
    pub const fn row_bytes(self, width: usize, bands_in_tile: usize) -> Option<usize> {
        let Some(samples) = width.checked_mul(bands_in_tile) else {
            return None;
        };
        match self {
            Self::Uint1 => Some(samples.div_ceil(8)),
            Self::Uint4 => Some(samples.div_ceil(2)),
            Self::Uint12 => match samples.checked_mul(3) {
                Some(n) => Some(n.div_ceil(2)),
                None => None,
            },
            _ => samples.checked_mul(self.bytes_per_sample()),
        }
    }

    /// Canonical NumPy/Zarr/GDAL dtype name (`"uint16"`, `"float32"`, `"bool"`, `"float16"`, …).
    /// Sub-byte / packed TIFF types (`Uint1`, `Uint4`, `Uint12`) report their unpacked GDAL / TiTiler dtype.
    #[inline(always)]
    pub const fn numpy_name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Uint1 | Self::Uint4 | Self::Uint8 => "uint8",
            Self::Int8 => "int8",
            Self::Uint12 | Self::Uint16 => "uint16",
            Self::Int16 => "int16",
            Self::Uint32 => "uint32",
            Self::Int32 => "int32",
            Self::Uint64 => "uint64",
            Self::Int64 => "int64",
            Self::Float16 => "float16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
            Self::CInt16 => "cint16",
            Self::CInt32 => "cint32",
            Self::CFloat32 => "complex64",
            Self::CFloat64 => "complex128",
        }
    }

    /// Parse a canonical NumPy dtype name (`"uint8"`, `"float32"`, `"bool"`, `"float16"`, …).
    #[inline]
    pub fn from_numpy_name(s: &str) -> Option<Self> {
        match s {
            "bool" => Some(Self::Bool),
            "uint8" => Some(Self::Uint8),
            "int8" => Some(Self::Int8),
            "uint16" => Some(Self::Uint16),
            "int16" => Some(Self::Int16),
            "uint32" => Some(Self::Uint32),
            "int32" => Some(Self::Int32),
            "uint64" => Some(Self::Uint64),
            "int64" => Some(Self::Int64),
            "float16" => Some(Self::Float16),
            "float32" => Some(Self::Float32),
            "float64" => Some(Self::Float64),
            "cint16" | "CInt16" => Some(Self::CInt16),
            "cint32" | "CInt32" => Some(Self::CInt32),
            "complex64" | "CFloat32" => Some(Self::CFloat32),
            "complex128" | "CFloat64" => Some(Self::CFloat64),
            _ => None,
        }
    }

    /// Little-endian NumPy `.npy` descriptor string (`"|u1"`, `"<u2"`, `"<f4"`, `"<c8"`, `"<c16"`, …).
    #[inline(always)]
    pub const fn npy_descr(self) -> &'static str {
        match self {
            Self::Bool => "|b1",
            Self::Uint1 | Self::Uint4 | Self::Uint8 => "|u1",
            Self::Int8 => "|i1",
            Self::Uint12 | Self::Uint16 => "<u2",
            Self::Int16 => "<i2",
            Self::Uint32 => "<u4",
            Self::Int32 => "<i4",
            Self::Uint64 => "<u8",
            Self::Int64 => "<i8",
            Self::Float16 => "<f2",
            Self::Float32 => "<f4",
            Self::Float64 => "<f8",
            Self::CInt16 | Self::CFloat32 => "<c8",
            Self::CInt32 | Self::CFloat64 => "<c16",
        }
    }

    /// The `(min, max)` range of the dtype this type is *reported* as ([`Self::numpy_name`]), for
    /// TiTiler's `dtype_ranges` default rescale. Packed types (`Uint1`, `Uint4`, `Uint12`)
    /// report their unpacked GDAL dtype's range (`0..255` / `0..65535`); floats and complex return `None`.
    #[inline(always)]
    pub const fn reported_range(self) -> Option<(f32, f32)> {
        match self {
            Self::Bool => Some((0.0, 1.0)),
            Self::Uint1 | Self::Uint4 | Self::Uint8 => Some((0.0, 255.0)),
            Self::Int8 => Some((-128.0, 127.0)),
            Self::Uint12 | Self::Uint16 => Some((0.0, 65_535.0)),
            Self::Int16 => Some((-32_768.0, 32_767.0)),
            Self::Uint32 => Some((0.0, u32::MAX as f32)),
            Self::Int32 => Some((i32::MIN as f32, i32::MAX as f32)),
            Self::Uint64 => Some((0.0, u64::MAX as f32)),
            Self::Int64 => Some((i64::MIN as f32, i64::MAX as f32)),
            Self::Float16
            | Self::Float32
            | Self::Float64
            | Self::CInt16
            | Self::CInt32
            | Self::CFloat32
            | Self::CFloat64 => None,
        }
    }

    /// The exact `(min, max)` values this sample type can actually store (`f64`), or `None`
    /// for floating-point and complex types. Used for post-resample clamping (preventing cubic/lanczos
    /// overshoot past packed bit widths: `Uint1` `0..1`, `Uint4` `0..15`, `Uint12` `0..4095`)
    /// and integer-range checks.
    #[inline(always)]
    pub const fn storable_range(self) -> Option<(f64, f64)> {
        match self {
            Self::Bool | Self::Uint1 => Some((0.0, 1.0)),
            Self::Uint4 => Some((0.0, 15.0)),
            Self::Uint8 => Some((0.0, 255.0)),
            Self::Int8 => Some((-128.0, 127.0)),
            Self::Uint12 => Some((0.0, 4095.0)),
            Self::Uint16 => Some((0.0, 65_535.0)),
            Self::Int16 => Some((-32_768.0, 32_767.0)),
            Self::Uint32 => Some((0.0, u32::MAX as f64)),
            Self::Int32 => Some((i32::MIN as f64, i32::MAX as f64)),
            Self::Uint64 => Some((0.0, u64::MAX as f64)),
            Self::Int64 => Some((i64::MIN as f64, i64::MAX as f64)),
            Self::Float16
            | Self::Float32
            | Self::Float64
            | Self::CInt16
            | Self::CInt32
            | Self::CFloat32
            | Self::CFloat64 => None,
        }
    }

    /// True when the sample type has values that cannot be represented exactly in IEEE-754 `f32`
    /// (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`, `CInt32`, `CFloat64`), requiring `f64` storage on data paths.
    #[inline(always)]
    pub const fn needs_f64(self) -> bool {
        matches!(
            self,
            Self::Uint32
                | Self::Int32
                | Self::Uint64
                | Self::Int64
                | Self::Float64
                | Self::CInt32
                | Self::CFloat64
        )
    }
}

impl std::fmt::Display for SampleType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.numpy_name())
    }
}
