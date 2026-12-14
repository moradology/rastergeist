//! Invert the inner byte codec chain. A checksum covers the encoded bytes of
//! the immediately preceding codec, including any compression framing.

#[cfg(feature = "zarr")]
use crate::{FormatError, crc32c};
use cogzilla_codec::Compression;
use rg_core::ByteOrder;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Crc32c {
    None,
    /// Checksum covers the outer stored bytes (`[bytes, crc32c]` or `[bytes, gzip|zstd|blosc, crc32c]`).
    Outer,
    /// Checksum covers the uncompressed bytes inside compression (`[bytes, crc32c, gzip|zstd|blosc]`).
    Inner,
}

/// Bytes-to-bytes compression stage of a Zarr v2/v3 chunk codec chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkCompression {
    None,
    Gzip,
    Zstd,
    Blosc,
}

impl ChunkCompression {
    /// Nearest `cogzilla_codec::Compression` tag for IFD geometry descriptors.
    /// Zarr decoders always dispatch on `BlockSpec::zarr_codec`, not `BlockSpec::compression`.
    #[inline]
    pub fn tiff_compression(self) -> Compression {
        match self {
            Self::None | Self::Blosc => Compression::None,
            Self::Gzip => Compression::Deflate,
            Self::Zstd => Compression::Zstd,
        }
    }

    /// Map a Zarr v3 bytes-to-bytes codec name (`"gzip"`, `"zstd"`, `"blosc"`).
    #[inline]
    pub fn from_v3_name(name: &str) -> Option<Self> {
        match name {
            "gzip" => Some(Self::Gzip),
            "zstd" => Some(Self::Zstd),
            "blosc" => Some(Self::Blosc),
            _ => None,
        }
    }

    /// Map a Zarr v2 `compressor.id` (`None` for `compressor: null`).
    #[inline]
    pub fn from_v2_id(id: Option<&str>) -> Option<Self> {
        match id {
            None => Some(Self::None),
            Some("gzip") => Some(Self::Gzip),
            Some("zstd") => Some(Self::Zstd),
            Some("blosc") => Some(Self::Blosc),
            Some(_) => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkCodec {
    pub endian: ByteOrder,
    pub compression: ChunkCompression,
    pub crc32c: Crc32c,
}

impl ChunkCodec {
    #[inline]
    pub fn has_crc32c(self) -> bool {
        self.crc32c != Crc32c::None
    }
}

#[cfg(feature = "zarr")]
pub(super) fn checked_crc(input: &[u8]) -> Result<&[u8], FormatError> {
    let (bytes, trailer) = input
        .split_last_chunk::<4>()
        .ok_or(FormatError::Zarr("missing crc32c"))?;
    if crc32c(bytes).to_le_bytes() != *trailer {
        return Err(FormatError::Zarr("crc32c mismatch"));
    }
    Ok(bytes)
}
