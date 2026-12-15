//! Invert the inner byte codec chain. A checksum covers the encoded bytes of
//! the immediately preceding codec, including any compression framing.

pub use crate::{ChunkCompression, Crc32c};
#[cfg(feature = "zarr")]
use crate::{FormatError, crc32c};
use rg_core::ByteOrder;

impl ChunkCompression {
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

impl From<ChunkCodec> for crate::CodecParams {
    fn from(codec: ChunkCodec) -> Self {
        Self {
            compression: codec.compression,
            crc32c: codec.crc32c,
        }
    }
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
