//! Invert the inner byte codec chain. A checksum covers the encoded bytes of
//! the immediately preceding codec, including any compression framing.

#[cfg(feature = "zarr")]
use crate::{FormatError, crc32c};
use cogzilla_codec::Compression;
use rg_core::ByteOrder;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Crc32c {
    None,
    /// Checksum covers the outer stored bytes (`[bytes, crc32c]` or `[bytes, gzip|zstd, crc32c]`).
    Outer,
    /// Checksum covers the uncompressed bytes inside compression (`[bytes, crc32c, gzip|zstd]`).
    Inner,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkCodec {
    pub endian: ByteOrder,
    pub compression: Compression,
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
