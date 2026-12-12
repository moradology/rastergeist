use super::codec::checked_crc;
use crate::FormatError;
use rg_core::ByteOrder;
use std::ops::Range;

#[derive(Debug, Clone, Copy)]
pub(super) struct IndexLayout {
    pub entries: u32,
    pub at_start: bool,
    pub endian: ByteOrder,
    pub crc32c: bool,
}

pub(super) type Entries = Vec<Option<(u64, u32)>>;

impl IndexLayout {
    pub fn len(self) -> u64 {
        u64::from(self.entries) * 16 + if self.crc32c { 4 } else { 0 }
    }

    pub fn range(self, size: u64) -> Result<Range<u64>, FormatError> {
        let last = size
            .checked_sub(self.len())
            .ok_or(FormatError::Zarr("shard shorter than its index"))?;
        Ok(if self.at_start {
            0..self.len()
        } else {
            last..size
        })
    }

    pub fn parse(self, size: u64, input: &[u8]) -> Result<Entries, FormatError> {
        if self.len() != input.len() as u64 {
            return Err(FormatError::Zarr("shard index length mismatch"));
        }
        let index = self.range(size)?;
        let data = if self.at_start {
            index.end..size
        } else {
            0..index.start
        };
        let body = if self.crc32c {
            checked_crc(input)?
        } else {
            input
        };
        let number = |bytes: [u8; 8]| match self.endian {
            ByteOrder::Little => u64::from_le_bytes(bytes),
            ByteOrder::Big => u64::from_be_bytes(bytes),
        };
        body.chunks_exact(16)
            .map(|entry| {
                let offset = number(entry[..8].try_into().unwrap());
                let len = number(entry[8..].try_into().unwrap());
                if (offset, len) == (u64::MAX, u64::MAX) {
                    return Ok(None);
                }
                if len == 0
                    || offset < data.start
                    || offset.checked_add(len).is_none_or(|end| end > data.end)
                {
                    return Err(FormatError::Zarr("chunk range outside shard data"));
                }
                Ok(Some((
                    offset,
                    u32::try_from(len)
                        .map_err(|_| FormatError::Zarr("chunk exceeds u32 length"))?,
                )))
            })
            .collect()
    }
}
