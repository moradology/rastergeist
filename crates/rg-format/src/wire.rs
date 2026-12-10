//! Common checked addressing for derived metadata files. Fixed-field readers
//! below only operate on records whose complete length has already been checked.
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("invalid sidecar: {0}")]
pub struct WireError(pub &'static str);

pub(crate) type Result<T> = std::result::Result<T, WireError>;
pub(crate) fn require(ok: bool, reason: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(WireError(reason)) }
}

pub(crate) fn slice(b: &[u8], off: u64, len: u64) -> Result<&[u8]> {
    let end = off.checked_add(len).ok_or(WireError("range overflow"))?;
    let start = usize::try_from(off).map_err(|_| WireError("offset overflow"))?;
    let end = usize::try_from(end).map_err(|_| WireError("length overflow"))?;
    b.get(start..end).ok_or(WireError("truncated range"))
}
pub(crate) fn u16le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}
pub(crate) fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
pub(crate) fn u64le(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
pub(crate) fn align8(v: u64) -> Result<u64> {
    v.checked_add(7)
        .map(|n| n & !7)
        .ok_or(WireError("alignment overflow"))
}
pub(crate) fn pad8(out: &mut Vec<u8>) {
    while !out.len().is_multiple_of(8) {
        out.push(0);
    }
}
pub(crate) fn put<const N: usize>(b: &mut [u8], i: usize, value: [u8; N]) {
    b[i..i + N].copy_from_slice(&value);
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut v = i as u32;
        let mut bit = 0;
        while bit < 8 {
            v = (v >> 1) ^ (0x82f63b78 & 0u32.wrapping_sub(v & 1));
            bit += 1;
        }
        table[i] = v;
        i += 1;
    }
    table
};
/// Castagnoli CRC, reflected, initial and final XOR 0xffffffff.
pub fn crc32c(bytes: &[u8]) -> u32 {
    crc32c_extend(0, bytes)
}
pub(crate) fn crc32c_extend(previous: u32, bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!previous, |crc, b| {
        (crc >> 8) ^ CRC_TABLE[((crc as u8) ^ b) as usize]
    })
}
