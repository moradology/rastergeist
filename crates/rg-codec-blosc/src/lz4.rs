//! LZ4 block-format decoder (shared by LZ4 and LZ4HC). Bounds-checked, panic-free.

/// Decode one LZ4 block from `src` into `dst`; returns bytes written, `None` if corrupt.
pub fn decompress(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    let (mut ip, mut op) = (0usize, 0usize);
    loop {
        let token = *src.get(ip)?;
        ip += 1;

        let lit = extend(src, &mut ip, usize::from(token >> 4))?;
        let lit_src = src.get(ip..ip.checked_add(lit)?)?;
        dst.get_mut(op..op.checked_add(lit)?)?
            .copy_from_slice(lit_src);
        ip += lit;
        op += lit;
        if ip == src.len() {
            return Some(op); // The last sequence carries literals only.
        }

        let offset = usize::from(u16::from_le_bytes([*src.get(ip)?, *src.get(ip + 1)?]));
        ip += 2;
        if offset == 0 || offset > op {
            return None;
        }
        let len = extend(src, &mut ip, usize::from(token & 15))?.checked_add(4)?;
        let end = op.checked_add(len)?;
        if end > dst.len() {
            return None;
        }
        copy_match(dst, op, offset, end);
        op = end;
    }
}

/// Read an LZ4 length with 255-continuation bytes when the nibble is 15.
#[inline(always)]
fn extend(src: &[u8], ip: &mut usize, mut len: usize) -> Option<usize> {
    if len == 15 {
        loop {
            let b = *src.get(*ip)?;
            *ip += 1;
            len = len.checked_add(usize::from(b))?;
            if b != 255 {
                break;
            }
        }
    }
    Some(len)
}

/// Copy `dst[op - offset ..]` to `dst[op..end]` with LZ77 overlap semantics.
/// Caller guarantees `0 < offset <= op` and `end <= dst.len()`.
#[inline(always)]
pub(crate) fn copy_match(dst: &mut [u8], op: usize, offset: usize, end: usize) {
    let from = op - offset;
    let len = end - op;
    if offset >= len {
        dst.copy_within(from..from + len, op);
    } else if offset == 1 {
        let b = dst[from];
        dst[op..end].fill(b);
    } else {
        // Repeat the period, doubling the non-overlapping chunk each pass.
        let mut at = op;
        while at < end {
            let n = (at - from).min(end - at);
            dst.copy_within(from..from + n, at);
            at += n;
        }
    }
}
