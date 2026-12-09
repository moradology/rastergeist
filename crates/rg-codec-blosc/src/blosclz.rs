//! BloscLZ decoder, a bounds-checked port of `blosclz_decompress` from C-Blosc 1.21.

use crate::lz4::copy_match;

const MAX_DISTANCE: usize = 8191;

/// Decode a BloscLZ stream into `dst`; returns bytes written, `None` if corrupt.
pub fn decompress(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    let limit = src.len();
    let mut ip = 0usize;
    let mut op = 0usize;
    let mut ctrl = usize::from(*src.first()? & 31);
    ip += 1;

    loop {
        if ctrl >= 32 {
            // Match: 3-bit length, 13-bit distance (+ optional extensions).
            let mut len = (ctrl >> 5) - 1;
            let mut ofs = (ctrl & 31) << 8;
            if len == 6 {
                loop {
                    if ip + 1 >= limit {
                        return None;
                    }
                    let code = src[ip];
                    ip += 1;
                    len = len.checked_add(usize::from(code))?;
                    if code != 255 {
                        break;
                    }
                }
            } else if ip + 1 >= limit {
                return None;
            }
            let code = usize::from(src[ip]);
            ip += 1;
            len += 3;
            // `dist` is the C `op - ref` after its final `ref--`.
            let dist = if code == 255 && ofs == 31 << 8 {
                if ip + 1 >= limit {
                    return None;
                }
                ofs = (usize::from(src[ip]) << 8) + usize::from(src[ip + 1]);
                ip += 2;
                ofs + MAX_DISTANCE + 1
            } else {
                ofs + code + 1
            };
            let end = op.checked_add(len)?;
            if end > dst.len() || dist > op {
                return None;
            }
            if ip >= limit {
                break; // C-Blosc stops here without copying a trailing match.
            }
            ctrl = usize::from(src[ip]);
            ip += 1;
            copy_match(dst, op, dist, end);
            op = end;
        } else {
            // Literal run of ctrl + 1 bytes.
            let run = ctrl + 1;
            let lit = src.get(ip..ip + run)?;
            dst.get_mut(op..op + run)?.copy_from_slice(lit);
            op += run;
            ip += run;
            if ip >= limit {
                break;
            }
            ctrl = usize::from(src[ip]);
            ip += 1;
        }
    }
    Some(op)
}
