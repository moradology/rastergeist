//! Fixed-size, independent lanes let LLVM select the host vector ISA.
pub(super) type V = [f32; 4];
pub(super) type M = [u32; 4];

macro_rules! binary {
    ($name:ident, $ty:ty, $op:tt) => {
        #[inline]
        pub(super) fn $name(a: $ty, b: $ty) -> $ty {
            std::array::from_fn(|i| a[i] $op b[i])
        }
    };
}

binary!(add, V, +);
binary!(sub, V, -);
binary!(mul, V, *);
binary!(div, V, /);
binary!(and, M, &);
macro_rules! compare {
    ($name:ident, $op:tt) => {
        #[inline]
        pub(super) fn $name(a: V, b: V) -> M {
            std::array::from_fn(|i| u32::from(a[i] $op b[i]).wrapping_neg())
        }
    };
}

compare!(eq, ==);
compare!(ne, !=);
compare!(lt, <);
#[inline]
pub(super) fn lower_bound(v: V, lo: V) -> V {
    select(lo, v, lt(v, lo))
}

#[inline]
pub(super) fn upper_bound(v: V, hi: V) -> V {
    std::array::from_fn(|i| if v[i] > hi[i] { hi[i] } else { v[i] })
}

#[inline]
pub(super) fn splat(x: f32) -> V {
    [x, x, x, x]
}
#[inline]
pub(super) fn mask(valid: bool) -> M {
    [u32::from(valid).wrapping_neg(); 4]
}
#[inline]
pub(super) fn select(yes: V, no: V, m: M) -> V {
    std::array::from_fn(|i| if m[i] != 0 { yes[i] } else { no[i] })
}
#[inline]
pub(super) fn positive_zero(v: V) -> V {
    add(v, splat(0.))
}

#[inline]
pub(super) fn from_f32(bytes: &[u8; 16]) -> V {
    bytes
        .as_chunks::<4>()
        .0
        .first_chunk::<4>()
        .unwrap()
        .map(f32::from_le_bytes)
}
#[inline]
pub(super) fn from_four_u16(bytes: &[u8; 8]) -> V {
    std::array::from_fn(|i| f32::from(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])))
}

#[inline]
pub(super) fn values(v: &[f32; 4]) -> V {
    *v
}
#[inline]
pub(super) fn store_values(v: V, out: &mut [f32; 4]) {
    *out = v;
}
#[inline]
pub(super) fn validity(bytes: &[u8; 4]) -> M {
    bytes.map(|b| u32::from(b != 0).wrapping_neg())
}
#[inline]
pub(super) fn packed_mask(m: M) -> u32 {
    u32::from_le_bytes(m.map(|x| x as u8))
}

#[inline]
pub(super) fn finite(v: V) -> M {
    v.map(|x| u32::from(x.is_finite()).wrapping_neg())
}

#[inline]
pub(super) fn store_pairs(v: V, ok: M, out: &mut [u8; 32]) {
    for (i, pair) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        pair[..4].copy_from_slice(&(v[i].to_bits() & ok[i]).to_le_bytes());
        pair[4..].copy_from_slice(&(1f32.to_bits() & ok[i]).to_le_bytes());
    }
}
