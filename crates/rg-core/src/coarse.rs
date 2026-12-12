//! Borrowed wire representation shared by RGBS validation and the histogram
//! consumer. The key stream and count stream are separate on disk.
#[derive(Debug, Clone, Copy)]
pub struct CoarseWire<'a> {
    pub zero: u64,
    pub total: u64,
    n: usize,
    keys: &'a [u8],
    counts: &'a [u8],
}
fn varint(bytes: &mut &[u8]) -> Option<u64> {
    let mut n = 0;
    for shift in (0..64).step_by(7) {
        let (&v, rest) = bytes.split_first()?;
        *bytes = rest;
        if shift == 63 && v > 1 {
            return None;
        }
        n |= u64::from(v & 127) << shift;
        if v < 128 {
            return (v != 0 || shift == 0).then_some(n);
        }
    }
    None
}
fn key(bytes: &mut &[u8], prior: Option<i32>) -> Option<i32> {
    let v = u32::try_from(varint(bytes)?).ok()?;
    match prior {
        None => Some((v >> 1) as i32 ^ -((v & 1) as i32)),
        Some(prior) if v > 0 => prior.checked_add(i32::try_from(v).ok()?),
        _ => None,
    }
}
impl<'a> CoarseWire<'a> {
    pub fn parse(p: u8, mut bytes: &'a [u8]) -> Option<Self> {
        if p > 7 {
            return None;
        }
        let zero = varint(&mut bytes)?;
        let n = usize::try_from(varint(&mut bytes)?).ok()?;
        let bound = 255i32 << p;
        if n > 2 * bound as usize || n > bytes.len() / 2 {
            return None;
        }
        let key_counts = bytes;
        let mut prior = None;
        for _ in 0..n {
            let k = key(&mut bytes, prior)?;
            if !(-bound..bound).contains(&k) {
                return None;
            }
            prior = Some(k);
        }
        let keys = &key_counts[..key_counts.len() - bytes.len()];
        let counts = bytes;
        let mut total = zero;
        for _ in 0..n {
            let count = varint(&mut bytes)?;
            if count == 0 {
                return None;
            }
            total = total.checked_add(count)?;
        }
        bytes.is_empty().then_some(Self {
            zero,
            total,
            n,
            keys,
            counts,
        })
    }
    pub fn buckets(&self) -> impl ExactSizeIterator<Item = (i32, u64)> + 'a {
        let mut keys = self.keys;
        let mut counts = self.counts;
        let mut prev = None;
        (0..self.n).map(move |_| {
            let k = key(&mut keys, prev).expect("validated immutable keys");
            prev = Some(k);
            (k, varint(&mut counts).expect("validated immutable counts"))
        })
    }
}
