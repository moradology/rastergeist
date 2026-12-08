//! Byte-addressed TIFF directories. Array descriptors always point at the first
//! element, even when the entire array lives inside an IFD entry's value slot.
use rg_core::SampleType;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("need {len} bytes at {offset}")]
pub struct NeedRange {
    pub offset: u64,
    pub len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WalkError {
    #[error(transparent)]
    NeedRange(#[from] NeedRange),
    #[error("invalid or unsupported TIFF: {0}")]
    Invalid(&'static str),
}
pub(crate) use WalkError::Invalid;
pub(crate) type Result<T> = std::result::Result<T, WalkError>;

#[derive(Debug, Clone)]
pub struct DirectoryWalker {
    size: u64,
    probe: u64,
    // Disjoint, non-adjacent spans. Preview and final locators share their bytes.
    spans: BTreeMap<u64, Arc<Vec<u8>>>,
}

impl DirectoryWalker {
    pub fn new(object_len: u64, pointer_probe: u64) -> Self {
        Self {
            size: object_len,
            probe: pointer_probe,
            spans: BTreeMap::new(),
        }
    }
    pub fn tail_probe(&self) -> NeedRange {
        let len = self.probe.min(self.size);
        NeedRange {
            offset: self.size - len,
            len,
        }
    }
    pub(crate) fn check(&self, at: u64, n: u64) -> Result<()> {
        if at > self.size || n > self.size - at {
            Err(Invalid("range outside object"))
        } else {
            Ok(())
        }
    }
    /// Accept a response, including overlapping or out-of-order prefetched ranges.
    pub fn push(&mut self, mut at: u64, mut bytes: Vec<u8>) -> Result<()> {
        self.check(at, bytes.len() as u64)?;
        if bytes.is_empty() {
            return Err(Invalid("empty range response"));
        }
        let end = at + bytes.len() as u64;
        if let Some((&start, old)) = self.spans.range(..=at).next_back() {
            let old_end = start + old.len() as u64;
            if old_end >= end {
                return Ok(());
            }
            if old_end >= at {
                let mut joined = Arc::unwrap_or_clone(self.spans.remove(&start).unwrap());
                joined.extend_from_slice(&bytes[(old_end - at) as usize..]);
                bytes = joined;
                at = start;
            }
        }
        while let Some((&start, _)) = self.spans.range(at..=end).next() {
            let old = self.spans.remove(&start).unwrap();
            if start + old.len() as u64 > end {
                bytes.extend_from_slice(&old[(end - start) as usize..]);
            }
        }
        self.spans.insert(at, Arc::new(bytes));
        Ok(())
    }
    pub(crate) fn read(&self, at: u64, n: u64, probe: u64) -> Result<&[u8]> {
        self.check(at, n)?;
        let mut missing = at;
        if let Some((&start, buf)) = self.spans.range(..=at).next_back() {
            let end = start + buf.len() as u64;
            if end >= at + n {
                return Ok(&buf[(at - start) as usize..(at + n - start) as usize]);
            }
            missing = missing.max(end);
        }
        let limit = self
            .spans
            .range(missing..)
            .next()
            .map_or(self.size, |(&k, _)| k);
        Err(NeedRange {
            offset: missing,
            len: (at + n - missing).max(probe).min(limit - missing),
        }
        .into())
    }
    pub fn header(&self) -> Result<Header> {
        let b = self.read(0, 8, self.probe)?;
        let little = match &b[..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Err(Invalid("byte order")),
        };
        let big = match number(&b[2..4], little) {
            42 => false,
            43 => true,
            _ => return Err(Invalid("magic")),
        };
        let first = if big {
            if number(&b[4..6], little) != 8 || b[6..8] != [0, 0] {
                return Err(Invalid("BigTIFF offset size or reserved field"));
            }
            number(self.read(8, 8, self.probe)?, little)
        } else {
            number(&b[4..8], little)
        };
        let h = Header { little, big, first };
        h.pointer(self, first)?;
        Ok(h)
    }
    pub fn directory(&self, h: Header, at: u64) -> Result<Directory> {
        h.pointer(self, at)?;
        let (prefix, stride, slot) = if h.big { (8, 20, 8) } else { (2, 12, 4) };
        let count = number(self.read(at, prefix, self.probe)?, h.little);
        if count > 65536 {
            return Err(Invalid("too many IFD tags"));
        }
        let bytes = self.read(at + prefix, count * stride + slot, self.probe)?;
        let mut tags = BTreeMap::new();
        for (i, e) in bytes[..(count * stride) as usize]
            .chunks_exact(stride as usize)
            .enumerate()
        {
            let tag = number(&e[..2], h.little);
            if !matches!(
                tag,
                254 | 256 | 257 | 258 | 270 | 273 | 277 | 278 | 279 | 284 | 322..=325 | 330 | 339
            ) {
                continue;
            }
            let kind = number(&e[2..4], h.little);
            let width = match kind {
                1 | 2 => 1,
                3 => 2,
                4 | 13 => 4,
                16 | 18 => 8,
                _ => return Err(Invalid("tag type")),
            };
            if (!h.big && matches!(kind, 16 | 18))
                || !(match tag {
                    270 => kind == 2,
                    330 => matches!(kind, 4 | 13 | 16 | 18),
                    _ => matches!(kind, 3 | 4 | 16),
                })
            {
                return Err(Invalid("wrong field type"));
            }
            let pos = (stride - slot) as usize;
            let n = number(&e[4..pos], h.little);
            let size = n.checked_mul(width).ok_or(Invalid("tag length overflow"))?;
            if size == 0 {
                return Err(Invalid("empty tag"));
            }
            let start = if size <= slot {
                at + prefix + i as u64 * stride + pos as u64
            } else {
                let pointer = number(&e[pos..], h.little);
                if pointer < h.header_len() {
                    return Err(Invalid("invalid external tag pointer"));
                }
                pointer
            };
            self.check(start, size)?;
            if tags.insert(tag, Array { start, n, width }).is_some() {
                return Err(Invalid("duplicate tag"));
            }
        }
        let scalar = |tag, default| -> Result<u64> {
            match tags.get(&tag) {
                Some(a) if a.n == 1 => a.get(self, h, 0, 0),
                Some(_) => Err(Invalid("expected scalar")),
                None => Ok(default),
            }
        };
        let dim = |tag, default| -> Result<u32> {
            u32::try_from(scalar(tag, default)?)
                .ok()
                .filter(|&v| v > 0)
                .ok_or(Invalid("invalid dimensions"))
        };
        let width = dim(256, 0)?;
        let height = dim(257, 0)?;
        let samples = u16::try_from(dim(277, 1)?).map_err(|_| Invalid("samples per pixel"))?;
        if samples > 1 && scalar(284, 1)? != 1 {
            return Err(Invalid("separate sample planes"));
        }
        let component = |tag, default| -> Result<u64> {
            let Some(a) = tags.get(&tag) else {
                return Ok(default);
            };
            if a.n != 1 && a.n != u64::from(samples) {
                return Err(Invalid("component count"));
            }
            let first = a.get(self, h, 0, 0)?;
            for i in 1..a.n {
                if a.get(self, h, i, self.probe)? != first {
                    return Err(Invalid("mixed component types"));
                }
            }
            Ok(first)
        };
        use SampleType::*;
        let sample_type = match (component(339, 1)?, component(258, 1)?) {
            (1, 1) => Uint1,
            (1, 4) => Uint4,
            (1, 8) => Uint8,
            (1, 12) => Uint12,
            (1, 16) => Uint16,
            (1, 32) => Uint32,
            (1, 64) => Uint64,
            (2, 8) => Int8,
            (2, 16) => Int16,
            (2, 32) => Int32,
            (2, 64) => Int64,
            (3, 16) => Float16,
            (3, 32) => Float32,
            (3, 64) => Float64,
            _ => return Err(Invalid("sample type")),
        };
        let (tw, th, ot, ct) = if tags.contains_key(&322) || tags.contains_key(&324) {
            (dim(322, 0)?, dim(323, 0)?, 324, 325)
        } else {
            (width, dim(278, height.into())?.min(height), 273, 279)
        };
        let offsets = *tags.get(&ot).ok_or(Invalid("missing offsets"))?;
        let counts = *tags.get(&ct).ok_or(Invalid("missing byte counts"))?;
        if offsets.n != u64::from(width.div_ceil(tw)) * u64::from(height.div_ceil(th))
            || counts.n != offsets.n
        {
            return Err(Invalid("block table cardinality"));
        }
        let next = number(&bytes[(count * stride) as usize..], h.little);
        if next != 0 {
            h.pointer(self, next)?
        }
        Ok(Directory {
            width,
            height,
            tw,
            th,
            samples,
            sample_type,
            reduced: scalar(254, 0)? & 1 != 0,
            next,
            sub: tags.get(&330).copied(),
            description: tags.get(&270).copied(),
            offsets,
            counts,
        })
    }
}

fn number(b: &[u8], little: bool) -> u64 {
    if little {
        b.iter().rev().fold(0, |n, &v| n << 8 | u64::from(v))
    } else {
        b.iter().fold(0, |n, &v| n << 8 | u64::from(v))
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Header {
    little: bool,
    big: bool,
    pub first: u64,
}
impl Header {
    fn header_len(self) -> u64 {
        if self.big { 16 } else { 8 }
    }
    fn pointer(self, w: &DirectoryWalker, p: u64) -> Result<()> {
        if p < self.header_len() {
            return Err(Invalid("invalid IFD pointer"));
        }
        w.check(p, if self.big { 8 } else { 2 })
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Array {
    pub start: u64,
    pub n: u64,
    pub width: u64,
}
impl Array {
    /// Read a single array element, optionally prefetching subsequent bytes.
    pub fn get(self, w: &DirectoryWalker, h: Header, i: u64, window: u64) -> Result<u64> {
        if i >= self.n {
            return Err(Invalid("array index"));
        }
        if !matches!(self.width, 1 | 2 | 4 | 8) {
            return Err(Invalid("array element width"));
        }
        let len = self
            .n
            .checked_mul(self.width)
            .ok_or(Invalid("array length overflow"))?;
        w.check(self.start, len)?;
        let at = self.start + i * self.width;
        Ok(number(
            w.read(at, self.width, window.min((self.n - i) * self.width))?,
            h.little,
        ))
    }
}
#[derive(Debug, Clone)]
pub struct Directory {
    pub width: u32,
    pub height: u32,
    pub tw: u32,
    pub th: u32,
    pub samples: u16,
    pub sample_type: SampleType,
    pub reduced: bool,
    pub next: u64,
    pub sub: Option<Array>,
    pub description: Option<Array>,
    pub offsets: Array,
    pub counts: Array,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::{BlockLoc, ObjectFetchMode, ObjectId};

    // Classic TIFF with two strips. SHORT array values fit inline, even in BE.
    fn strips() -> Vec<u8> {
        let mut b = b"MM\0*\0\0\0\x08".to_vec();
        let tags = [
            (256u16, 1u32, 2u32 << 16),
            (257, 1, 2 << 16),
            (258, 1, 8 << 16),
            (273, 2, (86 << 16) | 88),
            (278, 1, 1 << 16),
            (279, 2, (2 << 16) | 2),
        ];
        b.extend_from_slice(&(tags.len() as u16).to_be_bytes());
        for (tag, count, value) in tags {
            b.extend_from_slice(&tag.to_be_bytes());
            b.extend_from_slice(&3u16.to_be_bytes());
            b.extend_from_slice(&count.to_be_bytes());
            b.extend_from_slice(&value.to_be_bytes());
        }
        b.extend_from_slice(&0u32.to_be_bytes());
        b.extend_from_slice(&[1, 2, 3, 4]);
        b
    }
    fn reader(b: &[u8]) -> DirectoryWalker {
        let mut r = DirectoryWalker::new(b.len() as u64, 16);
        if !b.is_empty() {
            r.push(0, b.to_vec()).unwrap()
        }
        r
    }
    #[test]
    fn strips_and_every_truncation() {
        let bytes = strips();
        let r = reader(&bytes);
        let loc = r.preview(ObjectId(1)).unwrap();
        for i in 0..2 {
            assert_eq!(
                loc.try_locate(0, i).unwrap(),
                BlockLoc::Fetch {
                    object: ObjectId(1),
                    mode: ObjectFetchMode::Range {
                        offset: 86 + 2 * i,
                        len: 2
                    }
                }
            );
        }
        for n in 0..bytes.len() {
            match reader(&bytes[..n]).preview(ObjectId(1)) {
                Err(WalkError::Invalid(_)) => {}
                Ok(loc) => assert!(matches!(loc.try_locate(0, 1), Err(WalkError::Invalid(_)))),
                other => panic!("truncated file {n}: {other:?}"),
            }
        }
    }
    #[test]
    fn corrupted_pointers_and_counts() {
        let base = strips();
        for (at, values) in [
            (82, &8u32.to_be_bytes()[..]),
            (4, &u32::MAX.to_be_bytes()),
            (8, &u16::MAX.to_be_bytes()),
            (50, &u32::MAX.to_be_bytes()),
            (54, &u32::MAX.to_be_bytes()),
        ] {
            let mut b = base.clone();
            b[at..at + values.len()].copy_from_slice(values);
            match reader(&b).preview(ObjectId(0)) {
                Err(WalkError::Invalid(_)) => {}
                Ok(l) => assert!(l.try_locate(0, 0).is_err()),
                Err(e) => panic!("{e}"),
            }
        }
        let mut big = b"II+\0\x08\0\0\0".to_vec();
        big.extend_from_slice(&16u64.to_le_bytes());
        big.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(reader(&big).preview(ObjectId(0)).is_err());
        for at in [4, 6, 8] {
            let mut invalid = big.clone();
            invalid[at] = 255;
            assert!(reader(&invalid).header().is_err());
        }
        // The object itself can be bigger than usize on a 32-bit client.
        let mut r = DirectoryWalker::new(u64::MAX, 65536);
        big[8..16].copy_from_slice(&(u64::MAX - 7).to_le_bytes());
        r.push(0, big).unwrap();
        assert!(matches!(r.header(), Err(WalkError::Invalid(_))));
    }
    #[test]
    fn bigtiff_above_four_gib_and_overflowing_external_table() {
        let ifd = (1u64 << 32) + 16;
        let payload = ifd + 4096;
        let mut header = b"II+\0\x08\0\0\0".to_vec();
        header.extend_from_slice(&ifd.to_le_bytes());
        let mut r = DirectoryWalker::new(payload + 1, 16384);
        r.push(0, header).unwrap();
        let build = |count: u64| {
            let mut dir = 4u64.to_le_bytes().to_vec();
            for (tag, n, value) in [
                (256u16, 1, 1),
                (257, 1, 1),
                (273, count, payload),
                (279, 1, 1),
            ] {
                dir.extend_from_slice(&tag.to_le_bytes());
                dir.extend_from_slice(&16u16.to_le_bytes());
                dir.extend_from_slice(&n.to_le_bytes());
                dir.extend_from_slice(&value.to_le_bytes());
            }
            dir.extend_from_slice(&0u64.to_le_bytes());
            dir
        };
        let mut bad = r.clone();
        bad.push(ifd, build(u64::MAX)).unwrap();
        assert_eq!(
            bad.preview(ObjectId(0)).unwrap_err(),
            Invalid("tag length overflow")
        );
        r.push(ifd, build(1)).unwrap();
        assert_eq!(
            r.preview(ObjectId(0)).unwrap().try_locate(0, 0).unwrap(),
            BlockLoc::Fetch {
                object: ObjectId(0),
                mode: ObjectFetchMode::Range {
                    offset: payload,
                    len: 1
                }
            }
        );
    }
    #[test]
    fn arbitrary_byte_mutations_terminate_on_resident_input() {
        let base = strips();
        for pos in 0..base.len() {
            for mask in [1, 128, 255] {
                let mut b = base.clone();
                b[pos] ^= mask;
                match reader(&b).preview(ObjectId(0)) {
                    Ok(l) => {
                        let _ = l.try_locate(0, u64::MAX);
                        let _ = l.try_locate(0, 0);
                    }
                    Err(WalkError::Invalid(_)) => {}
                    Err(e) => panic!("requested resident bytes: {e}"),
                }
            }
        }
    }
    #[test]
    fn out_of_order_partial_and_overlapping_ranges() {
        let mut w = DirectoryWalker::new(16, 4);
        w.push(6, (6..10).collect()).unwrap();
        w.push(12, (12..16).collect()).unwrap();
        w.push(0, (0..4).collect()).unwrap();
        assert_eq!(
            w.read(2, 12, 16),
            Err(NeedRange { offset: 4, len: 2 }.into())
        );
        w.push(3, (3..8).collect()).unwrap();
        w.push(10, (10..13).collect()).unwrap();
        assert_eq!(w.read(0, 16, 4).unwrap(), (0..16).collect::<Vec<_>>());
    }
}
