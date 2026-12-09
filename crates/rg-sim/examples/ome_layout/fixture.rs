//! Deterministic single-object writer-layout models. Unwritten tiles are sparse.
use std::ops::Range;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    Packed,
    Legacy,
    Scattered,
}
pub const SHAPES: [(usize, usize); 3] = [(8192, 4096), (512, 256), (32, 16)];
pub const PLANES: usize = 8;
pub fn pixel(plane: usize, level: usize, tile: usize, i: usize) -> u8 {
    ((plane * 31 + level * 89 + tile * 17 + tile / 256 + i * 7 + i / 16) % 251) as u8
}
pub struct Fixture {
    pub bytes: Vec<u8>,
    pub forbidden: Vec<Range<u64>>,
    pub big: bool,
    pub little: bool,
}

struct Writer {
    buf: Vec<u8>,
    big: bool,
    little: bool,
}
impl Writer {
    fn put(&mut self, at: usize, n: usize, val: usize) {
        let v = val as u64;
        if self.little {
            self.buf[at..at + n].copy_from_slice(&v.to_le_bytes()[..n])
        } else {
            self.buf[at..at + n].copy_from_slice(&v.to_be_bytes()[8 - n..])
        }
    }
    fn reserve(&mut self, n: usize) -> usize {
        let at = self.buf.len().next_multiple_of(8);
        self.buf.resize(at + n, 0);
        at
    }
    fn directory(&mut self, at: usize, mut tags: Vec<(usize, usize, usize, usize)>, next: usize) {
        let (prefix, stride, slot) = if self.big { (8, 20, 8) } else { (2, 12, 4) };
        tags.sort_unstable();
        self.put(at, prefix, tags.len());
        let mut pos = at + prefix;
        for (tag, kind, count, value) in tags {
            self.put(pos, 2, tag);
            self.put(pos + 2, 2, kind);
            self.put(pos + 4, stride - slot - 4, count);
            let width = match kind {
                2 => 1,
                3 => 2,
                4 | 13 => 4,
                16 | 18 => 8,
                _ => unreachable!(),
            };
            // All inline fields in this fixture are scalar.
            self.put(
                pos + stride - slot,
                if width * count <= slot { width } else { slot },
                value,
            );
            pos += stride;
        }
        self.put(pos, slot, next);
    }
}
impl Fixture {
    pub fn new(layout: Layout, big: bool, little: bool) -> Self {
        let mut w = Writer {
            buf: vec![0; 128 * 1024],
            big,
            little,
        };
        let mut forbidden = Vec::new();
        let slot = if big { 8 } else { 4 };
        let kind = if big { 16 } else { 4 };
        let mut xml = String::from(
            "<OME xmlns='http://www.openmicroscopy.org/Schemas/OME/2016-06'><Image ID='Image:0'><Pixels Type='uint8' ID='Pixels:0' DimensionOrder='XYCZT' SizeX='8192' SizeY='4096' SizeT='1' SizeC='4' SizeZ='2'>",
        );
        for c in 0..4 {
            xml.push_str(&format!("<Channel ID='Channel:{c}' SamplesPerPixel='1'/>"))
        }
        if layout == Layout::Legacy {
            for p in 0..PLANES {
                xml.push_str(&format!(
                    "<TiffData IFD='{}' FirstC='{}' FirstZ='{}'/>",
                    p * 3,
                    p % 4,
                    p / 4
                ))
            }
        } else {
            xml.push_str("<TiffData/>")
        }
        xml.push_str("</Pixels></Image><!--");
        xml.extend(std::iter::repeat_n('x', 2 * 1024 * 1024));
        xml.push_str("--></OME>\0");
        let x = w.reserve(xml.len());
        w.buf[x..x + xml.len()].copy_from_slice(xml.as_bytes());
        forbidden.push(x as u64..(x + xml.len()) as u64);
        let mut dirs = Vec::new();
        for p in 0..PLANES {
            for (l, (width, height)) in SHAPES.into_iter().enumerate() {
                let n = width.div_ceil(16) * height.div_ceil(16);
                let (o, c) = if l == 2 && layout != Layout::Legacy {
                    (14336 + p * 128, 14400 + p * 128)
                } else {
                    (w.reserve(n * slot), w.reserve(n * slot))
                };
                if l == 0 {
                    for a in [o, c] {
                        forbidden.push(a as u64..(a + n * slot) as u64)
                    }
                }
                for tile in [0, n / 2, n - 1]
                    .into_iter()
                    .collect::<std::collections::BTreeSet<_>>()
                {
                    let pos = w.reserve(256);
                    for i in 0..256 {
                        w.buf[pos + i] = pixel(p, l, tile, i)
                    }
                    w.put(o + tile * slot, slot, pos);
                    w.put(c + tile * slot, slot, 256);
                }
                let mut t = vec![
                    (254, 4, 1, usize::from(l != 0)),
                    (256, 4, 1, width),
                    (257, 4, 1, height),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (322, 4, 1, 16),
                    (323, 4, 1, 16),
                    (324, kind, n, o),
                    (325, kind, n, c),
                ];
                if p == 0 && l == 0 {
                    t.push((270, 2, xml.len(), x))
                }
                dirs.push(t);
            }
        }
        let end = if layout == Layout::Scattered {
            w.reserve(65536)
        } else {
            0
        };
        let pos = |p: usize, l: usize| match layout {
            Layout::Scattered => end + 256 + p * 512 + l * 24576,
            _ => 256 + (p * 3 + l) * 512,
        };
        w.buf[..2].copy_from_slice(if little { b"II" } else { b"MM" });
        w.put(2, 2, if big { 43 } else { 42 });
        if big {
            w.put(4, 2, 8);
            w.put(8, 8, pos(0, 0));
        } else {
            w.put(4, 4, pos(0, 0));
        }
        for (i, mut tags) in dirs.into_iter().enumerate() {
            let (p, l) = (i / 3, i % 3);
            if l == 0 && layout != Layout::Legacy {
                let a = 13312 + p * 32;
                w.put(a, slot, pos(p, 1));
                w.put(a + slot, slot, pos(p, 2));
                tags.push((330, if big { 18 } else { 13 }, 2, a));
            }
            let next = if layout == Layout::Legacy && l < 2 {
                pos(p, l + 1)
            } else if p + 1 < PLANES && (l == 0 || layout == Layout::Legacy) {
                pos(p + 1, 0)
            } else {
                0
            };
            w.directory(pos(p, l), tags, next);
        }
        Fixture {
            bytes: w.buf,
            forbidden,
            big,
            little,
        }
    }
}
