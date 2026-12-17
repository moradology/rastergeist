//! Independent single-block decode oracle for fixture TIFFs.
//!
//! The IFD reader, inflate call, predictor reversal and sample validity here share no code with
//! `rg-format`, so tests can compare rastergeist's decode path against them. The API mirrors
//! cogzilla-tiff 0.15's `parse_cog` / `CogIndex::block` / `decode_from_slice` oracle. Blocks may
//! be uncompressed, LZW (via weezl, not rg-format's tifflzw) or Deflate, with Predictor 1, 2 or 3.
//!
//! A sample is valid when it is finite, differs from the `GDAL_NODATA` value in the sample's own
//! type, and, when an `ExtraSamples` alpha band exists, that pixel's alpha is above zero.
//! Internal mask IFDs are rejected rather than half-supported.

use std::io::Read as _;

/// 1-based band number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandIndex(u16);

impl BandIndex {
    pub const fn new(band: u16) -> Option<Self> {
        if band == 0 { None } else { Some(Self(band)) }
    }
}

/// A sample in its native type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SampleValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
}

impl SampleValue {
    fn as_f64(self) -> f64 {
        match self {
            Self::U8(v) => f64::from(v),
            Self::I8(v) => f64::from(v),
            Self::U16(v) => f64::from(v),
            Self::I16(v) => f64::from(v),
            Self::U32(v) => f64::from(v),
            Self::I32(v) => f64::from(v),
            Self::U64(v) => v as f64,
            Self::I64(v) => v as f64,
            Self::F32(v) => f64::from(v),
            Self::F64(v) => v,
        }
    }

    fn as_int(self) -> Option<i128> {
        Some(match self {
            Self::U8(v) => i128::from(v),
            Self::I8(v) => i128::from(v),
            Self::U16(v) => i128::from(v),
            Self::I16(v) => i128::from(v),
            Self::U32(v) => i128::from(v),
            Self::I32(v) => i128::from(v),
            Self::U64(v) => i128::from(v),
            Self::I64(v) => i128::from(v),
            Self::F32(_) | Self::F64(_) => return None,
        })
    }
}

/// A decoded sample and whether it is valid data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub value: SampleValue,
    pub valid: bool,
}

const TAG_SUBFILE: u16 = 254;
const TAG_WIDTH: u16 = 256;
const TAG_HEIGHT: u16 = 257;
const TAG_BPS: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_SPP: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_COUNTS: u16 = 279;
const TAG_PLANAR: u16 = 284;
const TAG_PREDICTOR: u16 = 317;
const TAG_TILE_WIDTH: u16 = 322;
const TAG_TILE_LENGTH: u16 = 323;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_COUNTS: u16 = 325;
const TAG_EXTRA_SAMPLES: u16 = 338;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_GDAL_NODATA: u16 = 42113;

/// Raw tag values: integers widened to `u64`, ASCII without its trailing NUL.
#[derive(Clone, Debug, PartialEq)]
pub enum TagValue {
    Ints(Vec<u64>),
    Doubles(Vec<f64>),
    Ascii(String),
    Other(Vec<u8>),
}

/// Every tag of every IFD in chain order. Exposed for fixture comparisons.
pub fn read_ifds(bytes: &[u8]) -> Result<Vec<Vec<(u16, TagValue)>>, String> {
    let get = |at: usize, n: usize| {
        bytes
            .get(at..at + n)
            .ok_or_else(|| format!("TIFF truncated at {at}"))
    };
    let le = match get(0, 2)? {
        b"II" => true,
        b"MM" => false,
        _ => return Err("not a TIFF".into()),
    };
    let uint = |at: usize, n: usize| -> Result<u64, String> {
        let b = get(at, n)?;
        Ok(if le {
            b.iter().rev().fold(0, |acc, &x| (acc << 8) | u64::from(x))
        } else {
            b.iter().fold(0, |acc, &x| (acc << 8) | u64::from(x))
        })
    };
    let big = match uint(2, 2)? {
        42 => false,
        43 => true,
        v => return Err(format!("TIFF version {v}")),
    };
    let word = if big { 8 } else { 4 };
    let mut next = uint(if big { 8 } else { 4 }, word)? as usize;
    let mut ifds = Vec::new();
    while next != 0 {
        if ifds.len() >= 256 {
            return Err("IFD chain too long".into());
        }
        let n = uint(next, if big { 8 } else { 2 })? as usize;
        let mut entry = next + if big { 8 } else { 2 };
        let mut tags = Vec::with_capacity(n);
        for _ in 0..n {
            let tag = uint(entry, 2)? as u16;
            let ty = uint(entry + 2, 2)? as u16;
            let count = uint(entry + 4, word)? as usize;
            let size = match ty {
                1 | 2 | 6 | 7 => 1,
                3 | 8 => 2,
                4 | 9 | 11 | 13 => 4,
                5 | 10 | 12 | 16 | 17 | 18 => 8,
                _ => return Err(format!("tag {tag}: field type {ty}")),
            };
            let len = count.checked_mul(size).ok_or("tag size overflows")?;
            let at = if len <= word {
                entry + 4 + word
            } else {
                uint(entry + 4 + word, word)? as usize
            };
            let value = match ty {
                1 | 3 | 4 | 13 | 16 | 18 => TagValue::Ints(
                    (0..count)
                        .map(|i| uint(at + i * size, size))
                        .collect::<Result<_, _>>()?,
                ),
                2 => {
                    let raw = get(at, len)?;
                    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                    TagValue::Ascii(String::from_utf8_lossy(&raw[..end]).into_owned())
                }
                12 => TagValue::Doubles(
                    (0..count)
                        .map(|i| uint(at + i * 8, 8).map(f64::from_bits))
                        .collect::<Result<_, _>>()?,
                ),
                _ => TagValue::Other(get(at, len)?.to_vec()),
            };
            tags.push((tag, value));
            entry += 4 + 2 * word;
        }
        ifds.push(tags);
        next = uint(entry, word)? as usize;
    }
    Ok(ifds)
}

#[derive(Clone, Debug)]
struct Ifd {
    width: u32,
    height: u32,
    bits: u16,
    format: u16,
    spp: usize,
    compression: u16,
    predictor: u16,
    planar: bool,
    block: (u32, u32),
    tiled: bool,
    offsets: Vec<u64>,
    counts: Vec<u64>,
    alpha: Option<usize>,
    nodata: Option<String>,
}

impl Ifd {
    fn from_tags(tags: &[(u16, TagValue)]) -> Result<Self, String> {
        let ints = |tag| {
            tags.iter()
                .find(|(t, _)| *t == tag)
                .and_then(|(_, v)| match v {
                    TagValue::Ints(v) => Some(v.as_slice()),
                    _ => None,
                })
        };
        let one = |tag, default: Option<u64>| {
            ints(tag)
                .and_then(|v| v.first().copied())
                .or(default)
                .ok_or(format!("missing tag {tag}"))
        };
        let width = one(TAG_WIDTH, None)? as u32;
        let height = one(TAG_HEIGHT, None)? as u32;
        let spp = one(TAG_SPP, Some(1))? as usize;
        let tiled = ints(TAG_TILE_WIDTH).is_some();
        let block = if tiled {
            (
                one(TAG_TILE_WIDTH, None)? as u32,
                one(TAG_TILE_LENGTH, None)? as u32,
            )
        } else {
            (
                width,
                (one(TAG_ROWS_PER_STRIP, Some(u64::from(height)))? as u32).min(height),
            )
        };
        let (offsets, counts) = if tiled {
            (TAG_TILE_OFFSETS, TAG_TILE_COUNTS)
        } else {
            (TAG_STRIP_OFFSETS, TAG_STRIP_COUNTS)
        };
        let extra = ints(TAG_EXTRA_SAMPLES).unwrap_or_default();
        let alpha = extra
            .iter()
            .position(|&e| e == 1 || e == 2)
            .map(|i| spp - extra.len() + i);
        let nodata = tags.iter().find_map(|(t, v)| match (t, v) {
            (&TAG_GDAL_NODATA, TagValue::Ascii(s)) => Some(s.clone()),
            _ => None,
        });
        Ok(Self {
            width,
            height,
            bits: one(TAG_BPS, Some(1))? as u16,
            format: one(TAG_SAMPLE_FORMAT, Some(1))? as u16,
            spp,
            compression: one(TAG_COMPRESSION, Some(1))? as u16,
            predictor: one(TAG_PREDICTOR, Some(1))? as u16,
            planar: one(TAG_PLANAR, Some(1))? == 2 && spp > 1,
            block,
            tiled,
            offsets: ints(offsets).ok_or("missing block offsets")?.to_vec(),
            counts: ints(counts).ok_or("missing block byte counts")?.to_vec(),
            alpha,
            nodata,
        })
    }

    fn grid(&self) -> (u32, u32) {
        (
            self.width.div_ceil(self.block.0),
            self.height.div_ceil(self.block.1),
        )
    }
}

/// Parsed fixture: its data IFDs, full resolution first.
#[derive(Clone, Debug)]
pub struct Cog {
    levels: Vec<Ifd>,
}

/// Parse every IFD of a little-endian TIFF. Every level uses the first IFD's `GDAL_NODATA`,
/// since overview IFDs do not repeat it.
pub fn parse_cog(bytes: &[u8]) -> Result<Cog, String> {
    if !bytes.starts_with(b"II") {
        return Err("the oracle reads little-endian TIFFs only".into());
    }
    let mut levels: Vec<Ifd> = Vec::new();
    for tags in read_ifds(bytes)? {
        let subfile = tags.iter().find_map(|(t, v)| match (t, v) {
            (&TAG_SUBFILE, TagValue::Ints(v)) => v.first().copied(),
            _ => None,
        });
        if subfile.is_some_and(|s| s & 4 != 0) {
            return Err("the oracle does not decode internal mask IFDs".into());
        }
        let mut ifd = Ifd::from_tags(&tags)?;
        if let Some(first) = levels.first() {
            ifd.nodata.clone_from(&first.nodata);
        }
        levels.push(ifd);
    }
    Ok(Cog { levels })
}

impl Cog {
    /// Block `(tx, ty)` of `band` in IFD `level`. `Ok(None)` for a sparse (zero-length) block.
    pub fn block(
        &self,
        level: usize,
        (tx, ty): (u32, u32),
        band: BandIndex,
    ) -> Result<Option<Block>, String> {
        let ifd = self
            .levels
            .get(level)
            .ok_or_else(|| format!("no IFD {level}"))?;
        let band = usize::from(band.0) - 1;
        if band >= ifd.spp {
            return Err(format!("band {} of {}", band + 1, ifd.spp));
        }
        let (across, down) = ifd.grid();
        if tx >= across || ty >= down {
            return Err(format!("block ({tx}, {ty}) outside {across}×{down}"));
        }
        let range = |plane: usize| -> Result<Option<(usize, usize)>, String> {
            let i = plane * (across * down) as usize + (ty * across + tx) as usize;
            let (off, len) = (
                ifd.offsets.get(i).ok_or("short offsets")?,
                ifd.counts.get(i).ok_or("short counts")?,
            );
            Ok((*len != 0).then_some((*off as usize, *len as usize)))
        };
        let Some(data) = range(if ifd.planar { band } else { 0 })? else {
            return Ok(None);
        };
        let alpha = match ifd.alpha {
            Some(a) if ifd.planar => range(a)?.map(AlphaSource::Plane),
            Some(a) => Some(AlphaSource::Chunky(a)),
            None => None,
        };
        let rows = if ifd.tiled {
            ifd.block.1
        } else {
            ifd.block.1.min(ifd.height - ty * ifd.block.1)
        };
        Ok(Some(Block {
            ifd: ifd.clone(),
            data,
            rows,
            band,
            alpha,
        }))
    }
}

#[derive(Clone, Copy, Debug)]
enum AlphaSource {
    Chunky(usize),
    Plane((usize, usize)),
}

/// One block of one band, ready to decode from the file bytes.
#[derive(Clone, Debug)]
pub struct Block {
    ifd: Ifd,
    data: (usize, usize),
    rows: u32,
    band: usize,
    alpha: Option<AlphaSource>,
}

impl Block {
    /// Decompress and reverse the predictor, then read this band's samples.
    pub fn decode_from_slice(&self, bytes: &[u8]) -> Result<Decoded, String> {
        let ifd = &self.ifd;
        let spp = if ifd.planar { 1 } else { ifd.spp };
        let bw = usize::from(ifd.bits / 8);
        if !matches!(ifd.bits, 8 | 16 | 32 | 64) {
            return Err(format!("{}-bit samples", ifd.bits));
        }
        let unpack = |(off, len): (usize, usize)| -> Result<Vec<u8>, String> {
            let raw = bytes.get(off..off + len).ok_or("block outside file")?;
            let mut data = match ifd.compression {
                1 => raw.to_vec(),
                5 => {
                    let mut out = Vec::new();
                    let mut decoder =
                        weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
                    decoder
                        .into_vec(&mut out)
                        .decode(raw)
                        .status
                        .map_err(|e| e.to_string())?;
                    out
                }
                8 | 32946 => {
                    let mut out = Vec::new();
                    flate2::read::ZlibDecoder::new(raw)
                        .read_to_end(&mut out)
                        .map_err(|e| e.to_string())?;
                    out
                }
                c => return Err(format!("compression {c}")),
            };
            let row_bytes = ifd.block.0 as usize * spp * bw;
            let need = row_bytes * self.rows as usize;
            if data.len() < need {
                return Err(format!("block holds {} of {need} bytes", data.len()));
            }
            data.truncate(need);
            match ifd.predictor {
                1 => {}
                2 => data
                    .chunks_exact_mut(row_bytes)
                    .for_each(|row| undo_horizontal(row, spp, bw)),
                3 => data
                    .chunks_exact_mut(row_bytes)
                    .for_each(|row| undo_floating_point(row, spp, bw)),
                p => return Err(format!("predictor {p}")),
            }
            Ok(data)
        };
        let data = unpack(self.data)?;
        let plane_alpha = match self.alpha {
            Some(AlphaSource::Plane(range)) => Some(unpack(range)?),
            _ => None,
        };
        let read = |data: &[u8], i: usize| -> Result<SampleValue, String> {
            let b = &data[i * bw..(i + 1) * bw];
            Ok(match (ifd.format, ifd.bits) {
                (1, 8) => SampleValue::U8(b[0]),
                (2, 8) => SampleValue::I8(b[0] as i8),
                (1, 16) => SampleValue::U16(u16::from_le_bytes(b.try_into().unwrap())),
                (2, 16) => SampleValue::I16(i16::from_le_bytes(b.try_into().unwrap())),
                (1, 32) => SampleValue::U32(u32::from_le_bytes(b.try_into().unwrap())),
                (2, 32) => SampleValue::I32(i32::from_le_bytes(b.try_into().unwrap())),
                (3, 32) => SampleValue::F32(f32::from_le_bytes(b.try_into().unwrap())),
                (1, 64) => SampleValue::U64(u64::from_le_bytes(b.try_into().unwrap())),
                (2, 64) => SampleValue::I64(i64::from_le_bytes(b.try_into().unwrap())),
                (3, 64) => SampleValue::F64(f64::from_le_bytes(b.try_into().unwrap())),
                (f, b) => return Err(format!("SampleFormat {f} with {b} bits")),
            })
        };
        let nodata = Nodata::parse(ifd.nodata.as_deref(), ifd.format);
        let pixels = ifd.block.0 as usize * self.rows as usize;
        let band = if ifd.planar { 0 } else { self.band };
        let mut samples = Vec::with_capacity(pixels);
        for px in 0..pixels {
            let value = read(&data, px * spp + band)?;
            let alpha = match (self.alpha, &plane_alpha) {
                (Some(AlphaSource::Chunky(a)), _) => Some(read(&data, px * spp + a)?),
                (_, Some(plane)) => Some(read(plane, px)?),
                _ => None,
            };
            let finite = !matches!(value, SampleValue::F32(v) if !v.is_finite())
                && !matches!(value, SampleValue::F64(v) if !v.is_finite());
            let valid = finite && !nodata.matches(value) && alpha.is_none_or(|a| a.as_f64() > 0.0);
            samples.push(Sample { value, valid });
        }
        Ok(Decoded {
            width: ifd.block.0,
            height: self.rows,
            samples,
        })
    }
}

/// `GDAL_NODATA` in the sample type's own representation.
enum Nodata {
    None,
    Int(i128),
    Float(f64),
}

impl Nodata {
    fn parse(text: Option<&str>, format: u16) -> Self {
        let Some(text) = text.map(str::trim) else {
            return Self::None;
        };
        let float = text.parse::<f64>().ok();
        if format == 3 {
            return float.map_or(Self::None, Self::Float);
        }
        text.parse::<i128>()
            .ok()
            .or_else(|| {
                float
                    .filter(|f| f.is_finite() && f.fract() == 0.0)
                    .map(|f| f as i128)
            })
            .map_or(Self::None, Self::Int)
    }

    fn matches(&self, value: SampleValue) -> bool {
        match (self, value) {
            (Self::Int(nd), v) => v.as_int() == Some(*nd),
            (Self::Float(nd), SampleValue::F32(v)) => v == *nd as f32,
            (Self::Float(nd), SampleValue::F64(v)) => v == *nd,
            _ => false,
        }
    }
}

/// Decoded samples of one band of one block, row-major at the block's width.
#[derive(Clone, Debug)]
pub struct Decoded {
    width: u32,
    height: u32,
    samples: Vec<Sample>,
}

impl Decoded {
    /// `(width, height)` of the block in pixels.
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn sample(&self, index: usize) -> Option<Sample> {
        self.samples.get(index).copied()
    }
}

/// Reverse TIFF Predictor 2 on one row of little-endian samples.
fn undo_horizontal(row: &mut [u8], stride: usize, bw: usize) {
    macro_rules! acc {
        ($t:ty) => {{
            for i in stride..row.len() / bw {
                let at =
                    |i: usize| <$t>::from_le_bytes(row[i * bw..(i + 1) * bw].try_into().unwrap());
                let v = at(i).wrapping_add(at(i - stride));
                row[i * bw..(i + 1) * bw].copy_from_slice(&v.to_le_bytes());
            }
        }};
    }
    match bw {
        1 => acc!(u8),
        2 => acc!(u16),
        4 => acc!(u32),
        _ => acc!(u64),
    }
}

/// Reverse TIFF Predictor 3: undo byte differences, then gather MSB-first byte planes.
fn undo_floating_point(row: &mut [u8], stride: usize, bw: usize) {
    for j in stride..row.len() {
        row[j] = row[j].wrapping_add(row[j - stride]);
    }
    let planes = row.to_vec();
    let samples = row.len() / bw;
    for i in 0..samples {
        for k in 0..bw {
            row[i * bw + k] = planes[(bw - 1 - k) * samples + i];
        }
    }
}
