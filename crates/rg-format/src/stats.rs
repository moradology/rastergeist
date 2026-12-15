//! Checked, borrowed RGBS level, block and sketch tables.
use crate::wire::*;
pub mod program;
use cogzilla_raster::SampleType;

/// Version of the JPEG pixel decoding path. Update when a codec change can
/// change decoded samples. Lossless records do not depend on this value.
pub fn decoder_fingerprint() -> [u8; 16] {
    // zune-jpeg 0.4.21 dispatches both IDCT and color conversion by CPU.
    // Native indexers and browser workers may select different implementations.
    let opts = zune_jpeg::zune_core::options::DecoderOptions::default();
    let mut id = *b"rgZ0.4.21-v001  ";
    id[14] = if cfg!(target_arch = "wasm32") {
        1
    } else if cfg!(target_arch = "aarch64") {
        2
    } else if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
        3
    } else {
        0
    };
    id[15] = u8::from(opts.use_avx2()) | (u8::from(opts.use_neon()) << 1);
    id
}
const TYPES: [SampleType; 8] = [
    SampleType::Uint8,
    SampleType::Int8,
    SampleType::Uint16,
    SampleType::Int16,
    SampleType::Uint32,
    SampleType::Int32,
    SampleType::Float32,
    SampleType::Float64,
];
const MAX_STATS_BYTES: usize = 256 << 20;

#[derive(Clone, Copy, Debug)]
pub struct Level {
    pub width: u32,
    pub height: u32,
    pub blocks_across: u32,
    pub blocks_down: u32,
    pub first_record: u32,
    pub n_records: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Record<'a> {
    pub min: f64,
    pub max: f64,
    pub valid_count: u32,
    pub total_count: u32,
    pub sentinel_count: u32,
    pub has_valid_nan: bool,
    pub sketch: Option<&'a [u8]>,
}
#[derive(Debug, Clone, Copy)]
pub struct StatsView<'a> {
    pub validator: &'a str,
    pub object_size: u64,
    pub nodata: Option<f64>,
    pub lossy: bool,
    pub fingerprint: &'a [u8],
    pub planes_per_block: u16,
    pub sketch_bits: u8,
    pub sample_type: SampleType,
    programs: &'a [u8],
    levels: &'a [u8],
    records: &'a [u8],
    heap: &'a [u8],
}
impl<'a> StatsView<'a> {
    pub fn parse(b: &'a [u8]) -> Result<Self> {
        require(b.len() >= 96 && b.len() <= MAX_STATS_BYTES, "stats length")?;
        require(&b[..4] == b"RGBS" && u16le(b, 4) == 1, "stats version")?;
        require(
            crc32c(&b[..92]) == u32le(b, 92) && crc32c(&b[96..]) == u32le(b, 36),
            "stats checksum",
        )?;
        let view = Self::layout(b)?;
        require(
            view.planes_per_block != 0 && view.sketch_bits <= 7 && b[32] <= 1 && u64le(b, 8) > 0,
            "stats parameters",
        )?;
        let flags = u16le(b, 6);
        require(
            !view.lossy || !view.fingerprint.is_empty(),
            "lossy stats without fingerprint",
        )?;
        let mut next = 0u64;
        for i in 0..view.n_levels() {
            let l = view.level(i).ok_or(WireError("missing level"))?;
            let grid = u64::from(l.blocks_across) * u64::from(l.blocks_down);
            require(
                l.width > 0
                    && l.height > 0
                    && grid > 0
                    && u64::from(l.first_record) == next
                    && u64::from(l.n_records).is_multiple_of(grid)
                    && u64::from(l.n_records) >= grid
                    && l.n_records.is_multiple_of(u32::from(view.planes_per_block)),
                "invalid level grid",
            )?;
            next = next
                .checked_add(u64::from(l.n_records))
                .ok_or(WireError("record count"))?;
        }
        require(
            next * 40 == view.records.len() as u64,
            "record directory size",
        )?;
        let mut previous_sketch_end = 0u64;
        for b in view.records.chunks_exact(40) {
            let r = view.read_record(b)?;
            if let Some(bytes) = r.sketch {
                let off = u64::from(u32le(b, 32));
                require(off >= previous_sketch_end, "overlapping block sketches")?;
                previous_sketch_end = off + bytes.len() as u64;
                let sketch = rg_core::coarse::CoarseWire::parse(view.sketch_bits, bytes)
                    .ok_or(WireError("invalid block sketch"))?;
                require(
                    sketch.total <= u64::from(r.valid_count),
                    "sketch exceeds valid pixel count",
                )?;
            }

            require(
                r.valid_count
                    .checked_add(r.sentinel_count)
                    .is_some_and(|n| n <= r.total_count)
                    && (view.nodata.is_some() || r.sentinel_count == 0),
                "invalid pixel counts",
            )?;
            require(!r.min.is_nan() && !r.max.is_nan(), "NaN bounds")?;
            let empty = r.min == f64::INFINITY && r.max == f64::NEG_INFINITY;
            require(
                (r.min <= r.max || empty)
                    && (r.valid_count != 0 || (empty && !r.has_valid_nan))
                    && (!empty || r.valid_count == 0 || r.has_valid_nan),
                "invalid pixel hull",
            )?;
            require(r.sketch.is_none() || flags & 2 != 0, "undeclared sketch")?;
        }
        program::validate(&view)?;
        Ok(view)
    }
    fn layout(b: &'a [u8]) -> Result<Self> {
        let validator = std::str::from_utf8(slice(b, 96, u64::from(u16le(b, 16)))?)
            .map_err(|_| WireError("validator UTF-8"))?;
        let levels_off = u64le(b, 56);
        let records_off = u64le(b, 64);
        let heap_off = u64le(b, 72);
        let levels_len = u64::from(u16le(b, 18)) * 32;
        require(
            levels_len != 0
                && levels_off >= align8(96 + validator.len() as u64)?
                && levels_off % 8 == 0
                && levels_off
                    .checked_add(levels_len)
                    .is_some_and(|end| end <= records_off)
                && records_off % 8 == 0
                && heap_off % 8 == 0
                && heap_off >= records_off
                && heap_off.checked_add(u64le(b, 80)) == Some(b.len() as u64),
            "stats offsets",
        )?;
        let sample_type = *TYPES
            .get(usize::from(b[22]).wrapping_sub(1))
            .ok_or(WireError("unknown sample type"))?;
        require(b[33] <= 16, "decoder fingerprint length")?;
        let heap = slice(b, heap_off, u64le(b, 80))?;
        let trailer = if u16le(b, 6) & 8 != 0 {
            let n = u32le(b, 88) as usize;
            require(n >= 8, "joint sketch trailer too small")?;
            n
        } else {
            0
        };
        let split = heap
            .len()
            .checked_sub(trailer)
            .ok_or(WireError("joint sketch extent"))?;
        let (heap, programs) = heap.split_at(split);
        Ok(Self {
            programs,
            validator,
            object_size: u64le(b, 8),
            nodata: (b[32] != 0).then(|| f64::from_bits(u64le(b, 24))),
            lossy: u16le(b, 6) & 1 != 0,
            fingerprint: &b[40..40 + usize::from(b[33])],
            planes_per_block: u16le(b, 20),
            sketch_bits: b[23],
            sample_type,
            levels: slice(b, levels_off, levels_len)?,
            records: slice(b, records_off, heap_off - records_off)?,
            heap,
        })
    }
    pub fn n_levels(&self) -> usize {
        self.levels.len() / 32
    }
    pub fn level(&self, i: usize) -> Option<Level> {
        let b = self.levels.get(i.checked_mul(32)?..)?.get(..32)?;
        Some(Level {
            width: u32le(b, 0),
            height: u32le(b, 4),
            blocks_across: u32le(b, 8),
            blocks_down: u32le(b, 12),
            first_record: u32le(b, 16),
            n_records: u32le(b, 20),
        })
    }
    fn read_record(&self, b: &[u8]) -> Result<Record<'a>> {
        let len = u64::from(u16le(b, 30));
        require((b[28] & 8 != 0) == (len != 0), "sketch length")?;
        let sketch_bytes = slice(self.heap, u64::from(u32le(b, 32)), len)?;
        Ok(Record {
            min: f64::from_bits(u64le(b, 0)),
            max: f64::from_bits(u64le(b, 8)),
            valid_count: u32le(b, 16),
            total_count: u32le(b, 20),
            sentinel_count: u32le(b, 24),
            has_valid_nan: b[28] & 1 != 0,
            sketch: (len > 0).then_some(sketch_bytes),
        })
    }
    pub fn record(&self, ifd: usize, block_idx: u32, plane: u16) -> Option<Record<'a>> {
        if plane >= self.planes_per_block {
            return None;
        }
        let l = self.level(ifd)?;
        let rel = block_idx
            .checked_mul(u32::from(self.planes_per_block))?
            .checked_add(u32::from(plane))?;
        if rel >= l.n_records {
            return None;
        }
        let off = (u64::from(l.first_record) + u64::from(rel)) * 40;
        self.read_record(slice(self.records, off, 40).ok()?).ok()
    }
}
#[derive(Debug, Clone)]
pub struct BlockStatsTable(Vec<u8>);
impl BlockStatsTable {
    pub fn retained_meta_bytes(&self) -> usize {
        self.0.capacity()
    }

    pub fn parse(bytes: Vec<u8>) -> Result<Self> {
        StatsView::parse(&bytes)?;
        Ok(Self(bytes))
    }
    pub fn view(&self) -> StatsView<'_> {
        StatsView::layout(&self.0).expect("validated immutable table")
    }
}

pub struct StatsBuilder<'a> {
    pub validator: &'a str,
    pub object_size: u64,
    pub nodata: Option<f64>,
    pub lossy: bool,
    pub planes_per_block: u16,
    pub sample_type: SampleType,
    pub sketch_bits: u8,
    pub levels: &'a [Level],
    pub records: &'a [Record<'a>],
}
impl StatsBuilder<'_> {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = vec![0; 96];
        put(&mut out, 0, *b"RGBS");
        put(&mut out, 4, 1u16.to_le_bytes());
        put(
            &mut out,
            6,
            ((self.lossy as u16) | ((self.records.iter().any(|r| r.sketch.is_some()) as u16) << 1))
                .to_le_bytes(),
        );
        put(&mut out, 8, self.object_size.to_le_bytes());
        put(
            &mut out,
            16,
            u16::try_from(self.validator.len())
                .map_err(|_| WireError("validator length"))?
                .to_le_bytes(),
        );
        put(
            &mut out,
            18,
            u16::try_from(self.levels.len())
                .map_err(|_| WireError("level count"))?
                .to_le_bytes(),
        );
        put(&mut out, 20, self.planes_per_block.to_le_bytes());
        out[22] = 1 + TYPES
            .iter()
            .position(|&t| t == self.sample_type)
            .ok_or(WireError("unsupported sample type"))? as u8;
        out[23] = self.sketch_bits;
        if let Some(n) = self.nodata {
            out[32] = 1;
            put(&mut out, 24, n.to_le_bytes());
        }
        out[33] = 16;
        put(&mut out, 40, decoder_fingerprint());
        out.extend_from_slice(self.validator.as_bytes());
        pad8(&mut out);
        let pos = (out.len() as u64).to_le_bytes();
        put(&mut out, 56, pos);
        for l in self.levels {
            for v in [
                l.width,
                l.height,
                l.blocks_across,
                l.blocks_down,
                l.first_record,
                l.n_records,
                0,
                0,
            ] {
                out.extend(v.to_le_bytes());
            }
        }
        let pos = (out.len() as u64).to_le_bytes();
        put(&mut out, 64, pos);
        let mut heap = Vec::new();
        for r in self.records {
            out.extend(r.min.to_le_bytes());
            out.extend(r.max.to_le_bytes());
            for v in [r.valid_count, r.total_count, r.sentinel_count] {
                out.extend(v.to_le_bytes());
            }
            out.push(
                (r.has_valid_nan as u8)
                    | (((r.max == f64::INFINITY) as u8) << 1)
                    | (((r.min == f64::NEG_INFINITY) as u8) << 2)
                    | ((r.sketch.is_some() as u8) << 3),
            );
            out.push(0);
            let s = r.sketch.unwrap_or_default();
            out.extend(
                u16::try_from(s.len())
                    .map_err(|_| WireError("sketch length"))?
                    .to_le_bytes(),
            );
            out.extend(
                u32::try_from(heap.len())
                    .map_err(|_| WireError("sketch heap length"))?
                    .to_le_bytes(),
            );
            out.extend([0; 4]);
            heap.extend_from_slice(s);
        }
        let pos = (out.len() as u64).to_le_bytes();
        put(&mut out, 72, pos);
        put(&mut out, 80, (heap.len() as u64).to_le_bytes());
        out.extend(heap);
        let crc = crc32c(&out[96..]);
        put(&mut out, 36, crc.to_le_bytes());
        let crc = crc32c(&out[..92]);
        put(&mut out, 92, crc.to_le_bytes());
        StatsView::parse(&out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_tables_and_counts() {
        let r = Record {
            min: -2.,
            max: 1.,
            valid_count: 7,
            total_count: 8,
            sentinel_count: 1,
            has_valid_nan: true,
            sketch: Some(&[5, 0]),
        };
        let l = Level {
            width: 8,
            height: 1,
            blocks_across: 1,
            blocks_down: 1,
            first_record: 0,
            n_records: 1,
        };
        let bytes = StatsBuilder {
            validator: "\"a\"",
            object_size: 128,
            nodata: Some(-9999.),
            lossy: true,
            planes_per_block: 1,
            sample_type: SampleType::Float32,
            sketch_bits: 5,
            levels: &[l],
            records: &[r],
        }
        .encode()
        .unwrap();
        let table = BlockStatsTable::parse(bytes.clone()).unwrap();
        let v = table.view();
        assert_eq!(v.validator, "\"a\"");
        assert_eq!(v.fingerprint, decoder_fingerprint());
        assert_eq!(v.nodata, Some(-9999.));
        assert!(v.lossy);
        let got = v.record(0, 0, 0).unwrap();
        assert_eq!(got.sentinel_count, 1);
        assert_eq!(got.sketch, Some(&[5, 0][..]));
        assert!(got.has_valid_nan);
        assert!(v.record(0, u32::MAX, 1).is_none());
        assert!(v.record(usize::MAX, 0, 0).is_none());
        for n in 0..bytes.len() {
            assert!(StatsView::parse(&bytes[..n]).is_err());
        }
        for i in [0, 4, 36, 64, 92, bytes.len() - 1] {
            let mut b = bytes.clone();
            b[i] ^= 1;
            assert!(StatsView::parse(&b).is_err());
        }
        // A well-checksummed body can still contain malformed varints/counters.
        let heap = u64le(&bytes, 72) as usize;
        for head in [0x80, 8] {
            let mut b = bytes.clone();
            b[heap] = head;
            let crc = crc32c(&b[96..]);
            put(&mut b, 36, crc.to_le_bytes());
            let crc = crc32c(&b[..92]);
            put(&mut b, 92, crc.to_le_bytes());
            assert!(StatsView::parse(&b).is_err());
        }
        let mut b = bytes;
        let off = u64le(&b, 64) as usize;
        put(&mut b, off + 16, 9u32.to_le_bytes());
        let body = crc32c(&b[96..]);
        put(&mut b, 36, body.to_le_bytes());
        let header = crc32c(&b[..92]);
        put(&mut b, 92, header.to_le_bytes());
        assert!(StatsView::parse(&b).is_err());
    }
}
