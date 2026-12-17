//! Native generation of derived TIFF metadata. Uses the renderer's parser,
//! streaming decoder, numeric load and nodata predicate.
#[cfg(target_family = "wasm")]
compile_error!("rg-index is an offline native tool. Build rg-wasm for the browser runtime.");

use rg_format::{Compression, PlanarConfig};
use rg_format::{CogIndex, SparseParseResult};
use rg_core::SampleType;
use rg_format::stats::{Level, Record, StatsBuilder};
use rg_format::{BlockSpec, SparseCogParser, StreamBlockDecoder};
use rg_kernel::{CoarseSketch, RawBlockSummary, decode_sample_f64};

pub type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;
mod joint;
pub use joint::index_program;
pub type Chunks = Vec<(u64, Vec<u8>)>;

/// Read object-relative half-open ranges. The initial probe may extend past EOF.
pub trait RangeRead {
    fn read(&mut self, start: u64, end: u64) -> Result<Vec<u8>>;
}
impl RangeRead for &[u8] {
    fn read(&mut self, start: u64, end: u64) -> Result<Vec<u8>> {
        Ok(self
            .get(usize::try_from(start)?..usize::try_from(end.min(self.len() as u64))?)
            .filter(|v| !v.is_empty())
            .ok_or("range past EOF")?
            .to_vec())
    }
}
fn replay(chunks: &Chunks) -> Result<Option<CogIndex>> {
    let mut parser = SparseCogParser::new();
    for (offset, b) in chunks {
        if !b.is_empty() {
            parser.push_chunk(*offset, b.clone());
        }
    }
    match parser.poll_parse(16384)? {
        SparseParseResult::Complete(index) => Ok(Some(*index)),
        SparseParseResult::NeedsRanges(_) => Ok(None),
    }
}
pub fn snapshot(source: &mut impl RangeRead) -> Result<(CogIndex, Chunks)> {
    let mut p = SparseCogParser::new();
    let mut chunks = Vec::new();
    let mut total = 0usize;
    let index = loop {
        match p.poll_parse(16384)? {
            SparseParseResult::Complete(i) => break i,
            SparseParseResult::NeedsRanges(ranges) => {
                if ranges.is_empty() {
                    return Err("incomplete TIFF without missing ranges".into());
                }
                for (start, end) in ranges {
                    if end <= start || end - start > 192 << 20 || chunks.len() >= 4096 {
                        return Err("TIFF metadata limit".into());
                    }
                    let b = source.read(start, end)?;
                    if b.is_empty()
                        || chunks
                            .iter()
                            .any(|(off, data): &(u64, Vec<u8>)| *off == start && data == &b)
                    {
                        return Err("unsatisfiable TIFF metadata range".into());
                    }
                    total = total
                        .checked_add(b.len())
                        .filter(|n| *n <= 192 << 20)
                        .ok_or("snapshot limit")?;
                    p.push_chunk(start, b.clone());
                    chunks.push((start, b));
                }
            }
        }
    };
    drop(p);
    // At fixed offsets, parse completion is monotonic with retained prefix
    // length. Binary-search the same 512-byte cut points as repeated truncation.
    for i in 0..chunks.len() {
        let old = std::mem::take(&mut chunks[i].1);
        let full = old.len().div_ceil(512);
        let mut lo = 0;
        let mut hi = full;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            chunks[i].1 = old[..(mid * 512).min(old.len())].to_vec();
            if matches!(replay(&chunks), Ok(Some(_))) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        chunks[i].1 = old[..(lo * 512).min(old.len())].to_vec();
    }
    chunks.retain(|(_, b)| !b.is_empty());
    chunks.sort_by_key(|(o, _)| *o);
    let replayed = replay(&chunks)?.ok_or("minimized snapshot incomplete")?;
    // CogIndex and its nested types do not implement PartialEq. Both indices
    // come from the identical parser and bytes; compare every Debug field too.
    if format!("{index:?}") != format!("{replayed:?}") {
        return Err("snapshot replay changed the TIFF index".into());
    }
    Ok((*index, chunks))
}

fn decode_block(
    source: &mut impl RangeRead,
    size: u64,
    ifd: &rg_format::TiffIfdMeta,
    idx: u32,
    nodata: Option<f64>,
    start: u64,
    len: u32,
) -> Result<rg_format::DecodedBlock> {
    let end = start
        .checked_add(u64::from(len))
        .ok_or("tile extent overflow")?;
    if end > size {
        return Err("tile outside object".into());
    }
    let compressed = source.read(start, end)?;
    if compressed.len() != len as usize {
        return Err("truncated tile".into());
    }
    let spec = BlockSpec::from_ifd(ifd, idx, nodata);
    let mut d = StreamBlockDecoder::with_buffer_and_jpeg_tables(
        spec,
        Vec::new(),
        ifd.jpeg_tables.as_deref(),
    )?;
    d.push_bytes(&compressed)?;
    Ok(d.finish()?)
}

struct Accumulator {
    summary: RawBlockSummary,
    sketch: CoarseSketch,
}
impl Accumulator {
    fn new(p: u8) -> Result<Self> {
        Ok(Self {
            summary: RawBlockSummary::default(),
            sketch: CoarseSketch::new(p).ok_or("sketch precision must be 0..7")?,
        })
    }
    fn add(&mut self, v: f64, st: SampleType, nodata: Option<f64>) {
        if self.summary.record(st, nodata, v) {
            self.sketch.add(v as f32);
        }
    }
}
struct OwnedRecord {
    min: f64,
    max: f64,
    valid: u32,
    total: u32,
    sentinels: u32,
    nan: bool,
    sketch: Vec<u8>,
}
pub fn index_stats(
    source: &mut impl RangeRead,
    cog: &CogIndex,
    object_size: u64,
    validator: &str,
    p: u8,
) -> Result<Vec<u8>> {
    let first = cog.ifds.first().ok_or("no image levels")?;
    let planes = |ifd: &rg_format::TiffIfdMeta| {
        if ifd.planar_config == PlanarConfig::Planar {
            1
        } else {
            ifd.samples_per_pixel
        }
    };
    let spp = planes(first);
    let nodata = cog.nodata_f64.or(cog.nodata.map(f64::from));
    let mut levels = Vec::new();
    let mut records = Vec::new();
    for ifd in cog.ifds.iter() {
        if ifd.sample_type != first.sample_type || planes(ifd) != spp || spp == 0 {
            return Err("incompatible levels in RGBS v1".into());
        }
        if !matches!(
            ifd.sample_type,
            SampleType::Uint8
                | SampleType::Int8
                | SampleType::Uint16
                | SampleType::Int16
                | SampleType::Uint32
                | SampleType::Int32
                | SampleType::Float32
                | SampleType::Float64
        ) {
            return Err("unsupported sample type".into());
        }
        let first_record = u32::try_from(records.len())?;
        let spatial = ifd
            .tiles_across
            .checked_mul(ifd.tiles_down)
            .filter(|n| *n > 0)
            .ok_or("invalid tile grid")?;
        for (i, (&start, &len)) in ifd
            .tile_offsets
            .iter()
            .zip(ifd.tile_byte_counts.iter())
            .enumerate()
        {
            let idx = u32::try_from(i)?;
            let tile = idx % spatial;
            let x = (tile % ifd.tiles_across)
                .checked_mul(ifd.tile_width)
                .ok_or("tile x overflow")?;
            let y = (tile / ifd.tiles_across)
                .checked_mul(ifd.tile_height)
                .ok_or("tile y overflow")?;
            let spec = BlockSpec::from_ifd(ifd, idx, nodata);
            let w = ifd
                .width
                .checked_sub(x)
                .ok_or("tile x outside image")?
                .min(spec.width);
            let h = ifd
                .height
                .checked_sub(y)
                .ok_or("tile y outside image")?
                .min(spec.height);
            let total = w.checked_mul(h).ok_or("tile pixel count overflow")?;
            let mut acc = (0..spp)
                .map(|_| Accumulator::new(p))
                .collect::<Result<Vec<_>>>()?;
            if len > 0 {
                let block = decode_block(source, object_size, ifd, idx, nodata, start, len)?;
                let bps = spec.bytes_per_sample();
                for row in 0..h {
                    for pixel in block
                        .row_bytes(row)
                        .chunks_exact(bps * usize::from(spp))
                        .take(w as usize)
                    {
                        for (a, sample) in acc.iter_mut().zip(pixel.chunks_exact(bps)) {
                            a.add(
                                decode_sample_f64(sample, spec.sample_type, spec.byte_order)?,
                                spec.sample_type,
                                nodata,
                            );
                        }
                    }
                }
            }
            for a in acc {
                records.push(OwnedRecord {
                    min: a.summary.min,
                    max: a.summary.max,
                    valid: a.summary.valid_count,
                    total,
                    sentinels: a.summary.sentinel_count,
                    nan: a.summary.has_valid_nan,
                    sketch: a.sketch.encode(),
                });
            }
        }
        levels.push(Level {
            width: ifd.width,
            height: ifd.height,
            blocks_across: ifd.tiles_across,
            blocks_down: ifd.tiles_down,
            first_record,
            n_records: u32::try_from(records.len())? - first_record,
        });
    }
    let views = records
        .iter()
        .map(|r| Record {
            min: r.min,
            max: r.max,
            valid_count: r.valid,
            total_count: r.total,
            sentinel_count: r.sentinels,
            has_valid_nan: r.nan,
            sketch: Some(&r.sketch),
        })
        .collect::<Vec<_>>();
    Ok(StatsBuilder {
        validator,
        object_size,
        nodata,
        lossy: cog.ifds.iter().any(|i| i.compression == Compression::Jpeg),
        planes_per_block: spp,
        sample_type: first.sample_type,
        sketch_bits: p,
        levels: &levels,
        records: &views,
    }
    .encode()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_format::{
        pack::{HeaderPackView, PackEntry, encode_pack},
        stats::StatsView,
    };
    #[test]
    fn replay_all_available_fixture_cogs() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut count = 0;
        for dir in [
            root.join("js/demo/fixtures"),
            root.join("../cogzilla/benches/fixtures"),
        ] {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            for entry in entries {
                let path = entry.unwrap().path();
                if path.extension().is_none_or(|ext| ext != "tif") {
                    continue;
                }
                let bytes = std::fs::read(&path).unwrap();
                let mut src = &bytes[..];
                let (index, chunks) =
                    snapshot(&mut src).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                let packed = encode_pack(
                    &[PackEntry::tiff(
                        path.display().to_string(),
                        bytes.len() as u64,
                        chunks,
                    )],
                    256,
                    false,
                )
                .unwrap();
                let pack = HeaderPackView::parse(&packed).unwrap();
                let page = pack.pages().next().unwrap();
                let entry = page.entries().next().unwrap().unwrap();
                let payload = entry.payload().unwrap();
                let mut offline = SparseCogParser::new();
                for (pos, b) in entry.sections(&payload).unwrap().snapshot.unwrap().chunks() {
                    offline.push_chunk(pos, b.to_vec());
                }
                let SparseParseResult::Complete(replayed) = offline.poll_parse(16 << 10).unwrap()
                else {
                    panic!("unexpected metadata fetch: {}", path.display())
                };
                assert_eq!(format!("{index:?}"), format!("{replayed:?}"));
                count += 1;
            }
        }
        assert!(count >= 3);
    }
    #[test]
    fn exact_in_image_plane_stats_exclude_padding_and_retain_valid_nan() {
        let mut pixels = Vec::new();
        for y in 0..7 {
            for x in 0..11 {
                let first = if x == 0 {
                    -9999.
                } else if x == 1 {
                    f32::NAN
                } else {
                    (x + y) as f32
                };
                pixels.extend(first.to_le_bytes());
                pixels.extend(2f32.to_le_bytes());
            }
        }
        let bytes = rg_testkit::GeoTiffBuilder::new(11, 7)
            .bands(2)
            .bps(32)
            .sample_format(3)
            .nodata("-9999")
            .geo_4326(0.0, 7.0, 1.0)
            .pixels_bytes(pixels)
            .build();
        let mut input = &bytes[..];
        let (cog, _) = snapshot(&mut input).unwrap();
        let stats = index_stats(&mut input, &cog, bytes.len() as u64, "\"x\"", 5).unwrap();
        let view = StatsView::parse(&stats).unwrap();
        let r = view.record(0, 0, 0).unwrap();
        assert_eq!(
            (r.valid_count, r.total_count, r.sentinel_count),
            (70, 77, 7)
        );
        assert!(r.has_valid_nan);
        assert_eq!((r.min, r.max), (2., 16.));
        let r = if view.planes_per_block == 1 {
            view.record(0, 1, 0)
        } else {
            view.record(0, 0, 1)
        }
        .unwrap();
        assert_eq!(
            (r.valid_count, r.total_count, r.sentinel_count),
            (77, 77, 0)
        );
        assert_eq!((r.min, r.max), (2., 2.));
    }
}
