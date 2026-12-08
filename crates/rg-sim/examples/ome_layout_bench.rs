//! Run with cargo run --locked -p rg-sim --example ome_layout_bench.
//! One RTT per dependent request batch. Head/suffix and paired table windows
//! may travel concurrently. Counts end before fetching the first pixel payload.
#[path = "ome_layout/fixture.rs"]
mod fixture;
use fixture::{Fixture, Layout, PLANES, SHAPES, pixel};
use rg_core::{BlockLoc, ObjectFetchMode, ObjectId, SampleType};
use rg_format::{
    BlockSpec, Locator, StreamBlockDecoder, TiffByteOrder, TiffCompression, TiffPlanarConfig,
    TiffPredictor,
    tiff::{DirectoryWalker, NeedRange, OmeLocator, WalkError},
};
const OBJECT: ObjectId = ObjectId(17);
struct Traffic<'a> {
    file: &'a Fixture,
    rounds: usize,
    bytes: u64,
    painting: bool,
}
impl Traffic<'_> {
    fn response(&mut self, r: NeedRange) -> Vec<u8> {
        assert!(r.len > 0);
        let end = r.offset + r.len;
        if self.painting {
            assert!(
                self.file
                    .forbidden
                    .iter()
                    .all(|f| end <= f.start || r.offset >= f.end),
                "read XML or a full-resolution table before preview"
            )
        }
        self.bytes += r.len;
        self.file.bytes[r.offset as usize..end as usize].to_vec()
    }
    fn block(&mut self, loc: &mut OmeLocator, level: u16, chunk: u64) -> (usize, usize) {
        loop {
            match loc.try_locate(level, chunk).unwrap() {
                BlockLoc::Pending { table, entry } => {
                    let ranges = loc.pending_ranges(table, entry, 4096).unwrap();
                    assert!(!ranges.is_empty());
                    self.rounds += 1;
                    for r in ranges {
                        loc.push(r.offset, self.response(r)).unwrap()
                    }
                }
                BlockLoc::Fetch {
                    object: OBJECT,
                    mode: ObjectFetchMode::Range { offset, len },
                } => return (offset as usize, len as usize),
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    fn verify(&self, range: (usize, usize), p: usize, l: usize, tile: usize) {
        let (off, n) = range;
        let spec = BlockSpec {
            width: 16,
            height: 16,
            depth: 1,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 1,
            planar_config: TiffPlanarConfig::Chunky,
            compression: TiffCompression::None,
            predictor: TiffPredictor::None,
            byte_order: if self.file.little {
                TiffByteOrder::Little
            } else {
                TiffByteOrder::Big
            },
            photometric: 1,
            nodata: None,
        };
        let mut d = StreamBlockDecoder::new(spec).unwrap();
        d.push_bytes(&self.file.bytes[off..off + n]).unwrap();
        assert_eq!(d.finish().unwrap(), 16);
        for y in 0..16 {
            let row: [u8; 16] = std::array::from_fn(|x| pixel(p, l, tile, y * 16 + x));
            assert_eq!(d.row_bytes(y as u32), row)
        }
    }
}
fn poll<T>(
    r: &mut DirectoryWalker,
    t: &mut Traffic,
    op: impl Fn(&DirectoryWalker) -> Result<T, WalkError>,
) -> T {
    loop {
        match op(r) {
            Ok(v) => return v,
            Err(WalkError::NeedRange(n)) => {
                t.rounds += 1;
                r.push(n.offset, t.response(n)).unwrap()
            }
            Err(e) => panic!("{e}"),
        }
    }
}
fn measure(f: &Fixture, probe: u64, tail: bool) -> (usize, u64, usize) {
    let mut r = DirectoryWalker::new(f.bytes.len() as u64, probe);
    let mut t = Traffic {
        file: f,
        rounds: 1,
        bytes: 0,
        painting: true,
    };
    for n in [
        Some(NeedRange {
            offset: 0,
            len: probe,
        }),
        tail.then(|| r.tail_probe()),
    ]
    .into_iter()
    .flatten()
    {
        r.push(n.offset, t.response(n)).unwrap()
    }
    let mut preview = poll(&mut r, &mut t, |r| r.preview(OBJECT));
    let block = t.block(&mut preview, 1, 0);
    let (rtts, bytes) = (t.rounds, t.bytes);
    t.painting = false;
    t.verify(block, 0, 2, 0);
    let mut loc = poll(&mut r, &mut t, |r| r.ome_locator(OBJECT));
    let mut checked = 0;
    for (l, (w, h)) in SHAPES.into_iter().enumerate() {
        assert_eq!(loc.meta().levels[l].shape, [1, 4, 2, h as u32, w as u32]);
        let tiles = w.div_ceil(16) * h.div_ceil(16);
        for c in 0..4 {
            for z in 0..2 {
                let p = z * 4 + c;
                let base = (c * 2 + z) * tiles;
                for tile in [0, tiles / 2, tiles - 1]
                    .into_iter()
                    .collect::<std::collections::BTreeSet<_>>()
                {
                    let range = t.block(&mut loc, l as u16, (base + tile) as u64);
                    t.verify(range, p, l, tile);
                    checked += 1;
                }
                if tiles > 3 {
                    while let BlockLoc::Pending { table, entry } =
                        loc.locate(l as u16, (base + 1) as u64)
                    {
                        for n in loc.pending_ranges(table, entry, 4096).unwrap() {
                            loc.push(n.offset, t.response(n)).unwrap()
                        }
                    }
                    assert_eq!(loc.locate(l as u16, (base + 1) as u64), BlockLoc::Absent)
                }
            }
        }
    }
    let loc = Locator::OmeTiff(loc);
    assert_eq!(loc.locate(0, u64::MAX), BlockLoc::Absent);
    assert_eq!(checked, PLANES * 8);
    (rtts, bytes, checked)
}
fn main() {
    println!(
        "layout     format     probe_KiB tail RTTs meta_bytes full_tables_skipped tiles_verified"
    );
    for (layout, big, little) in [
        (Layout::Packed, true, true),
        (Layout::Legacy, false, false),
        (Layout::Scattered, true, false),
    ] {
        let f = Fixture::new(layout, big, little);
        for probe in [16384, 65536] {
            for tail in [false, true] {
                if tail && layout != Layout::Scattered {
                    continue;
                }
                let (rounds, bytes, tiles) = measure(&f, probe, tail);
                let name = format!(
                    "{}-{}",
                    if f.big { "Big" } else { "Classic" },
                    if little { "LE" } else { "BE" }
                );
                let label = format!("{layout:?}");
                println!(
                    "{label:10} {name:10} {:>5} {tail:5} {rounds:4} {bytes:10} yes {tiles:16}",
                    probe / 1024
                );
            }
        }
    }
}
#[test]
fn corpus() {
    main();
    measure(&Fixture::new(Layout::Legacy, false, true), 16384, false);
}

#[test]
fn explicit_sparse_mapping_overrides_physical_order() {
    let mut f = Fixture::new(Layout::Packed, true, true);
    let xml_range = f.forbidden[0].clone();
    let field = &mut f.bytes[xml_range.start as usize..xml_range.end as usize];
    let xml=b"<OME><Image><Pixels DimensionOrder='XYZCT' SizeX='8192' SizeY='4096' SizeT='1' SizeC='4' SizeZ='2'><TiffData IFD='5' FirstC='3' FirstZ='0' PlaneCount='2'/></Pixels></Image></OME>";
    field.fill(0);
    field[..xml.len()].copy_from_slice(xml);
    let mut r = DirectoryWalker::new(f.bytes.len() as u64, 16384);
    let mut t = Traffic {
        file: &f,
        rounds: 0,
        bytes: 0,
        painting: false,
    };
    let mut loc = poll(&mut r, &mut t, |r| r.ome_locator(OBJECT));
    assert_eq!(loc.locate(2, 0), BlockLoc::Absent);
    for z in 0..2 {
        let range = t.block(&mut loc, 2, (6 + z) * 2);
        t.verify(range, 5 + z as usize, 2, 0);
    }
}
