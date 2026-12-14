//! Compare the cold source-metadata critical path with the same raster inputs,
//! H1 scheduler, planner, decoder and first complete tile. The pack's transfer
//! is counted separately: its explicit catalog read may overlap STAC search.
use super::*;
use rg_exec::{IndexOrigin, InstallStatus};
use rg_format::pack::{HeaderPackView, PackEntry, encode_pack};
use std::sync::Arc;

struct Stack {
    files: BTreeMap<SourceId, Arc<[u8]>>,
    indices: BTreeMap<SourceId, CogIndex>,
    pack: Vec<u8>,
    scenes: Vec<rg_exec::MosaicScene>,
    camera: Camera3857,
}

impl Stack {
    fn new() -> Self {
        let bounds = [0., 0., 5120., 5120.];
        let camera = Camera3857 {
            bounds,
            width: 128,
            height: 128,
        };
        // Two 10 m tiled U16 sensor bands, each with its own pyramid and
        // compressed byte ranges. Reuse the two byte arrays across 64 dates;
        // every asset still has a distinct URL, validator, parser and GETs.
        let bands: [Arc<[u8]>; 2] = std::array::from_fn(|band| {
            let spec = GeoTiffSpec {
                width: 512,
                height: 512,
                sample: GeoTiffSample::U16,
                bands: 1,
                layout: GeoTiffLayout::Chunky,
                photometric: GeoTiffPhotometric::MinIsBlack,
                extra_samples: &[],
                sample_format_tag: true,
                nodata: Some("65535"),
                bbox: bounds,
                epsg: 3857,
            };
            let options = GeoTiffWriteOptions {
                compression: Compression::Deflate,
                tile_size: Some(64),
                overviews: true,
                ..Default::default()
            };
            Arc::from(
                write_geotiff_with_options(&spec, options, |bytes| {
                    for y in 0..512 {
                        for x in 0..512 {
                            bytes.extend(fixture_value(band, x, y, false).to_le_bytes());
                        }
                    }
                })
                .as_ref(),
            )
        });
        let mut files = BTreeMap::new();
        let mut indices = BTreeMap::new();
        let mut entries = Vec::new();
        let mut scenes = Vec::new();
        for scene in 0..64 {
            let mut inputs = Vec::new();
            for (band, bytes) in bands.iter().enumerate() {
                let source = SourceId(1 + 2 * scene + band as u32);
                let key = ["red", "nir"][band];
                let (index, chunks) = rg_index::snapshot(&mut bytes.as_ref()).unwrap();
                let mut entry = PackEntry::tiff(
                    format!("https://fixture.invalid/{scene}/{key}.tif"),
                    bytes.len() as u64,
                    chunks,
                );
                entry.validator = format!("\"scene-{}\"", source.0);
                entry.validator_kind = 1;
                entry.item_id = source.0.to_string();
                entry.asset_key = key.to_owned();
                entries.push(entry);
                files.insert(source, Arc::clone(bytes));
                indices.insert(source, index);
                inputs.push(InputBinding::auto(source, 0));
            }
            scenes.push(rg_exec::MosaicScene {
                inputs,
                bounds: Some(bounds),
            });
        }
        let pack = encode_pack(&entries, 256, true).unwrap();
        Stack {
            files,
            indices,
            pack,
            scenes,
            camera,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Live,
    Pack,
    Perfect,
}

struct Observation {
    metadata_requests: u64,
    metadata_bytes: u64,
    first_data_ms: Option<f64>,
    first_tile_ms: f64,
    first_tile: Vec<u8>,
}

fn run(stack: &Stack, rtt: f64, mode: Mode) -> Observation {
    let mut engine = Engine::new(config());
    let mut link = Http11Link::from_files(stack.files.clone(), rtt);
    match mode {
        Mode::Pack => {
            let view = HeaderPackView::parse(&stack.pack).unwrap();
            for page in view.pages() {
                for entry in page.entries() {
                    let e = entry.unwrap();
                    let payload = e.payload().unwrap();
                    let snapshot = e.sections(&payload).unwrap().snapshot.unwrap();
                    assert_eq!(
                        engine.install_snapshot(
                            SourceId(e.item_id.parse().unwrap()),
                            snapshot.chunks().map(|(off, b)| (off, b.to_vec())),
                            Some(e.validator.to_owned()),
                            e.object_size,
                            IndexOrigin::Pack {
                                pack_rev: view.pack_rev()
                            }
                        ),
                        InstallStatus::Installed
                    );
                }
            }
        }
        Mode::Perfect => {
            for (&id, index) in &stack.indices {
                engine.register_source_index(id, index.clone());
            }
        }
        Mode::Live => {}
    }
    let program = Program::compile(&Expr::norm_diff(Expr::band(1), Expr::band(0))).unwrap();
    engine.submit_native_mosaic(
        stack.scenes.clone(),
        stack.camera,
        program,
        Default::default(),
    );
    let mut first_data = None;
    let mut heights = BTreeMap::new();
    let mut paint = BTreeMap::<u32, Vec<u8>>::new();
    let mut metadata_requests = 0;
    let mut metadata_bytes = 0;
    loop {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                if heights.is_empty() {
                    metadata_requests += 1;
                    metadata_bytes += (stack.files[&source].len() as u64 - offset).min(len);
                } else {
                    first_data.get_or_insert(link.now_ms);
                }
                link.enqueue(id, source, offset, len);
            }
            Action::PlannedGeometry(meshes) => {
                for (_, m) in meshes {
                    heights.insert(m.tile.tile_id, m.tile.valid_rect.height());
                }
            }
            Action::NativeStrip {
                token,
                tile_id,
                row_start,
                row_count,
                data,
                ..
            } => {
                paint.entry(tile_id).or_default().extend_from_slice(&data);
                engine.release(token);
                if row_start + row_count == heights[&tile_id] {
                    return Observation {
                        metadata_requests,
                        metadata_bytes,
                        first_data_ms: first_data,
                        first_tile_ms: link.now_ms,
                        first_tile: paint.remove(&tile_id).unwrap(),
                    };
                }
            }
            Action::Idle => assert!(
                link.step_one(&mut engine).unwrap(),
                "no link activity before first tile"
            ),
            Action::Cancel { id } => link.cancel(id),
            Action::Yield => {}
            other => panic!("unexpected mosaic action before first tile {other:?}"),
        }
    }
}

pub fn benchmark() {
    let stack = Stack::new();
    // The shipped JS client reads a 16 KiB prefix and, if necessary, the
    // entire intersecting page. Charge the overlapping bytes in both GETs.
    let (pack_requests, wire) = if stack.pack.len() <= 16384 {
        (1, stack.pack.len())
    } else {
        (2, 16384 + stack.pack.len() - 192)
    };
    println!(
        "64 scenes x 2 assets, H1 x6. Pack {} B; acquisition {} requests, {} B.",
        stack.pack.len(),
        pack_requests,
        wire
    );
    println!(
        "RTT ms | variant | object metadata GETs | object header bytes | first data GET ms | first painted tile ms"
    );
    for rtt in [50., 100., 200.] {
        let live = run(&stack, rtt, Mode::Live);
        let packed = run(&stack, rtt, Mode::Pack);
        let perfect = run(&stack, rtt, Mode::Perfect);
        for (mode, obs) in [
            (Mode::Live, &live),
            (Mode::Pack, &packed),
            (Mode::Perfect, &perfect),
        ] {
            // Live probes can supply the first tile without a separate data GET.
            let first_get = obs
                .first_data_ms
                .map_or_else(|| "none".into(), |ms| format!("{ms:.2}"));
            println!(
                "{rtt:.0} | {mode:?} | {} | {} | {first_get} | {:.2}",
                obs.metadata_requests, obs.metadata_bytes, obs.first_tile_ms
            );
        }
        // With progressive top-first scene admission, Live paints its first tile
        // as soon as the top-priority suffix's headers arrive instead of waiting
        // for all 128 headers, while Pack still eliminates all live metadata GETs.
        assert!(live.metadata_requests > 0);
        assert!(live.metadata_bytes > 0);
        assert!(packed.first_tile_ms < live.first_tile_ms);
        assert_eq!((packed.metadata_requests, packed.metadata_bytes), (0, 0));
        assert!((packed.first_data_ms.unwrap() - perfect.first_data_ms.unwrap()).abs() <= rtt);
        assert_eq!(packed.first_tile, perfect.first_tile);
        assert_eq!(live.first_tile, perfect.first_tile);
    }
}

#[cfg(test)]
#[test]
fn recorded_pack_collapses_metadata_waves() {
    benchmark();
}
