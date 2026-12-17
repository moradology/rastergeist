//! End-to-end byte-range oracle: the same input planes, as a TIFF and as
//! independently constructed v3 shard objects, run through the real scheduler.
use super::*;
use rg_core::{PixelFormat, Rect};
use rg_exec::{Config, OutputSpec};
use rg_expr::{Expr, Program};
use rg_format::{StreamBlockDecoder, ZarrIndex, crc32c};
use rg_kernel::ResampleMode;
use rg_plan::InputBinding;
use rg_testkit::GeoTiffBuilder;
use serde_json::{Value, json};
use std::io::Write;

const ID: SourceId = SourceId(8);
const FILL: u16 = 17;

struct Store {
    objects: BTreeMap<String, Vec<u8>>,
    ranges: BTreeMap<String, std::ops::Range<u64>>,
    meta: Value,
    tiff: Vec<u8>,
}
fn sample(x: usize, y: usize, band: usize) -> u16 {
    if x >= 8 || (x >= 4 && x < 6 && y >= 2) {
        FILL
    } else {
        (103 + x * 31 + y * 3 + band * (x + y + 2)) as u16
    }
}
fn checked(bytes: &mut Vec<u8>) {
    bytes.extend(crc32c(bytes).to_le_bytes());
}

impl Store {
    fn new(planar: bool, start: bool, compress: &str) -> Self {
        let dims = |x, y| if planar { vec![2, y, x] } else { vec![y, x, 2] };
        let mut codecs = vec![json!({"name":"bytes","configuration":{"endian":"big"}})];
        if compress != "bytes" {
            codecs.push(json!({"name":compress,"configuration":{"level":1}}));
        }
        codecs.push(json!({"name":"crc32c"}));
        let meta = json!({
            "zarr_format":3, "node_type":"array","shape":dims(12,4),"data_type":"uint16",
            "dimension_names": if planar {["band","y","x"]} else {["y","x","band"]},
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":dims(4,4)}},
            "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
            "fill_value":FILL,"attributes":{"proj:epsg":4326,"proj:transform":[1,0,0,0,-1,4]},
            "codecs":[{"name":"sharding_indexed","configuration":{
                "chunk_shape":dims(2,2),"codecs":codecs,"index_location":if start {"start"} else {"end"},
                "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}]
            }}]
        });
        let mut objects =
            BTreeMap::from([("zarr.json".into(), serde_json::to_vec(&meta).unwrap())]);
        let mut ranges = BTreeMap::new();
        for shard in 0..2 {
            let mut data = Vec::new();
            let mut entries = Vec::new();
            for cy in 0..2 {
                for cx in 0..2 {
                    let mut off = u64::MAX;
                    let mut len = u64::MAX;
                    if !(shard == 1 && cx == 0 && cy == 1) {
                        let mut raw = Vec::new();
                        for i in 0..8 {
                            let (b, y, x) = if planar {
                                (i / 4, i / 2 % 2, i % 2)
                            } else {
                                (i % 2, i / 4, i / 2 % 2)
                            };
                            raw.extend(sample(shard * 4 + cx * 2 + x, cy * 2 + y, b).to_be_bytes());
                        }
                        let mut encoded = match compress {
                            "bytes" => raw,
                            "gzip" => {
                                let mut enc = flate2::write::GzEncoder::new(
                                    Vec::new(),
                                    flate2::Compression::fast(),
                                );
                                enc.write_all(&raw).unwrap();
                                enc.finish().unwrap()
                            }
                            _ => ruzstd::encoding::compress_to_vec(
                                &raw[..],
                                ruzstd::encoding::CompressionLevel::Fastest,
                            ),
                        };
                        checked(&mut encoded);
                        off = data.len() as u64 + if start { 68 } else { 0 };
                        len = encoded.len() as u64;
                        data.extend(encoded);
                    }
                    entries.extend(off.to_le_bytes());
                    entries.extend(len.to_le_bytes());
                }
            }
            checked(&mut entries);
            let index_offset = if start { 0 } else { data.len() as u64 };
            let key = if planar {
                format!("c/0/0/{shard}")
            } else {
                format!("c/0/{shard}/0")
            };
            ranges.insert(key.clone(), index_offset..index_offset + 68);
            let bytes = if start {
                entries.extend(data);
                entries
            } else {
                data.extend(entries);
                data
            };
            objects.insert(key, bytes);
        }
        let raw = (0..4)
            .flat_map(|y| {
                (0..12).flat_map(move |x| (0..2).flat_map(move |b| sample(x, y, b).to_le_bytes()))
            })
            .collect::<Vec<_>>();
        let tiff = GeoTiffBuilder::new(12, 4)
            .bands(2)
            .bps(16)
            .sample_format(1)
            .geo_4326(0.0, 4.0, 1.0)
            .pixels_bytes(raw.clone())
            .build();
        Self {
            objects,
            ranges,
            meta,
            tiff,
        }
    }
}

fn query(window: Rect) -> QuerySpec {
    QuerySpec {
        inputs: vec![InputBinding::fixed(ID, 0, 0), InputBinding::fixed(ID, 0, 1)],
        window,
        reproj: None,
        program: Program::compile(&Expr::add(Expr::band(0), Expr::band_scaled(1, 2., 0.))).unwrap(),
        resample: ResampleMode::Nearest,
        output: OutputSpec {
            format: PixelFormat::R32ui,
            ramp: None,
            histogram: None,
        },
    }
}

fn render(store: &Store, window: Rect) -> (Vec<u8>, QueryStats, Vec<(String, u64, u64)>) {
    let mut engine = Engine::new(Config::default());
    engine.declare_zarr(ID);
    engine.submit(query(window));
    let mut result = vec![0; window.width() as usize * window.height() as usize * 4];
    let mut trace = Vec::new();
    for _ in 0..500 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                object,
                offset,
                len,
                ..
            } => {
                let key = engine.object_key(source, object).unwrap();
                trace.push((key.clone(), offset, len));
                let Some(bytes) = store.objects.get(&key) else {
                    engine
                        .response_begin(
                            id,
                            &ResponseMeta {
                                status: 404,
                                content_range_start: None,
                                content_range_end_inclusive: None,
                                content_length: Some(0),
                                complete_length: None,
                                validator: None,
                            },
                        )
                        .unwrap();
                    engine.fetch_end(id, Ok(()));
                    continue;
                };
                let size = bytes.len() as u64;
                if len == 0 {
                    engine
                        .response_begin(
                            id,
                            &ResponseMeta {
                                status: 200,
                                content_range_start: None,
                                content_range_end_inclusive: None,
                                content_length: Some(size),
                                complete_length: Some(size),
                                validator: Some(format!("\"{key}\"")),
                            },
                        )
                        .unwrap();
                } else {
                    let end = offset.checked_add(len).unwrap().min(size);
                    assert!(end > offset);
                    engine
                        .response_begin(
                            id,
                            &ResponseMeta {
                                status: 206,
                                content_range_start: Some(offset),
                                content_range_end_inclusive: Some(end - 1),
                                content_length: Some(end - offset),
                                complete_length: Some(size),
                                validator: Some(format!("\"{key}\"")),
                            },
                        )
                        .unwrap();
                    let mut ingest_err = None;
                    for chunk in bytes[offset as usize..end as usize].chunks(7) {
                        if let Err(e) = engine.ingest_bytes(id, chunk) {
                            ingest_err = Some(e.to_string());
                            break;
                        }
                    }
                    if let Some(err) = ingest_err {
                        engine.fetch_end(id, Err(err));
                        continue;
                    }
                }
                engine.fetch_end(id, Ok(()));
            }
            Action::Emit {
                rect, data, token, ..
            } => {
                for (row, bytes) in data.chunks_exact(rect.width() as usize * 4).enumerate() {
                    let i = (((rect.y0 - window.y0) as usize + row) * window.width() as usize
                        + (rect.x0 - window.x0) as usize)
                        * 4;
                    result[i..i + bytes.len()].copy_from_slice(bytes);
                }
                engine.release(token);
            }
            Action::Done { stats, .. } => return (result, stats, trace),
            Action::Yield | Action::Idle | Action::Cancel { .. } => {}
            other => panic!("unexpected engine action {other:?}"),
        }
    }
    panic!("query stalled; fetches {trace:?}")
}

#[test]
fn sharded_arrays_match_tiff_in_both_axis_orders_and_index_locations() {
    let win = Rect::new(0, 0, 12, 4);
    for planar in [true, false] {
        for start in [true, false] {
            for compress in ["bytes", "gzip", "zstd"] {
                let store = Store::new(planar, start, compress);
                let mut net = SimNet::new(3, 1, 19);
                net.add_source(ID, store.tiff.clone(), "\"tiff\"");
                let (oracle, _) = net
                    .run_query(&mut Engine::new(Config::default()), query(win))
                    .unwrap();
                let words: Vec<_> = oracle
                    .chunks_exact(4)
                    .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                    .collect();
                for (i, word) in words.into_iter().enumerate() {
                    let expected = f32::from(sample(i % 12, i / 12, 0))
                        + 2.0 * f32::from(sample(i % 12, i / 12, 1));
                    assert_eq!(rg_core::r32ui::decode(word), Some(expected));
                }
                let (actual, stats, trace) = render(&store, win);
                assert_eq!(
                    actual, oracle,
                    "planar={planar} start={start} compression={compress}"
                );
                assert_eq!(stats.missing_shards, 1);
                for (key, range) in &store.ranges {
                    assert_eq!(
                        trace
                            .iter()
                            .filter(|(k, o, n)| k == key && *o == range.start && *n == 68)
                            .count(),
                        1
                    );
                }
            }
        }
    }
}

#[test]
fn shard_discovery_only_fetches_the_visible_object() {
    let store = Store::new(true, false, "gzip");
    let (_, stats, trace) = render(&store, Rect::new(0, 0, 2, 2));
    assert_eq!(stats.missing_shards, 0);
    assert!(
        trace
            .iter()
            .all(|(k, _, _)| k == "zarr.json" || k == "c/0/0/0")
    );
}

#[test]
fn corrupt_chunk_never_publishes_rows_even_with_a_short_horizon() {
    let store = Store::new(true, true, "gzip");
    let mut index = ZarrIndex::parse(&serde_json::to_vec(&store.meta).unwrap()).unwrap();
    let key = "c/0/0/0";
    let shard = &store.objects[key];
    let object = index.object_for_key(key).unwrap();
    index
        .install_shard(object, shard.len() as u64, &shard[..68])
        .unwrap();
    let (idx, rg_format::BlockLocation::Data { offset, len, .. }) =
        index.block(0, 0, 0, 1).unwrap()
    else {
        panic!("data")
    };
    let mut bytes = shard[offset as usize..offset as usize + len as usize].to_vec();
    *bytes.last_mut().unwrap() ^= 1;
    let mut decoder = StreamBlockDecoder::new(index.block_spec(0, idx, None).unwrap())
        .unwrap()
        .with_stop_row(Some(1));
    for chunk in bytes.chunks(3) {
        assert_eq!(decoder.push_bytes(chunk).unwrap(), 0);
    }
    assert!(decoder.finish_in_place().is_err());
    assert_eq!(decoder.watermark(), 0);
}

#[test]
fn uncapped_raw_plane_stream_publishes_rows_as_the_last_plane_arrives() {
    let store = Store::new(true, false, "bytes");
    let mut doc = store.meta;
    doc["codecs"][0]["configuration"]["codecs"] =
        json!([{"name":"bytes","configuration":{"endian":"big"}}]);
    let index = ZarrIndex::parse(doc.to_string().as_bytes()).unwrap();
    let spec = index.block_spec(0, 0, None).unwrap();
    let mut decoder = StreamBlockDecoder::new(spec).unwrap();
    let raw: Vec<_> = (0..8u16).flat_map(u16::to_be_bytes).collect();
    assert_eq!(decoder.push_bytes(&raw[..8]).unwrap(), 0);
    assert_eq!(decoder.push_bytes(&raw[8..12]).unwrap(), 1);
    assert_eq!(decoder.plane_rows_bytes(0, 0..1), &raw[..4]);
    assert_eq!(decoder.plane_rows_bytes(1, 0..1), &raw[8..12]);
    assert_eq!(decoder.push_bytes(&raw[12..]).unwrap(), 2);
    let block = decoder.finish().unwrap();
    assert_eq!(block.plane_rows_bytes(1, 1..2), &raw[12..]);
}

fn render_query(
    objects: &BTreeMap<String, Vec<u8>>,
    q: QuerySpec,
) -> (Vec<u8>, Option<QueryStats>, usize) {
    let window = q.window;
    let mut engine = Engine::new(Config::default());
    engine.declare_zarr(ID);
    engine.submit(q);
    let mut result = vec![0; window.width() as usize * window.height() as usize * 4];
    let mut emits = 0usize;
    for _ in 0..500 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                object,
                offset,
                len,
                ..
            } => {
                let key = engine.object_key(source, object).unwrap();
                let Some(bytes) = objects.get(&key) else {
                    engine
                        .response_begin(
                            id,
                            &ResponseMeta {
                                status: 404,
                                content_range_start: None,
                                content_range_end_inclusive: None,
                                content_length: Some(0),
                                complete_length: None,
                                validator: None,
                            },
                        )
                        .unwrap();
                    engine.fetch_end(id, Ok(()));
                    continue;
                };
                let size = bytes.len() as u64;
                if len == 0 {
                    engine
                        .response_begin(
                            id,
                            &ResponseMeta {
                                status: 200,
                                content_range_start: None,
                                content_range_end_inclusive: None,
                                content_length: Some(size),
                                complete_length: Some(size),
                                validator: Some(format!("\"{key}\"")),
                            },
                        )
                        .unwrap();
                } else {
                    let end = offset.checked_add(len).unwrap().min(size);
                    engine
                        .response_begin(
                            id,
                            &ResponseMeta {
                                status: 206,
                                content_range_start: Some(offset),
                                content_range_end_inclusive: Some(end - 1),
                                content_length: Some(end - offset),
                                complete_length: Some(size),
                                validator: Some(format!("\"{key}\"")),
                            },
                        )
                        .unwrap();
                    let mut ingest_err = None;
                    for chunk in bytes[offset as usize..end as usize].chunks(7) {
                        if let Err(e) = engine.ingest_bytes(id, chunk) {
                            ingest_err = Some(e.to_string());
                            break;
                        }
                    }
                    if let Some(err) = ingest_err {
                        engine.fetch_end(id, Err(err));
                        continue;
                    }
                }
                engine.fetch_end(id, Ok(()));
            }
            Action::Emit {
                rect, data, token, ..
            } => {
                emits += 1;
                for (row, bytes) in data.chunks_exact(rect.width() as usize * 4).enumerate() {
                    let i = (((rect.y0 - window.y0) as usize + row) * window.width() as usize
                        + (rect.x0 - window.x0) as usize)
                        * 4;
                    result[i..i + bytes.len()].copy_from_slice(bytes);
                }
                engine.release(token);
            }
            Action::Done { stats, .. } => return (result, Some(stats), emits),
            Action::Failed { .. } => return (result, None, emits),
            Action::Yield | Action::Idle | Action::Cancel { .. } => {}
            other => panic!("unexpected engine action {other:?}"),
        }
    }
    panic!("query stalled")
}

#[test]
fn overview_level_fill_value_overrides_level0_nodata_in_r32ui_and_rgba8() {
    let group = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "proj:epsg": 4326,
            "bounds": [0.0, 0.0, 4.0, 4.0],
            "multiscales": [{"datasets": [{"path": "s0"}, {"path": "s1"}]}]
        }
    });
    let level_meta = |w: u32, h: u32, fill: u16| {
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [h, w],
            "dimension_names": ["y", "x"],
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [h, w]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": fill,
            "attributes": {"_FillValue": fill},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        })
    };
    let s0_meta = serde_json::to_vec(&level_meta(4, 4, 17)).unwrap();
    let s1_meta = serde_json::to_vec(&level_meta(2, 2, 23)).unwrap();
    let s0_chunk: Vec<u8> = (0u16..16).flat_map(u16::to_le_bytes).collect();
    let s1_chunk: Vec<u8> = [17u16, 23, 10, 40]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();

    // Direct block_spec check: level-0 default does not override level-1 _FillValue,
    // while an explicit distinct runtime override still takes precedence.
    let levels = BTreeMap::from([
        ("s0".into(), s0_meta.clone()),
        ("s1".into(), s1_meta.clone()),
    ]);
    let idx = ZarrIndex::multiscale(&serde_json::to_vec(&group).unwrap(), &levels).unwrap();
    assert_eq!(idx.block_spec(0, 0, None).unwrap().nodata, Some(17.0));
    assert_eq!(idx.block_spec(1, 0, None).unwrap().nodata, Some(23.0));
    assert_eq!(idx.block_spec(1, 0, Some(17.0)).unwrap().nodata, Some(23.0));
    assert_eq!(idx.block_spec(1, 0, Some(99.0)).unwrap().nodata, Some(99.0));

    let objects = BTreeMap::from([
        ("zarr.json".into(), serde_json::to_vec(&group).unwrap()),
        ("s0/zarr.json".into(), s0_meta),
        ("s1/zarr.json".into(), s1_meta),
        ("s0/c/0/0".into(), s0_chunk),
        ("s1/c/0/0".into(), s1_chunk),
    ]);

    let make_query = |output: OutputSpec| QuerySpec {
        inputs: vec![InputBinding::fixed(ID, 1, 0)],
        window: Rect::new(0, 0, 2, 2),
        reproj: None,
        program: Program::compile(&Expr::band(0)).unwrap(),
        resample: ResampleMode::Nearest,
        output,
    };

    let (rgba, _, emits) = render_query(
        &objects,
        make_query(OutputSpec {
            format: PixelFormat::Rgba8,
            ramp: Some(rg_kernel::ColorRamp::ndvi(0.0, 50.0)),
            histogram: None,
        }),
    );
    assert!(emits > 0);
    let alphas: Vec<u8> = rgba.chunks_exact(4).map(|px| px[3]).collect();
    assert_eq!(alphas, vec![255, 0, 255, 255]);

    let (r32, _, emits) = render_query(
        &objects,
        make_query(OutputSpec {
            format: PixelFormat::R32ui,
            ramp: None,
            histogram: None,
        }),
    );
    assert!(emits > 0);
    let decoded: Vec<Option<f32>> = r32
        .chunks_exact(4)
        .map(|w| rg_core::r32ui::decode(u32::from_le_bytes(w.try_into().unwrap())))
        .collect();
    assert_eq!(decoded, vec![Some(17.0), None, Some(10.0), Some(40.0)]);
}

#[test]
fn inner_crc32c_codec_matches_tiff_and_rejects_corrupt_chunks_with_zero_rows() {
    let win = Rect::new(0, 0, 4, 4);
    let samples: Vec<u16> = (0..16).map(|i| 100 + i * 17).collect();
    let raw_le: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let raw_be: Vec<u8> = samples.iter().flat_map(|v| v.to_be_bytes()).collect();
    let tiff = GeoTiffBuilder::new(4, 4)
        .bps(16)
        .sample_format(1)
        .geo_4326(0.0, 4.0, 1.0)
        .pixels_bytes(raw_le.clone())
        .build();

    let make_query = || QuerySpec {
        inputs: vec![InputBinding::fixed(ID, 0, 0)],
        window: win,
        reproj: None,
        program: Program::compile(&Expr::band(0)).unwrap(),
        resample: ResampleMode::Nearest,
        output: OutputSpec {
            format: PixelFormat::R32ui,
            ramp: None,
            histogram: None,
        },
    };
    let mut net = SimNet::new(3, 1, 29);
    net.add_source(ID, tiff, "\"tiff\"");
    let (oracle, _) = net
        .run_query(&mut Engine::new(Config::default()), make_query())
        .unwrap();

    for compress in ["gzip", "zstd"] {
        let meta = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "dimension_names": ["y", "x"],
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "attributes": {"proj:epsg": 4326, "proj:transform": [1, 0, 0, 0, -1, 4]},
            "codecs": [
                {"name": "bytes", "configuration": {"endian": "big"}},
                {"name": "crc32c"},
                {"name": compress}
            ]
        });
        let encode = |inner: &[u8]| -> Vec<u8> {
            match compress {
                "gzip" => {
                    let mut enc =
                        flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
                    enc.write_all(inner).unwrap();
                    enc.finish().unwrap()
                }
                _ => ruzstd::encoding::compress_to_vec(
                    inner,
                    ruzstd::encoding::CompressionLevel::Fastest,
                ),
            }
        };

        let mut with_crc = raw_be.clone();
        checked(&mut with_crc);
        let valid_chunk = encode(&with_crc);

        let objects = BTreeMap::from([
            ("zarr.json".into(), serde_json::to_vec(&meta).unwrap()),
            ("c/0/0".into(), valid_chunk),
        ]);
        let (actual, _, emits) = render_query(&objects, make_query());
        assert!(emits > 0, "compress={compress}");
        assert_eq!(actual, oracle, "inner crc32c mismatch for {compress}");

        // Corrupt the inner CRC32C trailer before compression: decoder must hold all rows
        // (watermark == 0) and fail cleanly at EOF, and end-to-end render must emit 0 fragments.
        let mut bad_inner = with_crc.clone();
        *bad_inner.last_mut().unwrap() ^= 1;
        let corrupt_chunk = encode(&bad_inner);

        let index = ZarrIndex::parse(&serde_json::to_vec(&meta).unwrap()).unwrap();
        let mut decoder = StreamBlockDecoder::new(index.block_spec(0, 0, None).unwrap()).unwrap();
        for part in corrupt_chunk.chunks(3) {
            assert_eq!(decoder.push_bytes(part).unwrap(), 0);
        }
        assert!(decoder.finish_in_place().is_err());
        assert_eq!(decoder.watermark(), 0);

        let bad_objects = BTreeMap::from([
            ("zarr.json".into(), serde_json::to_vec(&meta).unwrap()),
            ("c/0/0".into(), corrupt_chunk),
        ]);
        let (_, stats, bad_emits) = render_query(&bad_objects, make_query());
        assert_eq!(bad_emits, 0, "corrupt inner crc32c must emit 0 fragments");
        assert!(
            stats.is_none(),
            "corrupt inner crc32c must fail query for {compress}"
        );
    }
}
