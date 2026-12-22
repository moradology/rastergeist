//! Differential rendering, lazy manifest resolution, codec parity, validator enforcement,
//! and cancellation tests for Kerchunk v1 and Icechunk v1/v2 virtual Zarr stores.
use super::*;
use flate2::{Compression, write::GzEncoder};
use rg_core::{FetchMode, ObjectId, ObjectUri, PixelFormat, Rect, SampleType};
use rg_exec::{Config, OutputSpec};
use rg_expr::{Dag, Expr, Program};
use rg_format::{
    fixture::{CogIndexBuilder, IfdMetaBuilder},
    probe::SourceProbe,
    zarr::{
        icechunk::{IcechunkProbe, IcechunkSelector},
        kerchunk::KerchunkProbe,
    },
};
use rg_kernel::ResampleMode;
use rg_plan::InputBinding;
use serde_json::json;
use std::collections::BTreeMap;
use std::io::Write;
use zarr_virtual::fixture::{
    IcechunkArraySpec, IcechunkManifestExtras, IcechunkRepoV2Spec, IcechunkTestChecksum,
    IcechunkTestChunk, build_icechunk_manifest_versioned, build_icechunk_repo_v2_with,
    build_icechunk_snapshot_versioned, encode_crockford,
};

fn blosc_memcpy_u16_chunk(start: u16) -> Vec<u8> {
    let mut data = vec![2, 1, 2, 2, 32, 0, 0, 0, 32, 0, 0, 0, 48, 0, 0, 0];
    data.extend((start..start + 16).flat_map(u16::to_le_bytes));
    data
}

fn gzip_encode(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).unwrap();
    enc.finish().unwrap()
}

fn zstd_encode(raw: &[u8]) -> Vec<u8> {
    ruzstd::encoding::compress_to_vec(raw, ruzstd::encoding::CompressionLevel::Fastest)
}

/// Build a real compressed Blosc v1 frame using zlib (compcode=2, flags=0x00, no memcpy)
/// so `blosc-decode` exercises real decompression rather than memcpy.
fn blosc_zlib_compressed_frame(raw: &[u8], typesize: u8) -> Vec<u8> {
    let nbytes = raw.len() as u32;
    let mut compressed = Vec::new();
    {
        let mut enc = flate2::write::ZlibEncoder::new(&mut compressed, Compression::default());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap();
    }
    assert!(
        compressed.len() < raw.len(),
        "fixture must genuinely compress under Blosc zlib"
    );
    // Single-block Blosc v1 frame: 16-byte header + 4-byte bstart + 4-byte cbytes + compressed payload.
    let cbytes = 16u32 + 4 + 4 + compressed.len() as u32;
    let mut out = Vec::with_capacity(cbytes as usize);
    out.push(2); // version
    out.push(1); // versionlz
    out.push((3 << 5) | 0x00); // flags: compcode=3 (zlib), no shuffle, not memcpy
    out.push(typesize);
    out.extend_from_slice(&nbytes.to_le_bytes());
    out.extend_from_slice(&nbytes.to_le_bytes()); // blocksize == nbytes (1 block)
    out.extend_from_slice(&cbytes.to_le_bytes());
    out.extend_from_slice(&20u32.to_le_bytes()); // bstarts[0] = 20
    out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    out.extend_from_slice(&compressed);
    out
}

#[derive(Clone)]
struct VirtualObj {
    bytes: Vec<u8>,
    etag: Option<String>,
    last_modified: Option<u64>,
}

#[derive(Default)]
struct VirtualNet {
    root: Option<VirtualObj>,
    objects: BTreeMap<String, VirtualObj>,
    requests: Vec<(String, FetchMode, u64, u64, u16)>,
}

impl VirtualNet {
    fn set_root(&mut self, bytes: Vec<u8>, etag: &str) {
        self.root = Some(VirtualObj {
            bytes,
            etag: Some(etag.to_owned()),
            last_modified: None,
        });
    }

    fn insert(&mut self, key: impl Into<String>, bytes: Vec<u8>, etag: Option<&str>, lm: Option<u64>) {
        self.objects.insert(
            key.into(),
            VirtualObj {
                bytes,
                etag: etag.map(str::to_owned),
                last_modified: lm,
            },
        );
    }

    fn resolve_obj(&self, engine: &Engine, source: SourceId, object: ObjectId) -> (String, Option<&VirtualObj>) {
        if object == ObjectId::ROOT {
            return ("<root>".to_owned(), self.root.as_ref());
        }
        let uri = engine.object_uri(source, object).expect("object URI registered");
        let key = match uri {
            ObjectUri::Store(k) | ObjectUri::FileRelative(k) | ObjectUri::Absolute(k) => k,
        };
        let obj = self.objects.get(&key);
        (key, obj)
    }

    fn run_query(
        &mut self,
        engine: &mut Engine,
        query: QuerySpec,
        chunk_step: usize,
    ) -> Result<Vec<u8>, String> {
        let win = query.window;
        let bpp = query.output.format.bytes_per_pixel();
        let out_w = win.width() as usize;
        let out_h = win.height() as usize;
        let mut canvas = vec![0u8; out_w * out_h * bpp];
        let qid = engine.submit(query);
        let mut inflight: BTreeMap<FetchId, (SourceId, ObjectId, FetchMode, u64, u64)> =
            BTreeMap::new();

        for _ in 0..20_000 {
            loop {
                match engine.poll(WorkBudget(1 << 20)) {
                    Action::Fetch {
                        id,
                        source,
                        object,
                        offset,
                        len,
                        ..
                    } => {
                        let mode = engine.fetch_mode(id).unwrap_or(FetchMode::Range);
                        inflight.insert(id, (source, object, mode, offset, len));
                    }
                    Action::Cancel { id } => {
                        inflight.remove(&id);
                    }
                    Action::Emit {
                        query: q,
                        rect,
                        data,
                        token,
                        ..
                    } => {
                        assert_eq!(q, qid);
                        for row in 0..rect.height() as usize {
                            let src = row * rect.width() as usize * bpp;
                            let dst =
                                ((rect.y0 as usize + row) * out_w + rect.x0 as usize) * bpp;
                            canvas[dst..dst + rect.width() as usize * bpp]
                                .copy_from_slice(&data[src..src + rect.width() as usize * bpp]);
                        }
                        engine.release(token);
                    }
                    Action::Done { .. } => return Ok(canvas),
                    Action::Failed { err, .. } => return Err(format!("{err}")),
                    Action::ProvisionalStretch { .. } | Action::Yield => continue,
                    Action::Idle => break,
                    other => return Err(format!("unexpected action: {other:?}")),
                }
            }
            let Some((&fid, &(source, object, mode, offset, len))) = inflight.iter().next() else {
                return Err("idle with no inflight fetches".into());
            };
            inflight.remove(&fid);
            let (key, obj) = self.resolve_obj(engine, source, object);
            let Some(obj) = obj.cloned() else {
                self.requests.push((key, mode, offset, len, 404));
                let meta = rg_exec::ResponseMeta {
                    status: 404,
                    content_range_start: None,
                    content_range_end_inclusive: None,
                    content_length: Some(0),
                    validator: None,
                    complete_length: None,
                };
                engine
                    .virtual_response_begin(fid, &meta, None, None)
                    .map_err(|e| format!("{e}"))?;
                engine.fetch_end(fid, Ok(()));
                continue;
            };
            let total = obj.bytes.len() as u64;
            let (status, slice, meta) = match mode {
                FetchMode::Head => (
                    200u16,
                    &[][..],
                    rg_exec::ResponseMeta {
                        status: 200,
                        content_range_start: None,
                        content_range_end_inclusive: None,
                        content_length: Some(total),
                        validator: obj.etag.clone(),
                        complete_length: None,
                    },
                ),
                FetchMode::Whole => (
                    200u16,
                    obj.bytes.as_slice(),
                    rg_exec::ResponseMeta {
                        status: 200,
                        content_range_start: None,
                        content_range_end_inclusive: None,
                        content_length: None,
                        validator: obj.etag.clone(),
                        complete_length: None,
                    },
                ),
                FetchMode::Range => {
                    let end = (offset + len).min(total);
                    (
                        206u16,
                        &obj.bytes[offset as usize..end as usize],
                        rg_exec::ResponseMeta {
                            status: 206,
                            content_range_start: Some(offset),
                            content_range_end_inclusive: Some(end - 1),
                            content_length: Some(end - offset),
                            validator: obj.etag.clone(),
                            complete_length: Some(total),
                        },
                    )
                }
            };
            self.requests.push((key, mode, offset, len, status));
            engine
                .virtual_response_begin(fid, &meta, obj.etag.as_deref(), obj.last_modified)
                .map_err(|e| format!("{e}"))?;
            if mode != FetchMode::Head {
                for chunk in slice.chunks(chunk_step.max(1)) {
                    engine
                        .ingest_bytes(fid, chunk)
                        .map_err(|e| format!("{e}"))?;
                }
            }
            engine.fetch_end(fid, Ok(()));
        }
        Err("exceeded poll steps".into())
    }
}

fn tiff_u16_oracle(width: u32, height: u32, tile_w: u32, tile_h: u32, tiles: &[Vec<u16>], window: Rect) -> Vec<u8> {
    let id = SourceId(99);
    let mut oracle = Engine::new(Config::default());
    let tile_bytes = (tile_w * tile_h * 2) as u64;
    let offsets: Vec<u64> = (0..tiles.len())
        .map(|i| 16 + i as u64 * tile_bytes)
        .collect();
    let counts = vec![tile_bytes as u32; tiles.len()];
    let ifd = IfdMetaBuilder::new(width, height)
        .tile_size(tile_w, tile_h)
        .sample_type(SampleType::Uint16)
        .offsets_and_counts(offsets, counts)
        .build();
    oracle.register_index(id, CogIndexBuilder::from_ifd(ifd).epsg(3857).build().into());
    let mut raw = vec![0u8; 16];
    for tile in tiles {
        raw.extend(tile.iter().flat_map(|v| v.to_le_bytes()));
    }
    let mut net = SimNet::new(1, 1, 64);
    net.add_source(id, raw, "oracle");
    let query = QuerySpec {
        inputs: vec![InputBinding::fixed(id, 0, 0)],
        window,
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    };
    net.run_query(&mut oracle, query).unwrap().0
}

#[test]
fn kerchunk_float_nodata_masks_stored_and_absent_samples_cold_and_warm() {
    // 12.1 is not an f32: the attribute holds the f64, the chunk its f32 rounding.
    let above = f32::from_bits(12.1f32.to_bits() + 1);
    let chunk: Vec<u8> = (0..16)
        .flat_map(|i| (if i % 2 == 0 { 12.1f32 } else { above }).to_le_bytes())
        .collect();
    let manifest = json!({"version":1,"refs":{
        ".zgroup":r#"{"zarr_format":2}"#,
        "temp/.zarray":json!({"zarr_format":2,"shape":[4,8],"chunks":[4,4],"dtype":"<f4",
        "order":"C","filters":null,"compressor":null,"fill_value":12.1}).to_string(),
        "temp/.zattrs":r#"{"_ARRAY_DIMENSIONS":["y","x"],"_FillValue":"MzMzMzMzKEA="}"#,
        "temp/0.0":["a.bin",0,64]
    }})
    .to_string()
    .into_bytes();
    let id = SourceId(7);
    let mut engine = Engine::new(Config::default());
    engine.declare_reader(id, || {
        SourceProbe::Indexed(Box::new(KerchunkProbe::new(
            "https://sim.test/data/manifest.json".into(),
            "temp".into(),
        )))
    });
    let mut net = SimNet::new(1, 1, 17);
    net.add_source(id, manifest, "manifest");
    net.add_object(id, ObjectId(1), chunk, "a");
    let expected: Vec<f32> = (0..32)
        .map(|i| if i % 8 < 4 && (i % 8 + i / 8 * 4) % 2 == 1 { above } else { 77.0 })
        .collect();
    let mut dag = Dag::new();
    let (band, fallback) = (dag.band(0), dag.constant(77.0));
    let root = dag.coalesce(band, fallback);
    let program = dag.compile(root).unwrap();
    for pass in ["cold", "warm"] {
        let out = net
            .run_query(
                &mut engine,
                QuerySpec {
                    inputs: vec![InputBinding::fixed(id, 0, 0)],
                    window: Rect::new(0, 0, 8, 4),
                    reproj: None,
                    resample: ResampleMode::Nearest,
                    program: program.clone(),
                    output: OutputSpec {
                        format: PixelFormat::F32,
                        ramp: None,
                        histogram: None,
                    },
                },
            )
            .unwrap()
            .0;
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(got, expected, "{pass}");
    }
}

#[test]
fn mixed_kerchunk_matches_raw_tiff_across_fragmentation_and_replay() {
    let manifest=json!({"version":1,"refs":{
        ".zgroup":r#"{"zarr_format":2}"#,
        "temp/.zarray":json!({"zarr_format":2,"shape":[8,8],"chunks":[4,4],"dtype":"<u2",
        "order":"C","filters":null,"compressor":{"id":"blosc","cname":"lz4","clevel":5,"shuffle":1},"fill_value":201}).to_string(),
        "temp/.zattrs":r#"{"_ARRAY_DIMENSIONS":["y","x"]}"#,
        "temp/0.0":["a.bin",128,48],
        "temp/0.1":["b.bin"],
        "temp/1.0":"base64:AgECAiAAAAAgAAAAMAAAAGQAZQBmAGcAaABpAGoAawBsAG0AbgBvAHAAcQByAHMA"
    }}).to_string().into_bytes();
    let id = SourceId(7);
    let query = || QuerySpec {
        inputs: vec![InputBinding::fixed(id, 0, 0)],
        window: Rect::new(0, 0, 8, 8),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    };
    let expected = tiff_u16_oracle(
        8,
        8,
        4,
        4,
        &[
            (10..26).collect(),
            (50..66).collect(),
            (100..116).collect(),
            vec![201; 16],
        ],
        Rect::new(0, 0, 8, 8),
    );
    for i in 1..=6 {
        let mut engine = Engine::new(Config::default());
        engine.declare_reader(id, || {
            SourceProbe::Indexed(Box::new(KerchunkProbe::new(
                "https://sim.test/data/manifest.json".into(),
                "temp".into(),
            )))
        });
        let mut net = SimNet::new(9973 * i, 1, if i == 1 { 1 } else { 17 });
        net.add_source(id, manifest.clone(), "manifest");
        net.add_object(id, ObjectId(1), [vec![0; 128], blosc_memcpy_u16_chunk(10)].concat(), "a");
        net.add_object(id, ObjectId(2), blosc_memcpy_u16_chunk(50), "b");
        for _ in 0..2 {
            assert_eq!(net.run_query(&mut engine, query()).unwrap().0, expected);
        }
    }
}

#[test]
fn kerchunk_external_metadata_and_real_codecs_match_tiff_oracle() {
    // 16x16 array with 8x8 chunks (128 bytes raw per chunk — compresses genuinely under Blosc/Zstd/gzip!)
    let tile0: Vec<u16> = (0..64).map(|i| 10 + (i % 8)).collect();
    let tile1: Vec<u16> = (0..64).map(|i| 100 + (i % 8)).collect();
    let tile2: Vec<u16> = (0..64).map(|i| 200 + (i % 8)).collect();
    let tile3: Vec<u16> = vec![303; 64];
    let raw0: Vec<u8> = tile0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let raw1: Vec<u8> = tile1.iter().flat_map(|v| v.to_le_bytes()).collect();
    let raw2: Vec<u8> = tile2.iter().flat_map(|v| v.to_le_bytes()).collect();

    let expected = tiff_u16_oracle(
        16,
        16,
        8,
        8,
        &[tile0, tile1, tile2, tile3],
        Rect::new(0, 0, 16, 16),
    );

    let codecs: [(&str, serde_json::Value, fn(&[u8]) -> Vec<u8>); 3] = [
        (
            "blosc",
            json!({"id": "blosc", "cname": "zlib", "clevel": 5, "shuffle": 0}),
            |b| blosc_zlib_compressed_frame(b, 2),
        ),
        ("zstd", json!({"id": "zstd", "level": 1}), zstd_encode),
        ("gzip", json!({"id": "gzip", "level": 5}), gzip_encode),
    ];

    for (name, comp, encode) in codecs {
        let c0 = encode(&raw0);
        let c1 = encode(&raw1);
        let c2 = encode(&raw2);
        let zarray = json!({
            "zarr_format": 2,
            "shape": [16, 16],
            "chunks": [8, 8],
            "dtype": "<u2",
            "order": "C",
            "filters": null,
            "compressor": comp,
            "fill_value": 303
        })
        .to_string();
        let zattrs = r#"{"_ARRAY_DIMENSIONS":["y","x"]}"#;
        let meta_bin = [vec![0u8; 32], zarray.as_bytes().to_vec()].concat();
        let manifest = json!({
            "version": 1,
            "refs": {
                ".zgroup": r#"{"zarr_format":2}"#,
                "temp/.zarray": ["meta.bin", 32, zarray.len()],
                "temp/.zattrs": ["attrs.json"],
                "temp/0.0": ["data.bin", 64, c0.len()],
                "temp/0.1": ["whole.bin"],
                "temp/1.0": format!("base64:{}", base64_encode(&c2)),
            }
        })
        .to_string()
        .into_bytes();

        let id = SourceId(11);
        let mut engine = Engine::new(Config::default());
        engine.declare_reader(id, || {
            SourceProbe::Indexed(Box::new(KerchunkProbe::new(
                "https://sim.test/ext/manifest.json?sig=s1".into(),
                "temp".into(),
            )))
        });
        let mut net = VirtualNet::default();
        net.set_root(manifest, "\"m\"");
        net.insert(
            "https://sim.test/ext/meta.bin?sig=s1",
            meta_bin,
            Some("\"meta\""),
            None,
        );
        net.insert(
            "https://sim.test/ext/attrs.json?sig=s1",
            zattrs.as_bytes().to_vec(),
            Some("\"attrs\""),
            None,
        );
        net.insert(
            "https://sim.test/ext/data.bin?sig=s1",
            [vec![0u8; 64], c0].concat(),
            Some("\"d0\""),
            None,
        );
        net.insert(
            "https://sim.test/ext/whole.bin?sig=s1",
            c1,
            Some("\"d1\""),
            None,
        );
        let q = QuerySpec {
            inputs: vec![InputBinding::fixed(id, 0, 0)],
            window: Rect::new(0, 0, 16, 16),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: Program::compile(&Expr::band(0)).unwrap(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        };
        let got = net.run_query(&mut engine, q, 19).unwrap();
        assert_eq!(got, expected, "codec parity failed for {name}");
    }
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[test]
fn icechunk_v2_lazy_manifests_codecs_and_validators_match_tiff_oracle() {
    let tile0: Vec<u16> = (0..64).map(|i| 20 + (i % 8)).collect();
    let tile1: Vec<u16> = (0..64).map(|i| 120 + (i % 8)).collect();
    let tile2: Vec<u16> = (0..64).map(|i| 220 + (i % 8)).collect();
    let tile3: Vec<u16> = vec![404; 64];
    let raw0: Vec<u8> = tile0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let raw1: Vec<u8> = tile1.iter().flat_map(|v| v.to_le_bytes()).collect();
    let raw2: Vec<u8> = tile2.iter().flat_map(|v| v.to_le_bytes()).collect();

    let expected_top = tiff_u16_oracle(
        16,
        16,
        8,
        8,
        &[tile0.clone(), tile1.clone(), tile2.clone(), tile3.clone()],
        Rect::new(0, 0, 16, 8),
    );
    let expected_full = tiff_u16_oracle(
        16,
        16,
        8,
        8,
        &[tile0, tile1, tile2, tile3],
        Rect::new(0, 0, 16, 16),
    );

    let snap_id = [21u8; 12];
    let man_top_id = [22u8; 12];
    let man_bot_id = [23u8; 12];
    let node_id = [24u8; 8];
    let native_chunk_id = [25u8; 12];
    let snap_str = encode_crockford(&snap_id);
    let man_top_str = encode_crockford(&man_top_id);
    let man_bot_str = encode_crockford(&man_bot_id);
    let native_chunk_str = encode_crockford(&native_chunk_id);

    let c0 = zstd_encode(&raw0);
    let c1 = zstd_encode(&raw1);
    let c2 = zstd_encode(&raw2);

    let zarr_json = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [16, 16],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 404,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 1}}
        ],
        "dimension_names": ["y", "x"]
    })
    .to_string()
    .into_bytes();

    let repo = build_icechunk_repo_v2_with(&IcechunkRepoV2Spec {
        snaps: &[snap_id],
        branches: &[("main", 0)],
        tags: &[("rel-1", 0)],
        virtual_chunk_containers: Some(&["https://sim.test/ext/"]),
    });
    let snap = build_icechunk_snapshot_versioned(
        2,
        snap_id,
        br#"{"zarr_format":3,"node_type":"group"}"#,
        &[IcechunkArraySpec {
            node_id,
            path: "/temp".into(),
            zarr_json,
            shape: vec![(16, 2), (16, 2)],
            dim_names: vec!["y".into(), "x".into()],
            manifests: vec![
                (man_top_id, vec![(0, 1), (0, 2)]),
                (man_bot_id, vec![(1, 2), (0, 2)]),
            ],
        }],
    );
    let man_top = build_icechunk_manifest_versioned(
        2,
        man_top_id,
        &[(
            node_id,
            &[
                IcechunkTestChunk::Native(vec![0, 0], native_chunk_id, 0, c0.len() as u64),
                IcechunkTestChunk::VirtualChecked(
                    vec![0, 1],
                    "https://sim.test/ext/t1.bin".into(),
                    16,
                    c1.len() as u64,
                    IcechunkTestChecksum::Etag("\"etag-ok\"".into()),
                ),
            ],
        )],
        &IcechunkManifestExtras::default(),
    );
    let man_bot = build_icechunk_manifest_versioned(
        2,
        man_bot_id,
        &[(
            node_id,
            &[
                IcechunkTestChunk::Inline(vec![1, 0], c2),
                // (1, 1) is absent -> fill value 404
            ],
        )],
        &IcechunkManifestExtras::default(),
    );

    let mut net = VirtualNet::default();
    net.insert("repo", repo, Some("\"repo\""), None);
    net.insert(format!("snapshots/{snap_str}"), snap, Some("\"snap\""), None);
    net.insert(format!("manifests/{man_top_str}"), man_top, Some("\"mt\""), None);
    net.insert(format!("manifests/{man_bot_str}"), man_bot, Some("\"mb\""), None);
    net.insert(format!("chunks/{native_chunk_str}"), c0, Some("\"c0\""), None);
    net.insert(
        "https://sim.test/ext/t1.bin",
        [vec![0u8; 16], c1].concat(),
        Some("\"etag-ok\""),
        Some(1_700_000_000),
    );

    let id = SourceId(12);
    let mut engine = Engine::new(Config::default());
    engine.declare_reader(id, || {
        SourceProbe::Indexed(Box::new(IcechunkProbe::new(
            "https://sim.test/ocean.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Branch("main".into()),
        )))
    });

    // 1. Cropped top-half viewport MUST only fetch `man_top`, NEVER `man_bot` or `refs/*`!
    let top_q = QuerySpec {
        inputs: vec![InputBinding::fixed(id, 0, 0)],
        window: Rect::new(0, 0, 16, 8),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    };
    let got_top = net.run_query(&mut engine, top_q, 23).unwrap();
    assert_eq!(got_top, expected_top);
    assert!(
        !net.requests.iter().any(|(k, ..)| k.contains(&man_bot_str)),
        "cropped viewport must not load unrelated manifest: {:?}",
        net.requests
    );
    assert!(
        !net.requests.iter().any(|(k, ..)| k.starts_with("refs/")),
        "v2 must not fall back to v1 refs"
    );

    // 2. Full viewport now loads `man_bot`, reuses decoded top blocks, and matches full TIFF oracle!
    let full_q = QuerySpec {
        inputs: vec![InputBinding::fixed(id, 0, 0)],
        window: Rect::new(0, 0, 16, 16),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    };
    let got_full = net.run_query(&mut engine, full_q, 23).unwrap();
    assert_eq!(got_full, expected_full);

    // 3. Wrong ETag on external chunk MUST fail before decode!
    let mut bad_net = net;
    bad_net.objects.get_mut("https://sim.test/ext/t1.bin").unwrap().etag = Some("\"wrong\"".into());
    let mut bad_engine = Engine::new(Config::default());
    bad_engine.declare_reader(id, || {
        SourceProbe::Indexed(Box::new(IcechunkProbe::new(
            "https://sim.test/ocean.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Branch("main".into()),
        )))
    });
    let err_q = QuerySpec {
        inputs: vec![InputBinding::fixed(id, 0, 0)],
        window: Rect::new(0, 0, 16, 8),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    };
    assert!(bad_net.run_query(&mut bad_engine, err_q, 23).is_err());
}

#[test]
fn icechunk_v1_fallback_and_last_modified_validator_and_cancellation() {
    let tile0: Vec<u16> = (0..64).map(|i| 30 + (i % 8)).collect();
    let raw0: Vec<u8> = tile0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let c0 = gzip_encode(&raw0);

    let snap_id = [31u8; 12];
    let man_id = [32u8; 12];
    let node_id = [33u8; 8];
    let snap_str = encode_crockford(&snap_id);
    let man_str = encode_crockford(&man_id);

    let zarr_json = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8, 8],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 5}}
        ],
        "dimension_names": ["y", "x"]
    })
    .to_string()
    .into_bytes();

    let snap = build_icechunk_snapshot_versioned(
        1,
        snap_id,
        br#"{"zarr_format":3,"node_type":"group"}"#,
        &[IcechunkArraySpec {
            node_id,
            path: "/temp".into(),
            zarr_json,
            shape: vec![(8, 1), (8, 1)],
            dim_names: vec!["y".into(), "x".into()],
            manifests: vec![(man_id, vec![(0, 1), (0, 1)])],
        }],
    );
    let man = build_icechunk_manifest_versioned(
        1,
        man_id,
        &[(
            node_id,
            &[IcechunkTestChunk::VirtualChecked(
                vec![0, 0],
                "https://sim.test/ext/gz.bin".into(),
                0,
                c0.len() as u64,
                IcechunkTestChecksum::LastModified(1_700_000_000),
            )],
        )],
        &IcechunkManifestExtras::default(),
    );
    let config_yaml = b"virtual_chunk_containers:\n  ext:\n    url_prefix: https://sim.test/ext/\n    store:\n      http: {}\n".to_vec();

    let mut net = VirtualNet::default();
    // No `repo` -> 404 -> v1 fallback!
    net.insert(
        "refs/branch.main/ref.json",
        format!(r#"{{"snapshot":"{snap_str}"}}"#).into_bytes(),
        Some("\"ref\""),
        None,
    );
    net.insert("config.yaml", config_yaml, Some("\"cfg\""), None);
    net.insert(format!("snapshots/{snap_str}"), snap, Some("\"snap\""), None);
    net.insert(format!("manifests/{man_str}"), man, Some("\"man\""), None);
    net.insert(
        "https://sim.test/ext/gz.bin",
        c0,
        Some("\"gz\""),
        Some(1_699_999_999), // <= bound -> valid!
    );

    let expected = tiff_u16_oracle(8, 8, 8, 8, &[tile0], Rect::new(0, 0, 8, 8));
    let id = SourceId(13);
    let mut engine = Engine::new(Config::default());
    engine.declare_reader(id, || {
        SourceProbe::Indexed(Box::new(IcechunkProbe::new(
            "https://sim.test/v1.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Branch("main".into()),
        )))
    });
    let mk_query = || QuerySpec {
        inputs: vec![InputBinding::fixed(id, 0, 0)],
        window: Rect::new(0, 0, 8, 8),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    };

    // Cancel during repository discovery, then run cleanly to completion!
    let q_cancel = engine.submit(mk_query());
    let _ = engine.poll(WorkBudget(1 << 20));
    engine.cancel(q_cancel);
    let _ = engine.poll(WorkBudget(1 << 20));

    let got = net.run_query(&mut engine, mk_query(), 17).unwrap();
    assert_eq!(got, expected);

    // Violating Last-Modified bound (> 1_700_000_000) MUST reject before decode!
    net.objects.get_mut("https://sim.test/ext/gz.bin").unwrap().last_modified =
        Some(1_700_000_001);
    let mut bad_engine = Engine::new(Config::default());
    bad_engine.declare_reader(id, || {
        SourceProbe::Indexed(Box::new(IcechunkProbe::new(
            "https://sim.test/v1.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Branch("main".into()),
        )))
    });
    assert!(net.run_query(&mut bad_engine, mk_query(), 17).is_err());
}

#[test]
fn icechunk_cancellation_during_inflight_manifest_load_recovers_cleanly() {
    let tile0: Vec<u16> = (0..64).map(|i| 40 + (i % 8)).collect();
    let raw0: Vec<u8> = tile0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let c0 = zstd_encode(&raw0);

    let snap_id = [61u8; 12];
    let man_id = [62u8; 12];
    let node_id = [63u8; 8];
    let chunk_id = [64u8; 12];
    let snap_str = encode_crockford(&snap_id);
    let man_str = encode_crockford(&man_id);
    let chunk_str = encode_crockford(&chunk_id);

    let zarr_json = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8, 8],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 1}}
        ],
        "dimension_names": ["y", "x"]
    })
    .to_string()
    .into_bytes();

    let repo = build_icechunk_repo_v2_with(&IcechunkRepoV2Spec {
        snaps: &[snap_id],
        branches: &[("main", 0)],
        tags: &[],
        virtual_chunk_containers: None,
    });
    let snap = build_icechunk_snapshot_versioned(
        2,
        snap_id,
        br#"{"zarr_format":3,"node_type":"group"}"#,
        &[IcechunkArraySpec {
            node_id,
            path: "/temp".into(),
            zarr_json,
            shape: vec![(8, 1), (8, 1)],
            dim_names: vec!["y".into(), "x".into()],
            manifests: vec![(man_id, vec![(0, 1), (0, 1)])],
        }],
    );
    let man = build_icechunk_manifest_versioned(
        2,
        man_id,
        &[(node_id, &[IcechunkTestChunk::Native(vec![0, 0], chunk_id, 0, c0.len() as u64)])],
        &IcechunkManifestExtras::default(),
    );

    let mut net = VirtualNet::default();
    net.insert("repo", repo, Some("\"repo\""), None);
    net.insert(format!("snapshots/{snap_str}"), snap, Some("\"snap\""), None);
    net.insert(format!("manifests/{man_str}"), man, Some("\"man\""), None);
    net.insert(format!("chunks/{chunk_str}"), c0, Some("\"c0\""), None);

    let id = SourceId(14);
    let mut engine = Engine::new(Config::default());
    engine.declare_reader(id, || {
        SourceProbe::Indexed(Box::new(IcechunkProbe::new(
            "https://sim.test/cancel.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Branch("main".into()),
        )))
    });
    let mk_query = || QuerySpec {
        inputs: vec![InputBinding::fixed(id, 0, 0)],
        window: Rect::new(0, 0, 8, 8),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    };

    // Drive repo + snapshot to completion, then cancel right AFTER the manifest fetch is dispatched!
    let q_cancel = engine.submit(mk_query());
    let mut saw_manifest_fetch = false;
    let mut manifest_fid = None;
    for _ in 0..100 {
        match engine.poll(WorkBudget(1 << 20)) {
            Action::Fetch {
                id: fid,
                source,
                object,
                offset,
                len,
                ..
            } => {
                let (key, obj) = net.resolve_obj(&engine, source, object);
                if key == format!("manifests/{man_str}") {
                    saw_manifest_fetch = true;
                    manifest_fid = Some(fid);
                    break;
                }
                let obj = obj.cloned().unwrap();
                let meta = rg_exec::ResponseMeta {
                    status: 200,
                    content_range_start: None,
                    content_range_end_inclusive: None,
                    content_length: None,
                    validator: obj.etag.clone(),
                    complete_length: None,
                };
                engine
                    .virtual_response_begin(fid, &meta, obj.etag.as_deref(), obj.last_modified)
                    .unwrap();
                engine.ingest_bytes(fid, &obj.bytes).unwrap();
                engine.fetch_end(fid, Ok(()));
                let _ = (offset, len);
            }
            Action::Yield | Action::ProvisionalStretch { .. } => continue,
            other => panic!("unexpected action before manifest fetch: {other:?}"),
        }
    }
    assert!(saw_manifest_fetch, "expected manifest fetch to be dispatched");
    engine.cancel(q_cancel);
    let mut saw_cancel = false;
    for _ in 0..10 {
        match engine.poll(WorkBudget(1 << 20)) {
            Action::Cancel { id: fid } if Some(fid) == manifest_fid => saw_cancel = true,
            Action::Idle => break,
            _ => {}
        }
    }
    assert!(saw_cancel, "expected Cancel action for in-flight manifest fetch");

    // Re-querying the same already-opened source must succeed cleanly with exact TIFF oracle parity!
    let expected = tiff_u16_oracle(8, 8, 8, 8, &[tile0], Rect::new(0, 0, 8, 8));
    let got = net.run_query(&mut engine, mk_query(), 17).unwrap();
    assert_eq!(got, expected);
}
