//! Deterministic fixture generator for `js/tests/fixtures/virtual-zarr/`.
//! Run with: `cargo run --locked -p rg-sim --example gen_virtual_fixtures`
use flate2::{Compression, write::GzEncoder, write::ZlibEncoder};
use serde_json::json;
use std::fs;
use std::io::Write;
use std::path::Path;
use zarr_virtual::fixture::{
    IcechunkArraySpec, IcechunkManifestExtras, IcechunkRepoV2Spec, IcechunkTestChecksum,
    IcechunkTestChunk, build_icechunk_manifest_versioned, build_icechunk_repo_v2_with,
    build_icechunk_snapshot_versioned, encode_crockford,
};

fn write_file(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, bytes).unwrap();
}

fn gzip_encode(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).unwrap();
    enc.finish().unwrap()
}

fn zstd_encode(raw: &[u8]) -> Vec<u8> {
    ruzstd::encoding::compress_to_vec(raw, ruzstd::encoding::CompressionLevel::Fastest)
}

fn blosc_zlib_encode(raw: &[u8], typesize: u8) -> Vec<u8> {
    let nbytes = raw.len() as u32;
    let mut compressed = Vec::new();
    {
        let mut enc = ZlibEncoder::new(&mut compressed, Compression::default());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap();
    }
    assert!(compressed.len() < raw.len(), "blosc fixture must compress");
    let cbytes = 16u32 + 4 + 4 + compressed.len() as u32;
    let mut out = Vec::with_capacity(cbytes as usize);
    out.push(2);
    out.push(1);
    out.push((3 << 5) | 0x00); // compcode=3 (zlib), no memcpy
    out.push(typesize);
    out.extend_from_slice(&nbytes.to_le_bytes());
    out.extend_from_slice(&nbytes.to_le_bytes());
    out.extend_from_slice(&cbytes.to_le_bytes());
    out.extend_from_slice(&20u32.to_le_bytes());
    out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    out.extend_from_slice(&compressed);
    out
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

/// 16x16 uint16 grid split into four 8x8 chunks, values in 0..=255 for exact RGBA verification.
fn make_grid(offset: u16, fill: u16) -> ([Vec<u16>; 4], Vec<u16>) {
    let t0: Vec<u16> = (0..64).map(|i| offset + (i % 8) * 2).collect();
    let t1: Vec<u16> = (0..64).map(|i| offset + 40 + (i % 8) * 2).collect();
    let t2: Vec<u16> = (0..64).map(|i| offset + 80 + (i % 8) * 2).collect();
    let t3: Vec<u16> = vec![fill; 64];
    let mut full = vec![0u16; 256];
    for y in 0..16 {
        for x in 0..16 {
            let tile = match (y >= 8, x >= 8) {
                (false, false) => &t0,
                (false, true) => &t1,
                (true, false) => &t2,
                (true, true) => &t3,
            };
            full[y * 16 + x] = tile[(y % 8) * 8 + (x % 8)];
        }
    }
    ([t0, t1, t2, t3], full)
}

fn to_le_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn encode_codec(codec: &str, raw: &[u8]) -> Vec<u8> {
    let out = match codec {
        "blosc" => blosc_zlib_encode(raw, 2),
        "zstd" => zstd_encode(raw),
        "gzip" => gzip_encode(raw),
        _ => unreachable!(),
    };
    assert!(out.len() < raw.len(), "{codec} did not compress");
    out
}

fn v2_compressor(codec: &str) -> serde_json::Value {
    match codec {
        "blosc" => json!({"id": "blosc", "cname": "zlib", "clevel": 5, "shuffle": 0}),
        "zstd" => json!({"id": "zstd", "level": 1}),
        "gzip" => json!({"id": "gzip", "level": 5}),
        _ => unreachable!(),
    }
}

fn v3_codecs(codec: &str) -> serde_json::Value {
    let comp = match codec {
        "blosc" => json!({"name": "blosc", "configuration": {"typesize": 2, "cname": "zlib", "clevel": 5, "shuffle": "noshuffle", "blocksize": 0}}),
        "zstd" => json!({"name": "zstd", "configuration": {"level": 1}}),
        "gzip" => json!({"name": "gzip", "configuration": {"level": 5}}),
        _ => unreachable!(),
    };
    json!([{"name": "bytes", "configuration": {"endian": "little"}}, comp])
}

fn main() {
    let root = Path::new("js/tests/fixtures/virtual-zarr");
    let ([t0, t1, t2, _], expected_main) = make_grid(10, 201);
    let ([a0, a1, a2, _], expected_alt) = make_grid(25, 222);

    // 1. Kerchunk v1 with external metadata (.zarray ranged, .zattrs whole) for blosc/zstd/gzip
    let kc_dir = root.join("kerchunk-external");
    let mut meta_bin = vec![0u8; 16];
    let mut chunks_bin = vec![0u8; 32];
    let mut refs = serde_json::Map::new();
    refs.insert(".zgroup".into(), json!(r#"{"zarr_format":2}"#));
    write_file(
        &kc_dir.join("attrs.json"),
        br#"{"_ARRAY_DIMENSIONS":["y","x"]}"#,
    );

    for codec in ["blosc", "zstd", "gzip"] {
        let zarray = json!({
            "zarr_format": 2,
            "shape": [16, 16],
            "chunks": [8, 8],
            "dtype": "<u2",
            "order": "C",
            "filters": null,
            "compressor": v2_compressor(codec),
            "fill_value": 201
        })
        .to_string();
        let meta_off = meta_bin.len();
        meta_bin.extend_from_slice(zarray.as_bytes());

        let c0 = encode_codec(codec, &to_le_bytes(&t0));
        let c1 = encode_codec(codec, &to_le_bytes(&t1));
        let c2 = encode_codec(codec, &to_le_bytes(&t2));
        let c0_off = chunks_bin.len();
        chunks_bin.extend_from_slice(&c0);
        write_file(&kc_dir.join(format!("whole_{codec}.bin")), &c1);

        refs.insert(
            format!("{codec}/.zarray"),
            json!(["meta.bin", meta_off, zarray.len()]),
        );
        refs.insert(format!("{codec}/.zattrs"), json!(["attrs.json"]));
        refs.insert(
            format!("{codec}/0.0"),
            json!(["chunks.bin", c0_off, c0.len()]),
        );
        refs.insert(
            format!("{codec}/0.1"),
            json!([format!("whole_{codec}.bin")]),
        );
        refs.insert(
            format!("{codec}/1.0"),
            json!(format!("base64:{}", base64_encode(&c2))),
        );
    }
    write_file(&kc_dir.join("meta.bin"), &meta_bin);
    write_file(&kc_dir.join("chunks.bin"), &chunks_bin);
    write_file(
        &kc_dir.join("manifest.json"),
        serde_json::to_string_pretty(&json!({"version": 1, "refs": refs}))
            .unwrap()
            .as_bytes(),
    );

    // 2. Shared helper to build an Icechunk v1 or v2 repo with main + alt snapshots
    let build_icechunk = |dir_name: &str, spec_ver: u8, id_base: u8| -> (String, String, String, String) {
        let dir = root.join(dir_name);
        let snap_main_id = [id_base; 12];
        let snap_alt_id = [id_base + 1; 12];
        let man_top_id = [id_base + 2; 12];
        let man_bot_id = [id_base + 3; 12];
        let man_alt_id = [id_base + 4; 12];
        let snap_main_str = encode_crockford(&snap_main_id);
        let snap_alt_str = encode_crockford(&snap_alt_id);
        let man_top_str = encode_crockford(&man_top_id);
        let man_bot_str = encode_crockford(&man_bot_id);
        let man_alt_str = encode_crockford(&man_alt_id);

        let mut ext_bin = vec![0u8; 16];
        let mut main_specs = Vec::new();
        let mut alt_specs = Vec::new();
        let mut top_entries: Vec<([u8; 8], Vec<IcechunkTestChunk>)> = Vec::new();
        let mut bot_entries: Vec<([u8; 8], Vec<IcechunkTestChunk>)> = Vec::new();
        let mut alt_entries: Vec<([u8; 8], Vec<IcechunkTestChunk>)> = Vec::new();

        for (ci, codec) in ["blosc", "zstd", "gzip"].iter().enumerate() {
            let node_id = [id_base + 10 + ci as u8; 8];
            let native_main_id = [id_base + 20 + ci as u8; 12];
            let native_alt_id = [id_base + 30 + ci as u8; 12];

            let c0 = encode_codec(codec, &to_le_bytes(&t0));
            let c1 = encode_codec(codec, &to_le_bytes(&t1));
            let c2 = encode_codec(codec, &to_le_bytes(&t2));
            write_file(
                &dir.join(format!("chunks/{}", encode_crockford(&native_main_id))),
                &c0,
            );
            let ext_off = ext_bin.len() as u64;
            ext_bin.extend_from_slice(&c1);

            let ac0 = encode_codec(codec, &to_le_bytes(&a0));
            let ac1 = encode_codec(codec, &to_le_bytes(&a1));
            let ac2 = encode_codec(codec, &to_le_bytes(&a2));
            write_file(
                &dir.join(format!("chunks/{}", encode_crockford(&native_alt_id))),
                &ac0,
            );
            let aext_off = ext_bin.len() as u64;
            ext_bin.extend_from_slice(&ac1);

            let make_zarr = |fill: u16| {
                json!({
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [16, 16],
                    "data_type": "uint16",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                    "fill_value": fill,
                    "codecs": v3_codecs(codec),
                    "dimension_names": ["y", "x"]
                })
                .to_string()
                .into_bytes()
            };

            main_specs.push(IcechunkArraySpec {
                node_id,
                path: format!("/{codec}"),
                zarr_json: make_zarr(201),
                shape: vec![(16, 2), (16, 2)],
                dim_names: vec!["y".into(), "x".into()],
                manifests: vec![
                    (man_top_id, vec![(0, 1), (0, 2)]),
                    (man_bot_id, vec![(1, 2), (0, 2)]),
                ],
            });
            alt_specs.push(IcechunkArraySpec {
                node_id,
                path: format!("/{codec}"),
                zarr_json: make_zarr(222),
                shape: vec![(16, 2), (16, 2)],
                dim_names: vec!["y".into(), "x".into()],
                manifests: vec![(man_alt_id, vec![(0, 2), (0, 2)])],
            });

            let ext_url = format!("https://tiles.test/ext/{dir_name}.bin");
            top_entries.push((
                node_id,
                vec![
                    IcechunkTestChunk::Native(vec![0, 0], native_main_id, 0, c0.len() as u64),
                    IcechunkTestChunk::VirtualChecked(
                        vec![0, 1],
                        ext_url.clone(),
                        ext_off,
                        c1.len() as u64,
                        IcechunkTestChecksum::Etag("\"ext-ok\"".into()),
                    ),
                ],
            ));
            bot_entries.push((
                node_id,
                vec![IcechunkTestChunk::Inline(vec![1, 0], c2)],
            ));
            alt_entries.push((
                node_id,
                vec![
                    IcechunkTestChunk::Native(vec![0, 0], native_alt_id, 0, ac0.len() as u64),
                    IcechunkTestChunk::VirtualChecked(
                        vec![0, 1],
                        ext_url,
                        aext_off,
                        ac1.len() as u64,
                        IcechunkTestChecksum::LastModified(1_700_000_000),
                    ),
                    IcechunkTestChunk::Inline(vec![1, 0], ac2),
                ],
            ));
        }

        write_file(&root.join(format!("ext/{dir_name}.bin")), &ext_bin);

        let top_refs: Vec<([u8; 8], &[IcechunkTestChunk])> =
            top_entries.iter().map(|(n, c)| (*n, c.as_slice())).collect();
        let bot_refs: Vec<([u8; 8], &[IcechunkTestChunk])> =
            bot_entries.iter().map(|(n, c)| (*n, c.as_slice())).collect();
        let alt_refs: Vec<([u8; 8], &[IcechunkTestChunk])> =
            alt_entries.iter().map(|(n, c)| (*n, c.as_slice())).collect();

        write_file(
            &dir.join(format!("manifests/{man_top_str}")),
            &build_icechunk_manifest_versioned(
                spec_ver,
                man_top_id,
                &top_refs,
                &IcechunkManifestExtras::default(),
            ),
        );
        write_file(
            &dir.join(format!("manifests/{man_bot_str}")),
            &build_icechunk_manifest_versioned(
                spec_ver,
                man_bot_id,
                &bot_refs,
                &IcechunkManifestExtras::default(),
            ),
        );
        write_file(
            &dir.join(format!("manifests/{man_alt_str}")),
            &build_icechunk_manifest_versioned(
                spec_ver,
                man_alt_id,
                &alt_refs,
                &IcechunkManifestExtras::default(),
            ),
        );
        write_file(
            &dir.join(format!("snapshots/{snap_main_str}")),
            &build_icechunk_snapshot_versioned(
                spec_ver,
                snap_main_id,
                br#"{"zarr_format":3,"node_type":"group"}"#,
                &main_specs,
            ),
        );
        write_file(
            &dir.join(format!("snapshots/{snap_alt_str}")),
            &build_icechunk_snapshot_versioned(
                spec_ver,
                snap_alt_id,
                br#"{"zarr_format":3,"node_type":"group"}"#,
                &alt_specs,
            ),
        );

        if spec_ver == 1 {
            write_file(
                &dir.join("refs/branch.main/ref.json"),
                format!(r#"{{"snapshot":"{snap_main_str}"}}"#).as_bytes(),
            );
            write_file(
                &dir.join("refs/tag.release-1/ref.json"),
                format!(r#"{{"snapshot":"{snap_alt_str}"}}"#).as_bytes(),
            );
            write_file(
                &dir.join("config.yaml"),
                b"virtual_chunk_containers:\n  ext:\n    url_prefix: https://tiles.test/ext/\n    store:\n      http: {}\n",
            );
        } else {
            let repo = build_icechunk_repo_v2_with(&IcechunkRepoV2Spec {
                snaps: &[snap_main_id, snap_alt_id],
                branches: &[("main", 0), ("alt", 1)],
                tags: &[("release-2", 1)],
                virtual_chunk_containers: Some(&["https://tiles.test/ext/"]),
            });
            write_file(&dir.join("repo"), &repo);
        }
        (snap_main_str, snap_alt_str, man_top_str, man_bot_str)
    };

    let (v1_main, v1_alt, v1_top, v1_bot) = build_icechunk("icechunk-v1", 1, 40);
    let (v2_main, v2_alt, v2_top, v2_bot) = build_icechunk("icechunk-v2", 2, 80);

    let expected = json!({
        "width": 16,
        "height": 16,
        "main": expected_main,
        "alt": expected_alt,
        "icechunk_v1": {
            "main_snapshot": v1_main,
            "alt_snapshot": v1_alt,
            "man_top": v1_top,
            "man_bot": v1_bot,
        },
        "icechunk_v2": {
            "main_snapshot": v2_main,
            "alt_snapshot": v2_alt,
            "man_top": v2_top,
            "man_bot": v2_bot,
        }
    });
    write_file(
        &root.join("expected.json"),
        serde_json::to_string_pretty(&expected).unwrap().as_bytes(),
    );
    println!("Generated virtual-Zarr fixtures in {}", root.display());
}
