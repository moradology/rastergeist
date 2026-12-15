use super::*;
use crate::{BlockLocation, ObjectId, SampleLayout, StreamBlockDecoder, crc32c};
use serde_json::{Value, json};
use std::{collections::BTreeMap, io::Write};

fn array() -> Value {
    json!({
        "zarr_format":3,"node_type":"array","shape":[3,8,16],
        "dimension_names":["band","y","x"],"data_type":"uint16",
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,8,8]}},
        "chunk_key_encoding":{"name":"default"},"fill_value":7,
        "codecs":[{"name":"sharding_indexed","configuration":{
            "chunk_shape":[2,4,4],"codecs":[{"name":"bytes","configuration":{"endian":"big"}}],
            "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}],
            "index_location":"end"
        }}],"attributes":{"proj:epsg":3857,"bounds":[10.,20.,26.,28.],"_FillValue":65535}
    })
}
fn parse(doc: &Value) -> ZarrIndex {
    ZarrIndex::parse(&serde_json::to_vec(doc).unwrap()).unwrap()
}

fn shard_bytes(at_start: bool) -> Vec<u8> {
    let mut index = Vec::new();
    for i in 0..8u64 {
        let (off, len) = if i == 4 {
            (u64::MAX, u64::MAX)
        } else {
            (if at_start { 132 } else { 0 } + i * 64, 64)
        };
        index.extend(off.to_le_bytes());
        index.extend(len.to_le_bytes());
    }
    index.extend(crc32c(&index).to_le_bytes());
    index
}

#[test]
fn checked_index_geometry_and_plane_groups() {
    for at_start in [true, false] {
        let mut doc = array();
        if at_start {
            doc["codecs"][0]["configuration"]["index_location"] = "start".into();
        }
        let mut z = parse(&doc);
        let object = ObjectId(2);
        let key = "c/0/0/1";
        let spec = z.block_spec(0, 0, None).unwrap();
        assert_eq!(spec.layout, SampleLayout::PlaneSequential { planes: 2 });
        assert_eq!(spec.nodata, Some(65535.));
        assert_eq!(z.levels()[0].pixel_to_crs.forward(0., 0.), (10., 28.));
        assert_eq!(z.object_key(object).as_deref(), Some(key));
        assert_eq!(z.object_for_key(key), Some(object));
        assert_eq!(z.plane_for(0, 2), Some(0));
        // Eight spatial chunks per band. Band one shares the first physical chunk.
        assert_eq!(
            z.locate(0, 0, 0, 1).map(|b| (b.block_idx, b.band_offset)),
            Some((0, 1))
        );
        assert_eq!(
            z.locate(0, 0, 0, 2).map(|b| (b.block_idx, b.band_offset)),
            Some((8, 0))
        );
        let idx = z.block(0, 2, 0, 2).unwrap();
        assert_eq!(
            idx,
            (
                10,
                BlockLocation::Unresolved {
                    object,
                    shard_key: key.to_string()
                }
            )
        );
        let mut bytes = shard_bytes(at_start);
        let size = 512 + 132;
        let range = z.index_range(object, size).unwrap();
        assert_eq!(range, if at_start { 0..132 } else { 512..644 });
        let mut bad = bytes.clone();
        bad[8] = 53;
        assert!(z.install_shard(object, size, &bad).is_err());
        assert!(!z.install_dense_shard(object, size, &bytes).unwrap());
        assert_eq!(z.block(0, 2, 0, 2).unwrap(), idx);
        z.install_shard(object, size, &bytes).unwrap();
        assert_eq!(
            z.block(0, 2, 0, 2).unwrap().1,
            BlockLocation::Fill { value: Some(7.) }
        );
        assert_eq!(
            z.block(0, 3, 1, 0).unwrap().1,
            BlockLocation::Data {
                object,
                offset: 3 * 64 + if at_start { 132 } else { 0 },
                len: 64
            }
        );
        bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        let checksum = crc32c(&bytes[..128]).to_le_bytes();
        bytes[128..].copy_from_slice(&checksum);
        assert!(z.install_shard(object, size, &bytes).is_err());
        z.mark_missing(object).unwrap();
        assert_eq!(
            z.block(0, 3, 1, 0).unwrap().1,
            BlockLocation::Fill { value: Some(7.) }
        );
    }
}

#[test]
fn grids_transpose_and_escaping_paths_are_rejected() {
    let mut v = array();
    v["shape"] = json!([3, 999999, 999999]);
    assert!(ZarrIndex::parse(v.to_string().as_bytes()).is_err());
    let mut v = array();
    v["codecs"][0]["configuration"]["codecs"][0]["name"] = "transpose".into();
    assert!(ZarrIndex::parse(v.to_string().as_bytes()).is_err());
    let group = json!({"zarr_format":3,"node_type":"group","attributes":{"multiscales":[{"datasets":[{"path":"../outside"}]}]}});
    assert!(ZarrIndex::dataset_paths(group.to_string().as_bytes()).is_err());
}

#[test]
fn multiscales_group_scopes_keys_and_inherits_crs() {
    let group = json!({"zarr_format":3,"node_type":"group","attributes":{"proj:epsg":3857,"bounds":[0,0,16,8],"multiscales":[{"datasets":[{"path":"s0"},{"path":"s1"}]}]}});
    let mut v = array();
    v["attributes"] = json!({});
    v["chunk_key_encoding"] = json!({"name":"v2"});
    let mut levels = BTreeMap::from([("s0".into(), v.to_string().into_bytes())]);
    v["shape"] = json!([3, 4, 8]);
    levels.insert("s1".into(), v.to_string().into_bytes());
    let z = ZarrIndex::multiscale(group.to_string().as_bytes(), &levels).unwrap();
    assert_eq!(z.epsg(), Some(3857));
    assert_eq!(z.levels()[1].pixel_to_crs.forward(8., 4.), (16., 0.));
    assert_eq!(z.object_key(ObjectId(3)).as_deref(), Some("s1/0.0.0"));
    assert_eq!(z.object_for_key("s1/0.0.0"), Some(ObjectId(3)));
}

#[test]
fn corrupt_chunk_never_publishes_rows_and_compressed_payloads_check_size() {
    let data = (0u16..32).flat_map(u16::to_be_bytes).collect::<Vec<_>>();
    for compression in ["bytes", "gzip", "zstd"] {
        let mut doc = array();
        let chain = &mut doc["codecs"][0]["configuration"]["codecs"];
        let raw = match compression {
            "bytes" => data.clone(),
            "gzip" => {
                let mut writer = flate2::write::GzEncoder::new(Vec::new(), Default::default());
                writer.write_all(&data).unwrap();
                writer.finish().unwrap()
            }
            _ => zstd::stream::encode_all(&data[..], 1).unwrap(),
        };
        if compression != "bytes" {
            chain
                .as_array_mut()
                .unwrap()
                .push(json!({"name":compression}));
        }
        chain.as_array_mut().unwrap().push(json!({"name":"crc32c"}));
        let spec = parse(&doc).block_spec(0, 0, None).unwrap();
        let mut payload = raw;
        payload.extend(crc32c(&payload).to_le_bytes());
        let decode = |width| {
            let mut d = StreamBlockDecoder::new(crate::BlockSpec { width, ..spec })?;
            d.push_bytes(&payload)?;
            d.finish()
        };
        assert_eq!(decode(spec.width).unwrap().buf, data);
        assert!(decode(spec.width - 1).is_err());
        assert!(decode(spec.width + 1).is_err());
        let mut decoder = StreamBlockDecoder::new(spec).unwrap();
        *payload.last_mut().unwrap() ^= 1;
        for part in payload.chunks(3) {
            assert_eq!(decoder.push_bytes(part).unwrap(), 0);
        }
        assert!(decoder.finish_in_place().is_err());
        assert_eq!(decoder.watermark(), 0);
    }
}

#[test]
fn geozarr_layout_and_ngff_coordinate_transforms_compose_in_index_order() {
    let group = json!({"zarr_format":3,"node_type":"group","attributes":{"proj:code":"EPSG:4326",
        "multiscales":{"axes":["band","y","x"],"layout":[{"asset":"overview","coordinateTransformations":[
            {"type":"scale","scale":[1,2,3]},{"type":"translation","translation":[0,10,20]}]}],
            "coordinateTransformations":[{"type":"scale","scale":[1,-2,2]}]}}});
    let mut v = array();
    v["attributes"] = json!({});
    let levels = BTreeMap::from([("overview".into(), v.to_string().into_bytes())]);
    let z = ZarrIndex::multiscale(group.to_string().as_bytes(), &levels).unwrap();
    let a = z.levels()[0].pixel_to_crs;
    assert_eq!(a.forward(0.5, 0.5), (40., -20.));
    assert_eq!(a.forward(1.5, 1.5), (46., -24.));
    assert_eq!(z.epsg(), Some(4326));
}

#[test]
fn billion_chunk_geometry_resolves_the_last_key_without_dense_tile_tables() {
    let mut doc = array();
    doc["shape"] = json!([2, 131072, 131072]);
    let z = parse(&doc);
    let logical = z.locate(0, 32767, 32767, 1).unwrap().block_idx;
    assert_eq!(logical, (1 << 30) - 1);
    let (_, BlockLocation::Unresolved { shard_key, object }) = z.block(0, 32767, 32767, 1).unwrap()
    else {
        panic!("unresolved")
    };
    assert_eq!(shard_key, "c/0/16383/16383");
    assert_eq!(z.object_for_key(&shard_key), Some(object));
}

#[test]
fn invalid_numeric_fill_is_never_published_as_zero() {
    let mut v = array();
    for bad in [
        Value::Null,
        json!(65536),
        json!(-1),
        json!(0.5),
        json!("NaN"),
        json!({}),
        json!([]),
    ] {
        v["fill_value"] = bad;
        assert!(ZarrIndex::parse(v.to_string().as_bytes()).is_err());
    }
    v.as_object_mut().unwrap().remove("fill_value");
    assert!(ZarrIndex::parse(v.to_string().as_bytes()).is_err());
}

#[test]
fn zarr_zstd_enforces_forwarded_window_limit() {
    let mut doc = array();
    doc["shape"] = json!([1, 64, 64]);
    doc["chunk_grid"]["configuration"]["chunk_shape"] = json!([1, 64, 64]);
    doc["data_type"] = json!("uint8");
    doc["codecs"] = json!([
        {"name": "bytes", "configuration": {"endian": "little"}},
        {"name": "zstd"}
    ]);
    let spec = parse(&doc).block_spec(0, 0, None).unwrap();
    let payload = zstd::stream::encode_all(&vec![0u8; 4096][..], 1).unwrap();

    let mut limited = StreamBlockDecoder::new(spec).unwrap();
    limited.set_zstd_window_limit(512);
    assert!(matches!(
        limited.push_bytes(&payload),
        Err(crate::FormatError::ZstdDecode(_))
    ));

    let mut allowed = StreamBlockDecoder::new(spec).unwrap();
    allowed.set_zstd_window_limit(1 << 20);
    allowed.push_bytes(&payload).unwrap();
    assert_eq!(allowed.finish().unwrap().buf.len(), 4096);
}

// --- Blosc 1.x container builders for streaming tests ---

fn forward_shuffle(src: &[u8], typesize: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    let nelem = src.len() / typesize;
    for i in 0..nelem {
        for b in 0..typesize {
            dst[b * nelem + i] = src[i * typesize + b];
        }
    }
    let rem_start = nelem * typesize;
    dst[rem_start..].copy_from_slice(&src[rem_start..]);
    dst
}

fn forward_bitshuffle(src: &[u8], typesize: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    let nbits = typesize * 8;
    let total_elems = src.len() / typesize;
    let groups = total_elems / 8;
    let bytes_per_bit = groups;
    for g in 0..groups {
        for bit in 0..nbits {
            let byte_in_elem = bit / 8;
            let bit_in_byte = bit % 8;
            let mut packed = 0u8;
            for e in 0..8 {
                let elem_idx = g * 8 + e;
                let b = src[elem_idx * typesize + byte_in_elem];
                packed |= ((b >> bit_in_byte) & 1) << e;
            }
            dst[bit * bytes_per_bit + g] = packed;
        }
    }
    let rem_start = groups * 8 * typesize;
    dst[rem_start..].copy_from_slice(&src[rem_start..]);
    dst
}

fn encode_blosclz_literals(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in src.chunks(32) {
        out.push((chunk.len() - 1) as u8);
        out.extend_from_slice(chunk);
    }
    out
}

fn encode_lz4_literals(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if src.len() < 15 {
        out.push((src.len() as u8) << 4);
    } else {
        out.push(0xF0);
        let mut rem = src.len() - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(src);
    out
}

fn build_blosc_chunk(
    raw: &[u8],
    typesize: u8,
    blocksize: usize,
    comp_code: u8,
    filter_flag: u8,
    reverse_block_order: bool,
) -> Vec<u8> {
    let nbytes = raw.len();
    let nblocks = nbytes.div_ceil(blocksize);
    // Use non-split (0x10) so each block is a single compressed stream.
    let flags = (comp_code << 5) | 0x10 | filter_flag;
    let mut blocks: Vec<Vec<u8>> = Vec::with_capacity(nblocks);
    for block in raw.chunks(blocksize) {
        let filtered = if filter_flag == 0x01 && typesize > 1 {
            forward_shuffle(block, usize::from(typesize))
        } else if filter_flag == 0x04 {
            forward_bitshuffle(block, usize::from(typesize))
        } else {
            block.to_vec()
        };
        let compressed = match comp_code {
            0 => encode_blosclz_literals(&filtered),
            1 => encode_lz4_literals(&filtered),
            3 => {
                let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
                enc.write_all(&filtered).unwrap();
                enc.finish().unwrap()
            }
            4 => zstd::bulk::compress(&filtered, 1).unwrap(),
            _ => unreachable!(),
        };
        let mut b = Vec::with_capacity(4 + compressed.len());
        // If compressed is not smaller than uncompressed, store raw (csize == block.len()).
        if compressed.len() < filtered.len() {
            b.extend_from_slice(&(compressed.len() as i32).to_le_bytes());
            b.extend_from_slice(&compressed);
        } else {
            b.extend_from_slice(&(filtered.len() as i32).to_le_bytes());
            b.extend_from_slice(&filtered);
        }
        blocks.push(b);
    }
    let table_end = 16 + 4 * nblocks;
    let mut offsets = vec![0i32; nblocks];
    let mut payload = Vec::new();
    let order: Vec<usize> = if reverse_block_order {
        (0..nblocks).rev().collect()
    } else {
        (0..nblocks).collect()
    };
    for j in order {
        offsets[j] = (table_end + payload.len()) as i32;
        payload.extend_from_slice(&blocks[j]);
    }
    let cbytes = (table_end + payload.len()) as u32;
    let mut out = Vec::with_capacity(cbytes as usize);
    out.extend_from_slice(&[2, 1, flags, typesize]);
    out.extend_from_slice(&(nbytes as u32).to_le_bytes());
    out.extend_from_slice(&(blocksize as u32).to_le_bytes());
    out.extend_from_slice(&cbytes.to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&payload);
    out
}

#[test]
fn zarr_v3_and_v2_blosc_codecs_stream_blocks_with_monotone_watermarks() {
    // 16x16 uint16 = 512 bytes (32 bytes/row), split into 4 Blosc blocks of 128 bytes (4 rows each).
    let data: Vec<u8> = (0u16..256)
        .map(|i| i.wrapping_mul(37).wrapping_add(5))
        .flat_map(u16::to_le_bytes)
        .collect();

    let v3_doc = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [16, 16],
        "dimension_names": ["y", "x"],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [16, 16]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "blosc", "configuration": {"cname": "zstd", "clevel": 1, "shuffle": "shuffle", "typesize": 2}}
        ]
    });
    let v3_spec = parse(&v3_doc).block_spec(0, 0, None).unwrap();
    assert_eq!(
        match v3_spec.encoding {
            crate::BlockEncoding::Chunk(params) => params.compression,
            _ => panic!(),
        },
        ChunkCompression::Blosc
    );

    let v2_doc = json!({
        "zarr_format": 2,
        "shape": [16, 16],
        "chunks": [16, 16],
        "dtype": "<u2",
        "order": "C",
        "filters": null,
        "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1},
        "fill_value": 0
    });
    let v2_spec = parse(&v2_doc).block_spec(0, 0, None).unwrap();
    assert_eq!(
        match v2_spec.encoding {
            crate::BlockEncoding::Chunk(params) => params.compression,
            _ => panic!(),
        },
        ChunkCompression::Blosc
    );

    // Exercise blosclz (0), lz4 (1), zlib (3), zstd (4) x none (0), shuffle (1), bitshuffle (4)
    for comp in [0u8, 1, 3, 4] {
        for filter in [0x00u8, 0x01, 0x04] {
            for &reverse in &[false, true] {
                let chunk = build_blosc_chunk(&data, 2, 128, comp, filter, reverse);
                for &spec in &[v3_spec, v2_spec] {
                    let mut dec = StreamBlockDecoder::new(spec).unwrap();
                    let mut prev_wm = 0u32;
                    let mut saw_partial_progress = false;
                    for piece in chunk.chunks(11) {
                        let wm = dec.push_bytes(piece).unwrap();
                        assert!(wm >= prev_wm, "watermark must be monotone");
                        if wm > 0 && wm < 16 {
                            saw_partial_progress = true;
                        }
                        prev_wm = wm;
                    }
                    if !reverse {
                        assert!(
                            saw_partial_progress,
                            "ordered multi-block Blosc (comp={comp}, filter={filter}) should advance rows before EOF"
                        );
                    }
                    let decoded = dec.finish().unwrap();
                    assert_eq!(decoded.buf, data);
                }
            }
        }
    }
}

#[test]
fn zarr_blosc_crc32c_outer_and_inner_and_corruption_rejection() {
    let data: Vec<u8> = (0u16..64).flat_map(u16::to_le_bytes).collect();

    // Outer CRC32C: [bytes, blosc, crc32c]
    let outer_doc = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8, 8],
        "dimension_names": ["y", "x"],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "blosc"},
            {"name": "crc32c"}
        ]
    });
    let outer_spec = parse(&outer_doc).block_spec(0, 0, None).unwrap();
    let mut outer_payload = build_blosc_chunk(&data, 2, 64, 3, 0x01, false);
    outer_payload.extend_from_slice(&crc32c(&outer_payload).to_le_bytes());

    let mut dec = StreamBlockDecoder::new(outer_spec).unwrap();
    for piece in outer_payload.chunks(5) {
        assert_eq!(dec.push_bytes(piece).unwrap(), 0);
    }
    assert_eq!(dec.finish().unwrap().buf, data);

    // Corrupt CRC32C trailer must fail and never publish rows
    let mut bad_crc = outer_payload.clone();
    *bad_crc.last_mut().unwrap() ^= 0x80;
    let mut dec = StreamBlockDecoder::new(outer_spec).unwrap();
    dec.push_bytes(&bad_crc).unwrap();
    assert!(dec.finish_in_place().is_err());
    assert_eq!(dec.watermark(), 0);

    // Inner CRC32C: [bytes, crc32c, blosc]
    let inner_doc = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8, 8],
        "dimension_names": ["y", "x"],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "crc32c"},
            {"name": "blosc"}
        ]
    });
    let inner_spec = parse(&inner_doc).block_spec(0, 0, None).unwrap();
    let mut with_inner_crc = data.clone();
    with_inner_crc.extend_from_slice(&crc32c(&data).to_le_bytes());
    let inner_payload = build_blosc_chunk(&with_inner_crc, 1, 66, 4, 0x00, false);

    let mut dec = StreamBlockDecoder::new(inner_spec).unwrap();
    for piece in inner_payload.chunks(7) {
        assert_eq!(dec.push_bytes(piece).unwrap(), 0);
    }
    assert_eq!(dec.finish().unwrap().buf, data);

    // Truncated Blosc stream rejected
    let plain_doc = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8, 8],
        "dimension_names": ["y", "x"],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "blosc"}
        ]
    });
    let plain_spec = parse(&plain_doc).block_spec(0, 0, None).unwrap();
    let valid = build_blosc_chunk(&data, 2, 64, 4, 0x01, false);
    let mut trunc = StreamBlockDecoder::new(plain_spec).unwrap();
    trunc.push_bytes(&valid[..valid.len() - 1]).unwrap();
    assert!(trunc.finish().is_err());

    // Trailing bytes rejected
    let mut trailing = valid.clone();
    trailing.push(0xFF);
    let mut dec = StreamBlockDecoder::new(plain_spec).unwrap();
    assert!(dec.push_bytes(&trailing).is_err());

    // Working-memory budget enforcement -> BloscWorkingBudget (maps to NeedsLocal in rg-decode)
    let mut limited = StreamBlockDecoder::new(plain_spec).unwrap();
    limited.set_blosc_working_limit(16);
    let err = limited.push_bytes(&valid).unwrap_err();
    assert!(err.exceeded_blosc_budget().is_some());

    let mut allowed = StreamBlockDecoder::new(plain_spec).unwrap();
    allowed.set_blosc_working_limit(1 << 20);
    allowed.push_bytes(&valid).unwrap();
    assert_eq!(allowed.finish().unwrap().buf, data);

    // Non-monotone (reversed) block offsets are rejected under a working limit,
    // while accepted when unbounded.
    let reversed = build_blosc_chunk(&data, 2, 64, 4, 0x01, true);
    let mut budgeted_rev = StreamBlockDecoder::new(plain_spec).unwrap();
    budgeted_rev.set_blosc_working_limit(1 << 20);
    let rev_err = budgeted_rev.push_bytes(&reversed).unwrap_err();
    assert!(rev_err.exceeded_blosc_budget().is_some());

    let mut unbounded_rev = StreamBlockDecoder::new(plain_spec).unwrap();
    unbounded_rev.push_bytes(&reversed).unwrap();
    assert_eq!(unbounded_rev.finish().unwrap().buf, data);

    // Malformed Zarr v2 filters (non-array) and dimension_separator (non-string) are rejected.
    let mut bad_filters = json!({
        "zarr_format": 2,
        "shape": [8, 8],
        "chunks": [8, 8],
        "dtype": "|u1",
        "order": "C",
        "filters": "invalid",
        "compressor": null,
        "fill_value": 0
    });
    assert!(ZarrIndex::parse(bad_filters.to_string().as_bytes()).is_err());
    bad_filters["filters"] = Value::Null;
    bad_filters["dimension_separator"] = json!(123);
    assert!(ZarrIndex::parse(bad_filters.to_string().as_bytes()).is_err());
}

#[test]
fn eight_mib_blosc_block_decodes_without_a_second_output_allocation() {
    let spec = parse(&json!({
        "zarr_format": 2, "shape": [2048, 4096], "chunks": [2048, 4096],
        "dtype": "|u1", "order": "C", "filters": null, "fill_value": 0,
        "compressor": {"id":"blosc", "cname":"zstd", "clevel":1, "shuffle":0}
    }))
    .block_spec(0, 0, None)
    .unwrap();
    let data = vec![42; 8 << 20];
    let chunk = build_blosc_chunk(&data, 1, data.len(), 4, 0, false);
    for fragment in [chunk.len(), 7] {
        let mut dec = StreamBlockDecoder::new(spec).unwrap();
        let mut peak = 0;
        for part in chunk.chunks(fragment) {
            dec.push_bytes(part).unwrap();
            peak = peak.max(dec.blosc_heap_bytes());
        }
        assert_eq!(dec.finish().unwrap().buf, data);
        assert!(
            peak < 1 << 20,
            "additional decoder heap peaked at {peak} bytes"
        );
    }
}
