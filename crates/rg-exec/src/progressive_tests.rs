//! Unit tests for 2-wave progressive top-first mosaic scene admission (#186 Part 2).
use super::*;
use rg_expr::{Expr, Program};
use rg_mosaic::MosaicScene;
use rg_plan::Camera3857;
use std::collections::{BTreeMap, BTreeSet};

/// Build a minimal valid uncompressed 16x16 Uint8 tiled GeoTIFF in EPSG:3857
/// covering `bounds = [min_x, min_y, max_x, max_y]`, with all 256 pixels set to `fill`.
fn build_test_geotiff(bounds: [f64; 4], fill: u8) -> Vec<u8> {
    const SIDE: u32 = 16;
    const TILE_BYTES: u32 = SIDE * SIDE;
    let [min_x, min_y, max_x, max_y] = bounds;
    let sx = (max_x - min_x) / f64::from(SIDE);
    let sy = (max_y - min_y) / f64::from(SIDE);

    let mut buf = Vec::new();
    // Classic little-endian TIFF header: "II", 42, IFD offset = 8.
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    // 14 IFD entries (sorted by tag ascending).
    const NUM_ENTRIES: u16 = 14;
    let ifd_size = 2 + usize::from(NUM_ENTRIES) * 12 + 4;
    let extra_start = 8 + ifd_size;

    // Extra data payloads placed right after the IFD:
    // 1. ModelPixelScaleTag (33550): 3 * f64 = 24 bytes
    let scale_off = extra_start as u32;
    // 2. ModelTiepointTag (33922): 6 * f64 = 48 bytes
    let tiepoint_off = scale_off + 24;
    // 3. GeoKeyDirectoryTag (34735): 16 * u16 = 32 bytes
    //    Header: (1, 1, 0, 3 keys)
    //    Key 1024 (GTModelTypeGeoKey): 0, 1, 1 (Projected)
    //    Key 1025 (GTRasterTypeGeoKey): 0, 1, 1 (PixelIsArea)
    //    Key 3072 (ProjectedCSTypeGeoKey): 0, 1, 3857 (EPSG:3857)
    let geokey_off = tiepoint_off + 48;
    // 4. Pixel tile data placed at offset 4096 (so header probe <= 4096 never overlaps pixels,
    //    or at least cleanly separated after extra data).
    let tile_off: u32 = 4096;

    buf.extend_from_slice(&NUM_ENTRIES.to_le_bytes());
    let mut push_entry = |tag: u16, ty: u16, count: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    // Type 3 = SHORT, 4 = LONG, 12 = DOUBLE
    push_entry(256, 4, 1, SIDE); // ImageWidth
    push_entry(257, 4, 1, SIDE); // ImageLength
    push_entry(258, 3, 1, 8); // BitsPerSample = 8
    push_entry(259, 3, 1, 1); // Compression = None
    push_entry(262, 3, 1, 1); // Photometric = MinIsBlack
    push_entry(277, 3, 1, 1); // SamplesPerPixel = 1
    push_entry(322, 4, 1, SIDE); // TileWidth
    push_entry(323, 4, 1, SIDE); // TileLength
    push_entry(324, 4, 1, tile_off); // TileOffsets (inline single LONG)
    push_entry(325, 4, 1, TILE_BYTES); // TileByteCounts (inline single LONG)
    push_entry(339, 3, 1, 1); // SampleFormat = Uint
    push_entry(33550, 12, 3, scale_off); // ModelPixelScaleTag
    push_entry(33922, 12, 6, tiepoint_off); // ModelTiepointTag
    push_entry(34735, 3, 16, geokey_off); // GeoKeyDirectoryTag
    buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

    debug_assert_eq!(buf.len(), extra_start);
    for v in [sx, sy, 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0, 0.0, 0.0, min_x, max_y, 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let geokeys: [u16; 16] = [
        1, 1, 0, 3, // header: version 1.1.0, 3 keys
        1024, 0, 1, 1, // GTModelTypeGeoKey = ModelTypeProjected
        1025, 0, 1, 1, // GTRasterTypeGeoKey = RasterPixelIsArea
        3072, 0, 1, 3857, // ProjectedCSTypeGeoKey = EPSG:3857
    ];
    for k in geokeys {
        buf.extend_from_slice(&k.to_le_bytes());
    }
    buf.resize(tile_off as usize, 0);
    buf.extend(std::iter::repeat_n(fill, TILE_BYTES as usize));
    buf
}

fn paged_engine(gpu_expr: bool) -> Engine {
    let mut cfg = Config {
        gpu_expr,
        max_inflight_fetches: 8,
        header_probe_bytes: 2048,
        ..Config::default()
    };
    cfg.streaming_band_rows = 16;
    let mut engine = Engine::new(cfg);
    engine.set_ledger_residency(true);
    engine.set_native_residency_cap(64 << 20);
    engine.set_paged_native(true, 4096);
    engine
}

/// Build `count` overlapping scenes across a `[0, 0, 256, 256]` camera.
/// Each scene covers a 16-unit-wide vertical strip shifted by 12 units (overlapping
/// its neighbors by 4 units) so both Wave 1 (topmost scenes) and Wave 2 (lower scenes)
/// contribute distinct visible pixels and overlap boundaries for exact analytics parity.
fn build_scenes(count: usize) -> (Camera3857, Vec<MosaicScene>, BTreeMap<SourceId, Vec<u8>>) {
    let camera = Camera3857 {
        bounds: [0.0, 0.0, 256.0, 256.0],
        width: 256,
        height: 256,
    };
    let mut scenes = Vec::with_capacity(count);
    let mut files = BTreeMap::new();
    for i in 0..count {
        let src = SourceId(100 + i as u32);
        let x0 = (i as f64) * 12.0;
        let bounds = [x0, 0.0, x0 + 16.0, 256.0];
        let fill = (10 + i * 5).min(250) as u8;
        files.insert(src, build_test_geotiff(bounds, fill));
        scenes.push(MosaicScene {
            inputs: vec![InputBinding::auto(src, 0)],
            bounds: Some(bounds),
        });
    }
    (camera, scenes, files)
}

fn deliver_fetch(
    engine: &mut Engine,
    files: &BTreeMap<SourceId, Vec<u8>>,
    id: FetchId,
    source: SourceId,
    offset: u64,
    len: u64,
) {
    let bytes = &files[&source];
    let start = (offset as usize).min(bytes.len());
    let end = (start.saturating_add(len as usize)).min(bytes.len());
    let slice = &bytes[start..end];
    engine
        .response_begin(
            id,
            &ResponseMeta {
                status: 206,
                content_range_start: Some(start as u64),
                content_range_end_inclusive: Some(end.saturating_sub(1) as u64),
                content_length: Some(slice.len() as u64),
                complete_length: Some(bytes.len() as u64),
                validator: Some(format!("\"v-{}\"", source.0)),
            },
        )
        .unwrap();
    engine.ingest_bytes(id, slice).unwrap();
    engine.fetch_end(id, Ok(()));
}

#[test]
fn progressive_wave1_emits_manifest_and_strips_before_wave2_headers_arrive() {
    let count = 20;
    let (camera, scenes, files) = build_scenes(count);
    let mut engine = paged_engine(true);
    let program = Program::compile(&Expr::band(0)).unwrap();
    engine.submit_native_mosaic_with_sketch(
        scenes,
        camera,
        program,
        BTreeMap::new(),
        true,
        Some((0.0, 255.0, 32)),
    );

    // Top 8 scenes are indices 12..20 -> SourceId(112..120).
    let wave1_sources: BTreeSet<SourceId> = (12..20).map(|i| SourceId(100 + i as u32)).collect();
    let mut held_wave2_headers: Vec<(FetchId, SourceId, u64, u64)> = Vec::new();
    let mut manifests = 0usize;
    let mut wave1_strips = 0usize;
    let mut wave1_pixel_sources = BTreeSet::new();
    let mut wave2_pixel_sources = BTreeSet::new();

    // Phase A: hold Wave 2 headers, deliver Wave 1 headers and Wave 1 pixel fetches.
    for _ in 0..500 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                if offset == 0 && !wave1_sources.contains(&source) {
                    held_wave2_headers.push((id, source, offset, len));
                } else {
                    if offset > 0 {
                        wave1_pixel_sources.insert(source);
                    }
                    deliver_fetch(&mut engine, &files, id, source, offset, len);
                }
            }
            Action::GpuLayer(_) | Action::NativeView(_) => {
                manifests += 1;
            }
            Action::NativeBandStrip { .. } | Action::NativeStrip { .. } => {
                wave1_strips += 1;
            }
            Action::Yield => {}
            Action::Idle => break,
            Action::Done { .. } => {
                panic!("query must not complete before Wave 2 headers arrive");
            }
            other => panic!("unexpected action in Wave 1: {other:?}"),
        }
    }

    assert_eq!(
        manifests, 1,
        "Wave 1 must emit its manifest while Wave 2 headers are held"
    );
    assert!(
        wave1_strips > 0,
        "Wave 1 must emit pixel strips before Wave 2 headers arrive"
    );
    assert!(
        !held_wave2_headers.is_empty(),
        "Wave 2 headers must have been dispatched concurrently and held"
    );
    assert!(
        wave1_pixel_sources.is_subset(&wave1_sources),
        "Wave 1 must only fetch pixels for Wave 1 top-K scenes"
    );

    // Phase B: release held Wave 2 headers and drive to completion.
    for (id, source, offset, len) in held_wave2_headers.drain(..) {
        deliver_fetch(&mut engine, &files, id, source, offset, len);
    }
    let mut done_stats = None;
    for _ in 0..1000 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                if offset > 0 {
                    wave2_pixel_sources.insert(source);
                }
                deliver_fetch(&mut engine, &files, id, source, offset, len);
            }
            Action::GpuLayer(_) | Action::NativeView(_) => {
                manifests += 1;
            }
            Action::NativeBandStrip { .. } | Action::NativeStrip { .. } | Action::Yield => {}
            Action::Done { stats, .. } => {
                done_stats = Some(stats);
                break;
            }
            Action::Idle => panic!("stalled before Done"),
            other => panic!("unexpected action in Wave 2: {other:?}"),
        }
    }

    assert_eq!(manifests, 2, "Wave 2 must emit the second (full) manifest");
    assert!(done_stats.is_some(), "query must complete after Wave 2");
    assert!(
        wave2_pixel_sources.is_disjoint(&wave1_pixel_sources),
        "Wave 2 must NOT re-fetch already-resident Wave 1 pixel tiles: overlap={:?}",
        wave2_pixel_sources
            .intersection(&wave1_pixel_sources)
            .collect::<Vec<_>>()
    );
}

#[test]
fn progressive_two_wave_matches_single_wave_analytics_and_painter_order_exactly() {
    for gpu_expr in [true, false] {
        let count = 20;
        let (camera, scenes, files) = build_scenes(count);
        let program = Program::compile(&Expr::band(0)).unwrap();
        let hist_spec = Some((0.0, 255.0, 32));

        // Run A: single-wave (all headers pre-registered -> unready == 0).
        let mut single = paged_engine(gpu_expr);
        for (&src, bytes) in &files {
            let idx = rg_format::parse_cog(bytes).unwrap();
            single.register_source_index(src, idx);
        }
        single.submit_native_mosaic_with_sketch(
            scenes.clone(),
            camera,
            program.clone(),
            BTreeMap::new(),
            true,
            hist_spec,
        );
        let mut single_manifests = 0usize;
        let single_stats = loop {
            match single.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => deliver_fetch(&mut single, &files, id, source, offset, len),
                Action::GpuLayer(_) | Action::NativeView(_) => single_manifests += 1,
                Action::NativeBandStrip { .. } | Action::NativeStrip { .. } | Action::Yield => {}
                Action::Done { stats, .. } => break stats,
                other => panic!("unexpected single-wave action (gpu_expr={gpu_expr}): {other:?}"),
            }
        };
        assert_eq!(single_manifests, 1, "warm mosaic must stay single-wave");

        // Run B: 2-wave progressive (cold headers).
        let mut prog = paged_engine(gpu_expr);
        prog.submit_native_mosaic_with_sketch(
            scenes,
            camera,
            program,
            BTreeMap::new(),
            true,
            hist_spec,
        );
        let mut prog_manifests = 0usize;
        let prog_stats = loop {
            match prog.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => deliver_fetch(&mut prog, &files, id, source, offset, len),
                Action::GpuLayer(_) | Action::NativeView(_) => prog_manifests += 1,
                Action::NativeBandStrip { .. } | Action::NativeStrip { .. } | Action::Yield => {}
                Action::Done { stats, .. } => break stats,
                other => panic!("unexpected 2-wave action (gpu_expr={gpu_expr}): {other:?}"),
            }
        };
        assert_eq!(
            prog_manifests, 2,
            "cold 20-scene mosaic must emit 2 manifests (gpu_expr={gpu_expr})"
        );

        // Exact parity on histogram and sketch.
        let h_a = single_stats.histogram.as_ref().expect("single histogram");
        let h_b = prog_stats
            .histogram
            .as_ref()
            .expect("progressive histogram");
        assert_eq!(
            h_b.valid_count, h_a.valid_count,
            "valid count mismatch (gpu_expr={gpu_expr})"
        );
        assert_eq!(
            h_b.bins, h_a.bins,
            "histogram bins mismatch (gpu_expr={gpu_expr})"
        );
        assert_eq!(h_b.min, h_a.min, "min mismatch (gpu_expr={gpu_expr})");
        assert_eq!(h_b.max, h_a.max, "max mismatch (gpu_expr={gpu_expr})");

        let s_a = single_stats.sketch.as_ref().expect("single sketch");
        let s_b = prog_stats.sketch.as_ref().expect("progressive sketch");
        assert_eq!(
            s_b.valid_count(),
            s_a.valid_count(),
            "sketch count mismatch (gpu_expr={gpu_expr})"
        );
        for q in [0.02, 0.5, 0.98] {
            assert_eq!(
                s_b.quantile(q),
                s_a.quantile(q),
                "sketch quantile {q} mismatch (gpu_expr={gpu_expr})"
            );
        }
        assert_eq!(
            prog_stats.native.tiles_visible, single_stats.native.tiles_visible,
            "final tiles_visible mismatch (gpu_expr={gpu_expr})"
        );
    }
}

#[test]
fn small_mosaic_stays_single_wave() {
    // 8 scenes (like tahoe) < PROGRESSIVE_MIN_SCENES (16) -> must never split.
    let (camera, scenes, files) = build_scenes(8);
    let mut engine = paged_engine(true);
    let program = Program::compile(&Expr::band(0)).unwrap();
    engine.submit_native_mosaic_with_sketch(scenes, camera, program, BTreeMap::new(), true, None);

    let mut manifests = 0usize;
    let mut headers_done = 0usize;
    loop {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                if offset == 0 {
                    assert_eq!(
                        manifests, 0,
                        "small mosaic must not emit a manifest before all headers finish"
                    );
                    headers_done += 1;
                }
                deliver_fetch(&mut engine, &files, id, source, offset, len);
            }
            Action::GpuLayer(_) | Action::NativeView(_) => manifests += 1,
            Action::NativeBandStrip { .. } | Action::NativeStrip { .. } | Action::Yield => {}
            Action::Done { .. } => break,
            other => panic!("unexpected action: {other:?}"),
        }
    }
    assert_eq!(headers_done, 8);
    assert_eq!(manifests, 1, "small mosaic must emit exactly 1 manifest");
}

#[test]
fn out_of_order_headers_wait_for_contiguous_top_suffix() {
    let count = 20;
    let (camera, scenes, files) = build_scenes(count);
    let mut engine = paged_engine(true);
    engine.cfg.max_inflight_fetches = 16;
    let program = Program::compile(&Expr::band(0)).unwrap();
    engine.submit_native_mosaic(scenes, camera, program, BTreeMap::new());

    let top_src = SourceId(100 + (count - 1) as u32); // scene 19 (topmost)
    let mut held_top: Option<(FetchId, SourceId, u64, u64)> = None;
    let mut held_lower: Vec<(FetchId, SourceId, u64, u64)> = Vec::new();
    let mut manifests = 0usize;

    // Deliver scenes 11..19 (8 scenes below the topmost) while holding scene 19 AND scenes 0..11.
    for _ in 0..200 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                if source == top_src {
                    held_top = Some((id, source, offset, len));
                } else if source.0 >= 111 && source.0 <= 118 {
                    deliver_fetch(&mut engine, &files, id, source, offset, len);
                } else {
                    held_lower.push((id, source, offset, len));
                }
            }
            Action::GpuLayer(_) | Action::NativeView(_) => manifests += 1,
            Action::Yield => {}
            Action::Idle => break,
            other => panic!("unexpected action while topmost header is held: {other:?}"),
        }
    }
    assert_eq!(
        manifests, 0,
        "Wave 1 must NOT start while topmost scene 19 header is still missing"
    );

    // Now deliver topmost scene 19: contiguous top suffix jumps to 9 (>= 8) -> Wave 1 launches!
    let (id, source, offset, len) = held_top.expect("topmost header fetch");
    deliver_fetch(&mut engine, &files, id, source, offset, len);
    for _ in 0..200 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                if offset > 0 {
                    deliver_fetch(&mut engine, &files, id, source, offset, len);
                } else {
                    held_lower.push((id, source, offset, len));
                }
            }
            Action::GpuLayer(_) | Action::NativeView(_) => {
                manifests += 1;
                break;
            }
            Action::Yield => {}
            Action::Idle => break,
            other => panic!("unexpected action after topmost header arrived: {other:?}"),
        }
    }
    assert_eq!(
        manifests, 1,
        "Wave 1 must launch immediately once contiguous top suffix reaches threshold"
    );
    assert!(
        !held_lower.is_empty(),
        "lower Wave 2 headers should still be pending when Wave 1 launches"
    );
}

#[test]
fn supersede_mid_wave1_preserves_inflight_wave2_metadata_and_completes_replacement() {
    let count = 20;
    let (camera, scenes, files) = build_scenes(count);
    let mut engine = paged_engine(true);
    let program = Program::compile(&Expr::band(0)).unwrap();
    engine.submit_native_mosaic(scenes.clone(), camera, program.clone(), BTreeMap::new());

    let wave1_sources: BTreeSet<SourceId> = (12..20).map(|i| SourceId(100 + i as u32)).collect();
    let mut held_wave2: BTreeMap<SourceId, (FetchId, u64, u64)> = BTreeMap::new();
    let mut saw_wave1_manifest = false;

    for _ in 0..500 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                if offset == 0 && !wave1_sources.contains(&source) {
                    held_wave2.insert(source, (id, offset, len));
                } else {
                    deliver_fetch(&mut engine, &files, id, source, offset, len);
                }
            }
            Action::GpuLayer(_) | Action::NativeView(_) => {
                saw_wave1_manifest = true;
            }
            Action::NativeBandStrip { .. } | Action::NativeStrip { .. } | Action::Yield => {}
            Action::Idle => break,
            other => panic!("unexpected action: {other:?}"),
        }
    }
    assert!(saw_wave1_manifest, "must be in Wave 1 before supersede");
    assert!(
        !held_wave2.is_empty(),
        "must have in-flight Wave 2 metadata fetches"
    );

    // Supersede mid-Wave-1 with a smaller 4-scene mosaic that shares one of the in-flight Wave 2 sources.
    let (&shared_src, &(shared_fid, shared_off, shared_len)) = held_wave2.iter().next().unwrap();
    let replacement_scenes: Vec<MosaicScene> = scenes
        .iter()
        .filter(|s| s.inputs[0].source == shared_src || wave1_sources.contains(&s.inputs[0].source))
        .take(4)
        .cloned()
        .collect();
    let q2 = engine.submit_native_mosaic(replacement_scenes, camera, program, BTreeMap::new());

    // The shared in-flight Wave 2 metadata fetch must survive supersede!
    assert!(
        engine.fetches.contains_key(&shared_fid),
        "shared in-flight Wave 2 metadata fetch must survive mid-Wave-1 supersede"
    );

    // Deliver the surviving shared metadata fetch and drive replacement query to Done.
    deliver_fetch(
        &mut engine,
        &files,
        shared_fid,
        shared_src,
        shared_off,
        shared_len,
    );
    let mut completed = None;
    for _ in 0..500 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => deliver_fetch(&mut engine, &files, id, source, offset, len),
            Action::Cancel { .. }
            | Action::GpuLayer(_)
            | Action::NativeView(_)
            | Action::NativeBandStrip { .. }
            | Action::NativeStrip { .. }
            | Action::Yield => {}
            Action::Done { query, .. } => {
                completed = Some(query);
                break;
            }
            other => panic!("unexpected action in replacement query: {other:?}"),
        }
    }
    assert_eq!(
        completed,
        Some(q2),
        "replacement query must complete cleanly"
    );
}

#[test]
fn header_error_on_wave1_or_wave2_scene_fails_cleanly() {
    // Subcase A: header error on a Wave 1 scene.
    {
        let (camera, scenes, files) = build_scenes(20);
        let mut engine = paged_engine(true);
        let program = Program::compile(&Expr::band(0)).unwrap();
        let q1 = engine.submit_native_mosaic(scenes, camera, program, BTreeMap::new());
        let mut failed = false;
        for _ in 0..100 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => {
                    if source == SourceId(119) {
                        engine.fetch_end(id, Err("HTTP 500".into()));
                    } else {
                        deliver_fetch(&mut engine, &files, id, source, offset, len);
                    }
                }
                Action::Failed { query, .. } => {
                    assert_eq!(query, q1);
                    failed = true;
                    break;
                }
                Action::Cancel { .. } | Action::Yield => {}
                other => panic!("unexpected action in Wave 1 error test: {other:?}"),
            }
        }
        assert!(failed, "Wave 1 header error must emit Action::Failed");
    }

    // Subcase B: Wave 1 already launched, then a Wave 2 header fetch fails.
    {
        let (camera, scenes, files) = build_scenes(20);
        let mut engine = paged_engine(true);
        let program = Program::compile(&Expr::band(0)).unwrap();
        let q2 = engine.submit_native_mosaic(scenes, camera, program, BTreeMap::new());
        let wave1_sources: BTreeSet<SourceId> =
            (12..20).map(|i| SourceId(100 + i as u32)).collect();
        let mut held_wave2: Vec<FetchId> = Vec::new();
        let mut saw_manifest = false;

        for _ in 0..500 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => {
                    if offset == 0 && !wave1_sources.contains(&source) {
                        held_wave2.push(id);
                    } else {
                        deliver_fetch(&mut engine, &files, id, source, offset, len);
                    }
                }
                Action::GpuLayer(_) | Action::NativeView(_) => saw_manifest = true,
                Action::NativeBandStrip { .. } | Action::NativeStrip { .. } | Action::Yield => {}
                Action::Idle => break,
                other => panic!("unexpected action: {other:?}"),
            }
        }
        assert!(saw_manifest && !held_wave2.is_empty());

        // Fail one of the Wave 2 header fetches.
        engine.fetch_end(held_wave2[0], Err("HTTP 503".into()));
        let mut failed = false;
        for _ in 0..100 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Failed { query, .. } => {
                    assert_eq!(query, q2);
                    failed = true;
                    break;
                }
                Action::Cancel { .. } | Action::Yield => {}
                other => panic!("unexpected action after Wave 2 header error: {other:?}"),
            }
        }
        assert!(
            failed,
            "Wave 2 header error mid-Wave-1 must emit Action::Failed"
        );
    }
}
