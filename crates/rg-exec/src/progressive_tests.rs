//! Unit tests for 2-wave progressive top-first mosaic scene admission (#186 Part 2).
use super::*;
use rg_expr::{Expr, Program};
use rg_mosaic::MosaicScene;
use rg_plan::Camera3857;
use std::collections::{BTreeMap, BTreeSet};

/// Build a minimal valid uncompressed 16x16 Uint8 tiled GeoTIFF in EPSG:3857
/// covering `bounds = [min_x, min_y, max_x, max_y]`, with all 256 pixels set to `fill`.
fn build_test_geotiff(bounds: [f64; 4], fill: u8) -> Vec<u8> {
    tiled_geotiff(bounds, fill, 16, 1, 8, 3857)
}

fn tiled_geotiff(
    bounds: [f64; 4],
    fill: u8,
    tile: u32,
    across: u32,
    bits: u16,
    epsg: u16,
) -> Vec<u8> {
    let side = tile * across;
    let count = across * across;
    let tile_bytes = tile * tile * u32::from(bits / 8);
    let [min_x, min_y, max_x, max_y] = bounds;
    let sx = (max_x - min_x) / f64::from(side);
    let sy = (max_y - min_y) / f64::from(side);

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
    push_entry(256, 4, 1, side); // ImageWidth
    push_entry(257, 4, 1, side); // ImageLength
    push_entry(258, 3, 1, u32::from(bits)); // BitsPerSample = 8
    push_entry(259, 3, 1, 1); // Compression = None
    push_entry(262, 3, 1, 1); // Photometric = MinIsBlack
    push_entry(277, 3, 1, 1); // SamplesPerPixel = 1
    push_entry(322, 4, 1, tile); // TileWidth
    push_entry(323, 4, 1, tile); // TileLength
    let offsets = geokey_off + 32;
    push_entry(324, 4, count, if count == 1 { tile_off } else { offsets });
    push_entry(
        325,
        4,
        count,
        if count == 1 {
            tile_bytes
        } else {
            offsets + count * 4
        },
    );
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
        3072, 0, 1, epsg,
    ];
    for k in geokeys {
        buf.extend_from_slice(&k.to_le_bytes());
    }
    if count > 1 {
        for i in 0..count {
            buf.extend_from_slice(&(tile_off + i * tile_bytes).to_le_bytes());
        }
        for _ in 0..count {
            buf.extend_from_slice(&tile_bytes.to_le_bytes());
        }
    }
    buf.resize(tile_off as usize, 0);
    for _ in 0..side * side {
        buf.push(fill);
        if bits == 16 {
            buf.push(0);
        }
    }
    buf
}

fn paged_engine(gpu_expr: bool) -> Engine {
    paged_engine_with_limits(gpu_expr, 64 << 20, 16 << 20)
}

fn paged_engine_with_limits(gpu_expr: bool, cap: u64, arena_bytes: usize) -> Engine {
    let cfg = Config {
        arena_bytes,
        streaming_band_rows: 16,
        gpu_expr,
        max_inflight_fetches: 8,
        header_probe_bytes: 2048,
        ..Config::default()
    };
    let mut engine = Engine::new(cfg);
    engine.set_ledger_residency(true);
    engine.set_native_residency_cap(cap);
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

struct MosaicRun {
    stats: QueryStats,
    manifests: Vec<manifest_v4::Decoded>,
    strips: Vec<usize>,
}

fn run_mosaic(
    gpu_expr: bool,
    warm: bool,
    cap: u64,
    arena_bytes: usize,
    camera: Camera3857,
    scenes: &[MosaicScene],
    files: &BTreeMap<SourceId, Vec<u8>>,
) -> MosaicRun {
    let mut engine = paged_engine_with_limits(gpu_expr, cap, arena_bytes);
    if warm {
        for (&src, bytes) in files {
            engine.register_source_index(src, rg_format::parse_cog(bytes).unwrap());
        }
    }
    engine.set_clock_ms(0.);
    engine.submit_native_mosaic_with_sketch(
        scenes.to_vec(),
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        BTreeMap::new(),
        true,
        Some((0., 255., 32)),
    );
    let mut manifests = Vec::new();
    let mut strips = Vec::new();
    for tick in 1..5000 {
        engine.set_clock_ms(tick as f64);
        if let Some(q) = &engine.query
            && q.progressive.is_some()
        {
            assert_eq!(q.stats.timeline.coarse_coverage_ms, None);
        }
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => deliver_fetch(&mut engine, files, id, source, offset, len),
            Action::GpuLayer(bytes) | Action::NativeView(bytes) => {
                let view = manifest_v4::decode(&bytes).unwrap();
                let n = scenes.len() as u32;
                let first = if !warm && manifests.is_empty() {
                    n - 8
                } else {
                    0
                };
                assert_eq!(
                    view.scenes.iter().map(|s| s.index).collect::<Vec<_>>(),
                    (first..n).rev().collect::<Vec<_>>()
                );
                manifests.push(view);
                strips.push(0);
            }
            Action::NativeBandStrip { token, .. } | Action::NativeStrip { token, .. } => {
                engine.release(token);
                *strips.last_mut().unwrap() += 1;
            }
            Action::Yield => {}
            Action::Done { stats, .. } => {
                assert_eq!(manifests.len(), if warm { 1 } else { 2 });
                engine.check_page_pool().unwrap();
                let pools: Vec<_> =
                    if manifests.last().unwrap().flags & manifest_v4::FLAG_GPU_EXPR != 0 {
                        engine.band_pool_stats().collect()
                    } else {
                        vec![engine.page_pool_stats()]
                    };
                let n = scenes.len() as u32;
                assert_eq!(pools.iter().map(|p| p.mapped).sum::<u32>(), n);
                assert_eq!(pools.iter().map(|p| p.complete).sum::<u32>(), n);
                assert_eq!(pools.iter().map(|p| p.truncated).sum::<u32>(), 0);
                return MosaicRun {
                    stats,
                    manifests,
                    strips,
                };
            }
            other => panic!("warm={warm} strips={strips:?} unexpected action: {other:?}"),
        }
    }
    panic!("mosaic stalled")
}

#[test]
fn evaluated_pool_preserves_all_32_pages_and_wave1_uploads() {
    let (mut camera, scenes, files) = build_scenes(32);
    camera.bounds[2] = 388.;
    camera.width = 388;
    for cap in [4352 << 10, 64 << 20] {
        let single = run_mosaic(false, true, cap, 16 << 20, camera, &scenes, &files);
        let prog = run_mosaic(false, false, cap, 16 << 20, camera, &scenes, &files);
        assert_eq!(prog.strips, [8, 24]);
        assert_eq!(prog.strips.iter().sum::<usize>(), single.strips[0]);
        assert!(
            !prog.manifests[1]
                .commands
                .iter()
                .any(|c| c[0] == manifest_v4::OP_POOL)
        );
    }
}

#[test]
fn evaluated_wave2_reuses_tile_reductions_after_arena_eviction() {
    let (camera, scenes, mut files) = build_scenes(20);
    for scene in &scenes {
        files.insert(
            scene.inputs[0].source,
            tiled_geotiff(scene.bounds.unwrap(), 17, 64, 2, 8, 3857),
        );
    }
    for warm in [true, false] {
        let run = run_mosaic(false, warm, 64 << 20, 128 << 10, camera, &scenes, &files);
        assert!(run.stats.blocks_evicted > 0);
        assert_eq!(run.stats.blocks_fetched, 80);
        assert_eq!(run.stats.total_planned_block_bytes, 80 * 4096);
    }
}

#[test]
fn mixed_dtype_releases_raw_pools_before_evaluated_repaint() {
    let (camera, scenes, mut files) = build_scenes(20);
    files.insert(
        SourceId(100),
        tiled_geotiff(scenes[0].bounds.unwrap(), 10, 16, 1, 16, 3857),
    );
    let run = run_mosaic(true, false, 64 << 20, 16 << 20, camera, &scenes, &files);
    assert_ne!(run.manifests[0].flags & manifest_v4::FLAG_GPU_EXPR, 0);
    assert_eq!(run.manifests[1].flags & manifest_v4::FLAG_GPU_EXPR, 0);
    assert_eq!(
        run.manifests[1].commands[0][0] & 255,
        manifest_v4::OP_FREE_POOL
    );
    assert_eq!(run.strips, [8, 20]);
}

#[test]
fn progressive_two_wave_matches_single_wave_analytics_and_painter_order_exactly() {
    for gpu_expr in [true, false] {
        let count = 20;
        let (camera, scenes, files) = build_scenes(count);

        let single = run_mosaic(gpu_expr, true, 64 << 20, 16 << 20, camera, &scenes, &files);
        let prog = run_mosaic(gpu_expr, false, 64 << 20, 16 << 20, camera, &scenes, &files);
        assert_eq!(prog.stats.blocks_fetched, single.stats.blocks_fetched);
        assert_eq!(
            prog.stats.total_planned_block_bytes,
            single.stats.total_planned_block_bytes
        );
        let (single_stats, prog_stats) = (single.stats, prog.stats);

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

fn stale_top_scene(bounds: [f64; 4], epsg: u16) {
    let (camera, scenes, files) = build_scenes(20);
    let mut engine = paged_engine(false);
    let top = SourceId(119);
    let stale = tiled_geotiff(bounds, 105, 16, 1, 8, epsg);
    assert_eq!(
        engine.install_pack_snapshot(
            top,
            [(0, stale)],
            Some("\"old\"".into()),
            files[&top].len() as u64,
            IndexOrigin::Pack { pack_rev: [1; 16] },
            None,
            PackTrust::Verified
        ),
        InstallStatus::Installed
    );
    let query = engine.submit_native_mosaic(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        BTreeMap::new(),
    );
    let mut verified = false;
    let mut live = false;
    let mut manifests = 0;
    for _ in 0..1000 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                if source == top {
                    if len == 1 {
                        verified = true;
                    } else if offset == 0 {
                        assert!(verified);
                        live = true;
                    }
                }
                deliver_fetch(&mut engine, &files, id, source, offset, len);
            }
            Action::NativeView(bytes) => {
                assert!(live, "packed geometry escaped before live replay");
                assert_eq!(manifest_v4::decode(&bytes).unwrap().scenes[0].index, 19);
                manifests += 1;
            }
            Action::NativeStrip { token, .. } => engine.release(token),
            Action::Cancel { .. } | Action::Yield => {}
            Action::Done { query: done, .. } => {
                assert_eq!(done, query);
                assert_eq!(manifests, 2);
                assert_eq!(engine.page_pool_stats().complete, 20);
                return;
            }
            other => panic!("unexpected action: {other:?}"),
        }
    }
    panic!("stale pack replay stalled");
}

#[test]
fn wave1_verifies_stale_offscreen_top_scene() {
    stale_top_scene([500., 500., 516., 756.], 3857);
}

#[test]
fn wave1_verifies_stale_unsupported_crs_before_plan_error() {
    stale_top_scene([228., 0., 244., 256.], 9999);
}

#[test]
fn overview_shrinks_before_delivery_and_waits_for_upload_and_draw() {
    let (camera, scenes, files) = build_scenes(17);
    for raw in [false, true] {
        let mut engine = paged_engine(raw);
        engine.set_paged_native(true, 256);
        engine.set_native_fixed_gpu_bytes(1 << 20);
        let cap = 600 << 10;
        let id = engine.submit_native_mosaic_with_strategy(
            scenes.clone(),
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            BTreeMap::new(),
            Default::default(),
            false,
            None,
            MosaicStrategy::Overview {
                scratch_cap: cap,
                max_batch_scenes: 16,
            },
        );
        let mut seen = Vec::new();
        let mut batches = 0;
        let mut held = None;
        for _ in 0..10000 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => deliver_fetch(&mut engine, &files, id, source, offset, len),
                Action::GpuLayer(bytes) | Action::NativeView(bytes) => {
                    let view = manifest_v4::decode(&bytes).unwrap();
                    assert_eq!(view.flags & manifest_v4::FLAG_GPU_EXPR != 0, raw);
                    assert!(view.scenes.len() < 16);
                    seen.extend(view.scenes.iter().map(|s| s.index));
                    assert!(engine.residency_gpu_bytes() <= (1 << 20) + cap);
                }
                Action::NativeBandStrip { token, .. } | Action::NativeStrip { token, .. } => {
                    if let Some(prev) = held.replace(token) {
                        engine.release(prev);
                    }
                }
                Action::Idle => {
                    assert_eq!(engine.overview_ready(), None);
                    engine.release(held.take().unwrap());
                }
                Action::Yield => {
                    if let Some((seq, last, bytes)) = engine.overview_ready() {
                        batches += 1;
                        assert_eq!(seq, batches);
                        assert_eq!(last, seen.len() == 17);
                        assert_eq!(bytes, engine.residency_gpu_bytes());
                        assert!(held.is_none());
                        assert!(!engine.acknowledge_overview(QueryId(id.0 + 1), seq));
                        assert!(!engine.acknowledge_overview(id, seq + 1));
                        assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Yield));
                        assert!(engine.acknowledge_overview(id, seq));
                        assert!(!engine.acknowledge_overview(id, seq));
                        assert_eq!(engine.residency_gpu_bytes(), 1 << 20);
                    }
                }
                Action::Done { .. } => {
                    assert_eq!(seen, (0..17).rev().collect::<Vec<_>>());
                    assert!(batches >= 3);
                    // Point in overlap of scene 0 and 1. Expiring the upper
                    // block must not change the reported owner to scene 0.
                    assert_eq!(engine.inspect_point_3857(14., 128.).unwrap().scene, 1);
                    engine.blocks.retain(|key, _| key.source != SourceId(101));
                    assert!(engine.inspect_point_3857(14., 128.).is_none());
                    assert_eq!(engine.inspect_point_3857(8., 128.).unwrap().scene, 0);
                    break;
                }
                other => panic!("unexpected overview action {other:?}"),
            }
        }
        assert!(engine.query.is_none(), "overview stalled");
    }
}

fn first_overview_batch(engine: &mut Engine) -> Result<QueryId, ExecError> {
    let (camera, scenes, files) = build_scenes(2);
    let id = engine.submit_native_mosaic_with_strategy(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        BTreeMap::new(),
        Default::default(),
        false,
        None,
        MosaicStrategy::Overview {
            scratch_cap: 4 << 20,
            max_batch_scenes: 1,
        },
    );
    for _ in 0..1000 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                deliver_fetch(engine, &files, id, source, offset, len);
            }
            Action::Failed { err, .. } => return Err(err),
            Action::NativeView(_) => {}
            Action::NativeStrip { token, .. } => {
                engine.release(token);
            }
            Action::Yield if engine.overview_ready().is_some() => return Ok(id),
            Action::Yield => continue,
            action => panic!("unexpected action {action:?}"),
        }
    }
    panic!("first overview batch stalled");
}

#[test]
fn overview_requires_paged_residency() {
    for (ledger, paged) in [(false, false), (false, true), (true, false)] {
        let mut engine = paged_engine(false);
        engine.set_ledger_residency(ledger);
        engine.set_paged_native(paged, 256);
        assert!(matches!(
            first_overview_batch(&mut engine),
            Err(ExecError::Plan(PlanError::NativeRendererDisabled))
        ));
    }
}

#[test]
fn overview_validator_change_before_and_after_first_ack_retires_source() {
    for ack in [false, true] {
        let mut engine = paged_engine(false);
        engine.set_paged_native(true, 256);
        let id = first_overview_batch(&mut engine).unwrap();
        assert!(engine.residency_gpu_bytes() > 0);
        if ack {
            assert!(engine.acknowledge_overview(id, 1));
        }
        let source = SourceId(101);
        assert!(engine.sources.index(source).is_some());
        assert!(engine.blocks.keys().any(|k| k.source == source));
        let stale = engine.alloc_fetch_id();
        engine.fetches.insert(stale, Fetch::metadata(source, 0..1));
        assert!(
            engine
                .replay_active_query(ReplayCause::SpeculativeValidatorChanged { source })
                .unwrap()
        );
        assert!(engine.sources.index(source).is_none());
        assert!(engine.blocks.keys().all(|k| k.source != source));
        assert!(!engine.fetches.contains_key(&stale));
        assert!(!engine.acknowledge_overview(id, 1));
        assert!(engine.overview_ready().is_none());
        assert!(matches!(
            engine.poll(WorkBudget::UNLIMITED),
            Action::Failed { query, err: ExecError::DecodeProtocol("source changed during overview") } if query == id
        ));
    }
}

#[test]
fn automatic_overview_holds_until_native_demand_has_headroom() {
    let (camera, scenes, files) = build_scenes(17);
    let mut engine = paged_engine(true);
    engine.set_paged_native(true, 256);
    // Seventeen one-page R8 pools need just over 1088 KiB. The same
    // intermediate budget should keep the previously published strategy.
    for (kib, wide) in [(1500, false), (1100, true), (1500, true), (2000, false)] {
        engine.set_native_residency_cap(kib << 10);
        let id = engine.submit_native_mosaic_with_strategy(
            scenes.clone(),
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            BTreeMap::new(),
            Default::default(),
            false,
            None,
            MosaicStrategy::Auto,
        );
        let mut began = false;
        let mut seen = Vec::new();
        for _ in 0..10000 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => deliver_fetch(&mut engine, &files, id, source, offset, len),
                Action::Yield if engine.take_overview_begin() => {
                    assert!(!began && seen.is_empty());
                    assert_eq!(engine.residency_gpu_bytes(), 0);
                    began = true;
                }
                Action::Yield => {
                    if let Some((seq, _, _)) = engine.overview_ready() {
                        assert!(engine.acknowledge_overview(id, seq));
                    }
                }
                Action::GpuLayer(bytes) => {
                    assert_eq!(began, wide, "budget {kib} KiB");
                    let view = manifest_v4::decode(&bytes).unwrap();
                    assert_eq!(view.scenes.len() <= 16, wide);
                    seen.extend(view.scenes.iter().map(|s| s.index));
                }
                Action::NativeBandStrip { token, .. } => {
                    engine.release(token);
                }
                Action::Done { .. } => break,
                other => panic!("unexpected auto action {other:?}"),
            }
        }
        assert!(engine.query.is_none());
        assert_eq!(seen, (0..17).rev().collect::<Vec<_>>());
    }
}

#[test]
fn automatic_overview_respects_evaluated_pool_reserve() {
    let (camera, scenes, mut files) = build_scenes(2);
    for scene in &scenes {
        files.insert(
            scene.inputs[0].source,
            tiled_geotiff(scene.bounds.unwrap(), 42, 128, 1, 8, 3857),
        );
    }
    let mut engine = paged_engine_with_limits(false, 32 << 20, 16 << 20);
    engine.set_native_fixed_gpu_bytes(30 << 20);
    // The native table and mesh reserve consume the entire remaining 2 MiB.
    // Even one evaluated page would bring the request to 33,619,968 bytes.
    let id = engine.submit_native_mosaic_with_strategy(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        BTreeMap::new(),
        Default::default(),
        false,
        None,
        MosaicStrategy::Auto,
    );
    let mut began = false;
    let mut batches = 0;
    for _ in 0..1000 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => deliver_fetch(&mut engine, &files, id, source, offset, len),
            Action::Yield if engine.take_overview_begin() => {
                assert!(!began);
                began = true;
            }
            Action::Yield => {
                if let Some((seq, _, _)) = engine.overview_ready() {
                    assert!(engine.acknowledge_overview(id, seq));
                    batches += 1;
                }
            }
            Action::NativeView(_) => assert!(began),
            Action::NativeStrip { token, .. } => {
                engine.release(token);
            }
            Action::Done { .. } => {
                assert!(began && batches > 0);
                return;
            }
            other => panic!("unexpected auto action {other:?}"),
        }
    }
    panic!("evaluated overview stalled");
}

#[test]
fn overview_clear_between_ack_and_planning_cancels_claims() {
    let mut engine = paged_engine(false);
    engine.set_paged_native(true, 256);
    let id = first_overview_batch(&mut engine).unwrap();
    assert!(engine.acknowledge_overview(id, 1));
    assert_eq!(engine.residency.view_query(), None);
    engine.clear_native_residency();
    assert_eq!(engine.take_residency_cancellation(), Some(id));
    assert!(engine.query.is_none());
    assert!(!engine.acknowledge_overview(id, 2));
}

#[test]
fn overview_sparse_stack_publishes_only_intersections_at_canonical_indices() {
    check_sparse_overview(1024, 512, 1);
}

#[test]
fn overview_inspection_ignores_uncached_offscreen_upper_scene() {
    check_sparse_overview(2, 0, 16);
}

fn check_sparse_overview(count: usize, visible: usize, limit: usize) {
    let (camera, mut scenes, files) = build_scenes(count);
    scenes.swap(0, visible);
    for (i, scene) in scenes.iter_mut().enumerate() {
        if i != visible {
            scene.bounds = Some([300., 0., 316., 256.]);
        }
    }
    let mut engine = paged_engine(false);
    engine.set_paged_native(true, 256);
    let id = engine.submit_native_mosaic_with_strategy(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        BTreeMap::new(),
        Default::default(),
        false,
        None,
        MosaicStrategy::Overview {
            scratch_cap: 4 << 20,
            max_batch_scenes: limit,
        },
    );
    let mut manifests = 0;
    for _ in 0..1000 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                assert_eq!(source, SourceId(100));
                deliver_fetch(&mut engine, &files, id, source, offset, len);
            }
            Action::NativeView(bytes) => {
                manifests += 1;
                let view = manifest_v4::decode(&bytes).unwrap();
                assert_eq!(view.scenes.len(), 1);
                assert_eq!(view.scenes[0].index as usize, visible);
            }
            Action::NativeStrip { token, .. } => {
                engine.release(token);
            }
            Action::Yield => {
                if let Some((seq, last, _)) = engine.overview_ready() {
                    assert_eq!((seq, last), (1, true));
                    assert!(engine.acknowledge_overview(id, seq));
                }
            }
            Action::Done { .. } => {
                assert_eq!(manifests, 1);
                assert_eq!(
                    engine.inspect_point_3857(8., 128.).unwrap().scene as usize,
                    visible
                );
                let published = engine.last_rendered.as_ref().unwrap();
                assert_eq!(published.groups.iter().flatten().count(), 1);
                assert_eq!(published.levels.iter().flatten().count(), 1);
                return;
            }
            other => panic!("unexpected sparse action {other:?}"),
        }
    }
    panic!("sparse overview stalled");
}

#[test]
fn automatic_overview_fits_large_singleton_under_device_cap() {
    let (mut camera, mut scenes, mut files) = build_scenes(2);
    camera.width = 4096;
    camera.height = 4096;
    for (scene, side) in scenes.iter_mut().zip([4096, 128]) {
        scene.bounds = Some(camera.bounds);
        files.insert(
            scene.inputs[0].source,
            tiled_geotiff(
                camera.bounds,
                42,
                side.min(512),
                side.div_ceil(512),
                8,
                3857,
            ),
        );
    }
    for (strategy, fixed_mib) in [
        (MosaicStrategy::Native, 8),
        (MosaicStrategy::Auto, 8),
        // Releasing old pools at OverviewBegin makes the large singleton fit.
        (MosaicStrategy::Auto, 160),
    ] {
        let mut engine = paged_engine_with_limits(false, 192 << 20, 32 << 20);
        engine.set_native_gpu_budget(192 << 20);
        engine.set_native_fixed_gpu_bytes(fixed_mib << 20);
        let id = engine.submit_native_mosaic_with_strategy(
            scenes.clone(),
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            BTreeMap::new(),
            Default::default(),
            false,
            None,
            strategy,
        );
        let mut began = false;
        let mut seen = Vec::new();
        for _ in 0..20000 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => deliver_fetch(&mut engine, &files, id, source, offset, len),
                Action::NativeView(bytes) => {
                    let view = manifest_v4::decode(&bytes).unwrap();
                    if began {
                        assert_eq!(view.scenes.len(), 1);
                    }
                    seen.extend(view.scenes.iter().map(|s| s.index));
                    assert!(engine.residency_gpu_bytes() <= 192 << 20);
                }
                Action::NativeStrip { token, .. } => {
                    engine.release(token);
                }
                Action::Yield if engine.take_overview_begin() => {
                    engine.set_native_fixed_gpu_bytes(8 << 20);
                    began = true;
                }
                Action::Yield => {
                    if let Some((seq, _, _)) = engine.overview_ready() {
                        assert!(engine.acknowledge_overview(id, seq));
                    }
                }
                Action::Done { .. } => break,
                other => panic!("{strategy:?}: {other:?}"),
            }
        }
        assert!(engine.query.is_none());
        assert_eq!(seen, [1, 0]);
        assert_eq!(began, strategy == MosaicStrategy::Auto);
    }
}
