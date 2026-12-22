#![cfg(feature = "pixel-grid")]

use rg_core::{FetchId, SourceId, WorkBudget, r32ui};
use rg_exec::{
    Action, Config, Engine, ExecError, PixelCamera, ResponseMeta, TargetCamera, TargetGrid,
};
use rg_expr::{Expr, Program};
use rg_plan::{InputBinding, PlanError};
use std::collections::BTreeMap;

/// Build a valid uncompressed multi-IFD tiled TIFF with NO GeoKeys / GeoTransform.
/// Each level `(side, tile, val_fn)` has `side x side` Uint8 pixels.
fn build_ungeoref_multi_ifd_tiff(levels: &[(u32, u32, fn(u32, u32) -> u8)]) -> Vec<u8> {
    let mut buf = Vec::new();
    // Classic little-endian TIFF header: "II", 42, first IFD offset = 8.
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    const NUM_ENTRIES: u16 = 12;
    let ifd_size = 2 + usize::from(NUM_ENTRIES) * 12 + 4;

    // Precompute layout: all IFDs + offset/bytecount arrays first, then tile payloads.
    let mut ifd_offsets = Vec::with_capacity(levels.len());
    let mut array_offsets = Vec::with_capacity(levels.len());
    let mut cursor = 8usize;
    for &(side, tile, _) in levels {
        ifd_offsets.push(cursor);
        cursor += ifd_size;
        let across = side.div_ceil(tile);
        let count = (across * across) as usize;
        array_offsets.push(cursor);
        if count > 1 {
            cursor += count * 8; // u32 offsets + u32 byte counts
        }
    }
    // Align pixel data cleanly past headers.
    let mut data_cursor = cursor.max(4096);
    let mut tile_offsets_per_level = Vec::with_capacity(levels.len());
    let mut tile_payloads = Vec::new();

    for &(side, tile, val_fn) in levels {
        let across = side.div_ceil(tile);
        let mut offs = Vec::new();
        for ty in 0..across {
            for tx in 0..across {
                offs.push(data_cursor as u32);
                let mut tile_data = vec![0u8; (tile * tile) as usize];
                for y in 0..tile {
                    for x in 0..tile {
                        let px = tx * tile + x;
                        let py = ty * tile + y;
                        if px < side && py < side {
                            tile_data[(y * tile + x) as usize] = val_fn(px, py);
                        }
                    }
                }
                data_cursor += tile_data.len();
                tile_payloads.push(tile_data);
            }
        }
        tile_offsets_per_level.push(offs);
    }

    for (idx, &(side, tile, _)) in levels.iter().enumerate() {
        assert_eq!(buf.len(), ifd_offsets[idx]);
        let across = side.div_ceil(tile);
        let count = across * across;
        let tile_bytes = tile * tile;
        let offs = &tile_offsets_per_level[idx];
        let arr_off = array_offsets[idx] as u32;

        buf.extend_from_slice(&NUM_ENTRIES.to_le_bytes());
        let mut push_entry = |tag: u16, ty: u16, cnt: u32, val: u32| {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        };
        push_entry(254, 4, 1, if idx > 0 { 1 } else { 0 }); // NewSubfileType (ReducedImage for overviews)
        push_entry(256, 4, 1, side); // ImageWidth
        push_entry(257, 4, 1, side); // ImageLength
        push_entry(258, 3, 1, 8); // BitsPerSample
        push_entry(259, 3, 1, 1); // Compression = None
        push_entry(262, 3, 1, 1); // Photometric = MinIsBlack
        push_entry(277, 3, 1, 1); // SamplesPerPixel = 1
        push_entry(322, 4, 1, tile); // TileWidth
        push_entry(323, 4, 1, tile); // TileLength
        push_entry(324, 4, count, if count == 1 { offs[0] } else { arr_off });
        push_entry(
            325,
            4,
            count,
            if count == 1 {
                tile_bytes
            } else {
                arr_off + count * 4
            },
        );
        push_entry(339, 3, 1, 1); // SampleFormat = Uint
        let next_ifd = if idx + 1 < levels.len() {
            ifd_offsets[idx + 1] as u32
        } else {
            0
        };
        buf.extend_from_slice(&next_ifd.to_le_bytes());

        if count > 1 {
            assert_eq!(buf.len(), array_offsets[idx]);
            for &o in offs {
                buf.extend_from_slice(&o.to_le_bytes());
            }
            for _ in 0..count {
                buf.extend_from_slice(&tile_bytes.to_le_bytes());
            }
        }
    }

    if buf.len() < 4096 {
        buf.resize(4096, 0);
    }
    for payload in tile_payloads {
        buf.extend_from_slice(&payload);
    }
    buf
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

fn drive_engine(
    engine: &mut Engine,
    files: &BTreeMap<SourceId, Vec<u8>>,
) -> (
    Vec<(u32, u16, u32, u32, Vec<u8>)>,
    Option<u64>,
    bool,
    Option<ExecError>,
) {
    let mut strips = Vec::new();
    let mut saw_native_view = false;
    loop {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                deliver_fetch(engine, files, id, source, offset, len);
            }
            Action::NativeStrip {
                tile_id,
                ifd,
                row_start,
                row_count,
                data,
                token,
                ..
            } => {
                strips.push((tile_id, ifd, row_start, row_count, data.to_vec()));
                engine.release(token);
            }
            Action::NativeView(_) => {
                saw_native_view = true;
            }
            Action::PlannedGeometry(_) | Action::Yield => {}
            Action::Done { stats, .. } => {
                let valid = stats.histogram.as_ref().map(|h| h.valid_count);
                return (strips, valid, saw_native_view, None);
            }
            Action::Failed { err, .. } => {
                return (strips, None, saw_native_view, Some(err));
            }
            Action::Idle => {
                return (strips, None, saw_native_view, None);
            }
            _ => {}
        }
    }
}

#[test]
fn pixel_camera_end_to_end_streaming_analytics_and_inspect() {
    fn lvl0(x: u32, y: u32) -> u8 {
        ((x + y) % 200 + 1) as u8
    }
    fn lvl1(x: u32, y: u32) -> u8 {
        ((x * 2 + y * 2) % 200 + 10) as u8
    }
    let tiff = build_ungeoref_multi_ifd_tiff(&[(64, 16, lvl0), (32, 16, lvl1)]);
    let sid = SourceId(1);
    let mut files = BTreeMap::new();
    files.insert(sid, tiff);

    let mut engine = Engine::new(Config::default());
    let prog = Program::compile(&Expr::band(0)).unwrap();

    // 1. Submit via TargetCamera dispatcher at 1:1 scale on fractional bounds [10.4, 12.6, 42.4, 44.6].
    let target_cam = TargetCamera {
        grid: TargetGrid::PixelGrid2D,
        bounds: [10.4, 12.6, 42.4, 44.6],
        width: 32,
        height: 32,
    };
    engine.submit_target_camera(vec![InputBinding::auto(sid, 0)], target_cam, prog.clone(), vec![]);
    let (strips, _, _, err) = drive_engine(&mut engine, &files);
    assert!(err.is_none(), "unexpected error: {err:?}");
    assert!(!strips.is_empty());
    assert_eq!(engine.native_stats().proj_points, 0);

    // 2. Verify resident pixel inspection at (15.5, 20.5) -> lvl0(15, 20) = 36.
    let hit = engine
        .inspect_point_pixel(15.5, 20.5)
        .expect("resident pixel hit");
    assert!(hit.valid);
    assert_eq!(hit.ifd, 0);
    assert_eq!(hit.src_x, 15);
    assert_eq!(hit.src_y, 20);
    assert_eq!(hit.value, f64::from(lvl0(15, 20)));
    assert!(engine.inspect_point_pixel(-1.0, 5.0).is_none());
    assert!(engine.inspect_point_pixel(64.0, 5.0).is_none());

    // 3. Submit with analytics histogram on fractional bounds:
    // X centers in [10.4, 20.6): 10.5..=20.5 -> 11 columns
    // Y centers in [5.6, 15.4): 6.5..=14.5 -> 9 rows
    // Expected exact valid pixel count = 11 * 9 = 99.
    let hist_cam = PixelCamera {
        bounds: [10.4, 5.6, 20.6, 15.4],
        width: 32,
        height: 32,
    };
    engine.submit_pixel_camera_with_sketch(
        vec![InputBinding::auto(sid, 0)],
        hist_cam,
        prog.clone(),
        vec![],
        Some((0.0, 255.0, 16)),
    );
    let (_, valid_count, _, err) = drive_engine(&mut engine, &files);
    assert!(err.is_none(), "unexpected error: {err:?}");
    assert_eq!(valid_count, Some(99));
    assert_eq!(engine.native_stats().proj_points, 0);

    // 4. Zoomed out 2x -> selects IFD 1 (32x32) and streams valid R32ui words.
    let coarse_cam = PixelCamera {
        bounds: [0.0, 0.0, 64.0, 64.0],
        width: 32,
        height: 32,
    };
    engine.submit_pixel_camera(
        vec![InputBinding::auto(sid, 0)],
        coarse_cam,
        prog.clone(),
        vec![],
    );
    let (coarse_strips, _, _, err) = drive_engine(&mut engine, &files);
    assert!(err.is_none());
    assert!(!coarse_strips.is_empty());
    // Decode first pixel of any strip and confirm it's a finite valid R32UI word.
    assert_eq!(coarse_strips[0].1, 1, "expected IFD 1 for 2x zoom");
    let first_word = u32::from_le_bytes(coarse_strips[0].4[0..4].try_into().unwrap());
    assert!(r32ui::decode(first_word).is_some());

    // 5. Invalid camera bounds fail cleanly with InvalidCamera.
    let bad_cam = PixelCamera {
        bounds: [20.0, 0.0, 10.0, 10.0],
        width: 32,
        height: 32,
    };
    engine.submit_pixel_camera(vec![InputBinding::auto(sid, 0)], bad_cam, prog, vec![]);
    let (_, _, _, err) = drive_engine(&mut engine, &files);
    assert!(matches!(
        err,
        Some(ExecError::Plan(PlanError::InvalidCamera))
    ));
}

#[test]
fn pixel_camera_paged_residency_emits_manifest_v4() {
    fn val(x: u32, y: u32) -> u8 {
        ((x ^ y) & 0x7f) as u8 + 1
    }
    let tiff = build_ungeoref_multi_ifd_tiff(&[(64, 32, val), (32, 32, val)]);
    let sid = SourceId(7);
    let mut files = BTreeMap::new();
    files.insert(sid, tiff);

    let mut engine = Engine::new(Config::default());
    engine.set_ledger_residency(true);
    engine.set_paged_native(true, 256);
    let prog = Program::compile(&Expr::band(0)).unwrap();

    let cam = PixelCamera {
        bounds: [0.0, 0.0, 64.0, 64.0],
        width: 64,
        height: 64,
    };
    engine.submit_pixel_camera(vec![InputBinding::auto(sid, 0)], cam, prog, vec![]);
    let (strips, _, saw_native_view, err) = drive_engine(&mut engine, &files);
    assert!(err.is_none(), "unexpected error: {err:?}");
    assert!(saw_native_view, "expected Manifest v4 Action::NativeView");
    assert!(!strips.is_empty());
    assert_eq!(engine.native_stats().proj_points, 0);
}

/// Build an uncompressed rectangular multi-IFD tiled TIFF with NO GeoKeys / GeoTransform.
fn build_ungeoref_rect_tiff(levels: &[(u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    const NUM_ENTRIES: u16 = 12;
    let ifd_size = 2 + usize::from(NUM_ENTRIES) * 12 + 4;

    let mut ifd_offsets = Vec::with_capacity(levels.len());
    let mut array_offsets = Vec::with_capacity(levels.len());
    let mut cursor = 8usize;
    for &(w, h, tw, th, _) in levels {
        ifd_offsets.push(cursor);
        cursor += ifd_size;
        let count = (w.div_ceil(tw) * h.div_ceil(th)) as usize;
        array_offsets.push(cursor);
        if count > 1 {
            cursor += count * 8;
        }
    }
    let data_start = cursor.max(4096);
    // Share one uniform tile payload per level so wide 16384x256 tests stay fast and tiny.
    let mut level_payload_offsets = Vec::with_capacity(levels.len());
    let mut data_cursor = data_start;
    let mut payloads = Vec::with_capacity(levels.len());
    for &(_, _, tw, th, fill) in levels {
        level_payload_offsets.push(data_cursor as u32);
        let tile = vec![fill; (tw * th) as usize];
        data_cursor += tile.len();
        payloads.push(tile);
    }

    for (idx, &(w, h, tw, th, _)) in levels.iter().enumerate() {
        assert_eq!(buf.len(), ifd_offsets[idx]);
        let count = w.div_ceil(tw) * h.div_ceil(th);
        let tile_bytes = tw * th;
        let arr_off = array_offsets[idx] as u32;
        let payload_off = level_payload_offsets[idx];

        buf.extend_from_slice(&NUM_ENTRIES.to_le_bytes());
        let mut push_entry = |tag: u16, ty: u16, cnt: u32, val: u32| {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        };
        push_entry(254, 4, 1, if idx > 0 { 1 } else { 0 });
        push_entry(256, 4, 1, w);
        push_entry(257, 4, 1, h);
        push_entry(258, 3, 1, 8);
        push_entry(259, 3, 1, 1);
        push_entry(262, 3, 1, 1);
        push_entry(277, 3, 1, 1);
        push_entry(322, 4, 1, tw);
        push_entry(323, 4, 1, th);
        push_entry(324, 4, count, if count == 1 { payload_off } else { arr_off });
        push_entry(
            325,
            4,
            count,
            if count == 1 {
                tile_bytes
            } else {
                arr_off + count * 4
            },
        );
        push_entry(339, 3, 1, 1);
        let next_ifd = if idx + 1 < levels.len() {
            ifd_offsets[idx + 1] as u32
        } else {
            0
        };
        buf.extend_from_slice(&next_ifd.to_le_bytes());

        if count > 1 {
            assert_eq!(buf.len(), array_offsets[idx]);
            for _ in 0..count {
                buf.extend_from_slice(&payload_off.to_le_bytes());
            }
            for _ in 0..count {
                buf.extend_from_slice(&tile_bytes.to_le_bytes());
            }
        }
    }

    if buf.len() < data_start {
        buf.resize(data_start, 0);
    }
    for p in payloads {
        buf.extend_from_slice(&p);
    }
    buf
}

#[test]
fn wide_pixel_source_coarsens_or_rejects_instead_of_truncating_page_window() {
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let cam = PixelCamera {
        bounds: [0.0, 0.0, 16384.0, 256.0],
        width: 16384,
        height: 256,
    };

    // Case 1: Single-IFD 16384x256 (64 horizontal 256-px pages > 32-page window)
    // must fail explicitly with GpuBudget rather than silently discarding pages.
    let single = build_ungeoref_rect_tiff(&[(16384, 256, 256, 256, 42)]);
    let sid1 = SourceId(11);
    let mut files1 = BTreeMap::new();
    files1.insert(sid1, single);
    let mut eng1 = Engine::new(Config::default());
    eng1.set_ledger_residency(true);
    eng1.set_paged_native(true, 256);
    eng1.submit_pixel_camera(vec![InputBinding::auto(sid1, 0)], cam, prog.clone(), vec![]);
    let (_, _, saw_view, err) = drive_engine(&mut eng1, &files1);
    assert!(!saw_view, "must not emit a silently truncated manifest");
    assert!(matches!(err, Some(ExecError::Plan(PlanError::GpuBudget))));

    // Case 2: Multi-IFD 16384x256 + 8192x128 overview (32 horizontal pages <= 32-page window)
    // must coarsen to IFD 1 and stream all visible coverage without truncation.
    let pyramid = build_ungeoref_rect_tiff(&[
        (16384, 256, 256, 256, 42),
        (8192, 128, 256, 256, 77),
    ]);
    let sid2 = SourceId(12);
    let mut files2 = BTreeMap::new();
    files2.insert(sid2, pyramid);
    let mut eng2 = Engine::new(Config::default());
    eng2.set_ledger_residency(true);
    eng2.set_paged_native(true, 256);
    eng2.submit_pixel_camera(vec![InputBinding::auto(sid2, 0)], cam, prog, vec![]);
    let (strips, _, saw_view, err) = drive_engine(&mut eng2, &files2);
    assert!(err.is_none(), "unexpected error: {err:?}");
    assert!(saw_view, "expected Manifest v4 at coarsened IFD 1");
    assert!(!strips.is_empty());
    assert!(
        strips.iter().all(|s| s.1 == 1),
        "expected all strips from coarsened IFD 1"
    );
}

#[test]
fn inspect_point_pixel_rejects_mismatched_secondary_ifd_dimensions() {
    // Multi-IFD TIFF: IFD 0 is 64x64 (value 10), IFD 1 is 32x32 (value 20).
    let tiff = build_ungeoref_rect_tiff(&[(64, 64, 32, 32, 10), (32, 32, 32, 32, 20)]);
    let sid = SourceId(21);
    let mut files = BTreeMap::new();
    files.insert(sid, tiff);

    let mut engine = Engine::new(Config::default());
    let band0 = Program::compile(&Expr::band(0)).unwrap();
    // 1. Warm IFD 0 (64x64) so its blocks are resident in the engine's warm cache.
    engine.submit_pixel_camera(
        vec![InputBinding::fixed(sid, 0, 0)],
        PixelCamera {
            bounds: [0.0, 0.0, 64.0, 64.0],
            width: 64,
            height: 64,
        },
        band0,
        vec![],
    );
    let (_, _, _, err) = drive_engine(&mut engine, &files);
    assert!(err.is_none());

    // 2. Render an expression pairing auto(sid, 0) with fixed(sid, 1, 0) (32x32).
    // Only IFD 1 matches both slots; IFD 0 (64x64) is mismatched with slot 1 (32x32).
    let add = Program::compile(&Expr::add(Expr::band(0), Expr::band(1))).unwrap();
    engine.submit_pixel_camera(
        vec![InputBinding::auto(sid, 0), InputBinding::fixed(sid, 1, 0)],
        PixelCamera {
            bounds: [0.0, 0.0, 64.0, 64.0],
            width: 64,
            height: 64,
        },
        add,
        vec![],
    );
    let (_, _, _, err) = drive_engine(&mut engine, &files);
    assert!(err.is_none(), "unexpected error: {err:?}");

    // 3. Even though IFD 0 is resident, inspect_point_pixel must reject k = 0 via
    // resolve_pixel_grid (mismatched 64x64 vs 32x32) and evaluate at k = 1 (20 + 20 = 40).
    let hit = engine
        .inspect_point_pixel(5.5, 5.5)
        .expect("resident hit at compatible IFD 1");
    assert!(hit.valid);
    assert_eq!(hit.ifd, 1, "must not mix IFD 0 (64x64) with IFD 1 (32x32)");
    assert_eq!(hit.value, 40.0);
}

#[test]
fn a_pixel_view_returning_under_a_lower_cap_is_complete_or_fails() {
    fn val(x: u32, y: u32) -> u8 {
        ((x ^ y) & 0x7f) as u8 + 1
    }
    const FIXED: u64 = 5120;
    const WARM: u64 = 8 << 20;
    let sid = SourceId(9);
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let camera = |x: f64| PixelCamera {
        bounds: [x, 0., x + 1024., 1024.],
        width: 1024,
        height: 1024,
    };
    for overview in [false, true] {
        let mut levels: Vec<(u32, u32, fn(u32, u32) -> u8)> = vec![(1024, 512, val)];
        if overview {
            levels.push((512, 512, val));
        }
        let files = BTreeMap::from([(sid, build_ungeoref_multi_ifd_tiff(&levels))]);
        let view = |engine: &mut Engine, x: f64, cap: u64| {
            engine.set_native_residency_cap(cap);
            let input = vec![InputBinding::auto(sid, 0)];
            engine.submit_pixel_camera(input, camera(x), prog.clone(), vec![]);
            let (_, _, _, err) = drive_engine(engine, &files);
            (err, engine.page_pool_stats(), engine.residency_gpu_bytes())
        };
        // The whole raster, then a view beyond it: the pool stays, without a mesh.
        let warm = || {
            let mut engine = Engine::new(Config::default());
            engine.set_ledger_residency(true);
            engine.set_paged_native(true, 128);
            engine.set_native_fixed_gpu_bytes(FIXED);
            let (err, stats, full) = view(&mut engine, 0., WARM);
            assert!(err.is_none(), "{err:?}");
            let (_, away, bare) = view(&mut engine, 4096., WARM);
            assert!(bare < full && away.pool == stats.pool);
            (engine, stats, bare, full)
        };
        let (_, _, bare, full) = warm();
        for cap in [bare, full - 1, full] {
            let (mut engine, before, ..) = warm();
            let (err, stats, bytes) = view(&mut engine, 0., cap);
            assert_eq!(stats.truncated, 0, "overview {overview}, cap {cap}");
            if err.is_none() {
                assert!(bytes <= cap);
            } else {
                assert!(cap < full, "the view fits to the byte: {err:?}");
                assert_eq!(stats.pool, before.pool, "a failed view changes nothing");
            }
        }
    }
}
