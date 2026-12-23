//! Protocol regressions through the normal submit / poll / response loop.
use super::*;
use rg_format::Compression;
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_decode::{DecodeWorker, Event, FetchDescriptor};

fn setup(codec: Compression, tile: u32, lengths: &[u32], workers: u8) -> Engine {
    let width = tile * lengths.len() as u32;
    let offsets = lengths
        .iter()
        .scan(0, |off, &len| {
            let p = *off;
            *off += u64::from(len);
            Some(p)
        })
        .collect();
    let ifd = IfdMetaBuilder::new(width, tile)
        .tile_size(tile, tile)
        .bbox([0., 0., f64::from(width), f64::from(tile)])
        .offsets_and_counts(offsets, lengths.to_vec())
        .compression(codec)
        .build();
    let index = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
    let mut e = Engine::new(Config::default());
    e.set_coalescing(0, 65536, 1, 65536);
    e.set_decode_pool(workers, 3 << 20, 64, 1, 2).unwrap();
    e.register_source_index(SourceId(0), index);
    e.submit(QuerySpec {
        inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
        window: Rect::new(0, 0, width, tile),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    });
    e
}

fn next(e: &mut Engine) -> Action {
    for _ in 0..100 {
        let a = e.poll(WorkBudget::UNLIMITED);
        if !matches!(a, Action::Yield) {
            return a;
        }
    }
    panic!("planner never yielded a protocol action");
}

fn meta(start: u64, end: u64) -> ResponseMeta {
    ResponseMeta {
        status: 206,
        content_range_start: Some(start),
        content_range_end_inclusive: Some(end - 1),
        content_length: Some(end - start),
        complete_length: Some(1 << 32),
        validator: None,
    }
}

#[test]
fn remote_oversized_zstd_replays_only_its_block_locally() {
    // Both one-pixel frames are valid. Only the first declares a Zstd
    // history size beyond the descriptor's worker reservation.
    let left = [0x28, 0xb5, 0x2f, 0xfd, 0, 0x88, 9, 0, 0, 42];
    let right = [0x28, 0xb5, 0x2f, 0xfd, 0, 0, 9, 0, 0, 87];
    let mut e = setup(Compression::Zstd, 1, &[10, 10], 1);
    let Action::DecodeFetch {
        id,
        worker,
        epoch,
        desc,
        ..
    } = next(&mut e)
    else {
        panic!("expected a remote coalesced fetch")
    };
    let d = FetchDescriptor::decode(&desc).unwrap();
    assert_eq!(d.blocks.len(), 2);
    let mut actor = DecodeWorker::default();
    actor.begin_fetch(&desc).unwrap();
    e.remote_response(id, &meta(0, 20)).unwrap();
    actor.response_begin(id, &meta(0, 20)).unwrap();
    actor.ingest(id, &[left, right].concat()).unwrap();
    actor.fetch_end(id, true).unwrap();
    let mut terminals = vec![];
    while let Some(event) = actor.next_event(64) {
        match event {
            Event::Progress { cursor, .. } => e.remote_progress(id, cursor).unwrap(),
            Event::Strip {
                key,
                generation,
                rows,
                bytes,
                ..
            } => {
                assert_eq!((key.block_idx, bytes), (1, [87u8].as_slice()));
                assert!(
                    e.ingest_rows(worker, epoch, key, generation, rows.start, bytes)
                        .unwrap()
                );
                actor.ack_rows(key, generation, rows.end);
            }
            Event::Block {
                key,
                generation,
                kind,
                ..
            } => {
                terminals.push((key.block_idx, kind));
                assert!(
                    e.remote_block_event(worker, epoch, key, generation, kind)
                        .unwrap()
                );
            }
            Event::External { .. } => panic!("unexpected external codec"),
        }
    }
    assert_eq!(
        terminals,
        [
            (0, BlockEnd::NeedsLocal),
            (1, BlockEnd::Settled { rows: 1 })
        ]
    );
    e.fetch_end(id, Ok(()));
    e.assert_arena_accounting();
    let mut gets = vec![];
    let mut outputs = [None; 2];
    loop {
        match next(&mut e) {
            Action::Fetch {
                id, offset, len, ..
            } => {
                gets.push((offset, len));
                assert_eq!((offset, len), (0, 10));
                e.response_begin(id, &meta(0, 10)).unwrap();
                e.ingest_bytes(id, &left).unwrap();
                e.fetch_end(id, Ok(()));
            }
            Action::Emit {
                rect, token, data, ..
            } => {
                for (x, p) in data.as_chunks::<4>().0.iter().enumerate() {
                    outputs[rect.x0 as usize + x] = Some(f32::from_le_bytes(*p));
                }
                e.release(token);
            }
            Action::Done { .. } => break,
            a => panic!("unexpected action {a:?}"),
        }
        e.assert_arena_accounting();
    }
    assert_eq!(gets, [(0, 10)]);
    assert_eq!(outputs, [Some(42.0), Some(87.0)]);
    assert_eq!(e.decode_pool().workers()[0].reserved(), 0);
}

#[test]
fn remote_malformed_terminals_and_obsolete_strips_leave_live_destination_intact() {
    let mut e = setup(Compression::None, 2, &[4], 1);
    let Action::DecodeFetch {
        id,
        worker,
        epoch,
        desc,
        ..
    } = next(&mut e)
    else {
        panic!("expected decode")
    };
    let b = FetchDescriptor::decode(&desc).unwrap().blocks[0];
    let (key, g) = (b.key, b.generation);
    e.remote_response(id, &meta(0, 4)).unwrap();
    e.remote_progress(id, 4).unwrap();
    let reserved = e.decode_pool().workers()[0].reserved();
    assert!(
        !e.ingest_rows(worker, epoch.wrapping_sub(1), key, g, 0, &[99, 99])
            .unwrap()
    );
    assert!(
        !e.ingest_rows(worker, epoch, key, g + 1, 0, &[99, 99])
            .unwrap()
    );
    assert!(
        !e.ingest_rows(worker + 1, epoch, key, g, 0, &[99, 99])
            .unwrap()
    );
    assert!(!e.ingest_rows(worker, epoch, key, g, 1, &[99, 99]).unwrap());
    assert!(e.ingest_rows(worker, epoch, key, g, 0, &[99]).is_err());
    assert!(
        e.remote_block_event(worker, epoch, key, g, BlockEnd::Settled { rows: 2 })
            .is_err()
    );
    assert_eq!(e.decode_pool().workers()[0].reserved(), reserved);
    assert!(
        e.ingest_rows(worker, epoch, key, g, 0, &[10, 11, 12, 13])
            .unwrap()
    );
    assert!(
        e.remote_block_event(worker, epoch, key, g, BlockEnd::Settled { rows: 2 })
            .unwrap()
    );
    assert!(!e.ingest_rows(worker, epoch, key, g, 0, &[99, 99]).unwrap());
    e.fetch_end(id, Ok(()));
    e.assert_arena_accounting();
    let Action::Emit { token, data, .. } = next(&mut e) else {
        panic!("expected rendered tile")
    };
    let pixels: Vec<_> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| f32::from_le_bytes(*p))
        .collect();
    assert_eq!(pixels, [10., 11., 12., 13.]);
    e.release(token);
    assert!(matches!(next(&mut e), Action::Done { .. }));
}

fn remote_strip(e: &mut Engine) -> (FetchId, StripId) {
    let Action::DecodeFetch {
        id,
        worker,
        epoch,
        desc,
        ..
    } = next(e)
    else {
        panic!("expected decode")
    };
    let b = FetchDescriptor::decode(&desc).unwrap().blocks[0];
    e.remote_response(id, &meta(0, 4)).unwrap();
    e.remote_progress(id, 4).unwrap();
    let strip = StripId {
        worker,
        epoch,
        key: b.key,
        generation: b.generation,
        row_start: 0,
    };
    (id, strip)
}

#[test]
fn reserved_rows_are_written_in_place_and_published_only_by_a_matching_commit() {
    let mut e = setup(Compression::None, 2, &[4], 1);
    let (id, first) = remote_strip(&mut e);
    let StripId {
        worker,
        epoch,
        key,
        generation,
        ..
    } = first;

    // Every identity, ordering and bounds check holds before any byte is lent.
    for stale in [
        StripId {
            epoch: epoch.wrapping_sub(1),
            ..first
        },
        StripId {
            generation: generation + 1,
            ..first
        },
        StripId {
            worker: worker + 1,
            ..first
        },
        StripId {
            worker: u8::MAX,
            ..first
        },
        StripId {
            row_start: 1,
            ..first
        },
    ] {
        assert!(e.reserve_rows(stale, 2).unwrap().is_none());
        assert!(e.commit_rows(stale, 2).is_err());
    }
    for malformed in [0, 1, 3, 6] {
        assert!(e.reserve_rows(first, malformed).is_err());
        assert!(e.commit_rows(first, malformed).is_err());
    }
    assert!(e.commit_rows(first, 2).is_err());

    // A reservation is exact, single use, and invisible until committed.
    let rows = e.reserve_rows(first, 2).unwrap().unwrap();
    assert_eq!(rows.len(), 2);
    let address = rows.as_ptr();
    rows.copy_from_slice(&[10, 11]);
    assert!(
        e.remote_block_event(
            worker,
            epoch,
            key,
            generation,
            BlockEnd::Stopped { rows: 1 }
        )
        .is_err()
    );
    assert!(e.commit_rows(first, 4).is_err());
    assert!(e.commit_rows(first, 2).is_err());
    let rows = e.reserve_rows(first, 2).unwrap().unwrap();
    assert_eq!((rows.as_ptr(), &*rows), (address, &[10, 11][..]));
    assert!(e.commit_rows(first, 2).unwrap());
    assert!(e.commit_rows(first, 2).is_err());
    assert!(e.reserve_rows(first, 2).unwrap().is_none());

    // The next strip lands directly after the first, without a staging copy.
    let second = StripId {
        row_start: 1,
        ..first
    };
    assert!(e.reserve_rows(second, 4).is_err());
    let rows = e.reserve_rows(second, 2).unwrap().unwrap();
    assert_eq!(rows.as_ptr(), address.wrapping_add(2));
    rows.copy_from_slice(&[12, 13]);
    // A superseded reservation cannot be committed in place of the latest one.
    assert!(e.reserve_rows(first, 2).unwrap().is_none());
    assert!(e.commit_rows(second, 2).is_err());
    assert!(e.reserve_rows(second, 2).unwrap().is_some());
    assert!(e.commit_rows(second, 2).unwrap());
    assert!(
        e.remote_block_event(
            worker,
            epoch,
            key,
            generation,
            BlockEnd::Settled { rows: 2 }
        )
        .unwrap()
    );
    assert!(e.reserve_rows(second, 2).unwrap().is_none());
    e.fetch_end(id, Ok(()));
    e.assert_arena_accounting();
    let Action::Emit { token, data, .. } = next(&mut e) else {
        panic!("expected rendered tile")
    };
    assert_eq!(
        data.as_slice(),
        [10_f32, 11., 12., 13.].map(f32::to_le_bytes).as_flattened()
    );
    e.release(token);
    assert!(matches!(next(&mut e), Action::Done { .. }));
}

#[test]
fn reservation_does_not_survive_worker_loss_or_cancel_between_reserve_and_commit() {
    // The lane dies after the host wrote its rows: the replayed generation
    // must not inherit the watermark of the lost one.
    let mut e = setup(Compression::None, 2, &[4], 1);
    let (_, strip) = remote_strip(&mut e);
    e.reserve_rows(strip, 4).unwrap().unwrap().fill(99);
    e.decoder_lost(strip.worker);
    assert!(!e.commit_rows(strip, 4).unwrap());
    assert!(e.reserve_rows(strip, 4).unwrap().is_none());
    e.assert_arena_accounting();

    // The query is cancelled mid-strip and its block is forgotten.
    let mut e = setup(Compression::None, 2, &[4], 1);
    let (_, strip) = remote_strip(&mut e);
    e.reserve_rows(strip, 2).unwrap().unwrap().fill(99);
    e.cancel_active();
    assert!(!e.commit_rows(strip, 2).unwrap());
    assert!(e.reserve_rows(strip, 2).unwrap().is_none());
    e.assert_arena_accounting();
}

// Gray 8x8 baseline JPEG: DQT=1, one DC=0 code and one EOB code.
// The entropy byte (00 + six pad bits) is followed by EOI.
fn gray_jpeg() -> Vec<u8> {
    let mut jpeg = vec![0xff, 0xd8, 0xff, 0xdb, 0, 67, 0];
    jpeg.extend([1; 64]);
    for table in [0, 16] {
        jpeg.extend([0xff, 0xc4, 0, 20, table, 1]);
        jpeg.extend([0; 15]);
        jpeg.push(0);
    }
    jpeg.extend([0xff, 0xc0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    jpeg.extend([0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, 0x3f, 0xff, 0xd9]);
    jpeg
}

#[test]
fn external_failure_reuses_charged_destination_and_settles_zune_pixels() {
    let bytes = gray_jpeg();
    let mut e = setup(Compression::Jpeg, 8, &[bytes.len() as u32], 0);
    e.set_external_jpeg(true);
    let Action::Fetch { id, .. } = next(&mut e) else {
        panic!("expected planner GET")
    };
    let before = e.arena.used();
    e.response_begin(id, &meta(0, bytes.len() as u64)).unwrap();
    e.ingest_bytes(id, &bytes).unwrap();
    e.fetch_end(id, Ok(()));
    let Action::ExternalDecode {
        key,
        generation,
        bytes: spliced,
        ..
    } = next(&mut e)
    else {
        panic!("expected external JPEG")
    };
    assert_eq!(spliced, bytes);
    e.external_failed(key, generation).unwrap();
    assert_eq!(e.arena.used(), 64);
    assert!(before > e.arena.used());
    e.assert_arena_accounting();
    let Action::Emit { token, data, .. } = next(&mut e) else {
        panic!("expected gray tile")
    };
    assert_eq!(data.as_slice(), 128_f32.to_le_bytes().repeat(64));
    e.release(token);
    assert!(matches!(next(&mut e), Action::Done { .. }));
}

#[test]
fn remote_tee_requires_validated_generation_and_discards_unsettled_bytes_on_loss() {
    let mut e = setup(Compression::None, 4, &[16, 16], 1);
    e.cfg.demotion_tee = true;
    e.cfg.compressed_bytes = 16;
    e.use_adaptive_coalescing();
    e.set_prefetch(PrefetchPolicy {
        enabled: true,
        ..Default::default()
    });
    e.set_forecast(Some(rg_plan::predict::CameraForecast {
        bounds: [0., 0., 8., 4.],
        viewport_px: [8, 4],
        v: [50., 0.],
        vz: 0.,
        sigma: 0.,
        sigma_z: 0.,
        tau_d: None,
        anchor: None,
        reversal_rate: 0.,
        intent: None,
    }));
    let Action::DecodeFetch {
        id,
        epoch,
        worker,
        desc,
        ..
    } = next(&mut e)
    else {
        panic!("remote decoder expected")
    };
    let d = FetchDescriptor::decode(&desc).unwrap();
    assert_eq!(d.blocks.iter().filter(|b| b.tee).count(), 1);
    let b = d.blocks.iter().find(|b| b.tee).unwrap();
    assert!(!e.remote_tee(worker, epoch, id, b.key, b.generation, 0, &[0; 8]));
    e.remote_response(id, &meta(d.start, d.end)).unwrap();
    assert!(!e.remote_tee(worker, epoch + 1, id, b.key, b.generation, 0, &[0; 8]));
    assert!(!e.remote_tee(worker + 1, epoch, id, b.key, b.generation, 0, &[0; 8]));
    assert!(!e.remote_tee(worker, epoch, id, b.key, b.generation + 1, 0, &[0; 8]));
    assert!(e.remote_tee(worker, epoch, id, b.key, b.generation, 0, &[0; 8]));
    assert!(!e.remote_tee(worker, epoch, id, b.key, b.generation, 0, &[0; 8]));
    assert!(!e.remote_tee(worker, epoch, id, b.key, b.generation, 8, &[0; 9]));
    assert!(e.remote_tee(worker, epoch, id, b.key, b.generation, 8, &[0; 8]));
    assert!(e.prefetch.store.entries()[&b.key].producer.is_some());
    assert_eq!(e.prefetch_stats().compressed_bytes, 16);
    e.decoder_lost(worker);
    let s = e.prefetch_stats();
    assert_eq!(
        (
            s.compressed_bytes,
            s.issued_bytes,
            s.hit_bytes,
            s.miss_bytes
        ),
        (0, 0, 0, 0)
    );
    assert!(!e.remote_tee(worker, epoch, id, b.key, b.generation, 0, &[0; 8]));
}

#[test]
fn activate_decoder_succeeds_during_discovery_and_evicts_warm_blocks_when_running() {
    let ifd = IfdMetaBuilder::new(32, 16)
        .tile_size(16, 16)
        .bbox([0., 0., 32., 16.])
        .offsets_and_counts(vec![0, 256], vec![256, 256])
        .compression(Compression::None)
        .build();
    let index = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();

    // 1. Activation during Discovery (before headers arrive / before planning).
    let mut e = Engine::new(Config {
        arena_bytes: 8 << 20,
        ..Default::default()
    });
    e.submit(QuerySpec {
        inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
        window: Rect::new(0, 0, 32, 16),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    });
    assert!(
        e.query.as_ref().unwrap().phase.is_planning(),
        "query should be in Discovering before source metadata arrives"
    );
    assert!(e.activate_decoder(0, 2 << 20, 64, 1, 2));
    assert!(e.activate_decoder(1, 2 << 20, 64, 1, 2));
    assert_eq!(e.decode_pool().live_lanes(), 2);
    assert_eq!(e.planner_budget(), 4 << 20);

    // 2. Lazy activation during Running when warm cached blocks fill the arena.
    let mut e2 = Engine::new(Config {
        arena_bytes: 6 << 20,
        ..Default::default()
    });
    e2.register_source_index(SourceId(0), index.clone());
    // Fill warm cache with a settled block from a completed query (simulated by a large tile).
    let big_ifd = IfdMetaBuilder::new(1024, 1024)
        .tile_size(1024, 1024)
        .bbox([0., 0., 1024., 1024.])
        .offsets_and_counts(vec![0], vec![1024 * 1024])
        .compression(Compression::None)
        .build();
    let big_index = CogIndexBuilder::from_ifd(big_ifd).epsg(3857).build();
    e2.register_source_index(SourceId(1), big_index);
    // Warm up SourceId(1) so 1 MiB of warm block sits in arena.
    e2.submit(QuerySpec {
        inputs: vec![InputBinding::fixed(SourceId(1), 0, 0)],
        window: Rect::new(0, 0, 1024, 1024),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    });
    let payload = vec![7u8; 1024 * 1024];
    loop {
        match next(&mut e2) {
            Action::Fetch { id, .. } => {
                e2.response_begin(id, &meta(0, payload.len() as u64)).unwrap();
                e2.ingest_bytes(id, &payload).unwrap();
                e2.fetch_end(id, Ok(()));
            }
            Action::Emit { token, .. } => e2.release(token),
            Action::Done { .. } => break,
            a => panic!("unexpected action {a:?}"),
        }
    }
    assert!(e2.arena.used() >= 1024 * 1024);
    // Now start a second query on SourceId(0) and transition it to Running.
    e2.submit(QuerySpec {
        inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
        window: Rect::new(0, 0, 32, 16),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    });
    // Advance into Running (emits first Fetch).
    let Action::Fetch { .. } = next(&mut e2) else {
        panic!("expected Fetch");
    };
    // Shrink arena via activate_decoder by 5.5 MiB (leaving 512 KiB < 1 MiB warm block).
    // Without eviction this fails; with eviction of the cold warm block it succeeds!
    assert!(e2.activate_decoder(0, (5 << 20) + (512 << 10), 64, 1, 2));
    assert_eq!(e2.decode_pool().live_lanes(), 1);
    assert!(e2.arena.used() <= e2.planner_budget());
    e2.assert_arena_accounting();
}

#[test]
fn mosaic_http_ranges_are_identical_with_decode_workers_enabled_vs_disabled() {
    // 6-scene mosaic on a single Multiplexed (HTTP/2) origin with adaptive coalescing
    // and a tight worker_decode_bytes_per_sec prior that would shatter single-source
    // spans if decode_lanes were coupled to range coalescing.
    let tile = 16u32;
    let width = tile * 4;
    let block_len = (tile * tile) as u32;
    let offsets = vec![0, u64::from(block_len), u64::from(block_len * 2), u64::from(block_len * 3)];
    let lengths = vec![block_len; 4];

    let run = |workers: u8, activate_during_discovery: bool| -> (Vec<(SourceId, u64, u64)>, BTreeSet<u8>) {
        let mut e = Engine::new(Config {
            arena_bytes: 32 << 20,
            worker_decode_bytes_per_sec: 18_000,
            paged_native: false,
            ..Default::default()
        });
        e.use_adaptive_coalescing();
        let mut scenes = Vec::new();
        let mut indices = Vec::new();
        for s in 0..6u32 {
            let source = SourceId(s);
            let x0 = f64::from(s * width);
            let ifd = IfdMetaBuilder::new(width, tile)
                .tile_size(tile, tile)
                .bbox([x0, 0., x0 + f64::from(width), f64::from(tile)])
                .offsets_and_counts(offsets.clone(), lengths.clone())
                .compression(Compression::None)
                .build();
            let index = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
            e.set_transport(source, 0, Transport::Multiplexed);
            if !activate_during_discovery {
                e.register_source_index(source, index.clone());
            }
            indices.push((source, index));
            scenes.push(MosaicScene {
                inputs: vec![InputBinding::auto(source, 0)],
                bounds: Some([x0, 0., x0 + f64::from(width), f64::from(tile)]),
            });
        }
        if workers > 0 && !activate_during_discovery {
            for w in 0..workers {
                assert!(e.activate_decoder(w, 2 << 20, 4096, 2, 16));
            }
        }
        let camera = Camera3857 {
            bounds: [0., 0., f64::from(6 * width), f64::from(tile)],
            width: 6 * width,
            height: tile,
        };
        e.submit_native_mosaic(
            scenes,
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            BTreeMap::new(),
        );
        if activate_during_discovery {
            for w in 0..workers {
                assert!(e.activate_decoder(w, 2 << 20, 4096, 2, 16));
            }
            // Simulate completion of the parsers started by submit_native_mosaic.
            for (source, index) in indices {
                e.sources.finish_parse(source, index);
            }
        }
        let mut ranges = Vec::new();
        let mut used_workers = BTreeSet::new();
        let mut actors: BTreeMap<u8, DecodeWorker> = BTreeMap::new();
        let mut pending_local = Vec::new();
        let mut pending_remote = Vec::new();
        loop {
            match next(&mut e) {
                Action::PlannedGeometry(_) | Action::NativeView(_) | Action::GpuLayer(_) => {}
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => {
                    ranges.push((source, offset, len));
                    pending_local.push((id, offset, len));
                }
                Action::DecodeFetch {
                    id,
                    worker,
                    epoch,
                    desc,
                    ..
                } => {
                    let d = FetchDescriptor::decode(&desc).unwrap();
                    let len = d.end - d.start;
                    ranges.push((d.source, d.start, len));
                    used_workers.insert(worker);
                    pending_remote.push((id, worker, epoch, d.start, d.end, desc));
                }
                Action::Emit { token, .. } | Action::NativeStrip { token, .. } => e.release(token),
                Action::Idle => {
                    for (id, offset, len) in pending_local.drain(..) {
                        let body = vec![42u8; len as usize];
                        e.response_begin(id, &meta(offset, offset + len)).unwrap();
                        e.ingest_bytes(id, &body).unwrap();
                        e.fetch_end(id, Ok(()));
                    }
                    for (id, worker, epoch, start, end, desc) in pending_remote.drain(..) {
                        let len = end - start;
                        let actor = actors.entry(worker).or_default();
                        actor.begin_fetch(&desc).unwrap();
                        let body = vec![42u8; len as usize];
                        e.remote_response(id, &meta(start, end)).unwrap();
                        actor.response_begin(id, &meta(start, end)).unwrap();
                        actor.ingest(id, &body).unwrap();
                        actor.fetch_end(id, true).unwrap();
                        while let Some(ev) = actor.next_event(4096) {
                            match ev {
                                Event::Progress { cursor, .. } => {
                                    e.remote_progress(id, cursor).unwrap();
                                }
                                Event::Strip {
                                    key,
                                    generation,
                                    rows,
                                    bytes,
                                    ..
                                } => {
                                    assert!(
                                        e.ingest_rows(worker, epoch, key, generation, rows.start, bytes)
                                            .unwrap()
                                    );
                                    actor.ack_rows(key, generation, rows.end);
                                }
                                Event::Block {
                                    key,
                                    generation,
                                    kind,
                                    ..
                                } => {
                                    assert!(
                                        e.remote_block_event(worker, epoch, key, generation, kind)
                                            .unwrap()
                                    );
                                }
                                Event::External { .. } => panic!("unexpected external decode"),
                            }
                        }
                        e.fetch_end(id, Ok(()));
                    }
                }
                Action::Done { .. } => break,
                a => panic!("unexpected action {a:?}"),
            }
        }
        ranges.sort();
        (ranges, used_workers)
    };

    let (ranges_0, workers_0) = run(0, false);
    let (ranges_2_early, workers_2_early) = run(2, false);
    let (ranges_2_disc, workers_2_disc) = run(2, true);

    assert!(workers_0.is_empty());
    assert_eq!(workers_2_early, BTreeSet::from([0, 1]), "both decode workers must share mosaic decode work");
    assert_eq!(workers_2_disc, BTreeSet::from([0, 1]), "discovery-activated workers must share mosaic decode work");
    assert_eq!(
        ranges_2_early, ranges_0,
        "early decode workers must emit identical HTTP ranges (GETs and bytes) to 0 workers"
    );
    assert_eq!(
        ranges_2_disc, ranges_0,
        "discovery-activated decode workers must emit identical HTTP ranges (GETs and bytes) to 0 workers"
    );
}

#[test]
fn activate_decoder_never_evicts_live_blocks_or_mutates_on_infeasible_activation() {
    // 1x2 grid of 1024x1024 tiles (1 MiB each) on SourceId(0), plus a disposable
    // 1 MiB Warm tile on SourceId(1).
    // With arena_bytes = 4 MiB and band_rows = 16:
    //   - min_sim.peak_decoded_bytes = 1 MiB, max unit output = 1024 * 16 * 4 = 64 KiB
    //   - So min_sim passes for limit = 1.5 MiB (2.5 MiB worker), forcing
    //     reclaim_warm_for() to execute directly!
    //   - Live arena has: 1 MiB Warm (SourceId(1)) + 1 MiB Live (SourceId(0) tile 0)
    //     + 1 MiB Pinned/Decoding (SourceId(0) tile 1) = 3 MiB.
    //   - To reach limit = 1.5 MiB (target = 1.5 MiB - 64 KiB), deficit is ~1.56 MiB,
    //     which exceeds the 1 MiB disposable Warm tile. reclaim_warm_for() MUST
    //     return false with ZERO mutation (Warm tile still present, blocks_evicted == 0).
    //   - Then for a 1.5 MiB worker (limit = 2.5 MiB, deficit ~576 KiB <= 1 MiB Warm),
    //     reclaim_warm_for() evicts ONLY the Warm tile and keeps the Live tile intact.
    let ifd0 = IfdMetaBuilder::new(2048, 1024)
        .tile_size(1024, 1024)
        .bbox([0., 0., 2048., 1024.])
        .offsets_and_counts(vec![0, 1024 * 1024], vec![1024 * 1024, 1024 * 1024])
        .compression(Compression::None)
        .build();
    let ifd1 = IfdMetaBuilder::new(1024, 1024)
        .tile_size(1024, 1024)
        .bbox([0., 0., 1024., 1024.])
        .offsets_and_counts(vec![0], vec![1024 * 1024])
        .compression(Compression::None)
        .build();
    let mut e = Engine::new(Config {
        arena_bytes: 4 << 20,
        streaming_band_rows: 16,
        ..Default::default()
    });
    e.register_source_index(SourceId(0), CogIndexBuilder::from_ifd(ifd0).epsg(3857).build());
    e.register_source_index(SourceId(1), CogIndexBuilder::from_ifd(ifd1).epsg(3857).build());
    let payload = vec![3u8; 1024 * 1024];

    // Warm up disposable SourceId(1) tile 0 (1 MiB) and SourceId(0) tile 0 (1 MiB).
    for src in [SourceId(1), SourceId(0)] {
        e.submit(QuerySpec {
            inputs: vec![InputBinding::fixed(src, 0, 0)],
            window: Rect::new(0, 0, 1024, 1024),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: Program::compile(&Expr::band(0)).unwrap(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        });
        loop {
            match next(&mut e) {
                Action::Fetch { id, .. } => {
                    e.response_begin(id, &meta(0, payload.len() as u64)).unwrap();
                    e.ingest_bytes(id, &payload).unwrap();
                    e.fetch_end(id, Ok(()));
                }
                Action::Emit { token, .. } => e.release(token),
                Action::Done { .. } => break,
                a => panic!("unexpected action {a:?}"),
            }
        }
    }
    let warm_key = BlockKey {
        source: SourceId(1),
        ifd: 0,
        block_idx: 0,
    };
    let live_key = BlockKey {
        source: SourceId(0),
        ifd: 0,
        block_idx: 0,
    };
    assert!(e.blocks.contains_key(&warm_key));
    assert!(e.blocks.contains_key(&live_key));

    // Submit a 2-tile query on SourceId(0) so live_key has remaining uses (Residency::Live)
    // and tile 1 is admitted/decoding (1 MiB pinned). warm_key is Residency::Warm (1 MiB).
    e.submit(QuerySpec {
        inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
        window: Rect::new(0, 0, 2048, 1024),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    });
    let Action::Fetch { .. } = next(&mut e) else {
        panic!("expected Fetch for tile 1");
    };
    // Verify min_sim passes for limit = 1.5 MiB so reclaim_warm_for() is exercised directly.
    let min_sim = e.query.as_ref().unwrap().stats.min_sim.unwrap();
    let max_out = e
        .query
        .as_ref()
        .unwrap()
        .plan()
        .unwrap()
        .units
        .iter()
        .map(|u| u.output_bytes(PixelFormat::F32))
        .max()
        .unwrap();
    let infeasible_worker = (2 << 20) + (512 << 10); // limit = 1.5 MiB
    assert!(
        min_sim.peak_decoded_bytes + max_out <= (4 << 20) - infeasible_worker,
        "min_sim must pass so reclaim_warm_for() runs directly"
    );

    // Snapshot before failed activation.
    let used_before = e.arena.used();
    let blocks_before = e.blocks.len();
    let evicted_before = e.query.as_ref().unwrap().stats.blocks_evicted;
    assert!(!e.activate_decoder(0, infeasible_worker, 64, 1, 2));
    assert_eq!(e.decode_pool().live_lanes(), 0);
    assert_eq!(e.arena.used(), used_before, "infeasible reclaim_warm_for must not mutate arena");
    assert_eq!(e.blocks.len(), blocks_before, "infeasible reclaim_warm_for must not drop warm blocks");
    assert_eq!(e.query.as_ref().unwrap().stats.blocks_evicted, evicted_before);
    assert!(e.blocks.contains_key(&warm_key));
    assert!(e.blocks.contains_key(&live_key));

    // Now request a 1.5 MiB worker (limit = 2.5 MiB): evicting ONLY warm_key suffices.
    assert!(e.activate_decoder(0, (1 << 20) + (512 << 10), 64, 1, 2));
    assert_eq!(e.decode_pool().live_lanes(), 1);
    assert!(!e.blocks.contains_key(&warm_key), "disposable warm block should be evicted");
    assert!(e.blocks.contains_key(&live_key), "Residency::Live block must be preserved");
    assert!(e.arena.used() <= e.planner_budget());
    e.assert_arena_accounting();
}

#[test]
fn mosaic_credit_exhaustion_falls_back_to_local_fetch_without_stalling() {
    // 2-scene mosaic with 1 decode worker whose budget fits exactly 1 scene fetch.
    // The first scene dispatches remotely (Action::DecodeFetch); while it holds the
    // worker's credit, the second scene hits WaitForCredit and falls back to local
    // Action::Fetch instead of stalling.
    let tile = 64u32;
    let block_len = tile * tile;
    let mut e = Engine::new(Config {
        arena_bytes: 16 << 20,
        paged_native: false,
        ..Default::default()
    });
    let mut scenes = Vec::new();
    for s in 0..2u32 {
        let source = SourceId(s);
        let x0 = f64::from(s * tile);
        let ifd = IfdMetaBuilder::new(tile, tile)
            .tile_size(tile, tile)
            .bbox([x0, 0., x0 + f64::from(tile), f64::from(tile)])
            .offsets_and_counts(vec![0], vec![block_len])
            .compression(Compression::None)
            .build();
        e.register_source_index(source, CogIndexBuilder::from_ifd(ifd).epsg(3857).build());
        scenes.push(MosaicScene {
            inputs: vec![InputBinding::auto(source, 0)],
            bounds: Some([x0, 0., x0 + f64::from(tile), f64::from(tile)]),
        });
    }
    // Size 1 worker so it fits exactly 1 fetch, causing the 2nd fetch to hit WaitForCredit.
    let fixed = rg_decode::STAGING_BYTES + 4096;
    let exact_one_fetch = rg_decode::fetch_overhead(1).unwrap()
        + rg_decode::BlockDescriptor {
            key: BlockKey {
                source: SourceId(0),
                ifd: 0,
                block_idx: 0,
            },
            generation: 1,
            offset: 0,
            len: block_len,
            stop_row: None,
            spec: rg_format::BlockSpec {
                width: tile,
                height: tile,
                sample_type: rg_core::SampleType::Uint8,
                layout: rg_format::SampleLayout::Interleaved { spp: 1 },
                band_layout: rg_format::BandLayout::Together,
                encoding: rg_format::BlockEncoding::Raw,
                predictor: rg_format::SampleEncoding::None,
                byte_order: rg_core::ByteOrder::Little,
                interpretation: rg_format::SampleInterpretation::Gray,
                nodata: None,
            },
            sink_mode: rg_format::SinkMode::Window { rows: 16 },
            tee: false,
            jpeg_path: rg_decode::JpegPath::Zune,
        }
        .footprint()
        .unwrap();
    assert!(e.activate_decoder(0, fixed + exact_one_fetch, 4096, 1, 16));
    let camera = Camera3857 {
        bounds: [0., 0., f64::from(2 * tile), f64::from(tile)],
        width: 2 * tile,
        height: tile,
    };
    e.submit_native_mosaic(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        BTreeMap::new(),
    );
    let mut remote_count = 0usize;
    let mut local_count = 0usize;
    loop {
        match next(&mut e) {
            Action::PlannedGeometry(_) | Action::NativeView(_) | Action::GpuLayer(_) => {}
            Action::DecodeFetch { .. } => remote_count += 1,
            Action::Fetch { .. } => local_count += 1,
            Action::Idle => break,
            a => panic!("unexpected action {a:?}"),
        }
    }
    assert_eq!(remote_count, 1, "first scene should use the decode worker");
    assert_eq!(
        local_count, 1,
        "second scene should fall back to local fetch instead of stalling on WaitForCredit"
    );
}

#[test]
fn downloaded_native_jpeg_awaiting_host_survives_supersede_but_not_cancel() {
    let bytes = gray_jpeg();
    let downloaded = |e: &mut Engine| {
        e.set_external_jpeg(true);
        let Action::Fetch { id, .. } = next(e) else {
            panic!("expected planner GET")
        };
        e.response_begin(id, &meta(0, bytes.len() as u64)).unwrap();
        e.ingest_bytes(id, &bytes).unwrap();
        e.fetch_end(id, Ok(()));
        let Action::ExternalDecode {
            key, generation, ..
        } = next(e)
        else {
            panic!("expected external JPEG")
        };
        (key, generation)
    };
    let mut e = setup(Compression::Jpeg, 8, &[bytes.len() as u32], 0);
    let (key, generation) = downloaded(&mut e);
    assert_eq!(e.residency(&key), Some(Residency::AwaitingHost));
    // A pan supersedes the query: the tile has no fetch feeding it, but it is
    // complete and only waits on the host decoder.
    e.supersede_active();
    assert_eq!(e.residency(&key), Some(Residency::AwaitingHost));
    assert!(e.external_pending(key, generation, e.epoch));
    e.external_failed(key, generation).unwrap();
    assert!(matches!(e.blocks[&key].state, BlockState::Settled { .. }));
    e.assert_arena_accounting();

    // A hard cancel bumps the epoch, so the host result can never land.
    let mut e = setup(Compression::Jpeg, 8, &[bytes.len() as u32], 0);
    let (key, _) = downloaded(&mut e);
    e.cancel_active();
    assert!(!e.blocks.contains_key(&key));
    e.assert_arena_accounting();
}

/// A two-tile JPEG COG whose left tile waits on the host decoder while a
/// replacement query, which reads only the right tile, has the engine.
fn superseded_external_decode(bytes: &[u8]) -> (Engine, BlockKey, u32) {
    replaced_external_decode(bytes, 8)
}

/// As [`superseded_external_decode`]; the replacement reads from column `x0` on.
fn replaced_external_decode(bytes: &[u8], x0: u32) -> (Engine, BlockKey, u32) {
    let len = bytes.len() as u32;
    let mut e = setup(Compression::Jpeg, 8, &[len, len], 0);
    let tile = |x0, x1| QuerySpec {
        inputs: vec![InputBinding::fixed(SourceId(0), 0, 0)],
        window: Rect::new(x0, 0, x1, 8),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    };
    e.set_external_jpeg(true);
    e.submit(tile(0, 8));
    let id = loop {
        match next(&mut e) {
            Action::Fetch { id, .. } => break id,
            Action::Cancel { .. } => {}
            a => panic!("expected planner GET, got {a:?}"),
        }
    };
    e.response_begin(id, &meta(0, u64::from(len))).unwrap();
    e.ingest_bytes(id, bytes).unwrap();
    e.fetch_end(id, Ok(()));
    let Action::ExternalDecode {
        key, generation, ..
    } = next(&mut e)
    else {
        panic!("expected external JPEG")
    };
    // Nothing is left for the replacement until the host answers.
    e.arena.set_budget(e.arena.used());
    e.submit(tile(x0, 16));
    (e, key, generation)
}

#[test]
fn replacement_waits_for_arena_held_by_superseded_external_decodes() {
    let (mut e, key, generation) = superseded_external_decode(&gray_jpeg());
    let a = next(&mut e);
    assert!(matches!(a, Action::Idle), "expected to wait, got {a:?}");
    assert_eq!(e.residency(&key), Some(Residency::AwaitingHost));
    e.external_failed(key, generation).unwrap();
    let a = next(&mut e);
    assert!(matches!(a, Action::Fetch { .. }), "expected the next GET, got {a:?}");
    e.assert_arena_accounting();
}

#[test]
fn corrupt_superseded_external_decode_does_not_fail_an_unrelated_replacement() {
    let mut bytes = gray_jpeg();
    bytes.truncate(20);
    let (mut e, key, generation) = superseded_external_decode(&bytes);
    e.external_failed(key, generation).unwrap();
    assert!(!e.blocks.contains_key(&key));
    let a = next(&mut e);
    assert!(matches!(a, Action::Fetch { .. }), "expected the next GET, got {a:?}");
    e.assert_arena_accounting();
}

#[test]
fn corrupt_external_decode_fails_a_replacement_only_while_it_still_needs_the_tile() {
    let mut bytes = gray_jpeg();
    bytes.truncate(20);
    for hidden in [false, true] {
        let (mut e, key, generation) = replaced_external_decode(&bytes, 0);
        assert!(matches!(next(&mut e), Action::Idle));
        let run = e.query.as_ref().unwrap().phase.run().unwrap();
        let on_tile: Vec<_> = (0..run.plan.units.len())
            .filter(|&i| run.plan.units[i].block_keys().contains(&key))
            .map(|i| i..i + 1)
            .collect();
        assert!(!on_tile.is_empty() && on_tile.len() < run.plan.units.len());
        if hidden {
            // A tile above proved these units hidden after the host took the decode.
            e.skip_units(on_tile);
        }
        let result = e.external_failed(key, generation);
        let a = next(&mut e);
        if hidden {
            result.unwrap();
            assert!(matches!(a, Action::Fetch { .. }), "expected the next GET, got {a:?}");
        } else {
            assert!(result.is_err());
            assert!(matches!(a, Action::Failed { .. }), "expected a failure, got {a:?}");
        }
        e.assert_arena_accounting();
    }
}

#[test]
fn superseded_decodes_do_not_count_for_a_query_that_never_reads_them() {
    for native in [true, false] {
        let (mut e, key, generation) = superseded_external_decode(&gray_jpeg());
        assert!(matches!(next(&mut e), Action::Idle));
        if native {
            let epoch = e.epoch;
            assert!(
                e.ingest_rows(u8::MAX, epoch, key, generation, 0, &[7; 64])
                    .unwrap()
            );
            assert!(
                e.remote_block_event(
                    u8::MAX,
                    epoch,
                    key,
                    generation,
                    rg_decode::BlockEnd::Settled { rows: 8 },
                )
                .unwrap()
            );
        } else {
            e.external_failed(key, generation).unwrap();
        }
        assert_eq!(e.residency(&key), Some(Residency::Warm));
        let paths = e.query.as_ref().unwrap().stats.decode_paths;
        assert_eq!(paths, crate::DecodePaths::default());
        e.assert_arena_accounting();
    }
}

/// A decode that lands after its tile was hidden is not the query's work. One whose tile fed a
/// unit is, even at zero remaining uses.
#[test]
fn a_late_decode_counts_only_if_its_tile_fed_a_unit() {
    for (fed, native) in [(false, false), (false, true), (true, false), (true, true)] {
        let (mut e, key, generation) = replaced_external_decode(&gray_jpeg(), 0);
        assert!(matches!(next(&mut e), Action::Idle));
        if fed {
            let run = e.query.as_mut().unwrap().phase.run_mut().unwrap();
            run.units.force(0, crate::query::UnitState::Done);
        } else {
            e.skip_units(vec![0..1]);
        }
        assert_eq!(e.remaining_uses(&key), 0);
        if native {
            let (epoch, end) = (e.epoch, rg_decode::BlockEnd::Settled { rows: 8 });
            e.ingest_rows(u8::MAX, epoch, key, generation, 0, &[7; 64]).unwrap();
            e.remote_block_event(u8::MAX, epoch, key, generation, end).unwrap();
        } else {
            e.external_failed(key, generation).unwrap();
        }
        let stats = &e.query.as_ref().unwrap().stats;
        let paths = stats.decode_paths;
        let count = u32::from(fed);
        let want = if native { [count, 0, 0] } else { [0, count, count] };
        let got = [paths.native_jpeg, paths.zune_jpeg, paths.native_fallbacks];
        assert_eq!(got, want, "fed {fed}, native {native}");
        assert_eq!(stats.early_stop.rows_decoded, 8 * u64::from(count));
        e.assert_arena_accounting();
    }
}

#[test]
fn metadata_pressure_preserves_queued_and_dispatched_external_decode() {
    let bytes = gray_jpeg();
    let mut e = setup(Compression::Jpeg, 8, &[bytes.len() as u32], 0);
    e.set_external_jpeg(true);
    let Action::Fetch { id, .. } = next(&mut e) else {
        panic!()
    };
    e.response_begin(id, &meta(0, bytes.len() as u64)).unwrap();
    e.ingest_bytes(id, &bytes).unwrap();
    e.fetch_end(id, Ok(()));
    // Isolate the decoder pin from the previously displayed view.
    e.last_rendered = None;
    e.cfg.source_cache_entries = 0;
    e.supersede_active();
    assert!(e.has_source_metadata(SourceId(0)));
    let Action::ExternalDecode {
        key, generation, ..
    } = next(&mut e)
    else {
        panic!("lost queued JPEG decode");
    };
    e.trim_source_cache();
    assert_eq!(e.residency(&key), Some(Residency::AwaitingHost));
    assert!(e.external_pending(key, generation, e.epoch));
    e.external_failed(key, generation).unwrap();
    e.trim_source_cache();
    assert!(!e.has_source_metadata(key.source));
    e.assert_arena_accounting();
}
