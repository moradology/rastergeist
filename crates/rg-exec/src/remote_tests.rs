//! Protocol regressions through the normal submit / poll / response loop.
use super::*;
use cogzilla_codec::Compression;
use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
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
        complete_length: None,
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
    assert!(e.prefetch.store.entries[&b.key].producer.is_some());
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
