//! Controlled speculative ranges driven through the ordinary foreground
//! submit/response/poll protocol. Synthetic arrival boundaries expose races
//! a completed-cache-only test would miss.
use super::*;
use cogzilla_codec::Compression;
use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_transport::ShareSink;

const SOURCE: SourceId = SourceId(7);
fn engine() -> Engine {
    let mut e = Engine::new(Config::default());
    e.set_prefetch(PrefetchPolicy {
        enabled: true,
        ..Default::default()
    });
    e.set_transport(SOURCE, 1, Transport::Multiplexed);
    e.set_clock_ms(0.);
    e
}
fn block(i: u32, len: u32) -> CoalescedBlock {
    CoalescedBlock {
        key: BlockKey {
            source: SOURCE,
            ifd: 0,
            block_idx: i,
        },
        object: rg_core::ObjectId::ROOT,
        offset: 4096 + u64::from(i) * u64::from(len),
        len,
    }
}
fn index(e: &mut Engine, side: u32, count: u32, len: u32, codec: Compression) {
    let width = side * count;
    let ifd = IfdMetaBuilder::new(width, side)
        .tile_size(side, side)
        .bbox([0., 0., f64::from(width), f64::from(side)])
        .offsets_and_counts(
            (0..count).map(|i| block(i, len).offset).collect(),
            vec![len; count as usize],
        )
        .compression(codec)
        .build();
    e.register_source_index(SOURCE, CogIndexBuilder::from_ifd(ifd).epsg(3857).build());
}
fn submit(e: &mut Engine, rect: Rect) -> QueryId {
    e.submit(QuerySpec {
        inputs: vec![InputBinding::fixed(SOURCE, 0, 0)],
        window: rect,
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    })
}
fn response(start: u64, size: usize, etag: &str) -> ResponseMeta {
    ResponseMeta {
        status: 206,
        content_range_start: Some(start),
        content_range_end_inclusive: Some(start + size as u64 - 1),
        content_length: Some(size as u64),
        complete_length: None,
        validator: Some(etag.into()),
    }
}
fn issued(e: &mut Engine, blocks: &[CoalescedBlock]) -> FetchId {
    let id = e.alloc_fetch_id();
    for &b in blocks {
        e.prefetch
            .store
            .reserve(b, id, CompressedOrigin::Speculative, 0.8, 0., 0);
        e.prefetch.governor.issue(u64::from(b.len), 0.8);
    }
    let last = blocks.last().unwrap();
    e.fetches.insert(
        id,
        Fetch::blocks(
            SOURCE,
            blocks[0].offset..last.offset + u64::from(last.len),
            blocks.to_vec(),
            FetchOwner::Speculative,
            DrainPolicy::MULTIPLEXED,
        )
        .issued(),
    );
    id
}
fn drain(
    e: &mut Engine,
    q: QueryId,
    mut fetch: impl FnMut(&mut Engine, FetchId, u64, u64),
) -> Vec<f32> {
    let mut pixels = Vec::new();
    for _ in 0..300 {
        match e.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                class: FetchClass::Foreground,
                id,
                offset,
                len,
                ..
            } => fetch(e, id, offset, len),
            Action::Emit {
                token,
                data,
                format,
                ..
            } => {
                pixels.extend(data.as_chunks::<4>().0.iter().map(|p| match format {
                    PixelFormat::F32 => f32::from_le_bytes(*p),
                    PixelFormat::R32ui => rg_core::r32ui::decode(u32::from_le_bytes(*p)).unwrap(),
                    other => panic!("unexpected format {other:?}"),
                }));
                e.release(token);
            }
            Action::Done { query, .. } => {
                assert_eq!(q, query);
                return pixels;
            }
            Action::Yield | Action::Idle | Action::Cancel { .. } => {}
            other => panic!("unexpected foreground action {other:?}"),
        }
    }
    panic!("query {:?} did not terminate", q)
}

#[test]
fn promotion_replays_prefix_then_releases_compressed_sibling_on_completion() {
    let mut e = engine();
    index(&mut e, 4, 2, 16, Compression::None);
    let (a, b) = (block(0, 16), block(1, 16));
    let id = issued(&mut e, &[a, b]);
    e.response_begin(id, &response(a.offset, 32, "v1")).unwrap();
    e.ingest_bytes(id, &[17; 6]).unwrap();
    assert!(e.blocks.is_empty());
    assert_eq!(e.arena.used(), 0);
    let q = submit(&mut e, Rect::new(0, 0, 4, 4));
    for _ in 0..40 {
        if !e.fetch_is_speculative(id) {
            break;
        }
        let a = e.poll(WorkBudget::UNLIMITED);
        assert!(
            matches!(a, Action::Yield | Action::Idle),
            "duplicate GET or cancellation {a:?}"
        );
    }
    assert_eq!(
        e.fetches[&id].owner(),
        Some(FetchOwner::SharedUntil(b.offset))
    );
    assert!(matches!(
        e.fetches[&id].shares()[0].sink,
        ShareSink::Decoder(_)
    ));
    assert_eq!(e.fetches[&id].shares()[1].sink, ShareSink::Compressed);
    let stats = e.prefetch_stats();
    assert_eq!(
        (
            stats.promoted_blocks,
            stats.promoted_bytes_saved,
            stats.hit_blocks
        ),
        (1, 6, 1)
    );
    e.ingest_bytes(id, &[39; 10]).unwrap();
    assert!(e.fetch_is_speculative(id));
    let p = drain(&mut e, q, |_, _, _, _| {
        panic!("promoted block was requested twice")
    });
    assert_eq!(p, [vec![17.; 6], vec![39.; 10]].concat());
    assert!(e.fetches.contains_key(&id));
    e.supersede_active();
    e.limit_detached();
    assert!(e.fetches.contains_key(&id));
    e.cancel_active();
    assert!(!e.fetches.contains_key(&id));
    assert_eq!(e.prefetch_stats().miss_bytes, 16);
}

#[test]
fn cancelling_a_compressed_sibling_preserves_the_finished_share_awaiting_replay() {
    let mut e = engine();
    index(&mut e, 4, 2, 16, Compression::None);
    let (a, b) = (block(0, 16), block(1, 16));
    let id = issued(&mut e, &[a, b]);
    e.response_begin(id, &response(a.offset, 32, "v1")).unwrap();
    let q = submit(&mut e, Rect::new(0, 0, 4, 4));
    for _ in 0..40 {
        if !e.fetch_is_speculative(id) {
            break;
        }
        assert!(matches!(
            e.poll(WorkBudget::UNLIMITED),
            Action::Yield | Action::Idle
        ));
    }
    assert_eq!(
        e.fetches[&id].owner(),
        Some(FetchOwner::SharedUntil(b.offset))
    );
    e.ingest_bytes(id, &[78; 16]).unwrap();
    assert!(e.fetch_is_speculative(id));
    e.set_prefetch(PrefetchPolicy::default());
    assert!(!e.has_fetch(id));
    let pixels = drain(&mut e, q, |_, _, _, _| {
        panic!("duplicate GET for a complete share")
    });
    assert_eq!(pixels, vec![78.; 16]);
    assert_eq!(
        (e.prefetch_stats().hit_bytes, e.prefetch_stats().miss_bytes),
        (16, 16)
    );
}

#[test]
fn early_row_horizon_keeps_unread_bytes_for_later_full_tile() {
    let mut e = engine();
    index(&mut e, 16, 1, 256, Compression::None);
    let b = block(0, 256);
    let id = issued(&mut e, &[b]);
    e.response_begin(id, &response(b.offset, 256, "v1"))
        .unwrap();
    e.ingest_bytes(id, &[5; 32]).unwrap();
    let prefix = submit(&mut e, Rect::new(0, 0, 16, 1));
    assert_eq!(
        drain(&mut e, prefix, |_, _, _, _| panic!("duplicate prefix")),
        vec![5.; 16]
    );
    assert!(e.fetch_is_speculative(id));
    e.ingest_bytes(id, &[27; 224]).unwrap();
    e.fetch_end(id, Ok(()));
    let full = submit(&mut e, Rect::new(0, 0, 16, 16));
    let pixels = drain(&mut e, full, |_, _, _, _| {
        panic!("early stop lost compressed suffix")
    });
    assert_eq!(pixels, [vec![5.; 32], vec![27.; 224]].concat());
    assert_eq!(e.prefetch_stats().hit_blocks, 1);
}

#[test]
fn corrupt_speculative_frame_retries_only_demanded_block() {
    let mut e = engine();
    let valid = [0x28, 0xb5, 0x2f, 0xfd, 0, 0, 9, 0, 0, 87];
    let b = block(0, valid.len() as u32);
    index(&mut e, 1, 1, b.len, Compression::Zstd);
    let id = issued(&mut e, &[b]);
    e.response_begin(id, &response(b.offset, 10, "v1")).unwrap();
    e.ingest_bytes(id, &[0u8; 10]).unwrap();
    e.fetch_end(id, Ok(()));
    let mut retries = 0;
    let q = submit(&mut e, Rect::new(0, 0, 1, 1));
    let pixels = drain(&mut e, q, |e, id, off, len| {
        assert_eq!((off, len), (b.offset, 10));
        retries += 1;
        e.response_begin(id, &response(off, 10, "v1")).unwrap();
        e.ingest_bytes(id, &valid).unwrap();
        e.fetch_end(id, Ok(()));
    });
    assert_eq!(retries, 1);
    assert_eq!(pixels, [87.]);
}

#[test]
fn ordinary_tiff_etag_change_from_speculation_restarts_same_query() {
    use cogzilla_tiff::{geotiff::encode_geotiff_f32, parse_cog};
    let tif = |v: f32| {
        encode_geotiff_f32(
            2,
            2,
            &v.to_le_bytes().repeat(4),
            [0., 0., 2., 2.],
            3857,
            false,
        )
    };
    let old = tif(11.);
    let new = tif(93.);
    let old_index = parse_cog(&old).unwrap();
    let ifd = &old_index.ifds[0];
    let b = CoalescedBlock {
        offset: ifd.tile_offsets[0],
        len: ifd.tile_byte_counts[0],
        ..block(0, 1)
    };
    let mut e = engine();
    e.register_source_index(SOURCE, old_index);
    let id = issued(&mut e, &[b]);
    e.response_begin(id, &response(b.offset, b.len as usize, "old"))
        .unwrap();
    e.fetch_end(id, Err("transient disconnect".into()));
    let q = submit(&mut e, Rect::new(0, 0, 2, 2));
    let stale = issued(&mut e, &[b]);
    e.response_begin(stale, &response(b.offset, b.len as usize, "new"))
        .unwrap();
    assert!(!e.prefetch.store.entries.contains_key(&b.key));
    assert!(!e.fetches.contains_key(&stale));
    let pixels = drain(&mut e, q, |e, id, off, len| {
        let start = off as usize;
        let body = &new[start..(start + len as usize).min(new.len())];
        let mut headers = response(off, body.len(), "new");
        headers.complete_length = Some(new.len() as u64);
        e.response_begin(id, &headers).unwrap();
        e.ingest_bytes(id, body).unwrap();
        e.fetch_end(id, Ok(()));
    });
    assert_eq!(pixels, [93.; 4]);
}

#[test]
fn governor_resolves_byte_weighted_outcomes_and_limits_reentry() {
    use crate::compressed::{Governor, MAX_PENDING};
    let chunk = 128 << 10;
    let mut g = Governor::default();
    for i in 0..4 {
        g.issue(chunk, 0.85);
        g.resolve(chunk, 0.85, false, 0., 0.4);
        if i < 3 {
            assert_eq!(g.stats.state, GovernorState::Probation);
        }
    }
    assert_eq!(g.stats.state, GovernorState::Disabled);
    assert_eq!(g.allowance(), 0);
    assert_eq!(g.stats.hit_rate, 0.);
    assert!((g.stats.brier - 0.85f64.powi(2)).abs() < 1e-8);
    g.tick(4999.);
    assert_eq!(g.allowance(), 0);
    g.tick(5000.);
    assert_eq!(g.allowance(), 256 << 10);
    g.issue(chunk, 0.9);
    g.resolve(chunk, 0.9, false, 5000., 0.4);
    g.tick(14999.);
    assert_eq!(g.allowance(), 0);
    g.tick(15000.);
    assert_eq!(g.allowance(), 256 << 10);
    let mut g = Governor::default();
    g.issue(512 << 10, 0.9);
    g.resolve(512 << 10, 0.9, true, 0., 0.4);
    assert_eq!(g.stats.state, GovernorState::Active);
    assert_eq!(g.allowance(), MAX_PENDING);
    g.issue(384 << 10, 0.5);
    g.resolve(384 << 10, 0.5, false, 0., 0.4);
    assert_eq!(g.stats.state, GovernorState::Throttled);
}

#[test]
fn idle_forecast_orders_compressed_and_decoded_warm_by_touch_then_key() {
    let mut e = engine();
    index(&mut e, 4, 3, 16, Compression::None);
    let blocks: Vec<_> = (0..3).map(|i| block(i, 16)).collect();
    let id = issued(&mut e, &blocks);
    e.response_begin(id, &response(blocks[0].offset, 48, "v1"))
        .unwrap();
    e.ingest_bytes(id, &[4; 48]).unwrap();
    e.fetch_end(id, Ok(()));
    let q = submit(&mut e, Rect::new(0, 0, 12, 4));
    assert_eq!(
        drain(&mut e, q, |_, _, _, _| panic!("unexpected GET")),
        vec![4.; 48]
    );
    e.set_forecast(None);
    for (b, touch) in blocks.iter().zip([9, 3, 3]) {
        e.blocks.get_mut(&b.key).unwrap().last_touch = touch;
        e.prefetch.store.entries.get_mut(&b.key).unwrap().touched = touch;
        assert_eq!(e.score_bucket(&b.key, 16, true), 0);
    }
    for &i in &[1, 2, 0] {
        let wanted = blocks[i].key;
        let candidate = e
            .prefetch
            .store
            .eviction_candidate(|k, b| e.score_bucket(k, b.block.len as usize, false));
        assert_eq!(candidate, Some(wanted));
        e.remove_compressed(wanted);
        e.trim_pools_for(e.arena.budget());
        let needed = e.arena.free() + 1;
        assert!(e.evict_for(needed, 0, &BTreeSet::new()));
        assert!(!e.blocks.contains_key(&wanted));
    }
}

fn submit_zstd_median(e: &mut Engine) -> QueryId {
    e.submit_composite(
        vec![MosaicScene {
            inputs: vec![InputBinding::fixed(SOURCE, 0, 0)],
            bounds: None,
        }],
        rg_plan::Camera3857 {
            bounds: [0., 0., 4., 4.],
            width: 4,
            height: 4,
        },
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Median,
        true,
        false,
        None,
    )
}

#[test]
fn idle_foreground_copy_supplies_both_zstd_header_and_median_pixels() {
    let frame = [&[0x28, 0xb5, 0x2f, 0xfd, 0, 0, 129, 0, 0][..], &[91; 16]].concat();
    let mut e = Engine::new(Config {
        demotion_tee: true,
        retain_warm: false,
        ..Config::default()
    });
    index(&mut e, 4, 1, frame.len() as u32, Compression::Zstd);
    let q = submit(&mut e, Rect::new(0, 0, 4, 4));
    let first = drain(&mut e, q, |e, id, offset, len| {
        assert_eq!(len as usize, frame.len());
        e.response_begin(id, &response(offset, frame.len(), "v1"))
            .unwrap();
        e.ingest_bytes(id, &frame).unwrap();
        e.fetch_end(id, Ok(()));
    });
    assert_eq!(first, vec![91.; 16]);
    assert!(!e.blocks.contains_key(&block(0, frame.len() as u32).key));
    let q = submit_zstd_median(&mut e);
    assert_eq!(
        drain(&mut e, q, |_, _, _, _| panic!("refetched Zstd bytes")),
        first
    );
}

#[test]
fn zstd_planning_reads_header_from_the_existing_producer() {
    let frame = [&[0x28, 0xb5, 0x2f, 0xfd, 0, 0, 129, 0, 0][..], &[91; 16]].concat();
    let mut e = engine();
    let b = block(0, frame.len() as u32);
    index(&mut e, 4, 1, b.len, Compression::Zstd);
    let id = issued(&mut e, &[b]);
    e.response_begin(id, &response(b.offset, b.len as usize, "v1"))
        .unwrap();
    e.ingest_bytes(id, &frame[..3]).unwrap();
    let q = submit_zstd_median(&mut e);
    for _ in 0..40 {
        if !e.fetch_is_speculative(id) {
            break;
        }
        let action = e.poll(WorkBudget::UNLIMITED);
        assert!(
            matches!(action, Action::Yield | Action::Idle),
            "duplicate codec header {action:?}"
        );
    }
    assert!(e.fetches[&id].compressed_only());
    assert_eq!(
        e.fetches[&id].owner(),
        Some(FetchOwner::SharedUntil(b.offset + 18))
    );
    e.ingest_bytes(id, &frame[3..18]).unwrap();
    assert!(e.fetch_is_speculative(id));
    for _ in 0..40 {
        if !e.fetch_is_speculative(id) {
            break;
        }
        let action = e.poll(WorkBudget::UNLIMITED);
        assert!(
            matches!(action, Action::Yield | Action::Idle),
            "unexpected codec action {action:?}"
        );
    }
    assert_eq!(e.fetches[&id].owner(), Some(FetchOwner::Foreground));
    e.ingest_bytes(id, &frame[18..]).unwrap();
    e.fetch_end(id, Ok(()));
    let pixels = drain(&mut e, q, |_, _, _, _| panic!("duplicate frame request"));
    assert_eq!(pixels, vec![91.; 16]);
}

fn moving() -> rg_plan::predict::CameraForecast {
    rg_plan::predict::CameraForecast {
        bounds: [0., 0., 16., 16.],
        viewport_px: [16; 2],
        v: [32., 0.],
        vz: 0.,
        sigma: 0.,
        sigma_z: 0.,
        tau_d: None,
        anchor: None,
        reversal_rate: 0.,
        intent: Some(([1., 0., 17., 16.], 10.)),
    }
}

#[test]
fn forecast_ticks_bound_source_work_and_supersede_queued_ranges() {
    let mut e = engine();
    index(&mut e, 16, 2, 256, Compression::None);
    let base = e.sources.index(SOURCE).unwrap().clone();
    let mut groups = vec![];
    let mut expected = BTreeSet::new();
    for i in 1..=39 {
        let id = SourceId(i);
        e.register_source_index(id, base.clone());
        e.set_transport(id, i, Transport::Multiplexed);
        expected.insert(id);
        groups.push(vec![InputBinding::auto(id, 0)]);
    }
    e.prefetch.native = true;
    e.last_rendered_layers = Some((
        groups,
        QueryProgram::Scalar(Program::compile(&Expr::band(0)).unwrap()),
    ));
    let mut seen = BTreeSet::new();
    e.set_forecast(Some(moving()));
    for _ in 0..5 {
        e.forecast_tick();
        let tick: BTreeSet<_> = e.prefetch.predicted.keys().map(|k| k.source).collect();
        assert!(tick.len() <= 8 && !tick.is_empty());
        assert!(seen.is_disjoint(&tick));
        seen.extend(tick);
    }
    assert_eq!(seen, expected);
    // A change between a forecast tick and poll must not dispatch old ranges.
    e.set_forecast(Some(rg_plan::predict::CameraForecast {
        v: [-500., 0.],
        ..moving()
    }));
    assert!(e.dispatch_speculative().is_none());
    e.forecast_tick();
    assert!(!e.prefetch.predicted.is_empty());
    e.clear_source_prefetch(SourceId(1));
    assert!(e.dispatch_speculative().is_none());
    e.forecast_tick();
    e.set_prefetch(PrefetchPolicy::default());
    assert!(e.dispatch_speculative().is_none());
}

#[test]
fn wide_native_group_finishes_common_grid_before_projecting_its_members() {
    let mut e = engine();
    index(&mut e, 16, 2, 256, Compression::None);
    let base = e.sources.index(SOURCE).unwrap().clone();
    let mut bindings = vec![];
    for i in 0..40 {
        let id = SourceId(i);
        e.register_source_index(id, base.clone());
        bindings.push(InputBinding::auto(id, 0));
    }
    e.last_rendered_layers = Some((
        vec![bindings],
        QueryProgram::Scalar(Program::compile(&Expr::band(0)).unwrap()),
    ));
    e.prefetch.native = true;
    e.set_forecast(Some(moving()));
    e.forecast_tick();
    assert!(
        e.prefetch.predicted.is_empty(),
        "partial scene grid was used"
    );
    let mut seen = BTreeSet::new();
    for _ in 0..5 {
        e.forecast_tick();
        let tick: BTreeSet<_> = e.prefetch.predicted.keys().map(|k| k.source).collect();
        assert_eq!(tick.len(), 8);
        seen.extend(tick);
    }
    assert_eq!(seen.len(), 40);
}

fn tee_engine() -> Engine {
    let mut e = engine();
    index(&mut e, 4, 2, 16, Compression::None);
    e.cfg.demotion_tee = true;
    e.cfg.retain_warm = false;
    e.cfg.compressed_bytes = 16;
    e.set_forecast(Some(moving()));
    e
}

fn demand_share(e: &mut Engine, x: u32) -> (QueryId, FetchId) {
    let q = submit(e, Rect::new(x, 0, x + 4, 4));
    for _ in 0..40 {
        match e.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                class: FetchClass::Foreground,
                ..
            } => return (q, id),
            Action::Yield | Action::Idle | Action::Cancel { .. } => {}
            other => panic!("expected foreground GET: {other:?}"),
        }
    }
    panic!("no foreground GET");
}

#[test]
fn tee_requires_successful_eof_and_drops_both_truncated_and_rejected_bodies() {
    let b = block(0, 16);
    for (length, reject) in [(6, false), (16, true)] {
        let mut e = tee_engine();
        let (_, id) = demand_share(&mut e, 0);
        e.response_begin(id, &response(b.offset, 16, "v1")).unwrap();
        e.ingest_bytes(id, &[29; 16][..length]).unwrap();
        assert!(!e.prefetch.store.entries[&b.key].can_subscribe(true));
        assert_eq!(e.prefetch.store.eviction_candidate(|_, _| 0), None);
        e.fetch_end(
            id,
            if reject {
                Err("rejected EOF".into())
            } else {
                Ok(())
            },
        );
        assert_eq!(e.prefetch.store.reserved, 0);
        assert!(!e.prefetch.store.entries.contains_key(&b.key));
        assert_eq!(e.prefetch_stats().miss_bytes, 0);
    }
}

#[test]
fn tee_replay_is_pinned_until_cancel_and_can_restart_from_offset_zero() {
    let mut e = tee_engine();
    let b = block(0, 16);
    let (q, id) = demand_share(&mut e, 0);
    e.response_begin(id, &response(b.offset, 16, "v1")).unwrap();
    e.ingest_bytes(id, &[55; 16]).unwrap();
    e.fetch_end(id, Ok(()));
    assert_eq!(
        drain(&mut e, q, |_, _, _, _| panic!("duplicate GET")),
        vec![55.; 16]
    );

    let _ = submit(&mut e, Rect::new(0, 0, 4, 4));
    for _ in 0..100 {
        if e.prefetch
            .store
            .replays
            .get(&b.key)
            .copied()
            .is_some_and(|(_, offset)| offset > 0)
        {
            break;
        }
        assert!(matches!(
            e.poll(WorkBudget(1)),
            Action::Yield | Action::Idle
        ));
    }
    let (_, offset) = e
        .prefetch
        .store
        .replays
        .get(&b.key)
        .copied()
        .expect("partial replay");
    assert!((1..16).contains(&offset));
    assert_eq!(e.prefetch.store.eviction_candidate(|_, _| 0), None);
    e.cancel_active();
    assert!(!e.prefetch.store.replays.contains_key(&b.key));
    assert_eq!(e.prefetch.store.eviction_candidate(|_, _| 0), Some(b.key));
    e.set_forecast(Some(moving()));
    let q = submit(&mut e, Rect::new(0, 0, 4, 4));
    assert_eq!(
        drain(&mut e, q, |_, _, _, _| panic!(
            "refetched after cancellation"
        )),
        vec![55.; 16]
    );
    assert_eq!(e.prefetch_stats().hit_bytes, 0);
}

#[test]
fn tee_invalidates_completed_bytes_on_changed_foreground_validator() {
    let mut e = tee_engine();
    e.cfg.compressed_bytes = 32;
    let b = block(0, 16);
    let (q, id) = demand_share(&mut e, 0);
    e.response_begin(id, &response(b.offset, 16, "v1")).unwrap();
    e.ingest_bytes(id, &[33; 16]).unwrap();
    e.fetch_end(id, Ok(()));
    assert_eq!(
        drain(&mut e, q, |_, _, _, _| panic!("duplicate GET")),
        vec![33.; 16]
    );
    assert_eq!(e.prefetch.store.reserved, 16);
    let (_, id) = demand_share(&mut e, 4);
    assert!(
        e.response_begin(id, &response(block(1, 16).offset, 16, "v2"))
            .is_err()
    );
    assert_eq!(e.prefetch.store.reserved, 0);
    assert!(!e.prefetch.store.entries.contains_key(&b.key));
}

#[test]
fn tee_invalidation_restarts_a_replay_overlapping_a_changed_foreground_get() {
    let mut e = tee_engine();
    e.set_prefetch(PrefetchPolicy::default());
    let (q, id) = demand_share(&mut e, 0);
    let a = block(0, 16);
    e.response_begin(id, &response(a.offset, 16, "v1")).unwrap();
    e.ingest_bytes(id, &[33; 16]).unwrap();
    e.fetch_end(id, Ok(()));
    drain(&mut e, q, |_, _, _, _| panic!("duplicate GET"));
    let q = submit(&mut e, Rect::new(0, 0, 8, 4));
    let mut inflight = None;
    for _ in 0..100 {
        match e.poll(WorkBudget(1)) {
            Action::Fetch {
                id, offset, len, ..
            } => {
                inflight = Some((id, offset, len));
                break;
            }
            Action::Yield | Action::Idle => {}
            other => panic!("unexpected foreground action {other:?}"),
        }
    }
    let (id, off, len) = inflight.expect("overlapping foreground GET");
    assert!(e.prefetch.store.replays.contains_key(&a.key));
    assert_eq!(off, block(1, 16).offset);
    e.response_begin(id, &response(off, len as usize, "v2"))
        .unwrap();
    assert_eq!(e.active_query_id(), Some(q));
    assert!(e.prefetch.store.entries.is_empty());
    assert!(!e.blocks.contains_key(&a.key));
    assert!(!e.has_fetch(id));
    assert!(!e.sources.is_ready(SOURCE));
}

#[test]
fn demotion_tee_replays_local_and_worker_owned_bodies_without_a_second_get() {
    for workers in [0, 1] {
        let mut e = tee_engine();
        e.set_prefetch(PrefetchPolicy::default());
        e.set_decode_pool(workers, 3 << 20, 64, 1, 2).unwrap();
        let b = block(0, 16);
        let mut gets = 0;
        for visit in 0..2 {
            let q = submit(&mut e, Rect::new(0, 0, 4, 4));
            if visit == 0 {
                let action = loop {
                    match e.poll(WorkBudget::UNLIMITED) {
                        Action::Yield => continue,
                        action => break action,
                    }
                };
                gets += 1;
                let meta = response(b.offset, 16, "v1");
                let id = match action {
                    Action::Fetch {
                        class: FetchClass::Foreground,
                        id,
                        ..
                    } => {
                        assert_eq!(workers, 0);
                        e.response_begin(id, &meta).unwrap();
                        e.ingest_bytes(id, &[31; 16]).unwrap();
                        id
                    }
                    Action::DecodeFetch {
                        id,
                        worker,
                        epoch,
                        desc,
                        ..
                    } => {
                        assert_eq!(workers, 1);
                        let share = rg_decode::FetchDescriptor::decode(&desc).unwrap().blocks[0];
                        e.remote_response(id, &meta).unwrap();
                        assert!(share.tee);
                        assert!(e.remote_tee(
                            worker,
                            epoch,
                            id,
                            share.key,
                            share.generation,
                            0,
                            &[31; 16]
                        ));
                        e.remote_progress(id, b.offset + 16).unwrap();
                        assert!(
                            e.ingest_rows(worker, epoch, share.key, share.generation, 0, &[31; 16])
                                .unwrap()
                        );
                        assert!(
                            e.remote_block_event(
                                worker,
                                epoch,
                                share.key,
                                share.generation,
                                BlockEnd::Settled { rows: 4 }
                            )
                            .unwrap()
                        );
                        id
                    }
                    a => panic!("unexpected dispatch {a:?}"),
                };
                e.fetch_end(id, Ok(()));
            }
            assert_eq!(
                drain(&mut e, q, |_, _, _, _| panic!("duplicate GET")),
                [31.; 16]
            );
            assert_eq!(e.prefetch.store.reserved, 16);
            assert!(e.prefetch.store.entries.contains_key(&b.key));
        }
        assert_eq!(gets, 1);
    }
}

#[test]
fn tee_keeps_replayed_bytes_across_a_scan_and_adapts_to_new_demand() {
    let mut e = tee_engine();
    e.set_prefetch(PrefetchPolicy::default());
    let mut gets = vec![];
    for tile in [0, 0, 1, 0, 1, 1, 1, 1] {
        let x = tile * 4;
        let q = submit(&mut e, Rect::new(x, 0, x + 4, 4));
        let pixels = drain(&mut e, q, |e, id, offset, len| {
            gets.push(tile);
            assert_eq!(offset, block(tile, 16).offset);
            assert_eq!(len, 16);
            e.response_begin(id, &response(offset, 16, "v1")).unwrap();
            e.ingest_bytes(id, &[tile as u8; 16]).unwrap();
            e.fetch_end(id, Ok(()));
        });
        assert_eq!(pixels, vec![tile as f32; 16]);
        assert_eq!(e.prefetch.store.reserved, 16);
    }
    assert_eq!(gets, [0, 1, 1, 1]);
    assert!(e.prefetch.store.entries.contains_key(&block(1, 16).key));
}

#[test]
fn tee_history_expires_and_forgets_source_revisions() {
    let mut e = tee_engine();
    let key = block(0, 16).key;
    let other = BlockKey {
        source: SourceId(8),
        ..key
    };
    let history = &mut e.prefetch.store.demand;
    history.miss(key, 1);
    for i in 0..10 {
        history.miss(
            BlockKey {
                block_idx: i,
                ..other
            },
            1,
        );
    }
    assert_eq!(history.frequency(&key), 0);
    history.miss(key, 1);
    assert_eq!(history.frequency(&key), 1);
    e.invalidate_stale_tees(SOURCE);
    assert_eq!(e.prefetch.store.demand.frequency(&key), 0);
    assert_eq!(
        e.prefetch.store.demand.frequency(&BlockKey {
            block_idx: 2,
            ..other
        }),
        1
    );
}

#[test]
fn tee_admission_checks_total_evictable_bytes_before_selecting_a_victim() {
    let mut store = compressed::CompressedStore::default();
    let mut e = tee_engine();
    let id = e.alloc_fetch_id();
    let a = block(0, 16);
    let b = block(1, 16);
    let incoming = block(2, 24);
    for entry in [a, b] {
        store.reserve(entry, id, CompressedOrigin::Tee, 0., 0., 0);
        store.entries.get_mut(&entry.key).unwrap().producer = None;
        store.demand.miss(entry.key, 2);
    }
    store.demand.replay(a.key, 2);
    store.demand.miss(incoming.key, 2);
    assert_eq!(store.tee_victim(incoming.key, 24), None);
    assert_eq!(store.tee_victim(incoming.key, 16), Some(b.key));
    store.replays.insert(b.key, (1, 0));
    assert_eq!(store.tee_victim(incoming.key, 16), None);
}

fn tee_trace(slots: u32, path: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut e = Engine::new(Config {
        demotion_tee: true,
        retain_warm: false,
        compressed_bytes: slots as usize * 16,
        ..Config::default()
    });
    index(&mut e, 4, 128, 16, Compression::None);
    let mut gets = vec![];
    for tile in path {
        let x = tile * 4;
        let q = submit(&mut e, Rect::new(x, 0, x + 4, 4));
        let pixels = drain(&mut e, q, |e, id, offset, len| {
            gets.push(tile);
            assert_eq!(offset, block(tile, 16).offset);
            assert_eq!(len, 16);
            e.response_begin(id, &response(offset, 16, "v1")).unwrap();
            e.ingest_bytes(id, &[tile as u8; 16]).unwrap();
            e.fetch_end(id, Ok(()));
        });
        assert_eq!(pixels, vec![tile as f32; 16]);
        assert!(e.prefetch.store.reserved <= u64::from(slots) * 16);
    }
    assert_eq!(e.prefetch_stats().issued_bytes, 0);
    gets
}

#[test]
fn tee_replaces_a_warm_loop_in_one_pass() {
    for slots in [2, 4, 8] {
        let path = (0..3).flat_map(|group| {
            (group * slots..(group + 1) * slots)
                .cycle()
                .take(slots as usize * 4)
        });
        assert_eq!(tee_trace(slots, path), (0..3 * slots).collect::<Vec<_>>());
    }
}

#[test]
fn tee_fits_a_returning_loop_after_a_scan_within_lru_cost() {
    for slots in [2, 4, 8] {
        let warm = (0..slots).cycle().take(slots as usize * 4);
        let path = warm.clone().chain(slots..3 * slots).chain(warm);
        // LRU fills once, reads two capacities of scan, then fills once more.
        assert!(tee_trace(slots, path).len() <= 4 * slots as usize);
    }
}

#[test]
fn tee_cycle_one_over_capacity_only_refetches_one_tile_after_training() {
    let path = (0..5).cycle().take(25);
    assert_eq!(tee_trace(4, path), [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 4, 4, 4]);
}

#[test]
fn decoded_hits_touch_a_tee_once_per_query_and_opt_out_forgets_it() {
    let mut e = tee_engine();
    e.cfg.retain_warm = true;
    e.set_prefetch(PrefetchPolicy::default());
    let key = block(0, 16).key;
    let q = submit(&mut e, Rect::new(0, 0, 4, 4));
    drain(&mut e, q, |e, id, offset, _| {
        e.response_begin(id, &response(offset, 16, "v1")).unwrap();
        e.ingest_bytes(id, &[15; 16]).unwrap();
        e.fetch_end(id, Ok(()));
    });
    assert!(e.blocks.contains_key(&key));
    assert_eq!(e.prefetch.store.demand.frequency(&key), 1);
    let q = submit(&mut e, Rect::new(0, 0, 4, 4));
    let pixels = drain(&mut e, q, |_, _, _, _| panic!("unexpected fetch"));
    assert_eq!(pixels, vec![15.; 16]);
    assert_eq!(e.prefetch.store.demand.frequency(&key), 2);
    e.prefetch.store.touch_tee(key, q, e.tick);
    assert_eq!(e.prefetch.store.demand.frequency(&key), 2);
    e.set_prefetch(PrefetchPolicy {
        source_opt_out: [SOURCE].into(),
        ..Default::default()
    });
    assert_eq!(e.prefetch.store.demand.frequency(&key), 0);
    assert_eq!(e.prefetch_stats().issued_bytes, 0);
}

#[test]
fn tee_history_caps_once_when_residents_shrink_during_a_hit_streak() {
    let mut history = compressed::DemandHistory::default();
    let key = block(0, 16).key;
    history.miss(key, 4);
    for _ in 0..5 {
        history.replay(key, 4);
    }
    assert_eq!(history.frequency(&key), 6);
    // The threshold drops from eight to four while crossing neither exactly.
    history.replay(key, 2);
    assert_eq!(history.frequency(&key), 1);
    history.replay(key, 8);
    assert_eq!(history.frequency(&key), 1);
    history.miss(block(1, 16).key, 8);
    history.replay(key, 8);
    assert_eq!(history.frequency(&key), 2);
    history.replay(key, 1);
    assert_eq!(history.frequency(&key), 1);
    history.forget(SOURCE);
    history.replay(key, 2);
    assert_eq!(history.frequency(&key), 1);
}

#[test]
fn tee_tracks_drifting_clusters_and_overlapping_scans() {
    let clusters = (0..12).flat_map(|i| {
        let base = i * 3;
        (0..3).flat_map(move |j| {
            let noise = 40 + i * 6 + j * 2;
            [base, base + 1, base + 2, base + 3, noise, noise + 1]
        })
    });
    let bookmarks = (0..75).flat_map(|i| {
        let left = if i % 3 == 0 { 16 + i / 3 } else { 2 * (i % 4) };
        [left, left + 1]
    });
    for path in [clusters.collect::<Vec<_>>(), bookmarks.collect()] {
        let mut lru = Vec::new();
        let mut misses = 0;
        for &key in &path {
            if let Some(i) = lru.iter().position(|&k| k == key) {
                lru.remove(i);
            } else {
                misses += 1;
                if lru.len() == 8 {
                    lru.remove(0);
                }
            }
            lru.push(key);
        }
        let gets = tee_trace(8, path).len();
        assert!(gets <= misses + 8, "{gets} GETs versus {misses} LRU misses");
    }
}

#[test]
fn tee_reversing_scan_keeps_the_recent_end_of_each_pass() {
    for slots in [4, 8, 16] {
        let len = 3 * slots;
        let sweep = (0..len).chain((0..len).rev());
        let gets = tee_trace(slots, sweep.clone().chain(sweep));
        assert!(gets.len() <= (4 * len - 3 * slots) as usize);
    }
}

#[test]
fn overlapping_replay_is_one_visit_until_other_blocks_intervene() {
    let mut history = compressed::DemandHistory::default();
    let key = |n| block(n, 16).key;
    for n in 0..4 {
        history.miss(key(n), 4);
    }
    // Pan across overlapping strips [2, 3] and [3, 4].
    history.replay(key(2), 4);
    history.replay(key(3), 4);
    history.replay(key(3), 4);
    assert_eq!(history.frequency(&key(3)), 1);
    for n in 4..7 {
        history.miss(key(n), 4);
    }
    history.replay(key(3), 4);
    assert_eq!(history.frequency(&key(3)), 2);
}
