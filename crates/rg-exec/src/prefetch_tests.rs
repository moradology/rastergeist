//! Controlled speculative ranges driven through the ordinary foreground
//! submit/response/poll protocol. Synthetic arrival boundaries expose races
//! a completed-cache-only test would miss.
use super::*;
use cogzilla_codec::Compression;
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_transport::ShareSink;

pub(super) const SOURCE: SourceId = SourceId(7);
pub(super) fn engine() -> Engine {
    let mut e = Engine::new(Config::default());
    e.set_prefetch(PrefetchPolicy {
        enabled: true,
        ..Default::default()
    });
    e.set_transport(SOURCE, 1, Transport::Multiplexed);
    e.set_clock_ms(0.);
    e
}
pub(super) fn block(i: u32, len: u32) -> CoalescedBlock {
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
pub(super) fn index(e: &mut Engine, side: u32, count: u32, len: u32, codec: Compression) {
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
pub(super) fn submit(e: &mut Engine, rect: Rect) -> QueryId {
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
pub(super) fn response(start: u64, size: usize, etag: &str) -> ResponseMeta {
    ResponseMeta {
        status: 206,
        content_range_start: Some(start),
        content_range_end_inclusive: Some(start + size as u64 - 1),
        content_length: Some(size as u64),
        complete_length: Some(1 << 32),
        validator: Some(etag.into()),
    }
}
pub(super) fn issued(e: &mut Engine, blocks: &[CoalescedBlock]) -> FetchId {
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
    // A hard cancel never tested the sibling's prediction: refunded, not missed.
    let stats = e.prefetch_stats();
    assert_eq!((stats.miss_bytes, stats.pending_bytes), (0, 0));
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
    // Disabling prefetch cancels the sibling: its bytes are refunded, not missed.
    let stats = e.prefetch_stats();
    assert_eq!(
        (stats.hit_bytes, stats.miss_bytes, stats.pending_bytes),
        (16, 0, 0)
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
    use rg_format::parse_cog;
    let tif = |v: f32| {
        // Minimal 2x2 uncompressed f32 EPSG:3857 GeoTIFF covering [0, 0, 2, 2].
        let mut b = Vec::new();
        let entry = |buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        };
        b.extend_from_slice(b"II*\0");
        b.extend_from_slice(&8u32.to_le_bytes());
        let num_entries: u16 = 13;
        b.extend_from_slice(&num_entries.to_le_bytes());
        let data_start: u32 = 8 + 2 + u32::from(num_entries) * 12 + 4;
        let pixel_scale_off = data_start;
        let tiepoint_off = pixel_scale_off + 24;
        let geokey_off = tiepoint_off + 48;
        let strip_off = geokey_off + 32;
        entry(&mut b, 256, 3, 1, 2); // ImageWidth
        entry(&mut b, 257, 3, 1, 2); // ImageLength
        entry(&mut b, 258, 3, 1, 32); // BitsPerSample
        entry(&mut b, 259, 3, 1, 1); // Compression: None
        entry(&mut b, 262, 3, 1, 1); // Photometric: MinIsBlack
        entry(&mut b, 273, 4, 1, strip_off); // StripOffsets
        entry(&mut b, 277, 3, 1, 1); // SamplesPerPixel
        entry(&mut b, 278, 3, 1, 2); // RowsPerStrip
        entry(&mut b, 279, 4, 1, 16); // StripByteCounts
        entry(&mut b, 339, 3, 1, 3); // SampleFormat: Float
        entry(&mut b, 33550, 12, 3, pixel_scale_off); // ModelPixelScale
        entry(&mut b, 33922, 12, 6, tiepoint_off); // ModelTiepoint
        entry(&mut b, 34735, 3, 16, geokey_off); // GeoKeyDirectory
        b.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
        for x in [1.0f64, 1.0, 0.0] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for x in [0.0f64, 0.0, 0.0, 0.0, 2.0, 0.0] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for k in [
            1u16, 1, 0, 3, // header: version 1.1.0, 3 keys
            1024, 0, 1, 1, // GTModelTypeGeoKey = Projected
            1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
            3072, 0, 1, 3857, // ProjectedCSTypeGeoKey = EPSG:3857
        ] {
            b.extend_from_slice(&k.to_le_bytes());
        }
        for _ in 0..4 {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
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
    assert!(!e.prefetch.store.entries().contains_key(&b.key));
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
        e.prefetch.store.entry_mut(&b.key).unwrap().touched = touch;
        assert_eq!(e.score_bucket(&b.key, 16, true), 0);
    }
    for &i in &[1, 2, 0] {
        let wanted = blocks[i].key;
        let candidate = e
            .prefetch
            .store
            .eviction_candidate(|k, b| e.score_bucket(k, b.block.len as usize, false));
        assert_eq!(candidate, Some(wanted));
        e.remove_compressed(wanted, prefetch::RemovalCause::Evicted);
        e.trim_pools_for(e.arena.budget());
        let needed = e.arena.free() + 1;
        assert!(e.evict_for(needed, 0, &BTreeSet::new()));
        assert!(!e.blocks.contains_key(&wanted));
    }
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
    let q = e.submit_composite(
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
    );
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

pub(super) fn moving() -> rg_plan::predict::CameraForecast {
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
    e.last_rendered = Some(Rendered {
        overview: false,
        groups: groups,
        program: QueryProgram::Scalar(Program::compile(&Expr::band(0)).unwrap()),
        levels: Vec::new(),
        scene_programs: Vec::new(),
        scene_keys: Vec::new(),
    });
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
    e.last_rendered = Some(Rendered {
        overview: false,
        groups: vec![bindings],
        program: QueryProgram::Scalar(Program::compile(&Expr::band(0)).unwrap()),
        levels: Vec::new(),
        scene_programs: Vec::new(),
        scene_keys: Vec::new(),
    });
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
        assert!(!e.prefetch.store.entries()[&b.key].can_subscribe(true));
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
        assert!(!e.prefetch.store.entries().contains_key(&b.key));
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
        if e.prefetch.store.entries()[&b.key]
            .replay()
            .is_some_and(|(_, offset)| offset > 0)
        {
            break;
        }
        assert!(matches!(
            e.poll(WorkBudget(1)),
            Action::Yield | Action::Idle
        ));
    }
    let (_, offset) = e.prefetch.store.entries()[&b.key]
        .replay()
        .expect("partial replay");
    assert!((1..16).contains(&offset));
    assert_eq!(e.prefetch.store.eviction_candidate(|_, _| 0), None);
    e.cancel_active();
    assert!(e.prefetch.store.entries()[&b.key].replay().is_none());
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
    assert!(!e.prefetch.store.entries().contains_key(&b.key));
}

#[test]
fn tee_invalidation_restarts_a_replay_overlapping_a_changed_foreground_get() {
    let mut e = tee_engine();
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
    assert!(e.prefetch.store.entries()[&a.key].replay().is_some());
    assert_eq!(off, block(1, 16).offset);
    e.response_begin(id, &response(off, len as usize, "v2"))
        .unwrap();
    assert_eq!(e.active_query_id(), Some(q));
    assert!(e.prefetch.store.entries().is_empty());
    assert!(!e.blocks.contains_key(&a.key));
    assert!(!e.has_fetch(id));
    assert!(!e.sources.is_ready(SOURCE));
}

#[test]
fn demotion_tee_replays_local_and_worker_owned_bodies_without_a_second_get() {
    for workers in [0, 1] {
        let mut e = tee_engine();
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
            assert!(e.prefetch.store.entries().contains_key(&b.key));
        }
        assert_eq!(gets, 1);
    }
}

#[test]
fn lost_pin_or_precondition_failure_retires_the_index_and_fails_once() {
    for (status, validator) in [(412, None), (206, None), (206, Some("\"changed\""))] {
        let mut e = tee_engine();
        let (q, first) = demand_share(&mut e, 0);
        let pin = "\"one\"";
        e.response_begin(first, &response(block(0, 16).offset, 16, pin))
            .unwrap();
        e.ingest_bytes(first, &[33; 16]).unwrap();
        e.fetch_end(first, Ok(()));
        drain(&mut e, q, |_, _, _, _| panic!("duplicate GET"));

        let (next, id) = demand_share(&mut e, 4);
        assert_eq!(e.fetch_validator(id), Some(pin));
        let mut meta = response(block(1, 16).offset, 16, pin);
        meta.status = status;
        meta.validator = validator.map(str::to_owned);
        assert!(e.response_begin(id, &meta).is_err());
        assert!(!e.has_fetch(id));
        assert!(!e.sources.is_ready(SOURCE));
        assert!(e.prefetch.store.entries().is_empty());
        e.fetch_end(id, Err("late host failure".into()));
        let mut failures = 0;
        for _ in 0..8 {
            match e.poll(WorkBudget::UNLIMITED) {
                Action::Failed { query, .. } if query == next => failures += 1,
                Action::Cancel { .. } | Action::Idle | Action::Yield => {}
                other => panic!("unexpected action {other:?}"),
            }
        }
        assert_eq!(failures, 1);
    }
}

#[test]
fn forecast_tick_discards_failed_predictions_before_probation() {
    let mut e = engine();
    let stale = block(0, 128 << 10);
    let id = issued(&mut e, &[stale]);
    let g = &mut e.prefetch.governor;
    g.issue(512 << 10, 0.8);
    g.resolve(512 << 10, 0.8, false, 0., 0.4);
    assert_eq!(g.stats.state, GovernorState::Disabled);

    e.set_clock_ms(5000.);
    assert!(e.fetches.get(&id).is_some());
    e.forecast_tick();
    assert!(e.fetches.get(&id).is_none());
    assert!(!e.prefetch.store.entries().contains_key(&stale.key));
    let g = &e.prefetch.governor;
    assert_eq!(g.stats.pending_bytes, 0);
    assert_eq!(g.stats.state, GovernorState::Probation);
    assert_eq!(g.allowance(), 256 << 10);
}

#[test]
fn governor_disable_during_promoted_get_clears_pending_bytes() {
    let mut e = engine();
    let promoted = block(0, 128 << 10);
    let id = issued(&mut e, &[promoted]);
    // Simulate a promoted foreground fetch whose compressed entry is still unresolved.
    assert!(e.fetches.promote(id, promoted.key, 1));
    assert_eq!(e.prefetch.governor.stats.pending_bytes, 128 << 10);
    assert!(!e.prefetch.store.entries()[&promoted.key].resolved);

    e.prefetch.governor.stats.state = GovernorState::Disabled;
    e.limit_speculative();

    assert!(e.prefetch.store.entries()[&promoted.key].resolved);
    assert_eq!(e.prefetch.governor.stats.pending_bytes, 0);
    // The promoted foreground fetch itself must not be cancelled.
    assert!(e.fetches.get(&id).is_some());
}

/// A complete compressed entry with no producer: evictable.
pub(super) fn cached(e: &mut Engine, b: CoalescedBlock) {
    let id = issued(e, &[b]);
    let entry = e.prefetch.store.entry_mut(&b.key).unwrap();
    entry.bytes_mut().resize(b.len as usize, 0);
    entry.producer = None;
    e.fetches.remove(&id);
}

#[test]
fn removal_cause_scores_evictions_and_expiry_but_refunds_cancellations() {
    let mut e = engine();
    index(&mut e, 4, 4, 16, Compression::None);
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| block(i, 16));
    for k in [a, b, c] {
        cached(&mut e, k);
    }
    let _live = issued(&mut e, &[d]);
    assert_eq!(e.prefetch_stats().pending_bytes, 64);
    e.remove_compressed(a.key, prefetch::RemovalCause::Evicted);
    e.remove_compressed(b.key, prefetch::RemovalCause::Expired);
    let stats = e.prefetch_stats();
    assert_eq!((stats.miss_bytes, stats.pending_bytes), (32, 32));
    // Source invalidation and a hard cancel only refund.
    e.clear_source_prefetch(SOURCE);
    e.cancel_active();
    let stats = e.prefetch_stats();
    assert_eq!((stats.miss_bytes, stats.pending_bytes), (32, 0));
    assert!(e.prefetch.store.entries().is_empty());
    assert_eq!(e.prefetch.store.reserved, 0);
}

#[test]
fn expiry_with_a_live_producer_still_scores_a_miss() {
    let mut e = engine();
    index(&mut e, 4, 1, 16, Compression::None);
    let b = block(0, 16);
    let id = issued(&mut e, &[b]);
    e.prefetch.next_expiry = Some(0.);
    e.expire_speculative(60_000.);
    assert!(!e.fetches.contains_key(&id));
    let stats = e.prefetch_stats();
    assert_eq!((stats.miss_bytes, stats.pending_bytes), (16, 0));
}

#[test]
fn dispatch_speculative_preflights_eviction_before_touching_cache_or_span() {
    let mut e = engine();
    e.cfg.compressed_bytes = 32;
    index(&mut e, 4, 4, 16, Compression::None);
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| block(i, 16));
    // One evictable entry and one still being produced fill the budget.
    cached(&mut e, c);
    let producer = issued(&mut e, &[d]);
    e.set_forecast(Some(moving()));
    let span = CoalescedRange {
        object: rg_core::ObjectId::ROOT,
        source: SOURCE,
        start: a.offset,
        end: b.offset + u64::from(b.len),
        blocks: vec![a, b],
    };
    e.prefetch.predicted.insert(a.key, 0.9);
    e.prefetch.predicted.insert(b.key, 0.9);
    e.prefetch.ranges.push_back(span);
    let before = e.prefetch_stats();
    // 32 bytes are needed but only 16 are evictable: nothing is evicted or
    // scored, and the span stays queued.
    assert!(e.dispatch_speculative().is_none());
    assert!(e.prefetch.store.entries().contains_key(&c.key));
    assert_eq!(e.prefetch.ranges.len(), 1);
    let after = e.prefetch_stats();
    assert_eq!(
        (after.miss_bytes, after.pending_bytes),
        (before.miss_bytes, before.pending_bytes)
    );
    // Once the producer finishes, both entries are evictable and it dispatches.
    e.prefetch
        .store
        .entry_mut(&d.key)
        .unwrap()
        .bytes_mut()
        .resize(16, 0);
    e.prefetch.store.entry_mut(&d.key).unwrap().producer = None;
    e.fetches.remove(&producer);
    assert!(matches!(
        e.dispatch_speculative(),
        Some(Action::Fetch { .. })
    ));
    assert!(e.prefetch.ranges.is_empty());
    assert!(!e.prefetch.store.entries().contains_key(&c.key));
    assert!(!e.prefetch.store.entries().contains_key(&d.key));
}

#[test]
fn same_revision_stream_failure_replays_without_invalidating_the_source() {
    let mut e = engine();
    index(&mut e, 4, 3, 16, Compression::None);
    let [a, b, c] = [0, 1, 2].map(|i| block(i, 16));
    let serve = |e: &mut Engine, id: FetchId, off: u64, len: u64| {
        e.response_begin(id, &response(off, len as usize, "v1"))
            .unwrap();
        e.ingest_bytes(id, &vec![3; len as usize]).unwrap();
        e.fetch_end(id, Ok(()));
    };
    // Tile `a` is decoded and settled by an earlier view; `c` sits complete
    // in the compressed store.
    let first = submit(&mut e, Rect::new(0, 0, 4, 4));
    assert_eq!(drain(&mut e, first, serve), vec![3.; 16]);
    assert!(e.blocks.contains_key(&a.key));
    cached(&mut e, c);
    // The active view's speculative stream for `b` fails mid-replay.
    let q = submit(&mut e, Rect::new(4, 0, 8, 4));
    cached(&mut e, b);
    let generation = e.blocks.get(&b.key).map(|cb| cb.generation);
    assert!(
        e.replay_active_query(ReplayCause::SpeculativeStreamFailed {
            source: SOURCE,
            key: Some(b.key),
        })
        .unwrap()
    );
    assert_eq!(e.query.as_ref().map(|q| q.id), Some(q));
    // Same revision: settled blocks and unrelated compressed bytes survive;
    // only the failed key's compressed entry (and its partial block) go.
    assert!(e.blocks.contains_key(&a.key));
    assert!(e.prefetch.store.entries().contains_key(&c.key));
    assert!(!e.prefetch.store.entries().contains_key(&b.key));
    assert!(generation.is_none() || e.blocks.get(&b.key).map(|cb| cb.generation) != generation);
    assert_eq!(drain(&mut e, q, serve), vec![3.; 16]);

    // A validator change is revision-changing: everything for the source goes.
    let q = submit(&mut e, Rect::new(8, 0, 12, 4));
    assert!(
        e.replay_active_query(ReplayCause::SpeculativeValidatorChanged { source: SOURCE })
            .unwrap()
    );
    assert!(!e.blocks.contains_key(&a.key));
    assert!(e.prefetch.store.entries().is_empty());
    assert_eq!(e.query.as_ref().map(|q| q.id), Some(q));
}

#[test]
fn replay_under_the_same_query_id_advances_the_run_incarnation() {
    let mut e = engine();
    index(&mut e, 256, 2, 4096, Compression::Deflate);
    let q = submit(&mut e, Rect::new(0, 0, 512, 256));
    let before = e.run_incarnation();
    assert!(
        e.replay_active_query(ReplayCause::SpeculativeStreamFailed {
            source: SOURCE,
            key: None,
        })
        .unwrap()
    );
    // Same id, new run: drivers holding pre-restart output must be able to tell.
    assert_eq!(e.active_query_id(), Some(q));
    assert_ne!(e.run_incarnation(), before);
}

#[test]
fn governor_refund_restores_probation_allowance() {
    use crate::compressed::Governor;
    let mut g = Governor::default();
    assert_eq!(g.stats.state, GovernorState::Probation);
    assert_eq!(g.allowance(), 1 << 20);

    // Issue and cancel the full 1 MiB probation budget: allowance must recover.
    g.issue(1 << 20, 0.8);
    assert_eq!(g.allowance(), 0);
    g.refund(1 << 20);
    assert_eq!(g.stats.pending_bytes, 0);
    assert_eq!(g.allowance(), 1 << 20);

    // Partial resolution caps the refund to the remaining probation budget.
    g.issue(256 << 10, 0.8);
    g.resolve(256 << 10, 0.8, true, 0., 0.4);
    assert_eq!(g.stats.state, GovernorState::Probation);
    g.issue(768 << 10, 0.8);
    assert_eq!(g.allowance(), 0);
    g.refund(768 << 10);
    assert_eq!(g.allowance(), 768 << 10);
}

#[test]
fn coalesced_speculative_expiry_scores_all_siblings_as_misses() {
    let mut e = engine();
    let a = block(0, 16);
    let b = block(1, 16);
    let id = issued(&mut e, &[a, b]);
    assert!(e.fetches.get(&id).is_some());
    assert_eq!(e.prefetch.governor.stats.pending_bytes, 32);

    // Both blocks expire simultaneously on the shared speculative GET.
    e.prefetch.next_expiry = Some(30_000.);
    e.expire_speculative(30_000.);

    assert_eq!(e.prefetch.governor.stats.miss_bytes, 32);
    assert_eq!(e.prefetch.governor.stats.pending_bytes, 0);
    assert!(e.prefetch.store.entries().is_empty());
    assert!(e.fetches.get(&id).is_none());
}
