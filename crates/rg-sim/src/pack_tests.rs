use super::*;
use rg_core::{PixelFormat, Rect};
use rg_exec::{Config, IndexOrigin, InstallStatus, OutputSpec, PackTrust};
use rg_expr::{Expr, Program};
use rg_format::pack::{PackEntry, encode_pack};
use rg_kernel::ResampleMode;
use rg_plan::InputBinding;
use rg_session::{Cmd, Event, Payload, Reply, Session, SessionConfig, Submit};

const TIFF: &[u8] = include_bytes!("../../../js/demo/fixtures/seam_3857.tif");
const ORIGIN: IndexOrigin = IndexOrigin::Pack { pack_rev: [7; 16] };
const TAG: &str = "\"current\"";

fn query() -> QuerySpec {
    QuerySpec {
        inputs: vec![InputBinding::fixed(SourceId(1), 0, 0)],
        window: Rect::new(0, 0, 32, 32),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::R32ui,
            ramp: None,
            histogram: Some((-1000., 10000., 16)),
        },
    }
}

#[test]
fn stale_snapshot_restarts_once_under_same_query_id_before_ingesting_data() {
    let run = |pack: Option<(&str, u64)>| {
        let mut engine = Engine::new(cold_block_config());
        if let Some((validator, size)) = pack {
            assert_eq!(
                engine.install_snapshot(
                    SourceId(1),
                    rg_index::snapshot(&mut &TIFF[..]).unwrap().1,
                    Some(validator.into()),
                    size,
                    ORIGIN
                ),
                InstallStatus::Installed
            );
        }
        let mut net = SimNet::new(29, 31, 811);
        net.add_source(SourceId(1), TIFF.to_vec(), TAG);
        net.run_query(&mut engine, query()).unwrap()
    };
    let (expected, live) = run(None);
    assert!(live.bytes_ingested_metadata > 0);
    for (validator, size) in [
        (TAG, TIFF.len() as u64),
        ("\"old\"", TIFF.len() as u64),
        (TAG, TIFF.len() as u64 + 1),
    ] {
        let (pixels, stats) = run(Some((validator, size)));
        assert_eq!(pixels, expected);
        let stale = validator != TAG || size != TIFF.len() as u64;
        assert_eq!(
            stats.bytes_ingested_metadata,
            if stale {
                live.bytes_ingested_metadata
            } else {
                0
            }
        );
        assert_eq!(stats.bytes_ingested_blocks, live.bytes_ingested_blocks);
        assert_eq!(
            stats.histogram.unwrap().bins,
            live.histogram.as_ref().unwrap().bins
        );
    }
}

#[test]
fn session_replays_signed_href_and_tops_up_partial_or_rejected_pages() {
    for (len, etag, trust, corrupt, want) in [
        (
            4096,
            TAG,
            PackTrust::Verified,
            false,
            Some(InstallStatus::Installed),
        ),
        (
            8,
            TAG,
            PackTrust::Verified,
            false,
            Some(InstallStatus::Partial),
        ),
        (
            4096,
            "",
            PackTrust::Verified,
            false,
            Some(InstallStatus::Rejected),
        ),
        (
            4096,
            "",
            PackTrust::Unverified,
            false,
            Some(InstallStatus::Installed),
        ),
        (4096, TAG, PackTrust::Verified, true, None),
    ] {
        let mut s = Session::new(SessionConfig::default());
        let mut e = PackEntry::tiff(
            "https://example.test/a".into(),
            TIFF.len() as u64,
            if len == 8 {
                vec![(0, TIFF[..8].to_vec())]
            } else {
                rg_index::snapshot(&mut &TIFF[..]).unwrap().1
            },
        );
        e.validator = etag.to_owned();
        e.validator_kind = u8::from(!etag.is_empty());
        let mut bytes = encode_pack(&[e], 1, false).unwrap();
        if corrupt {
            bytes[124] ^= 4;
        }
        let events = s.command(Cmd::InstallHeaderPack { bytes, trust });
        assert_eq!(
            events,
            [Event::PackInstalled {
                entries: want.into_iter().collect()
            }]
        );
        let events = s.command(Cmd::ResolveSource {
            url: "https://example.test/a?token=fresh".into(),
            revision: "r1".into(),
        });
        let [Event::Reply(Reply::Source(id))] = events.as_slice() else {
            panic!("source id")
        };
        s.command(Cmd::Submit(Submit::SingleBand {
            source: id.0,
            ifd: 0,
            band: 0,
            window: [0, 0, 8, 8],
            vmin: 0.,
            vmax: 100.,
            ramp: 0,
        }));
        let record = s.poll(WorkBudget::UNLIMITED);
        let Payload::Fetch { offset, .. } = record.payload else {
            panic!("expected fetch: {record:?}")
        };
        match want {
            Some(InstallStatus::Installed) => assert!(
                offset == rg_format::parse_cog(TIFF).unwrap().ifds[0].tile_offsets[0],
                "first GET must be a data block"
            ),
            Some(InstallStatus::Partial) => assert!(
                offset >= 8 && offset < TIFF.len() as u64,
                "missing IFD at {offset}"
            ),
            _ => assert_eq!(offset, 0),
        }
    }
}

#[test]
fn exposed_last_modified_and_explicit_opaque_trust() {
    let modified = "Thu, 01 Jan 1970 00:00:02 GMT";
    for (exposed, trust, live_probe) in [
        (Some(modified), PackTrust::Verified, false),
        (None, PackTrust::Verified, true),
        (None, PackTrust::Unverified, false),
        (Some("\"other\""), PackTrust::Unverified, true),
    ] {
        let mut engine = Engine::new(Config::default());
        assert_eq!(
            engine.install_pack_snapshot(
                SourceId(1),
                rg_index::snapshot(&mut &TIFF[..]).unwrap().1,
                Some(TAG.into()),
                TIFF.len() as u64,
                ORIGIN,
                Some(modified.into()),
                trust
            ),
            InstallStatus::Installed
        );
        let mut net = SimNet::new(4, 111, 811);
        net.add_source(SourceId(1), TIFF.to_vec(), exposed.unwrap_or(""));
        if exposed.is_none() {
            net.etags.remove(&(SourceId(1), rg_core::ObjectId::ROOT));
        }
        let (_, stats) = net.run_query(&mut engine, query()).unwrap();
        assert_eq!(stats.bytes_ingested_metadata > 0, live_probe);
    }
}

#[test]
fn packed_fetch_requires_response_headers_and_discards_late_stale_body() {
    let mut engine = Engine::new(Config::default());
    let (_, chunks) = rg_index::snapshot(&mut &TIFF[..]).unwrap();
    engine.install_snapshot(
        SourceId(1),
        chunks,
        Some(TAG.into()),
        TIFF.len() as u64,
        ORIGIN,
    );
    let query = engine.submit(query());
    let Action::Fetch { id, .. } = engine.poll(WorkBudget::UNLIMITED) else {
        panic!("data fetch")
    };
    assert!(engine.ingest_bytes(id, &[0xff]).is_err());
    engine
        .response_begin(
            id,
            &ResponseMeta {
                status: 416,
                content_range_start: None,
                content_range_end_inclusive: None,
                content_length: None,
                complete_length: None,
                validator: None,
            },
        )
        .unwrap();
    engine.ingest_bytes(id, &[0xff; 1024]).unwrap();
    engine.fetch_end(id, Ok(()));
    assert_eq!(engine.active_query_id(), Some(query));
    assert!(matches!(engine.poll(WorkBudget::UNLIMITED),Action::Cancel {id:stale} if stale == id));
    assert!(
        matches!(engine.poll(WorkBudget::UNLIMITED),Action::Fetch {id:fresh,offset:0,..} if fresh != id)
    );
}

// The fixture uses classic little-endian TIFF. These tags point to out-of-line
// arrays, so editing one element preserves the rest of its real COG metadata.
fn tag_payload(file: &[u8], tag: u16) -> usize {
    let ifd = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(file[ifd..ifd + 2].try_into().unwrap()) as usize;
    let entry = file[ifd + 2..]
        .chunks_exact(12)
        .take(count)
        .find(|entry| u16::from_le_bytes(entry[..2].try_into().unwrap()) == tag)
        .unwrap();
    u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize
}

fn old_geometry() -> Vec<u8> {
    let mut old = TIFF.to_vec();
    let scale = tag_payload(TIFF, 33550);
    let x = f64::from_le_bytes(TIFF[scale..scale + 8].try_into().unwrap());
    old[scale..scale + 8].copy_from_slice(&(x * 2.).to_le_bytes());
    old
}

fn install(engine: &mut Engine, id: u32, snapshot: &[u8], tag: &str) {
    assert_eq!(
        engine.install_snapshot(
            SourceId(id),
            rg_index::snapshot(&mut &snapshot[..]).unwrap().1,
            Some(tag.into()),
            snapshot.len() as u64,
            ORIGIN
        ),
        InstallStatus::Installed
    );
}

#[test]
fn stale_packed_sparse_tile_cannot_suppress_the_only_data_read() {
    let mut sparse = TIFF.to_vec();
    let count = tag_payload(TIFF, 325);
    let offset = tag_payload(TIFF, 324);
    sparse[count..count + 2].fill(0);
    sparse[offset..offset + 4].fill(0);
    let old = rg_format::parse_cog(&sparse).unwrap();
    assert_eq!(old.ifds[0].tile_byte_counts[0], 0);
    let mut engine = Engine::new(cold_block_config());
    install(&mut engine, 1, &sparse, "\"old\"");
    let mut net = SimNet::new(12, 131, 151);
    net.add_source(SourceId(1), TIFF.to_vec(), TAG);
    let (got, stats) = net.run_query(&mut engine, query()).unwrap();
    let (expected, live) = net
        .run_query(&mut Engine::new(cold_block_config()), query())
        .unwrap();
    assert_eq!(got, expected);
    assert_eq!(stats.bytes_ingested_blocks, live.bytes_ingested_blocks);
    assert!(stats.bytes_ingested_blocks > 0);
    assert_eq!(stats.histogram.unwrap().bins, live.histogram.unwrap().bins);
}

#[test]
fn stale_geometry_cannot_fail_a_valid_multi_input_plan() {
    let old = old_geometry();
    let mut spec = query();
    spec.inputs = (1..=3)
        .map(|id| InputBinding::fixed(SourceId(id), 0, 0))
        .collect();
    let mut net = SimNet::new(10, 51, 151);
    let mut engine = Engine::new(cold_block_config());
    for id in 1..=3 {
        net.add_source(SourceId(id), TIFF.to_vec(), TAG);
        if id == 1 {
            install(&mut engine, id, TIFF, TAG);
        } else {
            install(&mut engine, id, &old, "\"old\"");
        }
    }
    let (got, stats) = net.run_query(&mut engine, spec.clone()).unwrap();
    let (expected, live) = net
        .run_query(&mut Engine::new(cold_block_config()), spec)
        .unwrap();
    assert_eq!(got, expected);
    assert_eq!(stats.bytes_ingested_blocks, live.bytes_ingested_blocks);
    // The two stale geometries are reparsed. The matching pack only costs one byte.
    assert!(stats.bytes_ingested_metadata <= 2 * (live.bytes_ingested_metadata / 3) + 1);
}

#[test]
fn bounds_only_probe_checks_packed_geometry_once_without_pixel_reads() {
    let old = old_geometry();
    let live_bounds = rg_exec::footprint_3857(&rg_format::parse_cog(TIFF).unwrap().into()).unwrap();
    let mut net = SimNet::new(6, 100, 2048);
    net.add_source(SourceId(1), TIFF.to_vec(), TAG);
    for (bytes, tag, stale) in [(&old[..], "\"old\"", true), (TIFF, TAG, false)] {
        let mut engine = Engine::new(Config::default());
        install(&mut engine, 1, bytes, tag);
        assert_eq!(
            engine.source_bounds_3857(SourceId(1)) != Some(live_bounds),
            stale
        );
        engine.submit_probe(&[SourceId(1)]);
        let stats = net
            .drive(&mut engine, |_, _| Err("unexpected probe output".into()))
            .unwrap();
        assert_eq!(stats.bytes_ingested_blocks, 0);
        assert!(stats.bytes_ingested_metadata >= 1);
        assert_eq!(stats.bytes_ingested_metadata > 1, stale);
        assert_eq!(engine.source_bounds_3857(SourceId(1)), Some(live_bounds));
        engine.submit_probe(&[SourceId(1)]);
        assert!(matches!(
            engine.poll(WorkBudget::UNLIMITED),
            Action::Done { .. }
        ));
    }
}

#[test]
fn stale_offscreen_geometry_is_verified_before_publishing_the_manifest() {
    let mut old = TIFF.to_vec();
    let x = tag_payload(TIFF, 33922) + 3 * 8;
    let live_x = f64::from_le_bytes(TIFF[x..x + 8].try_into().unwrap());
    old[x..x + 8].copy_from_slice(&(live_x - 5_000_000.).to_le_bytes());
    let bounds = rg_exec::footprint_3857(&rg_format::parse_cog(TIFF).unwrap().into()).unwrap();
    let camera = rg_plan::Camera3857 {
        bounds: [bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y],
        width: 64,
        height: 64,
    };
    let run = |pack| {
        let mut engine = Engine::new(Config::default());
        if pack {
            install(&mut engine, 1, &old, "\"old\"");
        }
        engine.submit_native_camera(query().inputs, camera, query().program, Vec::new());
        let mut net = SimNet::new(82, 91, 319);
        net.add_source(SourceId(1), TIFF.to_vec(), TAG);
        let mut manifests = Vec::new();
        let mut strips = std::collections::BTreeMap::new();
        net.drive(&mut engine, |engine, action| {
            match action {
                Action::PlannedGeometry(meshes) => {
                    manifests.push(
                        meshes
                            .iter()
                            .map(|(_, m)| (m.tile.tile_id, m.tile.coord(), m.tile.valid_rect))
                            .collect::<Vec<_>>(),
                    );
                }
                Action::NativeStrip {
                    tile_id,
                    row_start,
                    data,
                    token,
                    ..
                } => {
                    assert!(strips.insert((tile_id, row_start), data.to_vec()).is_none());
                    engine.release(token);
                }
                _ => panic!("unexpected camera output"),
            }
            Ok(())
        })
        .unwrap();
        (manifests, strips)
    };
    let reference = run(false);
    assert_eq!(reference.0.len(), 1);
    assert!(!reference.1.is_empty());
    assert_eq!(run(true), reference);
}

#[test]
fn stale_pack_retry_preserves_point_series_per_scene_calibration() {
    let bounds = rg_exec::footprint_3857(&rg_format::parse_cog(TIFF).unwrap().into()).unwrap();
    let cx = (bounds.min_x + bounds.max_x) * 0.5;
    let cy = (bounds.min_y + bounds.max_y) * 0.5;
    let scenes = vec![
        rg_exec::MosaicScene {
            inputs: vec![InputBinding::auto(SourceId(1), 0)],
            bounds: None,
        },
        rg_exec::MosaicScene {
            inputs: vec![InputBinding::auto(SourceId(2), 0)],
            bounds: None,
        },
    ];
    let base = Program::compile(&Expr::band(0)).unwrap();
    let calibrated = vec![
        Program::compile(&Expr::band(0)).unwrap(),
        Program::compile(&Expr::band_scaled(0, 1., 5.)).unwrap(),
    ];

    let mut engine = Engine::new(Config::default());
    install(&mut engine, 1, TIFF, "\"stale-1\"");
    install(&mut engine, 2, TIFF, "\"stale-2\"");
    let mut net = SimNet::new(88, 91, 319);
    net.add_source(SourceId(1), TIFF.to_vec(), TAG);
    net.add_source(SourceId(2), TIFF.to_vec(), TAG);

    engine.submit_point_series_calibrated(
        scenes,
        cx,
        cy,
        rg_exec::SeriesLevel::Finest,
        base,
        calibrated,
    );
    let stats = net
        .drive(&mut engine, |_, a| match a {
            Action::SeriesSample { .. } => Ok(()),
            a => panic!("unexpected action: {a:?}"),
        })
        .unwrap();
    let samples = stats.series.expect("retried calibrated point series");
    assert_eq!(samples.len(), 2);
    assert_eq!(samples[0].status, rg_exec::SeriesStatus::Ok);
    assert_eq!(samples[1].status, rg_exec::SeriesStatus::Ok);
    assert_eq!(samples[0].value, samples[0].raw);
    assert_eq!(samples[1].value, samples[1].raw + 5.0);
}

#[test]
fn stale_pack_retry_clears_target_native_have() {
    let idx = rg_format::parse_cog(TIFF).unwrap();
    let ifd = &idx.ifds[0];
    let tile_w = ifd.tile_width.min(ifd.width);
    let tile_h = ifd.tile_height.min(ifd.height);
    let t0 = rg_plan::NativeTileSpec {
        tile_id: 0,
        primary_ifd: 0,
        tx: 0,
        ty: 0,
        valid_rect: rg_core::Rect::new(0, 0, tile_w, tile_h),
    };
    let t1 = rg_plan::NativeTileSpec {
        tile_id: 1,
        primary_ifd: 0,
        tx: 1,
        ty: 0,
        valid_rect: rg_core::Rect::new(tile_w, 0, (tile_w * 2).min(ifd.width), tile_h),
    };

    let mut engine = Engine::new(Config::default());
    install(&mut engine, 1, TIFF, "\"stale\"");
    let mut net = SimNet::new(89, 91, 319);
    net.add_source(SourceId(1), TIFF.to_vec(), TAG);

    // Claim tile (0, 0, 0) was already resident from the stale revision, while (0, 1, 0) needs fetch.
    // Fetching (0, 1, 0) detects the validator mismatch and triggers retry_stale_pack, which must
    // clear `have` so tile (0, 0, 0) is also streamed from the new revision.
    engine.submit_native(rg_exec::NativeQuerySpec {
        tiles: vec![t0, t1],
        inputs: vec![InputBinding::fixed(SourceId(1), 0, 0)],
        program: Program::compile(&Expr::band(0)).unwrap(),
        output_format: rg_core::PixelFormat::R32ui,
        have: vec![rg_core::TileCoord {
            ifd: 0,
            tx: 0,
            ty: 0,
        }],
        band_rows: 32,
    });
    let mut seen_tiles = std::collections::BTreeSet::new();
    net.drive(&mut engine, |e, a| {
        if let Action::NativeStrip { tx, ty, token, .. } = a {
            seen_tiles.insert((tx, ty));
            e.release(token);
        }
        Ok(())
    })
    .unwrap();
    assert!(
        seen_tiles.contains(&(0, 0)),
        "stale tile (0, 0) in `have` must be re-emitted after stale-pack retry, saw {seen_tiles:?}"
    );
    assert!(seen_tiles.contains(&(1, 0)));
}
