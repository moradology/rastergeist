//! `rg_session::Session` must be a transparent wrapper: a window render driven through
//! `Command`/`poll` produces the same pixels and histogram as driving `Engine` directly
//! over `SimNet`, and reports exactly one terminal.
use super::*;
use cogzilla_tiff::Compression as TiffCompression;
use cogzilla_tiff::geotiff::*;
use rg_core::{FragToken, PixelFormat, QueryId, Rect};
use rg_exec::{Config, OutputSpec};
use rg_expr::{Expr, Program};
use rg_kernel::{ColorRamp, ResampleMode};
use rg_plan::InputBinding;
use rg_session::{Cmd, Event, Outcome, Payload, PollTag, Session, SessionConfig, Submit};

const SIZE: u32 = 192;

fn cog() -> Vec<u8> {
    let spec = GeoTiffSpec {
        width: SIZE,
        height: SIZE,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: Some("65535"),
        bbox: [-1.0e6, -1.0e6, 1.0e6, 1.0e6],
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: TiffCompression::Deflate,
        tile_size: Some(64),
        overviews: false,
        ..Default::default()
    };
    write_geotiff_with_options(&spec, options, |buf| {
        for py in 0..SIZE {
            for px in 0..SIZE {
                buf.extend_from_slice(&(((px * 5 + py * 11) % 4000 + 1) as u16).to_le_bytes());
            }
        }
    })
    .to_vec()
}

#[test]
fn session_window_render_matches_direct_engine_run() {
    let file = cog();
    let (w, h) = (96u32, 80u32);

    let mut net = SimNet::new(7, 100, 5000);
    net.add_source(SourceId(1), file.clone(), "etag-1");
    let mut engine = Engine::new(Config::default());
    let (expected, expected_stats) = net
        .run_query(
            &mut engine,
            QuerySpec {
                inputs: vec![InputBinding::fixed(SourceId(1), 0, 0)],
                window: Rect::new(0, 0, w, h),
                reproj: None,
                resample: ResampleMode::Nearest,
                program: Program::compile(&Expr::band(0)).unwrap(),
                output: OutputSpec {
                    format: PixelFormat::Rgba8,
                    ramp: Some(ColorRamp::viridis(0.0, 4000.0)),
                    histogram: Some((0.0, 4000.0, 32)),
                },
            },
        )
        .unwrap();

    let mut s = Session::new(SessionConfig::default());
    let events = s.command(Cmd::Submit(Submit::SingleBand {
        source: 1,
        ifd: 0,
        band: 0,
        window: [0, 0, w, h],
        vmin: 0.0,
        vmax: 4000.0,
        ramp: 2,
    }));
    let [Event::Submitted { query, .. }] = events.as_slice() else {
        panic!("{events:?}")
    };
    let query: QueryId = *query;

    let mut canvas = vec![0u8; (w * h * 4) as usize];
    let mut inflight: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    let mut terminals = 0;
    let summary = loop {
        let rec = s.poll(WorkBudget::UNLIMITED);
        match rec.payload {
            Payload::Fetch {
                id, offset, len, ..
            } => {
                inflight.insert(id, (offset, (offset + len).min(file.len() as u64)));
            }
            Payload::Emit { rect, token, .. } => {
                let data = s.fragment(FragToken(token)).unwrap().to_vec();
                let fw = rect[2] as usize;
                for row in 0..rect[3] as usize {
                    let dst = ((rect[1] as usize + row) * w as usize + rect[0] as usize) * 4;
                    canvas[dst..dst + fw * 4]
                        .copy_from_slice(&data[row * fw * 4..(row + 1) * fw * 4]);
                }
                s.command(Cmd::ReleaseFrag(FragToken(token)));
            }
            Payload::Done(summary) => {
                terminals += 1;
                assert_eq!(rec.query, query.0);
                break summary;
            }
            Payload::Failed { message } => panic!("{message}"),
            _ => {}
        }
        if matches!(rec.tag, PollTag::Idle | PollTag::Yield)
            && let Some((&id, &(offset, end))) = inflight.iter().next()
        {
            inflight.remove(&id);
            let fetch = FetchId(id);
            s.command(Cmd::ResponseHeaders {
                fetch,
                meta: rg_exec::ResponseMeta::partial(offset..end, file.len() as u64),
            });
            let mid = offset + (end - offset) / 2;
            for part in [
                &file[offset as usize..mid as usize],
                &file[mid as usize..end as usize],
            ] {
                let ev = s.command(Cmd::IngestBytes {
                    fetch,
                    bytes: part.to_vec(),
                });
                assert!(ev.is_empty(), "{ev:?}");
            }
            s.command(Cmd::FetchEnd { fetch, ok: true });
        }
    };
    assert_eq!(terminals, 1);
    assert_eq!(s.outcome(query), Some(Outcome::Done));
    assert_eq!(canvas, expected, "pixels differ from the direct engine run");
    let hist = expected_stats.histogram.unwrap();
    assert_eq!(
        summary.histogram,
        hist.bins.iter().map(|&b| b as u32).collect::<Vec<_>>()
    );
    assert_eq!(summary.counters[4], u64::from(expected_stats.units_emitted));
}

const BAND0_IR: [u8; 12] = [1, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0];

#[test]
fn superseded_held_native_strip_is_discarded_and_reemitted_by_replacement() {
    use rg_session::RunKind;

    let file = cog();
    let index = rg_format::parse_cog(&file).unwrap();
    let mut s = Session::new(SessionConfig::default());
    s.command(Cmd::SetGpuExpr(false));
    s.command(Cmd::SetBudget {
        arena_bytes: 8 << 20,
        streaming_band_rows: 16,
    });
    s.command(Cmd::RegisterSource {
        source: SourceId(1),
        index: Box::new(index),
    });

    let camera_submit = || {
        Cmd::Submit(Submit::NativeCamera {
            bindings: vec![(1, 0)],
            bounds: [-1.0e6, -1.0e6, 1.0e6, 1.0e6],
            width: SIZE,
            height: SIZE,
            ir: BAND0_IR.to_vec(), // Band(0)
        })
    };

    let events = s.command(camera_submit());
    let [Event::Submitted { query: q1, .. }] = events.as_slice() else {
        panic!("{events:?}");
    };
    let q1 = *q1;

    // 192x192 with 64x64 tiles (9 tiles) and 16 band rows => 36 strips total.
    // Consume the first 35 strips, then peek the 36th without delivering it.
    let mut inflight: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    let mut q1_strips: Vec<(u32, u32, u32)> = Vec::new();
    let target_before_peek = 35usize;
    loop {
        if q1_strips.len() == target_before_peek {
            // Peek the 36th strip (holding it in Session::held without delivering).
            let mut peeked_strip = false;
            for _ in 0..64 {
                let len = s.peek_len(WorkBudget::UNLIMITED);
                // NativeStrip record is 16-byte header + 56-byte payload = 72 bytes.
                if len == 72 {
                    peeked_strip = true;
                    break;
                }
                let rec = s.poll(WorkBudget::UNLIMITED);
                if let Payload::Fetch {
                    id, offset, len, ..
                } = rec.payload
                {
                    inflight.insert(id, (offset, (offset + len).min(file.len() as u64)));
                }
                if matches!(rec.tag, PollTag::Idle | PollTag::Yield)
                    && let Some((&id, &(offset, end))) = inflight.iter().next()
                {
                    inflight.remove(&id);
                    let fetch = FetchId(id);
                    s.command(Cmd::ResponseHeaders {
                        fetch,
                        meta: rg_exec::ResponseMeta::partial(offset..end, file.len() as u64),
                    });
                    s.command(Cmd::IngestBytes {
                        fetch,
                        bytes: file[offset as usize..end as usize].to_vec(),
                    });
                    s.command(Cmd::FetchEnd { fetch, ok: true });
                }
            }
            assert!(peeked_strip, "expected to peek the final NativeStrip");
            break;
        }
        let rec = s.poll(WorkBudget::UNLIMITED);
        match (rec.tag, rec.payload) {
            (
                _,
                Payload::Fetch {
                    id, offset, len, ..
                },
            ) => {
                inflight.insert(id, (offset, (offset + len).min(file.len() as u64)));
            }
            (
                PollTag::NativeStrip,
                Payload::NativeStrip {
                    tile_id,
                    row_start,
                    row_count,
                    token,
                    ..
                },
            ) => {
                assert_eq!(rec.query, q1.0);
                q1_strips.push((tile_id, row_start, row_count));
                s.command(Cmd::ReleaseFrag(FragToken(token)));
            }
            (_, Payload::Failed { message }) => panic!("{message}"),
            (_, Payload::Done(_)) => panic!("completed before peeking 36th strip"),
            _ => {}
        }
        if matches!(rec.tag, PollTag::Idle | PollTag::Yield)
            && let Some((&id, &(offset, end))) = inflight.iter().next()
        {
            inflight.remove(&id);
            let fetch = FetchId(id);
            s.command(Cmd::ResponseHeaders {
                fetch,
                meta: rg_exec::ResponseMeta::partial(offset..end, file.len() as u64),
            });
            s.command(Cmd::IngestBytes {
                fetch,
                bytes: file[offset as usize..end as usize].to_vec(),
            });
            s.command(Cmd::FetchEnd { fetch, ok: true });
        }
    }

    // Submit the identical camera while strip 36 of q1 is held.
    let events2 = s.command(camera_submit());
    let [
        Event::Terminal(term),
        Event::Submitted {
            query: q2,
            kind: RunKind::Render,
        },
    ] = events2.as_slice()
    else {
        panic!("{events2:?}");
    };
    assert_eq!(term.query, q1);
    let q2 = *q2;

    // Drive q2 to completion: q1's held strip must NOT be delivered, and q2 MUST emit the missing strip.
    let mut q2_strips: Vec<(u32, u32, u32)> = Vec::new();
    loop {
        let rec = s.poll(WorkBudget::UNLIMITED);
        match (rec.tag, rec.payload) {
            (
                _,
                Payload::Fetch {
                    id, offset, len, ..
                },
            ) => {
                inflight.insert(id, (offset, (offset + len).min(file.len() as u64)));
            }
            (
                PollTag::NativeStrip,
                Payload::NativeStrip {
                    tile_id,
                    row_start,
                    row_count,
                    token,
                    ..
                },
            ) => {
                assert_eq!(
                    rec.query, q2.0,
                    "stale held strip from q1 must not be delivered"
                );
                q2_strips.push((tile_id, row_start, row_count));
                s.command(Cmd::ReleaseFrag(FragToken(token)));
            }
            (_, Payload::Done(_)) => {
                assert_eq!(rec.query, q2.0);
                break;
            }
            (_, Payload::Failed { message }) => panic!("{message}"),
            _ => {}
        }
        if matches!(rec.tag, PollTag::Idle | PollTag::Yield)
            && let Some((&id, &(offset, end))) = inflight.iter().next()
        {
            inflight.remove(&id);
            let fetch = FetchId(id);
            s.command(Cmd::ResponseHeaders {
                fetch,
                meta: rg_exec::ResponseMeta::partial(offset..end, file.len() as u64),
            });
            s.command(Cmd::IngestBytes {
                fetch,
                bytes: file[offset as usize..end as usize].to_vec(),
            });
            s.command(Cmd::FetchEnd { fetch, ok: true });
        }
    }
    assert_eq!(
        q2_strips.len(),
        1,
        "q2 must re-emit the 1 undelivered strip from q1, got {q2_strips:?}"
    );
    assert_eq!(
        q2_strips[0].1, 48,
        "expected final 16-row strip (rows 48..64)"
    );
    assert_eq!(q2_strips[0].2, 16);
}

#[test]
fn manifest_failed_after_delivery_cancels_session_run_immediately() {
    use rg_session::{Reply, RunKind, Terminal};

    let file = cog();
    let index = rg_format::parse_cog(&file).unwrap();
    let mut s = Session::new(SessionConfig::default());
    s.command(Cmd::SetGpuExpr(false));
    s.command(Cmd::RegisterSource {
        source: SourceId(1),
        index: Box::new(index),
    });

    let events = s.command(Cmd::Submit(Submit::NativeCamera {
        bindings: vec![(1, 0)],
        bounds: [-1.0e6, -1.0e6, 1.0e6, 1.0e6],
        width: SIZE,
        height: SIZE,
        ir: BAND0_IR.to_vec(),
    }));
    let [Event::Submitted { query, .. }] = events.as_slice() else {
        panic!("{events:?}");
    };
    let query = *query;

    // Consume the delivered NativeView manifest.
    let mut seq = None;
    for _ in 0..64 {
        let rec = s.poll(WorkBudget::UNLIMITED);
        if rec.tag == PollTag::NativeView {
            let manifest = rg_exec::manifest_v4::decode(s.view(query)).unwrap();
            seq = Some(manifest.seq);
            break;
        }
    }
    let seq = seq.expect("expected NativeView manifest");
    assert_eq!(s.active(), Some(query));
    assert_eq!(s.outcome(query), None);

    // Report ManifestFailed(seq): must return ManifestAck(true) AND transition the run to Cancelled immediately.
    let events = s.command(Cmd::ManifestFailed { seq });
    assert_eq!(
        events,
        [
            Event::Reply(Reply::ManifestAck(true)),
            Event::Terminal(Terminal {
                query,
                kind: RunKind::Render,
                outcome: Outcome::Cancelled,
            }),
        ]
    );
    assert_eq!(s.active(), None);
    assert_eq!(s.outcome(query), Some(Outcome::Cancelled));
    assert_eq!(s.poll(WorkBudget::UNLIMITED).tag, PollTag::Idle);
}
