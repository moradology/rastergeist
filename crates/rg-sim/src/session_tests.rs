//! `rg_session::Session` must be a transparent wrapper: a window render driven through
//! `Command`/`poll` produces the same pixels and histogram as driving `Engine` directly
//! over `SimNet`, and reports exactly one terminal.
use super::*;
use cogzilla_tiff::geotiff::*;
use rg_core::{FragToken, PixelFormat, QueryId, Rect};
use rg_exec::{Config, OutputSpec};
use rg_expr::{Expr, Program};
use rg_format::TiffCompression;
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
            s.command(Cmd::ResponseBegin {
                fetch,
                status: 206,
                range_start: Some(offset),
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
    assert_eq!(s.outcome(query), Some(&Outcome::Done));
    assert_eq!(canvas, expected, "pixels differ from the direct engine run");
    let hist = expected_stats.histogram.unwrap();
    assert_eq!(
        summary.histogram,
        hist.bins.iter().map(|&b| b as u32).collect::<Vec<_>>()
    );
    assert_eq!(summary.counters[4], u64::from(expected_stats.units_emitted));
}
