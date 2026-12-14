//! Exercise the real point planner, row-watermark cancellation and warm inspector.
use super::*;
use cogzilla_tiff::parse_cog;
use rg_core::{PixelFormat, Rect};
use rg_exec::{Config, MosaicScene, OutputSpec, SeriesLevel, SeriesSample, SeriesStatus};
use rg_expr::{Expr, Program};
use rg_kernel::ResampleMode;
use rg_plan::InputBinding;
use std::sync::Arc;

fn program() -> Program {
    Program::compile(&Expr::band(0)).unwrap()
}
fn scene(id: u32) -> MosaicScene {
    MosaicScene {
        inputs: vec![InputBinding::auto(SourceId(id), 0)],
        bounds: None,
    }
}
fn words(s: &SeriesSample) -> [u64; 8] {
    s.to_array().map(f64::to_bits)
}

#[test]
fn temporal_drill_keeps_scene_order_status_raw_and_render_parity() {
    let bbox = [0., 0., 512., 512.];
    let base = super::inspect_tests::cog_bytes(3857, bbox, 0, false);
    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(209, 37, 449);
    let scenes = [42, 90, 3, 17].map(scene).to_vec();
    for &id in &[42, 90, 3, 17] {
        let file = if id == 3 {
            super::inspect_tests::cog_bytes(3857, [2000., 0., 2512., 512.], 500, false)
        } else {
            base.clone()
        };
        let mut cog = parse_cog(&file).unwrap();
        if id == 90 {
            cog.nodata_f64 = Some(8.);
            cog.nodata = Some(8.);
        }
        if id == 17 {
            let dir = &mut Arc::make_mut(&mut cog.ifds)[0];
            let mut counts = dir.tile_byte_counts.to_vec();
            counts[0] = 0;
            dir.tile_byte_counts = counts.into();
        }
        engine.register_source_index(SourceId(id), cog);
        net.add_source(SourceId(id), file, "v1");
    }
    let (x, y) = (1.5, 511.5);
    let cold = engine.inspect_stack_3857(&scenes, x, y, SeriesLevel::Render, &program());
    assert_eq!(
        cold.iter().map(|s| s.status).collect::<Vec<_>>(),
        [
            SeriesStatus::NotResident,
            SeriesStatus::NotResident,
            SeriesStatus::Outside,
            SeriesStatus::Sparse
        ]
    );
    let qid = engine.submit_point_series(scenes.clone(), x, y, SeriesLevel::Render, program());
    let mut streamed = BTreeMap::new();
    let stats = net
        .drive(&mut engine, |_, action| {
            let Action::SeriesSample { query, sample } = action else {
                panic!("{action:?}")
            };
            assert_eq!(qid, query);
            assert!(streamed.insert(sample.scene, words(&sample)).is_none());
            Ok(())
        })
        .unwrap();
    let samples = stats.series.unwrap();
    assert_eq!(
        samples.iter().map(|s| s.status).collect::<Vec<_>>(),
        [
            SeriesStatus::Ok,
            SeriesStatus::Nodata,
            SeriesStatus::Outside,
            SeriesStatus::Sparse
        ]
    );
    assert_eq!(
        (
            samples[0].value,
            samples[0].raw,
            samples[0].src_x,
            samples[0].src_y
        ),
        (8., 8., 1, 0)
    );
    assert_eq!(samples[1].raw, 8.);
    assert_eq!(
        samples.iter().map(words).collect::<Vec<_>>(),
        streamed.values().copied().collect::<Vec<_>>()
    );
    assert_eq!(
        samples.iter().map(words).collect::<Vec<_>>(),
        engine
            .inspect_stack_3857(&scenes, x, y, SeriesLevel::Render, &program())
            .iter()
            .map(words)
            .collect::<Vec<_>>()
    );
    // A fetching point series does not install or replace the displayed render
    // (inspect_series_3857 falls back to the single first_ready source).
    assert_eq!(
        engine.inspect_series_3857(x, y, SeriesLevel::Render).len(),
        1
    );
    assert_eq!(stats.http_block_fetches, 2);
}

#[test]
fn clicked_row_stops_deflate_and_reuses_viewport_rows() {
    let file = super::early_stop_tests::cog_file(
        512,
        512,
        512,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let len = cog.ifds[0].tile_byte_counts[0] as u64;
    let mut net = SimNet::new(31, 127, 511);
    let mut engine = Engine::new(Config::default());
    let scenes = vec![scene(8)];
    let id = SourceId(8);
    engine.register_source_index(id, cog);
    net.add_source(id, file, "v1");
    engine.submit_point_series(scenes.clone(), 15.5, 510.5, SeriesLevel::Finest, program());
    let stats = net
        .drive(&mut engine, |_, a| {
            assert!(matches!(a, Action::SeriesSample { .. }));
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.early_stop.early_stop_blocks, 1);
    assert_eq!(stats.early_stop.fetches_cancelled, 1);
    assert!(
        stats.bytes_ingested_blocks < len / 4,
        "{} / {len}",
        stats.bytes_ingested_blocks
    );
    let (_, render) = net
        .run_query(
            &mut engine,
            QuerySpec {
                inputs: vec![InputBinding::fixed(id, 0, 0)],
                window: Rect::new(0, 0, 512, 512),
                reproj: None,
                resample: ResampleMode::Nearest,
                program: program(),
                output: OutputSpec {
                    format: PixelFormat::R32ui,
                    ramp: None,
                    histogram: None,
                },
            },
        )
        .unwrap();
    assert_eq!(render.http_block_fetches, 1);
    let hit = engine.inspect_point_3857(3.5, 218.5).unwrap();
    let warm = engine.inspect_series_3857(3.5, 218.5, SeriesLevel::Render);
    assert_eq!((warm[0].value, warm[0].raw), (hit.value, hit.raw));
    engine.submit_point_series(scenes, 3.5, 218.5, SeriesLevel::Render, program());
    let stats = net
        .drive(&mut engine, |_, a| {
            assert!(matches!(a, Action::SeriesSample { .. }));
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.http_block_fetches, 0);
    assert_eq!(words(&stats.series.unwrap()[0]), words(&warm[0]));
}

#[test]
fn render_level_uses_the_camera_overview_even_when_the_fine_pixel_is_resident() {
    let file = super::inspect_tests::cog_bytes(3857, [0., 0., 512., 512.], 0, true);
    let cog = parse_cog(&file).unwrap();
    assert!(cog.ifds.len() >= 2);
    let id = SourceId(9);
    let (mut net, mut engine) = (SimNet::new(123, 95, 749), Engine::new(Config::default()));
    engine.register_source_index(id, cog);
    net.add_source(id, file, "v1");
    let (x, y) = (21.5, 512. - 19.5);
    let scenes = vec![scene(9)];
    engine.submit_point_series(scenes.clone(), x, y, SeriesLevel::Finest, program());
    let fine = net
        .drive(&mut engine, |_, _| Ok(()))
        .unwrap()
        .series
        .unwrap()[0];
    assert_eq!((fine.ifd, fine.src_x, fine.src_y), (0, 21, 19));
    engine.submit_native_camera(
        scenes[0].inputs.clone(),
        rg_plan::Camera3857 {
            bounds: [0., 0., 512., 512.],
            width: 256,
            height: 256,
        },
        program(),
        vec![],
    );
    let stats = net
        .drive(&mut engine, |engine, a| {
            match a {
                Action::NativeStrip { token, .. } => engine.release(token),
                Action::PlannedGeometry(_) => (),
                _ => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.resolved_ifd, 1);
    let warm = engine.inspect_series_3857(x, y, SeriesLevel::Render)[0];
    assert_eq!((warm.ifd, warm.src_x, warm.src_y), (1, 10, 9));
    assert_eq!(
        words(&fine),
        words(&engine.inspect_series_3857(x, y, SeriesLevel::Finest)[0])
    );
    engine.submit_point_series(scenes, x, y, SeriesLevel::Render, program());
    let fetched = net.drive(&mut engine, |_, _| Ok(())).unwrap();
    assert_eq!(fetched.http_block_fetches, 0);
    assert_eq!(words(&warm), words(&fetched.series.unwrap()[0]));
}

#[test]
fn wasm_abi_stream_terminal_and_warm_records_agree() {
    use super::inspect_tests::wasm_run;
    use rg_session::{Cmd, Payload, PollRecord, PollTag, Submit};
    use rg_wasm::{rg_abi_version, rg_engine_free, rg_engine_new, rg_ingest_bytes, rg_poll};
    let file = super::inspect_tests::cog_bytes(3857, [0., 0., 512., 512.], 0, false);
    let handle = rg_engine_new(2 << 20, 8);
    assert_eq!(rg_abi_version(), 6);
    let x = 1.5;
    let y = 511.5;
    // Two scenes bind the same COG to prove that the scene axis survives deduplicated I/O.
    let stack = Submit::PointSeries {
        bindings: vec![(3, 0), (3, 0)],
        counts: Some(vec![1, 1]),
        n_scenes: 2,
        x,
        y,
        level: u32::MAX,
        ir: vec![1, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0],
    };
    let submitted = wasm_run(handle, &Cmd::Submit(stack.clone())).unwrap();
    assert_eq!(submitted[0].0, 1);
    let mut streamed = BTreeMap::new();
    let mut completed = None;
    for _ in 0..256 {
        let mut out = vec![0; 4096];
        let n = rg_poll(handle, 0, u64::MAX, out.as_mut_ptr(), out.len());
        assert!(n > 0);
        let (r, _) = PollRecord::decode(&out[..n as usize]).unwrap();
        match (r.tag, r.payload) {
            (
                PollTag::Fetch,
                Payload::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                },
            ) => {
                assert_eq!(source, 3);
                let fetch = FetchId(id);
                let end = (offset + len).min(file.len() as u64) as usize;
                let chunk = &file[offset as usize..end];
                wasm_run(
                    handle,
                    &Cmd::ResponseHeaders {
                        fetch,
                        meta: rg_exec::ResponseMeta::partial(offset..end as u64, file.len() as u64),
                    },
                )
                .unwrap();
                assert_eq!(rg_ingest_bytes(handle, id, chunk.as_ptr(), chunk.len()), 0);
                wasm_run(handle, &Cmd::FetchEnd { fetch, ok: true }).unwrap();
            }
            (PollTag::SeriesSample, Payload::SeriesSample(s)) => {
                assert!(streamed.insert(f64::from_bits(s[0]) as u16, s).is_none());
            }
            (PollTag::Done, Payload::Done(d)) => {
                completed = d.series;
                break;
            }
            (PollTag::Idle | PollTag::Yield | PollTag::CancelFetch, _) => (),
            (tag, payload) => panic!("{tag:?}: {payload:?}"),
        }
    }
    let records = completed.expect("terminal series");
    assert_eq!(records.len(), 2);
    assert_eq!(streamed.into_values().collect::<Vec<_>>(), records);
    let replies = wasm_run(
        handle,
        &Cmd::InspectStack {
            stack,
            scene_values: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(replies[0].0, 4);
    let body = &replies[0].1;
    assert_eq!(body.len(), 8 + 2 * 8 * 8);
    assert_eq!(&body[..8], &[2, 0, 0, 0, 0, 0, 0, 0]);
    for (i, record) in body[8..].chunks_exact(64).enumerate() {
        let words: Vec<_> = record
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(words, records[i]);
        let expected = [i as f64, 1., 8., 8., 0., 1., 0., 0.];
        assert_eq!(words, expected.map(f64::to_bits));
    }
    rg_engine_free(handle);
}

#[test]
fn calibrated_shared_block_has_one_fetch_and_a_distinct_value_per_scene() {
    let file = super::inspect_tests::cog_bytes(3857, [0., 0., 512., 512.], 0, false);
    let mut net = SimNet::new(11, 101, 219);
    let mut engine = Engine::new(Config::default());
    let id = SourceId(9);
    engine.register_source_index(id, parse_cog(&file).unwrap());
    net.add_source(id, file, "v1");
    let (x, y) = (1.5, 511.5);
    let scenes = vec![scene(9), scene(9)];
    let programs = vec![
        program(),
        Program::compile(&Expr::band_scaled(0, 2., 3.)).unwrap(),
    ];
    engine.submit_point_series_calibrated(
        scenes.clone(),
        x,
        y,
        SeriesLevel::Finest,
        program(),
        programs.clone(),
    );
    let stats = net.drive(&mut engine, |_, _| Ok(())).unwrap();
    assert_eq!(stats.http_block_fetches, 1);
    let samples = stats.series.unwrap();
    assert_eq!(
        samples.iter().map(|s| (s.raw, s.value)).collect::<Vec<_>>(),
        [(8., 8.), (8., 22.)]
    );
    let canonical = samples.iter().map(words).collect::<Vec<_>>();
    assert_eq!(
        engine
            .inspect_stack_programs_3857(&scenes, x, y, SeriesLevel::Render, &programs)
            .iter()
            .map(words)
            .collect::<Vec<_>>(),
        canonical
    );
    // A fetching point series does not overwrite displayed render state.
    assert_eq!(
        engine.inspect_series_3857(x, y, SeriesLevel::Render).len(),
        1
    );
}

#[test]
fn calibrated_first_valid_displays_the_topmost_scene_on_shared_physical_inputs() {
    use rg_core::r32ui;
    use rg_exec::{Camera3857, CompositeOp};
    let file = super::inspect_tests::cog_bytes(3857, [0., 0., 512., 512.], 0, false);
    let camera = Camera3857 {
        bounds: [0., 496., 16., 512.],
        width: 16,
        height: 16,
    };
    let (mut net, mut engine) = (SimNet::new(111, 61, 701), Engine::new(Config::default()));
    let id = SourceId(76);
    engine.register_source_index(id, parse_cog(&file).unwrap());
    net.add_source(id, file, "v1");
    let calibrated = Program::compile(&Expr::band_scaled(0, 2., 3.)).unwrap();
    let expected = r32ui::encode(22.);
    for viewport in [true, false] {
        engine.submit_composite_calibrated(
            vec![scene(76), scene(76)],
            camera,
            program(),
            CompositeOp::FirstValid,
            viewport,
            false,
            None,
            vec![program(), calibrated.clone()],
            vec![],
        );
        let mut pixel = None;
        net.drive(&mut engine, |engine, action| {
            match action {
                Action::NativeStrip {
                    tx: 0,
                    ty: 0,
                    row_start: 0,
                    data,
                    token,
                    ..
                } => {
                    assert!(!viewport);
                    pixel = Some(u32::from_le_bytes(data[4..8].try_into().unwrap()));
                    engine.release(token);
                }
                Action::NativeStrip { token, .. } => engine.release(token),
                Action::Emit {
                    rect, data, token, ..
                } => {
                    assert!(viewport);
                    if rect.y0 == 0 && rect.x0 == 0 {
                        pixel = Some(u32::from_le_bytes(data[4..8].try_into().unwrap()));
                    }
                    engine.release(token);
                }
                Action::PlannedGeometry(_) => (),
                _ => panic!("{action:?}"),
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(pixel, Some(expected));
        let winner = engine.inspect_point_3857(1.5, 511.5).unwrap();
        assert_eq!(
            (winner.value, winner.raw, winner.scene, winner.contributors),
            (22., 8., 1, 2)
        );
    }
}
