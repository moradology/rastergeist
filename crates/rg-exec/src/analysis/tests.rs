use super::*;
use rg_core::SampleType;
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};

const ID: SourceId = SourceId(1);
fn ring(x: f64, y: f64, w: f64, h: f64) -> Vec<[f64; 2]> {
    vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]
}

fn spec(zone: Vec<[f64; 2]>) -> AnalysisSpec {
    AnalysisSpec {
        inputs: vec![InputBinding::auto(ID, 0)],
        program: Program::compile(&Expr::band(0)).unwrap(),
        grid: AnalysisGrid::Source { ifd: 0 },
        operation: AnalysisOp::Zonal(ZonalSpec {
            geometry: ZoneGeometry::Polygon(vec![zone]),
            crs: GeometryCrs::Source,
            weighting: Weighting::Area,
            quantiles: vec![],
        }),
    }
}

fn engine(ifd: rg_format::IfdMeta, epsg: u16, nodata: f64) -> Engine {
    let mut e = Engine::new(Config {
        streaming_band_rows: 1,
        coalesce_max_gap_bytes: 0,
        ..Config::default()
    });
    e.register_source_index(
        ID,
        CogIndexBuilder::from_ifd(ifd)
            .epsg(epsg)
            .nodata(nodata)
            .build(),
    );
    e
}

fn four(nodata: f64) -> (Engine, Vec<u8>, AnalysisSpec) {
    let ifd = IfdMetaBuilder::new(128, 128)
        .tile_size(64, 64)
        .bbox([0., 0., 128., 128.])
        .offsets_and_counts(vec![1, 5001, 10001, 15001], vec![4096; 4])
        .build();
    let mut data = vec![77; 19097];
    for (i, v) in [(4096, 2), (5001 + 63 * 64, 4), (10001 + 63, 8), (15001, 16)] {
        data[i] = v;
    }
    (
        engine(ifd, 3857, nodata),
        data,
        spec(ring(63.5, 63.25, 1.25, 1.25)),
    )
}

fn supply(e: &mut Engine, bytes: &[u8], id: FetchId, offset: u64, len: u64) {
    e.response_begin(
        id,
        &ResponseMeta {
            status: 206,
            content_range_start: Some(offset),
            content_range_end_inclusive: Some(offset + len - 1),
            content_length: Some(len),
            complete_length: Some(bytes.len() as u64),
            validator: None,
        },
    )
    .unwrap();
    e.ingest_bytes(id, &bytes[offset as usize..(offset + len) as usize])
        .unwrap();
    e.fetch_end(id, Ok(()));
}

fn finish(e: &mut Engine, bytes: &[u8]) -> (ZonalResult, QueryStats) {
    for _ in 0..500 {
        let a = e.poll(WorkBudget::UNLIMITED);
        e.assert_arena_accounting();
        assert!(e.unreleased_frags.is_empty());
        match a {
            Action::Fetch {
                id, offset, len, ..
            } => supply(e, bytes, id, offset, len),
            Action::Yield | Action::Cancel { .. } => (),
            Action::Done { mut stats, .. } => {
                assert_eq!(stats.units_emitted, 0);
                #[allow(irrefutable_let_patterns)]
                let AnalysisResult::Zonal(result) = *stats.analysis.take().unwrap() else {
                    panic!("expected zonal analysis")
                };
                return (result, stats);
            }
            a => panic!("unexpected analysis action {a:?}"),
        }
    }
    panic!("stalled")
}

#[test]
fn zonal_crosses_four_tiles() {
    for nd in [99., 16.] {
        let (mut e, data, s) = four(nd);
        e.submit_analysis(s);
        let (z, _) = finish(&mut e, &data);
        assert_eq!(z.min, Some(2.));
        if nd == 16. {
            assert_eq!(
                (z.max, z.sum, z.count, z.valid_pixels, z.masked_pixels),
                (Some(8.), 5., 1., 3., 1.)
            );
            assert!((z.std.unwrap() - 6_f64.sqrt()).abs() < 1e-12);
        } else {
            assert_eq!(
                (z.max, z.sum, z.count, z.valid_pixels, z.area_m2),
                (Some(16.), 14., 1.5625, 4., Some(1.5625))
            );
            assert!((z.mean.unwrap() - 8.96).abs() < 1e-12);
        }
    }
}

#[test]
fn zonal_shuffled_arrival() {
    for order in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]] {
        let (mut e, data, s) = four(99.);
        e.cfg.retain_warm = false;
        e.submit_analysis(s);
        let mut fetches = Vec::new();
        for _ in 0..4 {
            let Action::Fetch {
                id, offset, len, ..
            } = e.poll(WorkBudget::UNLIMITED)
            else {
                panic!("expected independent fetch")
            };
            fetches.push((id, offset, len));
        }
        for idx in order {
            let (id, off, len) = fetches[idx];
            supply(&mut e, &data, id, off, len);
        }
        assert_eq!(finish(&mut e, &data).0.sum, 14.);
        assert!(e.blocks.is_empty());
    }
}

#[test]
fn zonal_disjoint() {
    let (mut e, _, _) = four(99.);
    e.submit_analysis(spec(ring(200., 200., 2., 2.)));
    let (z, stats) = finish(&mut e, &[]);
    assert_eq!(
        (z.mean, z.sum, z.count, stats.total_planned_block_bytes),
        (None, 0., 0., 0)
    );
}

#[test]
fn zonal_hole_and_multipolygon() {
    let (mut e, data, mut s) = four(99.);
    #[allow(irrefutable_let_patterns)]
    let AnalysisOp::Zonal(op) = &mut s.operation else {
        panic!("expected zonal analysis")
    };
    op.geometry = ZoneGeometry::MultiPolygon(vec![
        vec![ring(10., 10., 5., 5.), ring(11., 11., 2., 2.)],
        vec![ring(64., 63., 1., 1.)],
    ]);
    e.submit_analysis(s);
    let z = finish(&mut e, &data).0;
    assert_eq!((z.sum, z.count), (21. * 77. + 16., 22.));
}

fn pair() -> IfdMetaBuilder {
    IfdMetaBuilder::new(2, 1)
        .tile_size(2, 1)
        .bbox([0., 0., 2., 1.])
}

#[test]
fn zonal_expression() {
    let mut e = engine(
        pair().bands(2).offsets_and_counts(vec![1], vec![4]).build(),
        3857,
        99.,
    );
    let mut s = spec(ring(0., 0., 2., 1.));
    s.inputs.push(InputBinding::auto(ID, 1));
    s.program = Program::compile(&Expr::norm_diff(Expr::band(1), Expr::band(0))).unwrap();
    e.submit_analysis(s);
    let z = finish(&mut e, &[0, 1, 3, 7, 1]).0;
    assert_eq!(
        (z.min, z.max, z.mean),
        (Some(-0.75), Some(0.5), Some(-0.125))
    );
}

#[test]
fn zonal_mask_alpha_nodata() {
    for tag in [1, 2] {
        let mut e = engine(
            pair()
                .bands(2)
                .extra_samples(vec![tag])
                .offsets_and_counts(vec![1], vec![4])
                .build(),
            3857,
            99.,
        );
        e.submit_analysis(spec(ring(0., 0., 2., 1.)));
        let z = finish(&mut e, &[0, 10, 255, 90, 0]).0;
        assert_eq!((z.sum, z.masked_pixels), (10., 1.));
    }
    let mut e = engine(
        pair()
            .sample_type(SampleType::Float32)
            .offsets_and_counts(vec![1], vec![8])
            .build(),
        3857,
        99.,
    );
    e.submit_analysis(spec(ring(0., 0., 2., 1.)));
    let z = finish(
        &mut e,
        &[&[0][..], &10f32.to_le_bytes(), &f32::NAN.to_le_bytes()].concat(),
    )
    .0;
    assert_eq!((z.sum, z.masked_pixels), (10., 1.));
}

#[test]
fn zonal_alpha_covers_every_band_of_a_grayscale_stack() {
    for band in 0..3 {
        let mut e = engine(
            pair()
                .bands(4)
                .extra_samples(vec![0, 0, 2])
                .offsets_and_counts(vec![1], vec![8])
                .build(),
            3857,
            99.,
        );
        let mut s = spec(ring(0., 0., 2., 1.));
        s.inputs = vec![InputBinding::auto(ID, band)];
        e.submit_analysis(s);
        let z = finish(&mut e, &[0, 10, 20, 30, 255, 0, 0, 0, 0]).0;
        assert_eq!(
            (z.mean, z.valid_pixels, z.masked_pixels),
            (Some(f64::from(band + 1) * 10.), 1., 1.)
        );
    }
}

#[test]
fn zonal_geographic_high_latitude() {
    let bounds = [0., 70., 16., 86.];
    let ifd = IfdMetaBuilder::new(32, 32)
        .tile_size(32, 32)
        .bbox(bounds)
        .offsets_and_counts(vec![1], vec![1024])
        .build();
    let mut e = engine(ifd, 4326, 99.);
    let s = spec(vec![
        [8., 71.15],
        [14.35, 78.],
        [8., 85.35],
        [1.65, 78.],
        [8., 71.15],
    ]);
    #[allow(irrefutable_let_patterns)]
    let AnalysisOp::Zonal(op) = &s.operation else {
        panic!("expected zonal analysis")
    };
    let grid = Grid::from_bbox(bounds, 32, 32, GridKind::Geographic).unwrap();
    let mask = PolygonMask::from_geometry(&op.geometry)
        .unwrap()
        .project(&grid);
    let mut reference = StripZonalPort::new(mask, 32, 32);
    let mut data = vec![0];
    data.extend((0..1024).map(|i| (i / 32) as u8));
    reference
        .push_strip(
            grid.window(),
            &data[1..].iter().map(|&x| x as f32).collect::<Vec<_>>(),
            None,
        )
        .unwrap();
    let expected = reference.finish();
    e.submit_analysis(s);
    let z = finish(&mut e, &data).0;
    assert!((z.area_m2.unwrap() / expected.area_m2.unwrap() - 1.).abs() < 1e-12);
    assert!((z.mean.unwrap() / expected.mean.unwrap() - 1.).abs() < 1e-12);
}

#[test]
fn zonal_cancel_releases() {
    let (mut e, _, s) = four(99.);
    let before = e.arena.used();
    e.submit_analysis(s);
    assert!(matches!(
        e.poll(WorkBudget::UNLIMITED),
        Action::Fetch { .. }
    ));
    assert!(e.query.as_ref().unwrap().analysis_bytes > 0);
    e.cancel_active();
    e.assert_arena_accounting();
    assert_eq!(e.arena.used(), before);
}

#[test]
fn zonal_replay() {
    let (mut e, data, s) = four(99.);
    e.set_prefetch(PrefetchPolicy {
        enabled: true,
        ..Default::default()
    });
    let id = e.submit_analysis(s);
    assert!(matches!(
        e.poll(WorkBudget::UNLIMITED),
        Action::Fetch { .. }
    ));
    let run = e.query.as_mut().unwrap().phase.run_mut().unwrap();
    let Analytics::Analysis(port) = &mut run.analytics else {
        panic!()
    };
    let rect = run.plan.units[0].output_rect;
    port.push(rect, &vec![100.; rect.area() as usize]).unwrap();
    assert!(
        e.replay_active_query(ReplayCause::SpeculativeStreamFailed {
            source: ID,
            key: None
        })
        .unwrap()
    );
    assert_eq!(e.query.as_ref().unwrap().id, id);
    assert_eq!(finish(&mut e, &data).0.sum, 14.);
}

#[test]
fn zonal_preserves_inspection() {
    let (mut e, data, s) = four(99.);
    e.submit(QuerySpec {
        inputs: vec![InputBinding::fixed(ID, 0, 0)],
        program: Program::compile(&Expr::band_scaled(0, 2., 0.)).unwrap(),
        window: Rect::new(63, 63, 64, 64),
        reproj: None,
        resample: ResampleMode::Nearest,
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    });
    loop {
        match e.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id, offset, len, ..
            } => supply(&mut e, &data, id, offset, len),
            Action::Emit { token, .. } => e.release(token),
            Action::Done { .. } => break,
            a => panic!("{a:?}"),
        }
    }
    assert_eq!(e.inspect_point_3857(63.5, 64.5).unwrap().value, 4.);
    e.submit_analysis(s);
    finish(&mut e, &data);
    assert_eq!(e.inspect_point_3857(63.5, 64.5).unwrap().value, 4.);
}

fn masked_pair() -> rg_format::IfdMeta {
    use rg_format::{Compression, MaskBlockLayout, MaskIfdMeta, Predictor};
    let mut ifd = pair().offsets_and_counts(vec![1], vec![2]).build();
    ifd.mask_ifd = Some(Box::new(MaskIfdMeta {
        width: 2,
        height: 1,
        tile_width: 2,
        tile_height: 1,
        tiles_across: 1,
        tiles_down: 1,
        bits_per_sample: 1,
        compression: Compression::None,
        predictor: Predictor::None,
        is_stripped: false,
        layout: MaskBlockLayout {
            tile_width: 2,
            tile_height: 1,
            predictor: Predictor::None,
            compression: Compression::None,
            bits_per_sample: 1,
        },
        tile_offsets: Box::new([3]),
        tile_byte_counts: Box::new([1]),
    }));
    ifd
}

#[test]
fn zonal_internal_mask() {
    let mut e = engine(masked_pair(), 3857, 99.);
    e.submit_analysis(spec(ring(0., 0., 2., 1.)));
    let z = finish(&mut e, &[0, 10, 90, 128]).0;
    assert_eq!((z.sum, z.masked_pixels, z.valid_percent), (10., 1., 50.));
}

#[test]
fn zonal_interval_fills() {
    use rg_format::stats::{BlockStatsTable, Level, Record, StatsBuilder};
    let mut e = engine(
        pair()
            .tile_size(1, 1)
            .offsets_and_counts(vec![1, 2], vec![1, 1])
            .build(),
        3857,
        99.,
    );
    let validator = "\"test\"";
    e.sources.observe_response(
        ID,
        &ResponseMeta {
            status: 206,
            content_range_start: Some(0),
            content_range_end_inclusive: Some(0),
            content_length: Some(1),
            complete_length: Some(3),
            validator: Some(validator.into()),
        },
    );
    let bytes = StatsBuilder {
        validator,
        object_size: 3,
        nodata: Some(99.),
        lossy: false,
        planes_per_block: 1,
        sample_type: SampleType::Uint8,
        sketch_bits: 0,
        levels: &[Level {
            width: 2,
            height: 1,
            blocks_across: 2,
            blocks_down: 1,
            first_record: 0,
            n_records: 2,
        }],
        records: &[0, 1].map(|n| Record {
            min: if n == 0 { 10. } else { f64::INFINITY },
            max: if n == 0 { 10. } else { f64::NEG_INFINITY },
            valid_count: 1 - n,
            total_count: 1,
            sentinel_count: n,
            has_valid_nan: false,
            sketch: None,
        }),
    }
    .encode()
    .unwrap();
    assert!(e.attach_stats(ID, BlockStatsTable::parse(bytes).unwrap()));
    e.submit_analysis(spec(ring(0.5, 0., 1.5, 1.)));
    let (z, stats) = finish(&mut e, &[]);
    let report = stats.min_sim.unwrap().pruned;
    assert_eq!((report.units_const, report.units_nodata), (1, 1));
    assert_eq!((z.sum, z.masked_pixels, z.valid_percent), (5., 1., 50.));
}

#[test]
fn zonal_alpha_matches_inspection_rounding() {
    let mut e = engine(
        pair()
            .sample_type(SampleType::Uint16)
            .bands(2)
            .extra_samples(vec![2])
            .offsets_and_counts(vec![1], vec![8])
            .build(),
        3857,
        99.,
    );
    // 1/65535 opacity rounds to zero in the displayed alpha byte.
    let mut data = vec![0];
    data.extend([10u16, 65535, 20, 1].into_iter().flat_map(u16::to_le_bytes));
    e.submit_analysis(spec(ring(0., 0., 2., 1.)));
    let z = finish(&mut e, &data).0;
    assert_eq!((z.sum, z.masked_pixels), (10., 1.));
}

#[cfg(feature = "contours")]
#[test]
fn vector_reverse_arrivals_mask_and_warm_repeat() {
    use rg_kernel::contour::Features;
    let (mut e, mut data, mut s) = four(255.);
    let mut pixels = Vec::new();
    for y in 0..128 {
        for x in 0..128 {
            let tile = y / 64 * 2 + x / 64;
            let sample = if x == 64 && y == 64 { 255 } else { x as u8 };
            data[1 + 5000 * tile + (y % 64) * 64 + x % 64] = sample;
            pixels.push(if sample == 255 {
                f32::NAN
            } else {
                sample as f32
            });
        }
    }
    let bounds = [0., 0., 128., 128.];
    let reference = rg_kernel::ScalarGrid::from_bbox(
        bounds,
        128,
        128,
        &pixels,
        rg_kernel::GridLayout::PixelCenters,
        None,
    )
    .unwrap()
    .isobands(&[32., 96.])
    .unwrap();
    s.grid = AnalysisGrid::WebMercator(VectorGrid {
        bounds,
        width: 128,
        height: 128,
        resample: ResampleMode::Nearest,
    });
    s.operation = AnalysisOp::Vector(VectorSpec {
        operation: VectorOp::Isobands(vec![32., 96.]),
        output: VectorOutput::Geometry,
    });
    for warm in [false, true] {
        e.submit_analysis(s.clone());
        let mut pending = Vec::new();
        let mut gets = 0;
        for _ in 0..500 {
            let a = e.poll(WorkBudget(512));
            e.assert_arena_accounting();
            assert!(e.unreleased_frags.is_empty());
            match a {
                Action::Fetch {
                    id, offset, len, ..
                } => {
                    pending.push((id, offset, len));
                    gets += 1;
                }
                Action::Idle => {
                    // Both columns are in flight. No lower band may pass them.
                    assert_eq!(pending.len(), 2);
                    while let Some((id, off, len)) = pending.pop() {
                        supply(&mut e, &data, id, off, len);
                    }
                }
                Action::Yield => (),
                Action::Done { stats, .. } => {
                    assert_eq!(stats.units_emitted, 0);
                    let AnalysisResult::Vector(VectorResult::Geometry(Features::Isobands(bands))) =
                        *stats.analysis.unwrap()
                    else {
                        panic!()
                    };
                    assert_eq!(bands, reference);
                    assert_eq!(gets, if warm { 0 } else { 4 });
                    if warm {
                        return;
                    }
                    break;
                }
                other => panic!("{other:?}"),
            }
        }
    }
    panic!("vector query did not complete")
}

#[cfg(feature = "contours")]
#[test]
fn vector_internal_mask_and_transparent_alpha() {
    use rg_kernel::contour::Features;
    let alpha = |tag| {
        pair()
            .bands(2)
            .extra_samples(vec![tag])
            .offsets_and_counts(vec![1], vec![4])
            .build()
    };
    for (ifd, data) in [
        (masked_pair(), vec![0, 10, 90, 128]),
        (alpha(1), vec![0, 10, 255, 90, 0]),
        (alpha(2), vec![0, 10, 255, 90, 0]),
    ] {
        let mut e = engine(ifd, 3857, 99.);
        let mut s = spec(ring(0., 0., 2., 1.));
        s.grid = AnalysisGrid::WebMercator(VectorGrid {
            bounds: [0., 0., 2., 1.],
            width: 2,
            height: 1,
            resample: ResampleMode::Nearest,
        });
        s.operation = AnalysisOp::Vector(VectorSpec {
            operation: VectorOp::Polygonize,
            output: VectorOutput::Geometry,
        });
        e.submit_analysis(s);
        loop {
            match e.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id, offset, len, ..
                } => supply(&mut e, &data, id, offset, len),
                Action::Yield => (),
                Action::Done { stats, .. } => {
                    let AnalysisResult::Vector(VectorResult::Geometry(Features::Classes(v))) =
                        *stats.analysis.unwrap()
                    else {
                        panic!()
                    };
                    assert_eq!(v.len(), 1);
                    assert_eq!(v[0].class, 10);
                    assert!(v[0].polygons[0].exterior.iter().all(|p| p[0] <= 1.));
                    break;
                }
                other => panic!("{other:?}"),
            }
        }
    }
}
