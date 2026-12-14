//! Point-series drill applies the per-scene render's internal masks and source alpha:
//! a pixel render shows transparent is never a valid drill value, fetched or warm.
use super::*;
use cogzilla_raster::SampleType;
use cogzilla_tiff::{
    Compression, IfdMeta, MaskBlockLayout, MaskIfdMeta, Predictor,
    fixture::{CogIndexBuilder, IfdMetaBuilder},
};

/// One source: its first IFD, file bytes and optional nodata.
struct Src {
    ifd: IfdMeta,
    bytes: Vec<u8>,
    nodata: Option<f64>,
}

fn engine(sources: &[Src]) -> Engine {
    let mut engine = Engine::new(Config::default());
    for (i, s) in sources.iter().enumerate() {
        let mut index = CogIndexBuilder::from_ifd(s.ifd.clone()).epsg(3857);
        if let Some(nd) = s.nodata {
            index = index.nodata(nd);
        }
        engine.register_source_index(SourceId(i as u32), index.build());
    }
    engine
}

/// Drive the engine to completion, serving fetches from `sources` and handing every
/// other action to `on`.
fn drive(engine: &mut Engine, sources: &[Src], mut on: impl FnMut(&mut Engine, Action)) {
    for _ in 0..200 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                let bytes = &sources[source.0 as usize].bytes;
                engine
                    .response_begin(
                        id,
                        &ResponseMeta {
                            status: 206,
                            content_range_start: Some(offset),
                            content_range_end_inclusive: Some(offset + len - 1),
                            content_length: Some(len),
                            complete_length: None,
                            validator: None,
                        },
                    )
                    .unwrap();
                engine
                    .ingest_bytes(id, &bytes[offset as usize..(offset + len) as usize])
                    .unwrap();
                engine.fetch_end(id, Ok(()));
            }
            Action::Done { .. } => {
                engine.assert_arena_accounting();
                return;
            }
            Action::Yield => (),
            a => on(engine, a),
        }
    }
    panic!("query stalled")
}

/// Rendered texels of the two-pixel window: `F32` for scalar, `RGBA8` for RGB.
fn render(sources: &[Src], bands: &[(u32, u16)], expr: &Expr, rgb: bool) -> Vec<[u8; 4]> {
    let mut engine = engine(sources);
    let inputs = bands
        .iter()
        .map(|&(s, b)| InputBinding::fixed(SourceId(s), 0, b))
        .collect();
    let window = Rect::new(0, 0, 2, 1);
    let program = |e: &Expr| Program::compile(e).unwrap();
    if rgb {
        engine.submit_rgb(
            inputs,
            window,
            None,
            ResampleMode::Nearest,
            [
                program(&Expr::band(0)),
                program(&Expr::band(1)),
                program(&Expr::band(2)),
            ],
            RgbStretch::uniform(0., 65535., 1.),
        );
    } else {
        engine.submit(QuerySpec {
            inputs,
            window,
            reproj: None,
            resample: ResampleMode::Nearest,
            program: program(expr),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        });
    }
    let mut pixels = Vec::new();
    drive(&mut engine, sources, |e, a| match a {
        Action::Emit { token, data, .. } => {
            pixels.extend_from_slice(data.as_chunks::<4>().0);
            e.release(token);
        }
        a => panic!("unexpected action {a:?}"),
    });
    pixels
}

/// Fetched and then warm point-series samples of pixel `px`, which must agree bit for bit.
fn drill(sources: &[Src], bands: &[(u32, u16)], expr: &Expr, px: u32) -> SeriesSample {
    let mut engine = engine(sources);
    let scenes = vec![MosaicScene {
        inputs: bands
            .iter()
            .map(|&(s, b)| InputBinding::fixed(SourceId(s), 0, b))
            .collect(),
        bounds: None,
    }];
    let program = Program::compile(expr).unwrap();
    let (x, y) = (f64::from(px) + 0.5, 0.5);
    let cold = engine.inspect_stack_3857(&scenes, x, y, SeriesLevel::Render, &program);
    assert!(
        cold[0].status == SeriesStatus::NotResident || cold[0].status == SeriesStatus::Sparse,
        "{cold:?}"
    );
    engine.submit_point_series(scenes.clone(), x, y, SeriesLevel::Render, program.clone());
    let mut fetched = None;
    drive(&mut engine, sources, |_, a| match a {
        Action::SeriesSample { sample, .. } => assert!(fetched.replace(sample).is_none()),
        a => panic!("unexpected action {a:?}"),
    });
    let fetched = fetched.expect("one sample per scene");
    let warm = engine.inspect_stack_3857(&scenes, x, y, SeriesLevel::Render, &program)[0];
    assert_eq!(
        fetched.to_array().map(f64::to_bits),
        warm.to_array().map(f64::to_bits),
        "fetched {fetched:?} != warm {warm:?}"
    );
    fetched
}

fn tile() -> IfdMetaBuilder {
    IfdMetaBuilder::new(2, 1)
        .tile_size(2, 1)
        .bbox([0., 0., 2., 1.])
}

/// Two `u8` samples at byte 1 and an internal mask tile right after them.
fn masked(values: [u8; 2], mask: &[u8], bits_per_sample: u16) -> Src {
    let mut ifd = tile().offsets_and_counts(vec![1], vec![2]).build();
    ifd.mask_ifd = Some(Box::new(MaskIfdMeta {
        width: 2,
        height: 1,
        tile_width: 2,
        tile_height: 1,
        tiles_across: 1,
        tiles_down: 1,
        bits_per_sample,
        compression: Compression::None,
        predictor: Predictor::None,
        is_stripped: false,
        layout: MaskBlockLayout {
            tile_width: 2,
            tile_height: 1,
            predictor: Predictor::None,
            compression: Compression::None,
            bits_per_sample,
        },
        tile_offsets: Box::new([if mask.is_empty() { 0 } else { 3 }]),
        tile_byte_counts: Box::new([mask.len() as u32]),
    }));
    let mut bytes = vec![0, values[0], values[1]];
    bytes.extend_from_slice(mask);
    Src {
        ifd,
        bytes,
        nodata: None,
    }
}

/// Chunky `u16` RGBA with ExtraSamples `tag` (1 associated, 2 straight).
fn rgba(tag: u16, px: [[u16; 4]; 2]) -> Src {
    let ifd = tile()
        .sample_type(SampleType::Uint16)
        .bands(4)
        .extra_samples(vec![tag])
        .offsets_and_counts(vec![1], vec![16])
        .build();
    let mut bytes = vec![0];
    bytes.extend(px.iter().flatten().flat_map(|v| v.to_le_bytes()));
    Src {
        ifd,
        bytes,
        nodata: None,
    }
}

fn plain(values: [u8; 2]) -> Src {
    Src {
        ifd: tile().offsets_and_counts(vec![1], vec![2]).build(),
        bytes: vec![0, values[0], values[1]],
        nodata: None,
    }
}

fn f32s(pixels: &[[u8; 4]]) -> Vec<f32> {
    pixels.iter().map(|&p| f32::from_le_bytes(p)).collect()
}

/// Drill validity and value equal the rendered `F32` texel of every pixel.
fn assert_scalar_parity(sources: &[Src], bands: &[(u32, u16)], expr: &Expr) -> [SeriesSample; 2] {
    let rendered = f32s(&render(sources, bands, expr, false));
    [0, 1].map(|px| {
        let s = drill(sources, bands, expr, px);
        let texel = rendered[px as usize];
        assert_eq!(s.valid, !texel.is_nan(), "px {px}: {s:?} vs render {texel}");
        if s.valid {
            assert_eq!(s.value, f64::from(texel));
            assert_eq!(s.status, SeriesStatus::Ok);
        } else {
            assert!(s.value.is_nan());
        }
        s
    })
}

fn b0() -> Expr {
    Expr::band(0)
}

#[test]
fn bit_mask_zero_is_invalid_and_one_is_valid() {
    // MSB-first: pixel 0 masked in, pixel 1 masked out. No nodata is declared,
    // so before companions the masked 0 read back as a valid drill value.
    for (mask, valid) in [
        (0b1000_0000, [true, false]),
        (0, [false, false]),
        (0xff, [true, true]),
    ] {
        let src = [masked([0, 0], &[mask], 1)];
        let samples = assert_scalar_parity(&src, &[(0, 0)], &b0());
        assert_eq!(samples.map(|s| s.valid), valid, "mask {mask:#010b}");
        for s in samples {
            assert_eq!(s.raw, 0., "raw keeps the stored sample");
            if !s.valid {
                assert_eq!(s.status, SeriesStatus::Nodata);
            } else {
                assert_eq!(s.value, 0.);
            }
        }
    }
}

#[test]
fn byte_mask_and_sparse_mask_tile() {
    let src = [masked([10, 90], &[1, 0], 8)];
    let [a, b] = assert_scalar_parity(&src, &[(0, 0)], &b0());
    assert!(a.valid && a.value == 10.);
    assert!(!b.valid && b.raw == 90.);
    // A sparse mask tile hides the whole tile without fetching the values.
    let sparse = [Src {
        bytes: Vec::new(),
        ..masked([10, 90], &[], 8)
    }];
    for s in assert_scalar_parity(&sparse, &[(0, 0)], &b0()) {
        assert_eq!(s.status, SeriesStatus::Sparse);
        assert!(s.raw.is_nan());
    }
}

#[test]
fn mask_and_nodata_both_invalidate() {
    let mut src = masked([10, 99], &[0b1000_0000], 1);
    src.nodata = Some(10.);
    let samples = assert_scalar_parity(&[src], &[(0, 0)], &b0());
    assert_eq!(samples.map(|s| s.valid), [false, false]);
    assert_eq!(samples.map(|s| s.status), [SeriesStatus::Nodata; 2]);
}

#[test]
fn straight_alpha_zero_is_invalid_and_nonzero_is_valid() {
    let rendered = |src: &[Src]| render(src, &[(0, 0), (0, 1), (0, 2)], &b0(), true);
    for alpha in [65535u16, 32768, 200] {
        let src = [rgba(2, [[65535, 0, 0, alpha], [40000, 0, 0, 0]])];
        let texels = rendered(&src);
        assert_eq!(texels[1], [0; 4], "alpha 0 renders transparent");
        assert_ne!(texels[0][3], 0);
        for band in 0..3 {
            let [a, b] = [0, 1].map(|px| drill(&src, &[(0, band)], &b0(), px));
            assert!(a.valid, "alpha {alpha}: {a:?}");
            assert_eq!(
                a.value,
                [65535., 0., 0.][band as usize],
                "straight alpha keeps the color"
            );
            assert!(!b.valid && b.value.is_nan(), "{b:?}");
            assert_eq!(b.status, SeriesStatus::Nodata);
            assert_eq!(b.raw, [40000., 0., 0.][band as usize]);
        }
    }
    // The extra sample itself is data: an explicit alpha read stays raw and valid.
    let src = [rgba(2, [[1, 2, 3, 65535], [4, 5, 6, 0]])];
    let s = drill(&src, &[(0, 3)], &b0(), 1);
    assert!(s.valid && s.value == 0.);
}

#[test]
fn opacity_that_renders_fully_transparent_is_invalid() {
    // 1/65535 opacity rounds the displayed texel's alpha to zero.
    let src = [rgba(2, [[65535, 0, 0, 1], [65535, 0, 0, 129]])];
    let texels = render(&src, &[(0, 0), (0, 1), (0, 2)], &b0(), true);
    assert_eq!(texels[0], [0; 4]);
    assert_eq!(texels[1][3], 1);
    let [a, b] = [0, 1].map(|px| drill(&src, &[(0, 0)], &b0(), px));
    assert!(!a.valid, "{a:?}");
    assert!(b.valid && b.value == 65535., "{b:?}");
}

#[test]
fn associated_alpha_is_unpremultiplied_like_render() {
    let src = [rgba(1, [[32768, 16384, 8192, 32768], [65535, 0, 0, 0]])];
    assert_eq!(
        render(&src, &[(0, 0), (0, 1), (0, 2)], &b0(), true),
        [[255, 128, 64, 128], [0; 4]]
    );
    let a = 32768. / 65535.;
    for (band, stored) in [(0u16, 32768.), (1, 16384.), (2, 8192.)] {
        let [s, t] = [0, 1].map(|px| drill(&src, &[(0, band)], &b0(), px));
        assert!(s.valid);
        assert_eq!(s.raw, stored, "raw is the stored premultiplied sample");
        assert_eq!(s.value as f32, stored as f32 / a as f32);
        assert!(!t.valid);
    }
}

#[test]
fn multi_input_expression_with_one_masked_input() {
    let srcs = [masked([10, 20], &[0b0100_0000], 1), plain([1, 2])];
    let sum = Expr::add(Expr::band(0), Expr::band(1));
    let [a, b] = assert_scalar_parity(&srcs, &[(0, 0), (1, 0)], &sum);
    assert!(!a.valid, "masked first input invalidates the sum: {a:?}");
    assert!(b.valid && b.value == 22.);
    // The mask belongs to the input it gates, also when it is not the primary.
    let [a, b] = assert_scalar_parity(&srcs, &[(1, 0), (0, 0)], &sum);
    assert!(!a.valid && a.raw == 1.);
    assert!(b.valid && b.value == 22.);
}

#[test]
fn multi_input_expression_with_one_transparent_input() {
    let srcs = [plain([3, 4]), rgba(2, [[100, 0, 0, 65535], [200, 0, 0, 0]])];
    let sum = Expr::add(Expr::band(0), Expr::band(1));
    let [a, b] = [0, 1].map(|px| drill(&srcs, &[(0, 0), (1, 0)], &sum, px));
    assert!(a.valid && a.value == 103., "{a:?}");
    assert!(!b.valid, "a transparent input hides the output: {b:?}");
    assert_eq!(b.raw, 4.);
    // Shared opacity is the minimum over inputs, as in render.
    let srcs = [
        rgba(2, [[100, 0, 0, 65535], [100, 0, 0, 65535]]),
        rgba(2, [[5, 0, 0, 65535], [5, 0, 0, 0]]),
    ];
    let [a, b] = [0, 1].map(|px| drill(&srcs, &[(0, 0), (1, 0)], &sum, px));
    assert!(a.valid && a.value == 105.);
    assert!(!b.valid);
}

#[test]
fn stack_reports_masked_and_transparent_scenes_independently() {
    let srcs = [
        masked([7, 8], &[0b0100_0000], 1),
        rgba(2, [[9, 0, 0, 65535], [11, 0, 0, 0]]),
        plain([5, 6]),
    ];
    let mut engine = engine(&srcs);
    let scenes: Vec<_> = (0..3)
        .map(|s| MosaicScene {
            inputs: vec![InputBinding::fixed(SourceId(s), 0, 0)],
            bounds: None,
        })
        .collect();
    let program = Program::compile(&b0()).unwrap();
    for (px, expect) in [
        (0, [None, Some(9.), Some(5.)]),
        (1, [Some(8.), None, Some(6.)]),
    ] {
        let (x, y) = (f64::from(px) + 0.5, 0.5);
        engine.submit_point_series(scenes.clone(), x, y, SeriesLevel::Render, program.clone());
        let mut samples = vec![None; 3];
        drive(&mut engine, &srcs, |_, a| match a {
            Action::SeriesSample { sample, .. } => samples[sample.scene.0 as usize] = Some(sample),
            a => panic!("unexpected action {a:?}"),
        });
        let warm = engine.inspect_stack_3857(&scenes, x, y, SeriesLevel::Render, &program);
        for (i, s) in samples.into_iter().enumerate() {
            let s = s.unwrap();
            assert_eq!(s.valid.then_some(s.value), expect[i], "px {px} scene {i}");
            assert_eq!(
                s.to_array().map(f64::to_bits),
                warm[i].to_array().map(f64::to_bits)
            );
        }
    }
}
