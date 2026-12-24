//! Source alpha in scalar output: a pixel that inspection reports as transparent is
//! never drawn, counted, used as a neighbor, or placed over a lower mosaic scene.
use super::*;
use rg_core::{Affine2D, SampleType};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};

/// Wider than one evaluation chunk.
const W: u32 = 300;
const H: u32 = 2;
const AREA: f64 = (W * H) as f64;

fn value(x: usize) -> f32 {
    10. + x as f32
}

/// 1/65535 rounds to a zero alpha byte. Half opacity is a valid scalar sample.
fn shown(x: usize) -> bool {
    x % 4 >= 2
}

/// Chunky `u16` file of `value(x) + step * band` bands and one straight alpha band.
/// `opaque` files have no transparent pixel.
fn file(bands: u16, opaque: bool) -> (rg_format::CogIndex, Vec<u8>) {
    file_with(bands, opaque, None, |ifd, _| ifd)
}

/// [`file`] after `edit(ifd, data length)`.
fn file_with(
    bands: u16,
    opaque: bool,
    nodata: Option<f64>,
    edit: impl Fn(IfdMetaBuilder, u32) -> IfdMetaBuilder,
) -> (rg_format::CogIndex, Vec<u8>) {
    let mut bytes = vec![0; 16];
    for i in 0..(W * H) as usize {
        let x = i % W as usize;
        for b in 0..bands {
            bytes.extend((value(x) as u16 + 1000 * b).to_le_bytes());
        }
        let alpha = if opaque { 65535 } else { [0, 1, 32768, 65535][x % 4] };
        bytes.extend(u16::to_le_bytes(alpha));
    }
    let ifd = IfdMetaBuilder::new(W, H)
        .tile_size(W, H)
        .bbox([0., 0., f64::from(W), f64::from(H)])
        .sample_type(SampleType::Uint16)
        .bands(bands + 1)
        .extra_samples([vec![0; usize::from(bands) - 1], vec![2]].concat())
        .offsets_and_counts(vec![16], vec![bytes.len() as u32 - 16]);
    let ifd = edit(ifd, bytes.len() as u32 - 16).build();
    let index = CogIndexBuilder::from_ifd(ifd).epsg(3857);
    (nodata.map_or(index.clone(), |nd| index.nodata(nd)).build(), bytes)
}

/// `files[i]` is source `i`.
struct World {
    engine: Engine,
    files: Vec<Vec<u8>>,
}

type Strips = BTreeMap<(u32, u32), Vec<[u8; 4]>>;

impl World {
    fn new(files: Vec<(rg_format::CogIndex, Vec<u8>)>) -> Self {
        let mut engine = Engine::new(Config::default());
        let mut bytes = Vec::new();
        for (i, (index, file)) in files.into_iter().enumerate() {
            engine.register_source_index(SourceId(i as u32), index);
            bytes.push(file);
        }
        Self {
            engine,
            files: bytes,
        }
    }

    /// Pixels of every emitted strip by `(tile, first row)`. Windows are tile zero.
    fn finish(&mut self) -> (Strips, QueryStats) {
        let mut strips = Strips::new();
        for _ in 0..500 {
            match self.engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => {
                    let meta = ResponseMeta {
                        status: 206,
                        content_range_start: Some(offset),
                        content_range_end_inclusive: Some(offset + len - 1),
                        content_length: Some(len),
                        complete_length: None,
                        validator: None,
                    };
                    self.engine.response_begin(id, &meta).unwrap();
                    let body = &self.files[source.0 as usize][offset as usize..][..len as usize];
                    self.engine.ingest_bytes(id, body).unwrap();
                    self.engine.fetch_end(id, Ok(()));
                }
                Action::Emit {
                    rect, data, token, ..
                } => {
                    strips.insert((0, rect.y0), data.as_chunks::<4>().0.to_vec());
                    self.engine.release(token);
                }
                Action::NativeStrip {
                    tile_id,
                    row_start,
                    mut data,
                    token,
                    ..
                } => {
                    let pixels = data.bytes_mut().as_chunks::<4>().0.to_vec();
                    strips.insert((tile_id, row_start), pixels);
                    self.engine.release(token);
                }
                Action::Done { stats, .. } => {
                    self.engine.assert_arena_accounting();
                    return (strips, stats);
                }
                a @ Action::Failed { .. } => panic!("{a:?}"),
                _ => (),
            }
        }
        panic!("query stalled")
    }
}

fn band(source: u32, band: u16) -> InputBinding {
    InputBinding::fixed(SourceId(source), 0, band)
}

fn compile(e: &Expr) -> Program {
    Program::compile(e).unwrap()
}

fn camera() -> Camera3857 {
    Camera3857 {
        bounds: [0., 0., f64::from(W), f64::from(H)],
        width: W,
        height: H,
    }
}

fn f32s(pixels: &[[u8; 4]]) -> Vec<Option<f32>> {
    let some = |p: &[u8; 4]| Some(f32::from_le_bytes(*p)).filter(|v| !v.is_nan());
    pixels.iter().map(some).collect()
}

fn words(pixels: &[[u8; 4]]) -> Vec<Option<f32>> {
    pixels
        .iter()
        .map(|p| rg_core::r32ui::decode(u32::from_le_bytes(*p)))
        .collect()
}

/// The last two expressions turn an invalid input into a valid value.
fn expressions() -> [(Expr, fn(usize) -> f32); 3] {
    [
        (Expr::band(0), value),
        (Expr::coalesce(Expr::band(0), Expr::constant(-1.)), value),
        (Expr::is_valid(Expr::band(0)), |_| 1.),
    ]
}

fn expected(value: fn(usize) -> f32) -> Vec<Option<f32>> {
    (0..(W * H) as usize)
        .map(|i| i % W as usize)
        .map(|x| shown(x).then(|| value(x)))
        .collect()
}

/// The image as a plain window, or through the warp at one source pixel per output pixel.
fn window(
    inputs: Vec<InputBinding>,
    program: Program,
    format: PixelFormat,
    warped: bool,
) -> QuerySpec {
    QuerySpec {
        inputs,
        window: Rect::new(0, 0, W, H),
        reproj: warped.then(|| ReprojTarget {
            dst_crs: CrsModel::WEB_MERCATOR,
            dst_pixel_to_crs: Affine2D {
                a: 1.,
                b: 0.,
                c: 0.,
                d: 0.,
                e: -1.,
                f: f64::from(H),
            },
            width: W,
            height: H,
            patch_size: 512,
            resample_halo: 1,
        }),
        resample: ResampleMode::Bilinear,
        program,
        output: OutputSpec {
            format,
            ramp: None,
            histogram: Some((-10., 400., 41)),
        },
    }
}

#[test]
fn window_pixels_and_histogram_match_inspection() {
    for (expr, value) in expressions() {
        for warped in [false, true] {
            for format in [PixelFormat::F32, PixelFormat::R32ui, PixelFormat::Rgba8] {
                let label = format!("{expr:?} {format:?} warped {warped}");
                let mut world = World::new(vec![file(1, false)]);
                let spec = window(vec![band(0, 0)], compile(&expr), format, warped);
                world.engine.submit(spec);
                let (strips, stats) = world.finish();
                let pixels = strips.into_values().flatten().collect::<Vec<_>>();
                match format {
                    PixelFormat::F32 => assert_eq!(f32s(&pixels), expected(value), "{label}"),
                    PixelFormat::R32ui => assert_eq!(words(&pixels), expected(value), "{label}"),
                    PixelFormat::Rgba8 => {
                        for (i, p) in pixels.iter().enumerate() {
                            let a = [0, 0, 128, 255][i % W as usize % 4];
                            assert_eq!(p[3], a, "{label} {i}");
                        }
                    }
                }
                let hist = stats.histogram.unwrap();
                let counts = (hist.valid_count, hist.invalid_count);
                assert_eq!(counts, (AREA as u64 / 2, AREA as u64 / 2), "{label}");
                for x in 0..W as usize {
                    let hit = world.engine.inspect_point_3857(x as f64 + 0.5, 0.5).unwrap();
                    assert_eq!(hit.valid, shown(x), "{label} {x}");
                }
            }
        }
    }
}

/// Nodata, a sparse tile and positions beyond an input's footprint have no opacity of
/// their own, so `coalesce` falls through to its next operand as it does in inspection.
#[test]
fn missing_samples_do_not_hide_a_fallback() {
    const EDGE: usize = 150;
    const GAP: usize = 6;
    let gap = file_with(1, false, Some(f64::from(value(GAP))), |ifd, _| ifd);
    let sparse = file_with(1, false, None, |ifd, len| {
        ifd.tile_size(W, 1).offsets_and_counts(vec![16, 0], vec![len / 2, 0])
    });
    let shifted = file_with(1, false, None, |ifd, _| {
        let left = EDGE as f64;
        ifd.bbox([left, 0., left + f64::from(W), f64::from(H)])
    });
    let or = |a, b| Expr::coalesce(a, b);
    let fallback = || or(Expr::band(0), Expr::constant(-1.));
    type Want = fn(usize, usize) -> Option<f32>;
    let cases: [(_, _, Want); 3] = [
        (vec![gap], fallback(), |x, _| {
            shown(x).then(|| if x == GAP { -1. } else { value(x) })
        }),
        (vec![sparse], fallback(), |x, y| match y {
            0 => shown(x).then(|| value(x)),
            _ => Some(-1.),
        }),
        (vec![file(1, false), shifted], or(Expr::band(1), Expr::band(0)), |x, _| {
            let over = x.checked_sub(EDGE);
            (shown(x) && over.is_none_or(shown)).then(|| value(over.unwrap_or(x)))
        }),
    ];
    for (files, expr, at) in cases {
        let want: Vec<_> = (0..(W * H) as usize)
            .map(|i| at(i % W as usize, i / W as usize))
            .collect();
        // Inputs on different grids always warp.
        for warped in [false, true].into_iter().filter(|&w| w || files.len() == 1) {
            for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
                for format in [PixelFormat::F32, PixelFormat::R32ui, PixelFormat::Rgba8] {
                    let label = format!("{expr:?} {format:?} {resample:?} warped {warped}");
                    let inputs = (0..files.len() as u32).map(|s| band(s, 0)).collect();
                    let mut world = World::new(files.clone());
                    let mut spec = window(inputs, compile(&expr), format, warped);
                    spec.resample = resample;
                    world.engine.submit(spec);
                    let (strips, stats) = world.finish();
                    for (i, &want) in want.iter().enumerate() {
                        let (x, y) = (i % W as usize, H as usize - i / W as usize);
                        let (x, y) = (x as f64 + 0.5, y as f64 - 0.5);
                        let hit = world.engine.inspect_point_3857(x, y).unwrap();
                        let hit = hit.valid.then_some(hit.value as f32);
                        assert_eq!(hit, want, "{label} {x} {y}");
                    }
                    let pixels = strips.into_values().flatten().collect::<Vec<_>>();
                    match format {
                        PixelFormat::F32 => assert_eq!(f32s(&pixels), want, "{label}"),
                        PixelFormat::R32ui => assert_eq!(words(&pixels), want, "{label}"),
                        PixelFormat::Rgba8 => {
                            let drawn = pixels.iter().map(|p| p[3] > 0);
                            assert!(drawn.eq(want.iter().map(Option::is_some)), "{label}");
                        }
                    }
                    let count = want.iter().flatten().count() as u64;
                    assert_eq!(stats.histogram.unwrap().valid_count, count, "{label}");
                }
            }
        }
    }
}

/// Displayed tiles, and resident tiles that are evaluated for statistics only, over
/// both the fused writer and the interpreter.
#[test]
fn camera_words_and_sketch_skip_transparent_pixels() {
    for (expr, value) in expressions() {
        for resident in [false, true] {
            let mut world = World::new(vec![file(1, false)]);
            let have = TileCoord {
                ifd: 0,
                tx: 0,
                ty: 0,
            };
            world.engine.submit_native_camera_with_sketch(
                vec![band(0, 0)],
                camera(),
                compile(&expr),
                resident.then_some(have).into_iter().collect(),
                Some((-10., 400., 41)),
            );
            let (strips, stats) = world.finish();
            let label = format!("{expr:?} resident {resident}");
            if resident {
                assert!(strips.is_empty(), "{label}");
            } else {
                let pixels = strips.into_values().flatten().collect::<Vec<_>>();
                assert_eq!(words(&pixels), expected(value), "{label}");
            }
            let sum: f64 = expected(value).into_iter().flatten().map(f64::from).sum();
            let (sketch, hist) = (stats.sketch.unwrap(), stats.histogram.unwrap());
            assert_eq!(sketch.valid_count(), AREA as u64 / 2, "{label}");
            assert_eq!((hist.valid_count, hist.sum), (AREA as u64 / 2, sum), "{label}");
        }
    }
}

#[test]
fn transparent_pixels_reveal_the_lower_mosaic_scene() {
    let scenes: Vec<_> = (0..2)
        .map(|s| MosaicScene {
            inputs: vec![band(s, 0)],
            bounds: Some([0., 0., f64::from(W), f64::from(H)]),
        })
        .collect();
    for (upper_opaque, tiles) in [(true, 1), (false, 2)] {
        let mut world = World::new(vec![file(1, true), file(1, upper_opaque)]);
        world.engine.submit_native_mosaic(
            scenes.clone(),
            camera(),
            compile(&Expr::band(0)),
            Default::default(),
        );
        let (strips, _) = world.finish();
        let drawn: BTreeSet<_> = strips.keys().map(|&(tile, _)| tile).collect();
        assert_eq!(drawn.len(), tiles, "upper opaque {upper_opaque}");
    }
}

/// Every consumer applies the scale and offset of the scene that it samples.
#[test]
fn transparent_pixels_reveal_a_scene_with_another_calibration() {
    let scenes: Vec<_> = (0..2)
        .map(|s| MosaicScene {
            inputs: vec![band(s, 0)],
            bounds: Some([0., 0., f64::from(W), f64::from(H)]),
        })
        .collect();
    let mut world = World::new(vec![file(1, true), file(1, false)]);
    world.engine.submit_native_mosaic_with_pixels(
        scenes,
        camera(),
        QueryProgram::SceneScalar(vec![
            compile(&Expr::band_scaled(0, 2., 1.)),
            compile(&Expr::band_scaled(0, 3., 2.)),
        ]),
        Default::default(),
        Default::default(),
        true,
        Some((0., 1000., 10)),
    );
    let (strips, stats) = world.finish();
    let lower: Vec<_> = (0..(W * H) as usize)
        .map(|i| Some((value(i % W as usize) + 1.) * 2.))
        .collect();
    let upper = expected(|x| (value(x) + 2.) * 3.);
    let mut tiles = BTreeMap::<u32, Vec<_>>::new();
    for ((tile, _), pixels) in strips {
        tiles.entry(tile).or_default().extend(words(&pixels));
    }
    let mut tiles: Vec<_> = tiles.into_values().collect();
    tiles.sort_by_key(|t| t[0].is_none());
    assert_eq!(tiles, [lower, upper.clone()]);
    // Statistics count the topmost footprint, hidden pixels as invalid.
    let sum: f64 = upper.into_iter().flatten().map(f64::from).sum();
    let (sketch, hist) = (stats.sketch.unwrap(), stats.histogram.unwrap());
    assert_eq!(sketch.valid_count(), AREA as u64 / 2);
    assert_eq!((hist.valid_count, hist.sum), (AREA as u64 / 2, sum));
    for (x, scene, value) in [(0.5, 0, 22.), (2.5, 1, 42.)] {
        let hit = world.engine.inspect_point_3857(x, 0.5).unwrap();
        assert_eq!((hit.valid, hit.scene, hit.value), (true, scene, value));
    }
}

/// Two scenes of one file: where the calibration of the upper scene makes the expression
/// invalid, the lower scene shows, whatever textures the host reports for their bindings.
#[test]
fn scenes_of_one_file_keep_their_own_validity() {
    let scene = |s| MosaicScene {
        inputs: vec![band(s, 0)],
        bounds: Some([0., 0., f64::from(W), f64::from(H)]),
    };
    // Valid below 400.
    let program = |offset| {
        let v = || Expr::band_scaled(0, 1., offset);
        let invalid = Expr::sqrt(Expr::constant(-1.));
        compile(&Expr::select(Expr::cmp_lt(v(), Expr::constant(400.)), v(), invalid))
    };
    let tile = TileCoord {
        ifd: 0,
        tx: 0,
        ty: 0,
    };
    let textures = |s| MosaicResidency::from([(vec![band(s, 0)], [tile].into())]);
    // The offset of the upper scene, and the pixels it leaves to the lower one.
    for (offset, holes) in [(200., 190..300), (1000., 0..300)] {
        for (have, opaque) in [
            (MosaicResidency::new(), MosaicResidency::new()),
            (textures(0), MosaicResidency::new()),
            (textures(0), textures(0)),
        ] {
            for histogram in [None, Some((0., 1000., 10))] {
                let label = format!("{offset} {have:?} {opaque:?} {histogram:?}");
                let mut world = World::new(vec![file(1, true)]);
                world.engine.submit_native_mosaic_with_pixels(
                    vec![scene(0), scene(0)],
                    camera(),
                    QueryProgram::SceneScalar(vec![program(0.), program(offset)]),
                    have.clone(),
                    rg_mosaic::ResidentPixels {
                        opaque: opaque.clone(),
                        bilinear: false,
                    },
                    histogram.is_some(),
                    histogram,
                );
                let (strips, stats) = world.finish();
                let mut tiles = BTreeMap::<u32, Vec<_>>::new();
                for ((tile, _), pixels) in strips {
                    tiles.entry(tile).or_default().extend(words(&pixels));
                }
                // Tiles are numbered in painter order.
                let mut drawn = vec![None; (W * H) as usize];
                for tile in tiles.values() {
                    for (d, v) in drawn.iter_mut().zip(tile) {
                        *d = v.or(*d);
                    }
                }
                let shift = |x| if holes.contains(&x) { 0. } else { offset };
                let want: Vec<_> = (0..(W * H) as usize)
                    .map(|i| i % W as usize)
                    .map(|x| Some(value(x) + shift(x)))
                    .collect();
                assert!(drawn == want, "{label}");
                for x in [0, 189, 190, 299] {
                    let hit = world.engine.inspect_point_3857(x as f64 + 0.5, 0.5).unwrap();
                    let scene = u32::from(!holes.contains(&x));
                    let at = (hit.valid, hit.scene, hit.value as f32);
                    assert_eq!(at, (true, scene, value(x) + shift(x)), "{label} {x}");
                }
                // Statistics count the topmost footprint.
                if let Some(hist) = stats.histogram {
                    let valid = u64::from(H) * (W as usize - holes.len()) as u64;
                    assert_eq!(hist.valid_count, valid, "{label}");
                }
            }
        }
    }

    // Bindings that one program evaluates keep their textures.
    for (scenes, offset) in [([0, 1], 200.), ([0, 0], 0.)] {
        let mut world = World::new(vec![file(1, true), file(1, true)]);
        world.engine.submit_native_mosaic_with_pixels(
            scenes.map(scene).to_vec(),
            camera(),
            QueryProgram::SceneScalar(vec![program(0.), program(offset)]),
            scenes.into_iter().flat_map(textures).collect(),
            Default::default(),
            false,
            None,
        );
        assert!(world.finish().0.is_empty(), "{scenes:?}");
    }
}

/// `x` is transparent where `y`, from an opaque file, is not.
#[test]
fn an_input_the_expression_never_reads_hides_nothing() {
    let inputs = || vec![band(0, 0), band(1, 0)];
    let y = || compile(&Expr::band(1));
    for warped in [false, true] {
        let mut world = World::new(vec![file(1, false), file(1, true)]);
        let spec = window(inputs(), y(), PixelFormat::F32, warped);
        world.engine.submit(spec);
        let (strips, stats) = world.finish();
        let pixels = strips.into_values().flatten().collect::<Vec<_>>();
        let all: Vec<_> = (0..(W * H) as usize)
            .map(|i| Some(value(i % W as usize)))
            .collect();
        assert_eq!(f32s(&pixels), all, "warped {warped}");
        assert_eq!(stats.histogram.unwrap().valid_count, AREA as u64);
        let hit = world.engine.inspect_point_3857(0.5, 0.5).unwrap();
        assert_eq!((hit.valid, hit.value), (true, 10.));

        let spec = window(inputs(), y(), PixelFormat::Rgba8, warped);
        world.engine.submit_rgb(
            spec.inputs,
            spec.window,
            spec.reproj,
            spec.resample,
            [y(), y(), y()],
            RgbStretch::uniform(0., 10., 1.),
        );
        let (strips, _) = world.finish();
        assert!(strips.into_values().flatten().all(|p| p == [255; 4]));
        let hit = world.engine.inspect_point_3857(0.5, 0.5).unwrap();
        assert_eq!((hit.valid, hit.rgba), (true, Some([255; 4])));

        // One channel that reads `x` hides the pixel.
        let spec = window(inputs(), y(), PixelFormat::Rgba8, warped);
        world.engine.submit_rgb(
            spec.inputs,
            spec.window,
            spec.reproj,
            spec.resample,
            [y(), compile(&Expr::band(0)), y()],
            RgbStretch::uniform(0., 10., 1.),
        );
        let (strips, _) = world.finish();
        let pixels = strips.into_values().flatten().collect::<Vec<_>>();
        assert_eq!((pixels[0], pixels[3]), ([0; 4], [255; 4]), "warped {warped}");
    }
}

/// Band 1 of a grayscale-tagged stack shares the alpha of band 0.
#[test]
fn alpha_covers_unspecified_extra_bands_in_scalar_output() {
    let mut world = World::new(vec![file(2, false)]);
    let program = compile(&Expr::band(0));
    let spec = window(vec![band(0, 1)], program, PixelFormat::R32ui, false);
    world.engine.submit(spec);
    let (strips, _) = world.finish();
    let pixels = strips.into_values().flatten().collect::<Vec<_>>();
    assert_eq!(words(&pixels), expected(|x| 1000. + value(x)));
}

#[cfg(feature = "stencils")]
#[test]
fn stencils_treat_transparent_pixels_as_missing_neighbors() {
    let mut dag = rg_expr::SpatialDag::new();
    let b0 = dag.band(0);
    let zero = dag.constant(0.);
    let filled = dag.coalesce(b0, zero);
    // The producer of the second program would turn hidden pixels into zeros.
    for producer in [b0, filled] {
        let mean = dag.focal_mean(producer, 1);
        let program = dag.compile(mean).unwrap().as_spatial().unwrap().clone();
        for format in [PixelFormat::F32, PixelFormat::R32ui] {
            let mut world = World::new(vec![file(1, false)]);
            let output = window(vec![], compile(&Expr::band(0)), format, false).output;
            let rect = Rect::new(0, 0, W, H);
            world
                .engine
                .submit_window_spatial(vec![band(0, 0)], rect, program.clone(), output);
            let (strips, _) = world.finish();
            let pixels = strips.into_values().flatten().collect::<Vec<_>>();
            let got = match format {
                PixelFormat::F32 => f32s(&pixels),
                _ => words(&pixels),
            };
            let want: Vec<_> = (0..(W * H) as usize)
                .map(|i| {
                    let x = i % W as usize;
                    let near = (x.saturating_sub(1)..(x + 2).min(W as usize)).filter(|&x| shown(x));
                    let near: Vec<_> = near.map(value).collect();
                    (!near.is_empty()).then(|| near.iter().sum::<f32>() / near.len() as f32)
                })
                .collect();
            assert_eq!(got, want, "{format:?}");
        }
    }
}

/// A band that feeds a stencil is a stage of its own. Reading it pixel by pixel through
/// that stage hides the same pixels as reading the band.
#[cfg(feature = "stencils")]
#[test]
fn stencil_programs_never_replace_a_transparent_pixel() {
    let mut dag = rg_expr::SpatialDag::new();
    let b0 = dag.band(0);
    let two = dag.constant(2.);
    let zero = dag.constant(0.);
    let scaled = dag.mul(b0, two);
    for source in [b0, scaled] {
        let filled = dag.coalesce(source, zero);
        let mean = dag.focal_mean(source, 1);
        let spread = dag.mul(mean, zero);
        let root = dag.add(filled, spread);
        let program = dag.compile(root).unwrap().as_spatial().unwrap().clone();
        let mut world = World::new(vec![file(1, false)]);
        let output = window(vec![], compile(&Expr::band(0)), PixelFormat::F32, false).output;
        let rect = Rect::new(0, 0, W, H);
        world
            .engine
            .submit_window_spatial(vec![band(0, 0)], rect, program, output);
        let (strips, _) = world.finish();
        let pixels = strips.into_values().flatten().collect::<Vec<_>>();
        let gain = if source == b0 { 1. } else { 2. };
        let want: Vec<_> = expected(value).into_iter().map(|v| v.map(|v| v * gain)).collect();
        assert_eq!(f32s(&pixels), want, "gain {gain}");
    }
}
