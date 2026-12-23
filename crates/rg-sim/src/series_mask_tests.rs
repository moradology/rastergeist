//! Point-series drill over real COG bytes on a lossy chunked network: internal
//! TIFF masks and source alpha gate drill validity exactly where render shows
//! transparency, for fetched and warm reads, primary and secondary inputs.
use super::*;
use rg_core::Affine2D;
use rg_testkit::geotiff::*;
use rg_format::{
    CogIndex, Compression, MaskBlockLayout, MaskIfdMeta, Predictor,
    fixture::{CogIndexBuilder, IfdMetaBuilder},
    parse_cog,
};
use rg_core::{PixelFormat, Rect};
use rg_exec::{Config, MosaicScene, OutputSpec, SeriesLevel, SeriesSample, SeriesStatus};
use rg_expr::{Expr, Program};
use rg_kernel::{ResampleMode, RgbStretch};
use rg_plan::InputBinding;
use std::io::Write;

const SIDE: u32 = 64;
const TILE: u32 = 32;

fn center(px: u32, py: u32, scale: u32) -> (f64, f64) {
    (
        f64::from(px * scale) + f64::from(scale) / 2.,
        f64::from(SIDE - py * scale) - f64::from(scale) / 2.,
    )
}

fn words(s: &SeriesSample) -> [u64; 8] {
    s.to_array().map(f64::to_bits)
}

fn deflate(raw: &[u8]) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(raw).unwrap();
    enc.finish().unwrap()
}

/// Stored `u16` sample: zero at many pixels, so a masked pixel reads as a plausible value.
fn value(px: u32, py: u32) -> u16 {
    ((px * 5 + py) % 7) as u16
}

fn mask_bit(px: u32, py: u32) -> bool {
    !(px * 7 + py * 3).is_multiple_of(4)
}

/// Masked `u16` COG with deflate data tiles and a deflate 1-bit internal mask tiled
/// `mask_tile`, whose mask entry `sparse` (if any) is unstored.
fn masked_cog(mask_tile: (u32, u32), sparse: Option<usize>) -> (CogIndex, Vec<u8>) {
    let mut file = vec![0u8; 128];
    let mut blob = |raw: Vec<u8>| {
        let b = deflate(&raw);
        let off = file.len() as u64;
        file.extend_from_slice(&b);
        (off, b.len() as u32)
    };
    let across = SIDE / TILE;
    let (mut offsets, mut counts) = (Vec::new(), Vec::new());
    for t in 0..across * across {
        let (x0, y0) = ((t % across) * TILE, (t / across) * TILE);
        let raw = (0..TILE * TILE)
            .flat_map(|i| value(x0 + i % TILE, y0 + i / TILE).to_le_bytes())
            .collect();
        let (o, n) = blob(raw);
        offsets.push(o);
        counts.push(n);
    }
    let (mw, mh) = mask_tile;
    let (m_across, m_down) = (SIDE.div_ceil(mw), SIDE.div_ceil(mh));
    let (mut m_offsets, mut m_counts) = (Vec::new(), Vec::new());
    for t in 0..(m_across * m_down) as usize {
        let (x0, y0) = ((t as u32 % m_across) * mw, (t as u32 / m_across) * mh);
        let mut raw = Vec::new();
        for y in y0..y0 + mh {
            for group in (x0..x0 + mw).collect::<Vec<_>>().chunks(8) {
                raw.push(group.iter().enumerate().fold(0u8, |bits, (i, &x)| {
                    bits | (u8::from(mask_bit(x, y)) << (7 - i))
                }));
            }
        }
        let (o, n) = blob(raw);
        let stored = Some(t) != sparse;
        m_offsets.push(if stored { o } else { 0 });
        m_counts.push(if stored { n } else { 0 });
    }
    let mut ifd = IfdMetaBuilder::new(SIDE, SIDE)
        .tile_size(TILE, TILE)
        .sample_type(rg_core::SampleType::Uint16)
        .compression(Compression::Deflate)
        .pixel_to_crs(Affine2D {
            a: 1.,
            b: 0.,
            c: 0.,
            d: 0.,
            e: -1.,
            f: f64::from(SIDE),
        })
        .offsets_and_counts(offsets, counts)
        .build();
    ifd.mask_ifd = Some(Box::new(MaskIfdMeta {
        width: SIDE,
        height: SIDE,
        tile_width: mw,
        tile_height: mh,
        tiles_across: m_across,
        tiles_down: m_down,
        bits_per_sample: 1,
        compression: Compression::Deflate,
        predictor: Predictor::None,
        is_stripped: false,
        layout: MaskBlockLayout {
            tile_width: mw,
            tile_height: mh,
            predictor: Predictor::None,
            compression: Compression::Deflate,
            bits_per_sample: 1,
        },
        tile_offsets: m_offsets.into(),
        tile_byte_counts: m_counts.into(),
    }));
    (CogIndexBuilder::from_ifd(ifd).epsg(3857).build(), file)
}

/// Plain `u16` COG on the masked grid holding `value + 100`.
fn plain_cog() -> (CogIndex, Vec<u8>) {
    let spec = GeoTiffSpec {
        width: SIDE,
        height: SIDE,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: None,
        bbox: [0., 0., f64::from(SIDE), f64::from(SIDE)],
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: rg_testkit::Compression::Deflate,
        tile_size: Some(TILE),
        ..Default::default()
    };
    let file = write_geotiff_with_options(&spec, options, |buf| {
        for py in 0..SIDE {
            for px in 0..SIDE {
                buf.extend_from_slice(&(value(px, py) + 100).to_le_bytes());
            }
        }
    })
    .to_vec();
    (parse_cog(&file).unwrap(), file)
}

/// Real RGBA GeoTIFF (ExtraSamples = 2) with overviews.
fn rgba_cog() -> (CogIndex, Vec<u8>) {
    four_band_cog(GeoTiffPhotometric::Rgb, &[2])
}

fn four_band_cog(photometric: GeoTiffPhotometric, extra: &[u16]) -> (CogIndex, Vec<u8>) {
    let spec = GeoTiffSpec {
        width: SIDE,
        height: SIDE,
        sample: GeoTiffSample::U8,
        bands: 4,
        layout: GeoTiffLayout::Chunky,
        photometric,
        extra_samples: extra,
        sample_format_tag: true,
        nodata: None,
        bbox: [0., 0., f64::from(SIDE), f64::from(SIDE)],
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: rg_testkit::Compression::Deflate,
        tile_size: Some(TILE),
        overviews: true,
        ..Default::default()
    };
    let file = write_geotiff_with_options(&spec, options, |buf| {
        for py in 0..SIDE {
            for px in 0..SIDE {
                // Whole transparent 2x2 blocks survive any overview filter.
                let alpha = match (px / 2 + py / 2) % 3 {
                    0 => 0,
                    1 => 128,
                    _ => 255,
                };
                buf.extend_from_slice(&[(px * 3 + py) as u8, (py * 2) as u8, 7, alpha]);
            }
        }
    })
    .to_vec();
    let cog = parse_cog(&file).unwrap();
    assert!(cog.ifds.len() > 1, "writer emitted overviews");
    assert!(cog.ifds.iter().all(|d| d.extra_samples == extra));
    (cog, file)
}

struct World {
    engine: Engine,
    net: SimNet,
}

impl World {
    fn new(seed: u64, sources: Vec<(CogIndex, Vec<u8>)>) -> Self {
        let mut engine = Engine::new(Config::default());
        let mut net = SimNet::new(seed, 13, 257);
        for (i, (cog, file)) in sources.into_iter().enumerate() {
            engine.register_source_index(SourceId(i as u32), cog);
            net.add_source(SourceId(i as u32), file, "v1");
        }
        Self { engine, net }
    }

    /// Fetching drill; asserts the streamed, final and then warm records agree.
    fn drill(
        &mut self,
        scenes: &[MosaicScene],
        (x, y): (f64, f64),
        level: SeriesLevel,
        expr: &Expr,
    ) -> Vec<SeriesSample> {
        let program = Program::compile(expr).unwrap();
        self.engine
            .submit_point_series(scenes.to_vec(), x, y, level, program.clone());
        let mut streamed = BTreeMap::new();
        let stats = self
            .net
            .drive(&mut self.engine, |_, a| {
                let Action::SeriesSample { sample, .. } = a else {
                    return Err(format!("{a:?}"));
                };
                streamed.insert(sample.scene, words(&sample));
                Ok(())
            })
            .unwrap();
        let samples = stats.series.unwrap();
        let warm = self
            .engine
            .inspect_stack_3857(scenes, x, y, level, &program);
        for (i, s) in samples.iter().enumerate() {
            assert_eq!(
                words(s),
                words(&warm[i]),
                "fetched {s:?} != warm {:?}",
                warm[i]
            );
            if s.status != SeriesStatus::Outside {
                assert_eq!(streamed[&s.scene], words(s));
            }
        }
        samples
    }

    /// Emitted texels of `window` (row-major, 4 bytes each).
    fn render(
        &mut self,
        submit: impl FnOnce(&mut Engine) -> rg_core::QueryId,
        window: Rect,
    ) -> Vec<[u8; 4]> {
        let w = window.width() as usize;
        let mut canvas = vec![[0u8; 4]; w * window.height() as usize];
        let qid = submit(&mut self.engine);
        self.net
            .drive(&mut self.engine, |e, a| {
                let Action::Emit {
                    query,
                    rect,
                    data,
                    token,
                    ..
                } = a
                else {
                    return Err(format!("{a:?}"));
                };
                assert_eq!(query, qid);
                for (i, px) in data.as_chunks::<4>().0.iter().enumerate() {
                    let x = (rect.x0 - window.x0) as usize + i % rect.width() as usize;
                    let y = (rect.y0 - window.y0) as usize + i / rect.width() as usize;
                    canvas[y * w + x] = *px;
                }
                e.release(token);
                Ok(())
            })
            .unwrap();
        canvas
    }

    fn render_f32(&mut self, inputs: Vec<InputBinding>, expr: &Expr, window: Rect) -> Vec<f32> {
        let program = Program::compile(expr).unwrap();
        self.render(
            |e| {
                e.submit(QuerySpec {
                    inputs,
                    window,
                    reproj: None,
                    resample: ResampleMode::Nearest,
                    program,
                    output: OutputSpec {
                        format: PixelFormat::F32,
                        ramp: None,
                        histogram: None,
                    },
                })
            },
            window,
        )
        .into_iter()
        .map(f32::from_le_bytes)
        .collect()
    }
}

fn scene(inputs: Vec<InputBinding>) -> MosaicScene {
    MosaicScene {
        inputs,
        bounds: None,
    }
}

/// Every 5th pixel on a lattice offset per row, so all tiles and mask phases appear.
fn lattice(side: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..side).flat_map(move |py| (py % 5..side).step_by(5).map(move |px| (px, py)))
}

#[test]
fn internal_mask_drill_matches_render_and_ground_truth() {
    let band = |s| vec![InputBinding::fixed(SourceId(s), 0, 0)];
    let mut world = World::new(5, vec![masked_cog((TILE, TILE), Some(3))]);
    let full = Rect::new(0, 0, SIDE, SIDE);
    let rendered = world.render_f32(band(0), &Expr::band(0), full);
    let (mut valid, mut masked, mut sparse) = (0, 0, 0);
    for (px, py) in lattice(SIDE) {
        // Fresh engine: the drill plans its own mask reads rather than reusing the render's.
        let mut cold = World::new(
            u64::from(px * 131 + py),
            vec![masked_cog((TILE, TILE), Some(3))],
        );
        let s = cold.drill(
            &[scene(band(0))],
            center(px, py, 1),
            SeriesLevel::Finest,
            &Expr::band(0),
        )[0];
        let texel = rendered[(py * SIDE + px) as usize];
        assert_eq!(
            s.valid,
            !texel.is_nan(),
            "({px}, {py}) {s:?} vs render {texel}"
        );
        assert_eq!((s.src_x, s.src_y), (px, py));
        let in_sparse_tile = px >= TILE && py >= TILE;
        if in_sparse_tile {
            assert_eq!(s.status, SeriesStatus::Sparse);
            sparse += 1;
        } else if mask_bit(px, py) {
            assert_eq!(s.status, SeriesStatus::Ok);
            assert_eq!(s.value, f64::from(value(px, py)));
            valid += 1;
        } else {
            assert_eq!(
                s.status,
                SeriesStatus::Nodata,
                "masked 0 is not a valid drill"
            );
            assert_eq!(s.raw, f64::from(value(px, py)));
            masked += 1;
        }
    }
    assert!(
        valid > 50 && masked > 20 && sparse > 50,
        "{valid} {masked} {sparse}"
    );
}

/// A validity-only Count joins only adjacent mask ranges. That rule belongs to the Count's
/// own plan: a later drill, which publishes no view, still merges its data and mask reads.
#[test]
fn displayed_count_does_not_change_drill_coalescing() {
    let masked = || masked_cog((TILE, TILE), None);
    let drill_gets = |show_count: bool| {
        let mut world = World::new(29, vec![masked(), masked()]);
        let program = Program::compile(&Expr::band(0)).unwrap();
        if show_count {
            let camera = rg_exec::Camera3857 {
                bounds: [0., 0., f64::from(SIDE), f64::from(SIDE)],
                width: SIDE,
                height: SIDE,
            };
            world.engine.submit_composite(
                vec![scene(vec![InputBinding::fixed(SourceId(1), 0, 0)])],
                camera,
                program.clone(),
                rg_exec::CompositeOp::Count,
                false,
                false,
                None,
            );
            world
                .net
                .drive(&mut world.engine, |e, a| {
                    if let Action::NativeStrip { token, .. } = a {
                        e.release(token);
                    }
                    Ok(())
                })
                .unwrap();
        }
        let (x, y) = center(3, 3, 1);
        world.engine.submit_point_series(
            vec![scene(vec![InputBinding::fixed(SourceId(0), 0, 0)])],
            x,
            y,
            SeriesLevel::Finest,
            program,
        );
        let stats = world.net.drive(&mut world.engine, |_, _| Ok(())).unwrap();
        stats.http_block_fetches
    };
    assert_eq!(drill_gets(false), 1);
    assert_eq!(drill_gets(true), 1);
}

#[test]
fn differently_tiled_mask_and_multi_input_stack() {
    // Mask strips 64x8 under 32x32 data tiles. Render rejects the layout; the drill
    // reads each pixel's own strip, so it still matches the mask exactly.
    let sources = || {
        vec![
            masked_cog((SIDE, 8), None),
            plain_cog(),
            masked_cog((TILE, TILE), None),
        ]
    };
    let b = |s, band| InputBinding::fixed(SourceId(s), 0, band);
    // Two-input scenes: tile-masked or strip-masked minus plain, and plain minus masked.
    let pairs = [
        scene(vec![b(2, 0), b(1, 0)]),
        scene(vec![b(0, 0), b(1, 0)]),
        scene(vec![b(1, 0), b(2, 0)]),
    ];
    let singles = [
        scene(vec![b(0, 0)]),
        scene(vec![b(1, 0)]),
        scene(vec![b(2, 0)]),
    ];
    let diff = Expr::sub(Expr::band(0), Expr::band(1));
    let mut world = World::new(17, sources());
    let rendered = world.render_f32(vec![b(2, 0), b(1, 0)], &diff, Rect::new(0, 0, SIDE, SIDE));
    let mut checked = [0; 2];
    for (px, py) in lattice(SIDE).step_by(3) {
        let bit = mask_bit(px, py);
        let v = f64::from(value(px, py));
        checked[usize::from(bit)] += 1;

        let p = world.drill(&pairs, center(px, py, 1), SeriesLevel::Finest, &diff);
        let texel = rendered[(py * SIDE + px) as usize];
        assert_eq!(
            p[0].valid,
            !texel.is_nan(),
            "({px}, {py}) {:?} vs {texel}",
            p[0]
        );
        for s in &p {
            assert_eq!(s.valid, bit, "({px}, {py}) {s:?}");
            let expect = if bit {
                SeriesStatus::Ok
            } else {
                SeriesStatus::Nodata
            };
            assert_eq!(s.status, expect);
        }
        if bit {
            assert_eq!((p[0].value, p[1].value, p[2].value), (-100., -100., 100.));
            assert_eq!(f64::from(texel), -100.);
        }
        // The mask gates its own input even when it is the secondary one.
        assert_eq!((p[0].raw, p[1].raw, p[2].raw), (v, v, v + 100.));

        let s = world.drill(
            &singles,
            center(px, py, 1),
            SeriesLevel::Finest,
            &Expr::band(0),
        );
        assert_eq!(
            s.iter().map(|s| s.valid).collect::<Vec<_>>(),
            [bit, true, bit]
        );
        assert_eq!(s[1].value, v + 100.);
        if bit {
            assert_eq!((s[0].value, s[2].value), (v, v));
        }
    }
    assert!(checked[0] > 10 && checked[1] > 10, "{checked:?}");
    let failed = world.net.run_query(
        &mut world.engine,
        QuerySpec {
            inputs: vec![b(0, 0)],
            window: Rect::new(0, 0, SIDE, SIDE),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: Program::compile(&Expr::band(0)).unwrap(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        },
    );
    assert!(failed.is_err(), "render rejects a differently tiled mask");
}

#[test]
fn rgba_alpha_drill_matches_rendered_transparency_at_every_level() {
    let mut world = World::new(23, vec![rgba_cog()]);
    let levels = world.engine.inspect_stack_3857(
        &[scene(vec![InputBinding::fixed(SourceId(0), 0, 0)])],
        1.,
        1.,
        SeriesLevel::Finest,
        &Program::compile(&Expr::band(0)).unwrap(),
    );
    assert_eq!(levels[0].status, SeriesStatus::NotResident);
    for level in [0u16, 1] {
        let (side, scale) = (SIDE >> level, 1 << level);
        let rgb = |ifd| {
            (0..3)
                .map(|b| InputBinding::fixed(SourceId(0), ifd, b))
                .collect::<Vec<_>>()
        };
        let window = Rect::new(0, 0, side, side);
        let texels = world.render(
            |e| {
                let p = |i| Program::compile(&Expr::band(i)).unwrap();
                e.submit_rgb(
                    rgb(level),
                    window,
                    None,
                    ResampleMode::Nearest,
                    [p(0), p(1), p(2)],
                    RgbStretch::uniform(0., 255., 1.),
                )
            },
            window,
        );
        let stack: Vec<_> = (0..3)
            .map(|b| scene(vec![InputBinding::fixed(SourceId(0), level, b)]))
            .collect();
        let (mut shown, mut hidden) = (0, 0);
        for (px, py) in lattice(side) {
            let samples = world.drill(
                &stack,
                center(px, py, scale),
                SeriesLevel::Fixed(level),
                &Expr::band(0),
            );
            let texel = texels[(py * side + px) as usize];
            for (b, s) in samples.iter().enumerate() {
                assert_eq!((s.ifd, s.src_x, s.src_y), (level, px, py));
                assert_eq!(
                    s.valid,
                    texel[3] != 0,
                    "level {level} ({px}, {py}) band {b}: {s:?} vs texel {texel:?}"
                );
                if s.valid {
                    // Straight alpha leaves the color sample unchanged.
                    assert_eq!(s.value, s.raw);
                    assert_eq!(s.value, f64::from(texel[b]), "identity stretch");
                } else {
                    assert_eq!(s.status, SeriesStatus::Nodata);
                }
            }
            if texel[3] == 0 {
                hidden += 1
            } else {
                shown += 1
            }
        }
        assert!(shown > 10 && hidden > 5, "level {level}: {shown} {hidden}");
    }
}

/// Cursor hover readout (`inspect_point_3857`) over the rows a render left
/// resident agrees with the rendered transparency, as the series drill does.
#[test]
fn cursor_inspect_matches_rendered_mask_and_alpha() {
    let band = |s| vec![InputBinding::fixed(SourceId(s), 0, 0)];
    let mut world = World::new(5, vec![masked_cog((TILE, TILE), None)]);
    let full = Rect::new(0, 0, SIDE, SIDE);
    let rendered = world.render_f32(band(0), &Expr::band(0), full);
    let (mut shown, mut masked) = (0, 0);
    for (px, py) in lattice(SIDE) {
        let hit = world
            .engine
            .inspect_point_3857(center(px, py, 1).0, center(px, py, 1).1)
            .expect("data and mask rows are resident after the render");
        let texel = rendered[(py * SIDE + px) as usize];
        assert_eq!(
            hit.valid,
            !texel.is_nan(),
            "({px}, {py}) {hit:?} vs render {texel}"
        );
        assert_eq!(hit.raw, f64::from(value(px, py)));
        if hit.valid {
            assert_eq!(hit.value, f64::from(texel));
            shown += 1;
        } else {
            masked += 1;
        }
    }
    assert!(shown > 50 && masked > 20, "{shown} {masked}");

    let mut world = World::new(23, vec![rgba_cog()]);
    let rgb: Vec<_> = (0..3)
        .map(|b| InputBinding::fixed(SourceId(0), 0, b))
        .collect();
    let texels = world.render(
        |e| {
            let p = |i| Program::compile(&Expr::band(i)).unwrap();
            e.submit_rgb(
                rgb,
                full,
                None,
                ResampleMode::Nearest,
                [p(0), p(1), p(2)],
                RgbStretch::uniform(0., 255., 1.),
            )
        },
        full,
    );
    let (mut shown, mut hidden) = (0, 0);
    for (px, py) in lattice(SIDE) {
        let (x, y) = center(px, py, 1);
        let hit = world
            .engine
            .inspect_point_3857(x, y)
            .expect("color and alpha rows are resident after the render");
        let texel = texels[(py * SIDE + px) as usize];
        assert_eq!(
            hit.valid,
            texel[3] != 0,
            "({px}, {py}) {hit:?} vs texel {texel:?}"
        );
        assert_eq!(
            hit.rgba,
            Some(texel),
            "({px}, {py}) readout is the rendered texel"
        );
        if texel[3] == 0 {
            hidden += 1;
        } else {
            shown += 1;
        }
    }
    assert!(shown > 10 && hidden > 5, "{shown} {hidden}");
}

/// Bands 1 and 2 of a grayscale-tagged file are unspecified extra samples. They read like the
/// same pixels tagged RGB with straight alpha. Associated alpha hides them too, but does not
/// premultiply them.
#[test]
fn grayscale_stack_alpha_hides_bands_after_the_first() {
    for alpha in [1, 2] {
        let mut world = World::new(
            31,
            vec![
                four_band_cog(GeoTiffPhotometric::MinIsBlack, &[0, 0, alpha]),
                four_band_cog(GeoTiffPhotometric::Rgb, &[2]),
            ],
        );
        let full = Rect::new(0, 0, SIDE, SIDE);
        let mut run = |source| {
            let bind = |b| InputBinding::fixed(SourceId(source), 0, b);
            let texels = world.render(
                |e| {
                    let p = |i| Program::compile(&Expr::band(i)).unwrap();
                    e.submit_rgb(
                        [1, 2, 1].map(bind).to_vec(),
                        full,
                        None,
                        ResampleMode::Nearest,
                        [p(0), p(1), p(2)],
                        RgbStretch::uniform(0., 255., 1.),
                    )
                },
                full,
            );
            let points: Vec<_> = lattice(SIDE)
                .map(|(px, py)| {
                    let at = center(px, py, 1);
                    let hit = world.engine.inspect_point_3857(at.0, at.1).unwrap();
                    let stack = [scene(vec![bind(1)]), scene(vec![bind(2)])];
                    let drill = world.drill(&stack, at, SeriesLevel::Fixed(0), &Expr::band(0));
                    (hit.valid, hit.rgba, drill.iter().map(words).collect::<Vec<_>>())
                })
                .collect();
            for ((px, py), (valid, _, _)) in lattice(SIDE).zip(&points) {
                assert_eq!(*valid, (px / 2 + py / 2) % 3 != 0, "({px}, {py})");
            }
            (texels, points)
        };
        let (texels, points) = run(0);
        assert_eq!(texels[0], [0; 4]);
        assert_eq!(texels[2][3], 128);
        let rgb = run(1);
        assert!(texels == rgb.0 && points == rgb.1);
    }
}
