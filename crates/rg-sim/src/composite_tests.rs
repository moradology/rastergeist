//! Pixel-oracle comparisons under network reordering. The independent sampler
//! transforms each destination pixel center to its input raster, then applies
//! the reduction directly to the fixture formula in submitted scene order.
use super::*;
use cogzilla_tiff::geotiff::*;
use pure_proj::CrsModel;
use rg_core::{PixelFormat, r32ui};
use rg_exec::{CompositeOp, Config, MosaicScene};
use rg_expr::{Expr, Program};
use rg_plan::{Camera3857, InputBinding};

const SIDE: u32 = 16;
const IDS: [SourceId; 3] = [SourceId(11), SourceId(3), SourceId(7)];
const MISS: u16 = u16::MAX;
const ARENA: usize = 1 << 20;

fn sample(t: usize, x: u32, y: u32) -> u16 {
    if (x + 3 * y + 3 * t as u32) % 7 == 0 || (x, y) == (5, 6) {
        MISS
    } else {
        ((13 * x + 5 * y + 37 * t as u32) % 79 + 1) as u16
    }
}

struct Fixture {
    camera: Camera3857,
    scenes: Vec<(CrsModel, [f64; 4], Vec<u8>)>,
}

impl Fixture {
    fn new(mixed: bool) -> Self {
        let merc = CrsModel::WEB_MERCATOR;
        let (cx, cy) = CrsModel::WGS84
            .transformer_to(&merc)
            .point(-120., 37.)
            .ok()
            .unwrap();
        let camera = Camera3857 {
            bounds: [cx - 80., cy - 80., cx + 80., cy + 80.],
            width: SIDE,
            height: SIDE,
        };
        let scenes = (0..3)
            .map(|t| {
                let epsg = if mixed {
                    [32610, 32611, 32610][t]
                } else {
                    3857
                };
                let crs = CrsModel::from_epsg(u32::from(epsg)).unwrap();
                let (x, y) = merc.transformer_to(&crs).point(cx, cy).ok().unwrap();
                let radius = if mixed { 81.4 } else { 80. };
                let bounds = [x - radius, y - radius, x + radius, y + radius];
                let bytes = write_geotiff_with_options(
                    &GeoTiffSpec {
                        width: SIDE,
                        height: SIDE,
                        sample: GeoTiffSample::U16,
                        bands: 1,
                        layout: GeoTiffLayout::Chunky,
                        photometric: GeoTiffPhotometric::MinIsBlack,
                        extra_samples: &[],
                        sample_format_tag: true,
                        nodata: Some("65535"),
                        bbox: bounds,
                        epsg,
                    },
                    GeoTiffWriteOptions {
                        tile_size: Some(SIDE),
                        compression: rg_format::TiffCompression::Deflate,
                        overviews: false,
                        ..Default::default()
                    },
                    |buf| {
                        for y in 0..SIDE {
                            for x in 0..SIDE {
                                buf.extend_from_slice(&sample(t, x, y).to_le_bytes());
                            }
                        }
                    },
                )
                .to_vec();
                (crs, bounds, bytes)
            })
            .collect();
        Self { camera, scenes }
    }
    fn center(&self, x: u32, y: u32) -> (f64, f64) {
        let [l, b, r, t] = self.camera.bounds;
        (
            l + (x as f64 + 0.5) * (r - l) / f64::from(SIDE),
            t - (y as f64 + 0.5) * (t - b) / f64::from(SIDE),
        )
    }
    fn pixel(&self, scene: usize, x: f64, y: f64) -> Option<usize> {
        let (crs, [l, b, r, t], _) = &self.scenes[scene];
        let (sx, sy) = CrsModel::WEB_MERCATOR
            .transformer_to(crs)
            .point(x, y)
            .ok()?;
        let col = ((sx - l) * f64::from(SIDE) / (r - l)).floor() as i32;
        let row = ((t - sy) * f64::from(SIDE) / (t - b)).floor() as i32;
        ((0..SIDE as i32).contains(&col) && (0..SIDE as i32).contains(&row))
            .then_some((row * SIDE as i32 + col) as usize)
    }
}

/// Values below 25 have an invalid square root. Clipping deliberately produces
/// tied keys for different output values, so the scene index affects winners.
fn ranked_best(maximize: bool) -> CompositeOp {
    let key = Expr::clamp(
        Expr::sqrt(Expr::sub(Expr::band(0), Expr::constant(25.))),
        1.,
        3.,
    );
    CompositeOp::BestByKey {
        key_expr: Program::compile(&key).unwrap(),
        maximize,
    }
}
fn render(f: &Fixture, seed: u64, order: [usize; 3], op: CompositeOp) -> Vec<u32> {
    let mut net = SimNet::new(seed, 3, 29);
    let mut engine = Engine::new(Config {
        arena_bytes: ARENA,
        ..cold_block_config()
    });
    let scenes: Vec<_> = order
        .iter()
        .map(|&i| {
            net.add_source(IDS[i], f.scenes[i].2.clone(), "v1");
            MosaicScene {
                inputs: vec![InputBinding::fixed(IDS[i], 0, 0)],
                bounds: None,
            }
        })
        .collect();
    let painter = op.prunable();
    let submit = |e: &mut Engine| {
        e.submit_composite(
            scenes.clone(),
            f.camera,
            Program::compile(&Expr::band(0)).unwrap(),
            op.clone(),
            false,
            false,
            None,
        )
    };
    if seed == 197 {
        engine.submit_probe(&IDS);
        net.drive(&mut engine, |_, a| panic!("metadata emitted {a:?}"))
            .unwrap();
        net.truncate_once = true;
        submit(&mut engine);
        let err = net
            .drive(&mut engine, |e, a| {
                match a {
                    Action::NativeStrip { token, .. } | Action::Emit { token, .. } => {
                        e.release(token)
                    }
                    _ => {}
                }
                Ok(())
            })
            .expect_err("a short 206 must fail before publishing a complete composite");
        assert!(!net.truncate_once && err.contains("query failed"), "{err}");
    }
    submit(&mut engine);
    let mut scene_tiles = BTreeMap::new();
    let mut layers = BTreeMap::new();
    let mut patch = vec![None; (SIDE * SIDE) as usize];
    let stats = net
        .drive(&mut engine, |e, a| {
            match a {
                Action::PlannedGeometry(meshes) => {
                    for (scene, mesh) in meshes {
                        scene_tiles.insert(mesh.tile.tile_id, scene);
                    }
                }
                Action::NativeStrip {
                    tile_id,
                    tx,
                    ty,
                    row_start,
                    row_count,
                    tile_w,
                    data,
                    token,
                    format,
                    ..
                } => {
                    assert_eq!((tx, ty, tile_w, format), (0, 0, SIDE, PixelFormat::R32ui));
                    let layer = layers
                        .entry(scene_tiles[&tile_id])
                        .or_insert_with(|| vec![0; (SIDE * SIDE) as usize]);
                    let start = (row_start * SIDE) as usize;
                    let slice = &mut layer[start..start + (row_count * tile_w) as usize];
                    for (dst, w) in slice.iter_mut().zip(data.chunks_exact(4)) {
                        *dst = u32::from_le_bytes(w.try_into().unwrap());
                    }
                    e.release(token);
                }
                Action::Emit {
                    rect, data, token, ..
                } => {
                    for (i, w) in data.chunks_exact(4).enumerate() {
                        let idx = (rect.y0 as usize + i / rect.width() as usize) * SIDE as usize
                            + rect.x0 as usize
                            + i % rect.width() as usize;
                        assert!(
                            patch[idx]
                                .replace(u32::from_le_bytes(w.try_into().unwrap()))
                                .is_none()
                        );
                    }
                    e.release(token);
                }
                other => panic!("unexpected output {other:?}"),
            }
            Ok(())
        })
        .unwrap();
    assert!(stats.peak_arena_bytes <= ARENA);
    assert_eq!(stats.min_sim.unwrap().predicted_refetches, 0);
    if !painter {
        if seed != 197 {
            let sim = stats.min_sim.unwrap();
            assert_eq!(u64::from(stats.blocks_fetched), sim.unique_blocks as u64);
            assert_eq!(stats.issued_block_bytes, sim.total_compressed_bytes);
        }
        assert!(!stats.native.frontier_installed);
        assert_eq!(
            (
                stats.native.skip_units_calls,
                stats.native.exclude_occluded_calls
            ),
            (0, 0)
        );
        assert_eq!(stats.native.resident_tiles_skipped, 0);
        assert!(!stats.native.mosaic_needs_draw_floor && !stats.native.filter_donors_omitted);
    }
    let mut output = Vec::new();
    for y in 0..SIDE {
        for x in 0..SIDE {
            let (mx, my) = f.center(x, y);
            let input: Vec<_> = order
                .iter()
                .filter_map(|&t| {
                    let idx = f.pixel(t, mx, my)? as u32;
                    let v = sample(t, idx % SIDE, idx / SIDE);
                    (v != MISS).then_some(f32::from(v))
                })
                .collect();
            let want = match op {
                CompositeOp::BestByKey {
                    ref key_expr,
                    maximize,
                } if key_expr.num_inputs() != 0 => input
                    .iter()
                    .copied()
                    .filter(|&v| v >= 25.)
                    .enumerate()
                    .max_by(|(ia, a), (ib, b)| {
                        let key = |v: f32| (v - 25.).sqrt().clamp(1., 3.);
                        let rank = key(*a).total_cmp(&key(*b));
                        (if maximize { rank } else { rank.reverse() }).then(ia.cmp(ib))
                    })
                    .map(|(_, v)| v),
                CompositeOp::FirstValid | CompositeOp::BestByKey { .. } => input.last().copied(),
                CompositeOp::Mean => (!input.is_empty()).then(|| {
                    (input.iter().map(|&v| f64::from(v)).sum::<f64>() / input.len() as f64) as f32
                }),
                CompositeOp::Min => input.iter().copied().reduce(f32::min),
                CompositeOp::Max => input.iter().copied().reduce(f32::max),
                CompositeOp::Median | CompositeOp::Percentile(_) => {
                    (!input.is_empty()).then(|| {
                        let mut sorted = input.clone();
                        sorted.sort_by(f32::total_cmp);
                        let n = sorted.len();
                        if let CompositeOp::Percentile(q) = op {
                            let h = (n - 1) as f64 * f64::from(q);
                            let a = f64::from(sorted[h.floor() as usize]);
                            let b = f64::from(sorted[h.ceil() as usize]);
                            (a + h.fract() * (b - a)) as f32
                        } else {
                            ((f64::from(sorted[(n - 1) / 2]) + f64::from(sorted[n / 2])) / 2.0)
                                as f32
                        }
                    })
                }
                CompositeOp::Count => (!input.is_empty()).then_some(input.len() as f32),
            }
            .map_or(0, r32ui::encode);
            let i = (y * SIDE + x) as usize;
            let got = if painter {
                layers
                    .iter()
                    .rev()
                    .find_map(|(&scene, tile)| {
                        let idx = f.pixel(order[scene], mx, my)?;
                        (tile[idx] != 0).then_some(tile[idx])
                    })
                    .unwrap_or(0)
            } else if !layers.is_empty() {
                layers[&0][i]
            } else {
                patch[i].expect("missing viewport patch")
            };
            assert_eq!(got, want, "{op:?} seed {seed} at ({x},{y})");
            if (x + 3 * y) % 29 == 0 {
                let h = engine.inspect_point_3857(mx, my);
                let word = h
                    .filter(|p| p.valid)
                    .map_or(0, |p| r32ui::encode(p.value as f32));
                assert_eq!(word, got, "readout {op:?} at ({x},{y})");
            }
            output.push(got);
        }
    }
    output
}

#[test]
fn native_and_cross_utm_reductions_match_oracle_across_network_seeds() {
    let best = CompositeOp::BestByKey {
        key_expr: Program::compile(&Expr::constant(0.)).unwrap(),
        maximize: true,
    };
    for mixed in [false, true] {
        let f = Fixture::new(mixed);
        let mut painter = Vec::new();
        for op in [
            CompositeOp::FirstValid,
            best.clone(),
            ranked_best(true),
            ranked_best(false),
            CompositeOp::Min,
            CompositeOp::Max,
            CompositeOp::Count,
            CompositeOp::Mean,
        ] {
            let reference = render(&f, 0, [0, 1, 2], op.clone());
            if op.prunable() {
                painter = reference.clone();
            }
            if matches!(&op, CompositeOp::BestByKey {key_expr,..} if key_expr.num_inputs()==0) {
                assert_eq!(reference, painter);
            }
            for seed in 1..256 {
                assert_eq!(render(&f, seed, [0, 1, 2], op.clone()), reference);
            }
            let permuted = render(&f, 197, [2, 0, 1], op.clone());
            if matches!(
                op,
                CompositeOp::Min | CompositeOp::Max | CompositeOp::Count | CompositeOp::Mean
            ) {
                assert_eq!(reference, permuted);
            } else {
                assert_ne!(reference, permuted);
            }
        }
    }
}

fn order_statistics() -> [(&'static str, CompositeOp); 7] {
    [
        ("median", CompositeOp::Median),
        ("p0", CompositeOp::Percentile(0.)),
        ("p25", CompositeOp::Percentile(0.25)),
        ("p50", CompositeOp::Percentile(0.5)),
        ("p75", CompositeOp::Percentile(0.75)),
        ("p90", CompositeOp::Percentile(0.9)),
        ("p100", CompositeOp::Percentile(1.)),
    ]
}

#[test]
fn native_and_cross_utm_order_statistics_are_permutation_invariant() {
    for mixed in [false, true] {
        let f = Fixture::new(mixed);
        for (_, op) in order_statistics() {
            let reference = render(&f, 0, [0, 1, 2], op.clone());
            for seed in 0..64 {
                let order = if seed % 2 == 0 { [2, 0, 1] } else { [1, 0, 2] };
                assert_eq!(render(&f, seed, order, op.clone()), reference);
            }
        }
    }
}

#[test]
fn count_reads_only_internal_mask_ranges_and_matches_warm_inspection() {
    use cogzilla_raster::Affine2D;
    use cogzilla_tiff::{
        Compression, MaskBlockLayout, MaskIfdMeta, Predictor,
        fixture::{CogIndexBuilder, IfdMetaBuilder},
    };
    use std::io::Write;

    let (w, h) = (17, 3);
    let camera = Camera3857 {
        bounds: [0., 0., w as f64, h as f64],
        width: w,
        height: h,
    };
    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(33, 1, 2);
    let mut mask_bytes = 0u64;
    let scenes = (0..2u32)
        .map(|t| {
            let id = SourceId(t + 20);
            let bits = if t == 0 { 1 } else { 8 };
            let mut mask = Vec::new();
            for y in 0..h {
                let row: Vec<_> = (0..w)
                    .map(|x| if (x + y + t) % 3 != 0 { 255u8 } else { 0 })
                    .collect();
                if bits == 8 {
                    mask.extend(row);
                } else {
                    for group in row.chunks(8) {
                        mask.push(
                            group
                                .iter()
                                .enumerate()
                                .fold(0u8, |bits, (i, v)| bits | (u8::from(*v != 0) << (7 - i))),
                        );
                    }
                }
            }
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
            encoder.write_all(&mask).unwrap();
            let blob = encoder.finish().unwrap();
            mask_bytes += blob.len() as u64;
            let mut ifd = IfdMetaBuilder::new(w, h)
                .tile_size(w, h)
                .sample_type(rg_core::SampleType::Uint16)
                .pixel_to_crs(Affine2D {
                    a: 1.,
                    b: 0.,
                    c: 0.,
                    d: 0.,
                    e: -1.,
                    f: h as f64,
                })
                // Reading the image body would go well beyond the simulated file and fail.
                .offsets_and_counts(vec![8192], vec![115])
                .build();
            ifd.mask_ifd = Some(Box::new(MaskIfdMeta {
                width: w,
                height: h,
                tile_width: w,
                tile_height: h,
                tiles_across: 1,
                tiles_down: 1,
                bits_per_sample: bits,
                compression: Compression::Deflate,
                predictor: Predictor::None,
                is_stripped: false,
                layout: MaskBlockLayout {
                    tile_width: w,
                    tile_height: h,
                    predictor: Predictor::None,
                    compression: Compression::Deflate,
                    bits_per_sample: bits,
                },
                tile_offsets: Box::new([128]),
                tile_byte_counts: Box::new([blob.len() as u32]),
            }));
            let cog = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
            engine.register_source_index(id, cog);
            let mut file = vec![0; 128];
            file.extend(blob);
            net.add_source(id, file, "mask");
            MosaicScene {
                inputs: vec![InputBinding::fixed(id, 0, 0)],
                bounds: None,
            }
        })
        .collect();
    engine.submit_composite(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Count,
        false,
        false,
        None,
    );
    let mut words = vec![0; (w * h) as usize];
    let stats = net
        .drive(&mut engine, |e, a| {
            match a {
                Action::PlannedGeometry(_) => {}
                Action::NativeStrip {
                    row_start,
                    data,
                    token,
                    ..
                } => {
                    for (i, word) in data.chunks_exact(4).enumerate() {
                        words[(row_start * w) as usize + i] =
                            u32::from_le_bytes(word.try_into().unwrap());
                    }
                    e.release(token);
                }
                other => panic!("unexpected {other:?}"),
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.bytes_ingested_blocks, mask_bytes);
    assert_eq!(stats.http_block_fetches, 2);
    for y in 0..h {
        for x in 0..w {
            let want = r32ui::encode((0..2).filter(|t| (x + y + t) % 3 != 0).count() as f32);
            assert_eq!(words[(y * w + x) as usize], want);
            let p = engine
                .inspect_point_3857(x as f64 + 0.5, (h - y) as f64 - 0.5)
                .expect("warm mask readout");
            assert_eq!(r32ui::encode(p.value as f32), want);
        }
    }
}

/// Emit both the source COGs and the actual engine words for the independent GDAL/Python oracle.
#[test]
#[ignore = "invoked by tools/oracle/composite.py with a temporary output directory"]
fn export_composite_oracle() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("RASTERGEIST_ORACLE_DIR").expect("oracle output directory"),
    );
    for (mixed, label) in [(false, "native"), (true, "cross_utm")] {
        let f = Fixture::new(mixed);
        let path = dir.join(label);
        std::fs::create_dir(&path).unwrap();
        let grid = serde_json::json!({"bounds":f.camera.bounds, "width":SIDE,"height":SIDE});
        std::fs::write(path.join("grid.json"), serde_json::to_vec(&grid).unwrap()).unwrap();
        for (t, (_, _, bytes)) in f.scenes.iter().enumerate() {
            std::fs::write(path.join(format!("scene-{t}.tif")), bytes).unwrap();
        }
        let best = CompositeOp::BestByKey {
            key_expr: Program::compile(&Expr::constant(0.)).unwrap(),
            maximize: true,
        };
        for (name, op) in [
            ("first_valid", CompositeOp::FirstValid),
            ("best", best),
            ("min", CompositeOp::Min),
            ("max", CompositeOp::Max),
            ("mean", CompositeOp::Mean),
            ("count", CompositeOp::Count),
            ("best_max", ranked_best(true)),
            ("best_min", ranked_best(false)),
        ]
        .into_iter()
        .chain(order_statistics())
        {
            let words = render(&f, 0, [0, 1, 2], op);
            let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(path.join(format!("{name}.r32ui")), bytes).unwrap();
        }
    }
}

#[test]
fn fetching_point_series_preserves_displayed_composite_readout() {
    let seam = include_bytes!("../../../js/demo/fixtures/seam_3857.tif").to_vec();
    let mut net = SimNet::new(41, 7, 131);
    let mut engine = Engine::new(Config::default());
    for id in [1, 2, 3] {
        net.add_source(SourceId(id), seam.clone(), "v1");
    }
    let camera = Camera3857 {
        bounds: [1000., 1936., 1064., 2000.],
        width: 64,
        height: 64,
    };
    let count_scenes = vec![
        MosaicScene {
            inputs: vec![InputBinding::auto(SourceId(1), 0)],
            bounds: None,
        },
        MosaicScene {
            inputs: vec![InputBinding::auto(SourceId(2), 0)],
            bounds: None,
        },
    ];
    let prog = Program::compile(&Expr::band(0)).unwrap();
    engine.submit_composite(
        count_scenes,
        camera,
        prog.clone(),
        CompositeOp::Count,
        false,
        false,
        None,
    );
    net.drive(&mut engine, |e, a| {
        if let Action::NativeStrip { token, .. } | Action::Emit { token, .. } = a {
            e.release(token);
        }
        Ok(())
    })
    .unwrap();
    let before = engine
        .inspect_point_3857(1020.5, 1980.5)
        .expect("displayed two-scene Count readout");
    assert!(before.valid);
    assert_eq!(before.value, 2.0);

    // Fetching PointSeries on a different single scene supersedes network work
    // but must NOT overwrite the displayed composite readout state.
    let drill_scenes = vec![MosaicScene {
        inputs: vec![InputBinding::auto(SourceId(3), 0)],
        bounds: None,
    }];
    engine.submit_point_series(
        drill_scenes,
        1020.5,
        1980.5,
        rg_exec::SeriesLevel::Finest,
        prog,
    );
    let drill_stats = net.drive(&mut engine, |_, _| Ok(())).unwrap();
    let samples = drill_stats.series.expect("point series samples");
    assert_eq!(samples.len(), 1);
    assert!(samples[0].valid);
    assert_eq!(samples[0].value, 59.0);

    let after = engine
        .inspect_point_3857(1020.5, 1980.5)
        .expect("displayed Count readout preserved after fetching drill");
    assert!(after.valid);
    assert_eq!(after.value, 2.0);
}

#[test]
fn forced_1x1_viewport_min_matches_inspect_point_without_cap_rounding() {
    let seam = include_bytes!("../../../js/demo/fixtures/seam_3857.tif").to_vec();
    let mut net = SimNet::new(53, 11, 97);
    let mut engine = Engine::new(Config::default());
    net.add_source(SourceId(1), seam, "v1");
    let cx = 1019.9999999999_f64;
    let cy = 1980.5_f64;
    let camera = Camera3857 {
        bounds: [cx - 0.5, cy - 0.5, cx + 0.5, cy + 0.5],
        width: 1,
        height: 1,
    };
    let scenes = vec![MosaicScene {
        inputs: vec![InputBinding::auto(SourceId(1), 0)],
        bounds: None,
    }];
    engine.submit_composite(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Min,
        true,
        false,
        None,
    );
    let mut emitted_word = None;
    net.drive(&mut engine, |e, a| {
        match a {
            Action::Emit { data, token, .. } => {
                assert_eq!(data.len(), 4);
                emitted_word = Some(u32::from_le_bytes(data[..4].try_into().unwrap()));
                e.release(token);
            }
            Action::NativeStrip { token, .. } => e.release(token),
            _ => {}
        }
        Ok(())
    })
    .unwrap();
    let word = emitted_word.expect("1x1 viewport Min emitted R32UI word");
    let hit = engine
        .inspect_point_3857(cx, cy)
        .expect("warm inspect_point_3857 at 1019.9999999999, 1980.5");
    assert!(hit.valid);
    assert_eq!(hit.value, 58.0);
    assert_eq!(word, r32ui::encode(58.0));
    assert_eq!(word, r32ui::encode(hit.value as f32));
}

#[test]
fn uncalibrated_first_valid_with_force_viewport_emits_viewport_fragment() {
    let seam = include_bytes!("../../../js/demo/fixtures/seam_3857.tif").to_vec();
    let mut net = SimNet::new(54, 11, 97);
    let mut engine = Engine::new(Config::default());
    net.add_source(SourceId(1), seam, "v1");
    let camera = Camera3857 {
        bounds: [0.0, 0.0, 2000.0, 2000.0],
        width: 16,
        height: 16,
    };
    let scenes = vec![MosaicScene {
        inputs: vec![InputBinding::auto(SourceId(1), 0)],
        bounds: None,
    }];
    engine.submit_composite(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::FirstValid,
        true,
        false,
        None,
    );
    let mut emitted_samples = 0usize;
    let mut native_strips = 0usize;
    net.drive(&mut engine, |e, a| {
        match a {
            Action::Emit {
                rect, data, token, ..
            } => {
                assert_eq!(rect.width() * rect.height() * 4, data.len() as u32);
                emitted_samples += data.len() / 4;
                e.release(token);
            }
            Action::NativeStrip { token, .. } => {
                native_strips += 1;
                e.release(token);
            }
            _ => {}
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(
        native_strips, 0,
        "force_viewport must not emit native strips"
    );
    assert_eq!(
        emitted_samples,
        16 * 16,
        "16x16 forced viewport FirstValid must emit 256 samples"
    );
}

#[test]
fn internal_mask_ifd_enforced_across_all_composite_reductions_and_expressions() {
    use cogzilla_raster::Affine2D;
    use cogzilla_tiff::{
        Compression, MaskBlockLayout, MaskIfdMeta, Predictor,
        fixture::{CogIndexBuilder, IfdMetaBuilder},
    };
    use std::io::Write;

    let (w, h) = (64u32, 64u32);
    let camera = Camera3857 {
        bounds: [0., 0., f64::from(w), f64::from(h)],
        width: w,
        height: h,
    };

    // Data tile: 64x64 UInt16, every pixel = 7, nodata = None.
    let raw_data: Vec<u8> = (0..(w * h)).flat_map(|_| 7u16.to_le_bytes()).collect();
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(&raw_data).unwrap();
    let data_blob = enc.finish().unwrap();

    // 1-bit internal mask: checkerboard (x + y) % 2 == 0 => exactly 2,048 valid pixels.
    let mut raw_mask = Vec::new();
    for y in 0..h {
        let row: Vec<u8> = (0..w)
            .map(|x| if (x + y) % 2 == 0 { 255 } else { 0 })
            .collect();
        for group in row.chunks(8) {
            raw_mask.push(
                group
                    .iter()
                    .enumerate()
                    .fold(0u8, |bits, (i, v)| bits | (u8::from(*v != 0) << (7 - i))),
            );
        }
    }
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(&raw_mask).unwrap();
    let mask_blob = enc.finish().unwrap();

    let data_off = 128u64;
    let mask_off = data_off + data_blob.len() as u64;
    let mut file = vec![0u8; data_off as usize];
    file.extend_from_slice(&data_blob);
    file.extend_from_slice(&mask_blob);

    let make_masked_cog = |sparse_mask: bool| {
        let mut ifd = IfdMetaBuilder::new(w, h)
            .tile_size(w, h)
            .sample_type(rg_core::SampleType::Uint16)
            .pixel_to_crs(Affine2D {
                a: 1.,
                b: 0.,
                c: 0.,
                d: 0.,
                e: -1.,
                f: f64::from(h),
            })
            .offsets_and_counts(vec![data_off], vec![data_blob.len() as u32])
            .build();
        ifd.compression = Compression::Deflate;
        ifd.mask_ifd = Some(Box::new(MaskIfdMeta {
            width: w,
            height: h,
            tile_width: w,
            tile_height: h,
            tiles_across: 1,
            tiles_down: 1,
            bits_per_sample: 1,
            compression: Compression::Deflate,
            predictor: Predictor::None,
            is_stripped: false,
            layout: MaskBlockLayout {
                tile_width: w,
                tile_height: h,
                predictor: Predictor::None,
                compression: Compression::Deflate,
                bits_per_sample: 1,
            },
            tile_offsets: Box::new([if sparse_mask { 0 } else { mask_off }]),
            tile_byte_counts: Box::new([if sparse_mask {
                0
            } else {
                mask_blob.len() as u32
            }]),
        }));
        CogIndexBuilder::from_ifd(ifd).epsg(3857).build()
    };

    let make_dense_cog = |val: u16| {
        let raw: Vec<u8> = (0..(w * h)).flat_map(|_| val.to_le_bytes()).collect();
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(&raw).unwrap();
        let blob = enc.finish().unwrap();
        let mut bytes = vec![0u8; 128];
        bytes.extend_from_slice(&blob);
        let mut ifd = IfdMetaBuilder::new(w, h)
            .tile_size(w, h)
            .sample_type(rg_core::SampleType::Uint16)
            .pixel_to_crs(Affine2D {
                a: 1.,
                b: 0.,
                c: 0.,
                d: 0.,
                e: -1.,
                f: f64::from(h),
            })
            .offsets_and_counts(vec![128], vec![blob.len() as u32])
            .build();
        ifd.compression = Compression::Deflate;
        (CogIndexBuilder::from_ifd(ifd).epsg(3857).build(), bytes)
    };

    let run =
        |expr: &Expr, op: CompositeOp, force_viewport: bool, key_first: bool, sparse_mask: bool| {
            let id = SourceId(91);
            let mut engine = Engine::new(Config {
                key_first,
                ..Default::default()
            });
            let mut net = SimNet::new(71, 2, 13);
            engine.register_source_index(id, make_masked_cog(sparse_mask));
            net.add_source(id, file.clone(), "v1");
            let scenes = vec![MosaicScene {
                inputs: vec![InputBinding::fixed(id, 0, 0)],
                bounds: None,
            }];
            engine.submit_composite(
                scenes,
                camera,
                Program::compile(expr).unwrap(),
                op,
                force_viewport,
                false,
                None,
            );
            let mut words = vec![0u32; (w * h) as usize];
            let stats = net
                .drive(&mut engine, |e, a| {
                    match a {
                        Action::PlannedGeometry(_) => {}
                        Action::NativeStrip {
                            row_start,
                            data,
                            token,
                            ..
                        } => {
                            for (i, word) in data.chunks_exact(4).enumerate() {
                                words[(row_start * w) as usize + i] =
                                    u32::from_le_bytes(word.try_into().unwrap());
                            }
                            e.release(token);
                        }
                        Action::Emit {
                            rect, data, token, ..
                        } => {
                            for (i, word) in data.chunks_exact(4).enumerate() {
                                let px = rect.x0 + (i as u32 % rect.width());
                                let py = rect.y0 + (i as u32 / rect.width());
                                words[(py * w + px) as usize] =
                                    u32::from_le_bytes(word.try_into().unwrap());
                            }
                            e.release(token);
                        }
                        other => panic!("unexpected action {other:?}"),
                    }
                    Ok(())
                })
                .unwrap();
            (words, stats, engine)
        };

    let check_checkerboard =
        |words: &[u32], engine: &mut Engine, valid_val: f32, invalid_val: Option<f32>| {
            let mut valid_count = 0usize;
            let mut invalid_count = 0usize;
            let want_valid = r32ui::encode(valid_val);
            let want_invalid = invalid_val.map_or(r32ui::NODATA, r32ui::encode);
            for y in 0..h {
                for x in 0..w {
                    let got = words[(y * w + x) as usize];
                    if (x + y) % 2 == 0 {
                        assert_eq!(got, want_valid, "valid pixel ({x},{y})");
                        valid_count += 1;
                    } else {
                        assert_eq!(got, want_invalid, "masked pixel ({x},{y})");
                        invalid_count += 1;
                    }
                }
            }
            assert_eq!(valid_count, 2048);
            assert_eq!(invalid_count, 2048);

            // Verify warm point inspection matches rendered output on both valid & masked pixels.
            for (x, y) in [(0u32, 0u32), (1, 0), (10, 10), (10, 11), (63, 63), (62, 63)] {
                let p = engine
                    .inspect_point_3857(f64::from(x) + 0.5, f64::from(h - y) - 0.5)
                    .expect("warm composite inspection");
                let want = if (x + y) % 2 == 0 {
                    Some(valid_val)
                } else {
                    invalid_val
                };
                match want {
                    Some(v) => {
                        assert!(p.valid, "expected valid inspection at ({x},{y})");
                        assert_eq!(p.value as f32, v, "inspection value at ({x},{y})");
                    }
                    None => {
                        assert!(!p.valid, "expected invalid inspection at ({x},{y})");
                    }
                }
            }
        };

    // 1. Count(b0) -> 2,048 valid pixels with count 1 (mask-only fast path)
    for force_viewport in [false, true] {
        let (words, stats, mut engine) = run(
            &Expr::band(0),
            CompositeOp::Count,
            force_viewport,
            false,
            false,
        );
        assert_eq!(
            stats.http_block_fetches, 1,
            "Count(b0) must only fetch mask"
        );
        assert_eq!(stats.bytes_ingested_blocks, mask_blob.len() as u64);
        check_checkerboard(&words, &mut engine, 1.0, None);
    }

    // 2. Count(b0 + 1) -> 2,048 valid pixels with count 1 (NOT 4,096!)
    let b0_plus_1 = Expr::add(Expr::band(0), Expr::constant(1.));
    for force_viewport in [false, true] {
        let (words, _stats, mut engine) =
            run(&b0_plus_1, CompositeOp::Count, force_viewport, false, false);
        check_checkerboard(&words, &mut engine, 1.0, None);
    }

    // 3. Mean(b0 + 1) -> 2,048 valid pixels with value 8.0, 2,048 NODATA
    for force_viewport in [false, true] {
        let (words, _stats, mut engine) =
            run(&b0_plus_1, CompositeOp::Mean, force_viewport, false, false);
        check_checkerboard(&words, &mut engine, 8.0, None);
    }

    // 4. BestByKey (native & warped, with key_first enabled) -> 2,048 valid = 7.0, 2,048 NODATA
    for force_viewport in [false, true] {
        let op = CompositeOp::BestByKey {
            key_expr: Program::compile(&Expr::band(0)).unwrap(),
            maximize: true,
        };
        let (words, _stats, mut engine) = run(&Expr::band(0), op, force_viewport, true, false);
        check_checkerboard(&words, &mut engine, 7.0, None);
    }

    // 4b. Multi-scene BestByKey with key_first enabled where key (b0) carries the 1-bit internal
    // mask and value (b1) is dense (value=7 on scene 0, value=11 on scene 1, scene 0 has higher key).
    for force_viewport in [false, true] {
        let mut engine = Engine::new(Config {
            key_first: true,
            ..Default::default()
        });
        let mut net = SimNet::new(73, 2, 13);
        let (val0_cog, val0_bytes) = make_dense_cog(7);
        let (val1_cog, val1_bytes) = make_dense_cog(11);
        engine.register_source_index(SourceId(101), make_masked_cog(false));
        engine.register_source_index(SourceId(102), val0_cog);
        engine.register_source_index(SourceId(103), make_masked_cog(false));
        engine.register_source_index(SourceId(104), val1_cog);
        net.add_source(SourceId(101), file.clone(), "v1");
        net.add_source(SourceId(102), val0_bytes, "v1");
        net.add_source(SourceId(103), file.clone(), "v1");
        net.add_source(SourceId(104), val1_bytes, "v1");
        let scenes = vec![
            MosaicScene {
                inputs: vec![
                    InputBinding::fixed(SourceId(101), 0, 0),
                    InputBinding::fixed(SourceId(102), 0, 0),
                ],
                bounds: None,
            },
            MosaicScene {
                inputs: vec![
                    InputBinding::fixed(SourceId(103), 0, 0),
                    InputBinding::fixed(SourceId(104), 0, 0),
                ],
                bounds: None,
            },
        ];
        // Scene 0 key = b0 + 10 (17), Scene 1 key = b0 (7) -> scene 0 wins all 2,048 unmasked pixels!
        let op = CompositeOp::BestByKey {
            key_expr: Program::compile(&Expr::band(0)).unwrap(),
            maximize: true,
        };
        engine.submit_composite_calibrated(
            scenes,
            camera,
            Program::compile(&Expr::band(1)).unwrap(),
            op,
            force_viewport,
            false,
            None,
            Vec::new(),
            vec![
                Program::compile(&Expr::add(Expr::band(0), Expr::constant(10.))).unwrap(),
                Program::compile(&Expr::band(0)).unwrap(),
            ],
        );
        let mut words = vec![0u32; (w * h) as usize];
        net.drive(&mut engine, |e, a| {
            match a {
                Action::PlannedGeometry(_) => {}
                Action::NativeStrip {
                    row_start,
                    data,
                    token,
                    ..
                } => {
                    for (i, word) in data.chunks_exact(4).enumerate() {
                        words[(row_start * w) as usize + i] =
                            u32::from_le_bytes(word.try_into().unwrap());
                    }
                    e.release(token);
                }
                Action::Emit {
                    rect, data, token, ..
                } => {
                    for (i, word) in data.chunks_exact(4).enumerate() {
                        let px = rect.x0 + (i as u32 % rect.width());
                        let py = rect.y0 + (i as u32 / rect.width());
                        words[(py * w + px) as usize] =
                            u32::from_le_bytes(word.try_into().unwrap());
                    }
                    e.release(token);
                }
                other => panic!("unexpected action {other:?}"),
            }
            Ok(())
        })
        .unwrap();
        check_checkerboard(&words, &mut engine, 7.0, None);
    }

    // 5. where(isvalid(b0), b0, 99) -> 2,048 pixels = 7.0, 2,048 pixels = 99.0!
    let where_expr = Expr::select(
        Expr::is_valid(Expr::band(0)),
        Expr::band(0),
        Expr::constant(99.),
    );
    for force_viewport in [false, true] {
        let (words, _stats, mut engine) =
            run(&where_expr, CompositeOp::Mean, force_viewport, false, false);
        check_checkerboard(&words, &mut engine, 7.0, Some(99.0));
    }

    // 6. Sparse all-zero internal mask tile drops the Value dep without fetching data.
    for force_viewport in [false, true] {
        let (words, stats, _engine) =
            run(&b0_plus_1, CompositeOp::Mean, force_viewport, false, true);
        assert_eq!(
            stats.http_block_fetches, 0,
            "sparse mask must skip data fetch"
        );
        assert!(words.iter().all(|&word| word == r32ui::NODATA));
    }
}
