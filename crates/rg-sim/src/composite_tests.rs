//! Pixel-oracle comparisons under network reordering. The independent sampler
//! transforms each destination pixel center to its input raster, then applies
//! the reduction directly to the fixture formula in submitted scene order.
use super::*;
use cogzilla_proj::CrsModel;
use cogzilla_tiff::geotiff::*;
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
        let merc = CrsModel::Epsg3857;
        let (cx, cy) = CrsModel::Geographic
            .transform_point(&merc, -120., 37.)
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
                let crs = CrsModel::from_epsg(epsg).unwrap();
                let (x, y) = merc.transform_point(&crs, cx, cy).unwrap();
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
        let (sx, sy) = CrsModel::Epsg3857.transform_point(crs, x, y)?;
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
        ..Default::default()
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

/// Six independently addressed 10 m value bands, with 10 m or 20 m quality
/// bands. Two scenes tie everywhere except the right half, where scene zero
/// wins. The final key pixel is invalid for every scene.
#[test]
fn key_first_skips_only_losing_values_across_delivery_orders() {
    use cogzilla_raster::Affine2D;
    use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
    let camera = Camera3857 {
        bounds: [0., 0., 160., 160.],
        width: 16,
        height: 16,
    };
    for key_side in [16u32, 8] {
        for seed in [7, 17, 123, 1093, 7751] {
            let render = |key_first, uncertain_scenes| {
                let mut engine = Engine::new(Config {
                    key_first,
                    ..Default::default()
                });
                let mut net = SimNet::new(seed, 3, 31);
                let mut scenes = Vec::new();
                for t in 0..6 {
                    let mut inputs = Vec::new();
                    for key in [false, true] {
                        let id = SourceId(2 * t + u32::from(key) + 1);
                        let n = if key { key_side } else { 16 };
                        let mut data = Vec::new();
                        for y in 0..n {
                            for x in 0..n {
                                if key {
                                    data.push(if x + 1 == n && y + 1 == n {
                                        255
                                    } else if t == 0 && x >= n / 2 {
                                        9
                                    } else if t <= 1 {
                                        7
                                    } else {
                                        3
                                    });
                                } else {
                                    data.extend_from_slice(
                                        &((t * 1000 + y * n + x) as u16).to_le_bytes(),
                                    );
                                }
                            }
                        }
                        let step = 160. / f64::from(n);
                        let ifd = IfdMetaBuilder::new(n, n)
                            .tile_size(n, n)
                            .sample_type(if key {
                                rg_core::SampleType::Uint8
                            } else {
                                rg_core::SampleType::Uint16
                            })
                            .pixel_to_crs(Affine2D {
                                a: step,
                                b: 0.,
                                c: 0.,
                                d: 0.,
                                e: -step,
                                f: 160.,
                            })
                            .offsets_and_counts(vec![128], vec![data.len() as u32])
                            .build();
                        let mut cog = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
                        if key {
                            cog.nodata_f64 = Some(255.);
                        }
                        if !key && t < uncertain_scenes {
                            cog.nodata_f64 = Some(1000.);
                        }
                        engine.register_source_index(id, cog);
                        let mut file = vec![0; 128];
                        file.extend(data);
                        net.add_source(id, file, "v1");
                        inputs.push(InputBinding::fixed(id, 0, 0));
                    }
                    scenes.push(MosaicScene {
                        inputs,
                        bounds: None,
                    });
                }
                let calibrated = seed == 123;
                let key_program = Program::compile(&Expr::band(1)).unwrap();
                let value_program = Program::compile(&Expr::band(0)).unwrap();
                engine.submit_composite_calibrated(
                    scenes,
                    camera,
                    value_program,
                    CompositeOp::BestByKey {
                        key_expr: key_program,
                        maximize: !calibrated,
                    },
                    key_side == 8,
                    false,
                    None,
                    if calibrated {
                        (0..6)
                            .map(|t| {
                                Program::compile(&Expr::band_scaled(0, 0.5, t as f32)).unwrap()
                            })
                            .collect()
                    } else {
                        Vec::new()
                    },
                    if calibrated {
                        // The last key overflows from a valid integer. Its mask
                        // alone cannot establish either a winner or a contributor.
                        (0..6)
                            .map(|t| {
                                Program::compile(&Expr::band_scaled(
                                    1,
                                    if t == 5 { f32::MAX } else { -1. },
                                    0.,
                                ))
                                .unwrap()
                            })
                            .collect()
                    } else {
                        Vec::new()
                    },
                );
                let mut raster = vec![u32::MAX; 256];
                let stats = net
                    .drive(&mut engine, |e, a| {
                        let (x, y, w, bytes, token) = match a {
                            Action::NativeStrip {
                                row_start,
                                tile_w,
                                data,
                                token,
                                ..
                            } => (0, row_start, tile_w, data.to_vec(), token),
                            Action::Emit {
                                rect, data, token, ..
                            } => (rect.x0, rect.y0, rect.width(), data, token),
                            Action::PlannedGeometry(_) => return Ok(()),
                            a => panic!("unexpected {a:?}"),
                        };
                        for (i, v) in bytes.chunks_exact(4).enumerate() {
                            raster[(y as usize + i / w as usize) * 16
                                + x as usize
                                + i % w as usize] = u32::from_le_bytes(v.try_into().unwrap());
                        }
                        e.release(token);
                        Ok(())
                    })
                    .unwrap();
                let readout: Vec<_> = (0..256)
                    .map(|i| {
                        let p = engine
                            .inspect_point_3857(
                                (i % 16) as f64 * 10. + 5.,
                                155. - (i / 16) as f64 * 10.,
                            )
                            .unwrap();
                        if calibrated && uncertain_scenes == 0 && i == 1 {
                            assert_eq!(p.contributors, 5);
                        }
                        assert_eq!(
                            raster[i],
                            if p.valid {
                                r32ui::encode(p.value as f32)
                            } else {
                                0
                            }
                        );
                        (
                            p.valid,
                            p.value.to_bits(),
                            p.raw.to_bits(),
                            p.scene,
                            p.contributors,
                            p.ifd,
                            p.src_x,
                            p.src_y,
                        )
                    })
                    .collect();
                (raster, readout, stats)
            };
            for (nodata, skipped) in [(0, 4), (2, 4), (3, 3), (6, 0)] {
                let (reference, points, baseline) = render(false, nodata);
                let (actual, got, stats) = render(true, nodata);
                assert_eq!(reference, actual);
                assert_eq!(points, got);
                assert_eq!(stats.key_first_value_blocks_skipped, skipped);
                assert_eq!(stats.key_first_bytes_saved, skipped * 512);
                assert_eq!(
                    baseline.bytes_ingested_blocks - stats.bytes_ingested_blocks,
                    skipped * 512
                );
                assert_eq!(
                    baseline.blocks_fetched - stats.blocks_fetched,
                    skipped as u32
                );
            }
        }
    }
}

#[test]
fn key_first_shared_blocks_count_once_across_patches_and_scenes() {
    use cogzilla_raster::Affine2D;
    use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
    let (w, h) = (128u32, 16u32);
    let render = |enabled| {
        let mut e = Engine::new(Config {
            key_first: enabled,
            ..Default::default()
        });
        let mut net = SimNet::new(719, 4, 113);
        // Five scenes reference four key blocks and three physical value blocks.
        // Every source block spans both 64-wide output patches. Scene 0 wins
        // the first patch; scene 1 wins the second. Two scenes share a loser.
        let mut replacement = None;
        for id in [1, 2, 3, 4, 10, 11, 12] {
            let key = id < 10;
            let mut data = Vec::new();
            for i in 0..w * h {
                if key {
                    data.push(match (id, i % w < 64) {
                        (1, true) | (2, false) => 9,
                        _ => 1,
                    });
                } else {
                    data.extend_from_slice(&((id * 100 + i) as u16).to_le_bytes());
                }
            }
            let ifd = IfdMetaBuilder::new(w, h)
                .tile_size(w, h)
                .sample_type(if key {
                    rg_core::SampleType::Uint8
                } else {
                    rg_core::SampleType::Uint16
                })
                .pixel_to_crs(Affine2D {
                    a: 1.,
                    b: 0.,
                    c: 0.,
                    d: 0.,
                    e: -1.,
                    f: h as f64,
                })
                .offsets_and_counts(vec![128], vec![data.len() as u32])
                .build();
            let cog = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
            if id == 12 {
                let mut revised = cog.clone();
                revised.nodata_f64 = Some(1200.);
                replacement = Some(revised);
            }
            e.register_source_index(SourceId(id), cog);
            let mut file = vec![0; 128];
            file.extend(data);
            net.add_source(SourceId(id), file, "v1");
        }
        let scenes = [(10, 1), (11, 2), (10, 3), (12, 4), (12, 4)]
            .into_iter()
            .map(|(v, k)| MosaicScene {
                inputs: vec![
                    InputBinding::fixed(SourceId(v), 0, 0),
                    InputBinding::fixed(SourceId(k), 0, 0),
                ],
                bounds: None,
            })
            .collect();
        e.submit_composite(
            scenes,
            Camera3857 {
                bounds: [0., 0., w as f64, h as f64],
                width: w,
                height: h,
            },
            Program::compile(&Expr::band(0)).unwrap(),
            CompositeOp::BestByKey {
                key_expr: Program::compile(&Expr::band(1)).unwrap(),
                maximize: true,
            },
            true,
            false,
            None,
        );
        let mut pixels = vec![u32::MAX; (w * h) as usize];
        let stats = net
            .drive(&mut e, |e, a| {
                let Action::Emit {
                    rect, data, token, ..
                } = a
                else {
                    panic!("unexpected {a:?}");
                };
                for (row, dst) in
                    (rect.y0..rect.y1).zip(data.chunks_exact(4 * rect.width() as usize))
                {
                    for (col, v) in (rect.x0..rect.x1).zip(dst.chunks_exact(4)) {
                        pixels[(row * w + col) as usize] =
                            u32::from_le_bytes(v.try_into().unwrap());
                    }
                }
                e.release(token);
                Ok(())
            })
            .unwrap();
        assert_eq!(stats.units_emitted, 2);
        for i in 0..w * h {
            let x = i % w;
            let winner = u32::from(x >= 64);
            let expected = (10 + winner) * 100 + i;
            assert_eq!(pixels[i as usize], r32ui::encode(expected as f32));
            if [0, 63, 64, 127].contains(&x) {
                let p = e
                    .inspect_point_3857(x as f64 + 0.5, h as f64 - (i / w) as f64 - 0.5)
                    .unwrap();
                assert_eq!(
                    (
                        p.valid,
                        p.scene,
                        p.contributors,
                        p.value,
                        p.raw,
                        p.src_x,
                        p.src_y
                    ),
                    (true, winner, 5, expected as f64, expected as f64, x, i / w)
                );
            }
        }
        e.register_source_index(SourceId(12), replacement.unwrap());
        assert!(e.inspect_point_3857(0.5, 15.5).is_none());
        stats
    };
    let all = render(false);
    let winners = render(true);
    assert_eq!(all.blocks_fetched, 7);
    assert_eq!(winners.blocks_fetched, 6);
    assert_eq!(winners.key_first_value_blocks_skipped, 1);
    assert_eq!(winners.key_first_bytes_saved, 4096);
    assert_eq!(
        all.bytes_ingested_blocks - winners.bytes_ingested_blocks,
        4096
    );
}

fn ranked_band(
    grid: Camera3857,
    tile: u32,
    sample: GeoTiffSample,
    nodata: Option<&str>,
    pixel: impl Fn(u32, u32) -> f32,
) -> Vec<u8> {
    write_geotiff_with_options(
        &GeoTiffSpec {
            width: grid.width,
            height: grid.height,
            bands: 1,
            sample,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata,
            bbox: grid.bounds,
            epsg: 3857,
        },
        GeoTiffWriteOptions {
            tile_size: Some(tile),
            ..Default::default()
        },
        |out| {
            for y in 0..grid.height {
                for x in 0..grid.width {
                    let value = pixel(x, y);
                    match sample {
                        GeoTiffSample::U8 => out.extend_from_slice(&[value as u8]),
                        GeoTiffSample::U16 => out.extend_from_slice(&(value as u16).to_le_bytes()),
                        GeoTiffSample::F32 => out.extend_from_slice(&value.to_le_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
        },
    )
    .to_vec()
}

fn ranked_band_stats(file: &[u8], tag: &str) -> rg_format::stats::BlockStatsTable {
    let cog = cogzilla_tiff::parse_cog(file).unwrap();
    let stats = rg_index::index_stats(&mut &file[..], &cog, file.len() as u64, tag, 5).unwrap();
    rg_format::stats::BlockStatsTable::parse(stats).unwrap()
}

#[test]
fn key_first_preserves_warm_winner_under_25600_byte_arena() {
    let camera = Camera3857 {
        bounds: [1000., 1936., 1064., 2000.],
        width: 64,
        height: 64,
    };
    let run = |key_first, arena_bytes| {
        let mut engine = Engine::new(Config {
            key_first,
            streaming_band_rows: 32,
            arena_bytes,
            ..Default::default()
        });
        let mut net = SimNet::new(17, 17, 193);
        let mut scenes = Vec::new();
        for scene in 0..3 {
            let mut inputs = Vec::new();
            for key in [false, true] {
                let id = SourceId(2 * scene + u32::from(key));
                let bytes = if key {
                    ranked_band(camera, 32, GeoTiffSample::U8, None, |x, _| {
                        f32::from(x % 32 % 3 == scene)
                    })
                } else {
                    ranked_band(camera, 32, GeoTiffSample::U16, None, |_, _| {
                        (17 + scene) as f32
                    })
                };
                net.add_source(id, bytes, "v1");
                inputs.push(InputBinding::fixed(id, 0, 0));
            }
            scenes.push(MosaicScene {
                inputs,
                bounds: None,
            });
        }
        engine.submit_composite(
            scenes,
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            CompositeOp::BestByKey {
                key_expr: Program::compile(&Expr::band(1)).unwrap(),
                maximize: true,
            },
            false,
            false,
            None,
        );
        let mut word = None;
        net.drive(&mut engine, |e, action| {
            match action {
                Action::NativeStrip {
                    tx: 1,
                    ty: 1,
                    row_start: 0,
                    data,
                    token,
                    ..
                } => {
                    word = Some(u32::from_le_bytes(data[..4].try_into().unwrap()));
                    e.release(token);
                }
                Action::NativeStrip { token, .. } => e.release(token),
                Action::PlannedGeometry(_) => {}
                a => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(word, Some(0x3e080000));
        engine.inspect_point_3857(1032.5, 1967.5)
    };
    let reference = run(false, 25_600).unwrap();
    assert_eq!(
        reference,
        rg_exec::PointInspection {
            valid: true,
            scene: 0,
            raw: 17.,
            value: 17.,
            src_x: 32,
            src_y: 32,
            ifd: 0,
            contributors: 3,
            rgb: None,
            rgba: None
        }
    );
    for budget in (25_600..=65_536).step_by(1024) {
        let control = run(false, budget);
        assert!(control.is_some());
        assert_eq!(run(true, budget), control, "arena {budget}");
    }
}

#[test]
fn key_first_uses_live_value_stats_and_intersects_the_warped_value_footprint() {
    let render = |enabled, float, attach, hole| {
        let mut engine = Engine::new(Config {
            key_first: enabled,
            ..Default::default()
        });
        let mut net = SimNet::new(73, 31, 137);
        let mut scenes = Vec::new();
        let mut ids = Vec::new();
        let mut tables = Vec::new();
        let camera = Camera3857 {
            bounds: [0., 0., 32., 32.],
            width: 32,
            height: 32,
        };
        for t in 0..3 {
            let mut inputs = Vec::new();
            for key in [true, false] {
                let id = SourceId(2 * t + u32::from(!key));
                let n = if key { 16 } else { 32 };
                let grid = Camera3857 {
                    width: n,
                    height: n,
                    bounds: if !key && t == 1 {
                        [16., 0., 48., 32.]
                    } else {
                        camera.bounds
                    },
                };
                let file = if key {
                    ranked_band(grid, n, GeoTiffSample::U8, None, |_, _| {
                        [4., 9., 1.][t as usize]
                    })
                } else {
                    let sample = if float {
                        GeoTiffSample::F32
                    } else {
                        GeoTiffSample::U16
                    };
                    ranked_band(grid, n, sample, (!float).then_some("65535"), |x, y| {
                        if hole && t == 1 && (x, y) == (0, 0) {
                            if float { f32::NAN } else { 65535. }
                        } else {
                            (17 + t) as f32 + if float { 0.25 } else { 0. }
                        }
                    })
                };
                let tag = "\"r2\"";
                if !key && attach {
                    tables.push((id, ranked_band_stats(&file, tag)));
                }
                net.add_source(id, file, tag);
                inputs.push(InputBinding::fixed(id, 0, 0));
                ids.push(id);
            }
            scenes.push(MosaicScene {
                inputs,
                bounds: None,
            });
        }
        engine.submit_probe(&ids);
        net.drive(&mut engine, |_, a| panic!("{a:?}")).unwrap();
        for (id, table) in tables {
            assert!(engine.attach_stats(id, table));
        }
        engine.submit_composite(
            scenes,
            camera,
            Program::compile(&Expr::band(1)).unwrap(),
            CompositeOp::BestByKey {
                key_expr: Program::compile(&Expr::band(0)).unwrap(),
                maximize: true,
            },
            true,
            false,
            None,
        );
        let mut words = vec![];
        let stats = net
            .drive(&mut engine, |e, a| {
                let Action::Emit { data, token, .. } = a else {
                    panic!("{a:?}")
                };
                words.extend(
                    data.chunks_exact(4)
                        .map(|p| u32::from_le_bytes(p.try_into().unwrap())),
                );
                e.release(token);
                Ok(())
            })
            .unwrap();
        let points: Vec<_> = (0..32)
            .map(|x| engine.inspect_point_3857(f64::from(x) + 0.5, 31.5).unwrap())
            .collect();
        (words, points, stats)
    };
    for float in [false, true] {
        for (attach, hole) in [(true, false), (false, false), (true, true)] {
            let (control, expected, base) = render(false, float, attach, hole);
            let (words, points, stats) = render(true, float, attach, hole);
            assert_eq!(words, control);
            assert_eq!(words.len(), 1024);
            assert_eq!(points, expected);
            for (x, p) in points.iter().enumerate() {
                let winner = u32::from(x >= 16 && !(hole && x == 16));
                assert_eq!(p.scene, winner);
                assert_eq!(p.raw, if winner == 1 { 9. } else { 4. });
                assert_eq!(p.contributors, 2 + winner as u16);
                assert_eq!(words[x], r32ui::encode(p.value as f32));
            }
            let skipped = u64::from(attach);
            assert_eq!(stats.key_first_value_blocks_skipped, skipped);
            assert_eq!(
                base.issued_block_bytes - stats.issued_block_bytes,
                skipped * if float { 4096 } else { 2048 }
            );
        }
    }
}

#[test]
fn native_key_first_readout_outside_the_last_view_uses_the_local_value_block() {
    let mut e = Engine::new(Config::default());
    let mut net = SimNet::new(17, 13, 167);
    let mut scenes = Vec::new();
    let mut tables = Vec::new();
    let full = Camera3857 {
        bounds: [0., 0., 256., 32.],
        width: 256,
        height: 32,
    };
    let tag = "\"local-proof\"";
    for t in 0..2 {
        let mut inputs = Vec::new();
        for key in [false, true] {
            let id = SourceId(2 * t + u32::from(key));
            let file = if key {
                ranked_band(full, 32, GeoTiffSample::U8, None, |_, _| t as f32)
            } else {
                ranked_band(full, 32, GeoTiffSample::U16, Some("65535"), |x, _| {
                    if t == 1 && x == 240 {
                        65535.
                    } else {
                        (17 + t) as f32
                    }
                })
            };
            if !key {
                tables.push((id, ranked_band_stats(&file, tag)));
            }
            net.add_source(id, file, tag);
            inputs.push(InputBinding::fixed(id, 0, 0));
        }
        scenes.push(MosaicScene {
            inputs,
            bounds: None,
        });
    }
    e.submit_probe(&[SourceId(0), SourceId(1), SourceId(2), SourceId(3)]);
    net.drive(&mut e, |_, a| panic!("{a:?}")).unwrap();
    for (id, stats) in tables {
        assert!(e.attach_stats(id, stats));
    }
    // First warm the whole scene, including the hole. A second, narrow view
    // can prove its values without including the block that contains the hole.
    let mut inspect = |camera| {
        e.submit_composite(
            scenes.clone(),
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            CompositeOp::BestByKey {
                key_expr: Program::compile(&Expr::band(1)).unwrap(),
                maximize: true,
            },
            false,
            false,
            None,
        );
        net.drive(&mut e, |e, a| {
            match a {
                Action::NativeStrip { token, .. } => e.release(token),
                Action::PlannedGeometry(_) => {}
                a => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap();
        e.inspect_point_3857(240.5, 16.5).unwrap()
    };
    let expected = inspect(full);
    assert_eq!(
        (expected.scene, expected.contributors, expected.raw),
        (0, 1, 17.)
    );
    assert_eq!(
        inspect(Camera3857 {
            bounds: [0., 0., 32., 32.],
            width: 32,
            ..full
        }),
        expected
    );
}

#[test]
fn two_phase_key_first_nodata_fallback_survives_16k_arena_and_no_warm_retention() {
    // Equal keys prefer the later scene except at its NODATA holes.
    const W: u32 = 64;
    const H: u32 = 32;
    const TILE: u32 = 32;

    let make_u8 = |val: u8| {
        let spec = GeoTiffSpec {
            width: W,
            height: H,
            sample: GeoTiffSample::U8,
            bands: 1,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: None,
            bbox: [0., 0., W as f64, H as f64],
            epsg: 3857,
        };
        write_geotiff_with_options(
            &spec,
            GeoTiffWriteOptions {
                tile_size: Some(TILE),
                compression: rg_format::TiffCompression::Deflate,
                ..Default::default()
            },
            |buf| buf.extend(std::iter::repeat_n(val, (W * H) as usize)),
        )
        .to_vec()
    };
    let make_u16 = |val: u16, hole_first_sample: bool| {
        let spec = GeoTiffSpec {
            width: W,
            height: H,
            sample: GeoTiffSample::U16,
            bands: 1,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: hole_first_sample.then_some("65535"),
            bbox: [0., 0., W as f64, H as f64],
            epsg: 3857,
        };
        write_geotiff_with_options(
            &spec,
            GeoTiffWriteOptions {
                tile_size: Some(TILE),
                compression: rg_format::TiffCompression::Deflate,
                ..Default::default()
            },
            |buf| {
                for y in 0..H {
                    for x in 0..W {
                        let s = if hole_first_sample && (x % TILE == 0 && y % TILE == 0) {
                            65535u16
                        } else {
                            val
                        };
                        buf.extend(s.to_le_bytes());
                    }
                }
            },
        )
        .to_vec()
    };

    let files = vec![
        (SourceId(0), make_u16(17, false)),
        (SourceId(1), make_u16(18, true)),
        (SourceId(10), make_u8(4)),
        (SourceId(11), make_u8(4)),
    ];
    let scenes = vec![
        MosaicScene {
            inputs: vec![
                InputBinding::auto(SourceId(0), 0),
                InputBinding::auto(SourceId(10), 0),
            ],
            bounds: None,
        },
        MosaicScene {
            inputs: vec![
                InputBinding::auto(SourceId(1), 0),
                InputBinding::auto(SourceId(11), 0),
            ],
            bounds: None,
        },
    ];
    let camera = Camera3857 {
        bounds: [0., 0., W as f64, H as f64],
        width: W,
        height: H,
    };

    let run = |seed: u64, key_first, retain_warm, arena_bytes| {
        let mut net = SimNet::new(seed, 5, 67);
        for (id, bytes) in &files {
            net.add_source(*id, bytes.clone(), "fb16k-v1");
        }
        let mut e = Engine::new(Config {
            key_first,
            arena_bytes,
            retain_warm,
            streaming_band_rows: 16,
            ..Config::default()
        });
        e.submit_composite(
            scenes.clone(),
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            CompositeOp::BestByKey {
                key_expr: Program::compile(&Expr::band(1)).unwrap(),
                maximize: true,
            },
            true,
            false,
            None,
        );
        let mut out = vec![0u32; (W * H) as usize];
        net.drive(&mut e, |e, a| {
            if let Action::Emit {
                rect, data, token, ..
            } = a
            {
                for dy in 0..rect.height() {
                    for dx in 0..rect.width() {
                        let s = ((dy * rect.width() + dx) * 4) as usize;
                        let w = u32::from_le_bytes(data[s..s + 4].try_into().unwrap());
                        out[((rect.y0 + dy) * W + (rect.x0 + dx)) as usize] = w;
                    }
                }
                e.release(token);
            }
            Ok(())
        })
        .unwrap();
        let readouts = [0, 1, 32, 33].map(|col| e.inspect_point_3857(f64::from(col) + 0.5, 31.5));
        (out, readouts)
    };

    for (retain, budget) in [(false, 16_384), (true, 16_384), (true, 8 << 20)] {
        let expected = run(0, false, retain, budget);
        assert_eq!(expected.0[0], r32ui::encode(17.));
        assert_eq!(expected.0[32], r32ui::encode(17.));
        assert_eq!(expected.0[1], r32ui::encode(18.));
        if retain && budget == 8 << 20 {
            assert_eq!(expected.1[0].as_ref().unwrap().scene, 0);
        }
        for seed in [0, 7, 19, 42] {
            assert_eq!(
                run(seed, true, retain, budget),
                expected,
                "budget {budget} seed {seed}"
            );
        }
    }
}
