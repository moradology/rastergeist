//! Key-first composite planning, execution, and point-inspection tests.
use super::*;
use cogzilla_raster::Affine2D;
use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
use cogzilla_tiff::geotiff::*;
use rg_core::r32ui;
use rg_exec::{CompositeOp, Config, MosaicScene};
use rg_expr::{Expr, Program};
use rg_plan::{Camera3857, InputBinding};

fn ranked_band_compressed(
    grid: Camera3857,
    tile: u32,
    sample: GeoTiffSample,
    compression: rg_format::TiffCompression,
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
            compression,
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

fn ranked_band(
    grid: Camera3857,
    tile: u32,
    sample: GeoTiffSample,
    nodata: Option<&str>,
    pixel: impl Fn(u32, u32) -> f32,
) -> Vec<u8> {
    ranked_band_compressed(
        grid,
        tile,
        sample,
        rg_format::TiffCompression::None,
        nodata,
        pixel,
    )
}

fn ranked_band_stats(file: &[u8], tag: &str) -> rg_format::stats::BlockStatsTable {
    let cog = cogzilla_tiff::parse_cog(file).unwrap();
    let stats = rg_index::index_stats(&mut &file[..], &cog, file.len() as u64, tag, 5).unwrap();
    rg_format::stats::BlockStatsTable::parse(stats).unwrap()
}

/// Six independently addressed 10 m value bands, with 10 m or 20 m quality
/// bands. Two scenes tie everywhere except the right half, where scene zero
/// wins. The final key pixel is invalid for every scene.
#[test]
fn key_first_skips_only_losing_values_across_delivery_orders() {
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
                        for (i, &v) in bytes.as_chunks::<4>().0.iter().enumerate() {
                            raster[(y as usize + i / w as usize) * 16
                                + x as usize
                                + i % w as usize] = u32::from_le_bytes(v);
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
                    for (col, &v) in (rect.x0..rect.x1).zip(dst.as_chunks::<4>().0) {
                        pixels[(row * w + col) as usize] = u32::from_le_bytes(v);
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
            ..cold_block_config()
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
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(u32::from_le_bytes),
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
    let camera = Camera3857 {
        bounds: [0., 0., W as f64, H as f64],
        width: W,
        height: H,
    };
    let files = vec![
        (
            SourceId(0),
            ranked_band_compressed(
                camera,
                TILE,
                GeoTiffSample::U16,
                rg_format::TiffCompression::Deflate,
                None,
                |_, _| 17.,
            ),
        ),
        (
            SourceId(1),
            ranked_band_compressed(
                camera,
                TILE,
                GeoTiffSample::U16,
                rg_format::TiffCompression::Deflate,
                Some("65535"),
                |x, y| {
                    if x % TILE == 0 && y % TILE == 0 {
                        65535.
                    } else {
                        18.
                    }
                },
            ),
        ),
        (
            SourceId(10),
            ranked_band_compressed(
                camera,
                TILE,
                GeoTiffSample::U8,
                rg_format::TiffCompression::Deflate,
                None,
                |_, _| 4.,
            ),
        ),
        (
            SourceId(11),
            ranked_band_compressed(
                camera,
                TILE,
                GeoTiffSample::U8,
                rg_format::TiffCompression::Deflate,
                None,
                |_, _| 4.,
            ),
        ),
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

#[test]
fn key_first_coalesce_uncovered_value_matches_single_phase() {
    let camera = Camera3857 {
        bounds: [0., 0., 32., 32.],
        width: 32,
        height: 32,
    };
    let shifted = Camera3857 {
        bounds: [0.0000005, 0., 32.0000005, 32.],
        ..camera
    };
    let render = |key_first| {
        let mut engine = Engine::new(Config {
            key_first,
            ..Default::default()
        });
        let mut net = SimNet::new(19, 17, 131);
        let scenes = vec![
            MosaicScene {
                inputs: vec![
                    InputBinding::fixed(SourceId(0), 0, 0),
                    InputBinding::fixed(SourceId(1), 0, 0),
                ],
                bounds: None,
            },
            MosaicScene {
                inputs: vec![
                    InputBinding::fixed(SourceId(2), 0, 0),
                    InputBinding::fixed(SourceId(3), 0, 0),
                ],
                bounds: None,
            },
        ];
        net.add_source(
            SourceId(0),
            ranked_band(camera, 32, GeoTiffSample::U8, None, |_, _| 1.),
            "v1",
        );
        net.add_source(
            SourceId(1),
            ranked_band(camera, 32, GeoTiffSample::U16, None, |_, _| 17.),
            "v1",
        );
        net.add_source(
            SourceId(2),
            ranked_band(camera, 32, GeoTiffSample::U8, None, |_, _| 2.),
            "v1",
        );
        net.add_source(
            SourceId(3),
            ranked_band(shifted, 32, GeoTiffSample::U16, None, |_, _| 18.),
            "v1",
        );
        engine.submit_composite(
            scenes,
            camera,
            Program::compile(&Expr::coalesce(Expr::band(1), Expr::constant(77.))).unwrap(),
            CompositeOp::BestByKey {
                key_expr: Program::compile(&Expr::band(0)).unwrap(),
                maximize: true,
            },
            false,
            false,
            None,
        );
        net.drive(&mut engine, |e, a| {
            match a {
                Action::NativeStrip { token, .. } => e.release(token),
                Action::PlannedGeometry(_) => {}
                a => panic!("unexpected {a:?}"),
            }
            Ok(())
        })
        .unwrap();
        engine.inspect_point_3857(0.00000025, 31.5).unwrap()
    };
    let single = render(false);
    let key_first = render(true);
    assert_eq!(key_first, single);
    assert_eq!(
        (key_first.scene, key_first.value, key_first.raw),
        (1, 77., 2.)
    );
    assert_eq!(key_first.contributors, 2);
}

#[test]
fn key_first_subpixel_shifted_native_grid_falls_back_to_single_phase() {
    let camera = Camera3857 {
        bounds: [0., 0., 32., 32.],
        width: 32,
        height: 32,
    };
    let shifted = Camera3857 {
        bounds: [-0.0000005, 0., 31.9999995, 32.],
        ..camera
    };
    let render = |key_first| {
        let mut engine = Engine::new(Config {
            key_first,
            ..Default::default()
        });
        let mut net = SimNet::new(29, 17, 131);
        let scenes = vec![
            MosaicScene {
                inputs: vec![
                    InputBinding::fixed(SourceId(0), 0, 0),
                    InputBinding::fixed(SourceId(1), 0, 0),
                ],
                bounds: None,
            },
            MosaicScene {
                inputs: vec![
                    InputBinding::fixed(SourceId(2), 0, 0),
                    InputBinding::fixed(SourceId(3), 0, 0),
                ],
                bounds: None,
            },
        ];
        net.add_source(
            SourceId(0),
            ranked_band(camera, 32, GeoTiffSample::U16, None, |_, _| 17.),
            "v1",
        );
        net.add_source(
            SourceId(1),
            ranked_band(camera, 32, GeoTiffSample::U8, None, |x, _| {
                [2., 8.][(x % 2) as usize]
            }),
            "v1",
        );
        net.add_source(
            SourceId(2),
            ranked_band(camera, 32, GeoTiffSample::U16, None, |_, _| 18.),
            "v1",
        );
        net.add_source(
            SourceId(3),
            ranked_band(shifted, 32, GeoTiffSample::U8, None, |x, _| {
                [1., 7.][(x % 2) as usize]
            }),
            "v1",
        );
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
        let stats = net
            .drive(&mut engine, |e, a| {
                match a {
                    Action::NativeStrip { token, .. } => e.release(token),
                    Action::PlannedGeometry(_) => {}
                    a => panic!("unexpected {a:?}"),
                }
                Ok(())
            })
            .unwrap();
        (engine.inspect_point_3857(0.99999975, 31.5).unwrap(), stats)
    };
    let (single, _) = render(false);
    let (key_first, stats) = render(true);
    assert_eq!(stats.key_first_value_blocks_skipped, 0);
    assert_eq!(key_first, single);
    assert_eq!((key_first.scene, key_first.value), (1, 18.));
}

#[test]
fn key_first_cold_out_of_view_sparse_key_returns_none() {
    let view = Camera3857 {
        bounds: [0., 0., 32., 32.],
        width: 32,
        height: 32,
    };
    let render = |key_first| {
        let mut engine = Engine::new(Config {
            key_first,
            ..Default::default()
        });
        let mut net = SimNet::new(41, 17, 131);
        let mut scenes = Vec::new();
        for t in 0..2u32 {
            let val_id = SourceId(2 * t);
            let key_id = SourceId(2 * t + 1);
            let val_data: Vec<u8> = (0..32 * 32)
                .flat_map(|_| ((17 + t) as u16).to_le_bytes())
                .collect();
            let val_tile_len = val_data.len() as u32;
            let val_ifd = IfdMetaBuilder::new(128, 32)
                .tile_size(32, 32)
                .sample_type(rg_core::SampleType::Uint16)
                .pixel_to_crs(Affine2D {
                    a: 1.,
                    b: 0.,
                    c: 0.,
                    d: 0.,
                    e: -1.,
                    f: 32.,
                })
                .offsets_and_counts(
                    (0..4).map(|i| 128 + i * u64::from(val_tile_len)).collect(),
                    vec![val_tile_len; 4],
                )
                .build();
            engine.register_source_index(
                val_id,
                CogIndexBuilder::from_ifd(val_ifd).epsg(3857).build(),
            );
            let mut val_file = vec![0; 128];
            for _ in 0..4 {
                val_file.extend_from_slice(&val_data);
            }
            net.add_source(val_id, val_file, "v1");

            // Far-right out-of-view tile (tx=3) is sparse (offset=0, byte_count=0).
            let key_data = vec![if t == 0 { 9u8 } else { 1u8 }; 32 * 32];
            let key_len = key_data.len() as u32;
            let key_ifd = IfdMetaBuilder::new(128, 32)
                .tile_size(32, 32)
                .sample_type(rg_core::SampleType::Uint8)
                .pixel_to_crs(Affine2D {
                    a: 1.,
                    b: 0.,
                    c: 0.,
                    d: 0.,
                    e: -1.,
                    f: 32.,
                })
                .offsets_and_counts(
                    vec![
                        128,
                        128 + u64::from(key_len),
                        128 + 2 * u64::from(key_len),
                        0,
                    ],
                    vec![key_len, key_len, key_len, 0],
                )
                .build();
            engine.register_source_index(
                key_id,
                CogIndexBuilder::from_ifd(key_ifd).epsg(3857).build(),
            );
            let mut key_file = vec![0; 128];
            for _ in 0..3 {
                key_file.extend_from_slice(&key_data);
            }
            net.add_source(key_id, key_file, "v1");

            scenes.push(MosaicScene {
                inputs: vec![
                    InputBinding::fixed(val_id, 0, 0),
                    InputBinding::fixed(key_id, 0, 0),
                ],
                bounds: None,
            });
        }
        engine.submit_composite(
            scenes,
            view,
            Program::compile(&Expr::band(0)).unwrap(),
            CompositeOp::BestByKey {
                key_expr: Program::compile(&Expr::band(1)).unwrap(),
                maximize: true,
            },
            false,
            false,
            None,
        );
        let stats = net
            .drive(&mut engine, |e, a| {
                match a {
                    Action::NativeStrip { token, .. } => e.release(token),
                    Action::PlannedGeometry(_) => {}
                    a => panic!("unexpected {a:?}"),
                }
                Ok(())
            })
            .unwrap();
        (
            engine.inspect_point_3857(16.5, 16.5),
            engine.inspect_point_3857(112.5, 16.5),
            stats,
        )
    };
    let (single_in, single_out, _) = render(false);
    let (kf_in, kf_out, stats) = render(true);
    assert!(stats.key_first_value_blocks_skipped >= 1);
    assert_eq!(kf_in, single_in);
    assert_eq!(kf_in.unwrap().scene, 0);
    assert_eq!(single_out, None);
    assert_eq!(kf_out, None);
}
