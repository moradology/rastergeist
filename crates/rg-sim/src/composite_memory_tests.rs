//! Exercise a full 1024² accumulator under enough pressure to evict decoded scenes.
use super::*;
use cogzilla_tiff::parse_cog;
use rg_exec::{Camera3857, CompositeOp, Config, MosaicScene};
use rg_expr::{Expr, Program};
use rg_plan::InputBinding;

#[test]
fn fifty_scenes_fit_with_one_physical_read_each() {
    let file = super::early_stop_tests::cog_file(
        1024,
        1024,
        1024,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    );
    let cog = parse_cog(&file).unwrap();
    let budget = 32 << 20;
    let count = 50u32;
    let camera = Camera3857 {
        width: 1024,
        height: 1024,
        bounds: [0., 0., 1024., 1024.],
    };
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut net = SimNet::new(12345, 64 << 10, 192 << 10);
    let scenes: Vec<_> = (0..count)
        .rev()
        .map(|i| {
            let id = SourceId(i);
            net.add_source(id, file.clone(), "v1");
            MosaicScene {
                inputs: vec![InputBinding::auto(id, 0)],
                bounds: None,
            }
        })
        .collect();
    let mut first_word = None;
    for op in [
        CompositeOp::Min,
        CompositeOp::Max,
        CompositeOp::Mean,
        CompositeOp::BestByKey {
            key_expr: Program::compile(&Expr::constant(0.)).unwrap(),
            maximize: true,
        },
    ] {
        let kind = op.kind();
        let mut engine = Engine::new(Config {
            arena_bytes: budget,
            ..Default::default()
        });
        for s in &scenes {
            engine.register_source_index(s.inputs[0].source, cog.clone());
        }
        engine.submit_composite(
            scenes.clone(),
            camera,
            program.clone(),
            op,
            false,
            false,
            None,
        );
        let mut pixels = 0;
        let stats = net
            .drive(&mut engine, |e, action| {
                match action {
                    Action::PlannedGeometry(_) => {}
                    Action::NativeStrip { data, token, .. } => {
                        let word = u32::from_le_bytes(data[..4].try_into().unwrap());
                        assert_ne!(word, 0);
                        assert_eq!(word, *first_word.get_or_insert(word));
                        pixels += data.len() / 4;
                        e.release(token);
                    }
                    a => panic!("{a:?}"),
                }
                Ok(())
            })
            .unwrap();
        let sim = stats.min_sim.unwrap();
        assert_eq!(pixels, 1024 * 1024);
        assert_eq!(sim.loop_order, rg_plan::LoopOrder::TimeMajor);
        assert_eq!((sim.unique_blocks, sim.predicted_refetches), (50, 0));
        assert_eq!(stats.blocks_fetched, count);
        assert_eq!(stats.issued_block_bytes, sim.total_compressed_bytes);
        assert!(engine.arena_peak() <= budget);
        eprintln!(
            "{kind:?} 50 scenes: peak={} accumulator={} actual_blocks={}",
            engine.arena_peak(),
            sim.peak_accumulator_bytes,
            stats.blocks_fetched
        );
    }
}

#[test]
fn mean_reorders_cancelling_float_contributions_inside_its_window() {
    let side = 16;
    let area = (side * side) as usize;
    let file = super::early_stop_tests::cog_file(
        side,
        side,
        side,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    );
    let index = parse_cog(&file).unwrap();
    let camera = Camera3857 {
        bounds: [0., 0., 16., 16.],
        width: side,
        height: side,
    };
    let values = [-1e30, 1e30, 1., 2.].map(|v| Program::compile(&Expr::constant(v)).unwrap());
    for seed in 0..32 {
        let mut net = SimNet::new(seed, 13, 72);
        let mut e = Engine::new(Config {
            arena_bytes: 20 * area,
            ..Default::default()
        });
        let scenes = [27, 14, 9, 1]
            .map(|id| {
                e.register_source_index(SourceId(id), index.clone());
                net.add_source(SourceId(id), file.clone(), "v1");
                MosaicScene {
                    inputs: vec![InputBinding::auto(SourceId(id), 0)],
                    bounds: None,
                }
            })
            .to_vec();
        e.submit_composite_calibrated(
            scenes,
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            CompositeOp::Mean,
            false,
            false,
            None,
            values.to_vec(),
            Vec::new(),
        );

        let mut checked = 0;
        let stats = net
            .drive(&mut e, |e, action| {
                match action {
                    Action::NativeStrip { data, token, .. } => {
                        for pixel in data.chunks_exact(4) {
                            assert_eq!(
                                u32::from_le_bytes(pixel.try_into().unwrap()),
                                rg_core::r32ui::encode(0.75),
                                "seed {seed}"
                            );
                            checked += 1;
                        }
                        e.release(token);
                    }
                    Action::PlannedGeometry(_) => {}
                    a => panic!("{a:?}"),
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(checked, area);
        let sim = stats.min_sim.unwrap();
        assert_eq!(sim.loop_order, rg_plan::LoopOrder::TimeMajor);
        assert_eq!(sim.peak_accumulator_bytes, 16 * area);
    }
}

#[test]
fn viewport_sweep_reuses_blocks_shared_by_small_patches() {
    let side = 128;
    let area = (side * side) as usize;
    let file = super::early_stop_tests::cog_file(
        side,
        side,
        side,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    );
    let index = parse_cog(&file).unwrap();
    let camera = Camera3857 {
        bounds: [0., 0., 128., 128.],
        width: side,
        height: side,
    };
    // Four small patches all touch every scene's single tile. Storing all
    // 12 decoded tiles would cost 384 KiB. The output accumulator is 64 KiB.
    let budget = 160 << 10;
    let mut net = SimNet::new(502, 403, 8079);
    let mut engine = Engine::new(Config {
        arena_bytes: budget,
        ..Default::default()
    });
    let scenes = (0..12)
        .map(|i| {
            let id = SourceId(i);
            engine.register_source_index(id, index.clone());
            net.add_source(id, file.clone(), "v1");
            MosaicScene {
                inputs: vec![InputBinding::auto(id, 0)],
                bounds: None,
            }
        })
        .collect();
    engine.submit_composite(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Min,
        true,
        true,
        Some((0., 4000., 32)),
    );
    let mut checked = 0;
    let stats = net
        .drive(&mut engine, |e, action| {
            let Action::Emit {
                rect, data, token, ..
            } = action
            else {
                panic!("{action:?}")
            };
            assert_eq!(rect.area() as usize, area);
            assert!(data.chunks_exact(4).all(|px| px != [0; 4]));
            checked += rect.area() as usize;
            e.release(token);
            Ok(())
        })
        .unwrap();
    assert_eq!(checked, area);
    let simulation = stats.min_sim.unwrap();
    assert_eq!(simulation.predicted_refetches, 0);
    // The planner and admission reserve one 16² projection cell for this
    // 128² sweep, including UVs, footprint, the input value/mask and its VM view.
    assert_eq!(
        simulation.peak_accumulator_bytes,
        4 * area + 256 * (8 + 1 + 5) + size_of::<rg_kernel::RowView>()
    );

    assert_eq!(stats.blocks_fetched, 12);
    assert_eq!(stats.histogram.unwrap().valid_count, area as u64);
    assert_eq!(stats.sketch.unwrap().valid_count(), area as u64);
    assert_eq!(
        stats.analytics_scope,
        Some(rg_exec::AnalyticsScope::Composite)
    );
    assert!(engine.arena_peak() <= budget);
}

#[test]
fn published_composite_rejects_an_infeasible_budget_shrink_before_admission() {
    let side = 16;
    let file = super::early_stop_tests::cog_file(
        side,
        side,
        side,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    );
    let source = SourceId(1);
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(source, parse_cog(&file).unwrap());
    let mut net = SimNet::new(5, 7, 21);
    net.add_source(source, file, "v1");
    engine.submit_composite(
        vec![MosaicScene {
            inputs: vec![InputBinding::auto(source, 0)],
            bounds: None,
        }],
        Camera3857 {
            width: side,
            height: side,
            bounds: [0., 0., 16., 16.],
        },
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Mean,
        false,
        false,
        None,
    );
    let mut rejected = false;
    let stats = net
        .drive(&mut engine, |e, action| {
            match action {
                Action::PlannedGeometry(_) => {
                    assert!(matches!(
                        e.try_set_budget(2, 4),
                        Err(rg_exec::ExecError::Plan(
                            rg_plan::PlanError::BudgetInfeasible { budget: 2, .. }
                        ))
                    ));
                    rejected = true;
                }
                Action::NativeStrip { token, .. } => e.release(token),
                a => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap();
    assert!(rejected);
    assert_eq!(stats.units_emitted, 1);
}

#[test]
fn viewport_readout_accepts_the_canonical_coordinate_of_a_displayed_world_copy() {
    let side = 16;
    let file = super::early_stop_tests::cog_file(
        side,
        side,
        side,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    );
    let source = SourceId(1);
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(source, parse_cog(&file).unwrap());
    let mut net = SimNet::new(4, 9, 19);
    net.add_source(source, file, "v1");
    let world = rg_core::mercator::WORLD;
    engine.submit_composite(
        vec![MosaicScene {
            inputs: vec![InputBinding::auto(source, 0)],
            bounds: None,
        }],
        Camera3857 {
            width: side,
            height: side,
            bounds: [world, 0., world + 16., 16.],
        },
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Min,
        true,
        false,
        None,
    );
    let mut word = 0;
    net.drive(&mut engine, |e, action| {
        let Action::Emit { data, token, .. } = action else {
            panic!("{action:?}")
        };
        word = u32::from_le_bytes(data[..4].try_into().unwrap());
        e.release(token);
        Ok(())
    })
    .unwrap();
    assert_ne!(word, 0);
    for x in [0.5, world + 0.5] {
        let hit = engine.inspect_point_3857(x, 15.5).unwrap();
        assert!(hit.valid);
        assert_eq!(rg_core::r32ui::encode(hit.value as f32), word);
    }
}

#[test]
fn warped_cells_cross_sparse_tiles_and_clipped_source_rows() {
    use super::early_stop_tests::{cog_file, pixel};
    use std::sync::Arc;
    let file = cog_file(
        48,
        48,
        16,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    );
    let mut index = parse_cog(&file).unwrap();
    // Omit the middle physical tile. Output cells start three source columns
    // and five rows into the grid, so a single cell gathers several tiles.
    let ifd = &mut Arc::make_mut(&mut index.ifds)[0];
    ifd.tile_offsets[4] = 0;
    ifd.tile_byte_counts[4] = 0;
    let source = SourceId(8);
    let mut net = SimNet::new(97, 13, 39);
    net.add_source(source, file, "v1");
    let mut engine = Engine::new(Config::default());
    engine.register_source_index(source, index);
    engine.submit_composite(
        vec![MosaicScene {
            inputs: vec![InputBinding::auto(source, 0)],
            bounds: None,
        }],
        Camera3857 {
            bounds: [3., 12., 40., 43.],
            width: 37,
            height: 31,
        },
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Min,
        true,
        false,
        None,
    );
    let mut pixels = 0;
    net.drive(&mut engine, |engine, action| {
        let Action::Emit {
            rect, data, token, ..
        } = action
        else {
            panic!("{action:?}");
        };
        for (i, bytes) in data.chunks_exact(4).enumerate() {
            let x = 3 + rect.x0 + i as u32 % rect.width();
            let y = 5 + rect.y0 + i as u32 / rect.width();
            let word = u32::from_le_bytes(bytes.try_into().unwrap());
            let expected = if x / 16 == 1 && y / 16 == 1 {
                None
            } else {
                Some(f32::from(pixel(x, y)))
            };
            assert_eq!(rg_core::r32ui::decode(word), expected, "({x}, {y})");
            pixels += 1;
        }
        engine.release(token);
        Ok(())
    })
    .unwrap();
    assert_eq!(pixels, 37 * 31);
}

const MEDIAN_SCENES: u32 = 50;
const MEDIAN_BUDGET: usize = 32 << 20;
const MEDIAN_BAND_ROWS: u32 = 16;

/// Use distinct physical object IDs and HTTP responses, with one backing byte
/// buffer in the test server. Every scene really decodes every planned block.
fn median_export(width: u32, height: u32, tile: u32, viewport: bool) -> usize {
    use super::early_stop_tests::{cog_file, pixel};
    use rg_core::r32ui;
    let file = std::sync::Arc::new(cog_file(
        width,
        height,
        tile,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    ));
    let cog = parse_cog(&file).unwrap();
    let mut engine = Engine::new(Config {
        arena_bytes: MEDIAN_BUDGET,
        streaming_band_rows: MEDIAN_BAND_ROWS,
        max_inflight_fetches: MEDIAN_SCENES as usize,
        ..Default::default()
    });
    let mut net = SimNet::new(0x9138, 13 << 10, 96 << 10);
    let scenes = (0..MEDIAN_SCENES)
        .map(|t| {
            let source = SourceId(t);
            engine.set_transport(source, 1, rg_exec::Transport::Multiplexed);
            net.add_shared_source(source, file.clone(), "v1");
            engine.register_source_index(source, cog.clone());
            MosaicScene {
                inputs: vec![InputBinding::auto(source, 0)],
                bounds: None,
            }
        })
        .collect();
    let scale = if viewport { 2 } else { 1 };
    let camera = Camera3857 {
        width: scale * width,
        height: scale * height,
        bounds: [0., 0., width.into(), height.into()],
    };
    engine.submit_composite(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Median,
        viewport,
        false,
        None,
    );
    let mut pixels = 0;
    let mut last = None;
    let stats = net
        .drive(&mut engine, |engine, action| {
            let check = |bytes: &[u8], x: u32, y: u32, w: u32| {
                for i in [0, bytes.len() / 8, bytes.len() / 4 - 1] {
                    let sx = (x + i as u32 % w) / scale;
                    let sy = (y + i as u32 / w) / scale;
                    let expected = r32ui::encode(f32::from(pixel(sx, sy)));
                    assert_eq!(
                        u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()),
                        expected,
                        "source pixel {sx},{sy}"
                    );
                }
            };
            match action {
                Action::PlannedGeometry(_) => {}
                Action::NativeStrip {
                    token,
                    tx,
                    ty,
                    tile_w,
                    row_start,
                    data,
                    ..
                } => {
                    check(&data, tx * tile, ty * tile + row_start, tile_w);
                    last = Some((tx * tile, ty * tile + row_start));
                    pixels += data.len() / 4;
                    engine.release(token);
                }
                Action::Emit {
                    token, rect, data, ..
                } => {
                    check(&data, rect.x0, rect.y0, rect.width());
                    last = Some((rect.x0, rect.y0));
                    pixels += data.len() / 4;
                    engine.release(token);
                }
                other => panic!("{other:?}"),
            }
            Ok(())
        })
        .unwrap();
    let mut locations = vec![last.unwrap()];
    if camera.width == 1024 && camera.height == 1024 {
        locations.extend([(0, 0), (511, 500), (1023, 1023)]);
    }
    for (col, row) in locations {
        let x = (f64::from(col) + 0.5) / f64::from(scale);
        let y = f64::from(height) - (f64::from(row) + 0.5) / f64::from(scale);
        let hit = engine
            .inspect_point_3857(x, y)
            .expect("warm composite band");
        assert!(hit.valid);
        assert_eq!(hit.contributors, MEDIAN_SCENES as u16);
        assert_eq!(hit.value, f64::from(pixel(col / scale, row / scale)));
    }
    let sim = stats.min_sim.unwrap();
    let blocks = MEDIAN_SCENES * width.div_ceil(tile) * height.div_ceil(tile);
    assert_eq!(
        pixels as u64,
        u64::from(camera.width) * u64::from(camera.height)
    );
    assert_eq!(
        sim.loop_order,
        rg_plan::LoopOrder::SpaceMajor {
            band_rows: MEDIAN_BAND_ROWS
        }
    );
    assert_eq!(
        (sim.unique_blocks, sim.predicted_refetches),
        (blocks as usize, 0)
    );
    assert_eq!(stats.blocks_fetched, blocks);
    if width == tile && height == tile {
        assert_eq!(stats.http_block_fetches, blocks);
    }
    assert_eq!(stats.issued_block_bytes, sim.total_compressed_bytes);
    let peak = engine.arena_peak();
    assert!(peak <= MEDIAN_BUDGET);
    eprintln!(
        "median {}x{} tile={tile} band={MEDIAN_BAND_ROWS} peak={peak} blocks={blocks} decoded={} acc={} http_gets={}",
        camera.width,
        camera.height,
        sim.peak_decoded_bytes,
        sim.peak_accumulator_bytes,
        stats.http_block_fetches
    );
    peak
}

#[test]
fn fifty_scene_median_512_tiles_on_1024_viewport() {
    median_export(512, 512, 512, true);
}

#[test]
fn fifty_scene_median_flat_across_native_export_sizes() {
    let base = median_export(1024, 1024, 1024, false);
    for (w, h) in [(2048, 2048), (2048, 8192)] {
        let peak = median_export(w, h, 1024, false);
        assert!(
            base.abs_diff(peak) <= base / 20,
            "base {base}, {w}x{h} peak {peak}"
        );
    }
}

#[test]
fn median_rejects_unstreamable_stack_before_fetch() {
    use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use rg_core::{CompositeKind, Rect};
    use rg_plan::{CompositeGrid, NativeTileSpec, Plan, PlanError};
    use std::collections::BTreeMap;
    let side = 1024;
    let mut ifd = IfdMetaBuilder::new(side, side)
        .tile_size(side, side)
        .offsets_and_counts(vec![4096], vec![1 << 18])
        .build();
    ifd.compression = rg_format::TiffCompression::Jpeg;
    ifd.sample_type = rg_core::SampleType::Uint8;
    let cog = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
    let sources: BTreeMap<_, _> = (0..MEDIAN_SCENES)
        .map(|t| (SourceId(t), cog.clone()))
        .collect();
    let scenes: Vec<_> = sources
        .keys()
        .map(|&s| vec![InputBinding::auto(s, 0)])
        .collect();
    let grid = CompositeGrid::Native {
        tiles: vec![NativeTileSpec {
            tile_id: 0,
            tx: 0,
            ty: 0,
            primary_ifd: 0,
            valid_rect: Rect::new(0, 0, side, side),
        }],
    };
    let result = Plan::build_composite(
        &sources,
        &scenes,
        grid,
        CompositeKind::Median,
        MEDIAN_BUDGET,
        MEDIAN_BAND_ROWS,
    );
    let min = MEDIAN_SCENES as usize * side as usize * side as usize
        + side as usize * (CompositeKind::Median.state_bytes(MEDIAN_SCENES as u16) + 4);
    assert!(
        matches!(result, Err(PlanError::BudgetInfeasible { needed, budget }) if needed == min && budget == MEDIAN_BUDGET),
        "{result:?}"
    );
}

#[test]
fn warm_whole_tiles_do_not_block_a_tighter_ring_plan() {
    use super::early_stop_tests::cog_file;
    let side = 512;
    let file = std::sync::Arc::new(cog_file(
        side,
        side,
        side,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    ));
    let cog = parse_cog(&file).unwrap();
    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(41, 13 << 10, 32 << 10);
    let scenes: Vec<_> = (0..8)
        .map(|t| {
            let source = SourceId(t);
            net.add_shared_source(source, file.clone(), "1");
            engine.register_source_index(source, cog.clone());
            MosaicScene {
                inputs: vec![InputBinding::auto(source, 0)],
                bounds: None,
            }
        })
        .collect();
    let camera = Camera3857 {
        width: side,
        height: side,
        bounds: [0., 0., side.into(), side.into()],
    };
    let program = Program::compile(&Expr::band(0)).unwrap();
    for (budget, op) in [(16 << 20, CompositeOp::Min), (2 << 20, CompositeOp::Median)] {
        engine.set_budget(budget, 8);
        engine.submit_composite(
            scenes.clone(),
            camera,
            program.clone(),
            op,
            false,
            false,
            None,
        );
        let mut words = 0;
        let stats = net
            .drive(&mut engine, |engine, action| {
                if let Action::NativeStrip { data, token, .. } = action {
                    words += data.len() / 4;
                    engine.release(token);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(words, (side * side) as usize);
        assert!(stats.peak_arena_bytes <= budget);
        assert_eq!(stats.min_sim.unwrap().predicted_refetches, 0);
    }
}

#[test]
fn fifty_scene_multiblock_zstd_without_content_size_fits_in_32_mib() {
    use rg_core::r32ui;
    let side = 1024u32;
    let base = super::early_stop_tests::cog_file(
        side,
        side,
        side,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::None,
    );
    let mut index = parse_cog(&base).unwrap();
    let ifd = &mut std::sync::Arc::make_mut(&mut index.ifds)[0];
    // Standard non-single-segment Zstd frame with NO Frame_Content_Size
    // (descriptor = 0x00) and a 1 KiB Window_Descriptor (0x00), split across
    // 2048 RLE blocks (only the last has last_block = 1).
    let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x00];
    for i in 0..2048u32 {
        let header = (1024u32 << 3) | 2 | u32::from(i == 2047);
        frame.extend_from_slice(&header.to_le_bytes()[..3]);
        frame.push(1);
    }
    assert_eq!(
        rg_format::zstd_frame_window(&frame[..18], (side * side * 2) as usize, frame.len() as u32),
        Some(1024)
    );
    ifd.compression = rg_format::TiffCompression::Zstd;
    ifd.tile_offsets[0] = 32;
    ifd.tile_byte_counts[0] = frame.len() as u32;
    let mut file = vec![0u8; 32];
    file.extend(frame);
    let file = std::sync::Arc::new(file);

    let mut engine = Engine::new(Config {
        arena_bytes: MEDIAN_BUDGET,
        streaming_band_rows: MEDIAN_BAND_ROWS,
        max_inflight_fetches: MEDIAN_SCENES as usize,
        ..Default::default()
    });
    let mut net = SimNet::new(0x757d, 4 << 10, 16 << 10);
    let scenes = (0..MEDIAN_SCENES)
        .map(|t| {
            let source = SourceId(t);
            engine.set_transport(source, 1, rg_exec::Transport::Multiplexed);
            net.add_shared_source(source, file.clone(), "v1");
            engine.register_source_index(source, index.clone());
            MosaicScene {
                inputs: vec![InputBinding::auto(source, 0)],
                bounds: None,
            }
        })
        .collect();
    let camera = Camera3857 {
        width: side,
        height: side,
        bounds: [0., 0., side.into(), side.into()],
    };
    engine.submit_composite(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Median,
        false,
        false,
        None,
    );
    let expected = r32ui::encode(257.0);
    let mut pixels = 0usize;
    let stats = net
        .drive(&mut engine, |engine, action| {
            match action {
                Action::PlannedGeometry(_) => {}
                Action::NativeStrip { data, token, .. } => {
                    for i in [0, data.len() / 8, data.len() / 4 - 1] {
                        assert_eq!(
                            u32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap()),
                            expected
                        );
                    }
                    pixels += data.len() / 4;
                    engine.release(token);
                }
                other => panic!("{other:?}"),
            }
            Ok(())
        })
        .unwrap();
    let sim = stats.min_sim.unwrap();
    assert_eq!(pixels, (side * side) as usize);
    assert_eq!(sim.predicted_refetches, 0);
    assert_eq!(stats.blocks_fetched, MEDIAN_SCENES);
    assert!(engine.arena_peak() <= MEDIAN_BUDGET);
}

#[test]
fn fifty_scene_calibrated_median_offsets_fit_in_32_mib() {
    use super::early_stop_tests::{cog_file, pixel};
    use rg_core::r32ui;
    let side = 1024u32;
    let file = std::sync::Arc::new(cog_file(
        side,
        side,
        side,
        rg_format::TiffCompression::Deflate,
        rg_format::TiffPredictor::HorizontalInt,
    ));
    let cog = parse_cog(&file).unwrap();
    let mut engine = Engine::new(Config {
        arena_bytes: MEDIAN_BUDGET,
        streaming_band_rows: MEDIAN_BAND_ROWS,
        max_inflight_fetches: MEDIAN_SCENES as usize,
        ..Default::default()
    });
    let mut net = SimNet::new(0xca1b, 13 << 10, 96 << 10);
    let scenes: Vec<_> = (0..MEDIAN_SCENES)
        .map(|t| {
            let source = SourceId(t);
            engine.set_transport(source, 1, rg_exec::Transport::Multiplexed);
            net.add_shared_source(source, file.clone(), "v1");
            engine.register_source_index(source, cog.clone());
            MosaicScene {
                inputs: vec![InputBinding::auto(source, 0)],
                bounds: None,
            }
        })
        .collect();
    // Permute distinct even offsets 0, 2, ..., 98 across the 50 scenes so
    // exact even-n median is base + ((48 + 50) / 2) = base + 49.0.
    let calibrated: Vec<_> = (0..MEDIAN_SCENES)
        .map(|t| {
            let offset = (((t * 17) % MEDIAN_SCENES) * 2) as f32;
            Program::compile(&Expr::add(Expr::band(0), Expr::constant(offset))).unwrap()
        })
        .collect();
    let camera = Camera3857 {
        width: side,
        height: side,
        bounds: [0., 0., side.into(), side.into()],
    };
    engine.submit_composite_calibrated(
        scenes,
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Median,
        false,
        false,
        None,
        calibrated,
        Vec::new(),
    );
    let mut pixels = 0usize;
    let stats = net
        .drive(&mut engine, |engine, action| {
            match action {
                Action::PlannedGeometry(_) => {}
                Action::NativeStrip {
                    token,
                    tx,
                    ty,
                    tile_w,
                    row_start,
                    data,
                    ..
                } => {
                    for i in [0, data.len() / 8, data.len() / 4 - 1] {
                        let x = tx * side + i as u32 % tile_w;
                        let y = ty * side + row_start + i as u32 / tile_w;
                        let expected = r32ui::encode(f32::from(pixel(x, y)) + 49.0);
                        assert_eq!(
                            u32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap()),
                            expected,
                            "calibrated median pixel ({x}, {y})"
                        );
                    }
                    pixels += data.len() / 4;
                    engine.release(token);
                }
                other => panic!("{other:?}"),
            }
            Ok(())
        })
        .unwrap();
    let sim = stats.min_sim.unwrap();
    assert_eq!(pixels, (side * side) as usize);
    assert_eq!(sim.predicted_refetches, 0);
    assert_eq!(stats.blocks_fetched, MEDIAN_SCENES);
    assert!(engine.arena_peak() <= MEDIAN_BUDGET);
    for (col, row) in [(0, 0), (511, 500), (1023, 1023)] {
        let hit = engine
            .inspect_point_3857(
                f64::from(col) + 0.5,
                f64::from(side) - (f64::from(row) + 0.5),
            )
            .expect("warm composite band");
        assert!(hit.valid);
        assert_eq!(hit.contributors, MEDIAN_SCENES as u16);
        assert_eq!(hit.value, f64::from(pixel(col, row)) + 49.0);
    }
}
