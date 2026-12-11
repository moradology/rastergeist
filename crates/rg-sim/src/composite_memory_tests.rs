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
