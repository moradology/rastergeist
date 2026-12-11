//! End-to-end pruning differentials. TIFF padding is deliberately non-observable.
use super::*;
use cogzilla_raster::Affine2D;
use cogzilla_tiff::geotiff::*;
use rg_core::{PixelFormat, Rect};
use rg_exec::{Camera3857, Config, MosaicScene, NativeQuerySpec, NativeTileSpec, OutputSpec};
use rg_expr::{AbsVal, Expr, Program, Prune, Validity3, decide};
use rg_format::stats::BlockStatsTable;
use rg_kernel::ResampleMode;
use rg_plan::{InputBinding, ReprojTarget};

const W: u32 = 43;
const H: u32 = 27;
const TILE: u32 = 16;
const TAG: &str = "\"fixture-v1\"";

fn pixel(x: u32, y: u32, band: usize) -> u16 {
    let i = (x + y) as u16;
    match (x / TILE, band) {
        (0, 0) => 7 + i % 5, // water: red, nir
        (0, _) => 1 + i % 2,
        (1, 0) => 4 + i % 5, // urban: independent interval division straddles 0.6
        (1, _) => 3 + i % 8,
        (_, 0) => 1 + i % 2, // vegetation
        (_, _) => 16 + i % 6,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Sidecar {
    Absent,
    Good,
    Stale,
    ChangedSentinel,
    ForeignLossy,
}

fn file(band: usize) -> Vec<u8> {
    let spec = GeoTiffSpec {
        width: W,
        height: H,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: Some("65535"),
        bbox: [0., 0., W.into(), H.into()],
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
                    buf.extend(pixel(x, y, band).to_le_bytes());
                }
            }
        },
    )
    .to_vec()
}

fn table(mut file: &[u8], variant: Sidecar) -> BlockStatsTable {
    let mut cog = cogzilla_tiff::parse_cog(file).unwrap();
    if variant == Sidecar::ChangedSentinel {
        cog.nodata_f64 = Some(4.);
        cog.nodata = Some(4.);
    }
    let validator = if variant == Sidecar::Stale {
        "\"old\""
    } else {
        TAG
    };
    let size = file.len() as u64;
    let mut bytes = rg_index::index_stats(&mut file, &cog, size, validator, 5).unwrap();
    if variant == Sidecar::ForeignLossy {
        bytes[6] |= 1;
        bytes[40] ^= 1;
        let crc = rg_format::crc32c(&bytes[..92]);
        bytes[92..96].copy_from_slice(&crc.to_le_bytes());
    }
    BlockStatsTable::parse(bytes).unwrap()
}

fn engine(variant: Sidecar, paged: bool) -> (Engine, SimNet) {
    let mut engine = Engine::new(Config {
        streaming_band_rows: 8,
        coalesce_max_gap_bytes: 0,
        ..Config::default()
    });
    let mut net = SimNet::new(701, 43, 211);
    engine.set_ledger_residency(paged);
    let ids = [SourceId(0), SourceId(1)];
    for (band, id) in ids.into_iter().enumerate() {
        net.add_source(id, file(band), TAG);
    }
    engine.submit_probe(&ids);
    net.drive(&mut engine, |_, a| panic!("{a:?}")).unwrap();
    if variant != Sidecar::Absent {
        for id in ids {
            let table = table(&net.files[&id], variant);
            assert_eq!(engine.attach_stats(id, table), variant != Sidecar::Stale);
        }
    }
    (engine, net)
}

fn predicate(constant: bool) -> Program {
    let ndvi = Expr::norm_diff(Expr::band(1), Expr::band(0));
    Program::compile(&Expr::where_gt(
        ndvi.clone(),
        Expr::constant(0.6),
        if constant { Expr::constant(2.) } else { ndvi },
        Expr::div(Expr::constant(0.), Expr::constant(0.)),
    ))
    .unwrap()
}

fn inputs() -> Vec<InputBinding> {
    (0..2)
        .map(|i| InputBinding::fixed(SourceId(i), 0, 0))
        .collect()
}

fn window(format: PixelFormat, warp: bool, program: Program) -> QuerySpec {
    QuerySpec {
        inputs: inputs(),
        window: Rect::new(0, 0, W, H),
        program,
        reproj: warp.then(|| ReprojTarget {
            dst_crs: cogzilla_proj::CrsModel::from_epsg(3857).unwrap(),
            dst_pixel_to_crs: Affine2D::from_gdal([0.25, 1., 0., H as f64 + 0.25, 0., -1.]),
            width: W,
            height: H,
            patch_size: 8,
            resample_halo: 1,
        }),
        resample: ResampleMode::Bilinear,
        output: OutputSpec {
            format,
            ramp: None,
            histogram: Some((-1., 2., 32)),
        },
    }
}

#[test]
fn warped_and_aligned_fills_preserve_pixels_validity_and_histograms() {
    for format in [PixelFormat::Rgba8, PixelFormat::R32ui] {
        for warp in [false, true] {
            let query = window(format, warp, predicate(true));
            let (mut e, mut n) = engine(Sidecar::Absent, false);
            let (pixels, control) = n.run_query(&mut e, query.clone()).unwrap();
            for variant in [
                Sidecar::Good,
                Sidecar::ChangedSentinel,
                Sidecar::Stale,
                Sidecar::ForeignLossy,
            ] {
                let (mut e, mut n) = engine(variant, false);
                let (actual, stats) = n.run_query(&mut e, query.clone()).unwrap();
                assert_eq!(pixels, actual);
                assert_eq!(control.histogram, stats.histogram);
                if matches!(variant, Sidecar::Stale | Sidecar::ForeignLossy) {
                    assert_eq!(stats.native.units_pruned, 0);
                    assert_eq!(stats.blocks_fetched, control.blocks_fetched);
                } else {
                    assert!(stats.native.units_pruned > 0);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Device {
    Native(PixelFormat),
    Camera,
    Mosaic,
}

fn displayed(
    device: Device,
    sidecar: Sidecar,
) -> (BTreeMap<(u32, u32), Vec<u8>>, Vec<Vec<u8>>, QueryStats) {
    let paged = !matches!(device, Device::Native(_));
    let (mut e, mut net) = engine(sidecar, paged);
    let program = predicate(true);
    let camera = Camera3857 {
        bounds: [1.25, 2.5, 42., 26.],
        width: 60,
        height: 35,
    };
    let bins = Some((-1., 2., 17));
    match device {
        Device::Native(format) => {
            let cog = cogzilla_tiff::parse_cog(&net.files[&SourceId(0)]).unwrap();
            let mut tiles = Vec::new();
            for ty in 0..H.div_ceil(TILE) {
                for tx in 0..W.div_ceil(TILE) {
                    tiles.push(NativeTileSpec {
                        tile_id: tiles.len() as u32,
                        primary_ifd: 0,
                        tx,
                        ty,
                        valid_rect: NativeTileSpec::physical(cog.full_res(), tx, ty),
                    });
                }
            }
            e.submit_native(NativeQuerySpec {
                tiles,
                inputs: inputs(),
                program,
                output_format: format,
                have: vec![],
                band_rows: 8,
            });
        }
        Device::Camera => {
            e.submit_native_camera_with_sketch(inputs(), camera, program, vec![], bins);
        }
        Device::Mosaic => {
            e.submit_native_mosaic_with_sketch(
                vec![
                    MosaicScene {
                        inputs: vec![inputs()[1], inputs()[0]],
                        bounds: None,
                    },
                    MosaicScene {
                        inputs: inputs(),
                        bounds: None,
                    },
                ],
                camera,
                program,
                Default::default(),
                true,
                bins,
            );
        }
    }
    let mut strips = BTreeMap::new();
    let mut manifests = Vec::new();
    let stats = net
        .drive(&mut e, |e, a| {
            match a {
                Action::NativeView(bytes) => manifests.push(bytes),
                Action::NativeStrip {
                    tile_id,
                    row_start,
                    data,
                    token,
                    ..
                } => {
                    assert!(strips.insert((tile_id, row_start), data.to_vec()).is_none());
                    e.release(token);
                }
                _ => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap();
    assert!(!strips.is_empty());
    assert_eq!(!manifests.is_empty(), paged);
    (strips, manifests, stats)
}

#[test]
fn native_camera_mosaic_preserve_strip_words_clip_analytics_and_residency_manifests() {
    for device in [
        Device::Native(PixelFormat::R32ui),
        Device::Native(PixelFormat::Rgba8),
        Device::Camera,
        Device::Mosaic,
    ] {
        let (pixels, manifests, control) = displayed(device, Sidecar::Absent);
        for variant in [
            Sidecar::Good,
            Sidecar::ChangedSentinel,
            Sidecar::Stale,
            Sidecar::ForeignLossy,
        ] {
            let (actual, actual_manifests, stats) = displayed(device, variant);
            assert_eq!(pixels, actual);
            assert_eq!(manifests, actual_manifests);
            assert_eq!(control.sketch, stats.sketch);
            assert_eq!(control.histogram, stats.histogram);
            assert_eq!(
                stats.native.units_pruned > 0,
                matches!(variant, Sidecar::Good | Sidecar::ChangedSentinel)
            );
        }
    }
}

#[test]
fn ndvi_prune_efficiency_against_decoded_output() {
    let program = predicate(false);
    let query = window(PixelFormat::R32ui, false, program.clone());
    let (mut e, mut net) = engine(Sidecar::Absent, false);
    let (pixels, control) = net.run_query(&mut e, query.clone()).unwrap();
    let (mut e, mut net) = engine(Sidecar::Good, false);
    let (actual, stats) = net.run_query(&mut e, query).unwrap();
    assert_eq!(actual, pixels);
    assert_eq!(stats.histogram, control.histogram);
    let mut optimal = 0;
    let mut naive = 0;
    for y0 in (0..H).step_by(8) {
        for x0 in (0..W).step_by(TILE as usize) {
            let y1 = (y0 + 8).min(H);
            let x1 = (x0 + TILE).min(W);
            if (y0..y1).all(|y| {
                (x0..x1).all(|x| {
                    let at = ((y * W + x) * 4) as usize;
                    pixels[at..at + 4] == rg_core::r32ui::NODATA.to_le_bytes()
                })
            }) {
                optimal += 1;
            }
            let abs = [0, 1].map(|band| {
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                let block_y = y0 / TILE * TILE;
                for y in block_y..(block_y + TILE).min(H) {
                    for x in x0..x1 {
                        let v = f32::from(pixel(x, y, band));
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                AbsVal {
                    validity: Validity3::AllValid,
                    lo,
                    hi,
                    nan: false,
                }
            });
            naive += u32::from(decide(program.eval_interval(&abs)) == Prune::Nodata);
        }
    }
    let refined = stats.min_sim.unwrap().pruned.units_nodata;
    assert!(refined * 10 >= optimal * 8);
    assert!(naive < refined);
    println!(
        "NDVI > 0.6: optimal {optimal}, naive {naive}, refined {refined}, bytes {} -> {}, blocks {} -> {}, lanes {} -> {}",
        control.issued_block_bytes,
        stats.issued_block_bytes,
        control.blocks_fetched,
        stats.blocks_fetched,
        control.native.evaluated_lanes,
        stats.native.evaluated_lanes
    );
}

#[test]
fn overview_stats_never_certify_a_fill() {
    let bytes = include_bytes!("../../../js/demo/fixtures/seam_3857.tif");
    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(701, 43, 211);
    let id = SourceId(0);
    net.add_source(id, bytes.to_vec(), TAG);
    engine.submit_probe(&[id]);
    net.drive(&mut engine, |_, a| panic!("{a:?}")).unwrap();
    assert!(engine.attach_stats(id, table(bytes, Sidecar::Good)));
    let expr = Expr::where_gt(
        Expr::band(0),
        Expr::constant(-1.),
        Expr::constant(3.),
        Expr::constant(4.),
    );
    let mut query = window(PixelFormat::R32ui, false, Program::compile(&expr).unwrap());
    query.inputs = vec![InputBinding::fixed(id, 1, 0)];
    query.window = Rect::new(0, 0, 16, 16);
    let (_, stats) = net.run_query(&mut engine, query).unwrap();
    assert_eq!(stats.native.units_pruned, 0);
    assert!(stats.blocks_fetched > 0);
}

#[test]
fn provisional_quantiles_precede_the_first_data_request() {
    let (mut e, _net) = engine(Sidecar::Good, false);
    let qid = e.submit(window(
        PixelFormat::R32ui,
        false,
        Program::compile(&Expr::band(0)).unwrap(),
    ));
    let Action::ProvisionalStretch {
        query,
        p02,
        p98,
        approx,
    } = e.poll(WorkBudget::UNLIMITED)
    else {
        panic!("expected provisional before data")
    };
    assert_eq!(query, qid);
    assert_eq!(approx, "block-footprint");
    // Full image, block-aligned union: the red band has exact P02=1, P98=11.
    assert!(
        (p02 - 1.).abs() < 0.04 && (p98 - 11.).abs() < 0.35,
        "{p02}, {p98}"
    );
    assert!(matches!(
        e.poll(WorkBudget::UNLIMITED),
        Action::Fetch { .. }
    ));
}

#[test]
fn report_block_footprint_error_on_a_clipped_view() {
    let (mut e, _) = engine(Sidecar::Good, false);
    let mut query = window(
        PixelFormat::R32ui,
        false,
        Program::compile(&Expr::band(0)).unwrap(),
    );
    let rect = Rect::new(14, 8, 33, 23);
    query.window = rect;
    e.submit(query);
    let Action::ProvisionalStretch { p02, p98, .. } = e.poll(WorkBudget::UNLIMITED) else {
        panic!("expected a block-footprint estimate");
    };
    let mut values: Vec<_> = (rect.y0..rect.y1)
        .flat_map(|y| (rect.x0..rect.x1).map(move |x| pixel(x, y, 0)))
        .collect();
    values.sort_unstable();
    let exact = |rank: usize| f32::from(values[(values.len() - 1) * rank / 100]);
    println!(
        "clipped viewport P02 {p02:.4} vs {}, P98 {p98:.4} vs {}",
        exact(2),
        exact(98)
    );
}

#[test]
fn joint_sketch_requires_exact_bytecode_physical_band_order_and_coverage() {
    use rg_format::stats::program::append_programs;
    for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
        let spec = GeoTiffSpec {
            width: W,
            height: H,
            sample: GeoTiffSample::U16,
            bands: 2,
            layout,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[0],
            sample_format_tag: true,
            nodata: Some("65535"),
            bbox: [0., 0., W.into(), H.into()],
            epsg: 3857,
        };
        let file = write_geotiff_with_options(
            &spec,
            GeoTiffWriteOptions {
                tile_size: Some(TILE),
                compression: rg_format::TiffCompression::Deflate,
                ..Default::default()
            },
            |buf| {
                for i in 0..2 * W * H {
                    let (px, band) = match layout {
                        GeoTiffLayout::Chunky => (i / 2, i % 2),
                        GeoTiffLayout::Planar => (i % (W * H), i / (W * H)),
                    };
                    buf.extend(pixel(px % W, px / W, band as usize).to_le_bytes());
                }
            },
        );
        let cog = cogzilla_tiff::parse_cog(&file).unwrap();
        let size = file.len() as u64;
        let mut src = file.as_ref();
        let raw = rg_index::index_stats(&mut src, &cog, size, TAG, 5).unwrap();
        let ndvi = Expr::norm_diff(Expr::band(1), Expr::band(0));
        let program = Program::compile(&ndvi).unwrap();
        let mut indexed =
            rg_index::index_program(&mut src, &cog, size, 5, &program, &[0, 1]).unwrap();
        // Missing one corner tile (11x11) drops coverage just below 90%.
        let edge = indexed.blocks.remove(&(0, 5)).unwrap();
        let partial = append_programs(raw.clone(), std::slice::from_ref(&indexed)).unwrap();
        indexed.blocks.insert((0, 5), edge);
        let good = append_programs(raw.clone(), &[indexed]).unwrap();
        for (stats, bands, expr, want) in [
            (&raw, [0, 1], ndvi.clone(), false),
            (&partial, [0, 1], ndvi.clone(), false),
            (&good, [1, 0], ndvi.clone(), false),
            (
                &good,
                [0, 1],
                Expr::add(ndvi.clone(), Expr::constant(0.25)),
                false,
            ),
            (&good, [0, 1], ndvi.clone(), true),
        ] {
            let mut net = SimNet::new(19, 100, 300);
            net.add_source(SourceId(0), file.to_vec(), TAG);
            let mut e = Engine::new(Config::default());
            e.submit_probe(&[SourceId(0)]);
            net.drive(&mut e, |_, a| panic!("{a:?}")).unwrap();
            assert!(e.attach_stats(SourceId(0), BlockStatsTable::parse(stats.clone()).unwrap()));
            let mut query = window(PixelFormat::R32ui, false, Program::compile(&expr).unwrap());
            query.inputs = bands
                .map(|b| InputBinding::fixed(SourceId(0), 0, b))
                .to_vec();
            e.submit(query);
            let first = e.poll(WorkBudget::UNLIMITED);
            if want {
                let Action::ProvisionalStretch { p02, p98, .. } = first else {
                    panic!("{first:?}")
                };
                let mut concrete: Vec<_> = (0..H)
                    .flat_map(|y| {
                        (0..W).map(move |x| {
                            let red = f32::from(pixel(x, y, 0));
                            let nir = f32::from(pixel(x, y, 1));
                            (nir - red) / (nir + red)
                        })
                    })
                    .collect();
                concrete.sort_by(f32::total_cmp);
                assert!((p02 - concrete[concrete.len() * 2 / 100]).abs() < 0.025);
                assert!((p98 - concrete[concrete.len() * 98 / 100]).abs() < 0.025);
            } else {
                assert!(matches!(first, Action::Fetch { .. }), "{first:?}");
            }
        }
    }
}

#[test]
fn raw_gpu_band_output_preserves_source_planes_and_selects_the_requested_sketch() {
    let camera = Camera3857 {
        bounds: [0., 0., W.into(), H.into()],
        width: W,
        height: H,
    };
    for program in [Program::compile(&Expr::band(1)).unwrap(), predicate(true)] {
        let render = |variant| {
            let (mut e, mut net) = engine(variant, true);
            e.set_gpu_expr(true);
            let id = e.submit_native_camera(inputs(), camera, program.clone(), vec![]);
            let Action::GpuLayer(manifest) = e.poll(WorkBudget::UNLIMITED) else {
                panic!("expected raw GPU layer")
            };
            if variant == Sidecar::Good && program.linear_form().is_some() {
                let Action::ProvisionalStretch { query, p98, .. } = e.poll(WorkBudget::UNLIMITED)
                else {
                    panic!("expected NIR sketch before raw data fetch")
                };
                assert_eq!(id, query);
                assert!((p98 - 21.).abs() < 0.7, "NIR P98: {p98}");
            }
            let mut strips = BTreeMap::new();
            let stats = net
                .drive(&mut e, |e, a| {
                    let Action::NativeBandStrip {
                        pool,
                        tile,
                        row_start,
                        data,
                        token,
                        ..
                    } = a
                    else {
                        panic!("{a:?}")
                    };
                    strips.insert((pool, tile.tile_id, row_start), data.to_vec());
                    e.release(token);
                    Ok(())
                })
                .unwrap();
            assert!(stats.blocks_fetched > 0 && !strips.is_empty());
            assert_eq!(stats.native.units_pruned, 0);
            (manifest, strips)
        };
        assert_eq!(render(Sidecar::Absent), render(Sidecar::Good));
    }
}

#[test]
fn cold_packed_stats_emit_provisional_stretch_before_fetch_and_never_prune_stale_packs() {
    use rg_exec::{IndexOrigin, InstallStatus, PackTrust};

    let origin = IndexOrigin::Pack { pack_rev: [7; 16] };

    // (a) Fresh cold query with a valid verified pack + embedded stats:
    //     ProvisionalStretch must fire strictly BEFORE the first data Action::Fetch.
    {
        let f0 = file(0);
        let (_, chunks) = rg_index::snapshot(&mut &f0[..]).unwrap();
        let mut e = Engine::new(Config::default());
        assert_eq!(
            e.install_pack_snapshot(
                SourceId(0),
                chunks,
                Some(TAG.into()),
                f0.len() as u64,
                origin,
                None,
                PackTrust::Verified,
            ),
            InstallStatus::Installed
        );
        assert!(e.attach_stats(SourceId(0), table(&f0, Sidecar::Good)));

        let mut q = window(
            PixelFormat::R32ui,
            false,
            Program::compile(&Expr::band(0)).unwrap(),
        );
        q.inputs = vec![InputBinding::fixed(SourceId(0), 0, 0)];
        let qid = e.submit(q);

        let Action::ProvisionalStretch {
            query,
            p02,
            p98,
            approx,
        } = e.poll(WorkBudget::UNLIMITED)
        else {
            panic!("expected cold packed ProvisionalStretch before first data Fetch");
        };
        assert_eq!(query, qid);
        assert_eq!(approx, "block-footprint");
        assert!(
            (p02 - 1.).abs() < 0.04 && (p98 - 11.).abs() < 0.35,
            "{p02}, {p98}"
        );
        let Action::Fetch { offset, .. } = e.poll(WorkBudget::UNLIMITED) else {
            panic!("expected data Fetch immediately after ProvisionalStretch");
        };
        assert!(offset > 0, "cold packed render must fetch data, not header");
    }

    // (b) Fresh cold query with a STALE pack + matching stale stats where every
    //     unit would be eligible for a constant fill if pruning trusted unconfirmed
    //     pack stats: pruning must NOT suppress the live fetch, the stale validator
    //     must trigger PackStale invalidation + retry, and final output must be
    //     bit-identical to the live control.
    {
        let live_f0 = file(0);
        let stale_spec = GeoTiffSpec {
            width: W,
            height: H,
            sample: GeoTiffSample::U16,
            bands: 1,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: Some("65535"),
            bbox: [0., 0., W.into(), H.into()],
            epsg: 3857,
        };
        let stale_f0 = write_geotiff_with_options(
            &stale_spec,
            GeoTiffWriteOptions {
                tile_size: Some(TILE),
                compression: rg_format::TiffCompression::Deflate,
                ..Default::default()
            },
            |buf| {
                for _ in 0..(W * H) {
                    buf.extend(100u16.to_le_bytes());
                }
            },
        )
        .to_vec();
        let stale_tag = "\"stale-v0\"";
        let stale_cog = cogzilla_tiff::parse_cog(&stale_f0).unwrap();
        let stale_stats_bytes = rg_index::index_stats(
            &mut &stale_f0[..],
            &stale_cog,
            stale_f0.len() as u64,
            stale_tag,
            5,
        )
        .unwrap();
        let stale_table = BlockStatsTable::parse(stale_stats_bytes).unwrap();

        // Every stale pixel is 100 > 50 -> would prune every unit to Const(2.0).
        // Live pixels are in 1..=11 -> never > 50.
        let expr = Expr::where_gt(
            Expr::band(0),
            Expr::constant(50.),
            Expr::constant(2.),
            Expr::band(0),
        );
        let mut q = window(PixelFormat::R32ui, false, Program::compile(&expr).unwrap());
        q.inputs = vec![InputBinding::fixed(SourceId(0), 0, 0)];

        // Live control
        let mut ctrl_net = SimNet::new(701, 43, 211);
        ctrl_net.add_source(SourceId(0), live_f0.clone(), TAG);
        let mut ctrl_e = Engine::new(Config::default());
        let (expected_pixels, expected_stats) = ctrl_net.run_query(&mut ctrl_e, q.clone()).unwrap();

        // Cold stale pack + matching stale stats
        let mut net = SimNet::new(701, 43, 211);
        net.add_source(SourceId(0), live_f0, TAG);
        let mut e = Engine::new(Config::default());
        let (_, stale_chunks) = rg_index::snapshot(&mut &stale_f0[..]).unwrap();
        assert_eq!(
            e.install_pack_snapshot(
                SourceId(0),
                stale_chunks,
                Some(stale_tag.into()),
                stale_f0.len() as u64,
                origin,
                None,
                PackTrust::Verified,
            ),
            InstallStatus::Installed
        );
        assert!(e.attach_stats(SourceId(0), stale_table));

        let (actual_pixels, actual_stats) = net.run_query(&mut e, q).unwrap();
        assert_eq!(actual_pixels, expected_pixels);
        assert_eq!(actual_stats.histogram, expected_stats.histogram);
        assert_eq!(actual_stats.native.units_pruned, 0);
        assert!(actual_stats.blocks_fetched > 0);
        assert!(
            actual_stats.bytes_ingested_metadata > 0,
            "stale pack must trigger live fallback probe"
        );
    }
}

#[test]
fn predecode_mosaic_witness_requires_confirmed_finite_output() {
    const DIM: u32 = 64;
    #[derive(Clone, Copy, PartialEq)]
    enum Fixture {
        Live,
        ColdPacks,
        ColdLower,
        RepeatView,
        NanOutput,
        CoarseHoles,
    }
    use Fixture::*;
    let render = |enabled, sidecar, holes: bool, fixture: Fixture, analytics: bool, paged: bool| {
        let repeat = fixture == RepeatView;
        let mut e = Engine::new(Config {
            predecode_occlusion: enabled,
            page_size: TILE,
            streaming_band_rows: 8,
            ..Config::default()
        });
        e.set_ledger_residency(paged);
        e.set_lut_opaque(true);
        let mut net = SimNet::new(701, 41, 173);
        for n in 0..2 {
            let id = SourceId(n);
            let wide = repeat && n == 0;
            let mut f = write_geotiff_with_options(
                &GeoTiffSpec {
                    width: DIM,
                    height: DIM,
                    bands: 1,
                    sample: if wide {
                        GeoTiffSample::F64
                    } else {
                        GeoTiffSample::U16
                    },
                    layout: GeoTiffLayout::Chunky,
                    photometric: GeoTiffPhotometric::MinIsBlack,
                    extra_samples: &[],
                    sample_format_tag: true,
                    nodata: Some("65535"),
                    bbox: [0., 0., DIM.into(), DIM.into()],
                    epsg: 3857,
                },
                GeoTiffWriteOptions {
                    tile_size: Some(if wide {
                        32
                    } else if repeat {
                        DIM
                    } else {
                        TILE
                    }),
                    compression: if repeat || fixture == CoarseHoles {
                        rg_format::TiffCompression::None
                    } else {
                        rg_format::TiffCompression::Deflate
                    },
                    overviews: n == 0 || fixture == CoarseHoles,
                    ..Default::default()
                },
                |buf| {
                    for y in 0..DIM {
                        for x in 0..DIM {
                            let value = if fixture == NanOutput {
                                (x % TILE + 3 * (y % TILE)) as u16
                            } else if holes && x % TILE == 1 && y % TILE == 2 {
                                u16::MAX
                            } else {
                                (n * 4096 + y * DIM + x) as u16
                            };
                            if wide {
                                buf.extend_from_slice(&f64::from(value).to_le_bytes())
                            } else {
                                buf.extend_from_slice(&value.to_le_bytes())
                            }
                        }
                    }
                },
            )
            .to_vec();
            if fixture == ColdPacks || fixture == ColdLower && n == 0 {
                let (_, chunks) = rg_index::snapshot(&mut &f[..]).unwrap();
                e.install_pack_snapshot(
                    id,
                    chunks,
                    Some(TAG.into()),
                    f.len() as u64,
                    rg_exec::IndexOrigin::Pack { pack_rev: [3; 16] },
                    None,
                    rg_exec::PackTrust::Verified,
                );
            }
            if fixture == CoarseHoles && n == 1 {
                for level in cogzilla_tiff::parse_cog(&f).unwrap().ifds.iter().skip(1) {
                    for (&offset, &len) in level.tile_offsets.iter().zip(&level.tile_byte_counts) {
                        f[offset as usize..(offset + u64::from(len)) as usize].fill(255);
                    }
                }
            }
            net.add_source(id, f, TAG);
        }
        if fixture != ColdPacks {
            e.submit_probe(if fixture == ColdLower {
                &[SourceId(1)]
            } else {
                &[SourceId(0), SourceId(1)]
            });
            net.drive(&mut e, |_, a| panic!("{a:?}")).unwrap();
        }
        let src = SourceId(1);
        assert_eq!(
            e.attach_stats(src, table(&net.files[&src], sidecar)),
            sidecar != Sidecar::Stale
        );
        let camera = Camera3857 {
            bounds: [0., 0., DIM.into(), DIM.into()],
            width: DIM,
            height: DIM,
        };
        let submit = |e: &mut Engine| {
            e.submit_native_mosaic_with_pixels(
                (0..2)
                    .map(|n| MosaicScene {
                        inputs: vec![InputBinding::auto(SourceId(n), 0)],
                        bounds: None,
                    })
                    .collect(),
                rg_plan::PageCamera {
                    camera,
                    projection: None,
                    nearest: repeat,
                },
                Program::compile(&if fixture == NanOutput {
                    Expr::sqrt(Expr::sub(Expr::band(0), Expr::constant(32.)))
                } else {
                    Expr::band(0)
                })
                .unwrap(),
                Default::default(),
                rg_mosaic::ResidentPixels {
                    bilinear: !repeat,
                    ..Default::default()
                },
                analytics,
                Some((0., 9000., 64)),
            )
        };
        submit(&mut e);
        let mut frames = [
            vec![0u32; (DIM * DIM) as usize],
            vec![0u32; (DIM * DIM) as usize],
        ];
        let mut legacy_ids = BTreeMap::new();
        let mut groups = BTreeMap::new();
        let mut manifest = Vec::new();
        let stats = net
            .drive(&mut e, |e, a| {
                match a {
                    Action::PlannedGeometry(tiles) => {
                        for (scene, mesh) in tiles {
                            legacy_ids.insert(mesh.tile.tile_id, scene);
                        }
                    }
                    Action::NativeView(bytes) => {
                        for s in rg_exec::manifest_v4::decode(&bytes).unwrap().scenes {
                            groups.insert(s.group, s.index as usize);
                        }
                        manifest = bytes;
                    }
                    Action::NativeStrip {
                        query,
                        tile_id,
                        ifd,
                        tx,
                        ty,
                        row_start,
                        tile_w,
                        data,
                        token,
                        ..
                    } => {
                        if ifd == 0 {
                            let scene = if paged {
                                groups[&e.strip_group(query, tile_id)]
                            } else {
                                legacy_ids[&tile_id]
                            };
                            let target = &mut frames[scene];
                            for (dy, row) in data.chunks_exact(tile_w as usize * 4).enumerate() {
                                let at = ((ty * tile_w + row_start + dy as u32) * DIM + tx * tile_w)
                                    as usize;
                                for (i, p) in row.chunks_exact(4).enumerate() {
                                    target[at + i] = u32::from_le_bytes(p.try_into().unwrap());
                                }
                            }
                        }
                        e.release(token);
                    }
                    _ => panic!("{a:?}"),
                }
                Ok(())
            })
            .unwrap();
        let [lower, upper] = frames;
        let pixels: Vec<_> = lower
            .into_iter()
            .zip(upper)
            .map(|(lo, hi)| if hi != 0 { hi } else { lo })
            .collect();
        for (i, &word) in pixels.iter().enumerate() {
            let (x, y) = (i as u32 % DIM, i as u32 / DIM);
            let expected = if fixture == NanOutput {
                rg_core::r32ui::encode(((x % TILE + 3 * (y % TILE)) as f32 - 32.).sqrt())
            } else if holes && x % TILE == 1 && y % TILE == 2 {
                0
            } else {
                rg_core::r32ui::encode((4096 + i) as f32)
            };
            assert_eq!(word, expected);
        }
        let mut manifests = vec![manifest];
        if repeat {
            submit(&mut e);
            let warm = net
                .drive(&mut e, |e, a| {
                    match a {
                        Action::NativeView(bytes) => manifests.push(bytes),
                        Action::NativeStrip { token, .. } => e.release(token),
                        _ => panic!("{a:?}"),
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(warm.blocks_fetched, 0);
            assert_eq!(manifests.len(), 2);
        }
        (pixels, (manifests, legacy_ids), stats)
    };
    // Capture both command streams on the same engine. COMMITs are emitted
    // one view after the strips that completed their slots.
    let run = |witness| render(witness, Sidecar::Good, false, RepeatView, false, true);
    let (_, (control, _), baseline) = run(false);
    let (_, (witnessed, _), optimized) = run(true);
    // The control fetches the 8192-byte lower overview and commits its four
    // pages. Its bytes must survive for a future view that exposes it.
    assert_eq!(baseline.blocks_fetched, 2);
    assert_eq!(baseline.issued_block_bytes, 2 * 8192);
    assert_eq!(optimized.issued_block_bytes, baseline.issued_block_bytes);
    for ((a, b), (len, expected_crc)) in control
        .iter()
        .zip(&witnessed)
        .zip([(1376, 0x595647c8), (1296, 0x239ce646)])
    {
        let crc = |data: &[u8]| {
            let mut c = flate2::Crc::new();
            c.update(data);
            c.sum()
        };
        println!("repeat-view manifest: {len} bytes, CRC32 {:08x}", crc(a));
        assert_eq!(a.len(), len);
        assert_eq!(crc(a), expected_crc);
        assert_eq!(crc(b), expected_crc);
        assert_eq!(a, b);
    }
    for paged in [true, false] {
        let (_, _, mixed) = render(true, Sidecar::Good, false, ColdLower, false, paged);
        assert_eq!(mixed.initial_hidden_units, 0, "unconfirmed lower geometry");

        for (variant, holes, fixture, analytics) in [
            (Sidecar::Good, false, Live, false),
            (Sidecar::Good, false, Live, true),
            (Sidecar::Good, false, CoarseHoles, false),
            (Sidecar::Good, false, NanOutput, false),
            (Sidecar::Stale, false, Live, false),
            (Sidecar::ForeignLossy, false, Live, false),
            (Sidecar::Good, true, Live, false),
            (Sidecar::Good, false, ColdPacks, false),
        ] {
            let (pixels, manifest, control) =
                render(false, variant, holes, fixture, analytics, paged);
            let (actual, m, stats) = render(true, variant, holes, fixture, analytics, paged);
            assert_eq!(actual, pixels);
            assert_eq!(m, manifest);
            assert_eq!(stats.histogram, control.histogram);
            assert_eq!(stats.sketch, control.sketch);
            if variant == Sidecar::Good
                && !holes
                && (fixture == Live || fixture == CoarseHoles && !paged)
            {
                println!(
                    "predecode (analytics={analytics}): {} -> {} blocks, {} -> {} bytes, {} strips hidden",
                    control.blocks_fetched,
                    stats.blocks_fetched,
                    control.issued_block_bytes,
                    stats.issued_block_bytes,
                    stats.initial_hidden_units
                );
                assert!(stats.initial_hidden_units > 0);
                assert!(stats.issued_block_bytes <= control.issued_block_bytes);
                if fixture == CoarseHoles {
                    assert_eq!(control.issued_block_bytes - stats.issued_block_bytes, 8192);
                }
            } else {
                assert_eq!(stats.initial_hidden_units, 0);
                assert_eq!(stats.blocks_fetched, control.blocks_fetched);
            }
        }
    }
}
