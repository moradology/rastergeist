//! A seed controls the actor scheduler and the transport chunking. The local
//! oracle reads exactly the same TIFF bytes with no workers installed.
use std::{collections::BTreeMap, sync::Arc};

use cogzilla_tiff::geotiff::*;
use rg_format::{CogIndex, parse_cog};
use rg_core::{PixelFormat, Rect, SourceId};
use rg_exec::{Action, Config, Engine, MosaicScene, OutputSpec, QuerySpec, QueryStats};
use rg_expr::{Expr, Program};
use rg_format::{TiffCompression as Compression, TiffPredictor as Predictor};
use rg_kernel::ResampleMode;
use rg_plan::{Camera3857, InputBinding};

use super::SimNet;
use super::early_stop_tests::{cog_file, lzw_cog};
use super::pool::{Fault, PoolConfig, PoolStats, SimPool};

fn seeds() -> std::ops::RangeInclusive<u64> {
    let n = std::env::var("RG_POOL_SEEDS").map_or(64, |v| v.parse().unwrap());
    assert!(n > 0);
    1..=n
}

#[derive(Clone)]
struct Fixture {
    name: &'static str,
    bytes: Vec<u8>,
    index: CogIndex,
}

impl Fixture {
    fn new(name: &'static str, bytes: Vec<u8>) -> Self {
        Self {
            name,
            index: parse_cog(&bytes).unwrap(),
            bytes,
        }
    }
}

fn p3_fixture() -> Fixture {
    let raw: Vec<_> = (0..512)
        .flat_map(|i| (2.0_f32 + (i as f32).sin()).to_le_bytes())
        .collect();
    let opts = GeoTiffWriteOptions {
        tile_size: Some(16),
        compression: Compression::Deflate,
        predictor: Some(Predictor::FloatingPoint),
        ..Default::default()
    };
    Fixture::new(
        "deflate-p3",
        encode_geotiff_f32_with_options(32, 16, &raw, [0., 0., 32., 16.], 3857, false, opts)
            .to_vec(),
    )
}

fn jpeg_fixture(tables: bool, photometric: u16) -> Fixture {
    let mut f = Fixture::new("jpeg", super::native_tests::jpeg_fixture());
    let ifd = &mut Arc::make_mut(&mut f.index.ifds)[0];
    ifd.photometric = photometric;
    if !tables {
        let tables = ifd.jpeg_tables.take().unwrap();
        let off = ifd.tile_offsets[0] as usize;
        let len = ifd.tile_byte_counts[0] as usize;
        let mut full = tables[..tables.len() - 2].to_vec();
        full.extend_from_slice(&f.bytes[off + 2..off + len]);
        ifd.tile_offsets = vec![f.bytes.len() as u64].into();
        ifd.tile_byte_counts = vec![full.len() as u32].into();
        f.bytes.extend(full);
    }
    f
}

fn fixtures() -> Vec<Fixture> {
    let mut v: Vec<_> = [
        ("raw", Compression::None, Predictor::None),
        ("deflate-p1", Compression::Deflate, Predictor::None),
        ("deflate-p2", Compression::Deflate, Predictor::HorizontalInt),
        ("zstd", Compression::Zstd, Predictor::HorizontalInt),
    ]
    .into_iter()
    .map(|(name, c, p)| Fixture::new(name, cog_file(32, 16, 16, c, p)))
    .collect();
    v.push(p3_fixture());
    let (bytes, index) = lzw_cog(32, 16, 16, true);
    v.push(Fixture {
        name: "lzw",
        bytes,
        index,
    });
    for tables in [false, true] {
        for p in [2, 6] {
            v.push(jpeg_fixture(tables, p));
        }
    }
    v
}

fn window(f: &Fixture, rect: Rect) -> QuerySpec {
    QuerySpec {
        inputs: vec![InputBinding::fixed(
            SourceId(0),
            0,
            u16::from(f.name == "jpeg"),
        )],
        window: rect,
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: Some((0., 4096., 13)),
        },
    }
}

fn setup(
    files: &[&Fixture],
    workers: u8,
    seed: u64,
    chunks: (usize, usize),
    fault: Fault,
) -> (Engine, SimPool) {
    let config = PoolConfig {
        workers,
        slab_bytes: 128,
        window_rows: 3,
        ..Default::default()
    };
    setup_with(files, config, seed, chunks, fault, 512)
}

fn setup_with(
    files: &[&Fixture],
    config: PoolConfig,
    seed: u64,
    chunks: (usize, usize),
    fault: Fault,
    span: u64,
) -> (Engine, SimPool) {
    let cfg = Config {
        arena_bytes: 24 << 20,
        streaming_band_rows: 4,
        coalesce_max_span_bytes: span,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg);
    let mut net = SimNet::new(seed ^ 0x7ae0, chunks.0, chunks.1);
    for (i, f) in files.iter().enumerate() {
        let id = SourceId(i as u32);
        engine.register_source_index(id, f.index.clone());
        net.add_source(id, f.bytes.clone(), "v1");
    }
    let pool = SimPool::new(&mut engine, net, seed, config, fault).unwrap();
    (engine, pool)
}

fn chunks(seed: u64) -> (usize, usize) {
    [(1, 64), (64, 4096), (4096, 262144)][seed as usize % 3]
}

fn render_window(
    engine: &mut Engine,
    pool: &mut SimPool,
    query: &QuerySpec,
    initial: Option<QuerySpec>,
) -> (Vec<u8>, QueryStats) {
    let active = std::cell::Cell::new(engine.submit(initial.unwrap_or_else(|| query.clone())));
    let mut frames = BTreeMap::new();
    let pixels = (query.window.width() * query.window.height()) as usize;
    let stats = pool
        .drive(
            engine,
            |engine, action| {
                let Action::Emit {
                    query: id,
                    rect,
                    data,
                    token,
                    ..
                } = action
                else {
                    return Err(format!("unexpected output {action:?}"));
                };
                let (canvas, written) = frames
                    .entry(id)
                    .or_insert_with(|| (vec![0xff; pixels * 4], 0usize));
                for (y, src) in data.chunks_exact(rect.width() as usize * 4).enumerate() {
                    let offset = ((y + rect.y0 as usize) * query.window.width() as usize
                        + rect.x0 as usize)
                        * 4;
                    canvas[offset..offset + src.len()].copy_from_slice(src);
                }
                *written += data.len();
                engine.release(token);
                Ok(())
            },
            |e| {
                active.set(e.submit(query.clone()));
            },
        )
        .unwrap();
    let (canvas, written) = frames
        .remove(&active.get())
        .expect("replacement query emitted");
    assert_eq!(written, pixels * 4);
    (canvas, stats)
}

fn assert_identical(local: &(Vec<u8>, QueryStats), actual: &(Vec<u8>, QueryStats)) {
    assert_eq!(actual.0, local.0);
    assert_eq!(actual.1.histogram, local.1.histogram);
    assert!(actual.1.histogram.as_ref().unwrap().valid_count > 0);
}

#[test]
fn pool_codec_matrix() {
    for f in fixtures() {
        let rect = Rect::new(0, 0, f.index.full_res().width, f.index.full_res().height);
        let q = window(&f, rect);
        for seed in seeds() {
            let (mut engine, mut pool) = setup(&[&f], 0, seed, chunks(seed), Fault::None);
            let local = render_window(&mut engine, &mut pool, &q, None);
            if f.name == "jpeg" {
                let (mut engine, mut pool) = setup(&[&f], 0, seed, chunks(seed), Fault::None);
                engine.set_external_jpeg(true);
                assert_identical(&local, &render_window(&mut engine, &mut pool, &q, None));
                assert_eq!(pool.stats.external_decodes, 1);
            }
            for k in 1..=4 {
                let (mut engine, mut pool) = setup(&[&f], k, seed, chunks(seed), Fault::None);
                if f.name == "jpeg" && seed % 2 == 1 {
                    engine.set_external_jpeg(true);
                }
                let result = render_window(&mut engine, &mut pool, &q, None);
                assert_identical(&local, &result);
                assert_eq!(local.1.early_stop, result.1.early_stop);
                let prediction = result.1.min_sim.unwrap();
                let refetches = result.1.blocks_fetched as usize - prediction.unique_blocks;
                assert_eq!(refetches, prediction.predicted_refetches);
                assert_eq!(
                    result.1.blocks_evicted as usize,
                    prediction.predicted_refetches
                );
                assert!(
                    pool.stats.remote_fetches > 0 && pool.stats.strips > 0,
                    "{} K={k} seed={seed} fell back locally",
                    f.name
                );
                for fault in [
                    Fault::Crash,
                    Fault::StaleEpoch,
                    Fault::CancelQueued,
                    Fault::Http503,
                    Fault::Truncated206,
                ] {
                    let (mut engine, mut pool) = setup(&[&f], k, seed, chunks(seed), fault);
                    if f.name == "jpeg" && seed % 2 == 1 {
                        engine.set_external_jpeg(true);
                    }
                    let result = render_window(&mut engine, &mut pool, &q, None);
                    assert_identical(&local, &result);
                    assert!(
                        pool.stats.fault_injected && pool.stats.remote_fetches > 0,
                        "{} seed={seed}, k={k}, {fault:?}",
                        f.name
                    );
                    if matches!(fault, Fault::StaleEpoch | Fault::CancelQueued) {
                        assert!(pool.stats.stale_strips > 0);
                    }
                    if k == 1 && fault != Fault::Crash {
                        assert!(pool.stats.held_while_starved > 0);
                    }
                }
            }
        }
    }
}

#[test]
fn pool_faults_and_early_stop() {
    let f = Fixture::new(
        "raw",
        cog_file(32, 16, 16, Compression::None, Predictor::None),
    );
    let whole = window(&f, Rect::new(0, 0, 32, 16));
    let short = window(&f, Rect::new(0, 0, 32, 6));
    for seed in seeds() {
        for fault in [
            Fault::Crash,
            Fault::StaleEpoch,
            Fault::CancelQueued,
            Fault::Supersede,
            Fault::Http503,
            Fault::Truncated206,
            Fault::ExtendAfterStop,
        ] {
            let q = if fault == Fault::ExtendAfterStop {
                &short
            } else {
                &whole
            };
            let (mut engine, mut pool) = setup(&[&f], 0, seed, (32, 32), Fault::None);
            let local = render_window(&mut engine, &mut pool, q, None);
            for k in 1..=4 {
                let (mut engine, mut pool) = setup(&[&f], k, seed, (32, 32), fault);
                let initial =
                    (fault == Fault::Supersede).then(|| window(&f, Rect::new(0, 0, 16, 6)));
                let result = render_window(&mut engine, &mut pool, q, initial);
                assert_identical(&local, &result);
                let PoolStats {
                    fault_injected,
                    stale_strips,
                    held_while_starved,
                    ..
                } = pool.stats;
                assert!(fault_injected, "{fault:?}, K={k}, seed={seed}");
                if k == 1 && fault == Fault::ExtendAfterStop {
                    assert!(held_while_starved > 0);
                }
                if matches!(fault, Fault::StaleEpoch | Fault::CancelQueued) {
                    assert!(stale_strips > 0);
                }
                if fault == Fault::ExtendAfterStop {
                    let actual = result.1.early_stop;
                    assert!(actual.rows_saved > 0);
                    assert_eq!(actual, local.1.early_stop, "K={k} seed={seed}");
                }
            }
        }
    }
}

#[test]
fn pool_windowed_ndvi() {
    let a = Fixture::new(
        "reflectance",
        cog_file(32, 16, 16, Compression::Deflate, Predictor::HorizontalInt),
    );
    let b = p3_fixture();
    let mut q = window(&a, Rect::new(3, 2, 30, 14));
    q.inputs.push(InputBinding::fixed(SourceId(1), 0, 0));
    q.program = Program::compile(&Expr::norm_diff(Expr::band(0), Expr::band(1))).unwrap();
    q.output.histogram = Some((0.99, 1., 32));
    for seed in seeds() {
        let (mut engine, mut pool) = setup(&[&a, &b], 0, seed, chunks(seed), Fault::None);
        let local = render_window(&mut engine, &mut pool, &q, None);
        for k in 1..=4 {
            let (mut engine, mut pool) = setup(&[&a, &b], k, seed, chunks(seed), Fault::None);
            let result = render_window(&mut engine, &mut pool, &q, None);
            assert_identical(&local, &result);
            assert_eq!(
                result.1.early_stop.rows_saved,
                local.1.early_stop.rows_saved
            );
            assert!(pool.stats.remote_fetches >= 2);
        }
    }
}

fn native(
    engine: &mut Engine,
    pool: &mut SimPool,
    camera: Camera3857,
    mosaic: bool,
    previous: Option<Camera3857>,
) -> (Vec<u8>, QueryStats) {
    let binding = |i| vec![InputBinding::fixed(SourceId(i), 0, 0)];
    let submit = |engine: &mut Engine, camera| {
        let p = Program::compile(&Expr::band(0)).unwrap();
        if mosaic {
            let scenes = (0..2)
                .map(|i| MosaicScene {
                    inputs: binding(i),
                    bounds: None,
                })
                .collect();
            engine.submit_native_mosaic_with_sketch(
                scenes,
                camera,
                p,
                Default::default(),
                true,
                Some((0., 4096., 13)),
            )
        } else {
            engine.submit_native_camera_with_histogram(
                binding(0),
                camera,
                p,
                vec![],
                Some((0., 4096., 13)),
            )
        }
    };
    let active = std::cell::Cell::new(submit(engine, previous.unwrap_or(camera)));
    let mut frames = BTreeMap::new();
    let stats = pool
        .drive(
            engine,
            |e, a| match a {
                Action::NativeStrip {
                    query,
                    tile_id,
                    tile_w,
                    tile_h,
                    row_start,
                    data,
                    token,
                    ..
                } => {
                    let tile = frames
                        .entry(query)
                        .or_insert_with(BTreeMap::new)
                        .entry(tile_id)
                        .or_insert_with(|| vec![0xff; (tile_w * tile_h * 4) as usize]);
                    let start = (tile_w * row_start * 4) as usize;
                    tile[start..start + data.len()].copy_from_slice(&data);
                    e.release(token);
                    Ok(())
                }
                Action::PlannedGeometry(_) => Ok(()),
                _ => Err(format!("unexpected camera action {a:?}")),
            },
            |e| {
                active.set(submit(e, camera));
            },
        )
        .unwrap();
    let tiles = frames
        .remove(&active.get())
        .expect("final camera emitted tiles");
    (tiles.into_values().flatten().collect(), stats)
}

#[test]
fn pool_native_camera_mosaic_and_deep_zoom() {
    let a = Fixture::new(
        "raw",
        cog_file(32, 16, 16, Compression::None, Predictor::None),
    );
    let mut b = p3_fixture();
    // Overlap only the right-hand tile so both scenes contribute visible data.
    let ifd = &mut Arc::make_mut(&mut b.index.ifds)[0];
    ifd.pixel_to_crs.c += 16.;
    ifd.crs_to_pixel = ifd.pixel_to_crs.invert().unwrap();
    for seed in seeds() {
        for (mosaic, bounds) in [
            (false, [0., 0., 32., 16.]),
            (true, [0., 0., 48., 16.]),
            (false, [8.4375, 8.4375, 8.5625, 8.5625]),
        ] {
            let cam = Camera3857 {
                bounds,
                width: 32,
                height: 16,
            };
            let (mut engine, mut pool) = setup(&[&a, &b], 0, seed, chunks(seed), Fault::None);
            let local = native(&mut engine, &mut pool, cam, mosaic, None);
            for k in 1..=4 {
                let (mut engine, mut pool) = setup(&[&a, &b], k, seed, chunks(seed), Fault::None);
                let result = native(&mut engine, &mut pool, cam, mosaic, None);
                assert_identical(&local, &result);
                assert!(pool.stats.strips > 0);
            }
        }
    }
}

#[test]
fn pool_crossed_extend_replays_under_fresh_generation() {
    let f = Fixture::new(
        "raw",
        cog_file(16, 16, 16, Compression::None, Predictor::None),
    );
    let initial = window(&f, Rect::new(0, 0, 16, 6));
    let q = window(&f, Rect::new(0, 0, 16, 16));
    for seed in seeds() {
        let (mut engine, mut pool) = setup(&[&f], 0, seed, (32, 32), Fault::None);
        let local = render_window(&mut engine, &mut pool, &q, None);
        for k in 1..=4 {
            let (mut engine, mut pool) = setup(&[&f], k, seed, (32, 32), Fault::CrossedExtend);
            let result = render_window(&mut engine, &mut pool, &q, Some(initial.clone()));
            assert_identical(&local, &result);
            assert_eq!(pool.stats.crossed_extends, 1);
            assert_eq!(pool.stats.remote_fetches, 2);
        }
    }
}

#[test]
fn pool_waits_for_one_workers_block_credit() {
    let f = Fixture::new(
        "deflate",
        cog_file(64, 16, 16, Compression::Deflate, Predictor::HorizontalInt),
    );
    let q = window(&f, Rect::new(0, 0, 64, 16));
    let cfg = PoolConfig {
        workers: 1,
        worker_bytes: 150 << 10,
        slab_bytes: 128,
        window_rows: 3,
        slabs: 1,
    };
    for seed in seeds() {
        let (mut engine, mut pool) = setup_with(
            &[&f],
            PoolConfig { workers: 0, ..cfg },
            seed,
            (1, 64),
            Fault::None,
            1,
        );
        let local = render_window(&mut engine, &mut pool, &q, None);
        let (mut engine, mut pool) = setup_with(&[&f], cfg, seed, (1, 64), Fault::None, 1);
        let result = render_window(&mut engine, &mut pool, &q, None);
        assert_identical(&local, &result);
        // Each individual block fits. Two simultaneous reservations (each
        // includes 48 KiB of inflate state) cannot fit beside the input slab.
        assert_eq!(pool.stats.remote_fetches, 4);
        assert_eq!(pool.stats.local_fetches, 0);
    }
}

#[test]
fn pool_native_pan_supersedes_queued_strips() {
    let red = Fixture::new(
        "deflate-p2",
        cog_file(32, 16, 16, Compression::Deflate, Predictor::HorizontalInt),
    );
    let initial = Camera3857 {
        bounds: [0., 0., 16., 16.],
        width: 16,
        height: 16,
    };
    let panned = Camera3857 {
        bounds: [8., 0., 24., 16.],
        ..initial
    };
    for seed in seeds() {
        let (mut engine, mut pool) = setup(&[&red], 0, seed, chunks(seed), Fault::None);
        let local = native(&mut engine, &mut pool, panned, false, None);
        for k in 1..=4 {
            let (mut engine, mut pool) = setup(&[&red], k, seed, chunks(seed), Fault::Supersede);
            let result = native(&mut engine, &mut pool, panned, false, Some(initial));
            assert!(pool.stats.fault_injected);
            assert_identical(&local, &result);
        }
    }
}

#[test]
fn pool_failing_jpeg_oracle_recovers_on_both_lanes() {
    use std::{cell::Cell, rc::Rc};
    struct FailingJpegOracle(Rc<Cell<usize>>);
    impl super::pool::JpegOracle for FailingJpegOracle {
        fn decode(&mut self, _: rg_format::BlockSpec, _: &[u8]) -> Result<Vec<u8>, String> {
            self.0.set(self.0.get() + 1);
            Err("injected native decoder failure".into())
        }
    }
    for tables in [false, true] {
        for photometric in [2, 6] {
            let f = jpeg_fixture(tables, photometric);
            let q = window(
                &f,
                Rect::new(0, 0, f.index.full_res().width, f.index.full_res().height),
            );
            for seed in 1..=8 {
                let (mut e, mut p) = setup(&[&f], 0, seed, chunks(seed), Fault::None);
                let oracle = render_window(&mut e, &mut p, &q, None);
                for k in [0, 1, 2] {
                    let (mut e, mut p) = setup(&[&f], k, seed, chunks(seed), Fault::None);
                    let calls = Rc::new(Cell::new(0));
                    p.set_jpeg_oracle(FailingJpegOracle(calls.clone()));
                    e.set_external_jpeg(true);
                    let rendered = render_window(&mut e, &mut p, &q, None);
                    assert_identical(&oracle, &rendered);
                    assert_eq!(
                        rendered.1.decode_paths,
                        rg_exec::DecodePaths {
                            native_jpeg: 0,
                            zune_jpeg: 1,
                            native_fallbacks: 1
                        },
                        "tables={tables} photometric={photometric} seed={seed} k={k}"
                    );
                    assert_eq!(calls.get(), 1);
                    assert_eq!(p.stats.remote_fetches > 0, k > 0);
                }
            }
        }
    }
}

#[test]
fn decode_cap_dispatches_parallel_multiplexed_ranges_only() {
    let file = Fixture::new(
        "raw",
        cog_file(128, 16, 16, Compression::None, Predictor::None),
    );
    let source = SourceId(0);
    let query = window(&file, Rect::new(0, 0, 128, 16));
    let mut control = None;
    for (transport, lanes, rate, expected) in [
        (rg_exec::Transport::Multiplexed, 1, 18_000, 2),
        (rg_exec::Transport::Multiplexed, 4, 18_000, 5),
        (rg_exec::Transport::Multiplexed, 4, 0, 2),
        (rg_exec::Transport::Http1 { connections: 6 }, 4, 18_000, 1),
        (rg_exec::Transport::Http1 { connections: 6 }, 1, 18_000, 1),
    ] {
        let mut engine = Engine::new(Config {
            arena_bytes: 24 << 20,
            worker_decode_bytes_per_sec: rate,
            ..Default::default()
        });
        engine.register_source_index(source, file.index.clone());
        engine.set_transport(source, 0, transport);
        engine.use_adaptive_coalescing();
        let mut net = SimNet::new(701, 31, 211);
        net.add_source(source, file.bytes.clone(), "v1");
        let mut pool = SimPool::new(
            &mut engine,
            net,
            701,
            PoolConfig {
                workers: lanes,
                ..Default::default()
            },
            Fault::None,
        )
        .unwrap();
        let result = render_window(&mut engine, &mut pool, &query, None);
        assert_eq!(
            pool.stats.remote_fetches, expected,
            "{transport:?} lanes={lanes} rate={rate}"
        );
        assert_eq!(result.1.issued_block_bytes, 4096);
        if let Some(reference) = &control {
            assert_identical(reference, &result);
        } else {
            control = Some(result);
        }
    }
}

#[test]
fn mosaic_workers_preserve_network_ranges() {
    let f = Fixture::new(
        "raw",
        cog_file(128, 16, 16, Compression::None, Predictor::None),
    );
    let cam = Camera3857 {
        bounds: [0., 0., 128., 16.],
        width: 128,
        height: 16,
    };
    let run = |workers| {
        let mut engine = Engine::new(Config {
            arena_bytes: 24 << 20,
            worker_decode_bytes_per_sec: 1,
            ..Default::default()
        });
        let mut net = SimNet::new(701, 31, 211);
        for id in [SourceId(0), SourceId(1)] {
            engine.register_source_index(id, f.index.clone());
            engine.set_transport(id, 0, rg_exec::Transport::Multiplexed);
            net.add_source(id, f.bytes.clone(), "v1");
        }
        engine.use_adaptive_coalescing();
        let mut pool = SimPool::new(
            &mut engine,
            net,
            701,
            PoolConfig {
                workers,
                ..Default::default()
            },
            Fault::None,
        )
        .unwrap();
        let result = native(&mut engine, &mut pool, cam, true, None);
        pool.stats.ranges.sort_unstable();
        (result, pool.stats)
    };
    let (local, baseline) = run(0);
    let (remote, parallel) = run(2);
    assert_identical(&local, &remote);
    assert!(parallel.remote_fetches > 0 && parallel.strips > 0);
    assert_eq!(parallel.ranges, baseline.ranges);
}
