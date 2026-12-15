//! Run alone with --release --features contours --test vector_bench -- --ignored --nocapture.
#![cfg(feature = "contours")]
use rg_core::{SourceId, WorkBudget};
use rg_exec::{Action, Config, Engine, analysis::*};
use rg_expr::{Expr, Program};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_kernel::{
    ResampleMode,
    contour::{Features, Limits, Rows, encode_contours_mvt},
};
use rg_plan::InputBinding;
use rg_transport::ResponseMeta;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Meter;
#[global_allocator]
static METER: Meter = Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
// SAFETY: the system allocator owns each pointer and receives the original layout.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(l) };
        if !ptr.is_null() {
            PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

// Engine control includes planning, uncompressed source blocks and scalar evaluation.
fn replay(n: usize, side: usize, bindings: u8, resample: ResampleMode) -> usize {
    let mut engine = Engine::new(Config::default());
    let id = SourceId(1);
    let bounds = [0., 0., n as f64, n as f64];
    let tile = 128 * 128;
    let mut bytes = vec![0; 1 + n * n];
    for (i, v) in bytes[1..].iter_mut().enumerate() {
        let x = (i / tile) % (n / 128) * 128 + i % 128;
        *v = if side == n {
            (x * 255 / n) as u8
        } else {
            (x / 4) as u8
        };
    }
    let ifd = IfdMetaBuilder::new(n as u32, n as u32)
        .tile_size(128, 128)
        .bbox(bounds)
        .offsets_and_counts(
            (1..bytes.len()).step_by(tile).map(|i| i as u64).collect(),
            vec![tile as u32; n * n / tile],
        )
        .build();
    engine.register_source_index(id, CogIndexBuilder::from_ifd(ifd).epsg(3857).build());
    let levels: Vec<_> = (1..=20)
        .map(|i| i as f64 * 12. * f64::from(bindings))
        .collect();
    let mut peak = 0;
    for warm in [false, true] {
        let base = LIVE.load(Relaxed);
        PEAK.store(base, Relaxed);
        let start = Instant::now();
        engine.submit_analysis(AnalysisSpec {
            inputs: vec![InputBinding::auto(id, 0); bindings as usize],
            program: Program::compile(&(0..bindings).map(Expr::band).reduce(Expr::add).unwrap())
                .unwrap(),
            grid: AnalysisGrid::WebMercator(VectorGrid {
                bounds,
                width: side as u32,
                height: side as u32,
                resample,
            }),
            operation: AnalysisOp::Vector(VectorSpec {
                operation: VectorOp::Contours(levels.clone()),
                output: if side != n {
                    VectorOutput::Geometry
                } else {
                    VectorOutput::Mvt {
                        layer: "contours".into(),
                        tile_bbox: bounds,
                        extent: 4096,
                        buffer: 64,
                    }
                },
            }),
        });
        let mut max_poll = 0;
        let mut gets = 0;
        loop {
            let poll = Instant::now();
            let action = engine.poll(WorkBudget(65536));
            max_poll = max_poll.max(poll.elapsed().as_micros());
            match action {
                Action::Yield => (),
                Action::Fetch {
                    id, offset, len, ..
                } => {
                    gets += 1;
                    engine
                        .response_begin(
                            id,
                            &ResponseMeta {
                                status: 206,
                                content_range_start: Some(offset),
                                content_range_end_inclusive: Some(offset + len - 1),
                                content_length: Some(len),
                                complete_length: Some(bytes.len() as u64),
                                validator: None,
                            },
                        )
                        .unwrap();
                    engine
                        .ingest_bytes(id, &bytes[offset as usize..(offset + len) as usize])
                        .unwrap();
                    engine.fetch_end(id, Ok(()));
                }
                Action::Done { stats, .. } => {
                    peak = peak.max(PEAK.load(Relaxed).saturating_sub(base));
                    assert_eq!(stats.units_emitted, 0);
                    if side != n {
                        let AnalysisResult::Vector(VectorResult::Geometry(Features::Contours(
                            lines,
                        ))) = *stats.analysis.unwrap()
                        else {
                            panic!()
                        };
                        // Centers land at x = 32 + 64k on the U8 ramp.
                        // Bilinear averages the two columns across that edge.
                        let offset = if resample == ResampleMode::Nearest {
                            8.
                        } else {
                            7.5
                        };
                        let values: Vec<_> = (0..side * side)
                            .map(|i| ((i % side) as f32 * 16. + offset) * f32::from(bindings))
                            .collect();
                        let expected = rg_kernel::ScalarGrid::from_bbox(
                            bounds,
                            side,
                            side,
                            &values,
                            rg_kernel::GridLayout::PixelCenters,
                            None,
                        )
                        .unwrap()
                        .contours(&levels)
                        .unwrap();
                        assert_eq!(lines, expected);
                    }
                    if warm {
                        assert_eq!(gets, 0);
                    }
                    eprintln!(
                        "engine n={n} warm={warm} gets={gets} max_poll_us={max_poll} elapsed_us={} arena={}",
                        start.elapsed().as_micros(),
                        stats.peak_arena_bytes
                    );
                    break;
                }
                other => panic!("{other:?}"),
            }
        }
    }
    peak
}

#[test]
fn downsampled_vector_heap_is_bounded() {
    // The tiled U8 fixture has one IFD. Include planning, fetch, decoded blocks
    // and geometry in the peak, excluding only the prebuilt source and engine.
    for mode in [ResampleMode::Nearest, ResampleMode::Bilinear] {
        let peak = replay(1024, 16, 16, mode);
        eprintln!("{mode:?} peak heap growth was {peak} bytes");
        assert!(peak < 6 << 20, "{mode:?} peak heap growth was {peak} bytes");
    }
}

#[test]
#[ignore = "release benchmark, run in isolation"]
fn vector_bench() {
    eprintln!(
        "side,fixture,levels,first_band_us,extract_us,peak_graph_and_geometry_bytes,raster_scratch_bytes,geometry_wire_bytes,mvt_us,mvt_bytes"
    );
    for n in [256usize, 512, 1024] {
        replay(n, n, 1, ResampleMode::Nearest);
        let bbox = [0., 0., n as f64, n as f64];
        for name in ["ramp", "gaussian", "terrain", "checker"] {
            let values: Vec<_> = (0..n * n)
                .map(|i| {
                    let x = (i % n) as f32 / n as f32 - 0.5;
                    let y = (i / n) as f32 / n as f32 - 0.5;
                    match name {
                        "ramp" => x + 0.5,
                        "gaussian" => (-16. * (x * x + y * y)).exp(),
                        "terrain" => 0.5 + 0.25 * ((12. * x).sin() + (9. * y).cos()),
                        _ => ((i % n + i / n) % 2) as f32,
                    }
                })
                .collect();
            for count in [5, 20, 100] {
                let levels = (1..=count).map(|i| i as f64 / (count + 1) as f64).collect();
                let base = LIVE.load(Relaxed);
                PEAK.store(base, Relaxed);
                let start = Instant::now();
                let mut rows = Rows::new(
                    bbox.into(),
                    n,
                    n,
                    VectorOp::Contours(levels),
                    Limits::vertices(250000).with_max_edges(500000),
                )
                .unwrap();
                let mut first = 0;
                let result = values
                    .chunks_exact(n * 16)
                    .try_for_each(|band| {
                        for row in band.chunks_exact(n) {
                            rows.push(row)?;
                        }
                        if first == 0 {
                            first = start.elapsed().as_micros();
                        }
                        Ok(())
                    })
                    .and_then(|_| rows.finish());
                let elapsed = start.elapsed().as_micros();
                let peak = PEAK.load(Relaxed).saturating_sub(base + n * 19);
                let scratch = n * 83;
                let Features::Contours(lines) = (match result {
                    Ok(v) => v,
                    Err(rg_kernel::contour::IsolineError::LimitExceeded { resource, .. }) => {
                        eprintln!(
                            "{n},{name},{count},{first},{elapsed},{peak},{scratch},limit={resource},,"
                        );
                        continue;
                    }
                    Err(e) => panic!("{e}"),
                }) else {
                    unreachable!()
                };
                let wire = 20
                    + lines.len() * 12
                    + lines
                        .iter()
                        .flat_map(|f| &f.lines)
                        .map(|line| 8 + 16 * line.len())
                        .sum::<usize>();
                let start = Instant::now();
                let bytes = encode_contours_mvt("contours", bbox, &lines, 4096, 64).unwrap();
                eprintln!(
                    "{n},{name},{count},{first},{elapsed},{peak},{scratch},{wire},{},{}",
                    start.elapsed().as_micros(),
                    bytes.len()
                );
            }
        }
    }
}
