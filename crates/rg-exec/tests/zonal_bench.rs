//! cargo test --release -p rg-exec --features zonal-stats --test zonal_bench -- --ignored --nocapture
#![cfg(feature = "zonal-stats")]
use rg_core::{SourceId, WorkBudget};
use rg_exec::{Action, Config, Engine, analysis::*};
use rg_expr::{Expr, Program};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_kernel::zonal::{Affine2D, CellAreas, Grid, GridKind, PolygonMask, StripZonalPort, Window};
use rg_plan::InputBinding;
use rg_transport::ResponseMeta;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

#[global_allocator]
static METER: Meter = Meter;
struct Meter;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegate each allocation and deallocation unchanged to System.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const N: usize = 4096;

// Separately measure the execution arena with real uncompressed tiles. The
// timed fold below isolates exactcover from I/O, decode and the scalar VM.
fn peak(width: usize, geometry: &ZoneGeometry, sketch: bool) -> usize {
    let mut engine = Engine::new(Config {
        streaming_band_rows: 16,
        ..Default::default()
    });
    let tile = width * width;
    let bytes = vec![42; 1 + N * N];
    let ifd = IfdMetaBuilder::new(N as u32, N as u32)
        .tile_size(width as u32, width as u32)
        .bbox([0., 0., N as f64, N as f64])
        .offsets_and_counts(
            (1..bytes.len()).step_by(tile).map(|i| i as u64).collect(),
            vec![tile as u32; N * N / tile],
        )
        .build();
    let id = SourceId(1);
    engine.register_source_index(id, CogIndexBuilder::from_ifd(ifd).epsg(3857).build());
    engine.submit_analysis(AnalysisSpec {
        inputs: vec![InputBinding::auto(id, 0)],
        program: Program::compile(&Expr::band(0)).unwrap(),
        grid: AnalysisGrid::Source { ifd: 0 },
        operation: AnalysisOp::Zonal(ZonalSpec {
            geometry: geometry.clone(),
            crs: GeometryCrs::Source,
            weighting: Weighting::Area,
            quantiles: if sketch { vec![0.5] } else { vec![] },
        }),
    });
    loop {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Yield => (),
            Action::Done { stats, .. } => return stats.peak_arena_bytes,
            Action::Fetch {
                id, offset, len, ..
            } => {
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
            other => panic!("{other:?}"),
        }
    }
}

#[test]
#[ignore = "release-only strip throughput and allocation control"]
fn zonal_bench() {
    let grid = Grid::new(
        Affine2D::from_matrix([1., 0., 0., 0., -1., 4096.]),
        N as _,
        N as _,
        GridKind::Planar,
    )
    .unwrap();
    for width in [128, 512] {
        let values: Vec<_> = (0..width * 16).map(|i| (i % 251) as f32).collect();
        for vertices in [100, 20_000] {
            for radius in [128., 2048.] {
                let mut ring: Vec<_> = (0..vertices)
                    .map(|i| {
                        let a = std::f64::consts::TAU * i as f64 / vertices as f64;
                        [2048. + radius * a.cos(), 2048. + radius * a.sin()]
                    })
                    .collect();
                ring.push(ring[0]);
                let geometry = ZoneGeometry::Polygon(vec![ring]);
                for sketch in [false, true] {
                    let arena = peak(width, &geometry, sketch);
                    let mut windows: Vec<_> = (0..N)
                        .step_by(16)
                        .flat_map(|y| {
                            (0..N)
                                .step_by(width)
                                .map(move |x| Window::new(x, y, width, 16))
                        })
                        .collect();
                    for shuffled in [false, true] {
                        if shuffled {
                            let mut seed = 82u32;
                            for i in (1..windows.len()).rev() {
                                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                                windows.swap(i, seed as usize % (i + 1));
                            }
                        }
                        let mask = PolygonMask::from_geometry(&geometry)
                            .unwrap()
                            .project(&grid);
                        let mut port = StripZonalPort::new(mask, width, 16)
                            .with_cell_areas(CellAreas::equal_area(&grid, 1.).unwrap())
                            .unwrap();
                        if sketch {
                            port = port.with_ddsketch();
                        }
                        let fold = |p: &mut StripZonalPort| {
                            for w in &windows {
                                p.push_strip(*w, &values, None).unwrap();
                            }
                        };
                        fold(&mut port);
                        port.reset();
                        let start = Instant::now();
                        ALLOCS.store(0, Relaxed);
                        fold(&mut port);
                        let allocs = ALLOCS.load(Relaxed);
                        let rate = port.strips_evaluated() as f64 * values.len() as f64
                            / start.elapsed().as_secs_f64()
                            / 1e6;
                        println!(
                            "{width}x16 vertices={vertices} radius={radius} sketch={sketch} shuffled={shuffled} {rate:.2} MPix/s evaluated={} skipped={} scratch_cells={} arena_bytes={arena} allocations={allocs}",
                            port.strips_evaluated(),
                            port.strips_skipped(),
                            port.scratch_capacity()
                        );
                        if !sketch {
                            assert_eq!(allocs, 0);
                        }
                    }
                }
            }
        }
    }
}
