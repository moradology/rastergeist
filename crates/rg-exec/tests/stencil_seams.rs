//! Zero-seam cross-tile invariance, scheduling, work-budget, and cancellation tests (`#63`, `design_63.md` §10C/D).
#![cfg(feature = "stencils")]

use std::collections::VecDeque;

use cogzilla_raster::Affine2D;
use rg_core::{PixelFormat, Rect, SampleType, SourceId, WorkBudget};
use rg_exec::{Action, Config, Engine, OutputSpec};
use rg_expr::{CompiledExpr, F32Bits, SpatialDag, SpatialProgram, Stencil};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_plan::InputBinding;
use rg_transport::ResponseMeta;

const W: u32 = 64;
const H: u32 = 64;
const TW: u32 = 16;
const TH: u32 = 16;

#[inline]
fn sample_value(x: u32, y: u32) -> f32 {
    ((17 * x + 31 * y + 7 * x * y) % 251) as f32
}

/// Build a 64×64 (16×16 tiled) projected Float32 COG (EPSG:32610, 10m×10m) with `sample_value(x, y)`.
fn build_seam_cog() -> (rg_format::CogIndex, Vec<u8>) {
    let mut bytes = vec![0u8; 16];
    let tiles_x = W / TW;
    let tiles_y = H / TH;
    let mut offsets = Vec::with_capacity((tiles_x * tiles_y) as usize);
    let mut counts = Vec::with_capacity((tiles_x * tiles_y) as usize);

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let off = bytes.len() as u64;
            for ly in 0..TH {
                let gy = ty * TH + ly;
                for lx in 0..TW {
                    let gx = tx * TW + lx;
                    bytes.extend_from_slice(&sample_value(gx, gy).to_le_bytes());
                }
            }
            offsets.push(off);
            counts.push(TW * TH * 4);
        }
    }

    let ifd = IfdMetaBuilder::new(W, H)
        .tile_size(TW, TH)
        .sample_type(SampleType::Float32)
        .pixel_to_crs(Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 4_500_000.0,
        })
        .offsets_and_counts(offsets, counts)
        .build();
    let cog = CogIndexBuilder::from_ifd(ifd).epsg(32610).build();
    (cog, bytes)
}

fn compile_single(op: Stencil) -> SpatialProgram {
    let mut dag = SpatialDag::new();
    let b0 = dag.band(0);
    let root = dag.stencil(op, b0);
    match dag.compile(root).expect("valid spatial dag") {
        CompiledExpr::Spatial(p) => *p,
        CompiledExpr::Pointwise(_) => panic!("expected spatial program"),
    }
}

fn compile_nested_slope_of_mean() -> SpatialProgram {
    let mut dag = SpatialDag::new();
    let b0 = dag.band(0);
    let m = dag.stencil(Stencil::Mean { radius: 2 }, b0);
    let s = dag.stencil(Stencil::Slope, m);
    let root = dag.clamp(s, 0.0, 1.0);
    match dag.compile(root).expect("valid nested dag") {
        CompiledExpr::Spatial(p) => *p,
        CompiledExpr::Pointwise(_) => panic!("expected spatial program"),
    }
}

fn compile_diamond_mean_plus_max() -> SpatialProgram {
    let mut dag = SpatialDag::new();
    let b0 = dag.band(0);
    let m = dag.stencil(Stencil::Mean { radius: 1 }, b0);
    let mx = dag.stencil(Stencil::Max { radius: 3 }, b0);
    let root = dag.add(m, mx);
    match dag.compile(root).expect("valid diamond dag") {
        CompiledExpr::Spatial(p) => *p,
        CompiledExpr::Pointwise(_) => panic!("expected spatial program"),
    }
}

/// Execute `program` over `window`, optionally reversing block delivery order and using a custom
/// `WorkBudget`. Returns `(values, valid)` arrays of length `window.width() * window.height()`.
fn run_window(
    engine: &mut Engine,
    bytes: &[u8],
    src_id: SourceId,
    window: Rect,
    program: SpatialProgram,
    budget: WorkBudget,
    reverse_delivery: bool,
) -> (Vec<f32>, Vec<u8>) {
    let w = window.width() as usize;
    let h = window.height() as usize;
    let mut vals = vec![0.0f32; w * h];
    let mut valid = vec![0u8; w * h];

    engine.submit_window_spatial(
        vec![InputBinding::fixed(src_id, 0, 0)],
        window,
        program,
        OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    );

    let mut queued_fetches: VecDeque<(rg_core::FetchId, u64, u64)> = VecDeque::new();

    for _ in 0..500_000 {
        match engine.poll(budget) {
            Action::Fetch {
                id, offset, len, ..
            } => {
                if reverse_delivery {
                    queued_fetches.push_back((id, offset, len));
                } else {
                    deliver_fetch(engine, bytes, id, offset, len);
                }
            }
            Action::Idle if reverse_delivery && !queued_fetches.is_empty() => {
                while let Some((id, offset, len)) = queued_fetches.pop_back() {
                    deliver_fetch(engine, bytes, id, offset, len);
                }
            }
            Action::Emit {
                rect, data, token, ..
            } => {
                let rw = rect.width() as usize;
                let rh = rect.height() as usize;
                for ly in 0..rh {
                    for lx in 0..rw {
                        let off = (ly * rw + lx) * 4;
                        let v = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                        let idx = (rect.y0 as usize + ly) * w + (rect.x0 as usize + lx);
                        if v.is_nan() {
                            vals[idx] = 0.0;
                            valid[idx] = 0;
                        } else {
                            vals[idx] = v;
                            valid[idx] = 0xFF;
                        }
                    }
                }
                engine.release(token);
            }
            Action::Yield => {}
            Action::Done { .. } => return (vals, valid),
            Action::Failed { err, .. } => panic!("query failed: {err}"),
            other => panic!("unexpected action: {other:?}"),
        }
    }
    panic!("query did not finish");
}

fn deliver_fetch(
    engine: &mut Engine,
    bytes: &[u8],
    id: rg_core::FetchId,
    offset: u64,
    len: u64,
) {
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

fn assert_subrect_bit_identical(
    label: &str,
    ref_vals: &[f32],
    ref_valid: &[u8],
    sub_rect: Rect,
    sub_vals: &[f32],
    sub_valid: &[u8],
) {
    let sw = sub_rect.width() as usize;
    let sh = sub_rect.height() as usize;
    for ly in 0..sh {
        let gy = sub_rect.y0 as usize + ly;
        for lx in 0..sw {
            let gx = sub_rect.x0 as usize + lx;
            let r_idx = gy * W as usize + gx;
            let s_idx = ly * sw + lx;
            assert_eq!(
                sub_valid[s_idx], ref_valid[r_idx],
                "{label}: validity mismatch at ({gx},{gy})"
            );
            if ref_valid[r_idx] != 0 {
                assert_eq!(
                    sub_vals[s_idx].to_bits(),
                    ref_vals[r_idx].to_bits(),
                    "{label}: f32 bit mismatch at ({gx},{gy}): got {} vs expected {}",
                    sub_vals[s_idx],
                    ref_vals[r_idx]
                );
            }
        }
    }
}

fn all_test_programs() -> Vec<(&'static str, SpatialProgram)> {
    vec![
        ("focal_mean_r2", compile_single(Stencil::Mean { radius: 2 })),
        ("focal_min_r2", compile_single(Stencil::Min { radius: 2 })),
        ("focal_max_r2", compile_single(Stencil::Max { radius: 2 })),
        ("focal_std_r2", compile_single(Stencil::Std { radius: 2 })),
        ("slope", compile_single(Stencil::Slope)),
        ("aspect", compile_single(Stencil::Aspect)),
        ("tri", compile_single(Stencil::Tri)),
        ("tpi_r2", compile_single(Stencil::Tpi { radius: 2 })),
        ("roughness", compile_single(Stencil::Roughness)),
        (
            "lee_r2_l4",
            compile_single(Stencil::Lee {
                radius: 2,
                looks: F32Bits::new(4.0),
            }),
        ),
        (
            "gamma_map_r2_l4",
            compile_single(Stencil::GammaMap {
                radius: 2,
                looks: F32Bits::new(4.0),
            }),
        ),
        ("nested_clamp_slope_mean", compile_nested_slope_of_mean()),
        ("diamond_mean_plus_max", compile_diamond_mean_plus_max()),
    ]
}

#[test]
fn zero_seams_all_11_stencils_and_nested_across_partitions() {
    let (cog, bytes) = build_seam_cog();
    let src_id = SourceId(10);
    let full = Rect::new(0, 0, W, H);

    for (name, program) in all_test_programs() {
        // 1. Full-window reference (cold cache, band_h = 16).
        let mut ref_engine = Engine::new(Config {
            streaming_band_rows: 16,
            ..Config::default()
        });
        ref_engine.register_source_index(src_id, cog.clone());
        let (ref_vals, ref_valid) = run_window(
            &mut ref_engine,
            &bytes,
            src_id,
            full,
            program.clone(),
            WorkBudget(65_536),
            false,
        );

        // Sanity: interior pixels away from the outer halo must be valid (except flat aspect if any).
        let ref_valid_ref = &ref_valid;
        let interior_valid_count: usize = (4..60usize)
            .flat_map(|y| (4..60usize).map(move |x| ref_valid_ref[y * W as usize + x]))
            .filter(|&v| v != 0)
            .count();
        assert!(
            interior_valid_count > 2000,
            "{name}: expected valid interior pixels, got {interior_valid_count}"
        );

        // 2. Warm cache repeat on the same engine.
        let (warm_vals, warm_valid) = run_window(
            &mut ref_engine,
            &bytes,
            src_id,
            full,
            program.clone(),
            WorkBudget(65_536),
            false,
        );
        assert_subrect_bit_identical(
            &format!("{name} warm"),
            &ref_vals,
            &ref_valid,
            full,
            &warm_vals,
            &warm_valid,
        );

        // 3. 16 independent 16×16 tile requests (cold engine per tile) covering every
        //    horizontal seam, vertical seam, and 4-tile junction!
        for ty in 0..4u32 {
            for tx in 0..4u32 {
                let tile_rect = Rect::new(tx * TW, ty * TH, (tx + 1) * TW, (ty + 1) * TH);
                let mut tile_engine = Engine::new(Config {
                    streaming_band_rows: 16,
                    ..Config::default()
                });
                tile_engine.register_source_index(src_id, cog.clone());
                let (tv, tm) = run_window(
                    &mut tile_engine,
                    &bytes,
                    src_id,
                    tile_rect,
                    program.clone(),
                    WorkBudget(65_536),
                    false,
                );
                assert_subrect_bit_identical(
                    &format!("{name} tile({tx},{ty})"),
                    &ref_vals,
                    &ref_valid,
                    tile_rect,
                    &tv,
                    &tm,
                );
            }
        }

        // 4. Adjacent interior tile pairs (horizontal + vertical) and off-grid interior window.
        for (label, rect) in [
            ("horiz_pair", Rect::new(16, 16, 48, 32)),
            ("vert_pair", Rect::new(16, 16, 32, 48)),
            ("off_grid_window", Rect::new(11, 9, 53, 55)),
        ] {
            let mut eng = Engine::new(Config {
                streaming_band_rows: 7,
                ..Config::default()
            });
            eng.register_source_index(src_id, cog.clone());
            let (sv, sm) = run_window(
                &mut eng,
                &bytes,
                src_id,
                rect,
                program.clone(),
                WorkBudget(65_536),
                false,
            );
            assert_subrect_bit_identical(
                &format!("{name} {label}"),
                &ref_vals,
                &ref_valid,
                rect,
                &sv,
                &sm,
            );
        }

        // 5. Streaming band heights 1, 2, 7, 16.
        for band_h in [1u32, 2, 7, 16] {
            let mut eng = Engine::new(Config {
                streaming_band_rows: band_h,
                ..Config::default()
            });
            eng.register_source_index(src_id, cog.clone());
            let (bv, bm) = run_window(
                &mut eng,
                &bytes,
                src_id,
                full,
                program.clone(),
                WorkBudget(65_536),
                false,
            );
            assert_subrect_bit_identical(
                &format!("{name} band_h={band_h}"),
                &ref_vals,
                &ref_valid,
                full,
                &bv,
                &bm,
            );
        }

        // 6. Reversed block delivery.
        let mut rev_engine = Engine::new(Config {
            streaming_band_rows: 7,
            ..Config::default()
        });
        rev_engine.register_source_index(src_id, cog.clone());
        let (rv, rm) = run_window(
            &mut rev_engine,
            &bytes,
            src_id,
            full,
            program.clone(),
            WorkBudget(65_536),
            true,
        );
        assert_subrect_bit_identical(
            &format!("{name} reversed_delivery"),
            &ref_vals,
            &ref_valid,
            full,
            &rv,
            &rm,
        );
    }
}

#[test]
fn tiny_work_budget_progress_and_mid_ring_cancellation_reclaims_arena() {
    let (cog, bytes) = build_seam_cog();
    let src_id = SourceId(11);
    let full = Rect::new(0, 0, W, H);
    let program = compile_nested_slope_of_mean();

    // 1. Reference run.
    let mut ref_eng = Engine::new(Config {
        streaming_band_rows: 16,
        retain_warm: false,
        ..Config::default()
    });
    ref_eng.register_source_index(src_id, cog.clone());
    let (ref_vals, ref_valid) = run_window(
        &mut ref_eng,
        &bytes,
        src_id,
        full,
        program.clone(),
        WorkBudget(65_536),
        false,
    );

    // 2. Tiny work budget (WorkBudget(1)): must yield between rows, finish, and be bit-identical.
    let mut tiny_eng = Engine::new(Config {
        streaming_band_rows: 16,
        retain_warm: false,
        ..Config::default()
    });
    tiny_eng.register_source_index(src_id, cog.clone());
    let (tiny_vals, tiny_valid) = run_window(
        &mut tiny_eng,
        &bytes,
        src_id,
        full,
        program.clone(),
        WorkBudget(1),
        false,
    );
    assert_subrect_bit_identical(
        "tiny_budget",
        &ref_vals,
        &ref_valid,
        full,
        &tiny_vals,
        &tiny_valid,
    );

    // 3. Mid-ring cancellation: start with WorkBudget(1), wait for first Yield while cursor is
    //    mid-strip, then cancel_active() and verify arena returns to baseline!
    let mut cancel_eng = Engine::new(Config {
        streaming_band_rows: 16,
        retain_warm: false,
        ..Config::default()
    });
    cancel_eng.register_source_index(src_id, cog);
    let baseline_arena = cancel_eng.arena_used();

    let qid = cancel_eng.submit_window_spatial(
        vec![InputBinding::fixed(src_id, 0, 0)],
        full,
        program,
        OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    );

    let mut saw_mid_ring_yield = false;
    for _ in 0..10_000 {
        match cancel_eng.poll(WorkBudget(1)) {
            Action::Fetch {
                id, offset, len, ..
            } => {
                deliver_fetch(&mut cancel_eng, &bytes, id, offset, len);
            }
            Action::Yield => {
                // Cursor is active mid-strip (holding scratch + output reservation).
                if cancel_eng.arena_used() > baseline_arena {
                    saw_mid_ring_yield = true;
                    cancel_eng.cancel(qid);
                    break;
                }
            }
            Action::Emit { token, .. } => {
                cancel_eng.release(token);
            }
            Action::Done { .. } => break,
            Action::Failed { err, .. } => panic!("unexpected failure: {err}"),
            _ => {}
        }
    }
    assert!(saw_mid_ring_yield, "expected mid-ring yield before cancel");
    assert_eq!(
        cancel_eng.arena_used(),
        baseline_arena,
        "all stencil scratch and output reservations must be reclaimed on cancel"
    );
    assert!(matches!(cancel_eng.poll(WorkBudget(1024)), Action::Idle));
}

#[test]
fn native_camera_spatial_cache_identity_invalidates_on_operator_or_radius_change() {
    // 64×64 EPSG:3857 raster (16×16 tiles) submitted via submit_native_camera_spatial with
    // ledger residency enabled:
    // 1. First submit focal_mean(r=1) -> emits strips.
    // 2. Repeat identical focal_mean(r=1) -> cache hit (0 strips emitted!).
    // 3. Change radius to focal_mean(r=2) -> cache invalidated (emits strips again!).
    // 4. Change operator to focal_max(r=2) -> cache invalidated (emits strips again!).
    let mut bytes = vec![0u8; 16];
    let mut offsets = Vec::new();
    let mut counts = Vec::new();
    for ty in 0..4u32 {
        for tx in 0..4u32 {
            let off = bytes.len() as u64;
            for ly in 0..16u32 {
                let gy = ty * 16 + ly;
                for lx in 0..16u32 {
                    let gx = tx * 16 + lx;
                    bytes.extend_from_slice(&sample_value(gx, gy).to_le_bytes());
                }
            }
            offsets.push(off);
            counts.push(16 * 16 * 4);
        }
    }
    let bounds = [0.0, 0.0, 640.0, 640.0];
    let ifd = IfdMetaBuilder::new(64, 64)
        .tile_size(16, 16)
        .sample_type(SampleType::Float32)
        .bbox(bounds)
        .offsets_and_counts(offsets, counts)
        .build();
    let cog = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();

    let mut engine = Engine::new(Config {
        paged_native: true,
        gpu_expr: true,
        ..Config::default()
    });
    engine.set_ledger_residency(true);
    let src_id = SourceId(12);
    engine.register_source_index(src_id, cog);

    let camera = rg_plan::Camera3857 {
        bounds,
        width: 64,
        height: 64,
    };

    let run_camera = |eng: &mut Engine, prog: SpatialProgram| -> usize {
        eng.submit_native_camera_spatial(
            vec![InputBinding::auto(src_id, 0)],
            camera,
            prog,
            Vec::new(),
            false,
            None,
        );
        let mut strips = 0usize;
        for _ in 0..100_000 {
            match eng.poll(WorkBudget(65_536)) {
                Action::Fetch {
                    id, offset, len, ..
                } => deliver_fetch(eng, &bytes, id, offset, len),
                Action::NativeStrip { token, .. } => {
                    strips += 1;
                    eng.release(token);
                }
                Action::NativeView(_) | Action::GpuLayer(_) | Action::Yield => {}
                Action::Done { .. } => return strips,
                Action::Failed { err, .. } => panic!("camera query failed: {err}"),
                other => panic!("unexpected action: {other:?}"),
            }
        }
        panic!("camera query stalled");
    };

    let s1 = run_camera(&mut engine, compile_single(Stencil::Mean { radius: 1 }));
    assert!(s1 > 0, "cold focal_mean(r=1) must emit strips");

    let s2 = run_camera(&mut engine, compile_single(Stencil::Mean { radius: 1 }));
    assert_eq!(s2, 0, "identical focal_mean(r=1) must reuse cached derived pages");

    let s3 = run_camera(&mut engine, compile_single(Stencil::Mean { radius: 2 }));
    assert!(s3 > 0, "changing radius (r=1 -> r=2) must invalidate derived pages");

    let s4 = run_camera(&mut engine, compile_single(Stencil::Max { radius: 2 }));
    assert!(s4 > 0, "changing operator (mean -> max) must invalidate derived pages");
}
