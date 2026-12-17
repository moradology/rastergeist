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

    // 3. Mid-ring cancellation, supersession, and failure: start with WorkBudget(1), wait for
    //    Yield while the stencil cursor holds its scratch + output reservation, then verify
    //    exact arena reclamation across cancel, supersede, and failure!
    let expected_scratch = rg_plan::estimate_stencil_scratch_bytes(&program, TW).unwrap();
    let expected_out = (TW * 16 * 4) as usize;
    let min_cursor_charge = expected_scratch + expected_out;

    // (a) Mid-ring cancellation
    {
        let mut cancel_eng = Engine::new(Config {
            streaming_band_rows: 16,
            retain_warm: false,
            ..Config::default()
        });
        cancel_eng.register_source_index(src_id, cog.clone());
        let baseline_arena = cancel_eng.arena_used();

        let qid = cancel_eng.submit_window_spatial(
            vec![InputBinding::fixed(src_id, 0, 0)],
            full,
            program.clone(),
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
                } => deliver_fetch(&mut cancel_eng, &bytes, id, offset, len),
                Action::Yield => {
                    if cancel_eng.has_active_stencil_cursor() {
                        assert!(
                            cancel_eng.arena_used() >= baseline_arena + min_cursor_charge,
                            "active cursor must charge at least scratch+output ({min_cursor_charge} B)"
                        );
                        saw_mid_ring_yield = true;
                        cancel_eng.cancel(qid);
                        break;
                    }
                }
                Action::Emit { token, .. } => cancel_eng.release(token),
                Action::Done { .. } => break,
                Action::Failed { err, .. } => panic!("unexpected failure: {err}"),
                _ => {}
            }
        }
        assert!(
            saw_mid_ring_yield,
            "expected mid-ring yield with active stencil scratch reservation (>= {min_cursor_charge} B)"
        );
        assert_eq!(
            cancel_eng.arena_used(),
            baseline_arena,
            "all stencil scratch and output reservations must be reclaimed on cancel"
        );
        assert!(matches!(cancel_eng.poll(WorkBudget(1024)), Action::Idle));
    }

    // (b) Mid-ring supersession
    {
        let mut sup_eng = Engine::new(Config {
            streaming_band_rows: 16,
            retain_warm: false,
            ..Config::default()
        });
        sup_eng.register_source_index(src_id, cog.clone());
        let baseline_arena = sup_eng.arena_used();

        sup_eng.submit_window_spatial(
            vec![InputBinding::fixed(src_id, 0, 0)],
            full,
            program.clone(),
            OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        );

        let mut superseded = false;
        for _ in 0..10_000 {
            match sup_eng.poll(WorkBudget(1)) {
                Action::Fetch {
                    id, offset, len, ..
                } => deliver_fetch(&mut sup_eng, &bytes, id, offset, len),
                Action::Yield => {
                    if sup_eng.has_active_stencil_cursor() {
                        assert!(
                            sup_eng.arena_used() >= baseline_arena + min_cursor_charge,
                            "active cursor must charge at least scratch+output ({min_cursor_charge} B)"
                        );
                        superseded = true;
                        // Supersede mid-cursor with a small tile query and run it to completion.
                        let (tv, tm) = run_window(
                            &mut sup_eng,
                            &bytes,
                            src_id,
                            Rect::new(16, 16, 32, 32),
                            compile_single(Stencil::Tri),
                            WorkBudget(65_536),
                            false,
                        );
                        assert_eq!(tv.len(), 256);
                        assert!(tm.iter().all(|&m| m == 0xFF));
                        break;
                    }
                }
                Action::Emit { token, .. } => sup_eng.release(token),
                Action::Done { .. } => break,
                Action::Failed { err, .. } => panic!("unexpected failure: {err}"),
                _ => {}
            }
        }
        assert!(superseded, "expected mid-ring yield before supersession");
        assert_eq!(
            sup_eng.arena_used(),
            baseline_arena,
            "all stencil scratch and output reservations must be reclaimed on supersession"
        );
    }

    // (c) Stencil failure (slope on un-georeferenced source) reclaims all arena bytes cleanly.
    {
        let mut fail_eng = Engine::new(Config {
            streaming_band_rows: 16,
            retain_warm: false,
            ..Config::default()
        });
        let no_crs_ifd = IfdMetaBuilder::new(W, H)
            .tile_size(TW, TH)
            .sample_type(SampleType::Float32)
            .offsets_and_counts(
                (0..16u64).map(|i| 16 + i * u64::from(TW * TH * 4)).collect(),
                vec![TW * TH * 4; 16],
            )
            .build();
        let no_crs_cog = CogIndexBuilder::from_ifd(no_crs_ifd).build();
        let no_crs_id = SourceId(19);
        fail_eng.register_source_index(no_crs_id, no_crs_cog);
        let baseline_arena = fail_eng.arena_used();

        fail_eng.submit_window_spatial(
            vec![InputBinding::fixed(no_crs_id, 0, 0)],
            Rect::new(0, 0, 16, 16),
            compile_single(Stencil::Slope),
            OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        );
        let mut failed = false;
        for _ in 0..10_000 {
            match fail_eng.poll(WorkBudget(65_536)) {
                Action::Fetch {
                    id, offset, len, ..
                } => deliver_fetch(&mut fail_eng, &bytes, id, offset, len),
                Action::Failed { .. } => {
                    failed = true;
                    break;
                }
                Action::Yield => {}
                other => panic!("expected Failed on un-georeferenced slope, got {other:?}"),
            }
        }
        assert!(failed, "slope on un-georeferenced source must fail");
        assert_eq!(
            fail_eng.arena_used(),
            baseline_arena,
            "all stencil reservations must be reclaimed on failure"
        );
    }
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

#[test]
fn switching_sources_with_same_spatial_program_invalidates_derived_pages() {
    // P1 #1 regression: two distinct EPSG:3857 sources with identical geometry (64×64, 16×16 tiles)
    // and constant values 10.0 vs 50.0, rendered with the SAME focal_mean(b0, 3) program.
    let build_const = |val: f32| -> (rg_format::CogIndex, Vec<u8>) {
        let mut bytes = vec![0u8; 16];
        let mut offsets = Vec::new();
        let mut counts = Vec::new();
        for _ in 0..16 {
            let off = bytes.len() as u64;
            for _ in 0..(16 * 16) {
                bytes.extend_from_slice(&val.to_le_bytes());
            }
            offsets.push(off);
            counts.push(16 * 16 * 4);
        }
        let ifd = IfdMetaBuilder::new(64, 64)
            .tile_size(16, 16)
            .sample_type(SampleType::Float32)
            .bbox([0.0, 0.0, 640.0, 640.0])
            .offsets_and_counts(offsets, counts)
            .build();
        (CogIndexBuilder::from_ifd(ifd).epsg(3857).build(), bytes)
    };

    let (cog_a, bytes_a) = build_const(10.0);
    let (cog_b, bytes_b) = build_const(50.0);
    let src_a = SourceId(20);
    let src_b = SourceId(21);

    let mut engine = Engine::new(Config {
        paged_native: true,
        gpu_expr: true,
        ..Config::default()
    });
    engine.set_ledger_residency(true);
    engine.register_source_index(src_a, cog_a);
    engine.register_source_index(src_b, cog_b);

    let camera = rg_plan::Camera3857 {
        bounds: [0.0, 0.0, 640.0, 640.0],
        width: 64,
        height: 64,
    };
    let prog = compile_single(Stencil::Mean { radius: 1 });

    let run = |eng: &mut Engine, sid: SourceId, buf: &[u8]| -> (usize, Vec<f32>) {
        eng.submit_native_camera_spatial(
            vec![InputBinding::auto(sid, 0)],
            camera,
            prog.clone(),
            Vec::new(),
            false,
            None,
        );
        let mut strips = 0usize;
        let mut decoded = Vec::new();
        for _ in 0..100_000 {
            match eng.poll(WorkBudget(65_536)) {
                Action::Fetch {
                    id, offset, len, ..
                } => deliver_fetch(eng, buf, id, offset, len),
                Action::NativeStrip { data, token, .. } => {
                    strips += 1;
                    for chunk in data.chunks_exact(4) {
                        if let Some(v) =
                            rg_core::r32ui::decode(u32::from_le_bytes(chunk.try_into().unwrap()))
                        {
                            decoded.push(v);
                        }
                    }
                    eng.release(token);
                }
                Action::NativeView(_) | Action::GpuLayer(_) | Action::Yield => {}
                Action::Done { .. } => return (strips, decoded),
                Action::Failed { err, .. } => panic!("query failed: {err}"),
                other => panic!("unexpected action: {other:?}"),
            }
        }
        panic!("query stalled");
    };

    let (strips_a, vals_a) = run(&mut engine, src_a, &bytes_a);
    assert!(strips_a > 0);
    assert!(vals_a.iter().all(|&v| (v - 10.0).abs() < 1e-5));

    let (strips_b, vals_b) = run(&mut engine, src_b, &bytes_b);
    assert!(
        strips_b > 0,
        "switching sources with the same spatial program must invalidate derived pages"
    );
    assert!(
        !vals_b.is_empty() && vals_b.iter().all(|&v| (v - 50.0).abs() < 1e-5),
        "second source must output 50.0, not stale 10.0"
    );
}

#[test]
fn native_camera_spatial_histogram_clips_to_viewport_on_cold_and_warm_renders() {
    // P1 #2 regression: 112×112 viewport over a 128×128 TIFF (64×64 tiles).
    // Both cold AND warm stencil renders must report exact 112 * 112 = 12,544 histogram pixels,
    // matching the pointwise control!
    let mut bytes = vec![0u8; 16];
    let mut offsets = Vec::new();
    let mut counts = Vec::new();
    for ty in 0..2u32 {
        for tx in 0..2u32 {
            let off = bytes.len() as u64;
            for ly in 0..64u32 {
                let gy = ty * 64 + ly;
                for lx in 0..64u32 {
                    let gx = tx * 64 + lx;
                    let v = ((gx + gy) % 200) as f32 + 1.0;
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            offsets.push(off);
            counts.push(64 * 64 * 4);
        }
    }
    let ifd = IfdMetaBuilder::new(128, 128)
        .tile_size(64, 64)
        .sample_type(SampleType::Float32)
        .bbox([0.0, 0.0, 128.0, 128.0])
        .offsets_and_counts(offsets, counts)
        .build();
    let cog = CogIndexBuilder::from_ifd(ifd).epsg(3857).build();
    let src_id = SourceId(22);

    // 112×112 interior viewport [8, 120) × [8, 120) -> 12,544 pixels.
    let camera = rg_plan::Camera3857 {
        bounds: [8.0, 8.0, 120.0, 120.0],
        width: 112,
        height: 112,
    };
    let hist_spec = Some((0.0, 300.0, 16));

    let drive_hist = |eng: &mut Engine| -> u64 {
        for _ in 0..100_000 {
            match eng.poll(WorkBudget(65_536)) {
                Action::Fetch {
                    id, offset, len, ..
                } => deliver_fetch(eng, &bytes, id, offset, len),
                Action::NativeStrip { token, .. } => eng.release(token),
                Action::NativeView(_) | Action::GpuLayer(_) | Action::Yield => {}
                Action::Done { stats, .. } => {
                    return stats
                        .histogram
                        .as_ref()
                        .expect("expected histogram in Done stats")
                        .valid_count;
                }
                Action::Failed { err, .. } => panic!("query failed: {err}"),
                other => panic!("unexpected action: {other:?}"),
            }
        }
        panic!("query stalled");
    };

    // Pointwise control.
    let mut pw_eng = Engine::new(Config {
        paged_native: true,
        gpu_expr: false,
        ..Config::default()
    });
    pw_eng.set_ledger_residency(true);
    pw_eng.register_source_index(src_id, cog.clone());
    let pw_prog = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
    pw_eng.submit_native_camera_with_sketch(
        vec![InputBinding::auto(src_id, 0)],
        camera,
        pw_prog,
        Vec::new(),
        hist_spec,
    );
    let pw_count = drive_hist(&mut pw_eng);
    assert_eq!(pw_count, 112 * 112);

    // Stencil cold + warm renders on the same ledger-resident engine.
    let mut sp_eng = Engine::new(Config {
        paged_native: true,
        gpu_expr: true,
        ..Config::default()
    });
    sp_eng.set_ledger_residency(true);
    sp_eng.register_source_index(src_id, cog);
    let sp_prog = compile_single(Stencil::Mean { radius: 1 });

    sp_eng.submit_native_camera_spatial(
        vec![InputBinding::auto(src_id, 0)],
        camera,
        sp_prog.clone(),
        Vec::new(),
        true,
        hist_spec,
    );
    let cold_count = drive_hist(&mut sp_eng);
    assert_eq!(
        cold_count,
        112 * 112,
        "cold spatial camera histogram must clip to viewport (12,544 pixels)"
    );

    sp_eng.submit_native_camera_spatial(
        vec![InputBinding::auto(src_id, 0)],
        camera,
        sp_prog,
        Vec::new(),
        true,
        hist_spec,
    );
    let warm_count = drive_hist(&mut sp_eng);
    assert_eq!(
        warm_count,
        112 * 112,
        "warm spatial camera histogram must still count exact 12,544 viewport pixels"
    );
}

#[test]
fn intermediate_stages_never_manufacture_valid_pixels_outside_raster_bounds() {
    // P2 #4 regression: on z(x, y) = x + y (32×32, 16×16 tiles),
    // focal_mean(focal_mean(b0, 3), 3) at (0, 0) must equal 1.5,
    // and focal_mean(is_valid(b0), 3) at (0, 0) must equal 1.0!
    let mut bytes = vec![0u8; 16];
    let mut offsets = Vec::new();
    let mut counts = Vec::new();
    for ty in 0..2u32 {
        for tx in 0..2u32 {
            let off = bytes.len() as u64;
            for ly in 0..16u32 {
                let gy = ty * 16 + ly;
                for lx in 0..16u32 {
                    let gx = tx * 16 + lx;
                    bytes.extend_from_slice(&((gx + gy) as f32).to_le_bytes());
                }
            }
            offsets.push(off);
            counts.push(16 * 16 * 4);
        }
    }
    let ifd = IfdMetaBuilder::new(32, 32)
        .tile_size(16, 16)
        .sample_type(SampleType::Float32)
        .offsets_and_counts(offsets, counts)
        .build();
    let cog = CogIndexBuilder::from_ifd(ifd).build();
    let src_id = SourceId(23);

    let mut engine = Engine::new(Config::default());
    engine.register_source_index(src_id, cog);

    // 1. focal_mean(focal_mean(b0, 3), 3) at (0, 0) == 1.5
    let nested_mean = {
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let m1 = dag.stencil(Stencil::Mean { radius: 1 }, b0);
        let m2 = dag.stencil(Stencil::Mean { radius: 1 }, m1);
        match dag.compile(m2).unwrap() {
            CompiledExpr::Spatial(p) => *p,
            _ => unreachable!(),
        }
    };
    let (vals, valid) = run_window(
        &mut engine,
        &bytes,
        src_id,
        Rect::new(0, 0, 32, 32),
        nested_mean,
        WorkBudget(65_536),
        false,
    );
    assert_eq!(valid[0], 0xFF);
    assert!(
        (vals[0] - 1.5).abs() < 1e-6,
        "focal_mean(focal_mean(x+y, 3), 3) at (0,0) must be 1.5, got {}",
        vals[0]
    );

    // 2. focal_mean(is_valid(b0), 3) at (0, 0) == 1.0
    let mean_is_valid = {
        let mut dag = SpatialDag::new();
        let b0 = dag.band(0);
        let iv = dag.is_valid(b0);
        let m = dag.stencil(Stencil::Mean { radius: 1 }, iv);
        match dag.compile(m).unwrap() {
            CompiledExpr::Spatial(p) => *p,
            _ => unreachable!(),
        }
    };
    let (iv_vals, iv_valid) = run_window(
        &mut engine,
        &bytes,
        src_id,
        Rect::new(0, 0, 32, 32),
        mean_is_valid,
        WorkBudget(65_536),
        false,
    );
    assert_eq!(iv_valid[0], 0xFF);
    assert!(
        (iv_vals[0] - 1.0).abs() < 1e-6,
        "focal_mean(is_valid(b0), 3) at (0,0) must be 1.0, got {}",
        iv_vals[0]
    );
}

#[test]
fn unsupported_stencil_input_fails_before_fetch() {
    let mut engine = Engine::new(Config::default());
    let (mut cog, _) = build_seam_cog();
    std::sync::Arc::make_mut(&mut cog.ifds)[0].level.sample_type = SampleType::CFloat32;
    let id = SourceId(1);
    engine.register_source_index(id, cog);
    engine.submit_window_spatial(
        vec![InputBinding::fixed(id, 0, 0)],
        Rect::new(0, 0, W, H),
        compile_single(Stencil::Mean { radius: 1 }),
        OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    );
    match engine.poll(WorkBudget(65_536)) {
        Action::Failed { err, .. } => assert!(err.to_string().contains("CFloat32"), "{err}"),
        a => panic!("expected planning failure, got {a:?}"),
    }
}
