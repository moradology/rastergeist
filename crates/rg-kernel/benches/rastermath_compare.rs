//! Microbenchmark comparing `rg-kernel` VM (`#90` 256-lane + short tails) and `rastermath`
//! (`PointwiseProgram` SIMD128 transcendentals and `SpatialOp` focal ops).
//!
//! Native:
//! `cargo bench -p rg-kernel --bench rastermath_compare`
//!
//! WASM SIMD128:
//! `RUSTFLAGS="-C target-feature=+simd128" cargo build -p rg-kernel --bench rastermath_compare --profile wasm-release --target wasm32-unknown-unknown`

use rg_core::LANES;
use rg_expr::{Expr, Program as RgProgram};
use rg_kernel::bandmath::{PointwiseProgram, RowScratch};
use rg_kernel::{Frame, RowView};
use std::hint::black_box;

const ITERS: usize = 4096;

fn make_inputs(len: usize) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let mut b1 = Vec::with_capacity(len);
    let mut b2 = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32 + 1.0) * 0.013;
        b1.push(0.5 + (t % 3.0));
        b2.push(1.2 + ((t * 1.7) % 2.5));
    }
    let valid = vec![0xFFu8; len];
    (b1, b2, valid)
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub fn run_mode(mode: u32) -> f32 {
    let len = if mode % 2 == 0 { LANES } else { 13 };
    let (b1, b2, valid) = make_inputs(len);
    let views = [
        RowView::ResampledF32 {
            values: &b1,
            valid: &valid,
        },
        RowView::ResampledF32 {
            values: &b2,
            valid: &valid,
        },
    ];
    let mut frame = Frame::new();
    let mut scratch = RowScratch::<64>::new();
    let mut out = vec![0.0f32; len];
    let mut acc = 0.0f32;

    match mode / 2 {
        // 0: rg-kernel Frame VM NDVI (256-lane / 13-lane)
        0 => {
            let prog = RgProgram::compile(&Expr::norm_diff(Expr::band(1), Expr::band(0))).unwrap();
            for _ in 0..ITERS {
                let reg = frame.eval_chunk(&prog, &views, 0, len).unwrap();
                acc += black_box(frame.f[reg].0[0]);
            }
        }
        // 1: rastermath PointwiseProgram NDVI (256-lane / 13-lane)
        1 => {
            let prog = PointwiseProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();
            for _ in 0..ITERS {
                prog.eval_slices(&[&b1, &b2], &mut scratch, &mut out).unwrap();
                acc += black_box(out[0]);
            }
        }
        // 2: rg-kernel Frame VM log10(b1) (scalar f32::log10)
        2 => {
            let prog = RgProgram::compile(&Expr::log10(Expr::band(0))).unwrap();
            for _ in 0..ITERS {
                let reg = frame.eval_chunk(&prog, &views, 0, len).unwrap();
                acc += black_box(frame.f[reg].0[0]);
            }
        }
        // 3: rastermath PointwiseProgram log10(b1) (WASM SIMD128 <= 2 ULP)
        3 => {
            let prog = PointwiseProgram::compile("log10(b1)").unwrap();
            for _ in 0..ITERS {
                prog.eval_slices(&[&b1], &mut scratch, &mut out).unwrap();
                acc += black_box(out[0]);
            }
        }
        // 4: scalar libm sin(b1) + cos(b2)
        4 => {
            for _ in 0..ITERS {
                for i in 0..len {
                    out[i] = b1[i].sin() + b2[i].cos();
                }
                acc += black_box(out[0]);
            }
        }
        // 5: rastermath PointwiseProgram sin(b1) + cos(b2) (WASM SIMD128 <= 2 ULP)
        5 => {
            let prog = PointwiseProgram::compile("sin(b1) + cos(b2)").unwrap();
            for _ in 0..ITERS {
                prog.eval_slices(&[&b1, &b2], &mut scratch, &mut out).unwrap();
                acc += black_box(out[0]);
            }
        }
        // 6: scalar libm b1.powf(b2)
        6 => {
            for _ in 0..ITERS {
                for i in 0..len {
                    out[i] = b1[i].powf(b2[i]);
                }
                acc += black_box(out[0]);
            }
        }
        // 7: rastermath PointwiseProgram b1 ** b2 (WASM SIMD128 f64x2)
        _ => {
            let prog = PointwiseProgram::compile("b1 ** b2").unwrap();
            for _ in 0..ITERS {
                prog.eval_slices(&[&b1, &b2], &mut scratch, &mut out).unwrap();
                acc += black_box(out[0]);
            }
        }
    }
    acc
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    let labels = [
        "rg-kernel NDVI (256)",
        "rg-kernel NDVI (13)",
        "rastermath NDVI (256)",
        "rastermath NDVI (13)",
        "rg-kernel log10 (256)",
        "rg-kernel log10 (13)",
        "rastermath log10 (256)",
        "rastermath log10 (13)",
        "scalar sin+cos (256)",
        "scalar sin+cos (13)",
        "rastermath sin+cos (256)",
        "rastermath sin+cos (13)",
        "scalar pow (256)",
        "scalar pow (13)",
        "rastermath pow (256)",
        "rastermath pow (13)",
    ];
    for (mode, label) in labels.iter().enumerate() {
        let start = std::time::Instant::now();
        let acc = black_box(run_mode(mode as u32));
        println!("{label:<26} {:>10.3?} (acc={acc:.2})", start.elapsed());
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {}
