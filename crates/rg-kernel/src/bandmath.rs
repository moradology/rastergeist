//! Text-expression band math and WASM SIMD128 transcendentals backed by [`rastermath`].
//!
//! `rg-kernel`'s native [`Frame`](crate::Frame) VM + [`R32uiPlan`](crate::R32uiPlan) remain
//! the hot path for three-state-validity SSA bytecode (`rg-expr`) and WebGL2 GLSL/interval
//! pruning. This module exposes `rastermath`'s zero-dependency text expression compiler,
//! `<= 2 ULP` WASM SIMD128 transcendentals (`sin`, `cos`, `pow`, `exp`, `ln`, `log10`, `atan2`,
//! etc.), `compile_named` / `eval_plane_from` band ergonomics, and `Program::nan_strict()`.
//!
//! For a shared byte mask, [`PointwiseProgram::eval_slices_masked`] writes into the
//! caller's output without row scratch. Zero forces NaN, so this cannot encode
//! separate per-band validity or the Frame VM's three states.
//!
//! # Division semantics note
//!
//! `rastermath`'s tile VM ([`Program`] / [`PointwiseProgram`]) maps near-zero denominators
//! (`|denom| < 1e-12`, `DIV_EPSILON`) to `NaN` (nodata), whereas `rg-kernel`'s `Frame` VM
//! rejects only exact zero (`denom == 0.0`). Callers needing exact-zero IEEE division should
//! keep using `rg-expr` / `Frame` or [`NumexprProgram`].

pub use rastermath::wire::{Arithmetic, Backend, OpBudget, Precision};
pub use rastermath::{
    Band, CompileError, CompileErrorKind, CompileOptions, EvalError, ExprDialect, NumexprProgram,
    PlaneScratch, PlaneSize, PointwiseProgram, Program, RowScratch, SpatialProgram, wire,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Frame, RowView};
    use rg_expr::{Expr, Program as RgProgram};

    #[test]
    fn pointwise_transcendentals_match_scalar_reference() {
        let trig = PointwiseProgram::compile("sin(b1) + cos(b2)").unwrap();
        let pow_prog = PointwiseProgram::compile("b1 ** b2").unwrap();
        let log_prog = PointwiseProgram::compile("log10(b1)").unwrap();

        let b1: Vec<f32> = (1..=257).map(|i| i as f32 * 0.037).collect();
        let b2: Vec<f32> = (1..=257).map(|i| (i as f32 * 0.021) - 2.0).collect();

        let mut out_trig = vec![0.0f32; b1.len()];
        let mut out_pow = vec![0.0f32; b1.len()];
        let mut out_log = vec![0.0f32; b1.len()];

        let mut scratch = RowScratch::<64>::new();
        trig.eval_slices(&[&b1, &b2], &mut scratch, &mut out_trig)
            .unwrap();
        pow_prog
            .eval_slices(&[&b1, &b2], &mut scratch, &mut out_pow)
            .unwrap();
        log_prog
            .eval_slices(&[&b1], &mut scratch, &mut out_log)
            .unwrap();

        for i in 0..b1.len() {
            let want_trig = b1[i].sin() + b2[i].cos();
            let want_pow = b1[i].powf(b2[i]);
            let want_log = b1[i].log10();
            assert!(
                (out_trig[i] - want_trig).abs() <= 1e-5,
                "trig[{i}]: got {}, want {want_trig}",
                out_trig[i]
            );
            let pow_tol = want_pow.abs().max(1.0) * 1e-5;
            assert!(
                (out_pow[i] - want_pow).abs() <= pow_tol,
                "pow[{i}]: got {}, want {want_pow}",
                out_pow[i]
            );
            assert!(
                (out_log[i] - want_log).abs() <= 1e-5,
                "log10[{i}]: got {}, want {want_log}",
                out_log[i]
            );
        }
    }

    #[test]
    fn named_bands_and_nan_strict_work() {
        let prog = Program::compile_named("(nir - red) / (nir + red)", ["red", "nir"]).unwrap();
        assert!(prog.nan_strict());
        let red = [0.1f32, 0.2, 0.3, 0.4];
        let nir = [0.5f32, 0.6, 0.7, 0.8];
        let mut out = [0.0f32; 4];
        let mut scratch = PlaneScratch::new();
        let out_size = prog
            .eval_plane_from(
                PlaneSize::new(2, 2),
                |band| match band.number() {
                    1 => Some(&red[..]),
                    2 => Some(&nir[..]),
                    _ => None,
                },
                &mut scratch,
                &mut out,
            )
            .unwrap();
        assert_eq!(out_size, PlaneSize::new(2, 2));
        for i in 0..4 {
            let want = (nir[i] - red[i]) / (nir[i] + red[i]);
            assert!((out[i] - want).abs() < 1e-6);
        }
    }

    #[test]
    fn ndvi_matches_rg_kernel_frame_vm() {
        let red = [0.1f32, 0.25, 0.5, 0.15, 0.8, 0.0, 0.3, 0.4];
        let nir = [0.6f32, 0.75, 0.5, 0.9, 0.2, 0.0, 0.7, 0.4];
        let valid = [0xFFu8; 8];

        let rg_prog = RgProgram::compile(&Expr::norm_diff(Expr::band(1), Expr::band(0))).unwrap();
        let mut frame = Frame::new();
        let views = [
            RowView::ResampledF32 {
                values: &red,
                valid: &valid,
            },
            RowView::ResampledF32 {
                values: &nir,
                valid: &valid,
            },
        ];
        let reg = frame.eval_chunk(&rg_prog, &views, 0, red.len()).unwrap();

        let rm_prog = PointwiseProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();
        let mut rm_out = [0.0f32; 8];
        let mut scratch = RowScratch::<64>::new();
        rm_prog
            .eval_slices(&[&red, &nir], &mut scratch, &mut rm_out)
            .unwrap();

        for i in 0..red.len() {
            if red[i] + nir[i] == 0.0 {
                assert!(rm_out[i].is_nan());
                assert_eq!(frame.m[reg].0[i], 0x00);
            } else {
                assert!((rm_out[i] - frame.f[reg].0[i]).abs() < 1e-6);
            }
        }
    }
}
