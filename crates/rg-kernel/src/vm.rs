use crate::load::load_band_chunk;
use crate::{RowView, quad};
use rg_core::{F32Reg, LANES, Mask, Summary};
use rg_expr::{Insn, MAX_REGS, Op, Program};

/// Reusable L1-resident VM register frame (~20 KiB total).
pub struct Frame {
    pub f: [F32Reg; MAX_REGS],
    pub m: [Mask; MAX_REGS],
    pub s: [Summary; MAX_REGS],
}

/// One register's validity. `All` and `None` leave the register's mask storage
/// stale, so only `Mixed` exposes it. Lanes at or beyond the chunk length are
/// unspecified.
#[derive(Clone, Copy)]
pub enum Validity<'a> {
    All,
    None,
    Mixed(&'a [u8; LANES]),
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            f: [F32Reg::default(); MAX_REGS],
            m: [Mask::ALL_VALID; MAX_REGS],
            s: [Summary::AllValid; MAX_REGS],
        }
    }
}

impl Frame {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn validity(&self, r: usize) -> Validity<'_> {
        match self.s[r] {
            Summary::AllValid => Validity::All,
            Summary::NoneValid => Validity::None,
            Summary::Mixed => Validity::Mixed(&self.m[r].0),
        }
    }

    /// Set register `r`'s summary, copying the mask bytes only for `Mixed`.
    #[inline]
    pub fn set_validity(&mut self, r: usize, validity: Validity<'_>) {
        self.s[r] = match validity {
            Validity::All => Summary::AllValid,
            Validity::None => Summary::NoneValid,
            Validity::Mixed(mask) => {
                self.m[r].0 = *mask;
                Summary::Mixed
            }
        };
    }

    /// Materialize a register's mask bytes, ignoring stale storage.
    #[inline]
    fn mask_bytes(&self, r: usize) -> [u8; LANES] {
        match self.validity(r) {
            Validity::All => [0xFF; LANES],
            Validity::None => [0x00; LANES],
            Validity::Mixed(mask) => *mask,
        }
    }

    /// Give `d` the validity of `a`. Returns false if no lane needs a value.
    #[inline]
    fn propagate_validity(&mut self, d: usize, a: usize) -> bool {
        self.s[d] = self.s[a];
        if d != a && self.s[d] == Summary::Mixed {
            self.m[d] = self.m[a];
        }
        self.s[d] != Summary::NoneValid
    }

    /// A lane-wise binary op, valid where both operands are. It computes all
    /// `LANES` for a fixed-width loop; tail results are garbage nobody reads.
    #[inline(always)]
    fn binary_lanes(&mut self, d: usize, a: usize, b: usize, op: impl Fn(f32, f32) -> f32) {
        let (sa, sb) = (self.s[a], self.s[b]);
        let sum = sa.and(sb);
        self.s[d] = sum;
        if sum == Summary::NoneValid {
            return;
        }
        for i in 0..LANES {
            self.f[d].0[i] = op(self.f[a].0[i], self.f[b].0[i]);
        }
        if sum == Summary::Mixed {
            combine_and_mask(&mut self.m, d, a, b, sa, sb);
        }
    }

    /// A partial unary op: lanes where `ok` fails become invalid zeros. Only the
    /// first `len` lanes are visited, so tail garbage cannot reach the summary.
    #[inline(always)]
    fn unary_domain(
        &mut self,
        d: usize,
        a: usize,
        len: usize,
        ok: impl Fn(f32) -> bool,
        op: impl Fn(f32) -> f32,
    ) {
        let sa = self.s[a];
        if sa == Summary::NoneValid {
            self.set_validity(d, Validity::None);
            return;
        }
        let mut rejected = false;
        for i in 0..len {
            let v = self.f[a].0[i];
            if ok(v) {
                self.f[d].0[i] = op(v);
                self.m[d].0[i] = if sa == Summary::AllValid {
                    0xFF
                } else {
                    self.m[a].0[i]
                };
            } else {
                self.f[d].0[i] = 0.0;
                self.m[d].0[i] = 0x00;
                rejected = true;
            }
        }
        self.s[d] = if rejected || sa == Summary::Mixed {
            Summary::from_mask(&self.m[d], len)
        } else {
            Summary::AllValid
        };
    }

    /// Execute `program` for `len` pixels starting at column `x0` in `inputs`,
    /// which must bind at least `program.num_inputs()` rows.
    /// Returns the output register index.
    pub fn eval_chunk(
        &mut self,
        program: &Program,
        inputs: &[RowView<'_>],
        x0: usize,
        len: usize,
    ) -> usize {
        debug_assert!(len <= LANES);
        debug_assert!(inputs.len() >= usize::from(program.num_inputs()));
        for &insn in program.insns() {
            self.step(insn, inputs, x0, len);
        }
        usize::from(program.output_reg())
    }

    /// Execute one instruction. Every arm honors the aliasing contract on [`Insn`].
    #[inline(always)]
    fn step(&mut self, Insn { dst, op }: Insn, inputs: &[RowView<'_>], x0: usize, len: usize) {
        match op {
            Op::Band {
                input_idx,
                scale,
                add_offset,
            } => {
                let d = dst as usize;
                let view = inputs[input_idx as usize];
                let summary = load_band_chunk(
                    view,
                    x0,
                    len,
                    scale.get(),
                    add_offset.get(),
                    &mut self.f[d].0,
                    &mut self.m[d].0,
                );
                self.s[d] = summary;
            }
            Op::Const(val) => {
                let d = dst as usize;
                self.f[d].0[..len].fill(val.get());
                self.set_validity(d, Validity::All);
            }
            Op::Add(a, b) => {
                self.binary_lanes(dst.into(), a.into(), b.into(), |x, y| x + y);
            }
            Op::Sub(a, b) => {
                self.binary_lanes(dst.into(), a.into(), b.into(), |x, y| x - y);
            }
            Op::Mul(a, b) => {
                self.binary_lanes(dst.into(), a.into(), b.into(), |x, y| x * y);
            }
            Op::Div(a, b) => {
                let (d, a, b) = (dst as usize, a as usize, b as usize);
                quad::frame_div(self, d, a, b, len);
            }
            Op::Abs(a) => {
                let (d, a) = (dst as usize, a as usize);
                if self.propagate_validity(d, a) {
                    for i in 0..LANES {
                        self.f[d].0[i] = self.f[a].0[i].abs();
                    }
                }
            }
            // NaN is inside both domains and stays a valid NaN.
            Op::Sqrt(a) => {
                let ok = |v: f32| v >= 0.0 || v.is_nan();
                self.unary_domain(dst.into(), a.into(), len, ok, f32::sqrt);
            }
            Op::Log10(a) => {
                let ok = |v: f32| v > 0.0 || v.is_nan();
                self.unary_domain(dst.into(), a.into(), len, ok, f32::log10);
            }
            Op::Clamp { x: a, lo, hi } => {
                let (d, a) = (dst as usize, a as usize);
                if self.propagate_validity(d, a) {
                    quad::frame_clamp(self, d, a, lo.get(), hi.get());
                }
            }
            Op::CmpGt(a, b) => {
                let gt = |x, y| if x > y { 1.0 } else { 0.0 };
                self.binary_lanes(dst.into(), a.into(), b.into(), gt);
            }
            Op::CmpLt(a, b) => {
                let lt = |x, y| if x < y { 1.0 } else { 0.0 };
                self.binary_lanes(dst.into(), a.into(), b.into(), lt);
            }
            Op::Select {
                cond,
                then_v,
                else_v,
            } => {
                let (d, c, t, e) = (
                    dst as usize,
                    cond as usize,
                    then_v as usize,
                    else_v as usize,
                );
                let (sc, st, se) = (self.s[c], self.s[t], self.s[e]);
                if sc == Summary::NoneValid {
                    self.set_validity(d, Validity::None);
                    return;
                }
                // Capture selector once BEFORE writing f[d] (fixes dst == cond aliasing!).
                let fc = self.f[c].0;
                let ft = self.f[t].0;
                let fe = self.f[e].0;
                let mut sel = [0u8; LANES];
                for i in 0..LANES {
                    let pick_then = fc[i] != 0.0;
                    self.f[d].0[i] = if pick_then { ft[i] } else { fe[i] };
                    sel[i] = (pick_then as u8).wrapping_neg();
                }
                if sc == Summary::AllValid && st == Summary::AllValid && se == Summary::AllValid {
                    self.set_validity(d, Validity::All);
                } else {
                    let mc_buf = self.mask_bytes(c);
                    let mt_buf = self.mask_bytes(t);
                    let me_buf = self.mask_bytes(e);
                    for i in 0..LANES {
                        let chosen_m = (sel[i] & mt_buf[i]) | (!sel[i] & me_buf[i]);
                        self.m[d].0[i] = mc_buf[i] & chosen_m;
                    }
                    self.s[d] = Summary::from_mask(&self.m[d], len);
                }
            }
            Op::IsValid(a) => {
                let (d, a) = (dst as usize, a as usize);
                match self.validity(a) {
                    Validity::All => self.f[d].0[..len].fill(1.0),
                    Validity::None => self.f[d].0[..len].fill(0.0),
                    Validity::Mixed(mask) => {
                        let mask = *mask;
                        for i in 0..len {
                            self.f[d].0[i] = if mask[i] != 0 { 1.0 } else { 0.0 };
                        }
                    }
                }
                self.set_validity(d, Validity::All);
            }
            Op::Coalesce(a, b) => {
                let (d, a, b) = (dst as usize, a as usize, b as usize);
                let (sa, sb) = (self.s[a], self.s[b]);
                match (sa, sb) {
                    (Summary::AllValid, _) => {
                        if d != a {
                            self.f[d] = self.f[a];
                        }
                        self.set_validity(d, Validity::All);
                    }
                    (Summary::NoneValid, _) => {
                        if d != b {
                            self.f[d] = self.f[b];
                            self.m[d] = self.m[b];
                        }
                        self.s[d] = sb;
                    }
                    (_, Summary::NoneValid) => {
                        if d != a {
                            self.f[d] = self.f[a];
                            self.m[d] = self.m[a];
                        }
                        self.s[d] = sa;
                    }
                    _ => {
                        let fa = self.f[a].0;
                        let fb = self.f[b].0;
                        let ma_buf = self.m[a].0;
                        let mb_buf = self.mask_bytes(b);
                        for i in 0..LANES {
                            if ma_buf[i] != 0 {
                                self.f[d].0[i] = fa[i];
                                self.m[d].0[i] = 0xFF;
                            } else {
                                self.f[d].0[i] = fb[i];
                                self.m[d].0[i] = mb_buf[i];
                            }
                        }
                        self.s[d] = Summary::from_mask(&self.m[d], len);
                    }
                }
            }
        }
    }
}

#[inline]
fn combine_and_mask(
    masks: &mut [Mask; MAX_REGS],
    dst: usize,
    a: usize,
    b: usize,
    sa: Summary,
    sb: Summary,
) {
    match (sa, sb) {
        (Summary::AllValid, Summary::Mixed) => masks[dst] = masks[b],
        (Summary::Mixed, Summary::AllValid) => masks[dst] = masks[a],
        _ => {
            for i in 0..LANES {
                masks[dst].0[i] = masks[a].0[i] & masks[b].0[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_expr::{Expr, F32Bits};

    fn insn(dst: u8, op: Op<u8>) -> Insn {
        Insn { dst, op }
    }

    /// Load input `input_idx` unscaled.
    fn load(dst: u8, input_idx: u8) -> Insn {
        let (scale, add_offset) = (F32Bits::new(1.0), F32Bits::new(0.0));
        insn(
            dst,
            Op::Band {
                input_idx,
                scale,
                add_offset,
            },
        )
    }

    fn seeded_dirty_frame() -> Frame {
        let mut frame = Frame::new();
        for r in 0..MAX_REGS {
            for i in 0..LANES {
                frame.f[r].0[i] = if i % 2 == 0 { 0.0 } else { f32::NAN };
                frame.m[r].0[i] = 0x55;
            }
            frame.s[r] = Summary::Mixed;
        }
        frame
    }

    #[test]
    fn select_dst_equals_cond_preserves_valid_zero_and_masks() {
        // Specifically exercises Opus/Astra Bug 1: dst == cond, cond=1, then=0.0 (valid), else=invalid!
        let mut frame = seeded_dirty_frame();
        let insns = vec![
            load(0, 0), // cond
            load(1, 1), // then
            load(2, 2), // else
            insn(
                0,
                Op::Select {
                    cond: 0,
                    then_v: 1,
                    else_v: 2,
                },
            ), // dst == cond!
            insn(3, Op::IsValid(0)),
        ];
        let prog = Program::new(insns, 0, 4, 3).unwrap();

        for len in [1usize, 13, 255, 256] {
            let cond_v = vec![1.0f32; len];
            let cond_m = vec![0xFFu8; len];
            let then_v = vec![0.0f32; len]; // valid zero!
            let then_m = vec![0xFFu8; len];
            let else_v = vec![99.0f32; len];
            let else_m = vec![0x00u8; len]; // invalid else!

            let inputs = [
                RowView::ResampledF32 {
                    values: &cond_v,
                    valid: &cond_m,
                },
                RowView::ResampledF32 {
                    values: &then_v,
                    valid: &then_m,
                },
                RowView::ResampledF32 {
                    values: &else_v,
                    valid: &else_m,
                },
            ];
            let out = frame.eval_chunk(&prog, &inputs, 0, len);
            assert_eq!(out, 0);
            assert_eq!(
                frame.s[0],
                Summary::AllValid,
                "len={len}: valid zero must remain AllValid"
            );
            for i in 0..len {
                assert_eq!(frame.f[0].0[i], 0.0);
                assert_eq!(frame.f[3].0[i], 1.0, "IsValid must be 1.0 at lane {i}");
            }
        }
    }

    #[test]
    fn add_and_coalesce_aliasing_do_not_read_stale_masks() {
        // Exercises Astra's adjacent alias bug (dst == AllValid operand, other == Mixed)
        // AND Coalesce(Mixed, NoneValid) with stale m[b] = 0xFF.
        let mut frame = seeded_dirty_frame();
        // Force stale 0x00 mask in r0 while r0 will be loaded as AllValid!
        frame.m[0].0.fill(0x00);
        frame.m[2].0.fill(0xFF); // stale 0xFF in r2 which will be NoneValid!

        let a_v = [10.0f32; 16];
        let a_m = [0xFFu8; 16]; // AllValid
        let b_v = [2.0f32; 16];
        let mut b_m = [0xFFu8; 16];
        b_m[3] = 0x00; // Mixed
        let c_v = [999.0f32; 16];
        let c_m = [0x00u8; 16]; // NoneValid

        let insns = vec![
            load(0, 0),
            load(1, 1),
            load(2, 2),
            insn(0, Op::Add(0, 1)),      // dst == AllValid operand!
            insn(0, Op::Coalesce(0, 2)), // Coalesce(Mixed, NoneValid)!
        ];
        let prog = Program::new(insns, 0, 3, 3).unwrap();
        let inputs = [
            RowView::ResampledF32 {
                values: &a_v,
                valid: &a_m,
            },
            RowView::ResampledF32 {
                values: &b_v,
                valid: &b_m,
            },
            RowView::ResampledF32 {
                values: &c_v,
                valid: &c_m,
            },
        ];
        frame.eval_chunk(&prog, &inputs, 0, 16);
        assert_eq!(frame.s[0], Summary::Mixed);
        for i in 0..16 {
            if i == 3 {
                assert_eq!(
                    frame.m[0].0[i], 0x00,
                    "lane 3 must stay invalid (no resurrection)"
                );
            } else {
                assert_eq!(
                    frame.m[0].0[i], 0xFF,
                    "lane {i} must stay valid (no stale mask)"
                );
                assert_eq!(frame.f[0].0[i], 12.0);
            }
        }
    }

    #[test]
    fn div_short_chunk_stays_all_valid_despite_zero_tail() {
        let mut frame = seeded_dirty_frame();
        let prog = Program::compile(&Expr::div(Expr::band(0), Expr::band(1))).unwrap();
        let a = [10.0f32; 13];
        let b = [2.0f32; 13];
        let m = [0xFFu8; 13];
        let inputs = [
            RowView::ResampledF32 {
                values: &a,
                valid: &m,
            },
            RowView::ResampledF32 {
                values: &b,
                valid: &m,
            },
        ];
        let out = frame.eval_chunk(&prog, &inputs, 0, 13);
        assert_eq!(frame.s[out], Summary::AllValid);
        for i in 0..13 {
            assert_eq!(frame.f[out].0[i], 5.0);
        }
    }

    /// Active-lane values: signed zeros, domain edges and nonfinites.
    const PALETTE: [f32; 10] = [
        -2.0,
        -0.0,
        0.0,
        1.0,
        4.0,
        100.0,
        0.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    mod gpu;

    const LENS: [usize; 7] = [1, 3, 4, 5, 13, 255, 256];
    const STATES: [Summary; 3] = [Summary::AllValid, Summary::NoneValid, Summary::Mixed];
    type Lane = Option<f32>;

    /// Seed register `r`. Tail lanes, and mask storage that `state` does not
    /// authorize reading, hold values chosen by `garbage`.
    fn seed(frame: &mut Frame, r: usize, state: Summary, len: usize, garbage: usize) -> Vec<Lane> {
        let junk = [f32::NAN, 0.0, -1.0, f32::INFINITY];
        let junk_mask = |i: usize| match garbage {
            0 => 0x00,
            1 => 0xFF,
            _ => {
                if (i + r).is_multiple_of(2) {
                    0x00
                } else {
                    0xFF
                }
            }
        };
        for i in 0..LANES {
            frame.f[r].0[i] = if i < len {
                PALETTE[(i * (r + 1) + i / PALETTE.len() + r) % PALETTE.len()]
            } else {
                junk[(i + r + garbage) % junk.len()]
            };
            frame.m[r].0[i] = if i < len && state == Summary::Mixed {
                if (i + r).is_multiple_of(3) {
                    0x00
                } else {
                    0xFF
                }
            } else {
                junk_mask(i)
            };
        }
        frame.s[r] = state;
        (0..len).map(|i| lane(frame, r, i)).collect()
    }

    fn lane(frame: &Frame, r: usize, i: usize) -> Lane {
        let valid = match frame.s[r] {
            Summary::AllValid => true,
            Summary::NoneValid => false,
            Summary::Mixed => frame.m[r].0[i] != 0,
        };
        valid.then(|| frame.f[r].0[i])
    }

    fn assert_lanes(frame: &Frame, r: usize, expected: &[Lane], exact_summary: bool, ctx: &str) {
        for (i, &want) in expected.iter().enumerate() {
            let got = lane(frame, r, i);
            let same = match (got, want) {
                (Some(g), Some(w)) => g.to_bits() == w.to_bits() || g.is_nan() && w.is_nan(),
                (None, None) => true,
                _ => false,
            };
            assert!(same, "{ctx} lane {i}: got {got:?}, want {want:?}");
        }
        if exact_summary {
            let summary = match expected.iter().filter(|v| v.is_some()).count() {
                0 => Summary::NoneValid,
                n if n == expected.len() => Summary::AllValid,
                _ => Summary::Mixed,
            };
            assert_eq!(frame.s[r], summary, "{ctx}: summary must ignore tail lanes");
        }
    }

    /// Run one instruction over seeded registers. This bypasses `Program`, which
    /// rejects operands that no instruction defines.
    fn run(frame: &mut Frame, insn: Insn, inputs: &[RowView<'_>], len: usize) {
        frame.step(insn, inputs, 0, len);
    }

    type BinaryCase = (
        &'static str,
        fn(u8, u8) -> Op<u8>,
        fn(Lane, Lane) -> Lane,
        bool,
    );

    #[test]
    fn tail_lanes_never_affect_binary_ops() {
        fn both(a: Lane, b: Lane, op: fn(f32, f32) -> f32) -> Lane {
            Some(op(a?, b?))
        }
        // (name, instruction, scalar reference, summary is recomputed exactly)
        let cases: [BinaryCase; 7] = [
            ("add", Op::Add, |a, b| both(a, b, |x, y| x + y), false),
            ("sub", Op::Sub, |a, b| both(a, b, |x, y| x - y), false),
            ("mul", Op::Mul, |a, b| both(a, b, |x, y| x * y), false),
            (
                "div",
                Op::Div,
                |a, b| b.filter(|&y| y != 0.0).and_then(|y| Some(a? / y)),
                true,
            ),
            (
                "gt",
                Op::CmpGt,
                |a, b| both(a, b, |x, y| f32::from(u8::from(x > y))),
                false,
            ),
            (
                "lt",
                Op::CmpLt,
                |a, b| both(a, b, |x, y| f32::from(u8::from(x < y))),
                false,
            ),
            ("coalesce", Op::Coalesce, |a, b| a.or(b), false),
        ];
        for (name, op, reference, exact) in cases {
            for len in LENS {
                for (sa, sb) in STATES.iter().flat_map(|&a| STATES.map(|b| (a, b))) {
                    for garbage in 0..3 {
                        for (dst, b) in [(3, 1), (0, 1), (1, 1), (3, 0), (0, 0)] {
                            let mut frame = seeded_dirty_frame();
                            let va = seed(&mut frame, 0, sa, len, garbage);
                            let mut vb = seed(&mut frame, 1, sb, len, garbage);
                            if b == 0 {
                                vb = va.clone();
                            }
                            let expected: Vec<_> =
                                va.iter().zip(&vb).map(|(&x, &y)| reference(x, y)).collect();
                            run(&mut frame, insn(dst, op(0, b)), &[], len);
                            let ctx = format!(
                                "{name} len={len} {sa:?}/{sb:?} dst={dst} b={b} garbage={garbage}"
                            );
                            assert_lanes(&frame, dst as usize, &expected, exact, &ctx);
                        }
                    }
                }
            }
        }
    }

    type UnaryCase = (&'static str, fn(u8) -> Op<u8>, fn(Lane) -> Lane, bool);

    #[test]
    fn tail_lanes_never_affect_unary_ops() {
        fn clamp(v: f32, lo: f32, hi: f32) -> f32 {
            if v < lo {
                lo
            } else if v > hi {
                hi
            } else {
                v
            }
        }
        let cases: [UnaryCase; 6] = [
            ("abs", Op::Abs, |a| a.map(f32::abs), false),
            (
                "sqrt",
                Op::Sqrt,
                |a| a.filter(|&v| v >= 0.0 || v.is_nan()).map(f32::sqrt),
                true,
            ),
            (
                "log10",
                Op::Log10,
                |a| a.filter(|&v| v > 0.0 || v.is_nan()).map(f32::log10),
                true,
            ),
            (
                "clamp",
                |x| Op::Clamp {
                    x,
                    lo: F32Bits::new(-1.0),
                    hi: F32Bits::new(2.0),
                },
                |a| a.map(|v| clamp(v, -1.0, 2.0)),
                false,
            ),
            (
                "clamp-reversed",
                |x| Op::Clamp {
                    x,
                    lo: F32Bits::new(2.0),
                    hi: F32Bits::new(-1.0),
                },
                |a| a.map(|v| clamp(v, 2.0, -1.0)),
                false,
            ),
            (
                "is_valid",
                Op::IsValid,
                |a| Some(f32::from(u8::from(a.is_some()))),
                true,
            ),
        ];
        for (name, op, reference, exact) in cases {
            for len in LENS {
                for sa in STATES {
                    for garbage in 0..3 {
                        for dst in [3, 0] {
                            let mut frame = seeded_dirty_frame();
                            let va = seed(&mut frame, 0, sa, len, garbage);
                            let expected: Vec<_> = va.into_iter().map(reference).collect();
                            run(&mut frame, insn(dst, op(0)), &[], len);
                            let ctx =
                                format!("{name} len={len} {sa:?} dst={dst} garbage={garbage}");
                            assert_lanes(&frame, dst as usize, &expected, exact, &ctx);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tail_lanes_never_affect_select() {
        for len in LENS {
            for states in (0..27).map(|n| [STATES[n % 3], STATES[n / 3 % 3], STATES[n / 9]]) {
                for garbage in 0..3 {
                    for dst in [3, 0, 1, 2] {
                        let mut frame = seeded_dirty_frame();
                        let [c, t, e] =
                            std::array::from_fn(|r| seed(&mut frame, r, states[r], len, garbage));
                        let expected: Vec<_> = (0..len)
                            .map(|i| c[i].and_then(|v| if v != 0.0 { t[i] } else { e[i] }))
                            .collect();
                        run(
                            &mut frame,
                            insn(
                                dst,
                                Op::Select {
                                    cond: 0,
                                    then_v: 1,
                                    else_v: 2,
                                },
                            ),
                            &[],
                            len,
                        );
                        let ctx =
                            format!("select len={len} {states:?} dst={dst} garbage={garbage}");
                        assert_lanes(&frame, dst as usize, &expected, true, &ctx);
                    }
                }
            }
        }
    }

    #[test]
    fn tail_lanes_never_affect_loads_and_splats() {
        for len in LENS {
            let mut frame = seeded_dirty_frame();
            run(&mut frame, insn(0, Op::Const(F32Bits::new(7.0))), &[], len);
            assert_lanes(&frame, 0, &vec![Some(7.0); len], true, "splat");

            for state in STATES {
                // Rows end exactly at `len`, so there is nothing valid to over-read.
                let values: Vec<f32> = (0..len).map(|i| i as f32).collect();
                let valid: Vec<u8> = (0..len)
                    .map(|i| match state {
                        Summary::AllValid => 0xFF,
                        Summary::NoneValid => 0x00,
                        Summary::Mixed => {
                            if i % 3 == 0 {
                                0x00
                            } else {
                                0xFF
                            }
                        }
                    })
                    .collect();
                let expected: Vec<_> = (0..len)
                    .map(|i| (valid[i] != 0).then_some(values[i]))
                    .collect();
                let mut frame = seeded_dirty_frame();
                let inputs = [RowView::ResampledF32 {
                    values: &values,
                    valid: &valid,
                }];
                run(&mut frame, load(0, 0), &inputs, len);
                assert_lanes(
                    &frame,
                    0,
                    &expected,
                    true,
                    &format!("load len={len} {state:?}"),
                );
            }
        }
    }
}
