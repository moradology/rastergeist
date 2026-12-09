use crate::load::load_band_chunk;
use crate::{RowView, quad};
use rg_core::{F32Reg, LANES, Mask, Summary};
use rg_expr::{Insn, MAX_REGS, Program};

/// Reusable L1-resident VM register frame (~20 KiB total).
pub struct Frame {
    pub f: [F32Reg; MAX_REGS],
    pub m: [Mask; MAX_REGS],
    pub s: [Summary; MAX_REGS],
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

    /// Execute `program` for `len` pixels starting at column `x0` in `inputs`.
    /// Returns the output register index.
    pub fn eval_chunk(&mut self, program: &Program, inputs: &[RowView<'_>], x0: usize, len: usize) -> usize {
        debug_assert!(len <= LANES);
        for &insn in &program.insns {
            match insn {
                Insn::LoadBand {
                    dst,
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
                        scale,
                        add_offset,
                        &mut self.f[d].0,
                        &mut self.m[d].0,
                    );
                    self.s[d] = summary;
                }
                Insn::Splat { dst, val } => {
                    let d = dst as usize;
                    self.f[d].0[..len].fill(val);
                    self.s[d] = Summary::AllValid;
                }
                Insn::Add { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = self.f[a].0[i] + self.f[b].0[i];
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::Sub { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = self.f[a].0[i] - self.f[b].0[i];
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::Mul { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = self.f[a].0[i] * self.f[b].0[i];
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::Div { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    quad::frame_div(self, d, a, b, len);
                }
                Insn::Abs { dst, a } => {
                    let (d, a) = (dst as usize, a as usize);
                    self.s[d] = self.s[a];
                    if self.s[d] == Summary::NoneValid {
                        continue;
                    }
                    if d != a && self.s[d] == Summary::Mixed {
                        self.m[d] = self.m[a];
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = self.f[a].0[i].abs();
                    }
                }
                Insn::Sqrt { dst, a } => {
                    let (d, a) = (dst as usize, a as usize);
                    let sa = self.s[a];
                    if sa == Summary::NoneValid {
                        self.s[d] = Summary::NoneValid;
                        continue;
                    }
                    let mut any_neg = false;
                    for i in 0..len {
                        let v = self.f[a].0[i];
                        if v < 0.0 {
                            self.f[d].0[i] = 0.0;
                            self.m[d].0[i] = 0x00;
                            any_neg = true;
                        } else {
                            self.f[d].0[i] = v.sqrt();
                            self.m[d].0[i] = if sa == Summary::AllValid { 0xFF } else { self.m[a].0[i] };
                        }
                    }
                    self.s[d] = if any_neg || sa == Summary::Mixed {
                        Summary::from_mask(&self.m[d], len)
                    } else {
                        Summary::AllValid
                    };
                }
                Insn::Log10 { dst, a } => {
                    let (d, a) = (dst as usize, a as usize);
                    let sa = self.s[a];
                    if sa == Summary::NoneValid {
                        self.s[d] = Summary::NoneValid;
                        continue;
                    }
                    let mut any_nonpos = false;
                    for i in 0..len {
                        let v = self.f[a].0[i];
                        if v <= 0.0 {
                            self.f[d].0[i] = 0.0;
                            self.m[d].0[i] = 0x00;
                            any_nonpos = true;
                        } else {
                            self.f[d].0[i] = v.log10();
                            self.m[d].0[i] = if sa == Summary::AllValid { 0xFF } else { self.m[a].0[i] };
                        }
                    }
                    self.s[d] = if any_nonpos || sa == Summary::Mixed {
                        Summary::from_mask(&self.m[d], len)
                    } else {
                        Summary::AllValid
                    };
                }
                Insn::Clamp { dst, a, lo, hi } => {
                    let (d, a) = (dst as usize, a as usize);
                    self.s[d] = self.s[a];
                    if self.s[d] == Summary::NoneValid {
                        continue;
                    }
                    if d != a && self.s[d] == Summary::Mixed {
                        self.m[d] = self.m[a];
                    }
                    quad::frame_clamp(self, d, a, lo, hi);
                }
                Insn::CmpGt { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = if self.f[a].0[i] > self.f[b].0[i] { 1.0 } else { 0.0 };
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::CmpLt { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = if self.f[a].0[i] < self.f[b].0[i] { 1.0 } else { 0.0 };
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::Select {
                    dst,
                    cond,
                    then_v,
                    else_v,
                } => {
                    let (d, c, t, e) = (dst as usize, cond as usize, then_v as usize, else_v as usize);
                    let (sc, st, se) = (self.s[c], self.s[t], self.s[e]);
                    if sc == Summary::NoneValid {
                        self.s[d] = Summary::NoneValid;
                        continue;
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
                        self.s[d] = Summary::AllValid;
                    } else {
                        let mc_buf = if sc == Summary::Mixed { self.m[c].0 } else { [0xFF; LANES] };
                        let mt_buf = match st {
                            Summary::AllValid => [0xFF; LANES],
                            Summary::NoneValid => [0x00; LANES],
                            Summary::Mixed => self.m[t].0,
                        };
                        let me_buf = match se {
                            Summary::AllValid => [0xFF; LANES],
                            Summary::NoneValid => [0x00; LANES],
                            Summary::Mixed => self.m[e].0,
                        };
                        for i in 0..LANES {
                            let chosen_m = (sel[i] & mt_buf[i]) | (!sel[i] & me_buf[i]);
                            self.m[d].0[i] = mc_buf[i] & chosen_m;
                        }
                        self.s[d] = Summary::from_mask(&self.m[d], len);
                    }
                }
                Insn::IsValid { dst, a } => {
                    let (d, a) = (dst as usize, a as usize);
                    match self.s[a] {
                        Summary::AllValid => self.f[d].0[..len].fill(1.0),
                        Summary::NoneValid => self.f[d].0[..len].fill(0.0),
                        Summary::Mixed => {
                            for i in 0..len {
                                self.f[d].0[i] = if self.m[a].0[i] != 0 { 1.0 } else { 0.0 };
                            }
                        }
                    }
                    self.s[d] = Summary::AllValid;
                }
                Insn::Coalesce { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    match (sa, sb) {
                        (Summary::AllValid, _) => {
                            if d != a {
                                self.f[d] = self.f[a];
                            }
                            self.s[d] = Summary::AllValid;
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
                            let mb_buf = if sb == Summary::AllValid { [0xFF; LANES] } else { self.m[b].0 };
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
        program.output_reg as usize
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
    use rg_expr::Expr;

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
        let prog = Program {
            insns: vec![
                Insn::LoadBand { dst: 0, input_idx: 0, scale: 1.0, add_offset: 0.0 }, // cond
                Insn::LoadBand { dst: 1, input_idx: 1, scale: 1.0, add_offset: 0.0 }, // then
                Insn::LoadBand { dst: 2, input_idx: 2, scale: 1.0, add_offset: 0.0 }, // else
                Insn::Select { dst: 0, cond: 0, then_v: 1, else_v: 2 },               // dst == cond!
                Insn::IsValid { dst: 3, a: 0 },
            ],
            output_reg: 0,
            num_regs: 4,
            num_inputs: 3,
        };

        for len in [1usize, 13, 255, 256] {
            let cond_v = vec![1.0f32; len];
            let cond_m = vec![0xFFu8; len];
            let then_v = vec![0.0f32; len]; // valid zero!
            let then_m = vec![0xFFu8; len];
            let else_v = vec![99.0f32; len];
            let else_m = vec![0x00u8; len]; // invalid else!

            let inputs = [
                RowView::ResampledF32 { values: &cond_v, valid: &cond_m },
                RowView::ResampledF32 { values: &then_v, valid: &then_m },
                RowView::ResampledF32 { values: &else_v, valid: &else_m },
            ];
            let out = frame.eval_chunk(&prog, &inputs, 0, len);
            assert_eq!(out, 0);
            assert_eq!(frame.s[0], Summary::AllValid, "len={len}: valid zero must remain AllValid");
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

        let prog = Program {
            insns: vec![
                Insn::LoadBand { dst: 0, input_idx: 0, scale: 1.0, add_offset: 0.0 },
                Insn::LoadBand { dst: 1, input_idx: 1, scale: 1.0, add_offset: 0.0 },
                Insn::LoadBand { dst: 2, input_idx: 2, scale: 1.0, add_offset: 0.0 },
                Insn::Add { dst: 0, a: 0, b: 1 },      // dst == AllValid operand!
                Insn::Coalesce { dst: 0, a: 0, b: 2 }, // Coalesce(Mixed, NoneValid)!
            ],
            output_reg: 0,
            num_regs: 3,
            num_inputs: 3,
        };
        let inputs = [
            RowView::ResampledF32 { values: &a_v, valid: &a_m },
            RowView::ResampledF32 { values: &b_v, valid: &b_m },
            RowView::ResampledF32 { values: &c_v, valid: &c_m },
        ];
        frame.eval_chunk(&prog, &inputs, 0, 16);
        assert_eq!(frame.s[0], Summary::Mixed);
        for i in 0..16 {
            if i == 3 {
                assert_eq!(frame.m[0].0[i], 0x00, "lane 3 must stay invalid (no resurrection)");
            } else {
                assert_eq!(frame.m[0].0[i], 0xFF, "lane {i} must stay valid (no stale mask)");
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
            RowView::ResampledF32 { values: &a, valid: &m },
            RowView::ResampledF32 { values: &b, valid: &m },
        ];
        let out = frame.eval_chunk(&prog, &inputs, 0, 13);
        assert_eq!(frame.s[out], Summary::AllValid);
        for i in 0..13 {
            assert_eq!(frame.f[out].0[i], 5.0);
        }
    }
}
