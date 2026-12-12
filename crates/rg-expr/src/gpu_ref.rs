//! Scalar executable specification of the GPU register machine. Inputs are
//! decoded raw f32 samples and their nodata bits, before band calibration.
//! Validity and NaN taint travel independently (including through selects).
//! Only display packing filters nonfinite values. An invalid lane has no value
//! contract; a valid identity load or value select preserves the original bits.
use crate::gpu::GpuProgram;
use crate::{MAX_REGS, Op};

const MAG: u32 = 0x7fff_ffff;
const INF: u32 = 0x7f80_0000;

#[derive(Clone, Copy, Debug)]
pub struct Lane {
    value: f32,
    pub valid: bool,
    nan: bool,
}

impl Lane {
    pub fn new(value: f32, valid: bool) -> Self {
        Self {
            value,
            valid,
            nan: value.to_bits() & MAG > INF,
        }
    }

    pub fn value(self) -> f32 {
        self.value
    }

    pub fn nan_taint(self) -> bool {
        self.nan
    }

    pub fn displayable(self) -> bool {
        self.valid && !self.nan && self.value.to_bits() & MAG < INF
    }

    fn zero(self) -> bool {
        !self.nan && self.value.to_bits() & MAG == 0
    }
    fn inf(self) -> bool {
        !self.nan && self.value.to_bits() & MAG == INF
    }

    fn arithmetic(self, b: Self, value: f32, generated_nan: bool) -> Self {
        Self {
            value,
            valid: self.valid && b.valid,
            nan: self.nan || b.nan || generated_nan,
        }
    }

    fn add(self, b: Self) -> Self {
        self.arithmetic(
            b,
            self.value + b.value,
            self.inf() && b.inf() && self.value.to_bits() != b.value.to_bits(),
        )
    }

    fn mul(self, b: Self) -> Self {
        self.arithmetic(
            b,
            self.value * b.value,
            (self.inf() && b.zero()) || (b.inf() && self.zero()),
        )
    }
}

/// Evaluate one pixel and return channels in header order.
pub fn eval_lane<'a>(p: &'a GpuProgram, inputs: &[Lane]) -> impl Iterator<Item = Lane> + 'a {
    assert!(inputs.len() >= p.num_inputs());
    let mut regs = [Lane::new(0., false); MAX_REGS];
    for insn in p.instructions() {
        // Snapshot every operand (including its flags) before overwriting dst.
        let op = insn.op.map(|r| regs[usize::from(r)]);
        regs[usize::from(insn.dst)] = match op {
            Op::Band {
                input_idx,
                scale,
                add_offset,
            } => {
                let raw = inputs[usize::from(input_idx)];
                if scale.get() == 1. && add_offset.get() == 0. {
                    raw
                } else {
                    raw.add(Lane::new(add_offset.get(), true))
                        .mul(Lane::new(scale.get(), true))
                }
            }
            Op::Const(x) => Lane::new(x.get(), true),
            Op::Add(a, b) => a.add(b),
            Op::Sub(a, b) => a.arithmetic(
                b,
                a.value - b.value,
                a.inf() && b.inf() && a.value.to_bits() == b.value.to_bits(),
            ),
            Op::Mul(a, b) => a.mul(b),
            Op::Div(a, b) => {
                if b.zero() {
                    Lane::new(0., false)
                } else {
                    a.arithmetic(b, a.value / b.value, a.inf() && b.inf())
                }
            }
            Op::Abs(a) => Lane {
                value: f32::from_bits(a.value.to_bits() & MAG),
                ..a
            },
            Op::Sqrt(a) if a.nan || a.value >= 0. => Lane {
                value: a.value.sqrt(),
                ..a
            },
            Op::Log10(a) if a.nan || a.value > 0. => Lane {
                value: a.value.log10(),
                ..a
            },
            Op::Sqrt(_) | Op::Log10(_) => Lane::new(0., false),
            Op::Clamp { x, lo, hi } => {
                let (lo, hi) = (Lane::new(lo.get(), true), Lane::new(hi.get(), true));
                let value = if !x.nan && !lo.nan && x.value < lo.value {
                    lo.value
                } else if !x.nan && !hi.nan && x.value > hi.value {
                    hi.value
                } else {
                    x.value
                };
                Lane { value, ..x }
            }
            Op::CmpGt(a, b) | Op::CmpLt(a, b) => {
                let yes = !a.nan
                    && !b.nan
                    && if matches!(op, Op::CmpGt(..)) {
                        a.value > b.value
                    } else {
                        a.value < b.value
                    };
                Lane::new(f32::from(yes), a.valid && b.valid)
            }
            Op::Select {
                cond,
                then_v,
                else_v,
            } => {
                let chosen = if cond.zero() { else_v } else { then_v };
                Lane {
                    valid: cond.valid && chosen.valid,
                    ..chosen
                }
            }
            Op::Coalesce(a, b) => {
                if a.valid {
                    a
                } else {
                    b
                }
            }
            Op::IsValid(a) => Lane::new(f32::from(a.valid), true),
        }
    }
    p.outputs().map(move |r| regs[usize::from(r)])
}
