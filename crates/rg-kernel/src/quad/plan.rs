//! Follow physical register definitions at their use sites. A register can be
//! overwritten between two consumers, or even by its own consumer.
use super::{Band, Formula, R32uiPlan};
use rg_expr::{Insn, Program};

#[derive(Clone, Copy)]
struct Definition<'a> {
    op: &'a Insn,
    before: &'a [Insn],
}

impl<'a> Definition<'a> {
    #[inline(never)]
    fn find(code: &'a [Insn], reg: u8) -> Option<Self> {
        use Insn::*;
        let pos = code.iter().rposition(|&insn| match insn {
            LoadBand { dst, .. }
            | Splat { dst, .. }
            | Add { dst, .. }
            | Sub { dst, .. }
            | Mul { dst, .. }
            | Div { dst, .. }
            | Abs { dst, .. }
            | Sqrt { dst, .. }
            | Log10 { dst, .. }
            | Clamp { dst, .. }
            | CmpGt { dst, .. }
            | CmpLt { dst, .. }
            | Select { dst, .. }
            | Coalesce { dst, .. }
            | IsValid { dst, .. } => dst == reg,
        })?;
        Some(Self {
            op: &code[pos],
            before: &code[..pos],
        })
    }

    // Instructions before this definition are the only possible operand writers.
    fn input(self, reg: u8) -> Option<Self> {
        Self::find(self.before, reg)
    }

    fn constant_operand(self, a: u8, b: u8) -> Option<(Self, f32)> {
        let (a, b) = (self.input(a)?, self.input(b)?);
        match (*a.op, *b.op) {
            (Insn::Splat { val, .. }, _) => Some((b, val)),
            (_, Insn::Splat { val, .. }) => Some((a, val)),
            _ => None,
        }
    }

    fn weighted(self) -> Option<(Self, f32)> {
        if let Insn::Mul { a, b, .. } = *self.op {
            self.constant_operand(a, b)
        } else {
            Some((self, 1.))
        }
    }

    fn band(self) -> Option<Band> {
        let Insn::LoadBand {
            input_idx,
            scale,
            add_offset,
            ..
        } = *self.op
        else {
            return None;
        };
        Some(Band {
            input: input_idx,
            scale,
            offset: add_offset,
        })
    }
}

impl R32uiPlan {
    pub fn compile(program: &Program) -> Option<Self> {
        let mut root = Definition::find(&program.insns, program.output_reg)?;
        let mut bounds = None;
        if let Insn::Clamp { a, lo, hi, .. } = *root.op {
            bounds = Some((lo, hi));
            root = root.input(a)?;
        }

        // A ratio has a (possibly scaled) difference numerator and a linear
        // denominator over the same two band definitions. This includes EVI.
        let mut numerator = None;
        if let Insn::Div { a, b, .. } = *root.op {
            let (diff, scale) = root.input(a)?.weighted()?;
            let Insn::Sub { a: l, b: r, .. } = *diff.op else {
                return None;
            };
            numerator = Some((
                diff.input(l)?.before.len(),
                diff.input(r)?.before.len(),
                scale,
            ));
            root = root.input(b)?;
        }

        // Adding -0 is the IEEE identity for both signs of zero.
        let (sum, bias) = match *root.op {
            Insn::Add { a, b, .. } => root.constant_operand(a, b).unwrap_or((root, -0.)),
            _ => (root, -0.),
        };
        let (left, right, weights) = if let Insn::Add { a, b, .. } = *sum.op {
            let (mut left, mut lw) = sum.input(a)?.weighted()?;
            let (mut right, mut rw) = sum.input(b)?.weighted()?;
            if let Some((l, r, _)) = numerator {
                if (l, r) == (right.before.len(), left.before.len()) {
                    std::mem::swap(&mut left, &mut right);
                    std::mem::swap(&mut lw, &mut rw);
                } else if (l, r) != (left.before.len(), right.before.len()) {
                    return None;
                }
            }
            (left.band()?, Some(right.band()?), [lw, rw])
        } else {
            if numerator.is_some() {
                return None;
            }
            let (band, weight) = sum.weighted()?;
            (band.band()?, None, [weight, 1.])
        };
        Some(Self {
            left,
            right,
            formula: Formula {
                weights,
                bias,
                numerator_scale: numerator.map(|(_, _, k)| k),
                bounds,
            },
        })
    }
}
