//! Follow physical register definitions at their use sites. A register can be
//! overwritten between two consumers, or even by its own consumer.
use super::{Band, Formula, R32uiPlan};
use rg_expr::{Insn, Op, Program};

#[derive(Clone, Copy)]
struct Definition<'a> {
    op: &'a Op<u8>,
    before: &'a [Insn],
}

impl<'a> Definition<'a> {
    #[inline(never)]
    fn find(code: &'a [Insn], reg: u8) -> Option<Self> {
        let pos = code.iter().rposition(|insn| insn.dst == reg)?;
        Some(Self {
            op: &code[pos].op,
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
            (Op::Const(val), _) => Some((b, val.get())),
            (_, Op::Const(val)) => Some((a, val.get())),
            _ => None,
        }
    }

    fn weighted(self) -> Option<(Self, f32)> {
        if let Op::Mul(a, b) = *self.op {
            self.constant_operand(a, b)
        } else {
            Some((self, 1.))
        }
    }

    fn band(self) -> Option<Band> {
        let Op::Band {
            input_idx,
            scale,
            add_offset,
        } = *self.op
        else {
            return None;
        };
        Some(Band {
            input: input_idx,
            scale: scale.get(),
            offset: add_offset.get(),
        })
    }
}

impl R32uiPlan {
    pub fn compile(program: &Program) -> Option<Self> {
        let mut root = Definition::find(program.insns(), program.output_reg())?;
        let mut bounds = None;
        if let Op::Clamp { x, lo, hi } = *root.op {
            bounds = Some((lo.get(), hi.get()));
            root = root.input(x)?;
        }

        // A ratio has a (possibly scaled) difference numerator and a linear
        // denominator over the same two band definitions. This includes EVI.
        let mut numerator = None;
        if let Op::Div(a, b) = *root.op {
            let (diff, scale) = root.input(a)?.weighted()?;
            let Op::Sub(l, r) = *diff.op else {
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
            Op::Add(a, b) => root.constant_operand(a, b).unwrap_or((root, -0.)),
            _ => (root, -0.),
        };
        let (left, right, weights) = if let Op::Add(a, b) = *sum.op {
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
