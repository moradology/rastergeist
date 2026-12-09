//! Build the fused R32UI plan from the program's pre-recognized linear form.
use super::{Band, Formula, R32uiPlan};
use rg_expr::{LinearBand, Program};

impl From<LinearBand> for Band {
    fn from(b: LinearBand) -> Self {
        Self {
            input: b.input,
            scale: b.scale.get(),
            offset: b.offset.get(),
        }
    }
}

impl R32uiPlan {
    pub fn compile(program: &Program) -> Option<Self> {
        let form = program.linear_form()?;
        Some(Self {
            left: form.left.into(),
            right: form.right.map(Band::from),
            formula: Formula {
                weights: form.weights.map(|w| w.get()),
                bias: form.bias.get(),
                numerator_scale: form.numerator_scale.map(|k| k.get()),
                bounds: form.bounds.map(|(lo, hi)| (lo.get(), hi.get())),
            },
        })
    }
}
