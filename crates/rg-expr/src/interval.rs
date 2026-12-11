//! Sound abstract execution of the VM over raw (pre-calibration) input intervals.
pub use crate::gpu::ValidityFact as Validity3;
use crate::gpu::{BandInterval, Facts, Interval, analysis::transfer};
use crate::{LinearBand, LinearForm, MAX_REGS, Op, Program};
use Validity3::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbsVal {
    pub validity: Validity3,
    pub lo: f32,
    pub hi: f32,
    pub nan: bool,
}

impl AbsVal {
    pub const INVALID: Self = Self {
        validity: NoneValid,
        lo: f32::INFINITY,
        hi: f32::NEG_INFINITY,
        nan: false,
    };
    pub const UNKNOWN: Self = Self {
        validity: Mixed,
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
        nan: true,
    };

    pub fn join(self, rhs: Self) -> Self {
        Self {
            validity: if self.validity == rhs.validity {
                self.validity
            } else {
                Mixed
            },
            lo: self.lo.min(rhs.lo),
            hi: self.hi.max(rhs.hi),
            nan: self.nan || rhs.nan,
        }
    }

    /// Enclose four positive-weight taps after f32 accumulation and division.
    /// A valid owner contributes weight >= 1/4; the absolute guard covers
    /// subnormal products/sums after normalization. The footprint can have gaps.
    pub fn bilinear(mut self) -> Self {
        if self.validity == NoneValid {
            return Self::INVALID;
        }
        self.validity = Mixed;
        if self.lo > self.hi {
            return self;
        }
        if !self.lo.is_finite() || !self.hi.is_finite() {
            return Self::UNKNOWN;
        }
        let guard = f64::from(self.lo.abs().max(self.hi.abs())) * 16. * 2f64.powi(-24)
            + 32. * f64::from(f32::from_bits(1));
        self.lo = ((f64::from(self.lo) - guard) as f32).next_down();
        self.hi = ((f64::from(self.hi) + guard) as f32).next_up();
        self
    }

    pub fn is_all_valid_finite(self) -> bool {
        self.validity == AllValid
            && !self.nan
            && self.lo.is_finite()
            && self.hi.is_finite()
            && self.lo <= self.hi
    }

    fn band(self) -> BandInterval {
        BandInterval {
            interval: Interval {
                lo: self.lo,
                hi: self.hi,
            },
            validity: self.validity,
            may_nan: self.nan,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prune {
    Fetch,
    Nodata,
    Const(f32),
}

pub fn decide(a: AbsVal) -> Prune {
    if a.validity == NoneValid {
        Prune::Nodata
    } else if a.validity == AllValid
        && !a.nan
        && a.lo.is_finite()
        && a.lo != 0.
        && a.lo.to_bits() == a.hi.to_bits()
    {
        Prune::Const(a.lo)
    } else {
        Prune::Fetch
    }
}

impl Program {
    pub fn eval_interval(&self, inputs: &[AbsVal]) -> AbsVal {
        self.interval_impl(inputs, false)
    }

    pub fn eval_interval_refined(&self, inputs: &[AbsVal]) -> AbsVal {
        self.interval_impl(inputs, true)
    }

    fn interval_impl(&self, inputs: &[AbsVal], refined: bool) -> AbsVal {
        // Fill is scalar. A proof about one RGB channel is insufficient.
        if self.outputs().len() != 1 {
            return AbsVal::UNKNOWN;
        }
        let band_at = |idx: u8| inputs.get(usize::from(idx)).map(|a| a.band());
        let mut regs = [Facts {
            interval: Interval::EMPTY,
            may_nan: false,
            validity: NoneValid,
            finite: true,
        }; MAX_REGS];
        let mut ratios = self.ratios.iter().peekable();
        for (pc, insn) in self.insns().iter().enumerate() {
            let mut result = transfer(insn.op.map(|r| regs[usize::from(r)]), band_at);
            if refined && ratios.peek().is_some_and(|(pos, _)| *pos == pc) {
                let (_, form) = ratios.next().unwrap();
                if let Some((lo, hi)) = ratio_bounds(form, band_at, result) {
                    result.interval.lo = result.interval.lo.max(lo);
                    result.interval.hi = result.interval.hi.min(hi);
                }
            }
            regs[usize::from(insn.dst)] = result;
        }
        let out = regs[usize::from(self.output_reg())];
        AbsVal {
            lo: out.interval.lo,
            hi: out.interval.hi,
            validity: out.validity,
            nan: out.may_nan,
        }
    }
}

// For N/D, the exact extrema on a box with sign-definite D occur at
// vertices (along either axis the derivative has constant sign). Calibrated
// f32 band intervals already include both load roundings. Bound the remaining
// operations in absolute terms, including error amplification near poles and
// cancellation in weighted sums. Retain ordinary interval facts for exceptional
// domains, uncertain denominator sign, or possible intermediate overflow.
fn ratio_bounds(
    form: &LinearForm,
    band_at: impl Copy + Fn(u8) -> Option<BandInterval>,
    baseline: Facts,
) -> Option<(f32, f32)> {
    if !baseline.finite || baseline.validity == NoneValid {
        return None;
    }
    let band = |b: LinearBand| {
        let a = transfer(
            Op::Band {
                input_idx: b.input,
                scale: b.scale,
                add_offset: b.offset,
            },
            band_at,
        );
        (a.finite && a.interval.lo <= a.interval.hi)
            .then_some([f64::from(a.interval.lo), f64::from(a.interval.hi)])
    };
    let l = band(form.left)?;
    let r = band(form.right?)?;
    let k = f64::from(form.numerator_scale?.get());
    let [w, v] = form.weights.map(|x| f64::from(x.get()));
    let bias = f64::from(form.bias.get());
    let ml = l[0].abs().max(l[1].abs());
    let mr = r[0].abs().max(r[1].abs());
    let nm = k.abs() * (ml + mr);
    let dm = ml * w.abs() + mr * v.abs() + bias.abs();
    let limit = f64::from(f32::MAX) / 2.;
    if !(nm <= limit && dm <= limit && ml + mr <= limit) {
        return None;
    }

    let gamma = 7. * 2f64.powi(-24) / (1. - 7. * 2f64.powi(-24));
    let tiny = f64::from(f32::from_bits(1));
    let num_err = gamma * nm + 8. * tiny * (1. + k.abs());
    let den_err = gamma * dm + 8. * tiny;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut den_lo = f64::INFINITY;
    let mut den_hi = f64::NEG_INFINITY;
    for x in l {
        for y in r {
            let den = (w * x + v * y) + bias;
            let z = k * (x - y) / den;
            den_lo = den_lo.min(den);
            den_hi = den_hi.max(den);
            lo = lo.min(z);
            hi = hi.max(z);
        }
    }
    let distance = den_lo.max(-den_hi) - den_err;
    if distance <= 0. {
        return None;
    }
    let max_z = hi.abs().max(lo.abs());
    // (N+eN)/(D+eD) - N/D = (eN - (N/D)eD)/(D+eD).
    let fraction_err = (num_err + max_z * den_err) / distance;
    let margin = fraction_err + gamma * (max_z + fraction_err) + tiny;
    Some((
        ((lo - margin) as f32).next_down(),
        ((hi + margin) as f32).next_up(),
    ))
}
