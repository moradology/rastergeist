//! Abstract values describe *valid* lanes only. The closed interval contains
//! every ordered result (including infinities); NaN lives outside that interval.
//! Invalid lanes may contain stale register bits. Mixed means "either possible",
//! not a proof that both occur, so correlations between operands may be lost.
use super::{GpuDtype, GpuInputSig, fact_bits};
use crate::{MAX_REGS, Op, Program};
use ValidityFact::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub lo: f32,
    pub hi: f32,
}

impl Interval {
    pub const ALL: Self = Self {
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
    };
    pub const EMPTY: Self = Self {
        lo: f32::INFINITY,
        hi: f32::NEG_INFINITY,
    };
    pub fn contains(self, x: f32) -> bool {
        self.lo <= x && x <= self.hi
    }
    fn point(x: f32) -> Self {
        Self { lo: x, hi: x }
    }
    fn empty(self) -> bool {
        self.lo > self.hi
    }
    fn hull(self, b: Self) -> Self {
        Self {
            lo: self.lo.min(b.lo),
            hi: self.hi.max(b.hi),
        }
    }
    fn intersect(self, lo: f32, hi: f32) -> Self {
        let r = Self {
            lo: self.lo.max(lo),
            hi: self.hi.min(hi),
        };
        if r.empty() { Self::EMPTY } else { r }
    }

    fn widen(mut self, ulps: usize) -> Self {
        for _ in 0..ulps {
            self.lo = self.lo.next_down();
            self.hi = self.hi.next_up();
        }
        self
    }

    // Corners of the finite part plus the IEEE exceptional points. For +,-,*,
    // and / on each nonzero denominator half, extrema occur at these corners
    // (round-to-nearest is monotone). Interior zero matters for 0 * infinity.
    fn samples(self) -> impl Iterator<Item = f32> {
        [
            self.lo,
            self.hi,
            self.lo.max(-f32::MAX),
            self.hi.min(f32::MAX),
            0.,
        ]
        .into_iter()
        .filter(move |&x| self.contains(x))
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ValidityFact {
    AllValid,
    NoneValid,
    Mixed,
}

impl ValidityFact {
    fn and(self, b: Self) -> Self {
        match (self, b) {
            (NoneValid, _) | (_, NoneValid) => NoneValid,
            (AllValid, AllValid) => AllValid,
            _ => Mixed,
        }
    }
    fn or(self, b: Self) -> Self {
        match (self, b) {
            (AllValid, _) | (_, AllValid) => AllValid,
            (NoneValid, NoneValid) => NoneValid,
            _ => Mixed,
        }
    }
    fn join(self, b: Self) -> Self {
        if self == b { self } else { Mixed }
    }
}

/// Range of raw, pre-calibration samples. For a NaN-only band use EMPTY and
/// may_nan=true. Missing band statistics default to the fully unknown domain.
#[derive(Debug, Clone, Copy)]
pub struct BandInterval {
    pub interval: Interval,
    pub may_nan: bool,
    pub validity: ValidityFact,
}

impl BandInterval {
    /// Bound valid lanes after source decoding and resampling, before calibration.
    /// The signature alone cannot prove coverage of the requested window.
    pub fn from_sig(sig: GpuInputSig) -> Self {
        let (lo, hi) = match sig.dtype {
            GpuDtype::U8 => (0., u8::MAX as f32),
            GpuDtype::I8 => (i8::MIN as f32, i8::MAX as f32),
            GpuDtype::U16 => (0., u16::MAX as f32),
            GpuDtype::I16 => (i16::MIN as f32, i16::MAX as f32),
            GpuDtype::U32 => (0., u32::MAX as f32),
            GpuDtype::I32 => (i32::MIN as f32, i32::MAX as f32),
            GpuDtype::F32 | GpuDtype::F64 => (f32::NEG_INFINITY, f32::INFINITY),
        };
        let mut interval = Interval { lo, hi };
        let float = matches!(sig.dtype, GpuDtype::F32 | GpuDtype::F64);
        let mut may_nan = float && !(sig.has_nodata && sig.nodata_nan);
        if !sig.nearest {
            // Four rounded products and two separately accumulated sums precede
            // the normalization. Allow slack on both sides of integer extrema.
            interval = interval.widen(16);
            may_nan |= interval.contains(f32::NEG_INFINITY) && interval.contains(f32::INFINITY);
        }
        Self {
            interval,
            may_nan,
            validity: Mixed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Facts {
    pub interval: Interval,
    pub may_nan: bool,
    pub validity: ValidityFact,
    /// All valid values are finite (vacuously true if no lane is valid).
    pub finite: bool,
}

impl Facts {
    fn new(interval: Interval, may_nan: bool, validity: ValidityFact) -> Self {
        let (interval, may_nan) = if validity == NoneValid {
            (Interval::EMPTY, false)
        } else {
            (interval, may_nan)
        };
        let finite =
            !may_nan && (interval.empty() || interval.lo.is_finite() && interval.hi.is_finite());
        Self {
            interval,
            may_nan,
            validity,
            finite,
        }
    }
    fn constant(x: f32) -> Self {
        Self::new(
            if x.is_nan() {
                Interval::EMPTY
            } else {
                Interval::point(x)
            },
            x.is_nan(),
            AllValid,
        )
    }
    fn with_validity(self, validity: ValidityFact) -> Self {
        Self::new(self.interval, self.may_nan, validity)
    }

    fn join(self, b: Self) -> Self {
        Self::new(
            self.interval.hull(b.interval),
            self.may_nan || b.may_nan,
            self.validity.join(b.validity),
        )
    }

    fn arithmetic(self, b: Self, op: fn(f32, f32) -> f32) -> Self {
        let mut interval = Interval::EMPTY;
        let mut nan = self.may_nan || b.may_nan;
        for x in self.interval.samples() {
            for y in b.interval.samples() {
                let v = op(x, y);
                if v.is_nan() {
                    nan = true
                } else {
                    interval = interval.hull(Interval::point(v))
                }
            }
        }
        Self::new(interval, nan, self.validity.and(b.validity))
    }

    /// Refine a domain check on a valid operand. NaNs pass all three VM
    /// arithmetic domain tests, including the nonzero check in Div.
    fn domain(self, accepted: bool, rejected: bool) -> ValidityFact {
        self.validity.and(if !accepted && !self.may_nan {
            NoneValid
        } else if rejected {
            Mixed
        } else {
            AllValid
        })
    }
}

fn divide(a: Facts, b: Facts) -> Facts {
    let tiny = f32::from_bits(1);
    let neg = b.interval.intersect(f32::NEG_INFINITY, -tiny);
    let pos = b.interval.intersect(tiny, f32::INFINITY);
    let valid = a
        .validity
        .and(b.domain(!neg.empty() || !pos.empty(), b.interval.contains(0.)));
    let half = |interval| a.arithmetic(Facts::new(interval, b.may_nan, b.validity), |x, y| x / y);
    half(neg).join(half(pos)).with_validity(valid)
}

fn domain_unary(a: Facts, log: bool) -> Facts {
    let min = if log { f32::from_bits(1) } else { 0. };
    let r = a.interval.intersect(min, f32::INFINITY);
    let valid = a.domain(!r.empty(), !a.interval.empty() && a.interval.lo < min);
    let bounds = if r.empty() {
        r
    } else if !log {
        Interval {
            lo: r.lo.sqrt(),
            hi: r.hi.sqrt(),
        }
    } else {
        // Native libm, wasm libm and GLSL log2(x) * log10(2) can land on
        // different floats, even when the input domain is a single point.
        Interval {
            lo: r.lo.log10(),
            hi: r.hi.log10(),
        }
        .widen(4)
    };
    Facts::new(bounds, a.may_nan, valid)
}

fn compare(a: Facts, b: Facts) -> Facts {
    let possible_true = a.interval.hi > b.interval.lo;
    let always_true = !a.may_nan && !b.may_nan && a.interval.lo > b.interval.hi;
    Facts::new(
        Interval {
            lo: f32::from(always_true),
            hi: f32::from(possible_true),
        },
        false,
        a.validity.and(b.validity),
    )
}

fn transfer(op: Op<Facts>, bands: &[BandInterval]) -> Facts {
    match op {
        Op::Band {
            input_idx,
            scale,
            add_offset,
        } => {
            let band = bands
                .get(usize::from(input_idx))
                .copied()
                .unwrap_or(BandInterval {
                    interval: Interval::ALL,
                    may_nan: true,
                    validity: Mixed,
                });
            let r = band.interval;
            let a = if r.lo.is_nan()
                || r.hi.is_nan()
                || r.empty() && (r != Interval::EMPTY || !band.may_nan)
            {
                Facts::new(Interval::ALL, true, band.validity)
            } else {
                Facts::new(r, band.may_nan, band.validity)
            };
            if scale.get() == 1. && add_offset.get() == 0. {
                a
            } else {
                a.arithmetic(Facts::constant(add_offset.get()), |x, y| x + y)
                    .arithmetic(Facts::constant(scale.get()), |x, y| x * y)
            }
        }
        Op::Const(x) => Facts::constant(x.get()),
        Op::Add(a, b) => a.arithmetic(b, |x, y| x + y),
        Op::Sub(a, b) => a.arithmetic(b, |x, y| x - y),
        Op::Mul(a, b) => a.arithmetic(b, |x, y| x * y),
        Op::Div(a, b) => divide(a, b),
        Op::Sqrt(a) => domain_unary(a, false),
        Op::Log10(a) => domain_unary(a, true),
        Op::Abs(a) => {
            let r = a.interval;
            let bounds = if r.empty() {
                r
            } else {
                Interval {
                    lo: if r.contains(0.) {
                        0.
                    } else {
                        r.lo.abs().min(r.hi.abs())
                    },
                    hi: r.lo.abs().max(r.hi.abs()),
                }
            };
            Facts::new(bounds, a.may_nan, a.validity)
        }
        Op::Clamp { x, lo, hi } => {
            // Monotone increasing for ordered bounds, decreasing step for
            // reversed bounds. A NaN bound disables only its own comparison.
            let f = |v| {
                if v < lo.get() {
                    lo.get()
                } else if v > hi.get() {
                    hi.get()
                } else {
                    v
                }
            };
            let r = x.interval;
            let bounds = if r.empty() {
                r
            } else {
                Interval::point(f(r.lo)).hull(Interval::point(f(r.hi)))
            };
            Facts::new(bounds, x.may_nan, x.validity)
        }
        Op::CmpGt(a, b) => compare(a, b),
        Op::CmpLt(a, b) => compare(b, a),
        Op::IsValid(a) => Facts::new(
            Interval {
                lo: f32::from(a.validity == AllValid),
                hi: f32::from(a.validity != NoneValid),
            },
            false,
            AllValid,
        ),
        Op::Coalesce(a, b) => match a.validity {
            AllValid => a,
            NoneValid => b,
            Mixed => a.join(b).with_validity(a.validity.or(b.validity)),
        },
        Op::Select {
            cond,
            then_v,
            else_v,
        } => {
            let r = cond.interval;
            let chosen = if !r.contains(0.) {
                then_v
            } else if r.lo == 0. && r.hi == 0. && !cond.may_nan {
                else_v
            } else {
                then_v.join(else_v)
            };
            chosen.with_validity(cond.validity.and(chosen.validity))
        }
    }
}

/// Per-definition facts for GLSL lowering. Value-dependent proofs belong to
/// this analysis of these bindings, not to the structural shader cache key.
#[derive(Debug, Clone, Copy)]
pub struct InstructionFacts {
    pub result: Facts,
    pub identity_band: bool,
    pub imm_nan: bool,
    /// Every valid denominator of this division passes the VM nonzero check.
    pub den_nonzero: bool,
    /// This multiply feeds an add/subtract and needs a rounding barrier.
    pub round_barrier: bool,
}

impl InstructionFacts {
    pub fn bits(&self) -> u8 {
        let r = self.result.interval;
        let may_inf = r.contains(f32::NEG_INFINITY) || r.contains(f32::INFINITY);
        let flag = |set, bit| if set { bit } else { 0 };
        flag(self.identity_band, fact_bits::IDENTITY_BAND)
            | flag(self.result.may_nan, fact_bits::MAY_NAN)
            | flag(may_inf, fact_bits::MAY_INF)
            | flag(self.den_nonzero, fact_bits::DEN_NONZERO)
            | flag(self.round_barrier, fact_bits::ROUND_BARRIER)
            | flag(self.imm_nan, fact_bits::IMM_NAN)
    }
}

#[derive(Debug)]
pub struct Analysis {
    /// Definition order, independent of register reuse.
    pub instructions: Vec<InstructionFacts>,
    pub outputs: Vec<Facts>,
}

pub fn analyze(program: &Program, bands: &[BandInterval]) -> Analysis {
    let mut definitions = [0usize; MAX_REGS];
    let mut instructions: Vec<InstructionFacts> = Vec::with_capacity(program.insns().len());
    for (pc, i) in program.insns().iter().enumerate() {
        let op =
            i.op.map(|r| instructions[definitions[usize::from(r)]].result);
        if let Op::Add(a, b) | Op::Sub(a, b) = i.op {
            for r in [a, b] {
                let producer = definitions[usize::from(r)];
                let op = program.insns()[producer].op;
                if matches!(op, Op::Mul(..))
                    || matches!(op, Op::Band { .. }) && !instructions[producer].identity_band
                {
                    instructions[producer].round_barrier = true;
                }
            }
        }
        instructions.push(InstructionFacts {
            result: transfer(op, bands),
            identity_band: matches!(op, Op::Band { scale, add_offset, .. }
                if scale.get() == 1. && add_offset.get() == 0.),
            imm_nan: match op {
                Op::Const(x) => x.get().is_nan(),
                Op::Clamp { lo, hi, .. } => lo.get().is_nan() || hi.get().is_nan(),
                Op::Band {
                    scale, add_offset, ..
                } => scale.get().is_nan() || add_offset.get().is_nan(),
                _ => false,
            },
            den_nonzero: matches!(op, Op::Div(_, den) if !den.interval.contains(0.)),
            round_barrier: false,
        });
        definitions[usize::from(i.dst)] = pc;
    }
    let outputs = program
        .outputs()
        .iter()
        .map(|&r| instructions[definitions[usize::from(r)]].result)
        .collect();
    Analysis {
        instructions,
        outputs,
    }
}
