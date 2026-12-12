//! Quantiles of a count-weighted mixture of block distributions.
use crate::CoarseSketch;

#[derive(Clone, Copy, Debug)]
pub struct Affine1 {
    pub scale: f32,
    pub offset: f32,
    pub weight: f32,
    pub bias: f32,
    pub bounds: Option<(f32, f32)>,
}

impl Default for Affine1 {
    fn default() -> Self {
        Self {
            scale: 1.,
            offset: 0.,
            weight: 1.,
            bias: -0.,
            bounds: None,
        }
    }
}

fn clamp_value(x: f32, bounds: Option<(f32, f32)>) -> f32 {
    if let Some((lo, hi)) = bounds {
        if x < lo {
            return lo;
        }
        if x > hi {
            return hi;
        }
    }
    x
}

#[derive(Clone, Copy)]
struct Bin {
    lo: f64,
    hi: f64,
    mass: f64,
    bounds: Option<(f32, f32)>,
}

impl Bin {
    /// Push the interpolated source bucket through the clamp. Clipped tails
    /// are point masses, including the two outcomes of a reversed VM clamp.
    fn count_le(self, x: f64) -> f64 {
        if let Some((low, high)) = self.bounds {
            let (low, high) = (f64::from(low), f64::from(high));
            if low > high {
                if x < high {
                    return 0.;
                }
                if x >= low {
                    return self.mass;
                }
                if self.lo >= low {
                    return self.mass;
                }
                if self.hi < low || self.lo == self.hi {
                    return 0.;
                }
                return self.mass * ((self.hi - low) / (self.hi - self.lo));
            }
            if x < low {
                return 0.;
            }
            if x >= high {
                return self.mass;
            }
        }
        if x >= self.hi {
            self.mass
        } else if x <= self.lo {
            0.
        } else {
            self.mass * ((x - self.lo) / (self.hi - self.lo))
        }
    }
}

pub fn mixture_quantile(parts: &[(&CoarseSketch, Affine1)], q: f64) -> Option<f32> {
    if !(0. ..=1.).contains(&q) {
        return None;
    }
    let mut bins = Vec::new();
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut total = 0u64;
    for &(sketch, affine) in parts {
        total = total.checked_add(sketch.count())?;
        for (l, h, n) in sketch.intervals() {
            let f = |x| ((x + affine.offset) * affine.scale) * affine.weight + affine.bias;
            let (a, b) = (f(l as f32), f(h as f32));
            if !a.is_finite() || !b.is_finite() {
                return None;
            }
            bins.push(Bin {
                lo: f64::from(a.min(b)),
                hi: f64::from(a.max(b)),
                mass: n as f64,
                bounds: affine.bounds,
            });
            let (a, b) = (clamp_value(a, affine.bounds), clamp_value(b, affine.bounds));
            low = low.min(a).min(b);
            high = high.max(a).max(b);
        }
    }
    if total == 0 {
        return None;
    }
    if q == 0. {
        return Some(low);
    }
    if q == 1. {
        return Some(high);
    }
    // Bisect in ordered IEEE space: at most 32 probes even across hundreds
    // of orders of magnitude, including zero and negative values.
    let order = |x: f32| {
        let b = x.to_bits();
        if b >> 31 == 0 { b ^ (1 << 31) } else { !b }
    };
    let float = |k: u32| f32::from_bits(if k >> 31 == 0 { !k } else { k ^ (1 << 31) });
    let (mut left, mut right) = (order(low), order(high));
    let target = q * total as f64;
    while left < right {
        let mid = left + (right - left) / 2;
        let x = f64::from(float(mid));
        let count: f64 = bins.iter().map(|bin| bin.count_le(x)).sum();
        if count >= target {
            right = mid;
        } else {
            left = mid + 1;
        }
    }
    Some(float(left))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_keeps_tail_mass_and_reversed_step() {
        let b = Bin {
            lo: -1.,
            hi: 3.,
            mass: 100.,
            bounds: Some((0., 1.)),
        };
        assert_eq!(b.count_le(-1.), 0.);
        assert_eq!(b.count_le(0.), 25.);
        assert_eq!(b.count_le(1.), 100.);
        let b = Bin {
            bounds: Some((1., 0.)),
            ..b
        };
        assert_eq!(b.count_le(-1.), 0.);
        assert_eq!(b.count_le(0.), 50.);
        assert_eq!(b.count_le(0.75), 50.);
        assert_eq!(b.count_le(1.), 100.);
    }

    #[test]
    fn scene_affines_preserve_population_weight_sign_and_clamp() {
        let mut a = CoarseSketch::new(5).unwrap();
        let mut b = CoarseSketch::new(5).unwrap();
        for i in 0..1000 {
            a.add(i as f32);
        }
        for _ in 0..9000 {
            b.add(2.);
        }
        let identity = Affine1::default();
        let reverse = Affine1 {
            offset: -1000.,
            scale: -2.,
            weight: 0.5,
            bias: 1.,
            bounds: Some((100., 800.)),
        };
        let parts = [(&a, reverse), (&b, identity)];
        let median = mixture_quantile(&parts, 0.5).unwrap();
        assert!((median - 2.).abs() <= 0.032);
        assert_eq!(mixture_quantile(&parts, 1.), Some(800.));
        assert!((mixture_quantile(&parts, 0.95).unwrap() - 500.).abs() < 10.);
        assert_eq!(
            mixture_quantile(
                &[(
                    &a,
                    Affine1 {
                        scale: 0.,
                        bias: 42.,
                        ..identity
                    }
                )],
                0.98
            ),
            Some(42.)
        );
        assert_eq!(mixture_quantile(&[], 0.98), None);
        assert_eq!(mixture_quantile(&parts, f64::NAN), None);
    }
}
