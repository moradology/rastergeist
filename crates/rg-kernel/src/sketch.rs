//! Sparse, ordered IEEE-754 histogram. The top seven fraction bits select a
//! bucket. One additional half-count allows interpolation even for a point mass
//! at a bucket edge without exceeding the half-bucket relative error bound.

#[derive(Clone, Debug, PartialEq, Eq)]
struct Bucket {
    key: i32,
    counts: [u64; 2], // in ascending numerical order, including for negative keys
}

// All f32s with this exponent are integer multiples of the same power of two.
// Even u64::MAX signed 24-bit significands and their squares fit in i128.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct MomentGroup {
    exponent: u8,
    n: u64,
    sum: i128,
    squares: i128,
}

/// Finite native samples, with a zero bucket for magnitudes below 1e-30.
/// Integer partials make the buckets and the published floating-point
/// moments reproducible across permutations and merge trees.
#[derive(Clone, Debug, PartialEq)]
pub struct DdSketch {
    buckets: Vec<Bucket>,
    groups: Vec<MomentGroup>,
    valid_count: u64,
    invalid_count: u64,
    pub min_val: f64,
    pub max_val: f64,
    mean: f64,
    m2: f64,
}

/// The only route for streaming samples into a [`DdSketch`] from outside this
/// module. It holds the sketch exclusively and materializes the moments when it
/// goes away, so no reader can see a `mean`/`m2` that lags the samples.
pub(crate) struct SketchWriter<'a>(&'a mut DdSketch);

impl<'a> SketchWriter<'a> {
    pub(crate) fn new(sketch: &'a mut DdSketch) -> Self {
        Self(sketch)
    }

    /// Fixed-bin non-camera clients can count infinities. Sketches always exclude them.
    #[inline]
    pub(crate) fn record<const KNOWN_FINITE: bool>(&mut self, v: f32) {
        if KNOWN_FINITE || v.is_finite() {
            self.0.add_finite(v);
        } else {
            self.0.invalid_count += 1;
        }
    }

    #[inline]
    pub(crate) fn add_invalid(&mut self, n: u64) {
        self.0.invalid_count += n;
    }
}

impl Drop for SketchWriter<'_> {
    fn drop(&mut self) {
        self.0.finish_moments();
    }
}

impl Default for DdSketch {
    fn default() -> Self {
        Self {
            buckets: Vec::new(),
            groups: Vec::new(),
            valid_count: 0,
            invalid_count: 0,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
            mean: 0.,
            m2: 0.,
        }
    }
}

impl DdSketch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    pub fn heap_bytes(&self) -> usize {
        self.buckets.capacity() * size_of::<Bucket>()
            + self.groups.capacity() * size_of::<MomentGroup>()
    }

    pub fn valid_count(&self) -> u64 {
        self.valid_count
    }

    pub fn invalid_count(&self) -> u64 {
        self.invalid_count
    }

    pub fn mean(&self) -> f64 {
        self.mean
    }

    /// Sum of squared deviations from the mean.
    pub fn m2(&self) -> f64 {
        self.m2
    }

    pub fn add(&mut self, v: f32) {
        SketchWriter::new(self).record::<false>(v);
    }

    fn add_finite(&mut self, v: f32) {
        let bits = v.to_bits();
        let mag = bits & 0x7fff_ffff;
        let negative = bits >> 31 != 0;
        let mut key = ((mag >> 16) + 1) as i32;
        let mut half = ((mag >> 15) & 1) as usize;
        if mag < 1e-30f32.to_bits() {
            key = 0;
            half = 0;
        } else if negative {
            key = -key;
            half ^= 1;
        }
        let idx = self
            .buckets
            .binary_search_by_key(&key, |b| b.key)
            .unwrap_or_else(|i| {
                self.buckets.insert(
                    i,
                    Bucket {
                        key,
                        counts: [0; 2],
                    },
                );
                i
            });
        self.buckets[idx].counts[half] += 1;

        let exponent = (mag >> 23) as u8;
        let significand = i64::from((mag & 0x7fffff) | (u32::from(exponent != 0) << 23));
        let exponent = exponent.max(1); // subnormals share the smallest normal's unit
        let idx = self
            .groups
            .binary_search_by_key(&exponent, |g| g.exponent)
            .unwrap_or_else(|i| {
                self.groups.insert(
                    i,
                    MomentGroup {
                        exponent,
                        ..Default::default()
                    },
                );
                i
            });
        let group = &mut self.groups[idx];
        group.n += 1;
        group.sum += i128::from(if negative { -significand } else { significand });
        group.squares += i128::from(significand * significand);
        self.valid_count += 1;
        self.include_extrema(f64::from(v), f64::from(v));
    }

    fn include_extrema(&mut self, lo: f64, hi: f64) {
        // total_cmp orders -0 before +0 regardless of arrival order.
        if lo.total_cmp(&self.min_val).is_lt() {
            self.min_val = lo;
        }
        if hi.total_cmp(&self.max_val).is_gt() {
            self.max_val = hi;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.valid_count += other.valid_count;
        self.invalid_count += other.invalid_count;
        self.include_extrema(other.min_val, other.max_val);
        for b in &other.buckets {
            match self.buckets.binary_search_by_key(&b.key, |a| a.key) {
                Ok(i) => {
                    self.buckets[i].counts[0] += b.counts[0];
                    self.buckets[i].counts[1] += b.counts[1];
                }
                Err(i) => self.buckets.insert(i, b.clone()),
            }
        }
        for g in &other.groups {
            match self
                .groups
                .binary_search_by_key(&g.exponent, |a| a.exponent)
            {
                Ok(i) => {
                    let a = &mut self.groups[i];
                    a.n += g.n;
                    a.sum += g.sum;
                    a.squares += g.squares;
                }
                Err(i) => self.groups.insert(i, g.clone()),
            }
        }
        self.finish_moments();
    }

    // Materialize moments once per strip/merge. Centering in integer space avoids
    // subtracting two rounded, nearly equal squared sums for a narrow distribution.
    fn finish_moments(&mut self) {
        let mut n = 0u64;
        let mut mean = 0.;
        let mut m2 = 0.;
        // Signed base-2^32 digits in units of 2^-149. An f32 sum needs at
        // most 277 + 64 magnitude bits. Normalize carries before conversion so
        // cancellation across different exponents also preserves the small terms.
        let mut digits = [0i128; 11];
        for g in &self.groups {
            let shift = usize::from(g.exponent - 1);
            digits[shift / 32] += g.sum << (shift % 32);
            let unit = f64::from_bits(((1023 + shift - 149) as u64) << 52);
            let count = i128::from(g.n);
            let center = (g.sum + g.sum.signum() * (count / 2)) / count;
            let rem = g.sum - center * count;
            let centered_sq = g.squares - center * (g.sum + rem);
            let weight = g.n as f64;
            let group_mean = (center as f64 + rem as f64 / weight) * unit;
            let group_m2 =
                ((centered_sq as f64 - (rem as f64 / weight) * rem as f64) * unit * unit).max(0.0);
            // Chan's parallel Welford merge in canonical exponent order.
            let delta = group_mean - mean;
            let total = n + g.n;
            m2 += group_m2 + delta * delta * (n as f64 * weight / total as f64);
            mean += delta * (weight / total as f64);
            n = total;
        }
        if n != 0 {
            const BASE: i128 = 1 << 32;
            for i in 0..digits.len() - 1 {
                digits[i + 1] += digits[i] / BASE;
                digits[i] %= BASE;
            }
            let sum = digits
                .iter()
                .rev()
                .fold(0., |acc, &d| acc * BASE as f64 + d as f64);
            self.mean = sum * f64::from(f32::from_bits(1)) / n as f64;
        }
        self.m2 = m2;
    }

    pub fn stddev(&self) -> f64 {
        (self.m2 / self.valid_count as f64).sqrt()
    }

    fn intervals(&self) -> impl Iterator<Item = (u64, f64, f64)> + '_ {
        self.buckets.iter().flat_map(move |b| {
            let base = b.key.unsigned_abs().saturating_sub(1) << 16;
            let edge = move |i: u32| {
                // f32::MAX's upper edge is 2^128, representable in f64.
                let bits = base + (i << 15);
                if bits == f32::INFINITY.to_bits() {
                    2f64.powi(128)
                } else {
                    f64::from(f32::from_bits(bits))
                }
            };
            b.counts
                .into_iter()
                .enumerate()
                .filter_map(move |(i, count)| {
                    if count == 0 {
                        return None;
                    }
                    let i = i as u32;
                    let (lo, hi) = match b.key.cmp(&0) {
                        std::cmp::Ordering::Less => (-edge(2 - i), -edge(1 - i)),
                        std::cmp::Ordering::Equal => (0., 0.),
                        std::cmp::Ordering::Greater => (edge(i), edge(i + 1)),
                    };
                    Some((
                        count,
                        lo.clamp(self.min_val, self.max_val),
                        hi.clamp(self.min_val, self.max_val),
                    ))
                })
        })
    }

    /// Estimate rank q*(n-1) inside the occupied bucket containing that rank.
    /// The endpoints return the observed extrema. Empty or invalid queries return None.
    pub fn quantile(&self, q: f64) -> Option<f32> {
        if self.valid_count == 0 || !(0.0..=1.0).contains(&q) {
            return None;
        }
        if q == 0. {
            return Some(self.min_val as f32);
        }
        if q == 1. {
            return Some(self.max_val as f32);
        }
        let rank = q * (self.valid_count - 1) as f64;
        let mut before = 0;
        for (count, lo, hi) in self.intervals() {
            if rank < (before + count) as f64 {
                let fraction = ((rank - before as f64 + 0.5) / count as f64).min(1.);
                let estimate = lo + (hi - lo) * fraction;
                // Interpolate freely wherever both endpoints satisfy the k=7
                // relative bound. Only the widest half-buckets need trimming.
                let alpha = 1. / 257.;
                let lower = hi - hi.abs() * alpha;
                let upper = lo + lo.abs() * alpha;
                return Some(estimate.clamp(lower, upper) as f32);
            }
            before += count;
        }
        Some(self.max_val as f32)
    }

    /// Fold underflow/overflow into the end bins. Cumulative rounding assigns
    /// each count once. As in the fixed-bin ABI, exported u32 bins saturate.
    pub fn rebin(&self, min: f32, max: f32, out: &mut [u32]) {
        out.fill(0);
        if out.is_empty() || !min.is_finite() || !max.is_finite() {
            return;
        }
        let left = f64::from(min);
        let width = (f64::from(max) - left) / out.len() as f64;
        let last = out.len() - 1;
        let index = |v: f64| {
            if width > 0. {
                (((v - left) / width) as usize).min(last)
            } else {
                0
            }
        };
        for (count, lo, hi) in self.intervals() {
            let start = index(lo);
            let end = index(hi);
            let mut assigned = 0;
            for (i, bin) in out[start..=end].iter_mut().enumerate() {
                let idx = start + i;
                let cumulative = if idx == end {
                    count
                } else {
                    let boundary = left + (idx + 1) as f64 * width;
                    (((boundary - lo) / (hi - lo)).clamp(0., 1.) * count as f64).round() as u64
                }
                .min(count);
                *bin = bin.saturating_add((cumulative - assigned).min(u64::from(u32::MAX)) as u32);
                assigned = cumulative;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Frame, Histogram};
    use rg_core::Summary;

    fn sketch(values: &[f32]) -> DdSketch {
        let mut s = DdSketch::new();
        for chunk in values.chunks(rg_core::LANES) {
            let mut frame = Frame::new();
            frame.f[0].0[..chunk.len()].copy_from_slice(chunk);
            frame.s[0] = Summary::AllValid;
            frame.accumulate_sketch(0, chunk.len(), &mut s, None);
        }
        s
    }

    #[test]
    fn signed_ieee_keys_and_exact_extrema() {
        let s = sketch(&[
            f32::MIN,
            -1.,
            -1e-31,
            -0.,
            0.,
            1e-31,
            1e-30,
            1.,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ]);
        assert_eq!(
            s.buckets.iter().map(|b| b.key).collect::<Vec<_>>(),
            [
                -32640,
                -16257,
                0,
                ((1e-30f32.to_bits() >> 16) + 1) as i32,
                16257,
                32640
            ]
        );
        assert_eq!(s.buckets[2].counts, [4, 0]);
        for data in [[-0., 0.], [0., -0.]] {
            let zeros = sketch(&data);
            assert_eq!(zeros.min_val.to_bits(), (-0.0f64).to_bits());
            assert_eq!(zeros.max_val.to_bits(), 0.0f64.to_bits());
        }
        assert_eq!((s.valid_count, s.invalid_count), (9, 2));
        assert_eq!(s.quantile(0.), Some(f32::MIN));
        assert_eq!(s.quantile(1.), Some(f32::MAX));
        for bad in [-0.01, 1.01, f64::NAN] {
            assert_eq!(s.quantile(bad), None);
        }
        assert_eq!(sketch(&[f32::NAN]).quantile(0.5), None);
    }

    #[test]
    fn relative_error_at_every_rank_including_skew_and_bucket_edges() {
        let n = 4096;
        let dem = (0..n)
            .map(|i| (i as f32 * 0.11).sin() * 3600.)
            .collect::<Vec<_>>();
        let ndvi = (0..n).map(|i| (i as f32 - 2048.) / 2048.).collect();
        let thermal = (0..n)
            .map(|i| 273.15 + 30. * (i as f32 * 0.007).cos())
            .collect();
        let spikes = (0..n)
            .map(|i| [1., 1.0078, -1., -1.0078, 0.][i % 5])
            .collect();
        for mut data in [dem, ndvi, thermal, spikes] {
            let s = sketch(&data);
            data.sort_by(f32::total_cmp);
            for (i, truth) in data.iter().enumerate() {
                let q = i as f64 / (data.len() - 1) as f64;
                let actual = s.quantile(q).unwrap();
                if *truth == 0. {
                    assert_eq!(actual, 0.);
                } else {
                    assert!(
                        ((actual - truth) / truth).abs() < 0.004,
                        "{i} {truth} {actual}"
                    );
                }
            }
        }
    }

    #[test]
    fn associative_commutative_moments_and_parallel_stddev() {
        let data: Vec<_> = (0..2049)
            .map(|i| 1_000_000. + (i % 5) as f32 / 16.)
            .collect();
        let a = sketch(&data[..413]);
        let b = sketch(&data[413..1004]);
        let c = sketch(&data[1004..]);
        let merge = |mut x: DdSketch, y: &DdSketch| {
            x.merge(y);
            x
        };
        let ab = merge(a.clone(), &b);
        assert_eq!(ab, merge(b.clone(), &a));
        let abc = merge(ab, &c);
        assert_eq!(abc, merge(a, &merge(c, &b)));
        assert_eq!(abc, sketch(&data));
        let mean = data.iter().map(|&v| f64::from(v)).sum::<f64>() / data.len() as f64;
        let variance = data
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / data.len() as f64;
        assert_eq!(abc.mean.to_bits(), mean.to_bits());
        assert!((abc.stddev() - variance.sqrt()).abs() < 1e-14);

        // Cancellation across exponents, including f32 subnormals.
        let tiny = f32::from_bits(77);
        let values = [f32::MAX, -f32::MAX / 2., tiny, -f32::MAX / 2.];
        let total = sketch(&values);
        assert_eq!(total.mean, f64::from(tiny) / 4.);
        let reversed = sketch(&[values[3], tiny, values[1], f32::MAX]);
        assert_eq!(total.mean.to_bits(), reversed.mean.to_bits());
        assert_eq!(total.m2.to_bits(), reversed.m2.to_bits());
    }

    #[test]
    fn chan_across_exponents_matches_independent_two_pass_variance() {
        let data: Vec<_> = (0..1024)
            .map(|i| {
                let mag = 2f32.powi(i % 63 - 31) * (1. + (i % 5) as f32 / 8.);
                if i % 3 == 0 { -mag } else { mag }
            })
            .collect();
        let mut accumulators = [DdSketch::new(), DdSketch::new(), DdSketch::new()];
        for (i, &value) in data.iter().enumerate() {
            accumulators[i % 3].add(value);
        }
        let [a, b, c] = accumulators;
        let mut left = a.clone();
        left.merge(&b);
        left.merge(&c);
        let mut right = c;
        right.merge(&b);
        right.merge(&a);
        assert_eq!(left, right);
        assert_eq!(left.mean.to_bits(), right.mean.to_bits());
        assert_eq!(left.m2.to_bits(), right.m2.to_bits());
        let mean = data.iter().copied().map(f64::from).sum::<f64>() / data.len() as f64;
        let variance = data
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / data.len() as f64;
        assert!((left.mean / mean - 1.).abs() < 1e-14);
        assert!((left.stddev() / variance.sqrt() - 1.).abs() < 1e-14);
    }

    #[test]
    fn proportional_rebin_conserves_clipped_mass_and_overwrites_output() {
        let mut values = vec![1.0; 64];
        values.extend([0., 2.]);
        let s = sketch(&values);
        let mut bins = [99; 4];
        s.rebin(1., 1.00390625, &mut bins);
        assert_eq!(bins, [17, 16, 16, 17]);
        for (lo, hi) in [(8., 9.), (-1., 9.), (1., 1.), (f32::MIN, f32::MAX)] {
            s.rebin(lo, hi, &mut bins);
            assert_eq!(bins.iter().sum::<u32>(), values.len() as u32);
        }
        s.rebin(0., 1., &mut []);
        sketch(&[]).rebin(-1., 1., &mut bins);
        assert_eq!(bins, [0; 4]);
    }

    #[test]
    fn combined_fixed_bins_and_sketch_share_lane_validity() {
        let mut f = Frame::new();
        f.f[0].0[..7].copy_from_slice(&[-1., f32::NAN, -0., 1., 3., f32::INFINITY, 12.]);
        f.m[0].0[..7].copy_from_slice(&[255, 255, 255, 255, 0, 255, 255]);
        f.s[0] = Summary::Mixed;
        let mut h = Histogram::new(-1., 1., 3);
        let mut s = DdSketch::new();
        f.accumulate_sketch(0, 7, &mut s, Some(&mut h));
        assert_eq!(
            s,
            sketch(&[-1., f32::NAN, -0., 1., f32::NAN, f32::NAN, 12.])
        );
        assert_eq!(h.bins, [1, 1, 2]);
        assert_eq!(
            (h.valid_count, h.invalid_count),
            (s.valid_count, s.invalid_count)
        );
    }
}
