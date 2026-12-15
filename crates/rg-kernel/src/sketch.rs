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

/// Immutable cache form. The largest finite f32 bucket key is 32640.
/// A tile with even one oversized half-count keeps its original wide buckets.
pub struct PackedSketch {
    sketch: DdSketch,
    narrow: Box<[(i16, [u16; 2])]>,
}

impl PackedSketch {
    pub fn new(mut sketch: DdSketch) -> Self {
        let mut narrow = Vec::with_capacity(sketch.buckets.len());
        for bucket in &sketch.buckets {
            let [left, right] = bucket.counts;
            if left.max(right) > u64::from(u16::MAX) {
                return Self {
                    sketch,
                    narrow: Box::default(),
                };
            }
            narrow.push((bucket.key as i16, [left as u16, right as u16]));
        }
        sketch.buckets = Vec::new();
        Self {
            sketch,
            narrow: narrow.into_boxed_slice(),
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.sketch.heap_bytes() + size_of_val(self.narrow.as_ref())
    }

    pub fn merge_into(&self, dst: &mut DdSketch) {
        if self.narrow.is_empty() {
            dst.merge(&self.sketch);
        } else {
            dst.merge_buckets(self.narrow.iter().map(|&(key, counts)| Bucket {
                key: i32::from(key),
                counts: counts.map(u64::from),
            }));
            dst.merge_moments(&self.sketch);
        }
    }
}

/// The only route for streaming samples into a [`DdSketch`] from outside this
/// module. It holds the sketch exclusively and materializes the moments when it
/// goes away, so no reader can see a `mean`/`m2` that lags the samples.
pub(crate) struct SketchWriter<'a> {
    sketch: &'a mut DdSketch,
    pages: [Option<Box<Page>>; 512],
    groups: [LocalGroup; 256],
}

// Bias signed keys into u16 order. Allocate only the 128-key pages visited
// by this strip, so opposite signs and distant exponents never evict each other.
type Page = [[u16; 2]; 128];

#[derive(Clone, Copy, Default)]
struct LocalBucket {
    key: i16,
    counts: [u16; 2],
}

// At most 65535 24-bit significands, so even their squared sum fits u64.
#[derive(Clone, Copy, Default)]
struct LocalGroup {
    n: u16,
    sum: i64,
    squares: u64,
}

#[inline]
fn sample_parts(v: f32) -> (i16, usize, u8, i64) {
    let bits = v.to_bits();
    let mag = bits & 0x7fff_ffff;
    let negative = bits >> 31 != 0;
    // Largest finite key is 0x7f80.
    let mut key = ((mag >> 16) + 1) as i16;
    let mut half = ((mag >> 15) & 1) as usize;
    if mag < 1e-30f32.to_bits() {
        key = 0;
        half = 0;
    } else if negative {
        key = -key;
        half ^= 1;
    }
    let exponent = (mag >> 23) as u8;
    let significand = i64::from((mag & 0x7fffff) | (u32::from(exponent != 0) << 23));
    let exponent = exponent.max(1); // subnormals share the smallest normal's unit
    (
        key,
        half,
        exponent,
        if negative { -significand } else { significand },
    )
}

impl<'a> SketchWriter<'a> {
    pub(crate) fn new(sketch: &'a mut DdSketch) -> Self {
        Self {
            sketch,
            pages: [const { None }; 512],
            groups: [LocalGroup::default(); 256],
        }
    }

    /// Fixed-bin non-camera clients can count infinities. Sketches always exclude them.
    #[inline]
    pub(crate) fn record<const KNOWN_FINITE: bool>(&mut self, v: f32) {
        if !KNOWN_FINITE && !v.is_finite() {
            self.add_invalid(1);
            return;
        }
        let (key, half, exponent, significand) = sample_parts(v);
        let index = usize::from(key as u16 ^ 0x8000);
        let page = self.pages[index >> 7].get_or_insert_with(|| Box::new([[0; 2]; 128]));
        let counts = &mut page[index & 127];
        if counts[half] == u16::MAX {
            self.sketch.add_bucket(LocalBucket {
                key,
                counts: std::mem::take(counts),
            });
        }
        counts[half] += 1;

        let group = &mut self.groups[usize::from(exponent)];
        if group.n == u16::MAX {
            self.sketch.add_group(exponent, std::mem::take(group));
        }
        group.n += 1;
        group.sum += significand;
        group.squares += (significand * significand) as u64;
        self.sketch.valid_count += 1;
        self.sketch.include_extrema(f64::from(v), f64::from(v));
    }

    #[inline]
    pub(crate) fn add_invalid(&mut self, n: u64) {
        self.sketch.invalid_count += n;
    }
}

impl Drop for SketchWriter<'_> {
    fn drop(&mut self) {
        // A fresh strip can publish in key order without searches or inserts.
        // Existing data (including counter spills) needs a sorted merge.
        let mut buckets = Vec::new();
        for (i, page) in self.pages.iter().enumerate() {
            let Some(page) = page else { continue };
            for (j, &counts) in page.iter().enumerate() {
                if counts != [0; 2] {
                    buckets.push(Bucket {
                        key: (i * 128 + j) as i32 - 0x8000,
                        counts: counts.map(u64::from),
                    });
                }
            }
        }
        if self.sketch.buckets.is_empty() {
            self.sketch.buckets = buckets;
        } else {
            self.sketch.merge_buckets(buckets.into_iter());
        }
        for (exponent, &group) in self.groups.iter().enumerate() {
            if group.n != 0 {
                self.sketch.add_group(exponent as u8, group);
            }
        }
        self.sketch.finish_moments();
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

    /// Conservative allocation bound for incremental inserts. Each sample
    /// contributes at most one signed bucket and one exponent group.
    #[cfg(feature = "zonal-stats")]
    pub fn max_heap_bytes(samples: usize) -> usize {
        let capacity = |limit| samples.clamp(4, limit).next_power_of_two();
        capacity(65536) * size_of::<Bucket>() + capacity(256) * size_of::<MomentGroup>()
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
        if !v.is_finite() {
            self.invalid_count += 1;
            return;
        }
        let (key, half, exponent, significand) = sample_parts(v);
        let mut counts = [0; 2];
        counts[half] = 1;
        self.add_bucket(LocalBucket { key, counts });
        self.add_group(
            exponent,
            LocalGroup {
                n: 1,
                sum: significand,
                squares: (significand * significand) as u64,
            },
        );
        self.valid_count += 1;
        self.include_extrema(f64::from(v), f64::from(v));
        self.finish_moments();
    }

    fn add_bucket(&mut self, bucket: LocalBucket) {
        let key = i32::from(bucket.key);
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
        self.buckets[idx].counts[0] += u64::from(bucket.counts[0]);
        self.buckets[idx].counts[1] += u64::from(bucket.counts[1]);
    }

    fn add_group(&mut self, exponent: u8, local: LocalGroup) {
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
        group.n += u64::from(local.n);
        group.sum += i128::from(local.sum);
        group.squares += i128::from(local.squares);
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
        self.merge_buckets(other.buckets.iter().cloned());
        self.merge_moments(other);
    }

    fn merge_buckets(&mut self, incoming: impl ExactSizeIterator<Item = Bucket>) {
        // Strip and tile reductions are already sorted. Merge long runs in
        // one pass instead of repeatedly shifting the destination suffix.
        if incoming.len() >= 32 && incoming.len() * 12 >= self.buckets.len() {
            let mut merged = Vec::with_capacity(self.buckets.len() + incoming.len());
            let mut old = self.buckets.iter().peekable();
            for mut b in incoming {
                while old.peek().is_some_and(|a| a.key < b.key) {
                    merged.push(old.next().unwrap().clone());
                }
                if old.peek().is_some_and(|a| a.key == b.key) {
                    let a = old.next().unwrap();
                    b.counts[0] += a.counts[0];
                    b.counts[1] += a.counts[1];
                }
                merged.push(b);
            }
            merged.extend(old.cloned());
            self.buckets = merged;
        } else {
            for b in incoming {
                match self.buckets.binary_search_by_key(&b.key, |a| a.key) {
                    Ok(i) => {
                        self.buckets[i].counts[0] += b.counts[0];
                        self.buckets[i].counts[1] += b.counts[1];
                    }
                    Err(i) => self.buckets.insert(i, b),
                }
            }
        }
    }

    fn merge_moments(&mut self, other: &Self) {
        self.valid_count += other.valid_count;
        self.invalid_count += other.invalid_count;
        self.include_extrema(other.min_val, other.max_val);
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
    fn packed_and_wide_counts_merge_exactly() {
        let mut values = vec![f32::MIN, f32::MAX, -0., 0., f32::NAN];
        values.extend((-512..512).map(|i| i as f32 / 512.));
        let mut source = sketch(&values);
        for wide in [false, true] {
            if wide {
                source.buckets[0].counts[0] = 65536;
            }
            let packed = PackedSketch::new(source.clone());
            assert_eq!(packed.narrow.is_empty(), wide);
            let mut dest = sketch(&values[32..]);
            let mut expected = dest.clone();
            expected.merge(&source);
            packed.merge_into(&mut dest);
            assert_eq!(dest, expected);
        }
    }

    #[test]
    fn local_spills_match_single_sample_updates() {
        let mut direct = DdSketch::new();
        let mut streamed = DdSketch::new();
        {
            let mut writer = SketchWriter::new(&mut streamed);
            // Overflow both a half-bucket and a group at maximum significand,
            // then exercise separate pages eight exponents apart.
            for v in std::iter::repeat_n(f32::MAX, 65537).chain(
                [
                    1.,
                    256.,
                    -1.,
                    -256.,
                    f32::MIN,
                    -0.,
                    0.,
                    f32::from_bits(1),
                    f32::NAN,
                ]
                .into_iter()
                .cycle()
                .take(4096),
            ) {
                direct.add(v);
                writer.record::<false>(v);
            }
        }
        assert_eq!(streamed, direct);
    }

    #[test]
    fn paged_strips_match_scalar_across_signed_exponent_boundaries() {
        let mut direct = DdSketch::new();
        let mut streamed = DdSketch::new();
        // Exercise both fresh publication and merging into populated pages.
        for sign in [0, 1 << 31, 0] {
            let mut writer = SketchWriter::new(&mut streamed);
            for exponent in 0..=255 {
                for fraction in [0, 0x8000, 0x7e_ffff, 0x7f_0000, 0x7f_ffff] {
                    let v = f32::from_bits(sign | (exponent << 23) | fraction);
                    direct.add(v);
                    writer.record::<false>(v);
                }
            }
            drop(writer);
            assert_eq!(streamed, direct);
            assert_eq!(streamed.mean().to_bits(), direct.mean().to_bits());
            assert_eq!(streamed.m2().to_bits(), direct.m2().to_bits());
            for p in 0..=7 {
                assert_eq!(
                    streamed.to_coarse(p).unwrap().encode(),
                    direct.to_coarse(p).unwrap().encode()
                );
            }
        }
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
        s.rebin(1., 1. + 1. / 256., &mut bins);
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

/// Variable-precision histogram for per-block summaries. Keys are signed
/// order-preserving IEEE bits shifted down to exponent plus p fraction bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoarseSketch {
    p: u8,
    zero: u64,
    buckets: Vec<(i32, u64)>,
    total: u64,
}

impl CoarseSketch {
    pub fn new(p: u8) -> Option<Self> {
        (p <= 7).then(|| Self {
            p,
            zero: 0,
            buckets: Vec::new(),
            total: 0,
        })
    }

    pub fn count(&self) -> u64 {
        self.total
    }
    pub fn precision(&self) -> u8 {
        self.p
    }

    fn insert(&mut self, key: i32, count: u64) {
        match self.buckets.binary_search_by_key(&key, |&(k, _)| k) {
            Ok(i) => self.buckets[i].1 += count,
            Err(i) => self.buckets.insert(i, (key, count)),
        }
    }

    pub fn add(&mut self, value: f32) {
        if !value.is_finite() || self.total == u64::MAX {
            return;
        }
        self.total += 1;
        if value.abs() < 1e-30 {
            self.zero += 1;
        } else {
            let bits = value.to_bits() as i32;
            self.insert((bits ^ ((bits >> 31) & i32::MAX)) >> (23 - self.p), 1);
        }
    }

    pub fn merge(&mut self, other: &Self) -> Option<()> {
        if self.p != other.p {
            return None;
        }
        self.total = self.total.checked_add(other.total)?;
        self.zero += other.zero;
        for &(key, count) in &other.buckets {
            self.insert(key, count);
        }
        Some(())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        put_varint(self.zero, &mut bytes);
        put_varint(self.buckets.len() as u64, &mut bytes);
        let mut prior = 0;
        for (i, &(key, _)) in self.buckets.iter().enumerate() {
            let x = if i == 0 {
                ((key << 1) ^ (key >> 31)) as u32
            } else {
                (key - prior) as u32
            };
            put_varint(u64::from(x), &mut bytes);
            prior = key;
        }
        for &(_, count) in &self.buckets {
            put_varint(count, &mut bytes);
        }
        bytes
    }

    pub fn decode(p: u8, bytes: &[u8]) -> Option<Self> {
        let wire = rg_core::coarse::CoarseWire::parse(p, bytes)?;
        Some(Self {
            p,
            zero: wire.zero,
            total: wire.total,
            buckets: wire.buckets().collect(),
        })
    }

    fn edges(&self, key: i32) -> (f64, f64) {
        let mag = if key < 0 { !key } else { key } as u32;
        let lo = f64::from(f32::from_bits(mag << (23 - self.p)));
        let hi = f64::from(f32::from_bits(
            ((mag + 1) << (23 - self.p)).min(f32::MAX.to_bits()),
        ));
        let (lo, hi) = if key < 0 { (-hi, -lo) } else { (lo, hi) };
        // Trim the interpolation support so even a point mass at either edge
        // satisfies the half-bucket relative bound (1/(2^(p+1)+1)).
        let alpha = 1. / f64::from((2u16 << self.p) + 1);
        let a = lo.max(hi - hi.abs() * alpha);
        let b = hi.min(lo + lo.abs() * alpha);
        (a.min(b), a.max(b))
    }

    pub(crate) fn intervals(&self) -> impl Iterator<Item = (f64, f64, u64)> + '_ {
        let zero = self.buckets.partition_point(|&(k, _)| k < 0);
        let bucket = |&(key, n): &(i32, u64)| {
            let (lo, hi) = self.edges(key);
            (lo, hi, n)
        };
        self.buckets[..zero]
            .iter()
            .map(bucket)
            .chain((self.zero != 0).then_some((0., 0., self.zero)))
            .chain(self.buckets[zero..].iter().map(bucket))
    }

    /// Fraction of the interpolated population at or below v.
    pub fn cdf(&self, v: f64) -> f64 {
        if self.total == 0 || v.is_nan() {
            return f64::NAN;
        }
        let mut mass = 0.;
        for (lo, hi, n) in self.intervals() {
            if v < lo {
                break;
            }
            if v < hi {
                mass += n as f64 * ((v - lo) / (hi - lo));
                break;
            }
            mass += n as f64;
        }
        mass / self.total as f64
    }

    pub fn quantile(&self, q: f64) -> Option<f32> {
        if self.total == 0 || !(0. ..=1.).contains(&q) {
            return None;
        }
        let mut target = q * self.total as f64;
        let mut end = None;
        for (lo, hi, n) in self.intervals() {
            end = Some(hi as f32);
            if target <= n as f64 {
                return Some((lo + (hi - lo) * (target / n as f64)) as f32);
            }
            target -= n as f64;
        }
        end
    }
}

fn put_varint(mut n: u64, out: &mut Vec<u8>) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

impl DdSketch {
    pub fn to_coarse(&self, p: u8) -> Option<CoarseSketch> {
        let mut coarse = CoarseSketch::new(p)?;
        coarse.total = self.valid_count;
        for b in &self.buckets {
            let count = b.counts[0] + b.counts[1];
            if b.key == 0 {
                coarse.zero = count;
            } else {
                let mag = ((b.key.unsigned_abs() - 1) >> (7 - p)) as i32;
                coarse.insert(if b.key < 0 { !mag } else { mag }, count);
            }
        }
        Some(coarse)
    }
}

#[cfg(test)]
mod coarse_tests {
    use super::*;

    #[test]
    fn direct_and_downsampled_sketches_have_identical_wire_bytes() {
        let data = [
            -f32::MAX,
            -1096.,
            -2.,
            -1.,
            -0.,
            0.,
            0.,
            f32::from_bits(1),
            1.,
            1.03125,
            2.,
            932.75,
            f32::MAX,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut fine = DdSketch::new();
        for &x in &data {
            fine.add(x);
        }
        for p in 0..=7 {
            let mut parts = [CoarseSketch::new(p).unwrap(), CoarseSketch::new(p).unwrap()];
            for (i, &x) in data.iter().enumerate() {
                parts[i % 2].add(x);
            }
            let [mut direct, other] = parts;
            direct.merge(&other).unwrap();
            let c = fine.to_coarse(p).unwrap();
            assert_eq!(c, direct);
            assert_eq!(CoarseSketch::decode(p, &c.encode()), Some(c.clone()));
            assert_eq!(c.count(), 13);
            assert_eq!(c.cdf(f64::NEG_INFINITY), 0.);
            assert_eq!(c.cdf(f64::INFINITY), 1.);
            let mut prev = f32::NEG_INFINITY;
            for rank in 0..=100 {
                let x = c.quantile(f64::from(rank) / 100.).unwrap();
                assert!(prev <= x);
                prev = x;
            }
        }
    }

    #[test]
    fn corrupt_varints_counts_keys_and_truncations_are_rejected() {
        let mut full = CoarseSketch::new(5).unwrap();
        full.add(-123.);
        full.add(0.);
        full.add(7.);
        let bytes = full.encode();
        for len in 0..bytes.len() {
            assert!(CoarseSketch::decode(5, &bytes[..len]).is_none());
        }
        for b in [
            vec![0xff; 14],
            vec![0, 2, 0, 0, 1, 2],
            vec![0, 1, 0, 0],
            vec![0, 0, 0],
            vec![0, 1, 0x80, 0, 2],
            vec![
                0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02, 0,
            ],
        ] {
            assert!(CoarseSketch::decode(5, &b).is_none(), "{b:?}");
        }
        let mut maximal = vec![];
        put_varint(u64::MAX, &mut maximal);
        maximal.push(0);
        let mut c = CoarseSketch::decode(5, &maximal).unwrap();
        let old = c.clone();
        assert!(c.merge(&full).is_none());
        assert_eq!(old, c);
        assert!(CoarseSketch::decode(23, &bytes).is_none());
        assert!(CoarseSketch::new(5).unwrap().quantile(0.5).is_none());
    }
}
