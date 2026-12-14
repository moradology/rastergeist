//! Exact finite-float reductions. Sentinels lie outside the finite ordered-key range.
pub use crate::quad::masked::load_masked_row;
use rg_core::{CompositeKind, F32Reg, Mask, SceneIndex, Summary, r32ui};

#[inline]
pub fn ord_f32(value: f32) -> u32 {
    let bits = value.to_bits();
    bits ^ (((bits as i32 >> 31) as u32) | 0x8000_0000)
}

#[inline]
pub fn unord_f32(key: u32) -> f32 {
    f32::from_bits(if key >> 31 == 0 {
        !key
    } else {
        key ^ 0x8000_0000
    })
}

#[inline]
pub fn fold_min(state: &mut u32, value: f32) {
    *state = (*state).min(ord_f32(value));
}
#[inline]
pub fn fold_max(state: &mut u32, value: f32) {
    *state = (*state).max(ord_f32(value));
}
#[inline]
pub fn fold_count(count: &mut u16) {
    *count += 1;
}
#[inline]
pub fn fold_mean_ordered(sum: &mut f64, count: &mut u16, value: f32) {
    *sum += f64::from(value);
    *count += 1;
}
#[inline]
fn best_rank(key: f32, scene: SceneIndex, maximize: bool) -> u64 {
    let key = ord_f32(key);
    (u64::from(if maximize { key } else { !key }) << 16) | u64::from(scene.0)
}

#[inline]
pub fn fold_best(
    best: &mut u64,
    word: &mut u32,
    value: f32,
    key: f32,
    t: SceneIndex,
    maximize: bool,
) {
    let rank = best_rank(key, t, maximize);
    if rank > *best {
        *best = rank;
        *word = r32ui::encode(value);
    }
}

pub fn finalize_min(key: u32) -> u32 {
    r32ui::encode(unord_f32(key))
}
pub fn finalize_max(key: u32) -> u32 {
    r32ui::encode(unord_f32(key))
}
pub fn finalize_count(count: u16) -> u32 {
    if count == 0 {
        r32ui::NODATA
    } else {
        r32ui::encode(f32::from(count))
    }
}
pub fn finalize_mean(sum: f64, count: u16) -> u32 {
    if count == 0 {
        r32ui::NODATA
    } else {
        r32ui::encode((sum / f64::from(count)) as f32)
    }
}
pub fn finalize_best(word: u32) -> u32 {
    word
}

/// Up to this size the slots are scene-major, so a comparator operates on two
/// contiguous planes. Larger stacks are pixel-major for in-place selection.
const NETWORK_LIMIT: usize = 32;
/// L1-resident lane chunk for the branchless SoA Batcher sorting network.
const NETWORK_CHUNK: usize = 256;

pub struct OrderStack {
    slots: Vec<u32>,
    counts: Vec<u16>,
    scenes: usize,
    quantile: Option<f32>,
}

fn finalize_median(a: f32, b: f32, odd: bool) -> f32 {
    if odd {
        a
    } else {
        ((f64::from(a) + f64::from(b)) / 2.0) as f32
    }
}

fn finalize_percentile(a: f32, b: f32, fraction: f64) -> f32 {
    let a = f64::from(a);
    (a + fraction * (f64::from(b) - a)) as f32
}

fn statistic(count: u16, q: Option<f32>, pair: impl FnOnce(usize, usize) -> (f32, f32)) -> u32 {
    if count == 0 {
        return r32ui::NODATA;
    }
    let n = usize::from(count);
    r32ui::encode(if let Some(q) = q {
        let h = (n - 1) as f64 * f64::from(q);
        let (a, b) = pair(h.floor() as usize, h.ceil() as usize);
        finalize_percentile(a, b, h - h.floor())
    } else {
        let (a, b) = pair((n - 1) / 2, n / 2);
        finalize_median(a, b, n % 2 == 1)
    })
}

fn select_word(slots: &mut [u32], count: u16, q: Option<f32>) -> u32 {
    statistic(count, q, |lo, hi| {
        let (left, pivot, _) = slots.select_nth_unstable(hi);
        let b = *pivot;
        let a = if lo == hi {
            b
        } else {
            *left.iter().max().unwrap()
        };
        (unord_f32(a), unord_f32(b))
    })
}

// Batcher odd-even mergesort. Missing trailing wires contain u32::MAX, so
// ascending comparators involving an absent wire are identities.
fn odd_even_merge(start: usize, n: usize, stride: usize, compare: &mut impl FnMut(usize, usize)) {
    let step = stride * 2;
    if step < n {
        odd_even_merge(start, n, step, compare);
        odd_even_merge(start + stride, n, step, compare);
        for i in (start + stride..start + n - stride).step_by(step) {
            compare(i, i + stride);
        }
    } else {
        compare(start, start + stride);
    }
}

impl OrderStack {
    fn stack_write(&mut self, pixel: usize, scene: SceneIndex, value: f32) {
        let t = usize::from(scene.0);
        let idx = if self.scenes <= NETWORK_LIMIT {
            t * self.counts.len() + pixel
        } else {
            pixel * self.scenes + t
        };
        if value.is_finite() {
            self.slots[idx] = ord_f32(value);
            self.counts[pixel] += 1;
        }
    }

    fn write_words(&mut self, dst: &mut [u8]) {
        let pixels = self.counts.len();
        if self.scenes > NETWORK_LIMIT {
            for ((lane, &count), out) in self
                .slots
                .chunks_exact_mut(self.scenes)
                .zip(&self.counts)
                .zip(dst.chunks_exact_mut(4))
            {
                out.copy_from_slice(&select_word(lane, count, self.quantile).to_le_bytes());
            }
            return;
        }
        let wires = self.scenes.next_power_of_two();
        for base in (0..pixels).step_by(NETWORK_CHUNK) {
            let len = (pixels - base).min(NETWORK_CHUNK);
            let mut width = 2;
            while width <= wires {
                for start in (0..wires).step_by(width) {
                    odd_even_merge(start, width, 1, &mut |a, b| {
                        if b >= self.scenes {
                            return;
                        }
                        let (left, right) = self.slots.split_at_mut(b * pixels);
                        for (x, y) in left[a * pixels + base..][..len]
                            .iter_mut()
                            .zip(&mut right[base..][..len])
                        {
                            let (lo, hi) = (*x, *y);
                            *x = lo.min(hi);
                            *y = lo.max(hi);
                        }
                    });
                }
                width *= 2;
            }
            for (offset, out) in dst[4 * base..4 * (base + len)]
                .chunks_exact_mut(4)
                .enumerate()
            {
                let i = base + offset;
                let word = statistic(self.counts[i], self.quantile, |lo, hi| {
                    (
                        unord_f32(self.slots[lo * pixels + i]),
                        unord_f32(self.slots[hi * pixels + i]),
                    )
                });
                out.copy_from_slice(&word.to_le_bytes());
            }
        }
    }
}

/// Separate arrays keep the winning rank and value at exactly twelve bytes per lane.
pub enum Reduction {
    Order(OrderStack),
    Min(Vec<u32>),
    Max(Vec<u32>),
    Count(Vec<u16>),
    Mean {
        sums: Vec<f64>,
        counts: Vec<u16>,
    },
    Best {
        ranks: Vec<u64>,
        words: Vec<u32>,
        maximize: bool,
    },
}

impl Reduction {
    pub fn new(kind: CompositeKind, pixels: usize) -> Option<Self> {
        Self::with_scenes(kind, pixels, 1)
    }

    pub fn with_scenes(kind: CompositeKind, pixels: usize, scenes: u16) -> Option<Self> {
        Some(match kind {
            CompositeKind::Median | CompositeKind::Percentile { .. } => {
                let quantile = if let CompositeKind::Percentile { q_bits } = kind {
                    let q = f32::from_bits(q_bits);
                    if !(0.0..=1.0).contains(&q) {
                        return None;
                    }
                    Some(q)
                } else {
                    None
                };
                let scenes = usize::from(scenes);
                Self::Order(OrderStack {
                    slots: vec![u32::MAX; pixels.checked_mul(scenes)?],
                    counts: vec![0; pixels],
                    scenes,
                    quantile,
                })
            }
            CompositeKind::Min => Self::Min(vec![u32::MAX; pixels]),
            CompositeKind::Max => Self::Max(vec![0; pixels]),
            CompositeKind::Count => Self::Count(vec![0; pixels]),
            CompositeKind::Mean => Self::Mean {
                sums: vec![0.; pixels],
                counts: vec![0; pixels],
            },
            CompositeKind::BestByKey { maximize } => Self::Best {
                ranks: vec![0; pixels],
                words: vec![0; pixels],
                maximize,
            },
            _ => return None,
        })
    }
    #[inline]
    pub fn fold(&mut self, pixel: usize, t: SceneIndex, value: f32, key: f32) {
        if !value.is_finite() {
            return;
        }
        match self {
            Self::Order(stack) => stack.stack_write(pixel, t, value),
            Self::Min(s) => fold_min(&mut s[pixel], value),
            Self::Max(s) => fold_max(&mut s[pixel], value),
            Self::Count(c) => fold_count(&mut c[pixel]),
            Self::Mean { sums, counts } => {
                fold_mean_ordered(&mut sums[pixel], &mut counts[pixel], value)
            }
            Self::Best {
                ranks,
                words,
                maximize,
            } if key.is_finite() => fold_best(
                &mut ranks[pixel],
                &mut words[pixel],
                value,
                key,
                t,
                *maximize,
            ),
            Self::Best { .. } => {}
        }
    }
    /// Reduce consecutive output pixels from a VM register. A warped cell can
    /// occupy a subrange of a register when its output rows are strided.
    #[allow(clippy::too_many_arguments)]
    pub fn fold_chunk(
        &mut self,
        dst: usize,
        scene: SceneIndex,
        values: &F32Reg,
        mask: &Mask,
        summary: Summary,
        keys: Option<&F32Reg>,
        lanes: std::ops::Range<usize>,
    ) {
        if summary == Summary::NoneValid {
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if !matches!(self, Self::Order(_)) {
            crate::quad::composite::fold(self, dst, scene, values, mask, summary, keys, lanes);
            return;
        }
        if summary == Summary::Mixed {
            for (i, lane) in lanes.enumerate() {
                if mask.0[lane] != 0 {
                    self.fold(
                        dst + i,
                        scene,
                        values.0[lane],
                        keys.map_or(0., |k| k.0[lane]),
                    );
                }
            }
            return;
        }
        // VM validity and finite R32UI representability are independent.
        let output = dst..dst + lanes.len();
        let v = &values.0[lanes.clone()];
        match self {
            Self::Min(s) => {
                for (word, &x) in s[output].iter_mut().zip(v) {
                    *word = (*word).min(if x.is_finite() { ord_f32(x) } else { u32::MAX });
                }
            }
            Self::Max(s) => {
                for (word, &x) in s[output].iter_mut().zip(v) {
                    *word = (*word).max(if x.is_finite() { ord_f32(x) } else { 0 });
                }
            }
            Self::Count(s) => {
                for (count, &x) in s[output].iter_mut().zip(v) {
                    *count += u16::from(x.is_finite());
                }
            }
            Self::Mean { sums, counts } => {
                for ((sum, count), &x) in sums[output.clone()]
                    .iter_mut()
                    .zip(&mut counts[output])
                    .zip(v)
                {
                    *sum += if x.is_finite() { f64::from(x) } else { 0. };
                    *count += u16::from(x.is_finite());
                }
            }
            Self::Best {
                ranks,
                words,
                maximize,
            } => {
                let keys = &keys.expect("keyed reduction").0[lanes];
                for (((rank, word), &x), &key) in ranks[output.clone()]
                    .iter_mut()
                    .zip(&mut words[output])
                    .zip(v)
                    .zip(keys)
                {
                    let candidate = best_rank(key, scene, *maximize);
                    let wins = x.is_finite() & key.is_finite() & (candidate > *rank);
                    *rank = if wins { candidate } else { *rank };
                    *word = if wins {
                        x.to_bits() ^ r32ui::XOR_MASK
                    } else {
                        *word
                    };
                }
            }
            Self::Order(stack) => {
                for (i, &x) in v.iter().enumerate() {
                    stack.stack_write(dst + i, scene, x);
                }
            }
        }
    }

    /// Canonical winning scene of a keyed pixel, if any valid key was folded.
    pub fn winner(&self, pixel: usize) -> Option<SceneIndex> {
        match self {
            Self::Best { ranks, .. } if ranks[pixel] != 0 => Some(SceneIndex(ranks[pixel] as u16)),
            _ => None,
        }
    }
    pub fn order_counts(&self) -> Option<&[u16]> {
        match self {
            Self::Order(stack) => Some(&stack.counts),
            _ => None,
        }
    }

    pub fn write_words(&mut self, dst: &mut [u8]) {
        if let Self::Order(stack) = self {
            stack.write_words(dst);
        } else {
            for (pixel, out) in dst.chunks_exact_mut(4).enumerate() {
                out.copy_from_slice(&self.word(pixel).to_le_bytes());
            }
        }
    }

    pub fn word(&self, pixel: usize) -> u32 {
        match self {
            Self::Order(stack) => {
                let mut lane = if stack.scenes <= NETWORK_LIMIT {
                    stack
                        .slots
                        .chunks_exact(stack.counts.len())
                        .map(|plane| plane[pixel])
                        .collect()
                } else {
                    stack.slots[pixel * stack.scenes..][..stack.scenes].to_vec()
                };
                select_word(&mut lane, stack.counts[pixel], stack.quantile)
            }
            Self::Min(s) => finalize_min(s[pixel]),
            Self::Max(s) => finalize_max(s[pixel]),
            Self::Count(c) => finalize_count(c[pixel]),
            Self::Mean { sums, counts } => finalize_mean(sums[pixel], counts[pixel]),
            Self::Best { words, .. } => finalize_best(words[pixel]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn network_and_selection_match_sorted_binary64_formulas() {
        // Non-powers of two exercise the missing wires in the sorting network.
        // Subnormals and both zeros distinguish total order from f32::min/max.
        let palette = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -f32::MAX,
            -0.,
            0.,
            f32::from_bits(1),
            16_777_216.,
            -1.,
            f32::MAX,
        ];
        for pixels in [23usize, 279] {
            for scenes in [1u16, 2, 3, 5, 8, 15, 16, 31, 32, 33, 50, 64, 255] {
                for q in [None, Some(0.), Some(0.25), Some(0.5), Some(0.9), Some(1.)] {
                    let kind =
                        q.map_or(CompositeKind::Median, |q: f32| CompositeKind::Percentile {
                            q_bits: q.to_bits(),
                        });
                    let mut acc = Reduction::with_scenes(kind, pixels, scenes).unwrap();
                    let mut expected = Vec::new();
                    for pixel in 0..pixels {
                        let mut values = Vec::new();
                        for t in (0..scenes).rev() {
                            let value = if pixel == 0 {
                                f32::NAN
                            } else if pixel == 1 {
                                -0.
                            } else {
                                palette[(usize::from(t) * (pixel + 3) + pixel) % palette.len()]
                            };
                            acc.fold(pixel, SceneIndex(t), value, 0.);
                            if value.is_finite() {
                                values.push(value);
                            }
                        }
                        values.sort_by(f32::total_cmp);
                        let n = values.len();
                        let word = if n == 0 {
                            r32ui::NODATA
                        } else if let Some(q) = q {
                            let h = (n - 1) as f64 * f64::from(q);
                            let (lo, hi) = (
                                values[h.floor() as usize] as f64,
                                values[h.ceil() as usize] as f64,
                            );
                            r32ui::encode((lo + h.fract() * (hi - lo)) as f32)
                        } else if n % 2 == 0 {
                            r32ui::encode(
                                ((f64::from(values[n / 2 - 1]) + f64::from(values[n / 2])) / 2.)
                                    as f32,
                            )
                        } else {
                            r32ui::encode(values[n / 2])
                        };
                        if pixels == 23 {
                            assert_eq!(acc.word(pixel), word);
                        }
                        expected.extend_from_slice(&word.to_le_bytes());
                    }
                    let mut actual = vec![0; expected.len()];
                    acc.write_words(&mut actual);
                    assert_eq!(
                        actual, expected,
                        "{pixels} pixels, {scenes} scenes, q={q:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn chunk_fold_matches_scalar_for_masks_tails_and_nonfinite_lanes() {
        for kind in [
            CompositeKind::Min,
            CompositeKind::Max,
            CompositeKind::Mean,
            CompositeKind::Count,
            CompositeKind::BestByKey { maximize: false },
            CompositeKind::BestByKey { maximize: true },
        ] {
            let mut scalar = Reduction::with_scenes(kind, 270, 4).unwrap();
            let mut chunk = Reduction::with_scenes(kind, 270, 4).unwrap();
            for (t, summary) in [
                Summary::AllValid,
                Summary::NoneValid,
                Summary::Mixed,
                Summary::AllValid,
            ]
            .into_iter()
            .enumerate()
            {
                let palette = [
                    0.,
                    -0.,
                    -1.5,
                    43.,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::from_bits(1),
                    f32::NAN,
                    f32::MAX,
                ];
                let values = F32Reg(std::array::from_fn(|i| palette[(i + t) % palette.len()]));
                let keys = F32Reg(std::array::from_fn(|i| palette[(i * 2) % palette.len()]));
                let valid = Mask(std::array::from_fn(|i| if i % 4 == 0 { 0 } else { 255 }));
                let lanes = if t == 0 { 0..rg_core::LANES } else { 5..248 };
                chunk.fold_chunk(
                    7,
                    SceneIndex(t as u16),
                    &values,
                    &valid,
                    summary,
                    Some(&keys),
                    lanes.clone(),
                );
                for (i, lane) in lanes.enumerate() {
                    if summary == Summary::AllValid
                        || summary == Summary::Mixed && valid.0[lane] != 0
                    {
                        scalar.fold(7 + i, SceneIndex(t as u16), values.0[lane], keys.0[lane]);
                    }
                }
            }
            for i in 0..270 {
                assert_eq!(chunk.word(i), scalar.word(i));
                assert_eq!(chunk.winner(i), scalar.winner(i));
            }
        }
    }

    #[test]
    fn contraction_free() {
        assert!(!include_str!("composite.rs").contains(concat!("mul", "_add")));
    }
    #[test]
    fn ordered_keys_and_empty_identities() {
        let values = [-f32::MAX, -1., -0., 0., f32::from_bits(1), f32::MAX];
        assert!(values.windows(2).all(|p| ord_f32(p[0]) < ord_f32(p[1])));
        for v in values {
            assert_eq!(unord_f32(ord_f32(v)).to_bits(), v.to_bits());
        }
        for kind in [
            CompositeKind::Min,
            CompositeKind::Max,
            CompositeKind::Count,
            CompositeKind::Mean,
            CompositeKind::BestByKey { maximize: false },
        ] {
            assert_eq!(Reduction::new(kind, 1).unwrap().word(0), r32ui::NODATA);
        }
    }
}
