//! Exact finite-float reductions. Sentinels lie outside the finite ordered-key range.
use rg_core::{CompositeKind, SceneIndex, r32ui};

#[inline]
pub fn ord_f32(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits >> 31 == 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    }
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
pub fn fold_best(
    best: &mut u64,
    word: &mut u32,
    value: f32,
    key: f32,
    t: SceneIndex,
    maximize: bool,
) {
    let key = ord_f32(key);
    let rank = (u64::from(if maximize { key } else { !key }) << 16) | u64::from(t.0);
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

/// Separate arrays keep the winning rank and value at exactly twelve bytes per lane.
pub enum Reduction {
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
        Some(match kind {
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
    /// Canonical winning scene of a keyed pixel, if any valid key was folded.
    pub fn winner(&self, pixel: usize) -> Option<SceneIndex> {
        match self {
            Self::Best { ranks, .. } if ranks[pixel] != 0 => Some(SceneIndex(ranks[pixel] as u16)),
            _ => None,
        }
    }
    pub fn word(&self, pixel: usize) -> u32 {
        match self {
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
