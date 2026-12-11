//! Stack reductions classified by the state and ordering they require.

/// Canonical position in the submitted stack, bottom/oldest first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SceneIndex(pub u16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algebra {
    Prunable,
    ExactMonoid,
    OrderedMonoid,
    OrderStatistic,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompositeKind {
    #[default]
    FirstValid,
    BestByKey {
        maximize: bool,
    },
    Min,
    Max,
    Mean,
    Count,
    Median,
    Percentile {
        q_bits: u32,
    },
}

impl CompositeKind {
    pub const fn algebra(self) -> Algebra {
        match self {
            Self::FirstValid => Algebra::Prunable,
            Self::Min | Self::Max | Self::BestByKey { .. } | Self::Count => Algebra::ExactMonoid,
            Self::Mean => Algebra::OrderedMonoid,
            Self::Median | Self::Percentile { .. } => Algebra::OrderStatistic,
        }
    }

    pub const fn prunable(self) -> bool {
        matches!(self, Self::FirstValid)
    }

    pub const fn state_bytes(self, scenes: u16) -> usize {
        match self {
            Self::FirstValid | Self::Min | Self::Max => 4,
            Self::Count => 2,
            Self::Mean | Self::BestByKey { .. } => 12,
            Self::Median | Self::Percentile { .. } => 4 * scenes as usize + 2,
        }
    }

    pub const fn mask_only(self) -> bool {
        matches!(self, Self::Count)
    }
}
