//! Input-slot bindings: requests (`InputBinding`) and their physical resolution.
use crate::PlanError;
use rg_core::SourceId;

/// How to select an overview IFD for an input source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum IfdChoice {
    Fixed(u16),
    Auto,
}

/// Request to bind one expression input slot (`0, 1, ...`) to a `(source, band)`.
/// Planners turn it into a [`ResolvedBinding`] once the IFD is known.
///
/// Equality and order compare requests: `Auto` differs from `Fixed(0)`, because
/// camera and reprojected planning may resolve it to another IFD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct InputBinding {
    pub source: SourceId,
    /// 0-based band index within the source IFD.
    pub band: u16,
    pub ifd: IfdChoice,
}

impl InputBinding {
    pub const fn fixed(source: SourceId, ifd: u16, band: u16) -> Self {
        Self {
            source,
            band,
            ifd: IfdChoice::Fixed(ifd),
        }
    }

    pub const fn auto(source: SourceId, band: u16) -> Self {
        Self {
            source,
            band,
            ifd: IfdChoice::Auto,
        }
    }

    /// The physical binding of a `Fixed` request. `Auto` has none until a
    /// planner selects a level, so it is an error here.
    pub const fn resolved(&self) -> Result<ResolvedBinding, PlanError> {
        match self.ifd {
            IfdChoice::Fixed(ifd) => Ok(ResolvedBinding {
                source: self.source,
                band: self.band,
                ifd,
            }),
            IfdChoice::Auto => Err(PlanError::UnresolvedIfd(self.source)),
        }
    }
}

/// An input slot bound to a physical `(source, ifd, band)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ResolvedBinding {
    pub source: SourceId,
    /// 0-based band index within the source IFD.
    pub band: u16,
    pub ifd: u16,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn requests_and_physical_bindings_dedupe_by_their_own_identity() {
        let s = SourceId(1);
        let requests = BTreeSet::from([
            InputBinding::auto(s, 0),
            InputBinding::auto(s, 0),
            InputBinding::fixed(s, 0, 0),
            InputBinding::fixed(s, 0, 0),
        ]);
        // `Auto` is its own request, not an alias of IFD 0.
        assert_eq!(
            Vec::from_iter(requests),
            [InputBinding::fixed(s, 0, 0), InputBinding::auto(s, 0)]
        );
        assert!(matches!(
            InputBinding::auto(s, 0).resolved(),
            Err(PlanError::UnresolvedIfd(id)) if id == s
        ));

        let physical = |ifd, band| InputBinding::fixed(s, ifd, band).resolved().unwrap();
        let resolved = BTreeSet::from([
            physical(1, 0),
            ResolvedBinding {
                source: s,
                band: 0,
                ifd: 1,
            },
            physical(0, 1),
            physical(0, 0),
        ]);
        assert_eq!(
            Vec::from_iter(resolved),
            [physical(0, 0), physical(1, 0), physical(0, 1)]
        );
    }
}
