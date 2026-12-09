//! Format-agnostic source index and sans-IO probe seam (Phase 0).
//!
//! In Phase 0, [`SourceIndex`] wraps [`cogzilla_tiff::CogIndex`] with an explicit
//! `.tiff()` accessor (intentionally **no `Deref`**). The count of `.tiff()` calls
//! outside `rg-format` is the burn-down metric for `#53` (Phase 1).

use std::ops::Range;

use cogzilla_tiff::{CogIndex, SparseParseResult};

use crate::{FormatError, SparseCogParser};

/// Wire-stable format discriminant declared by the host when opening a source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum SourceKind {
    #[default]
    Tiff = 0,
}

impl SourceKind {
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Tiff),
            _ => None,
        }
    }
}

/// Format-neutral source metadata index.
///
/// Phase 0 wraps [`CogIndex`] without `Deref` so downstream crates explicitly
/// mark TIFF-specific accesses via [`SourceIndex::tiff`] until `#53` Phase 1
/// replaces them with neutral `LevelMeta` / `BlockAddr` / `CodecAux` queries.
#[derive(Debug, Clone)]
pub struct SourceIndex {
    cog: CogIndex,
}

impl SourceIndex {
    #[inline]
    pub fn from_tiff(cog: CogIndex) -> Self {
        Self { cog }
    }

    #[inline]
    pub const fn kind(&self) -> SourceKind {
        SourceKind::Tiff
    }

    /// Temporary Phase 0 escape hatch for TIFF-specific reads.
    /// Target in `#53` Phase 1: zero callers outside `rg-format`.
    #[inline]
    pub fn tiff(&self) -> &CogIndex {
        &self.cog
    }

    #[inline]
    pub fn into_tiff(self) -> CogIndex {
        self.cog
    }
}

impl From<CogIndex> for SourceIndex {
    #[inline]
    fn from(cog: CogIndex) -> Self {
        Self::from_tiff(cog)
    }
}

/// One byte-range (or whole-object) fetch requested by [`SourceProbe::poll`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeReq {
    /// Object ordinal within the source (`0` for single-file formats like COG/FITS/HDF5).
    pub object: u32,
    /// `Some(start..end)` for HTTP `206` Range; `None` for a whole small metadata object (`200`).
    pub range: Option<Range<u64>>,
}

/// Result of advancing a [`SourceProbe`].
#[derive(Debug)]
pub enum ProbeStep {
    Need(Vec<ProbeReq>),
    Done(Box<SourceIndex>),
}

/// Sans-IO header/index probe state machine.
pub enum SourceProbe {
    Tiff(SparseCogParser),
}

impl Default for SourceProbe {
    fn default() -> Self {
        Self::new(SourceKind::Tiff)
    }
}

impl SourceProbe {
    pub fn new(kind: SourceKind) -> Self {
        match kind {
            SourceKind::Tiff => Self::Tiff(SparseCogParser::default()),
        }
    }

    #[inline]
    pub const fn kind(&self) -> SourceKind {
        match self {
            Self::Tiff(_) => SourceKind::Tiff,
        }
    }

    pub fn push(&mut self, _object: u32, offset: u64, bytes: Vec<u8>) {
        match self {
            Self::Tiff(parser) => parser.push_chunk(offset, bytes),
        }
    }

    pub fn poll(&mut self, initial_probe_bytes: u64) -> Result<ProbeStep, FormatError> {
        match self {
            Self::Tiff(parser) => match parser.poll_parse(initial_probe_bytes)? {
                SparseParseResult::NeedsRanges(ranges) => Ok(ProbeStep::Need(
                    ranges
                        .into_iter()
                        .map(|(start, len)| ProbeReq {
                            object: 0,
                            range: Some(start..start.saturating_add(len)),
                        })
                        .collect(),
                )),
                SparseParseResult::Complete(cog) => Ok(ProbeStep::Done(Box::new(
                    SourceIndex::from_tiff(*cog),
                ))),
            },
        }
    }

    /// Relative path for `object` (empty string for single-file sources).
    #[inline]
    pub fn object_path(&self, _object: u32) -> &str {
        match self {
            Self::Tiff(_) => "",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_kind_round_trip() {
        assert_eq!(SourceKind::from_u32(0), Some(SourceKind::Tiff));
        assert_eq!(SourceKind::from_u32(99), None);
    }

    #[test]
    fn tiff_probe_requests_initial_range() {
        let mut probe = SourceProbe::new(SourceKind::Tiff);
        assert_eq!(probe.kind(), SourceKind::Tiff);
        assert_eq!(probe.object_path(0), "");
        match probe.poll(16384).expect("initial poll") {
            ProbeStep::Need(reqs) => {
                assert_eq!(reqs.len(), 1);
                assert_eq!(reqs[0].object, 0);
                assert_eq!(reqs[0].range, Some(0..16384));
            }
            ProbeStep::Done(_) => panic!("expected Need on empty probe"),
        }
    }
}
