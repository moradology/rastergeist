//! The planning error shared by georeferencing and the planners (re-exported as `rg_plan::PlanError`).
use rg_core::SourceId;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PlanError {
    #[error("native renderer disabled: enable the page pool for a GPU view")]
    NativeRendererDisabled,
    #[error("source {0:?} IFD {1} has unsupported scalar sample type {2:?}")]
    UnsupportedSampleType(SourceId, u16, rg_core::SampleType),
    #[error("query has no input bands")]
    NoInputs,
    #[error("source {0:?} metadata missing")]
    MissingSource(SourceId),
    #[error("source {0:?} IFD {1} out of range")]
    InvalidIfd(SourceId, u16),
    #[error("source {0:?} missing recognizable EPSG/CRS for reprojection")]
    MissingSourceCrs(SourceId),
    #[error("CRS error: {0}")]
    Proj(#[from] pure_proj::CrsError),
    #[error("native grid mismatch for source {source_id:?} at primary IFD {primary_ifd}: {reason}")]
    GridMismatch {
        source_id: SourceId,
        primary_ifd: u16,
        reason: &'static str,
    },
    #[error("source {0:?} binding needs an explicit IFD; overview selection is unresolved")]
    UnresolvedIfd(SourceId),
    #[error("source {0:?} IFD {1} has no band {2}")]
    InvalidBand(SourceId, u16, u16),
    #[error("invalid native tile: {0}")]
    InvalidNativeTile(&'static str),
    #[error("invalid composite: {0}")]
    InvalidComposite(&'static str),
    #[error("invalid native camera")]
    InvalidCamera,
    #[error("native mesh exceeds the 0.25 framebuffer-pixel geometry limit")]
    GeometryLimit,
    #[error("no common IFD fits the native GPU budget")]
    GpuBudget,
    #[error("query window is empty")]
    EmptyWindow,
    #[error("minimum unit footprint ({needed} bytes) exceeds arena budget ({budget} bytes)")]
    BudgetInfeasible { needed: usize, budget: usize },
    /// The residency ledger cannot fit the view under the host's real GPU budget
    /// (the message keeps the host's budget-fallback trigger text).
    #[error(
        "no common IFD fits the native GPU budget: the view needs {needed} bytes, the GPU cap is {cap}"
    )]
    ResidencyOverflow { needed: u64, cap: u64 },
}
