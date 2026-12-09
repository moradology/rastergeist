//! Mosaic planning above `rg-plan`: scene fit, masks and layout, the overlap
//! DAG, the per-query coverage frontier, and footprint-precedence occlusion.
//! Depends on no execution crate; the frontier reads strip progress through
//! [`StripProgress`].

mod cover;
mod frontier;
mod mosaic;
mod occlusion;

pub use frontier::{Host, InitialReleases, MosaicFrontier, StripProgress, UnprimedFrontier};
pub use rg_mesh::cover::MOSAIC_MIN_DRAW_FRACTION;
pub use mosaic::{
    DrawRequirements, MosaicFit, MosaicLayout, MosaicMasks, MosaicPlan, MosaicPlanner, MosaicReady, MosaicResidency,
    MosaicScene, MosaicView, OverlapDag, OverlapDagBuilder, ResidentPixels, ScreenMask, Step,
    StepOutcome,
};
