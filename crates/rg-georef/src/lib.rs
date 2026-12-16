//! Georeferencing shared by the planners and the executor: canonical pixel-edge grids,
//! input bindings, native level resolution, overview selection, view-projection footprints and
//! `EPSG:3857` source bounds. Independent of `rg-plan`.

mod binding;
mod bounds3857;
mod camera;
mod crs;
mod error;
mod footprint;
mod grid;
mod native;
mod overview;
mod point;
#[cfg(feature = "stencils")]
mod spacing;
#[cfg(feature = "pixel-grid")]
pub use camera::PixelCamera;
pub use camera::{TargetCamera, TargetGrid};
pub use crs::{crs_from_geo_keys, pure_affine};
#[cfg(feature = "pixel-grid")]
pub use point::point_block_at_pixel;
pub use point::{PointBlock, PointRead, point_block};

pub use binding::{IfdChoice, InputBinding, ResolvedBinding};
pub use bounds3857::{SourceBounds3857, footprint_3857};
pub use error::PlanError;
pub use footprint::{
    Footprint, Point, Trace, ViewProjection, clip_segment, contains, corners, coverage_scale, mix,
    target_scale,
};
#[cfg(feature = "pixel-grid")]
pub use grid::rescale_pixel;
pub use grid::{GeoGrid, SourceGrids, nearest_world_x, source_grids, source_point_to_pixel};
#[cfg(feature = "pixel-grid")]
pub use native::{pixel_decimation, resolve_pixel_grid};
pub use native::{
    NativeLevel, NativeTileMode, NativeTileSpec, equivalent_crs, resolve_cached_grid,
    resolve_common_grid,
};
pub use overview::{overview_levels, select_overview};
#[cfg(feature = "stencils")]
pub use spacing::{PixelSpacing, SpacingError, SpacingModel, resolve_spacing};
