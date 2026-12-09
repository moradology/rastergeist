//! GeoTIFF / CRS projection, Web Mercator (`EPSG:3857`) adaptive warp-mesh planning,
//! multi-COG spatial mosaic occlusion & overlap DAGs, and CRS-reprojected patch planning.
//!
//! This crate isolates all geo-planning logic and `cogzilla-proj` usage out of `rg-plan`.

use std::collections::{BTreeMap, BTreeSet};

use cogzilla_codec::PlanarConfig;
use cogzilla_proj::{AdaptiveGridConfig, CrsModel, fill_adaptive_grid};
use cogzilla_raster::Affine2D;
use cogzilla_tiff::{CogIndex, TileLocation};
use rg_core::{BlockKey, PixelFormat, Rect, SourceId, UnitId};
use rg_format::{BlockSpec, tile_block_index};
use rg_plan::{
    BlockDep, DEFAULT_GPU_BYTES, IfdChoice, InputBinding, MeshLevel, MeshVertex, NativeLevel,
    NativeTileMode, NativeTileSpec, NativeView, Plan, PlanError, PlannedBlock, PlannedUnit, Point,
    TileMesh, UnitInputWarp, check_footprint, decoded_bytes,
};

mod camera;
pub use camera::{
    CAP, Camera3857, ClipMask, ClipRows, clip_masks, clip_masks_range, plan_native_view,
    plan_native_view_with_budget, plan_native_view_with_residency,
};

mod grid;
pub use grid::source_point_to_pixel;
use grid::{GeoGrid, SourceGrids, source_grids};

mod mosaic;
pub use mosaic::{
    MOSAIC_MIN_DRAW_FRACTION, MosaicFit, MosaicLayout, MosaicMasks, MosaicPlan, MosaicResidency, MosaicScene, OverlapDag,
    OverlapDagBuilder, ResidentPixels, ScreenMask,
};

mod native;
pub use native::{
    build_aligned, build_native_rows, build_selected_native_rows, resolve_common_grid,
    validate_aligned_geo_grids,
};

mod reproject;
pub use reproject::{
    ReprojPlanMeta, ReprojTarget, build_reprojected, build_reprojected_with_format,
    select_overview, select_overview_for_target,
};

mod warp;
