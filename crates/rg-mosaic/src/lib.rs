//! Mosaic planning above `rg-plan`: scene fit, masks and layout, the overlap
//! DAG, the per-query coverage frontier, and footprint-precedence occlusion.
//! Depends on no execution crate; the frontier reads strip progress through
//! [`StripProgress`].

mod cover;
mod frontier;
#[cfg(feature = "geoparquet")]
pub mod geoparquet;
mod mosaic;
mod occlusion;

pub use frontier::{Host, InitialReleases, MosaicFrontier, StripProgress, UnprimedFrontier};
#[cfg(feature = "geoparquet")]
pub use geoparquet::{
    AssetColumn, CatalogError, CatalogFooterRequest, CatalogOpen, CatalogQuery, CatalogReadError,
    CatalogSearchResult, CatalogSort, ProjectedColumns, SceneAsset, StacGeoParquetCatalog,
    StacSceneCandidate, bbox_4326_to_3857,
};
pub use mosaic::{
    DrawRequirements, FULL_STEP_COST, MaskCache, MosaicFit, MosaicLayout, MosaicMasks, MosaicPlan, MosaicPlanner,
    MosaicReady, MosaicResidency, MosaicScene, MosaicView, OverlapDag, OverlapDagBuilder,
    ResidentPixels, ScreenMask, Step, StepOutcome, same_grid,
};
pub use rg_mesh::cover::MOSAIC_MIN_DRAW_FRACTION;

/// Map lower reference texels to upper reference texels. For different meshes
/// only accept two complete, axis-aligned quads on the same sampling lattice.
/// Curved, clipped, folded or differently scaled geometry cannot use this proof.
pub fn registered_offset(
    lower: &rg_plan::SceneMesh,
    upper: &rg_plan::SceneMesh,
) -> Option<[f64; 2]> {
    if lower == upper {
        return Some([0.; 2]);
    }
    let quad = |m: &rg_plan::SceneMesh| {
        if m.indices != [0, 1, 3, 0, 3, 2] || m.vertices.len() != 4 {
            return None;
        }
        let [a, b, c, d] = std::array::from_fn(|i| m.vertices[i].offset());
        let w = m.rect.width() as f32;
        let h = m.rect.height() as f32;
        if b != [d[0], a[1]]
            || c != [a[0], d[1]]
            || m.vertices
                .iter()
                .map(|v| v.px)
                .ne([[0., 0.], [w, 0.], [0., h], [w, h]])
        {
            return None;
        }
        let scale = [(b[0] - a[0]) / f64::from(w), (c[1] - a[1]) / f64::from(h)];
        (scale[0] > 0. && scale[1] < 0.).then_some((a, scale))
    };
    let (a, scale) = quad(lower)?;
    let (b, other) = quad(upper)?;
    if lower.origin != upper.origin || scale != other {
        return None;
    }
    let shift: [f64; 2] = std::array::from_fn(|i| (a[i] - b[i]) / scale[i]);
    shift
        .iter()
        .all(|d| d.is_finite() && d.fract() == 0.)
        .then_some(shift)
}

/// Upper pages that must all be funded, complete and opaque. Clip the
/// dilated owner range at the lower mesh edge before testing containment
/// in the upper mesh. A lower fragment cannot originate outside its mesh.
pub fn witness_box(
    lower: &rg_plan::SceneMesh,
    lower_level: usize,
    upper: &rg_plan::SceneMesh,
    upper_level: &rg_plan::SceneLevel,
    shift: [f64; 2],
    xy: [u32; 2],
    page: u32,
    reach: f64,
) -> Option<[u32; 4]> {
    let level = &lower.levels[lower_level];
    let size = f64::from(page);
    let lower_extent = [lower.rect.width(), lower.rect.height()];
    let upper_extent = [upper.rect.width(), upper.rect.height()];
    let mut bounds = [0; 4];
    for axis in 0..2 {
        let anchor = |l: &rg_plan::SceneLevel| f64::from(l.anchor[axis]) + f64::from(l.phase[axis]);
        let left = f64::from(xy[axis]) * size;
        let to_ref = |p: f64| {
            ((p - anchor(level)) / f64::from(level.scale[axis]))
                .clamp(0., f64::from(lower_extent[axis]))
                + shift[axis]
        };
        let lo = to_ref(left - reach);
        let hi = to_ref(left + size + reach);
        if lo < 0. || hi > f64::from(upper_extent[axis]) {
            return None;
        }
        let to_level = |q: f64| q * f64::from(upper_level.scale[axis]) + anchor(upper_level);
        let max = (upper_level.dims[axis] - 1) / page;
        // Include rounding of translated/filtered coordinates. At an integer
        // nearest boundary the upper end is exclusive.
        let margin = if reach == 0. && level.scale[axis] == upper_level.scale[axis] {
            0.
        } else {
            2.
        };
        bounds[axis] = ((to_level(lo) - margin).floor() as u32 / page).min(max);
        bounds[axis + 2] = ((to_level(hi) + margin).ceil() as u32)
            .saturating_sub(1)
            .div_euclid(page)
            .min(max);
        if bounds[axis + 2] < bounds[axis] {
            return None;
        }
    }
    Some(bounds)
}
