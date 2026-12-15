//! Nonperiodic page demand and bounded tile enumeration for `PixelGrid2D`.
//!
//! Computes visible pages analytically from the affine camera bounds without
//! world copies, perspective clipping, or CRS transforms, bounding page counts
//! before materializing vectors.

use crate::{PixelCamera, PlanError, SceneMesh, WantedPage};
use rg_georef::rescale_pixel;
use std::collections::BTreeMap;

/// Bounded page demand for a `PixelGrid2D` scene.
#[derive(Clone, Debug, PartialEq)]
pub struct PixelPageDemand {
    /// Index into `SceneMesh::levels` for which pages were enumerated.
    pub level_index: usize,
    /// IFD corresponding to `level_index`.
    pub ifd: u16,
    /// Map of `(level_index, px, py)` -> screen-pixel distance from camera center.
    pub pages: BTreeMap<WantedPage, f64>,
}

/// Enumerate visible nonperiodic pages for `mesh` under `camera` at the scene's
/// reference level, bounded by `window_side` and `max_pages` before allocation.
///
/// When `nearest` is false, expands the visible pixel range by 1 texel on each
/// side for bilinear filter support.
pub fn pixel_wanted_pages(
    mesh: &SceneMesh,
    camera: PixelCamera,
    base_dims: [u32; 2],
    page: u32,
    window_side: u32,
    max_pages: usize,
    nearest: bool,
) -> Result<PixelPageDemand, PlanError> {
    camera.validate()?;
    let page = page.max(1);
    let level_index = usize::from(mesh.ref_level);
    let Some(level) = mesh.levels.get(level_index) else {
        return Ok(PixelPageDemand {
            level_index: 0,
            ifd: 0,
            pages: BTreeMap::new(),
        });
    };
    let [left, top, right, bottom] = camera.bounds;
    let cl = left.clamp(0.0, f64::from(base_dims[0]));
    let cr = right.clamp(0.0, f64::from(base_dims[0]));
    let ct = top.clamp(0.0, f64::from(base_dims[1]));
    let cb = bottom.clamp(0.0, f64::from(base_dims[1]));
    if cl >= cr || ct >= cb {
        return Ok(PixelPageDemand {
            level_index,
            ifd: level.ifd,
            pages: BTreeMap::new(),
        });
    }

    let halo = if nearest { 0.0 } else { 1.0 };
    let u0 = (rescale_pixel(cl, base_dims[0], level.dims[0]) - halo).max(0.0);
    let u1 =
        (rescale_pixel(cr, base_dims[0], level.dims[0]) + halo).min(f64::from(level.dims[0]));
    let v0 = (rescale_pixel(ct, base_dims[1], level.dims[1]) - halo).max(0.0);
    let v1 =
        (rescale_pixel(cb, base_dims[1], level.dims[1]) + halo).min(f64::from(level.dims[1]));

    let pages_x = level.dims[0].div_ceil(page);
    let pages_y = level.dims[1].div_ceil(page);
    let px0 = ((u0 / f64::from(page)).floor() as u32).min(pages_x);
    let px1 = ((u1 / f64::from(page)).ceil() as u32).min(pages_x);
    let py0 = ((v0 / f64::from(page)).floor() as u32).min(pages_y);
    let py1 = ((v1 / f64::from(page)).ceil() as u32).min(pages_y);
    if px0 >= px1 || py0 >= py1 {
        return Ok(PixelPageDemand {
            level_index,
            ifd: level.ifd,
            pages: BTreeMap::new(),
        });
    }

    let span_x = px1 - px0;
    let span_y = py1 - py0;
    let total = u64::from(span_x).saturating_mul(u64::from(span_y));
    if span_x > window_side || span_y > window_side || total > max_pages as u64 {
        return Err(PlanError::GpuBudget);
    }

    let cx = (camera.bounds[0] + camera.bounds[2]) * 0.5;
    let cy = (camera.bounds[1] + camera.bounds[3]) * 0.5;
    let [sx, sy] = camera.resolution();

    let mut pages = BTreeMap::new();
    let page_u64 = u64::from(page);
    let dims_x = u64::from(level.dims[0]);
    let dims_y = u64::from(level.dims[1]);
    for py in py0..py1 {
        let y_start = u64::from(py) * page_u64;
        let y_end = (u64::from(py) + 1).saturating_mul(page_u64).min(dims_y);
        let p_mid_y = (y_start as f64 + y_end as f64) * 0.5;
        let by = rescale_pixel(p_mid_y, level.dims[1], base_dims[1]);
        for px in px0..px1 {
            let x_start = u64::from(px) * page_u64;
            let x_end = (u64::from(px) + 1).saturating_mul(page_u64).min(dims_x);
            let p_mid_x = (x_start as f64 + x_end as f64) * 0.5;
            let bx = rescale_pixel(p_mid_x, level.dims[0], base_dims[0]);
            let dist = ((bx - cx) / sx).hypot((by - cy) / sy);
            pages.insert((level_index, px, py), dist);
        }
    }

    Ok(PixelPageDemand {
        level_index,
        ifd: level.ifd,
        pages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SceneLevel, SceneMesh};
    use rg_core::Rect;

    fn mock_scene(dims: [u32; 2], tile: [u32; 2]) -> SceneMesh {
        let level = SceneLevel {
            ifd: 0,
            dims,
            tile,
            anchor: [0, 0],
            phase: [0.0, 0.0],
            scale: [1.0, 1.0],
            octave: 0.0,
        };
        SceneMesh::from_parts(
            [0.0, -(dims[1] as f64)],
            Rect::new(0, 0, dims[0], dims[1]),
            vec![level],
            Vec::new(),
            Vec::new(),
        )
    }

    #[test]
    fn oversized_window_and_exact_budget_boundaries() {
        let mesh = mock_scene([16384, 256], [256, 256]);
        let cam = PixelCamera {
            bounds: [0.0, 0.0, 16384.0, 256.0],
            width: 16384,
            height: 256,
        };
        // 64 horizontal pages > 32 window_side -> GpuBudget.
        assert!(matches!(
            pixel_wanted_pages(&mesh, cam, [16384, 256], 256, 32, 1024, true),
            Err(PlanError::GpuBudget)
        ));
        // Exact budget boundary: 64 pages fits max_pages = 64, fails max_pages = 63.
        let ok = pixel_wanted_pages(&mesh, cam, [16384, 256], 256, 64, 64, true)
            .expect("exact max_pages boundary fits");
        assert_eq!(ok.pages.len(), 64);
        assert!(matches!(
            pixel_wanted_pages(&mesh, cam, [16384, 256], 256, 64, 63, true),
            Err(PlanError::GpuBudget)
        ));
    }

    #[test]
    fn fractional_overview_and_horizontal_edges() {
        // Odd overview 65x49 for base 129x97 with 32-px pages (3x2 pages, partial right/bottom).
        let mesh = mock_scene([65, 49], [32, 32]);
        // Left edge touching page 0..1 boundary at x=64 in base (~32.24 in overview).
        let left_cam = PixelCamera {
            bounds: [0.0, 0.0, 60.0, 40.0],
            width: 30,
            height: 20,
        };
        let near = pixel_wanted_pages(&mesh, left_cam, [129, 97], 32, 32, 64, true).unwrap();
        assert!(near.pages.contains_key(&(0, 0, 0)));
        assert!(!near.pages.contains_key(&(0, 2, 0)));

        // Right horizontal edge including the final 1-pixel partial page (px = 2).
        let right_cam = PixelCamera {
            bounds: [120.0, 0.0, 129.0, 97.0],
            width: 9,
            height: 97,
        };
        let right = pixel_wanted_pages(&mesh, right_cam, [129, 97], 32, 32, 64, false).unwrap();
        assert!(right.pages.contains_key(&(0, 2, 0)));
        assert!(right.pages.contains_key(&(0, 2, 1)));
        assert!(!right.pages.contains_key(&(0, 0, 0)));
    }

    #[test]
    fn final_partial_page_near_u32_max_does_not_overflow() {
        // Large width where (px + 1) * page would overflow u32 if not widened to u64.
        let w = u32::MAX - 10;
        let mesh = mock_scene([w, 256], [256, 256]);
        let cam = PixelCamera {
            bounds: [f64::from(w - 50), 0.0, f64::from(w), 256.0],
            width: 50,
            height: 256,
        };
        let demand = pixel_wanted_pages(&mesh, cam, [w, 256], 256, 32, 32, true).unwrap();
        assert!(!demand.pages.is_empty());
        assert!(demand.pages.values().all(|d| d.is_finite()));
    }
}
