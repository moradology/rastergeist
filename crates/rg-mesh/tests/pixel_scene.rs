#![cfg(feature = "pixel-grid")]

use rg_core::{Rect, SampleType, SourceId};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_format::{PlanarConfig, SourceIndex};
use rg_georef::{InputBinding, NativeTileSpec, PixelCamera, PlanError};
use rg_mesh::{ClipMask, pixel_clip_mask, plan_pixel_scene, plan_pixel_scene_with_budget};
use std::collections::BTreeMap;

fn make_pyramid(dims: &[(u32, u32)], tile: u32) -> SourceIndex {
    let ifds = dims
        .iter()
        .map(|&(w, h)| {
            IfdMetaBuilder::new(w, h)
                .tile_size(tile, tile)
                .sample_type(SampleType::Uint8)
                .bands(1)
                .planar(PlanarConfig::Chunky)
                .build()
        })
        .collect();
    SourceIndex::from(CogIndexBuilder::from_ifds(ifds).build())
}

#[test]
fn affine_quad_geometry_and_level_selection() {
    let mut sources = BTreeMap::new();
    let sid = SourceId(1);
    // Odd-sized overview pyramid: 129x97 -> 65x49 -> 33x25
    sources.insert(sid, make_pyramid(&[(129, 97), (65, 49), (33, 25)], 32));
    let inputs = [InputBinding::auto(sid, 0)];

    // 1:1 view -> IFD 0, 4 vertices, 6 indices, 0 proj_points, 0 error.
    let cam = PixelCamera {
        bounds: [10.0, 12.0, 74.0, 76.0],
        width: 64,
        height: 64,
    };
    let (view, mesh) = plan_pixel_scene(&sources, &inputs, cam, true).unwrap();
    assert_eq!(view.resolved_ifd, 0);
    assert_eq!(view.proj_points, 0);
    assert_eq!(view.max_err_micro_px, 0);
    let scene = mesh.expect("visible scene mesh");
    assert_eq!(scene.vertices.len(), 4);
    assert_eq!(scene.indices, vec![0, 2, 1, 1, 2, 3]);
    assert_eq!(scene.levels.len(), 3);
    assert_eq!(scene.ref_level, 0);
    // Y-up display frame: origin.y == -rect.y1, top vertex at y == rect.height().
    assert_eq!(scene.origin[0], f64::from(scene.rect.x0));
    assert_eq!(scene.origin[1], -f64::from(scene.rect.y1));
    assert_eq!(scene.vertices[0].px, [0.0, 0.0]);
    assert_eq!(
        scene.vertices[3].px,
        [scene.rect.width() as f32, scene.rect.height() as f32]
    );

    // Anisotropic zoom: sx = 4.0, sy = 2.0 -> target_scale = 2.0 -> selects IFD 1 (dec ~ 1.98).
    let aniso = PixelCamera {
        bounds: [0.0, 0.0, 128.0, 64.0],
        width: 32,
        height: 32,
    };
    let (view_aniso, mesh_aniso) = plan_pixel_scene(&sources, &inputs, aniso, false).unwrap();
    assert_eq!(view_aniso.resolved_ifd, 1);
    assert_eq!(view_aniso.proj_points, 0);
    let scene_aniso = mesh_aniso.unwrap();
    assert_eq!(scene_aniso.levels[usize::from(scene_aniso.ref_level)].ifd, 1);

    // Zoomed out 4x -> selects IFD 2.
    let coarse = PixelCamera {
        bounds: [0.0, 0.0, 129.0, 97.0],
        width: 32,
        height: 24,
    };
    let (view_coarse, _) = plan_pixel_scene(&sources, &inputs, coarse, false).unwrap();
    assert_eq!(view_coarse.resolved_ifd, 2);
}

#[test]
fn analytic_pixel_clip_masks() {
    let cog = make_pyramid(&[(64, 64), (32, 32)], 32);
    let tile0 = NativeTileSpec {
        tile_id: 0,
        primary_ifd: 0,
        tx: 0,
        ty: 0,
        valid_rect: Rect::new(0, 0, 32, 32),
    };

    // Completely covering tile -> Full.
    let full_cam = PixelCamera {
        bounds: [0.0, 0.0, 64.0, 64.0],
        width: 64,
        height: 64,
    };
    assert_eq!(pixel_clip_mask(full_cam, &cog, tile0).unwrap(), ClipMask::Full);

    // Completely outside tile -> Empty.
    let empty_cam = PixelCamera {
        bounds: [32.0, 32.0, 64.0, 64.0],
        width: 32,
        height: 32,
    };
    assert_eq!(
        pixel_clip_mask(empty_cam, &cog, tile0).unwrap(),
        ClipMask::Empty
    );

    // Fractional partial overlap: [10.4, 5.6, 20.6, 15.4]
    // X pixel centers in [10.4, 20.6): 10.5..=20.5 -> pixels 10..21 (11 pixels).
    // Y pixel centers in [5.6, 15.4): 6.5..=14.5 -> rows 6..15 (9 rows).
    let partial_cam = PixelCamera {
        bounds: [10.4, 5.6, 20.6, 15.4],
        width: 32,
        height: 32,
    };
    let mask = pixel_clip_mask(partial_cam, &cog, tile0).unwrap();
    match mask {
        ClipMask::Rows(rows) => {
            assert_eq!(rows.height(), 32);
            for y in 0..32 {
                if (6..15).contains(&y) {
                    assert_eq!(rows.row(y), &[10..21]);
                } else {
                    assert!(rows.row(y).is_empty());
                }
            }
        }
        other => panic!("expected ClipMask::Rows, got {other:?}"),
    }
}

#[test]
fn billion_pixel_image_rejects_over_budget_without_allocating_tiles() {
    let mut sources = BTreeMap::new();
    let sid = SourceId(99);
    // 1,000,000 x 1,000,000 single-IFD raster (1 trillion pixels).
    sources.insert(sid, make_pyramid(&[(1_000_000, 1_000_000)], 256));
    let inputs = [InputBinding::auto(sid, 0)];
    let cam = PixelCamera {
        bounds: [0.0, 0.0, 1_000_000.0, 1_000_000.0],
        width: 1024,
        height: 1024,
    };
    let err = plan_pixel_scene_with_budget(&sources, &inputs, cam, 16 << 20, true)
        .err()
        .expect("must fail with GpuBudget analytically");
    assert!(matches!(err, PlanError::GpuBudget));
}

#[test]
fn offscreen_pixel_camera_produces_empty_view() {
    let mut sources = BTreeMap::new();
    let sid = SourceId(1);
    sources.insert(sid, make_pyramid(&[(64, 64)], 32));
    let inputs = [InputBinding::auto(sid, 0)];
    let cam = PixelCamera {
        bounds: [100.0, 100.0, 200.0, 200.0],
        width: 64,
        height: 64,
    };
    let (view, mesh) = plan_pixel_scene(&sources, &inputs, cam, true).unwrap();
    assert!(mesh.is_none());
    assert!(view.tiles.is_empty());
    assert_eq!(view.proj_points, 0);
}
