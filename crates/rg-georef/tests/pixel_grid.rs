#![cfg(feature = "pixel-grid")]

use cogzilla_raster::Affine2D;
use rg_core::{SampleType, SourceId};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_format::{
    BlockSpec, Directory, EdgeBlocks, IndexedRaster, PlanarConfig, SourceIndex,
};
use rg_georef::{
    InputBinding, PixelCamera, PlanError, TargetCamera, TargetGrid, pixel_decimation,
    rescale_pixel, resolve_common_grid, resolve_pixel_grid,
};
use std::collections::BTreeMap;

fn pixel_indexed_source(w: u32, h: u32, tw: u32, th: u32) -> SourceIndex {
    let ifd = IfdMetaBuilder::new(w, h)
        .tile_size(tw, th)
        .sample_type(SampleType::Uint8)
        .bands(1)
        .build();
    let spec = BlockSpec::from_ifd(&ifd, 0, None);
    let raster = IndexedRaster::new(
        w,
        h,
        spec,
        EdgeBlocks::Padded,
        None,
        Directory::Regular {
            offset: 0,
            stride: tw * th,
        },
    )
    .expect("valid indexed pixel raster");
    SourceIndex::Indexed(Box::new(raster))
}

fn ungeoref_multi_ifd_tiff() -> SourceIndex {
    let ifd0 = IfdMetaBuilder::new(100, 80)
        .tile_size(32, 32)
        .sample_type(SampleType::Uint8)
        .bands(1)
        .planar(PlanarConfig::Chunky)
        .build();
    let ifd1 = IfdMetaBuilder::new(50, 40)
        .tile_size(32, 32)
        .sample_type(SampleType::Uint8)
        .bands(1)
        .planar(PlanarConfig::Chunky)
        .build();
    let cog = CogIndexBuilder::from_ifds(vec![ifd0, ifd1]).build();
    SourceIndex::from(cog)
}

fn geo_tiff(w: u32, h: u32) -> SourceIndex {
    let affine = Affine2D {
        a: 10.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -10.0,
        f: f64::from(h) * 10.0,
    };
    let ifd0 = IfdMetaBuilder::new(w, h)
        .tile_size(32, 32)
        .sample_type(SampleType::Uint8)
        .bands(1)
        .pixel_to_crs(affine)
        .planar(PlanarConfig::Chunky)
        .build();
    let cog = CogIndexBuilder::from_ifd(ifd0).epsg(3857).build();
    SourceIndex::from(cog)
}

#[test]
fn pixel_camera_validation_and_mapping() {
    let valid = PixelCamera {
        bounds: [10.5, 20.25, 110.5, 70.25],
        width: 50,
        height: 100,
    };
    assert!(valid.validate().is_ok());
    // Anisotropic resolution: sx = 2.0, sy = 0.5 -> target_scale = 0.5
    assert_eq!(valid.resolution(), [2.0, 0.5]);
    assert_eq!(valid.target_scale(), 0.5);

    let [u, v] = valid.screen_to_source(0.0, 0.0);
    assert!((u - 11.5).abs() < 1e-12);
    assert!((v - 20.5).abs() < 1e-12);
    let [sx, sy] = valid.source_to_screen(u, v);
    assert!(sx.abs() < 1e-12);
    assert!(sy.abs() < 1e-12);

    let target: TargetCamera = valid.into();
    assert_eq!(target.grid, TargetGrid::PixelGrid2D);
    assert_eq!(target.bounds, valid.bounds);

    // Empty, inverted, and non-finite rectangles must never report intersection.
    let unit_cam = PixelCamera {
        bounds: [0.0, 0.0, 20.0, 20.0],
        width: 20,
        height: 20,
    };
    assert_eq!(unit_cam.intersects([5.0, 5.0, 10.0, 10.0]).unwrap(), true);
    assert_eq!(unit_cam.intersects([5.0, 5.0, 5.0, 10.0]).unwrap(), false);
    assert_eq!(unit_cam.intersects([5.0, 10.0, 10.0, 10.0]).unwrap(), false);
    assert_eq!(unit_cam.intersects([10.0, 5.0, 5.0, 10.0]).unwrap(), false);
    assert_eq!(
        unit_cam.intersects([f64::NAN, 5.0, 10.0, 10.0]).unwrap(),
        false
    );

    // Invalid cameras must be rejected.
    for bad in [
        PixelCamera { bounds: [10.0, 0.0, 10.0, 10.0], width: 10, height: 10 },
        PixelCamera { bounds: [12.0, 0.0, 10.0, 10.0], width: 10, height: 10 },
        PixelCamera { bounds: [0.0, 10.0, 10.0, 10.0], width: 10, height: 10 },
        PixelCamera { bounds: [0.0, 12.0, 10.0, 10.0], width: 10, height: 10 },
        PixelCamera { bounds: [f64::NAN, 0.0, 10.0, 10.0], width: 10, height: 10 },
        PixelCamera { bounds: [0.0, 0.0, f64::INFINITY, 10.0], width: 10, height: 10 },
        PixelCamera { bounds: [0.0, 0.0, 10.0, 10.0], width: 0, height: 10 },
        PixelCamera { bounds: [0.0, 0.0, 10.0, 10.0], width: 10, height: 0 },
    ] {
        assert!(matches!(bad.validate(), Err(PlanError::InvalidCamera)));
    }
}

#[test]
fn rescale_pixel_exact_boundaries() {
    assert_eq!(rescale_pixel(0.0, 101, 51), 0.0);
    assert_eq!(rescale_pixel(101.0, 101, 51), 51.0);
    assert_eq!(rescale_pixel(51.0, 51, 101), 101.0);
    let almost = rescale_pixel(101.0_f64.next_down(), 101, 51);
    assert!(almost < 51.0);
}

#[test]
fn resolve_pixel_grid_accepts_pixel_and_single_source_tiff_and_rejects_mixed() {
    let mut sources = BTreeMap::new();
    let s_pix_a = SourceId(1);
    let s_pix_b = SourceId(2);
    let s_geo = SourceId(3);
    let s_ungeo = SourceId(4);

    sources.insert(s_pix_a, pixel_indexed_source(64, 64, 32, 32));
    sources.insert(s_pix_b, pixel_indexed_source(64, 64, 32, 32));
    sources.insert(s_geo, geo_tiff(64, 64));
    sources.insert(s_ungeo, ungeoref_multi_ifd_tiff());

    // Multi-source PixelGrid2D with matching GridRegistration::Pixel succeeds.
    let level = resolve_pixel_grid(
        &sources,
        &[InputBinding::auto(s_pix_a, 0), InputBinding::auto(s_pix_b, 0)],
        0,
    )
    .expect("matching pixel sources resolve");
    assert_eq!(level.bindings.len(), 2);

    // Geographic resolver MUST still reject pixel sources without geo_transform.
    assert!(resolve_common_grid(&sources, &[InputBinding::auto(s_pix_a, 0)], 0).is_err());

    // Mixing a pixel source with a geographic source MUST fail.
    assert!(
        resolve_pixel_grid(
            &sources,
            &[InputBinding::auto(s_pix_a, 0), InputBinding::auto(s_geo, 0)],
            0,
        )
        .is_err()
    );

    // Single-source ungeoreferenced multi-IFD TIFF explicitly requested as PixelGrid2D succeeds.
    let l0 = resolve_pixel_grid(&sources, &[InputBinding::auto(s_ungeo, 0)], 0).unwrap();
    let l1 = resolve_pixel_grid(&sources, &[InputBinding::auto(s_ungeo, 0)], 1).unwrap();
    assert_eq!(l0.bindings[0].ifd, 0);
    assert_eq!(l1.bindings[0].ifd, 1);
    assert_eq!(pixel_decimation(&sources[&s_ungeo], 0), Some(1.0));
    assert_eq!(pixel_decimation(&sources[&s_ungeo], 1), Some(2.0));
}
