//! Rigorous synthetic test & measurement suite for:
//! 1. Odd-dimension overview pyramids (`1005 -> 503 -> 252 -> 126` and ArcticDEM-like
//!    `10020 -> 5010 -> 2505 -> 1253 -> 627`) across Native Mesh and Screen Patches.
//! 2. `PixelIsPoint` (`GTRasterTypeGeoKey = 2`) vs `PixelIsArea` (`1`) single-band and
//!    multi-band registration, including aligned Point/Area acceptance and unaligned `GridMismatch`.
//! 3. Edge tiles on odd-dimension overviews (`2505x2505` with `512x512` tiles -> `457x457` corner).

mod grid_regressions;
pub(crate) mod shader;

use super::*;
use pure_proj::CrsModel;
use rg_core::Affine2D;
use rg_core::{PixelFormat, Rect};
use rg_exec::{Config, ExecError, NativeQuerySpec, OutputSpec};
use rg_expr::{Expr, Program};
use rg_format::{CogIndex, parse_cog};
use rg_kernel::ResampleMode;
use rg_plan::{
    Camera3857, InputBinding, MeshLevel, NativeTileSpec, Plan, PlanError, ReprojTarget,
    ResolvedBinding, plan_native_view, resolve_common_grid,
};
use rg_testkit::geotiff::{GeoTiffWriteOptions, encode_geotiff_f32_with_options};

/// Decode a little-endian R32UI output word as a `(value, validity)` pair.
fn texel(word: &[u8]) -> (f32, f32) {
    match rg_core::r32ui::decode(u32::from_le_bytes(word.try_into().unwrap())) {
        Some(value) => (value, 1.),
        None => (0., 0.),
    }
}

/// `[x, y, u, v]`: the df64 world position the shader reconstructs
/// (`origin + off_hi + off_lo`) and the tile-local pixel-edge coordinates.
fn world(m: &rg_plan::TileMesh, i: u16) -> [f64; 4] {
    let v = m.vertices[usize::from(i)];
    let [dx, dy] = v.offset();
    [
        m.origin[0] + dx,
        m.origin[1] + dy,
        f64::from(v.px[0]),
        f64::from(v.px[1]),
    ]
}

/// Patch `GTRasterTypeGeoKey` (1025) in a Classic little-endian GeoTIFF's IFD0.
fn patch_raster_type_geokey(file: &mut Vec<u8>, raster_type: u16) {
    assert_eq!(&file[0..2], b"II", "expected little-endian TIFF");
    let ifd0 = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(file[ifd0..ifd0 + 2].try_into().unwrap()) as usize;
    for i in 0..count {
        let entry = ifd0 + 2 + i * 12;
        let tag = u16::from_le_bytes(file[entry..entry + 2].try_into().unwrap());
        if tag == 34735 {
            // GeoKeyDirectoryTag (array of SHORTs)
            let n_shorts =
                u32::from_le_bytes(file[entry + 4..entry + 8].try_into().unwrap()) as usize;
            let offset =
                u32::from_le_bytes(file[entry + 8..entry + 12].try_into().unwrap()) as usize;
            assert!(n_shorts >= 4);
            let num_keys =
                u16::from_le_bytes(file[offset + 6..offset + 8].try_into().unwrap()) as usize;
            for k in 0..num_keys {
                let ko = offset + 8 + k * 8;
                let key_id = u16::from_le_bytes(file[ko..ko + 2].try_into().unwrap());
                if key_id == 1025 {
                    file[ko + 2..ko + 4].copy_from_slice(&0u16.to_le_bytes());
                    file[ko + 4..ko + 6].copy_from_slice(&1u16.to_le_bytes());
                    file[ko + 6..ko + 8].copy_from_slice(&raster_type.to_le_bytes());
                    return;
                }
            }
            // Key 1025 absent: append a new GeoKeyDirectoryTag with key 1025 inserted in sorted order.
            let mut shorts: Vec<u16> = (0..n_shorts)
                .map(|j| {
                    u16::from_le_bytes(file[offset + j * 2..offset + j * 2 + 2].try_into().unwrap())
                })
                .collect();
            let mut entries: Vec<[u16; 4]> = shorts[4..]
                .chunks_exact(4)
                .map(|c| [c[0], c[1], c[2], c[3]])
                .collect();
            entries.push([1025, 0, 1, raster_type]);
            entries.sort_by_key(|e| e[0]);
            shorts.truncate(4);
            shorts[3] = entries.len() as u16;
            for e in entries {
                shorts.extend_from_slice(&e);
            }
            let new_off = file.len() as u32;
            for s in &shorts {
                file.extend_from_slice(&s.to_le_bytes());
            }
            file[entry + 4..entry + 8].copy_from_slice(&(shorts.len() as u32).to_le_bytes());
            file[entry + 8..entry + 12].copy_from_slice(&new_off.to_le_bytes());
            return;
        }
    }
    panic!("GeoKeyDirectoryTag (34735) not found in IFD0");
}

/// Build an f32 tiled GeoTIFF with optional overviews and explicit `GTRasterTypeGeoKey` (1=Area, 2=Point).
/// Note: `raw_bbox` is passed to the GeoTIFF writer as `[min_x, min_y, max_x, max_y]`, which writes
/// tiepoint `(0, 0) -> (min_x, max_y)` and pixel scale `((max_x - min_x)/w, (max_y - min_y)/h)`.
/// When `raster_type == 2` (`PixelIsPoint`), the TIFF parser interprets that tiepoint as the CENTER
/// of pixel `(0, 0)` and shifts the normalized pixel-edge origin by `(-0.5 * sx, +0.5 * sy)`.
fn synth_step_cog(
    width: u32,
    height: u32,
    tile_size: u32,
    raw_bbox: [f64; 4],
    epsg: u16,
    overviews: bool,
    raster_type: u16,
    step_x_frac: f64,
) -> Vec<u8> {
    let mut raw = Vec::with_capacity((width as usize) * (height as usize) * 4);
    let step_col = (width as f64 * step_x_frac) as u32;
    for y in 0..height {
        for x in 0..width {
            // Sharp step feature at `step_col` plus subtle unique gradient for exact pixel identity.
            let v = if x < step_col {
                100.0 + (x as f32) * 0.01 + (y as f32) * 0.001
            } else {
                900.0 + (x as f32) * 0.01 + (y as f32) * 0.001
            };
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let opts = GeoTiffWriteOptions {
        tile_size: Some(tile_size),
        overviews,
        ..Default::default()
    };
    let mut bytes =
        encode_geotiff_f32_with_options(width, height, &raw, raw_bbox, epsg, false, opts).to_vec();
    if raster_type != 1 {
        patch_raster_type_geokey(&mut bytes, raster_type);
    }
    bytes
}

/// Build a synthetic `CogIndex` pyramid modeling 10m ArcticDEM (`10020x10020 -> 5010 -> 2505 -> 1253 -> 627`)
/// in EPSG:3413 with 512x512 tiles, using the exact affine rules of the `rg-testkit` writer.
fn synthetic_arcticdem_10020_index(raster_type: u16) -> CogIndex {
    let base_bytes = synth_step_cog(
        64,
        64,
        64,
        [900_000.0, -700_000.0, 1_000_200.0, -599_800.0],
        3413,
        false,
        raster_type,
        0.5,
    );
    let mut cog = parse_cog(&base_bytes).unwrap();
    let base_scale = 10.0; // 10m ArcticDEM
    let (mut c0, mut f0) = (900_000.0, -599_800.0);
    if raster_type == 2 {
        c0 -= 0.5 * base_scale;
        f0 += 0.5 * base_scale;
    }
    let base_aff = Affine2D {
        a: base_scale,
        b: 0.0,
        c: c0,
        d: 0.0,
        e: -base_scale,
        f: f0,
    };
    let template = cog.ifds[0].clone();
    let dims: &[(u32, u32)] = &[
        (10020, 10020),
        (5010, 5010),
        (2505, 2505),
        (1253, 1253),
        (627, 627),
    ];
    let mut ifds = Vec::with_capacity(dims.len());
    for &(w, h) in dims {
        let mut ifd = template.clone();
        ifd.width = w;
        ifd.height = h;
        ifd.tile_width = 512;
        ifd.tile_height = 512;
        ifd.tiles_across = w.div_ceil(512);
        ifd.tiles_down = h.div_ceil(512);
        let n_tiles = (ifd.tiles_across * ifd.tiles_down) as usize;
        ifd.tile_offsets = vec![4096; n_tiles].into();
        ifd.tile_byte_counts = vec![1024; n_tiles].into();
        let sx = 10020.0 / f64::from(w);
        let sy = 10020.0 / f64::from(h);
        ifd.pixel_to_crs = Affine2D {
            a: base_aff.a * sx,
            b: base_aff.b * sy,
            c: base_aff.c,
            d: base_aff.d * sx,
            e: base_aff.e * sy,
            f: base_aff.f,
        };
        ifd.crs_to_pixel = ifd.pixel_to_crs.invert().unwrap();
        ifds.push(ifd);
    }
    cog.ifds = ifds.into();
    cog
}

/// Spacing of adjacent f64 values at this world-coordinate magnitude, in meters.
fn world_ulp(meters: f64) -> f64 {
    meters.abs().next_up() - meters.abs()
}

/// Bound on rounding an origin-relative offset to the 48-bit hi + lo pair.
/// Regular tiles share world-lattice anchor origins, so offsets span up to
/// tens of tiles rather than half a tile.
fn packing_ulp(offset: f64) -> f64 {
    offset.abs() * 2f64.powi(-48)
}

/// Measure the max outer-edge CRS error (in meters and IFD0 pixels) between Native Mesh tiles
/// of coarse underlay vs fine level on an odd pyramid.
fn measure_native_mesh_outer_edge_error(
    cog: &CogIndex,
    cam: Camera3857,
) -> (u16, Option<u16>, f64, f64) {
    let sources = BTreeMap::from([(SourceId(1), cog.clone().into())]);
    let view = plan_native_view(&sources, &[InputBinding::auto(SourceId(1), 0)], cam).unwrap();
    let ifd0 = &cog.ifds[0];
    let src_crs = rg_georef::crs_from_geo_keys(&cog.geo_keys).unwrap();
    let px_size_m = ifd0.pixel_to_crs.a.hypot(ifd0.pixel_to_crs.d);

    let (x_tl, y_tl) = ifd0.pixel_to_crs.forward(0.0, 0.0);
    let (x_br, y_br) = ifd0
        .pixel_to_crs
        .forward(f64::from(ifd0.width), f64::from(ifd0.height));
    let expected_tl = src_crs
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(x_tl, y_tl)
        .ok()
        .unwrap();
    let expected_br = src_crs
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(x_br, y_br)
        .ok()
        .unwrap();

    let mut max_err_m = 0.0f64;
    let mut underlay_ifd = None;
    let mut checked = 0;
    let mut coarse = BTreeMap::new();
    let mut shared = 0;
    for m in &view.tiles {
        let origin = m.origin;
        if m.level == MeshLevel::Underlay {
            underlay_ifd = Some(m.tile.primary_ifd);
        }
        let ifd = &cog.ifds[usize::from(m.tile.primary_ifd)];
        let r = m.tile.valid_rect;
        for vertex in &m.vertices {
            let (hi, lo) = (vertex.off_hi, vertex.off_lo);
            let u_global = f64::from(r.x0) + f64::from(vertex.px[0]);
            let v_global = f64::from(r.y0) + f64::from(vertex.px[1]);
            let fraction = [
                (u_global / f64::from(ifd.width)).to_bits(),
                (v_global / f64::from(ifd.height)).to_bits(),
            ];
            // Reconstruct the packed world coordinates in f64.
            let [wx, wy]: [f64; 2] = std::array::from_fn(|axis| {
                origin[axis] + (f64::from(hi[axis]) + f64::from(lo[axis]))
            });
            let offset: [f64; 2] =
                std::array::from_fn(|axis| f64::from(hi[axis]) + f64::from(lo[axis]));
            if m.level == MeshLevel::Underlay {
                coarse.insert(fraction, ([wx, wy], offset));
            } else if let Some((other, other_offset)) = coarse.get(&fraction) {
                // Each tile rounds its own offset residual to f32. Budget one
                // world-coordinate ULP plus the packing bound per reconstruction.
                for (axis, fine) in [wx, wy].into_iter().enumerate() {
                    let error = (fine - other[axis]).abs();
                    let limit = 2. * world_ulp(other[axis])
                        + packing_ulp(offset[axis])
                        + packing_ulp(other_offset[axis]);
                    assert!(
                        error <= limit,
                        "shared vertex at ({u_global}, {v_global}) axis {axis}: {error:e} m exceeds {limit:e} m"
                    );
                }
                shared += 1;
            }
            let expected = if u_global == 0. && v_global == 0. {
                expected_tl
            } else if u_global == f64::from(ifd.width) && v_global == f64::from(ifd.height) {
                expected_br
            } else {
                continue;
            };
            max_err_m = max_err_m.max((wx - expected.0).hypot(wy - expected.1));
            // Replay TwoSum with the camera at the independently projected corner.
            // The polar mesh uses a direct Mercator formula, so even before packing
            // its coordinate can differ from transform_point by a few f64 ULPs.
            for (axis, world) in [expected.0, expected.1].into_iter().enumerate() {
                let relative = shader::df64_relative(origin[axis] - world, hi[axis], lo[axis]);
                // The packed offset and the camera-relative origin split each
                // keep a 48-bit significand of about the same magnitude.
                let limit = 4. * world_ulp(world) + 2. * packing_ulp(offset[axis]);
                assert!(
                    f64::from(relative).abs() <= limit,
                    "centered corner at ({u_global}, {v_global}) axis {axis}: {relative:e} m exceeds ±{limit:e} m"
                );
            }
            checked += 1;
        }
    }
    if underlay_ifd.is_some() {
        assert!(shared >= 2, "missing cross-level vertex comparisons");
    }
    assert!(checked > 0, "camera missed all measured corners");
    (
        view.resolved_ifd,
        underlay_ifd,
        max_err_m,
        max_err_m / px_size_m,
    )
}

#[test]
fn odd_pyramid_1005_native_and_screen_exact_crs_alignment() {
    // 1005x1005 in EPSG:3857 with 10m pixels -> exact extent [10000, 20050] x [50000, 60050].
    let bbox = [10_000.0, 50_000.0, 20_050.0, 60_050.0];
    let bytes = synth_step_cog(1005, 1005, 128, bbox, 3857, true, 1, 0.5);
    let cog = parse_cog(&bytes).unwrap();
    let dims: Vec<(u32, u32)> = cog.ifds.iter().map(|d| (d.width, d.height)).collect();
    assert_eq!(dims, vec![(1005, 1005), (503, 503), (252, 252), (126, 126)]);

    // 1. Verify exact outer pixel-edge CRS extent across every overview IFD vs IFD0.
    let ifd0 = &cog.ifds[0];
    let (x0_0, y0_0) = ifd0.pixel_to_crs.forward(0.0, 0.0);
    let (x1_0, y1_0) = ifd0.pixel_to_crs.forward(1005.0, 1005.0);
    for (idx, ifd) in cog.ifds.iter().enumerate() {
        let (x0, y0) = ifd.pixel_to_crs.forward(0.0, 0.0);
        let (x1, y1) = ifd
            .pixel_to_crs
            .forward(f64::from(ifd.width), f64::from(ifd.height));
        let err_tl = (x0 - x0_0).hypot(y0 - y0_0);
        let err_br = (x1 - x1_0).hypot(y1 - y1_0);
        assert!(
            err_tl <= 1e-9 && err_br <= 1e-9,
            "IFD {idx} ({}x{}) outer extent mismatch: tl={err_tl}m br={err_br}m",
            ifd.width,
            ifd.height
        );
    }

    // 2. Verify Native Mesh coarse-underlay-to-fine alignment across every level transition.
    for (res, expected_fine) in [(10.0f64, 0u16), (20.0, 1), (40.0, 2), (80.0, 3)] {
        let cam = Camera3857 {
            bounds: [9_500.0, 49_500.0, 20_550.0, 60_550.0],
            width: ((20_550.0 - 9_500.0) / res).round() as u32,
            height: ((60_550.0 - 49_500.0) / res).round() as u32,
        };
        let (fine, underlay, err_m, err_px) = measure_native_mesh_outer_edge_error(&cog, cam);
        assert_eq!(
            fine, expected_fine,
            "expected IFD {expected_fine} at res={res}"
        );
        assert!(
            err_px <= 1e-4,
            "odd 1005 pyramid native mesh corner error too high at fine={fine}, underlay={underlay:?}: {err_m:.6}m ({err_px:.6} IFD0 px)"
        );
    }

    // 3. Verify Screen Patches exact edge-pixel inclusion at right edge (u = 1004.9999999)
    //    and strict footprint clipping in bilinear outside [0, 1005) (u = -0.25, u = 1005.25).
    let mut net = SimNet::new(7, 512, 4096);
    net.add_source(SourceId(1), bytes, "v1");
    let mut engine = Engine::new(Config::default());
    // Sample 4 destination pixels whose centers land at source u = [-0.25, 0.25, 1004.9999999, 1005.25].
    // Test right-edge nearest-neighbor precision: 2x1 window at x = [20049.999999, 20050.0] -> u = 1004.99999995.
    let dst_near = Affine2D::from_gdal([20_049.999_999, 0.000_001, 0.0, 60_045.0, 0.0, -10.0]);
    let (out_near, _) = net
        .run_query(
            &mut engine,
            QuerySpec {
                inputs: vec![InputBinding::fixed(SourceId(1), 0, 0)],
                window: Rect::new(0, 0, 1, 1),
                reproj: Some(ReprojTarget {
                    dst_crs: CrsModel::WEB_MERCATOR,
                    dst_pixel_to_crs: dst_near,
                    width: 1,
                    height: 1,
                    patch_size: 16,
                    resample_halo: 0,
                }),
                resample: ResampleMode::Nearest,
                program: Program::compile(&Expr::band(0)).unwrap(),
                output: OutputSpec {
                    format: PixelFormat::R32ui,
                    ramp: None,
                    histogram: None,
                },
            },
        )
        .unwrap();
    let valid_near = texel(&out_near[0..4]).1;
    assert_eq!(
        valid_near, 1.0,
        "Screen Patches Nearest dropped in-bounds right-edge pixel at u=1004.99999995!"
    );

    // Test bilinear strict footprint clipping at u = -0.25 and u = 1005.25 (must be invalid/transparent!).
    let dst_oob = Affine2D::from_gdal([9_995.0, 5.0, 0.0, 60_045.0, 0.0, -10.0]);
    // px=0 -> dx=0.5 -> cx=9997.5 -> u = -0.25 (OUTSIDE!)
    // px=1 -> dx=1.5 -> cx=10002.5 -> u = +0.25 (INSIDE!)
    let (out_bilin, _) = net
        .run_query(
            &mut engine,
            QuerySpec {
                inputs: vec![InputBinding::fixed(SourceId(1), 0, 0)],
                window: Rect::new(0, 0, 2, 1),
                reproj: Some(ReprojTarget {
                    dst_crs: CrsModel::WEB_MERCATOR,
                    dst_pixel_to_crs: dst_oob,
                    width: 2,
                    height: 1,
                    patch_size: 16,
                    resample_halo: 1,
                }),
                resample: ResampleMode::Bilinear,
                program: Program::compile(&Expr::band(0)).unwrap(),
                output: OutputSpec {
                    format: PixelFormat::R32ui,
                    ramp: None,
                    histogram: None,
                },
            },
        )
        .unwrap();
    let valid_oob = texel(&out_bilin[0..4]).1;
    let valid_in = texel(&out_bilin[4..8]).1;
    assert_eq!(
        valid_oob, 0.0,
        "Screen Patches Bilinear painted outside raster footprint at u=-0.25!"
    );
    assert_eq!(
        valid_in, 1.0,
        "In-bounds bilinear pixel at u=+0.25 must be valid"
    );
}

#[test]
fn odd_pyramid_10020_arcticdem_overview_and_corner_tile_2505() {
    for raster_type in [1u16, 2u16] {
        let cog = synthetic_arcticdem_10020_index(raster_type);
        let src_crs = rg_georef::crs_from_geo_keys(&cog.geo_keys).unwrap();
        let ifd0 = &cog.ifds[0];
        let (x0, y0) = ifd0.pixel_to_crs.forward(0.0, 0.0);
        let (x1, y1) = ifd0.pixel_to_crs.forward(10020.0, 10020.0);
        let tl = src_crs
            .transformer_to(&CrsModel::WEB_MERCATOR)
            .point(x0, y0)
            .ok()
            .unwrap();
        let br = src_crs
            .transformer_to(&CrsModel::WEB_MERCATOR)
            .point(x1, y1)
            .ok()
            .unwrap();
        let (min_x, max_x) = (tl.0.min(br.0), tl.0.max(br.0));
        let (min_y, max_y) = (tl.1.min(br.1), tl.1.max(br.1));
        let pad = (max_x - min_x) * 0.05;
        let full_bounds = [min_x - pad, min_y - pad, max_x + pad, max_y + pad];

        // Check corner tile dimensions on odd overviews: 2505 -> 457, 1253 -> 229, 627 -> 115.
        for &(ifd_idx, expected_corner) in &[(2u16, 457u32), (3, 229), (4, 115)] {
            let ifd = &cog.ifds[usize::from(ifd_idx)];
            let last_tx = ifd.tiles_across - 1;
            let last_ty = ifd.tiles_down - 1;
            let corner_w = ifd.width - last_tx * ifd.tile_width;
            let corner_h = ifd.height - last_ty * ifd.tile_height;
            assert_eq!(
                (corner_w, corner_h),
                (expected_corner, expected_corner),
                "IFD {ifd_idx} corner size mismatch"
            );
        }

        // Plan native view at coarse resolution hitting IFD 2 (2505x2505) with IFD 3 (1253x1253) underlay.
        let cam = Camera3857 {
            bounds: full_bounds,
            width: 512,
            height: 512,
        };
        let (fine, underlay, err_m, err_px) = measure_native_mesh_outer_edge_error(&cog, cam);
        assert!(
            err_px <= 1e-4,
            "10020 ArcticDEM (raster_type={raster_type}) fine={fine} underlay={underlay:?} corner error {err_m:.6}m ({err_px:.6} IFD0 px)"
        );
    }
}

#[test]
fn pixel_is_point_vs_area_single_and_multiband_registration() {
    // Base grid: 64x64, 10m pixels, pixel-edge extent [1000, 1640] x [2000, 2640] in EPSG:3857.
    // Area (GTRasterTypeGeoKey = 1): tiepoint (0,0) = (1000, 2640) -> pixel (0,0) center = (1005, 2635).
    let area_bytes = synth_step_cog(
        64,
        64,
        32,
        [1000.0, 2000.0, 1640.0, 2640.0],
        3857,
        false,
        1,
        0.5,
    );
    // Point aligned (GTRasterTypeGeoKey = 2): tiepoint (0,0) = (1005, 2635) -> normalized pixel-edge = [1000, 1640] x [2000, 2640]!
    let point_aligned_bytes = synth_step_cog(
        64,
        64,
        32,
        [1005.0, 1995.0, 1645.0, 2635.0],
        3857,
        false,
        2,
        0.5,
    );
    // Point unaligned (GTRasterTypeGeoKey = 2): same raw tiepoint (1000, 2640) -> shifted by (-5m, +5m) = 0.5 pixel!
    let point_unaligned_bytes = synth_step_cog(
        64,
        64,
        32,
        [1000.0, 2000.0, 1640.0, 2640.0],
        3857,
        false,
        2,
        0.5,
    );

    let area_cog = parse_cog(&area_bytes).unwrap();
    let point_aligned_cog = parse_cog(&point_aligned_bytes).unwrap();
    let point_unaligned_cog = parse_cog(&point_unaligned_bytes).unwrap();

    assert_eq!(area_cog.geo_keys.raster_type, Some(1));
    assert_eq!(point_aligned_cog.geo_keys.raster_type, Some(2));
    assert_eq!(point_unaligned_cog.geo_keys.raster_type, Some(2));

    // Verify exact pixel-center CRS mapping: pixel (0,0) center is (0.5, 0.5).
    let area_c0 = area_cog.ifds[0].pixel_to_crs.forward(0.5, 0.5);
    let pt_aligned_c0 = point_aligned_cog.ifds[0].pixel_to_crs.forward(0.5, 0.5);
    let pt_unaligned_c0 = point_unaligned_cog.ifds[0].pixel_to_crs.forward(0.5, 0.5);
    assert!((area_c0.0 - 1005.0).abs() < 1e-9 && (area_c0.1 - 2635.0).abs() < 1e-9);
    assert!((pt_aligned_c0.0 - 1005.0).abs() < 1e-9 && (pt_aligned_c0.1 - 2635.0).abs() < 1e-9);
    assert!((pt_unaligned_c0.0 - 1000.0).abs() < 1e-9 && (pt_unaligned_c0.1 - 2640.0).abs() < 1e-9);

    let inputs = vec![
        InputBinding::auto(SourceId(0), 0),
        InputBinding::auto(SourceId(1), 0),
    ];

    // Case A: Coincident pixel-edge grid (Area + half-pixel-shifted Point) MUST BE ACCEPTED!
    let aligned_sources = BTreeMap::from([
        (SourceId(0), area_cog.clone().into()),
        (SourceId(1), point_aligned_cog.clone().into()),
    ]);
    let level = resolve_common_grid(&aligned_sources, &inputs, 0).expect(
        "half-pixel-shifted PixelIsPoint matching PixelIsArea pixel-edge grid must be accepted!",
    );
    assert_eq!(level.bindings.len(), 2);

    // Also verify plan_native_view accepts the aligned Point + Area pair cleanly.
    let cam = Camera3857 {
        bounds: [1000.0, 2000.0, 1640.0, 2640.0],
        width: 64,
        height: 64,
    };
    let view = plan_native_view(&aligned_sources, &inputs, cam)
        .expect("plan_native_view must accept aligned Point + Area pair");
    assert_eq!(view.resolved_ifd, 0);
    assert_eq!(view.tiles.len(), 4);

    // Case B: Unaligned Point + Area (same raw tiepoint -> 0.5px shift) MUST return GridMismatch!
    let unaligned_sources = BTreeMap::from([
        (SourceId(0), area_cog.clone().into()),
        (SourceId(1), point_unaligned_cog.clone().into()),
    ]);
    assert!(
        matches!(
            resolve_common_grid(&unaligned_sources, &inputs, 0),
            Err(PlanError::GridMismatch { .. })
        ),
        "unaligned Point vs Area must return GridMismatch in resolve_common_grid"
    );
    assert!(
        matches!(
            plan_native_view(&unaligned_sources, &inputs, cam),
            Err(PlanError::GridMismatch { .. })
        ),
        "unaligned Point vs Area must return GridMismatch in plan_native_view"
    );

    // Plan::build (row path) must also reject unaligned Point vs Area instead of silently combining them!
    let fixed_inputs = [SourceId(0), SourceId(1)].map(|source| ResolvedBinding {
        source,
        band: 0,
        ifd: 0,
    });
    assert!(
        matches!(
            Plan::build(
                &unaligned_sources,
                &fixed_inputs,
                Rect::new(0, 0, 64, 64),
                16,
                4 << 20
            ),
            Err(PlanError::GridMismatch { .. })
        ),
        "Plan::build must reject unaligned Point vs Area with GridMismatch"
    );

    // Case C: Invalid GTRasterTypeGeoKey = 3 must return GridMismatch!
    let mut bad_bytes = area_bytes.clone();
    patch_raster_type_geokey(&mut bad_bytes, 3);
    let bad_cog = parse_cog(&bad_bytes).unwrap();
    let bad_sources = BTreeMap::from([
        (SourceId(0), area_cog.into()),
        (SourceId(1), bad_cog.into()),
    ]);
    assert!(
        matches!(
            resolve_common_grid(&bad_sources, &inputs, 0),
            Err(PlanError::GridMismatch { .. })
        ),
        "unknown GTRasterTypeGeoKey=3 must return GridMismatch"
    );
}

#[test]
fn odd_overview_2505_edge_tile_457_native_and_screen_execution() {
    // 2505x2505 with 512x512 tiles -> 5x5 tiles, bottom-right corner (4, 4) is 457x457.
    let bbox = [0.0, 0.0, 25_050.0, 25_050.0];
    let bytes = synth_step_cog(2505, 2505, 512, bbox, 3857, false, 1, 0.9);
    let cog = parse_cog(&bytes).unwrap();
    let ifd0 = &cog.ifds[0];
    assert_eq!((ifd0.tiles_across, ifd0.tiles_down), (5, 5));
    let corner_rect = Rect::new(4 * 512, 4 * 512, 2505, 2505);
    assert_eq!((corner_rect.width(), corner_rect.height()), (457, 457));

    // Execute Native path on the 457x457 corner tile.
    let mut net = SimNet::new(123, 4096, 65536);
    net.add_source(SourceId(0), bytes.clone(), "v1");
    let mut engine = Engine::new(Config::default());
    let spec = NativeQuerySpec {
        tiles: vec![NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 4,
            ty: 4,
            valid_rect: corner_rect,
        }],
        inputs: vec![InputBinding::auto(SourceId(0), 0)],
        program: Program::compile(&Expr::band(0)).unwrap(),
        output_format: PixelFormat::R32ui,
        have: vec![],
        band_rows: 64,
    };
    engine.submit_native(spec);
    let mut out = Vec::new();
    let stats = net
        .drive(&mut engine, |e, action| {
            let Action::NativeStrip {
                tile_w,
                tile_h,
                data,
                token,
                ..
            } = action
            else {
                panic!("unexpected action {action:?}");
            };
            assert_eq!((tile_w, tile_h), (457, 457));
            out.extend_from_slice(&data);
            e.release(token);
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.native.rows, 457);
    assert_eq!(out.len(), 457 * 457 * 4);
    // Verify bottom-right-most valid pixel (2504, 2504) matches exact formula.
    let last_px_off = (456 * 457 + 456) * 4;
    let (val, mask) = texel(&out[last_px_off..last_px_off + 4]);
    let expected = 900.0 + 2504.0 * 0.01 + 2504.0 * 0.001;
    assert_eq!(mask, 1.0);
    assert!(
        (val - expected).abs() < 1e-3,
        "corner pixel mismatch: got {val}, expected {expected}"
    );

    // Verify invalid band returns PlanError::InvalidBand cleanly in Screen Patches (no panic/trap!).
    let mut engine2 = Engine::new(Config::default());
    engine2.register_source_index(SourceId(0), cog);
    let err = Plan::build_reprojected(
        &BTreeMap::from([(SourceId(0), parse_cog(&bytes).unwrap().into())]),
        &[InputBinding::fixed(SourceId(0), 0, 1)],
        &ReprojTarget {
            dst_crs: CrsModel::WEB_MERCATOR,
            dst_pixel_to_crs: Affine2D::from_gdal([0.0, 10.0, 0.0, 25_050.0, 0.0, -10.0]),
            width: 16,
            height: 16,
            patch_size: 16,
            resample_halo: 0,
        },
        4 << 20,
    );
    assert!(
        matches!(err, Err(PlanError::InvalidBand(SourceId(0), 0, 1))),
        "expected PlanError::InvalidBand, got {err:?}"
    );
    // Also verify ExecError::poll_code() for GridMismatch vs other errors.
    let gm = ExecError::Plan(PlanError::GridMismatch {
        source_id: SourceId(0),
        primary_ifd: 0,
        reason: "test",
    });
    assert_eq!(gm.poll_code(), -2);
    for budget in [
        PlanError::GpuBudget,
        PlanError::ResidencyOverflow { needed: 2, cap: 1 },
    ] {
        assert_eq!(ExecError::Plan(budget).poll_code(), -5);
    }
    assert_eq!(ExecError::Plan(PlanError::EmptyWindow).poll_code(), -1);
}

#[test]
fn report_alignment_metrics() {
    let bbox_1005 = [10_000.0, 50_000.0, 20_050.0, 60_050.0];
    let bytes_1005 = synth_step_cog(1005, 1005, 128, bbox_1005, 3857, true, 1, 0.5);
    let cog_1005 = parse_cog(&bytes_1005).unwrap();
    let cam_1005 = Camera3857 {
        bounds: [9_500.0, 49_500.0, 20_550.0, 60_550.0],
        width: 552,
        height: 552,
    };
    let (f1, u1, em1, ep1) = measure_native_mesh_outer_edge_error(&cog_1005, cam_1005);

    let cog_10020_area = synthetic_arcticdem_10020_index(1);
    let cog_10020_pt = synthetic_arcticdem_10020_index(2);
    let src_crs = rg_georef::crs_from_geo_keys(&cog_10020_area.geo_keys).unwrap();
    let (x0, y0) = cog_10020_area.ifds[0].pixel_to_crs.forward(0.0, 0.0);
    let (x1, y1) = cog_10020_area.ifds[0]
        .pixel_to_crs
        .forward(10020.0, 10020.0);
    let tl = src_crs
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(x0, y0)
        .ok()
        .unwrap();
    let br = src_crs
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(x1, y1)
        .ok()
        .unwrap();
    let cam_10020 = Camera3857 {
        bounds: [
            tl.0.min(br.0),
            tl.1.min(br.1),
            tl.0.max(br.0),
            tl.1.max(br.1),
        ],
        width: 256,
        height: 256,
    };
    let (f2, u2, em2, ep2) = measure_native_mesh_outer_edge_error(&cog_10020_area, cam_10020);
    let (f3, u3, em3, ep3) = measure_native_mesh_outer_edge_error(&cog_10020_pt, cam_10020);

    eprintln!("=== TRACK #8 ALIGNMENT METRICS ===");
    eprintln!(
        "1005x1005 (3857, Area):   fine={f1} underlay={u1:?} corner_err={em1:.9}m ({ep1:.9} IFD0 px)"
    );
    eprintln!(
        "10020x10020 (3413, Area): fine={f2} underlay={u2:?} corner_err={em2:.9}m ({ep2:.9} IFD0 px)"
    );
    eprintln!(
        "10020x10020 (3413, Pt):   fine={f3} underlay={u3:?} corner_err={em3:.9}m ({ep3:.9} IFD0 px)"
    );
}

/// Replace the writer's scale and tiepoint with a rotated ModelTransformationTag.
fn rotated_fixture(point: bool) -> Vec<u8> {
    let mut bytes = synth_step_cog(
        95,
        75,
        32,
        [0., 0., 95., 75.],
        3857,
        true,
        if point { 2 } else { 1 },
        0.5,
    );
    let (mut c, mut f) = (14_000_000., 7_000_000.);
    if point {
        c += (8. + 3.) * 0.5;
        f += (2. - 3.) * 0.5;
    }
    let matrix: [f64; 16] = [
        8., 3., 0., c, 2., -3., 0., f, 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    let offset = bytes.len() as u32;
    bytes.extend(matrix.into_iter().flat_map(f64::to_le_bytes));
    let ifd = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let n = u16::from_le_bytes(bytes[ifd..ifd + 2].try_into().unwrap()) as usize;
    let entries = &mut bytes[ifd + 2..][..12 * n];
    let tag = |e: &[u8]| u16::from_le_bytes(e[..2].try_into().unwrap());
    let mut sorted: Vec<[u8; 12]> = entries
        .chunks_exact(12)
        .map(|e| e.try_into().unwrap())
        .collect();
    let transform = sorted
        .iter_mut()
        .find(|e| tag(e.as_slice()) == 33550)
        .unwrap();
    transform[..2].copy_from_slice(&34264u16.to_le_bytes());
    transform[4..8].copy_from_slice(&16u32.to_le_bytes());
    transform[8..].copy_from_slice(&offset.to_le_bytes());
    sorted.sort_by_key(|e| tag(e));
    entries.copy_from_slice(sorted.as_flattened());
    bytes
}

#[test]
fn rotated_odd_overview_screen_matches_native_shader_sampling() {
    use rg_testkit::oracle::{BandIndex, SampleValue};
    let readback_file = std::env::var_os("RG_REGISTRATION_HTML");
    let mut cases = Vec::new();

    for point in [false, true] {
        let bytes = rotated_fixture(point);
        let mut cog = parse_cog(&bytes).unwrap();
        let ifd = &cog.ifds[1];
        assert_eq!((ifd.width, ifd.height), (48, 38));
        let base = Affine2D::from_gdal([14_000_000., 8., 3., 7_000_000., 2., -3.]);
        assert_eq!(base, cog.ifds[0].pixel_to_crs);
        // Build the shader texture oracle from physical overview texels, excluding TIFF padding.
        let (w, h) = (ifd.width as usize, ifd.height as usize);
        let mut texture = vec![0.; w * h];
        let oracle_cog = rg_testkit::oracle::parse_cog(&bytes).unwrap();
        for ty in 0..ifd.tiles_down {
            for tx in 0..ifd.tiles_across {
                let block = oracle_cog
                    .block(1, (tx, ty), BandIndex::new(1).unwrap())
                    .unwrap()
                    .unwrap()
                    .decode_from_slice(&bytes)
                    .unwrap();
                for y in 0..ifd.tile_height.min(ifd.height - ty * ifd.tile_height) {
                    for x in 0..ifd.tile_width.min(ifd.width - tx * ifd.tile_width) {
                        let sample = block.sample((y * ifd.tile_width + x) as usize).unwrap();
                        let SampleValue::F32(value) = sample.value else {
                            panic!("expected f32")
                        };
                        texture[(ty * ifd.tile_height + y) as usize * w
                            + (tx * ifd.tile_width + x) as usize] = value;
                    }
                }
            }
        }
        let dst = Affine2D::from_gdal([13_999_987.13, 9.743, 0., 7_000_198.37, 0., -5.137]);
        let (width, height) = (104, 85);
        let nodata = texture[17 * w + 32];
        cog.nodata_f64 = Some(f64::from(nodata));
        let mut engine = Engine::new(Config::default());
        engine.register_source_index(SourceId(1), cog.clone());
        let bounds = [
            dst.c,
            dst.f + f64::from(height) * dst.e,
            dst.c + f64::from(width) * dst.a,
            dst.f,
        ];
        let camera = Camera3857 {
            bounds,
            width,
            height,
        };
        let view = plan_native_view(
            &BTreeMap::from([(SourceId(1), cog.clone().into())]),
            &[InputBinding::fixed(SourceId(1), 1, 0)],
            camera,
        )
        .unwrap();
        let mut net = SimNet::new(8, 512, 4096);
        net.add_source(SourceId(1), bytes, "v1");
        for mode in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            let (out, _) = net
                .run_query(
                    &mut engine,
                    QuerySpec {
                        inputs: vec![InputBinding::fixed(SourceId(1), 1, 0)],
                        window: Rect::new(0, 0, width, height),
                        reproj: Some(ReprojTarget {
                            dst_crs: CrsModel::WEB_MERCATOR,
                            dst_pixel_to_crs: dst,
                            width,
                            height,
                            patch_size: 16,
                            resample_halo: u32::from(mode == ResampleMode::Bilinear),
                        }),
                        resample: mode,
                        program: Program::compile(&Expr::band(0)).unwrap(),
                        output: OutputSpec {
                            format: PixelFormat::R32ui,
                            ramp: None,
                            histogram: None,
                        },
                    },
                )
                .unwrap();
            shader::compare(
                &view.tiles,
                camera,
                ifd.tile_width,
                &texture,
                w,
                nodata,
                mode,
                &out,
            );
            if readback_file.is_some() {
                // (value, validity) pairs decoded from the R32UI Screen Patch words.
                let reference: Vec<_> = out
                    .chunks_exact(4)
                    .flat_map(|v| <[f32; 2]>::from(texel(v)))
                    .collect();
                let mut native = Engine::new(Config::default());
                native.set_ledger_residency(true);
                native.register_source_index(SourceId(1), cog.clone());
                native.submit_native_camera(
                    vec![InputBinding::fixed(SourceId(1), 1, 0)],
                    camera,
                    Program::compile(&Expr::band(0)).unwrap(),
                    vec![],
                );
                let mut manifest = Vec::new();
                let mut strips = Vec::new();
                net.drive(&mut native, |engine, action| {
                    match action {
                        Action::NativeView(bytes) => manifest = bytes,
                        Action::NativeStrip {
                            query,
                            tile_id,
                            ifd,
                            tx,
                            ty,
                            row_start,
                            row_count,
                            tile_w,
                            tile_h,
                            data,
                            token,
                            ..
                        } => {
                            let desc = [
                                query.0,
                                tile_id,
                                u32::from(ifd),
                                tx,
                                ty,
                                row_start,
                                row_count,
                                tile_w,
                                tile_h,
                                3,
                                engine.strip_group(query, tile_id),
                            ];
                            let values: Vec<_> = data
                                .chunks_exact(4)
                                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                                .collect();
                            strips.push(format!("[{desc:?},{values:?}]"));
                            engine.release(token);
                        }
                        other => panic!("{other:?}"),
                    }
                    Ok(())
                })
                .unwrap();
                let strips = strips.join(",");
                cases.push(format!("{{name:'{registration} {mode:?}',width:{width},height:{height},bounds:{bounds:?},manifest:{manifest:?},strips:[{strips}],bilinear:{bilinear},reference:{reference:?}}}",
                    registration=if point {"Point"} else {"Area"}, bilinear=mode==ResampleMode::Bilinear));
            }
        }
    }
    if let Some(path) = readback_file {
        let renderer =
            r#"import { NativeRenderer, createTexture } from "../js/host/gl_native.js";"#;
        let oracle = include_str!("../../../js/tests/registration_webgl.js");
        let cases = cases.join(",\n");
        std::fs::write(path, format!(r#"<!doctype html><meta charset="utf-8"><title>Registration readback</title><pre id="result"></pre>
<script type="module">{renderer}
{oracle}
const result = document.getElementById("result");
try {{ result.textContent = [{cases}].map(checkRegistration).join("\n"); }}
catch (error) {{ result.textContent = error.stack; throw error; }}</script>"#)).unwrap();
    }
}

#[test]
fn unordered_overviews_and_nominal_odd_ifd_bounds() {
    let mut cog = parse_cog(&rotated_fixture(true)).unwrap();
    let base = cog.ifds[0].pixel_to_crs;
    let ifds = std::sync::Arc::make_mut(&mut cog.ifds);
    ifds.swap(1, 2); // 95x75, 24x19, 48x38
    let d = &mut ifds[1];
    d.pixel_to_crs = Affine2D {
        a: base.a * 4.,
        b: base.b * 4.,
        d: base.d * 4.,
        e: base.e * 4.,
        ..base
    };
    d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
    let target = ReprojTarget {
        dst_crs: CrsModel::WEB_MERCATOR,
        dst_pixel_to_crs: Affine2D {
            a: base.a * 4.,
            b: base.b * 4.,
            d: base.d * 4.,
            e: base.e * 4.,
            ..base
        },
        width: 24,
        height: 19,
        patch_size: 16,
        resample_halo: 0,
    };
    assert_eq!(
        rg_plan::select_overview_for_target(&cog.clone().into(), &CrsModel::WEB_MERCATOR, &target),
        1
    );
    let id = SourceId(7);
    let view = plan_native_view(
        &BTreeMap::from([(id, cog.into())]),
        &[InputBinding::fixed(id, 1, 0)],
        Camera3857 {
            bounds: [13_999_990., 6_999_760., 14_001_000., 7_000_200.],
            width: 160,
            height: 96,
        },
    )
    .unwrap();
    for (u, v) in [(0., 0.), (0., 19.), (24., 0.), (24., 19.)] {
        let expected = base.forward(u * 95. / 24., v * 75. / 19.);
        assert!(
            view.tiles
                .iter()
                .any(|m| (0..m.vertices.len() as u16).any(|i| {
                    let p = world(m, i);
                    (
                        p[2] + f64::from(m.tile.valid_rect.x0),
                        p[3] + f64::from(m.tile.valid_rect.y0),
                    ) == (u, v)
                        && (p[0], p[1]) == expected
                }))
        );
    }
}

#[test]
fn overview_footprint_owns_both_lower_edges_and_excludes_upper_edges() {
    let bytes = rotated_fixture(true);
    let mut cog = parse_cog(&bytes).unwrap();
    let base = cog.ifds[0].pixel_to_crs;
    // A representable f64 sentinel that would collide with a valid f32 if rounded.
    cog.nodata_f64 = Some(100.0 + 1e-9);
    cog.nodata = Some(100.);
    let sources = BTreeMap::from([(SourceId(1), rg_format::SourceIndex::Tiff(cog))]);
    let mut net = SimNet::new(4, 512, 4096);
    net.add_source(SourceId(1), bytes, "v1");
    let mut engine = Engine::new(Config::default());
    engine.register_index(SourceId(1), sources[&SourceId(1)].clone());

    for (u, v, valid) in [
        (0., 0., true),
        (48. - 1e-7, 38. - 1e-7, true),
        (48., 38., false),
        (-0.25, 0.5, false),
        (0.5, -0.25, false),
        (48., 0., false),
        (0., 38., false),
    ] {
        let (x, y) = base.forward(u * 95. / 48., v * 75. / 38.);
        let target = ReprojTarget {
            dst_crs: CrsModel::WEB_MERCATOR,
            dst_pixel_to_crs: Affine2D::from_gdal([x - 0.5, 1., 0., y + 0.5, 0., -1.]),
            width: 1,
            height: 1,
            patch_size: 16,
            resample_halo: 1,
        };
        let inputs = vec![InputBinding::fixed(SourceId(1), 1, 0)];
        let plan = Plan::build_reprojected(&sources, &inputs, &target, 1 << 20).unwrap();
        assert_eq!(!plan.blocks.is_empty(), valid);
        for b in plan.blocks.values() {
            assert_eq!(b.spec.nodata, Some(100. + 1e-9));
        }
        for mode in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            let (out, _) = net
                .run_query(
                    &mut engine,
                    QuerySpec {
                        inputs: inputs.clone(),
                        window: Rect::new(0, 0, 1, 1),
                        reproj: Some(target.clone()),
                        resample: mode,
                        program: Program::compile(&Expr::band(0)).unwrap(),
                        output: OutputSpec {
                            format: PixelFormat::R32ui,
                            ramp: None,
                            histogram: None,
                        },
                    },
                )
                .unwrap();
            let mask = texel(&out[..4]).1;
            assert_eq!(mask, if valid { 1. } else { 0. }, "{mode:?} at ({u},{v})");
        }
    }
}

#[test]
fn arctic_mesh_perimeter_interpolates_ifd0_edges() {
    for registration in [1, 2] {
        let cog = synthetic_arcticdem_10020_index(registration);
        let crs = rg_georef::crs_from_geo_keys(&cog.geo_keys).unwrap();
        let affine = cog.ifds[0].pixel_to_crs;
        let project = |u, v| {
            let (x, y) = affine.forward(u, v);
            crs.transformer_to(&CrsModel::WEB_MERCATOR)
                .point(x, y)
                .ok()
                .unwrap()
        };
        let mut bounds = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for u in [0., 10020.] {
            for v in [0., 10020.] {
                let (x, y) = project(u, v);
                bounds = [
                    bounds[0].min(x),
                    bounds[1].min(y),
                    bounds[2].max(x),
                    bounds[3].max(y),
                ];
            }
        }
        let sources = BTreeMap::from([(SourceId(1), cog.clone().into())]);
        let mut transitions = std::collections::BTreeSet::new();
        for width in [256, 512, 1024, 2048] {
            let camera = Camera3857 {
                bounds,
                width,
                height: width,
            };
            let view = rg_plan::plan_native_view_with_budget(
                &sources,
                &[InputBinding::auto(SourceId(1), 0)],
                camera,
                1 << 30,
            )
            .unwrap();
            if !view.tiles.iter().any(|m| m.level == MeshLevel::Underlay) {
                continue;
            }
            transitions.insert(view.resolved_ifd);
            let tolerance = (0.0001 * (bounds[2] - bounds[0]).min(bounds[3] - bounds[1])
                / f64::from(width))
            .max(0.0002);
            let mut worst = 0f64;
            let mut measured = [false; 4];
            for mesh in view.tiles {
                let size = f64::from(cog.ifds[usize::from(mesh.tile.primary_ifd)].width);
                for tri in mesh.indices.chunks_exact(3) {
                    for side in 0..3 {
                        let a = world(&mesh, tri[side]);
                        let b = world(&mesh, tri[(side + 1) % 3]);
                        let pos = |p: [f64; 4]| {
                            [
                                f64::from(mesh.tile.valid_rect.x0) + p[2],
                                f64::from(mesh.tile.valid_rect.y0) + p[3],
                            ]
                        };
                        let (p, q) = (pos(a), pos(b));
                        let edge = [(0, 0.), (1, 0.), (0, size), (1, size)]
                            .iter()
                            .position(|&(axis, edge)| p[axis] == edge && q[axis] == edge);
                        let Some(edge) = edge else { continue };
                        measured[edge] = true;
                        for t in [0.25, 0.5, 0.75] {
                            let mix = |x, y| x + (y - x) * t;
                            let (x, y) = project(
                                mix(p[0], q[0]) * 10020. / size,
                                mix(p[1], q[1]) * 10020. / size,
                            );
                            let dx = x - mix(a[0], b[0]);
                            let dy = y - mix(a[1], b[1]);
                            worst = worst.max(dx.hypot(dy));
                        }
                    }
                }
            }
            assert_eq!(measured, [true; 4]);
            assert!(
                worst <= tolerance + 1e-8,
                "perimeter chord {worst} m > {tolerance} m"
            );
        }
        assert!(
            transitions.len() >= 2,
            "missing underlay transitions: {transitions:?}"
        );
    }
}
