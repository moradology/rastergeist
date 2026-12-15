//! Geographic DEM slope & aspect acceptance tests (`#63`, `design_63.md` §10A).
#![cfg(feature = "stencils")]

use cogzilla_raster::Affine2D;
use rg_core::{PixelFormat, Rect, SampleType, SourceId, WorkBudget};
use rg_exec::{Action, Config, Engine, OutputSpec};
use rg_expr::{CompiledExpr, SpatialDag, Stencil};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_plan::InputBinding;
use rg_transport::ResponseMeta;

/// Independent GRS80 (NAD83 / EPSG:4269) local ellipsoidal spacing `(dx_m, dy_m)` in meters
/// at latitude `lat_deg` for angular pixel steps `(dx_deg, dy_deg)`.
fn independent_grs80_spacing_m(dx_deg: f64, dy_deg: f64, lat_deg: f64) -> (f64, f64) {
    const A: f64 = 6_378_137.0;
    const INV_F: f64 = 298.257_222_101;
    let f = 1.0 / INV_F;
    let e2 = f * (2.0 - f);
    let phi = lat_deg.to_radians();
    let sin_phi = phi.sin();
    let cos_phi = phi.cos();
    let w2 = 1.0 - e2 * sin_phi * sin_phi;
    let w = w2.sqrt();
    let n = A / w;
    let m = A * (1.0 - e2) / (w2 * w);
    (dx_deg.to_radians() * n * cos_phi, dy_deg.to_radians() * m)
}

/// Build an uncompressed tiled Float32 geographic COG byte buffer + `CogIndex` for one or more IFDs.
/// `levels` is `&[(width, height, tile_w, tile_h, value_fn)]`.
fn build_geo_f32_cog(
    epsg: u16,
    base_step_deg: (f64, f64),
    top_lat_deg: f64,
    raster_type: u16,
    levels: &[(u32, u32, u32, u32, Box<dyn Fn(u32, u32) -> f32>)],
) -> (rg_format::CogIndex, Vec<u8>) {
    let mut bytes = vec![0u8; 16]; // non-zero offset sentinel
    let mut ifds = Vec::with_capacity(levels.len());

    let (base_w, base_h, _, _, _) = levels[0];
    let (dx0, dy0) = base_step_deg;

    for (idx, (w, h, tw, th, val_fn)) in levels.iter().enumerate() {
        let tiles_x = w.div_ceil(*tw);
        let tiles_y = h.div_ceil(*th);
        let mut offsets = Vec::with_capacity((tiles_x * tiles_y) as usize);
        let mut counts = Vec::with_capacity((tiles_x * tiles_y) as usize);

        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let off = bytes.len() as u64;
                let byte_len = (*tw as usize) * (*th as usize) * 4;
                for ly in 0..*th {
                    let gy = ty * *th + ly;
                    for lx in 0..*tw {
                        let gx = tx * *tw + lx;
                        let v = if gx < *w && gy < *h {
                            val_fn(gx, gy)
                        } else {
                            0.0
                        };
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                offsets.push(off);
                counts.push(byte_len as u32);
            }
        }

        let mut b = IfdMetaBuilder::new(*w, *h)
            .tile_size(*tw, *th)
            .sample_type(SampleType::Float32)
            .offsets_and_counts(offsets, counts);

        if idx == 0 {
            b = b.pixel_to_crs(Affine2D {
                a: dx0,
                b: 0.0,
                c: -105.0,
                d: 0.0,
                e: -dy0,
                f: top_lat_deg,
            });
        } else {
            let sx = dx0 * (f64::from(base_w) / f64::from(*w));
            let sy = dy0 * (f64::from(base_h) / f64::from(*h));
            b = b.pixel_to_crs(Affine2D {
                a: sx,
                b: 0.0,
                c: -105.0,
                d: 0.0,
                e: -sy,
                f: top_lat_deg,
            });
        }
        ifds.push(b.build());
    }

    let mut cog = CogIndexBuilder::from_ifds(ifds).epsg(epsg).build();
    cog.geo_keys.raster_type = Some(raster_type);
    if epsg == 4269 {
        cog.geo_keys.geodetic_datum = Some(6269);
    }
    (cog, bytes)
}

fn compile_stencil(op: Stencil) -> rg_expr::SpatialProgram {
    let mut dag = SpatialDag::new();
    let b0 = dag.band(0);
    let root = dag.stencil(op, b0);
    match dag.compile(root).expect("valid spatial dag") {
        CompiledExpr::Spatial(p) => *p,
        CompiledExpr::Pointwise(_) => panic!("expected spatial program"),
    }
}

/// Drive `Engine` to completion on an aligned-window spatial query, returning the decoded
/// `f32` grid (NaN for invalid pixels) over `window`.
fn run_window_f32(
    engine: &mut Engine,
    src_bytes: &[u8],
    src_id: SourceId,
    ifd: u16,
    window: Rect,
    program: rg_expr::SpatialProgram,
) -> Vec<f32> {
    let w = window.width() as usize;
    let h = window.height() as usize;
    let mut out = vec![f32::NAN; w * h];

    engine.submit_window_spatial(
        vec![InputBinding::fixed(src_id, ifd, 0)],
        window,
        program,
        OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    );

    for _ in 0..100_000 {
        match engine.poll(WorkBudget(65_536)) {
            Action::Fetch {
                id, offset, len, ..
            } => {
                engine
                    .response_begin(
                        id,
                        &ResponseMeta {
                            status: 206,
                            content_range_start: Some(offset),
                            content_range_end_inclusive: Some(offset + len - 1),
                            content_length: Some(len),
                            complete_length: Some(src_bytes.len() as u64),
                            validator: None,
                        },
                    )
                    .unwrap();
                engine
                    .ingest_bytes(id, &src_bytes[offset as usize..(offset + len) as usize])
                    .unwrap();
                engine.fetch_end(id, Ok(()));
            }
            Action::Emit {
                rect, data, token, ..
            } => {
                let rw = rect.width() as usize;
                let rh = rect.height() as usize;
                for ly in 0..rh {
                    for lx in 0..rw {
                        let off = (ly * rw + lx) * 4;
                        let v = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                        out[(rect.y0 as usize + ly) * w + (rect.x0 as usize + lx)] = v;
                    }
                }
                engine.release(token);
            }
            Action::Yield => {}
            Action::Done { .. } => return out,
            Action::Failed { err, .. } => panic!("query failed: {err}"),
            other => panic!("unexpected action: {other:?}"),
        }
    }
    panic!("query did not finish");
}

#[test]
fn geographic_dem_40n_epsg4269_slope_aspect_and_controls() {
    // 64×64 DEM at 1/3600° resolution, 16×16 tiles, centered on 40°N at row 32.
    let step = 1.0 / 3600.0;
    let target_row: u32 = 32;
    let top_lat = 40.0 + (f64::from(target_row) + 0.5) * step;

    let (dx_m, dy_m) = independent_grs80_spacing_m(step, step, 40.0);
    // Control 1: dx_m != dy_m at 40°N.
    assert!(
        (dx_m - dy_m).abs() > 7.0,
        "dx_m ({dx_m}) and dy_m ({dy_m}) must differ at 40°N"
    );

    // Elevation plane: z(x, y) = 100 + 0.25 * x * dx_m + 0.50 * y * dy_m.
    let levels: Vec<(u32, u32, u32, u32, Box<dyn Fn(u32, u32) -> f32>)> = vec![(
        64,
        64,
        16,
        16,
        Box::new(move |x, y| (100.0 + 0.25 * f64::from(x) * dx_m + 0.50 * f64::from(y) * dy_m) as f32),
    )];

    let (cog, bytes) = build_geo_f32_cog(4269, (step, step), top_lat, 1, &levels);
    let mut engine = Engine::new(Config::default());
    let src_id = SourceId(1);
    engine.register_source_index(src_id, cog);

    let full = Rect::new(0, 0, 64, 64);
    let slope_grid = run_window_f32(&mut engine, &bytes, src_id, 0, full, compile_stencil(Stencil::Slope));
    let aspect_grid = run_window_f32(&mut engine, &bytes, src_id, 0, full, compile_stencil(Stencil::Aspect));

    let expected_slope = 0.25_f64.hypot(0.50).atan(); // ≈ 0.5097396788 rad
    let expected_aspect = (-0.25_f64).atan2(0.50) + std::f64::consts::TAU; // ≈ 5.8195376982 rad
    assert!((expected_slope - 0.509_739_678_8).abs() < 1e-9);
    assert!((expected_aspect - 5.819_537_698_2).abs() < 1e-9);

    // Check interior pixels along the target row (including across vertical tile seams x=15,16,31,32,47,48).
    for x in 1..63usize {
        let idx = target_row as usize * 64 + x;
        let s = f64::from(slope_grid[idx]);
        let a = f64::from(aspect_grid[idx]);
        assert!(
            (s - expected_slope).abs() < 1e-5,
            "slope mismatch at ({x},{target_row}): got {s}, expected {expected_slope}"
        );
        assert!(
            (a - expected_aspect).abs() < 1e-5,
            "aspect mismatch at ({x},{target_row}): got {a}, expected {expected_aspect}"
        );
    }

    // Control 2: isotropic spacing (using dy_m for both axes) MUST fail the analytical expectation.
    let iso_dz_dx = 0.25 * dx_m / dy_m;
    let iso_slope = iso_dz_dx.hypot(0.50).atan();
    let iso_aspect = (-iso_dz_dx).atan2(0.50) + std::f64::consts::TAU;
    assert!(
        (iso_slope - expected_slope).abs() > 0.01,
        "isotropic slope control should fail analytical expectation by >1000x tolerance (got diff={})",
        (iso_slope - expected_slope).abs()
    );
    assert!(
        (iso_aspect - expected_aspect).abs() > 0.08,
        "isotropic aspect control should fail analytical expectation"
    );

    // Control 3: separate left/right tile submissions match the full window bit-for-bit.
    let left_rect = Rect::new(0, 16, 32, 48);
    let right_rect = Rect::new(32, 16, 64, 48);
    let left_slope = run_window_f32(&mut engine, &bytes, src_id, 0, left_rect, compile_stencil(Stencil::Slope));
    let right_slope = run_window_f32(&mut engine, &bytes, src_id, 0, right_rect, compile_stencil(Stencil::Slope));
    let left_aspect = run_window_f32(&mut engine, &bytes, src_id, 0, left_rect, compile_stencil(Stencil::Aspect));
    let right_aspect = run_window_f32(&mut engine, &bytes, src_id, 0, right_rect, compile_stencil(Stencil::Aspect));

    for ly in 0..32usize {
        let gy = 16 + ly;
        for lx in 0..32usize {
            assert_eq!(
                left_slope[ly * 32 + lx].to_bits(),
                slope_grid[gy * 64 + lx].to_bits(),
                "left tile slope mismatch at ({lx},{gy})"
            );
            assert_eq!(
                right_slope[ly * 32 + lx].to_bits(),
                slope_grid[gy * 64 + (32 + lx)].to_bits(),
                "right tile slope mismatch at ({},{gy})",
                32 + lx
            );
            assert_eq!(
                left_aspect[ly * 32 + lx].to_bits(),
                aspect_grid[gy * 64 + lx].to_bits(),
                "left tile aspect mismatch at ({lx},{gy})"
            );
            assert_eq!(
                right_aspect[ly * 32 + lx].to_bits(),
                aspect_grid[gy * 64 + (32 + lx)].to_bits(),
                "right tile aspect mismatch at ({},{gy})",
                32 + lx
            );
        }
    }
}

#[test]
fn geographic_reduced_resolution_and_non_integer_overview_ratio() {
    // Base 64×64 at 1/3600°, overview 1: 32×32 (exact 2×), overview 2: 25×25 (non-integer 64/25 = 2.56×).
    let step = 1.0 / 3600.0;
    let top_lat = 40.0 + 32.0 * step;

    let ratio1 = 64.0 / 32.0;
    let row1 = 16u32;
    let lat1 = top_lat - (f64::from(row1) + 0.5) * ratio1 * step;
    let (dx1, dy1) = independent_grs80_spacing_m(step * ratio1, step * ratio1, lat1);

    let ratio2 = 64.0 / 25.0;
    let row2 = 12u32;
    let lat2 = top_lat - (f64::from(row2) + 0.5) * ratio2 * step;
    let (dx2, dy2) = independent_grs80_spacing_m(step * ratio2, step * ratio2, lat2);

    let levels: Vec<(u32, u32, u32, u32, Box<dyn Fn(u32, u32) -> f32>)> = vec![
        (64, 64, 16, 16, Box::new(|_, _| 0.0)),
        (
            32,
            32,
            16,
            16,
            Box::new(move |x, y| (100.0 + 0.25 * f64::from(x) * dx1 + 0.50 * f64::from(y) * dy1) as f32),
        ),
        (
            25,
            25,
            16,
            16,
            Box::new(move |x, y| (100.0 + 0.25 * f64::from(x) * dx2 + 0.50 * f64::from(y) * dy2) as f32),
        ),
    ];

    let (cog, bytes) = build_geo_f32_cog(4269, (step, step), top_lat, 1, &levels);
    let mut engine = Engine::new(Config::default());
    let src_id = SourceId(2);
    engine.register_source_index(src_id, cog);

    let expected_slope = 0.25_f64.hypot(0.50).atan();
    let expected_aspect = (-0.25_f64).atan2(0.50) + std::f64::consts::TAU;

    // Exact 2× overview (IFD 1)
    let s1 = run_window_f32(&mut engine, &bytes, src_id, 1, Rect::new(0, 0, 32, 32), compile_stencil(Stencil::Slope));
    let a1 = run_window_f32(&mut engine, &bytes, src_id, 1, Rect::new(0, 0, 32, 32), compile_stencil(Stencil::Aspect));
    for x in 1..31usize {
        let idx = row1 as usize * 32 + x;
        assert!((f64::from(s1[idx]) - expected_slope).abs() < 1e-5);
        assert!((f64::from(a1[idx]) - expected_aspect).abs() < 1e-5);
    }

    // Non-integer 2.56× overview (IFD 2)
    let s2 = run_window_f32(&mut engine, &bytes, src_id, 2, Rect::new(0, 0, 25, 25), compile_stencil(Stencil::Slope));
    let a2 = run_window_f32(&mut engine, &bytes, src_id, 2, Rect::new(0, 0, 25, 25), compile_stencil(Stencil::Aspect));
    for x in 1..24usize {
        let idx = row2 as usize * 25 + x;
        assert!(
            (f64::from(s2[idx]) - expected_slope).abs() < 1e-5,
            "non-integer overview slope mismatch at x={x}: got {}",
            s2[idx]
        );
        assert!(
            (f64::from(a2[idx]) - expected_aspect).abs() < 1e-5,
            "non-integer overview aspect mismatch at x={x}: got {}",
            a2[idx]
        );
    }
}

#[test]
fn geographic_pixel_is_point_slope_aspect() {
    // PixelIsPoint (raster_type = 2): tiepoint is already edge-normalized by cogzilla-tiff,
    // so row 32 center is at exact 40°N when top_edge = 40 + 32.5 * step.
    let step = 1.0 / 3600.0;
    let target_row: u32 = 32;
    let top_edge = 40.0 + (f64::from(target_row) + 0.5) * step;
    let (dx_m, dy_m) = independent_grs80_spacing_m(step, step, 40.0);

    let levels: Vec<(u32, u32, u32, u32, Box<dyn Fn(u32, u32) -> f32>)> = vec![(
        64,
        64,
        16,
        16,
        Box::new(move |x, y| (100.0 + 0.25 * f64::from(x) * dx_m + 0.50 * f64::from(y) * dy_m) as f32),
    )];

    let (cog, bytes) = build_geo_f32_cog(4269, (step, step), top_edge, 2, &levels);
    let mut engine = Engine::new(Config::default());
    let src_id = SourceId(3);
    engine.register_source_index(src_id, cog);

    let slope = run_window_f32(&mut engine, &bytes, src_id, 0, Rect::new(0, 0, 64, 64), compile_stencil(Stencil::Slope));
    let expected_slope = 0.25_f64.hypot(0.50).atan();
    let got = f64::from(slope[target_row as usize * 64 + 32]);
    assert!((got - expected_slope).abs() < 1e-5, "got {got}, expected {expected_slope}");
}

#[test]
fn geographic_multi_latitude_per_row_spacing_not_tile_center() {
    // Coarse 1° geographic raster spanning 10°N to 74°N (64 rows, 16×16 tiles).
    // Constant east-west elevation ramp z(x, y) = 1000 * x (meters/pixel):
    // Since dx_m(lat) shrinks by cos(lat), the physical slope atan(1000 / dx_m(lat)) MUST vary
    // row-by-row inside a single tile — proving we do NOT use a constant tile-center latitude!
    let step = 1.0;
    let top_lat = 74.0;
    let levels: Vec<(u32, u32, u32, u32, Box<dyn Fn(u32, u32) -> f32>)> = vec![(
        64,
        64,
        16,
        16,
        Box::new(|x, _y| 1000.0 * x as f32),
    )];

    let (cog, bytes) = build_geo_f32_cog(4269, (step, step), top_lat, 1, &levels);
    let mut engine = Engine::new(Config::default());
    let src_id = SourceId(4);
    engine.register_source_index(src_id, cog);

    let slope = run_window_f32(&mut engine, &bytes, src_id, 0, Rect::new(0, 0, 64, 64), compile_stencil(Stencil::Slope));

    // Inspect rows inside the SAME tile (ty = 1 -> rows 16..32, latitudes 57.5°N down to 42.5°N).
    for row in [17u32, 24, 30, 48] {
        let lat = top_lat - (f64::from(row) + 0.5) * step;
        let (dx_m, _) = independent_grs80_spacing_m(step, step, lat);
        let expected = (1000.0 / dx_m).atan();
        let actual = f64::from(slope[row as usize * 64 + 20]);
        assert!(
            (actual - expected).abs() < 1e-5,
            "row {row} (lat {lat}°): got {actual}, expected {expected}"
        );
    }
    // Verify row 17 and row 30 (inside the same tile!) differ significantly.
    let s_north = slope[17 * 64 + 20];
    let s_south = slope[30 * 64 + 20];
    assert!(
        (s_north - s_south).abs() > 0.002,
        "rows inside the same tile must use per-row latitude, not constant tile-center latitude"
    );
}
