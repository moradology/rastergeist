//! Dense-reference stress-test suite and benchmark harness for extreme projection edge cases:
//! 1. South Pole-containing EPSG:3031 tile (exact (0, 0) pole inside tile)
//! 2. North Pole-containing EPSG:3413 tile (exact (0, 0) pole inside tile)
//! 3. Pacific antimeridian-straddling EPSG:4326 / 32601 / 32660 tiles
//! 4. Wide zoomed-out UTM (EPSG:32610) view extending >45° from central meridian
//! 5. Partially Mercator-cap-clipped (±85.05°) and wholly outside-cap / out-of-zone views

use super::*;
use cogzilla_raster::Affine2D;
use pure_proj::CrsModel;
use rg_exec::Config;
use rg_expr::{Expr, Program};
use rg_format::{CogIndex, parse_cog};
use rg_plan::{Camera3857, InputBinding, NativeView, plan_native_view};
use std::collections::BTreeSet;
use std::time::Instant;

const CAP: f64 = 20_037_508.342_789_244;
const WORLD: f64 = 2.0 * CAP;
const TIFF: &[u8] = include_bytes!("../../../js/demo/fixtures/svalbard_deflate_3413.tif");

fn binding() -> InputBinding {
    InputBinding::auto(SourceId(1), 0)
}

fn view(x: f64, y: f64, width: u32, height: u32, res: f64) -> Camera3857 {
    let (w, h) = (f64::from(width) * res / 2.0, f64::from(height) * res / 2.0);
    Camera3857 {
        bounds: [x - w, y - h, x + w, y + h],
        width,
        height,
    }
}

fn unwrap_x(x: f64, reference: f64) -> f64 {
    x + ((reference - x) / WORLD).round() * WORLD
}

/// Build a synthetic projected CogIndex (1024x1024, 512x512 tiles) with optional overview pyramid.
fn make_projected_cog(epsg: u16, center: [f64; 2], span: f64, overviews: usize) -> CogIndex {
    let mut cog = parse_cog(TIFF).unwrap();
    cog.geo_keys.model_type = Some(1);
    cog.geo_keys.projected_cs_type = Some(epsg);
    cog.geo_keys.geographic_type = None;
    let base = {
        let mut d = cog.ifds[0].clone();
        d.pixel_to_crs = Affine2D::from_gdal([
            center[0] - span / 2.0,
            span / 1024.0,
            0.0,
            center[1] + span / 2.0,
            0.0,
            -span / 1024.0,
        ]);
        d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
        d
    };
    let mut ifds = vec![base.clone()];
    for level in 1..=overviews {
        let factor = 1u32 << level;
        let mut ov = base.clone();
        ov.width = base.width / factor;
        ov.height = base.height / factor;
        ov.tile_width = base.tile_width.min(ov.width);
        ov.tile_height = base.tile_height.min(ov.height);
        ov.tiles_across = ov.width.div_ceil(ov.tile_width);
        ov.tiles_down = ov.height.div_ceil(ov.tile_height);
        ov.pixel_to_crs.a *= f64::from(factor);
        ov.pixel_to_crs.e *= f64::from(factor);
        ov.crs_to_pixel = ov.pixel_to_crs.invert().unwrap();
        let n_tiles = (ov.tiles_across * ov.tiles_down) as usize;
        ov.tile_offsets = ov.tile_offsets[..n_tiles].into();
        ov.tile_byte_counts = ov.tile_byte_counts[..n_tiles].into();
        ifds.push(ov);
    }
    cog.ifds = ifds.into();
    cog
}

/// Build a synthetic geographic EPSG:4326 CogIndex (1024x1024, 512x512 tiles).
fn make_geographic_cog(center_lon_lat: [f64; 2], span_deg: f64) -> CogIndex {
    let mut cog = parse_cog(TIFF).unwrap();
    cog.geo_keys.model_type = Some(2);
    cog.geo_keys.projected_cs_type = None;
    cog.geo_keys.geographic_type = Some(4326);
    let d = &mut std::sync::Arc::make_mut(&mut cog.ifds)[0];
    d.pixel_to_crs = Affine2D::from_gdal([
        center_lon_lat[0] - span_deg / 2.0,
        span_deg / 1024.0,
        0.0,
        center_lon_lat[1] + span_deg / 2.0,
        0.0,
        -span_deg / 1024.0,
    ]);
    d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
    cog
}

struct CaseMetrics {
    name: &'static str,
    status: String,
    resolved_ifd: u16,
    tiles_emitted: usize,
    ref_visible_tiles: usize,
    missed_tiles: usize,
    uncovered_samples: usize,
    world_spanning_tris: usize,
    max_err_px: f64,
    reported_err_px: f64,
    total_verts: usize,
    total_tris: usize,
    proj_points: u64,
    plan_ms: f64,
}

/// `[dx, dy, u, v]` with the df64 offset reconstructed as the shader does.
fn flat(v: rg_plan::MeshVertex) -> [f64; 4] {
    let [dx, dy] = v.offset();
    [dx, dy, f64::from(v.px[0]), f64::from(v.px[1])]
}

fn point_in_uv_tri(u: f64, v: f64, t: [[f64; 4]; 3]) -> bool {
    let a = [t[0][2], t[0][3]];
    let b = [t[1][2], t[1][3]];
    let c = [t[2][2], t[2][3]];
    let cross = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let d1 = cross(a, b, [u, v]);
    let d2 = cross(b, c, [u, v]);
    let d3 = cross(c, a, [u, v]);
    let eps = 1e-6;
    (d1 >= -eps && d2 >= -eps && d3 >= -eps) || (d1 <= eps && d2 <= eps && d3 <= eps)
}

/// Independent dense-reference oracle evaluating a single scenario.
/// Samples the source image densely in pixel space (forward projection only, so it is immune
/// to out-of-zone inverse fold-back!) to determine ground-truth visible tiles within the Mercator cap,
/// then verifies every emitted triangle for world-spanning edges and interpolation accuracy.
fn evaluate_case(
    name: &'static str,
    cog: &CogIndex,
    camera: Camera3857,
) -> (CaseMetrics, Option<NativeView>) {
    let src = rg_georef::crs_from_geo_keys(&cog.geo_keys).unwrap();
    let sources = BTreeMap::from([(SourceId(1), cog.clone().into())]);

    let t0 = Instant::now();
    let plan_res = plan_native_view(&sources, &[binding()], camera);
    let plan_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let [x0, y0, x1, y1] = camera.bounds;
    let res = [
        (x1 - x0) / f64::from(camera.width),
        (y1 - y0) / f64::from(camera.height),
    ];

    // Determine IFD to check reference visibility against (resolved_ifd if Ok, else 0).
    let check_ifd = match &plan_res {
        Ok(v) => usize::from(v.resolved_ifd),
        Err(_) => 0,
    };
    let ifd = &cog.ifds[check_ifd];
    let projected = |u: f64, v: f64| -> Option<(f64, f64)> {
        let (x, y) = ifd.pixel_to_crs.forward(u, v);
        src.transformer_to(&CrsModel::WEB_MERCATOR).point(x, y).ok()
    };

    // Ground-truth forward oracle: dense 160x160 grid over the source IFD pixels.
    // A point is strictly visible inside the Mercator cap if |y| < CAP - 1e-3 and
    // some world copy of x lies inside [x0, x1] while y lies inside [y0, y1].
    let mut ref_tiles: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut ref_interior_points: Vec<(u32, u32, f64, f64)> = Vec::new();
    let cam_lo_y = y0.max(-CAP);
    let cam_hi_y = y1.min(CAP);
    if cam_lo_y < cam_hi_y {
        let samples = 160u32;
        for row in 0..samples {
            let v = (f64::from(row) + 0.5) * f64::from(ifd.height) / f64::from(samples);
            for col in 0..samples {
                let u = (f64::from(col) + 0.5) * f64::from(ifd.width) / f64::from(samples);
                if let Some((x, y)) = projected(u, v) {
                    if !x.is_finite() || !y.is_finite() || y.abs() >= CAP - 1.0 {
                        continue;
                    }
                    if y > cam_lo_y && y < cam_hi_y {
                        let x_vis = if x1 - x0 >= WORLD {
                            true
                        } else {
                            let xw = unwrap_x(x, (x0 + x1) * 0.5);
                            xw > x0 && xw < x1
                        };
                        if x_vis {
                            let tx = (u as u32 / ifd.tile_width).min(ifd.tiles_across - 1);
                            let ty = (v as u32 / ifd.tile_height).min(ifd.tiles_down - 1);
                            ref_tiles.insert((tx, ty));
                            // Subsample interior cap-safe points (at least 1 screen px inside CAP)
                            // to verify crack-free UV mesh coverage.
                            if row % 8 == 0 && col % 8 == 0 && y.abs() < CAP - res[1].max(100.0) {
                                ref_interior_points.push((tx, ty, u, v));
                            }
                        }
                    }
                }
            }
        }
    }

    match plan_res {
        Err(e) => (
            CaseMetrics {
                name,
                status: format!("ERR({e})"),
                resolved_ifd: 0,
                tiles_emitted: 0,
                ref_visible_tiles: ref_tiles.len(),
                missed_tiles: ref_tiles.len(),
                uncovered_samples: ref_interior_points.len(),
                world_spanning_tris: 0,
                max_err_px: f64::NAN,
                reported_err_px: f64::NAN,
                total_verts: 0,
                total_tris: 0,
                proj_points: 0,
                plan_ms,
            },
            None,
        ),
        Ok(view) => {
            let seen_fine: BTreeSet<(u32, u32)> = view
                .tiles
                .iter()
                .filter(|m| m.tile.primary_ifd == view.resolved_ifd)
                .map(|m| (m.tile.tx, m.tile.ty))
                .collect();
            let missed = ref_tiles.difference(&seen_fine).count();

            let mut uncovered_samples = 0usize;
            for &(tx, ty, u, v) in &ref_interior_points {
                let covered = view
                    .tiles
                    .iter()
                    .find(|m| {
                        m.tile.primary_ifd == view.resolved_ifd
                            && m.tile.tx == tx
                            && m.tile.ty == ty
                    })
                    .is_some_and(|m| {
                        let lu = u - f64::from(m.tile.valid_rect.x0);
                        let lv = v - f64::from(m.tile.valid_rect.y0);
                        m.indices.chunks_exact(3).any(|tri| {
                            let t = [tri[0], tri[1], tri[2]].map(|i| flat(m.vertices[i as usize]));
                            point_in_uv_tri(lu, lv, t)
                        })
                    });
                if !covered {
                    uncovered_samples += 1;
                }
            }

            let mut world_spanning = 0usize;
            let mut max_err = 0.0f64;
            let mut total_verts = 0usize;
            let mut total_tris = 0usize;

            for m in &view.tiles {
                let m_ifd = &cog.ifds[usize::from(m.tile.primary_ifd)];
                let m_proj = |u: f64, v: f64| -> Option<(f64, f64)> {
                    let (x, y) = m_ifd.pixel_to_crs.forward(u, v);
                    src.transformer_to(&CrsModel::WEB_MERCATOR).point(x, y).ok()
                };
                total_verts += m.vertices.len();
                total_tris += m.indices.len() / 3;
                for tri in m.indices.chunks_exact(3) {
                    let t = [tri[0], tri[1], tri[2]].map(|i| flat(m.vertices[i as usize]));
                    let mut spans = false;
                    for i in 0..3 {
                        if (t[i][0] - t[(i + 1) % 3][0]).abs() >= CAP {
                            spans = true;
                        }
                    }
                    if spans {
                        world_spanning += 1;
                    }
                    // Check interior & edge interpolation error against exact f64 projection
                    // for all points whose interpolated position lies within the Mercator cap.
                    for (a, b) in [
                        (1.0, 0.0),
                        (0.0, 1.0),
                        (0.0, 0.0),
                        (0.5, 0.0),
                        (0.0, 0.5),
                        (0.5, 0.5),
                        (0.19, 0.37),
                        (0.08, 0.81),
                        (1.0 / 3.0, 1.0 / 3.0),
                    ] {
                        let c = 1.0 - a - b;
                        let at = |idx: usize| a * t[0][idx] + b * t[1][idx] + c * t[2][idx];
                        let px = m.origin[0] + at(0);
                        let py = m.origin[1] + at(1);
                        if py.abs() > CAP + 1e-3 {
                            continue;
                        }
                        if let Some((ex, ey)) = m_proj(
                            f64::from(m.tile.valid_rect.x0) + at(2),
                            f64::from(m.tile.valid_rect.y0) + at(3),
                        ) {
                            if ey.abs() <= CAP + 1e-3 && ex.is_finite() && ey.is_finite() {
                                let err =
                                    ((unwrap_x(ex, px) - px) / res[0]).hypot((ey - py) / res[1]);
                                max_err = max_err.max(err);
                            }
                        }
                    }
                }
            }

            let metrics = CaseMetrics {
                name,
                status: "OK".to_string(),
                resolved_ifd: view.resolved_ifd,
                tiles_emitted: view.tiles.len(),
                ref_visible_tiles: ref_tiles.len(),
                missed_tiles: missed,
                uncovered_samples,
                world_spanning_tris: world_spanning,
                max_err_px: max_err,
                reported_err_px: f64::from(view.max_err_micro_px) / 1e6,
                total_verts,
                total_tris,
                proj_points: view.proj_points,
                plan_ms,
            };
            (metrics, Some(view))
        }
    }
}

fn build_stress_cases() -> Vec<(&'static str, CogIndex, Camera3857)> {
    let geo = CrsModel::from_epsg(4326).unwrap();

    // 1. South Pole EPSG:3031: exact (0,0) pole strictly inside tile (0,0),
    //    tile extends past the -85.0511° Mercator cap ring.
    //    (a) Wide polar view at moderate zoom (res = 25 km/px)
    let cog_3031_pole = make_projected_cog(3031, [250_000.0, -250_000.0], 1_600_000.0, 0);
    let cam_3031_wide = view(0.0, -CAP + 1_200_000.0, 800, 256, 25_000.0);
    //    (b) Exact pole centered on tile (0,0) vertex grid: center = [256_000, -256_000], span = 1_600_000
    //        and zoomed into the cap boundary at 8 km/px
    let cog_3031_exact_vertex = make_projected_cog(3031, [400_000.0, -400_000.0], 1_600_000.0, 0);
    let cam_3031_cap_zoom = view(5_000_000.0, -CAP + 400_000.0, 512, 256, 8_000.0);

    // 2. North Pole EPSG:3413: exact (0,0) pole strictly inside tile (0,0),
    //    crossing the +85.0511° Mercator cap ring.
    //    (a) Wide polar ring view (res = 25 km/px)
    let cog_3413_pole = make_projected_cog(3413, [250_000.0, -250_000.0], 1_600_000.0, 0);
    let cam_3413_wide = view(0.0, CAP - 1_200_000.0, 800, 256, 25_000.0);
    //    (b) Pole directly at (0,0) = center of entire image (shared corner of all 4 tiles!)
    let cog_3413_shared_pole = make_projected_cog(3413, [0.0, 0.0], 1_800_000.0, 0);
    let cam_3413_shared = view(0.0, CAP - 800_000.0, 640, 256, 20_000.0);

    // 3. Pacific antimeridian (±180°) straddling tiles:
    //    (a) EPSG:4326 straddling 180° (lon in [176°, 184°], lat in [16°, 24°])
    let cog_4326_am = make_geographic_cog([180.0, 20.0], 8.0);
    let (_, y20) = geo
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(180.0, 20.0)
        .ok()
        .unwrap();
    let cam_4326_am = view(CAP, y20, 512, 512, 3_000.0);

    //    (b) EPSG:32601 (UTM 1N, CM = -177°) extending west across 180°
    let utm1 = CrsModel::from_epsg(32601).unwrap();
    let (u1x, u1y) = geo.transformer_to(&utm1).point(180.0, 52.0).ok().unwrap();
    let (_, y52) = geo
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(180.0, 52.0)
        .ok()
        .unwrap();
    let cog_32601_am = make_projected_cog(32601, [u1x, u1y], 120_000.0, 0);
    let cam_32601_am = view(CAP, y52, 512, 512, 600.0);

    //    (c) EPSG:32660 (UTM 60N, CM = +177°) extending east across 180°
    let utm60 = CrsModel::from_epsg(32660).unwrap();
    let (u60x, u60y) = geo.transformer_to(&utm60).point(180.0, 52.0).ok().unwrap();
    let cog_32660_am = make_projected_cog(32660, [u60x, u60y], 120_000.0, 0);
    let cam_32660_am = view(-CAP, y52, 512, 512, 600.0);

    // 4. Wide zoomed-out UTM (EPSG:32610, CM = -123°) extending >45° from central meridian:
    //    4-level pyramid (IFD0=1024, IFD1=512, IFD2=256, IFD3=128), span=100km (~97m/px at IFD0).
    //    Camera spans ~150° of longitude (res ~ 20 km/px) -> MUST pick coarsest IFD (3), NOT IFD0,
    //    and MUST NOT miss the tile!
    let utm10 = CrsModel::from_epsg(32610).unwrap();
    let (u10x, u10y) = geo.transformer_to(&utm10).point(-122.4, 37.7).ok().unwrap();
    let (m10x, m10y) = geo
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(-122.4, 37.7)
        .ok()
        .unwrap();
    let cog_32610_pyr = make_projected_cog(32610, [u10x, u10y], 100_000.0, 3);
    // Wide view: ±65° from CM (-123° -> [-188°, -58°]), ~800x400 at 20 km/px
    let cam_32610_wide = view(m10x, m10y, 800, 400, 20_000.0);
    // Global view: entire world [-CAP, -CAP*0.7, CAP, CAP*0.7] at 40 km/px
    let cam_32610_global = Camera3857 {
        bounds: [-CAP, -CAP * 0.7, CAP, CAP * 0.7],
        width: 1000,
        height: 700,
    };

    //    (c) Wide UTM view centered 55° east of CM (-68°), with UTM 10N tile near the western edge
    let (m_east_x, m_east_y) = geo
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(-68.0, 37.7)
        .ok()
        .unwrap();
    let cam_32610_offset_far = view(m_east_x, m_east_y, 800, 400, 18_000.0);

    //    (d) Wide UTM view extending >55° west of CM, grazing only a sliver of a large 600km UTM raster
    let cog_32610_large = make_projected_cog(32610, [u10x, u10y], 600_000.0, 3);
    let (m_west_x, m_west_y) = geo
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(-172.0, 37.7)
        .ok()
        .unwrap();
    let cam_32610_sliver_west = view(m_west_x, m_west_y, 700, 400, 16_000.0);

    // 5. Partially Mercator-cap-clipped & wholly outside-cap / out-of-zone views:
    //    (a) Partially cap-clipped: camera straddles +CAP (y in [CAP - 1.5e6, CAP + 1.5e6])
    let cam_partial_cap = Camera3857 {
        bounds: [
            -6_000_000.0,
            CAP - 1_500_000.0,
            6_000_000.0,
            CAP + 1_500_000.0,
        ],
        width: 600,
        height: 300,
    };
    //    (b) Tile wholly above +85.0511° (small 300km tile centered at North Pole, lat > 88.5°)
    //        viewed by a normal global Mercator camera -> MUST emit 0 tiles!
    let cog_wholly_outside_cap = make_projected_cog(3413, [0.0, 0.0], 300_000.0, 0);
    let cam_global_in_cap = Camera3857 {
        bounds: [-CAP, -CAP, CAP, CAP],
        width: 800,
        height: 800,
    };
    //    (c) Camera wholly outside UTM zone (Europe, ~130° away from UTM 10N CM -123°)
    //        -> MUST emit 0 tiles (immune to TM inverse fold-back)!
    let (eux, euy) = geo
        .transformer_to(&CrsModel::WEB_MERCATOR)
        .point(10.0, 48.0)
        .ok()
        .unwrap();
    let cam_utm_far_away = view(eux, euy, 512, 512, 10_000.0);
    //    (d) South Pole EPSG:3031 partially clipped by -CAP at fine zoom (6 km/px)
    let cog_3031_partial = make_projected_cog(3031, [250_000.0, -250_000.0], 1_600_000.0, 0);
    let cam_3031_partial_cap = Camera3857 {
        bounds: [
            -3_000_000.0,
            -CAP - 600_000.0,
            3_000_000.0,
            -CAP + 900_000.0,
        ],
        width: 500,
        height: 250,
    };

    vec![
        ("1a_3031_south_pole_wide", cog_3031_pole, cam_3031_wide),
        (
            "1b_3031_south_pole_cap_zoom",
            cog_3031_exact_vertex,
            cam_3031_cap_zoom,
        ),
        (
            "2a_3413_north_pole_wide",
            cog_3413_pole.clone(),
            cam_3413_wide,
        ),
        (
            "2b_3413_shared_pole_corner",
            cog_3413_shared_pole,
            cam_3413_shared,
        ),
        ("3a_4326_antimeridian", cog_4326_am, cam_4326_am),
        ("3b_32601_antimeridian", cog_32601_am, cam_32601_am),
        ("3c_32660_antimeridian", cog_32660_am, cam_32660_am),
        (
            "4a_32610_utm_wide_gt45deg",
            cog_32610_pyr.clone(),
            cam_32610_wide,
        ),
        (
            "4b_32610_utm_global",
            cog_32610_pyr.clone(),
            cam_32610_global,
        ),
        (
            "4c_32610_utm_offset_55deg",
            cog_32610_pyr.clone(),
            cam_32610_offset_far,
        ),
        (
            "4d_32610_utm_sliver_west",
            cog_32610_large,
            cam_32610_sliver_west,
        ),
        ("5a_3413_partial_cap_clip", cog_3413_pole, cam_partial_cap),
        (
            "5b_3413_wholly_above_cap",
            cog_wholly_outside_cap,
            cam_global_in_cap,
        ),
        (
            "5c_32610_out_of_zone_europe",
            cog_32610_pyr,
            cam_utm_far_away,
        ),
        (
            "5d_3031_partial_cap_fine",
            cog_3031_partial,
            cam_3031_partial_cap,
        ),
    ]
}

#[test]
fn polar_antimeridian_stress_report() {
    println!(
        "\n| Scenario | Status | IFD | Tiles | RefVis | Missed | Uncov | SpanTri | MaxErrPx | RepErrPx | Verts | Tris | ProjPts | PlanMs |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (name, cog, cam) in build_stress_cases() {
        let (m, _) = evaluate_case(name, &cog, cam);
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {:.4} | {:.4} | {} | {} | {} | {:.2} |",
            m.name,
            m.status,
            m.resolved_ifd,
            m.tiles_emitted,
            m.ref_visible_tiles,
            m.missed_tiles,
            m.uncovered_samples,
            m.world_spanning_tris,
            m.max_err_px,
            m.reported_err_px,
            m.total_verts,
            m.total_tris,
            m.proj_points,
            m.plan_ms,
        );
    }
}

#[test]
fn stress_polar_singularity_tiles_3031_and_3413() {
    for (name, cog, cam) in build_stress_cases().into_iter().take(4) {
        let (m, view) = evaluate_case(name, &cog, cam);
        assert_eq!(m.status, "OK", "{name} failed: {}", m.status);
        let view = view.unwrap();
        assert_eq!(
            m.missed_tiles, 0,
            "{name}: missed {} visible tiles",
            m.missed_tiles
        );
        assert_eq!(
            m.uncovered_samples, 0,
            "{name}: {} uncovered visible samples",
            m.uncovered_samples
        );
        assert!(m.tiles_emitted > 0, "{name}: expected visible tiles");
        assert_eq!(
            m.world_spanning_tris, 0,
            "{name}: emitted world-spanning triangles"
        );
        assert!(
            m.max_err_px <= 0.25,
            "{name}: max_err_px = {:.4} > 0.25",
            m.max_err_px
        );
        assert!(
            view.max_err_micro_px <= 250_000,
            "{name}: reported err > 0.25 px"
        );
    }
}

#[test]
fn stress_antimeridian_tiles_4326_32601_32660() {
    for (name, cog, cam) in build_stress_cases().into_iter().skip(4).take(3) {
        let (m, view) = evaluate_case(name, &cog, cam);
        assert_eq!(m.status, "OK", "{name} failed: {}", m.status);
        let view = view.unwrap();
        assert_eq!(
            m.missed_tiles, 0,
            "{name}: missed {} visible tiles",
            m.missed_tiles
        );
        assert_eq!(
            m.uncovered_samples, 0,
            "{name}: {} uncovered visible samples",
            m.uncovered_samples
        );
        assert!(m.tiles_emitted > 0, "{name}: expected visible tiles");
        assert_eq!(
            m.world_spanning_tris, 0,
            "{name}: emitted world-spanning triangles"
        );
        assert!(
            m.max_err_px <= 0.25,
            "{name}: max_err_px = {:.4} > 0.25",
            m.max_err_px
        );
        assert!(
            view.max_err_micro_px <= 250_000,
            "{name}: reported err > 0.25 px"
        );
    }
}

#[test]
fn stress_wide_out_of_zone_utm_selects_coarse_ifd_and_misses_zero_tiles() {
    for (name, cog, cam) in build_stress_cases().into_iter().skip(7).take(4) {
        let (m, view) = evaluate_case(name, &cog, cam);
        assert_eq!(m.status, "OK", "{name} failed: {}", m.status);
        let view = view.unwrap();
        assert_eq!(
            m.resolved_ifd, 3,
            "{name}: wide zoomed-out UTM must pick coarsest IFD 3, got IFD {}",
            m.resolved_ifd
        );
        assert_eq!(
            m.missed_tiles, 0,
            "{name}: missed {} visible tiles",
            m.missed_tiles
        );
        assert_eq!(
            m.uncovered_samples, 0,
            "{name}: {} uncovered visible samples",
            m.uncovered_samples
        );
        assert!(m.tiles_emitted > 0, "{name}: expected visible tiles");
        assert_eq!(
            m.world_spanning_tris, 0,
            "{name}: emitted world-spanning triangles"
        );
        assert!(
            m.max_err_px <= 0.25,
            "{name}: max_err_px = {:.4} > 0.25",
            m.max_err_px
        );
        assert!(
            view.max_err_micro_px <= 250_000,
            "{name}: reported err > 0.25 px"
        );
    }
}

#[test]
fn stress_partial_cap_clip_and_wholly_outside_zero_block_gets() {
    let cases = build_stress_cases();
    // 5a & 5d: partially cap-clipped
    for idx in [11, 14] {
        let (name, cog, cam) = &cases[idx];
        let (m, view) = evaluate_case(name, cog, *cam);
        assert_eq!(m.status, "OK", "{name} failed: {}", m.status);
        let view = view.unwrap();
        assert_eq!(
            m.missed_tiles, 0,
            "{name}: missed {} visible tiles",
            m.missed_tiles
        );
        assert_eq!(
            m.uncovered_samples, 0,
            "{name}: {} uncovered visible samples",
            m.uncovered_samples
        );
        assert!(m.tiles_emitted > 0, "{name}: expected visible tiles");
        assert_eq!(
            m.world_spanning_tris, 0,
            "{name}: emitted world-spanning triangles"
        );
        assert!(
            m.max_err_px <= 0.25,
            "{name}: max_err_px = {:.4} > 0.25",
            m.max_err_px
        );
        assert!(
            view.max_err_micro_px <= 250_000,
            "{name}: reported err > 0.25 px"
        );
    }

    // 5b & 5c: wholly outside cap or out-of-zone -> 0 tiles emitted AND 0 HTTP block GETs!
    for idx in [12, 13] {
        let (name, cog, cam) = &cases[idx];
        let (m, _) = evaluate_case(name, cog, *cam);
        assert_eq!(m.status, "OK", "{name} failed: {}", m.status);
        assert_eq!(
            m.tiles_emitted, 0,
            "{name}: wholly outside view emitted {} tiles",
            m.tiles_emitted
        );

        let mut engine = Engine::new(Config::default());
        engine.register_source_index(SourceId(1), cog.clone());
        let mut net = SimNet::new(23, 64, 2048);
        net.add_source(SourceId(1), TIFF.to_vec(), "outside");
        engine.submit_native_camera(
            vec![binding()],
            *cam,
            Program::compile(&Expr::band(0)).unwrap(),
            vec![],
        );
        let stats = net
            .drive(&mut engine, |_, a| {
                assert!(
                    matches!(a, Action::PlannedGeometry(_)),
                    "{name}: unexpected non-empty action {a:?}"
                );
                Ok(())
            })
            .unwrap();
        assert_eq!(
            (stats.native.tiles_visible, stats.http_block_fetches),
            (0, 0),
            "{name}: expected 0 visible tiles and 0 block GETs"
        );
    }
}
