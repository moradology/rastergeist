//! Reprojection coordinates are shared only between inputs whose grids, CRS models
//! and window origins match bit for bit. Values, nodata and masks stay per band.
use super::*;
use cogzilla_raster::Affine2D;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, encode_geotiff_f32_with_alpha_mask_options,
};
use pure_proj::CrsModel;
use rg_core::{PixelFormat, Rect};
use rg_exec::{Config, OutputSpec};
use rg_expr::{Expr, Program};
use rg_format::parse_cog;
use rg_kernel::ResampleMode;
use rg_plan::{InputBinding, Plan, PlanKind, ReprojTarget, UnitKind};

const SIDE: u32 = 256;
const OUT: (u32, u32) = (200, 136);

/// Per-band values, NaN holes and a binary alpha mask at band-specific positions.
fn band_cog(epsg: u16, bbox: [f64; 4], band: u32) -> Vec<u8> {
    let mut raw = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut alpha = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let v = if (x * 7 + y * 3 + band * 5).is_multiple_of(23) {
                f32::NAN
            } else {
                band as f32 * 1000.
                    + ((x as f32) * 0.37 + (y as f32) * 0.21 + band as f32).sin() * 50.
            };
            raw.extend_from_slice(&v.to_le_bytes());
            alpha.push(if (x + 2 * y + 3 * band).is_multiple_of(31) {
                0.
            } else {
                255.
            });
        }
    }
    let grid = GeoTiffGridSpec {
        width: SIDE,
        height: SIDE,
        bbox,
        epsg,
        return_mask: true,
        options: GeoTiffWriteOptions {
            tile_size: Some(64),
            ..GeoTiffWriteOptions::default()
        },
    };
    encode_geotiff_f32_with_alpha_mask_options(&raw, Some(&alpha), grid).to_vec()
}

struct Scenario {
    name: &'static str,
    epsg: u16,
    bbox: [f64; 4],
    /// Destination extent as fractions of the source raster, before projection.
    span: [f64; 2],
}

const SCENARIOS: [Scenario; 4] = [
    Scenario {
        name: "utm",
        epsg: 32610,
        bbox: [500_000., 4_100_000., 502_560., 4_102_560.],
        span: [0.2, 0.8],
    },
    Scenario {
        name: "polar",
        epsg: 3413,
        bbox: [-128_000., -1_628_000., 128_000., -1_372_000.],
        span: [0.1, 0.9],
    },
    // About 25 destination pixels per source texel.
    Scenario {
        name: "deep_zoom",
        epsg: 32610,
        bbox: [500_000., 4_100_000., 502_560., 4_102_560.],
        span: [0.5, 0.5 + 8. / SIDE as f64],
    },
    Scenario {
        name: "geographic",
        epsg: 4326,
        bbox: [-122.5, 37.5, -122.25, 37.75],
        span: [0.25, 0.75],
    },
];

fn target(s: &Scenario) -> ReprojTarget {
    let src = CrsModel::from_epsg(u32::from(s.epsg)).unwrap();
    let dst = CrsModel::WEB_MERCATOR;
    let [l, b, r, t] = s.bbox;
    let at = |f: f64, g: f64| {
        src.transformer_to(&dst)
            .point(l + (r - l) * f, t - (t - b) * g)
            .ok()
            .unwrap()
    };
    let corners = [
        at(s.span[0], s.span[0]),
        at(s.span[1], s.span[0]),
        at(s.span[0], s.span[1]),
        at(s.span[1], s.span[1]),
    ];
    let min_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let max_x = corners
        .iter()
        .map(|c| c.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let min_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let max_y = corners
        .iter()
        .map(|c| c.1)
        .fold(f64::NEG_INFINITY, f64::max);
    ReprojTarget {
        dst_crs: dst,
        dst_pixel_to_crs: Affine2D::from_gdal([
            min_x,
            (max_x - min_x) / f64::from(OUT.0),
            0.,
            max_y,
            0.,
            -(max_y - min_y) / f64::from(OUT.1),
        ]),
        width: OUT.0,
        height: OUT.1,
        patch_size: 64,
        resample_halo: 1,
    }
}

struct Run {
    out: Vec<u8>,
    stats: rg_exec::NativeStats,
    /// Allocated (u, v) scratch after the query, from a fresh engine.
    uv_bytes: usize,
}

fn run(
    files: &[(SourceId, Vec<u8>)],
    inputs: &[InputBinding],
    target: &ReprojTarget,
    resample: ResampleMode,
    band: usize,
) -> Run {
    let mut net = SimNet::new(11, 512, 16384);
    for (id, bytes) in files {
        net.add_source(*id, bytes.clone(), "v1");
    }
    let mut engine = Engine::new(Config {
        arena_bytes: 32 << 20,
        ..Config::default()
    });
    let (out, stats) = net
        .run_query(
            &mut engine,
            QuerySpec {
                inputs: inputs.to_vec(),
                window: Rect::new(0, 0, target.width, target.height),
                reproj: Some(target.clone()),
                resample,
                program: Program::compile(&Expr::band(band as u8)).unwrap(),
                output: OutputSpec {
                    format: PixelFormat::F32,
                    ramp: None,
                    histogram: None,
                },
            },
        )
        .unwrap();
    Run {
        out,
        stats: stats.native,
        uv_bytes: engine.warp_scratch_bytes(),
    }
}

fn plan(
    files: &[(SourceId, Vec<u8>)],
    inputs: &[InputBinding],
    target: &ReprojTarget,
) -> (Plan, Vec<usize>) {
    let sources: BTreeMap<_, _> = files
        .iter()
        .map(|(id, bytes)| (*id, parse_cog(bytes).unwrap().into()))
        .collect();
    let plan = Plan::build_reprojected(&sources, inputs, target, 32 << 20).unwrap();
    let PlanKind::Reprojected(meta) = &plan.kind else {
        panic!("expected a reprojected plan");
    };
    let classes = (0..inputs.len()).map(|i| meta.uv_class(i)).collect();
    (plan, classes)
}

fn planning_counts(plan: &Plan) -> (u64, u64) {
    let PlanKind::Reprojected(meta) = &plan.kind else {
        unreachable!()
    };
    (meta.planning_warp_calls, meta.planning_proj_points)
}

fn bindings(n: u32) -> Vec<InputBinding> {
    (0..n)
        .map(|i| InputBinding::fixed(SourceId(i), 0, 0))
        .collect()
}

fn valid_bitmap(out: &[u8]) -> Vec<bool> {
    let (words, _) = out.as_chunks::<4>();
    words
        .iter()
        .map(|&w| f32::from_le_bytes(w).is_finite())
        .collect()
}

#[test]
fn co_registered_bands_share_coordinates_once_with_per_band_parity() {
    for s in &SCENARIOS {
        let target = target(s);
        let files: Vec<_> = (0..4)
            .map(|k| (SourceId(k), band_cog(s.epsg, s.bbox, k)))
            .collect();
        // Planning: one class, and one quarter of the coordinate work.
        let (plan1, _) = plan(&files[..1], &bindings(1), &target);
        let (plan4, classes) = plan(&files, &bindings(4), &target);
        assert_eq!(classes, [0, 0, 0, 0], "{}", s.name);
        let (calls1, points1) = planning_counts(&plan1);
        let (calls4, points4) = planning_counts(&plan4);
        assert!(calls1 > 0 && points1 > 0, "{}", s.name);
        assert_eq!((calls4, points4), (calls1, points1), "{}", s.name);
        for (u1, u4) in plan1.units.iter().zip(&plan4.units) {
            let (UnitKind::Warped(w1), UnitKind::Warped(w4)) = (&u1.kind, &u4.kind) else {
                panic!("expected warped units");
            };
            assert_eq!(u1.output_rect, u4.output_rect);
            for w in w4 {
                assert_eq!(w.src_rect, w1[0].src_rect, "{}", s.name);
            }
        }

        for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            let label = format!("{} {resample:?}", s.name);
            let single: Vec<_> = (0..4)
                .map(|k| {
                    let file = &files[k as usize];
                    run(
                        std::slice::from_ref(file),
                        &[InputBinding::fixed(file.0, 0, 0)],
                        &target,
                        resample,
                        0,
                    )
                })
                .collect();
            let one = &single[0].stats;
            assert!(one.warp_calls > 0 && single[0].uv_bytes > 0, "{label}");
            // Distinct per-band holes: every band's validity bitmap differs from band 0's.
            let valid0 = valid_bitmap(&single[0].out);
            assert!(valid0.iter().any(|&v| v), "{label}");
            assert!(valid0.iter().any(|&v| !v), "{label}");
            for k in 1..4 {
                assert_ne!(single[k].out, single[0].out, "{label}");
                assert_ne!(valid_bitmap(&single[k].out), valid0, "{label}");
            }
            for (k, expected) in single.iter().enumerate() {
                let shared = run(&files, &bindings(4), &target, resample, k);
                assert!(
                    shared.out == expected.out,
                    "{label}: band {k} pixels or mask diverged with shared coordinates"
                );
                let st = &shared.stats;
                assert_eq!(st.warp_calls, one.warp_calls, "{label}");
                assert_eq!(st.warp_px, one.warp_px, "{label}");
                assert_eq!(st.proj_points, one.proj_points, "{label}");
                assert_eq!(shared.uv_bytes, single[0].uv_bytes, "{label}");
            }
        }
    }
}

/// A control band displaced by one ULP or by 1e-9 CRS units samples almost the
/// same texels, and the tolerant grid predicate calls it the same grid. It must
/// still compute its own coordinates.
#[test]
fn shifted_control_band_never_shares_coordinates() {
    for s in &SCENARIOS[..3] {
        let target = target(s);
        let [l, b, r, t] = s.bbox;
        let shifts: [(&str, [f64; 4]); 3] = [
            ("1ulp_x", [l.next_up(), b, r.next_up(), t]),
            ("1ulp_y", [l, b.next_down(), r, t.next_down()]),
            ("1e-9", [l + 1e-9, b + 1e-9, r + 1e-9, t + 1e-9]),
        ];
        for (shift, bbox) in shifts {
            let label = format!("{} {shift}", s.name);
            let mut files: Vec<_> = (0..3)
                .map(|k| (SourceId(k), band_cog(s.epsg, s.bbox, k)))
                .collect();
            files.push((SourceId(3), band_cog(s.epsg, bbox, 3)));
            let cogs: Vec<_> = files.iter().map(|(_, f)| parse_cog(f).unwrap()).collect();
            let grid = |i: usize| rg_georef::GeoGrid::new(&cogs[i].clone().into(), 0).unwrap();
            assert!(
                !grid(0).bit_identical_unprojection(&grid(3)),
                "{label}: the shift must survive encoding"
            );
            assert!(grid(0).same_pixel_edge_grid(&grid(3)), "{label}");
            assert!(grid(0).bit_identical_unprojection(&grid(1)), "{label}");

            let (_, classes) = plan(&files, &bindings(4), &target);
            assert_eq!(classes, [0, 0, 0, 3], "{label}");
            for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
                let label = format!("{label} {resample:?}");
                let alone = |k: usize| {
                    run(
                        std::slice::from_ref(&files[k]),
                        &[InputBinding::fixed(files[k].0, 0, 0)],
                        &target,
                        resample,
                        0,
                    )
                };
                let (base, control) = (alone(0), alone(3));
                for k in [0, 3] {
                    let mixed = run(&files, &bindings(4), &target, resample, k);
                    let expected = if k == 0 { &base } else { &control };
                    assert!(mixed.out == expected.out, "{label}: band {k} diverged");
                    let st = &mixed.stats;
                    assert_eq!(
                        st.warp_calls,
                        base.stats.warp_calls + control.stats.warp_calls,
                        "{label}"
                    );
                    assert_eq!(
                        st.proj_points,
                        base.stats.proj_points + control.stats.proj_points,
                        "{label}"
                    );
                    assert_eq!(mixed.uv_bytes, 2 * base.uv_bytes, "{label}");
                }
            }
        }
    }
}

/// Two classes interleaved in slot order still compute each grid once per patch.
#[test]
fn interleaved_classes_share_with_their_first_slot() {
    let s = &SCENARIOS[0];
    let target = target(s);
    let [l, b, r, t] = s.bbox;
    let shifted = [l + 1e-9, b, r + 1e-9, t];
    let files: Vec<_> = (0..4)
        .map(|k| {
            let bbox = if k % 2 == 1 { shifted } else { s.bbox };
            (SourceId(k), band_cog(s.epsg, bbox, k))
        })
        .collect();
    let (_, classes) = plan(&files, &bindings(4), &target);
    assert_eq!(classes, [0, 1, 0, 1]);
    let single = run(
        &files[..1],
        &bindings(1),
        &target,
        ResampleMode::Bilinear,
        0,
    );
    for k in 0..4 {
        let file = &files[k];
        let alone = run(
            std::slice::from_ref(file),
            &[InputBinding::fixed(file.0, 0, 0)],
            &target,
            ResampleMode::Bilinear,
            0,
        );
        let mixed = run(&files, &bindings(4), &target, ResampleMode::Bilinear, k);
        assert!(mixed.out == alone.out, "band {k} diverged");
        assert_eq!(mixed.stats.warp_calls, 2 * single.stats.warp_calls);
        assert_eq!(mixed.uv_bytes, 2 * single.uv_bytes);
    }
}
