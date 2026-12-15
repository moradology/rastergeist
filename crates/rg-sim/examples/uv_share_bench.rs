//! Issue #88: reprojected execution with 1 vs 4 co-registered bands (and a 1e-9
//! shifted control band), nearest and bilinear, across UTM, polar and deep zoom.
//!
//! `cargo run --release -p rg-sim --example uv_share_bench [reps]`
//!
//! Prints planning and execution coordinate counters, UV scratch bytes, median
//! end-to-end query and planning wall times, and an FNV-1a hash of the output
//! bytes for bit-exact parity checks across builds.
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use cogzilla_raster::Affine2D;
use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, encode_geotiff_f32_with_options};
use pure_proj::CrsModel;
use rg_core::{PixelFormat, Rect, SourceId};
use rg_exec::{Config, Engine, OutputSpec, QuerySpec};
use rg_expr::{Expr, Program};
use rg_format::parse_cog;
use rg_kernel::ResampleMode;
use rg_plan::{InputBinding, Plan, PlanKind, ReprojTarget};
use rg_sim::SimNet;

const SIDE: u32 = 1024;
const OUT: u32 = 1024;
const PATCH: u32 = 256;

fn band_cog(epsg: u16, bbox: [f64; 4], band: u32) -> Vec<u8> {
    let mut raw = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let v = if (x * 7 + y * 3 + band * 5).is_multiple_of(97) {
                f32::NAN
            } else {
                band as f32 * 100.
                    + ((x as f32) * 0.37 + (y as f32) * 0.21 + band as f32).sin() * 50.
            };
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let opts = GeoTiffWriteOptions {
        tile_size: Some(256),
        ..GeoTiffWriteOptions::default()
    };
    encode_geotiff_f32_with_options(SIDE, SIDE, &raw, bbox, epsg, false, opts).to_vec()
}

struct Scenario {
    name: &'static str,
    epsg: u16,
    bbox: [f64; 4],
    span: [f64; 2],
}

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
    let c = [
        at(s.span[0], s.span[0]),
        at(s.span[1], s.span[0]),
        at(s.span[0], s.span[1]),
        at(s.span[1], s.span[1]),
    ];
    let min_x = c.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let max_x = c.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let min_y = c.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_y = c.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    ReprojTarget {
        dst_crs: dst,
        dst_pixel_to_crs: Affine2D::from_gdal([
            min_x,
            (max_x - min_x) / f64::from(OUT),
            0.,
            max_y,
            0.,
            -(max_y - min_y) / f64::from(OUT),
        ]),
        width: OUT,
        height: OUT,
        patch_size: PATCH,
        resample_halo: 1,
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

fn median(mut v: Vec<Duration>) -> f64 {
    v.sort();
    v[v.len() / 2].as_secs_f64() * 1e3
}

/// Bytes allocated for (u, v) scratch. Replaced by the baseline copy of this
/// bench, which predates `Engine::warp_scratch_bytes`.
fn uv_scratch_bytes(engine: &Engine, _plan: &Plan) -> u64 {
    engine.warp_scratch_bytes() as u64
}

fn main() {
    let reps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let scenarios = [
        Scenario {
            name: "utm",
            epsg: 32610,
            bbox: [500_000., 4_100_000., 510_240., 4_110_240.],
            span: [0.1, 0.9],
        },
        Scenario {
            name: "polar",
            epsg: 3413,
            bbox: [-512_000., -1_712_000., 512_000., -688_000.],
            span: [0.1, 0.9],
        },
        Scenario {
            name: "deep_zoom",
            epsg: 32610,
            bbox: [500_000., 4_100_000., 510_240., 4_110_240.],
            span: [0.5, 0.5 + 32. / SIDE as f64],
        },
    ];
    println!(
        "scenario,resample,bands,classes,plan_warp_calls,plan_proj_points,warp_calls,warp_px,proj_points,uv_scratch_bytes,plan_ms,e2e_ms,hash"
    );
    for s in &scenarios {
        let target = target(s);
        let [l, b, r, t] = s.bbox;
        let shifted = [l + 1e-9, b + 1e-9, r + 1e-9, t + 1e-9];
        let base: Vec<_> = (0..4).map(|k| band_cog(s.epsg, s.bbox, k)).collect();
        let control = band_cog(s.epsg, shifted, 3);
        let sets: [(&str, Vec<Vec<u8>>); 3] = [
            ("1", vec![base[0].clone()]),
            ("4", base.clone()),
            ("4_shift", {
                let mut v = base[..3].to_vec();
                v.push(control.clone());
                v
            }),
        ];
        for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            for (label, files) in &sets {
                let n = files.len();
                let inputs: Vec<_> = (0..n)
                    .map(|i| InputBinding::fixed(SourceId(i as u32), 0, 0))
                    .collect();
                let expr = if n == 1 {
                    Expr::band(0)
                } else {
                    // NDVI-like combination of every band.
                    Expr::div(
                        Expr::sub(Expr::band(0), Expr::band(1)),
                        Expr::add(Expr::band(2), Expr::band(3)),
                    )
                };
                let program = Program::compile(&expr).unwrap();
                let sources: BTreeMap<_, _> = files
                    .iter()
                    .enumerate()
                    .map(|(i, f)| (SourceId(i as u32), parse_cog(f).unwrap().into()))
                    .collect();
                let mut plan_times = Vec::new();
                let mut plan = None;
                for _ in 0..reps {
                    let t0 = Instant::now();
                    let p = Plan::build_reprojected(&sources, &inputs, &target, 256 << 20).unwrap();
                    plan_times.push(t0.elapsed());
                    plan = Some(p);
                }
                let plan = plan.unwrap();
                let PlanKind::Reprojected(meta) = &plan.kind else {
                    unreachable!()
                };
                let classes = (0..n)
                    .map(|i| meta.uv_class(i))
                    .collect::<std::collections::BTreeSet<_>>()
                    .len();
                let mut times = Vec::new();
                let mut last = None;
                for _ in 0..reps {
                    let mut net = SimNet::new(1, 1 << 20, 1 << 22);
                    for (i, f) in files.iter().enumerate() {
                        net.add_source(SourceId(i as u32), f.clone(), "v1");
                    }
                    let mut engine = Engine::new(Config {
                        arena_bytes: 256 << 20,
                        ..Config::default()
                    });
                    let query = QuerySpec {
                        inputs: inputs.clone(),
                        window: Rect::new(0, 0, OUT, OUT),
                        reproj: Some(target.clone()),
                        resample,
                        program: program.clone(),
                        output: OutputSpec {
                            format: PixelFormat::F32,
                            ramp: None,
                            histogram: None,
                        },
                    };
                    let t0 = Instant::now();
                    let (out, stats) = net.run_query(&mut engine, query).unwrap();
                    times.push(t0.elapsed());
                    last = Some((out, stats, uv_scratch_bytes(&engine, &plan)));
                }
                let (out, stats, uv_bytes) = last.unwrap();
                let st = &stats.native;
                println!(
                    "{},{:?},{},{},{},{},{},{},{},{},{:.3},{:.3},{:016x}",
                    s.name,
                    resample,
                    label,
                    classes,
                    meta.planning_warp_calls,
                    meta.planning_proj_points,
                    st.warp_calls,
                    st.warp_px,
                    st.proj_points,
                    uv_bytes,
                    median(plan_times),
                    median(times),
                    fnv(&out),
                );
            }
        }
    }
}
