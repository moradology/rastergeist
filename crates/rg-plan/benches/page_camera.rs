//! Deterministic orthographic and perspective page-demand benchmarks and
//! output oracles (`wanted_pages` and `filter_reach`, Issue #54, PR 1).
//!
//! Run with:
//!   cargo bench --locked -p rg-plan --bench page_camera
//!   cargo bench --locked -p rg-plan --bench page_camera -- --json --batches 30 --warmup 5 --batch-ms 100
use rg_core::SourceId;
use rg_core::mercator::{CAP, WORLD};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_format::{PlanarConfig, SourceIndex};
use rg_georef::InputBinding;
use rg_mesh::{Camera3857, SceneMesh, plan_paged_scene_with_masks};
use rg_plan::{GroundProjection, PageCamera, WantedPage, filter_reach, wanted_pages};
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

struct CountingAlloc;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: Every allocation is delegated unchanged to the system allocator.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Copy)]
struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(FNV_OFFSET)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }

    fn u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        self.write_bytes(&v.to_bits().to_le_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

fn hash_wanted(pages: &BTreeMap<WantedPage, f64>) -> u64 {
    let mut h = Fnv64::new();
    h.u32(pages.len() as u32);
    for (&(level, py, px), &prio) in pages {
        h.u32(level as u32);
        h.u32(py);
        h.u32(px);
        h.f64(prio);
    }
    h.finish()
}

fn hash_reach(reach: &[f64]) -> u64 {
    let mut h = Fnv64::new();
    h.u32(reach.len() as u32);
    for &r in reach {
        h.f64(r);
    }
    h.finish()
}

fn mercator(lon: f64, lat: f64) -> [f64; 2] {
    const R: f64 = 6_378_137.0;
    let x = R * lon.to_radians();
    let y = R * (std::f64::consts::FRAC_PI_4 + lat.to_radians() * 0.5).tan().ln();
    [x, y]
}

fn build_pyramid(
    width: u32,
    height: u32,
    tile: u32,
    bbox: [f64; 4],
    epsg: u16,
    levels: usize,
) -> SourceIndex {
    let mut ifds = Vec::with_capacity(levels);
    for lvl in 0..levels {
        let factor = 1u32 << lvl;
        let w = width.div_ceil(factor).max(1);
        let h = height.div_ceil(factor).max(1);
        let tw = tile.min(w.next_power_of_two()).max(16);
        let th = tile.min(h.next_power_of_two()).max(16);
        ifds.push(
            IfdMetaBuilder::new(w, h)
                .tile_size(tw, th)
                .bands(1)
                .planar(PlanarConfig::Chunky)
                .bbox(bbox)
                .build(),
        );
    }
    SourceIndex::Tiff(CogIndexBuilder::from_ifds(ifds).epsg(epsg).build())
}

fn build_scene(source: SourceIndex, camera: Camera3857) -> SceneMesh {
    let sid = SourceId(1);
    let sources = BTreeMap::from([(sid, source)]);
    let inputs = [InputBinding::auto(sid, 0)];
    let (_, mesh) =
        plan_paged_scene_with_masks(&sources, &inputs, camera, false).expect("plan_paged_scene");
    mesh.expect("visible scene mesh")
}

/// Build a column-major MapLibre normalized-Mercator -> clip matrix for a given
/// camera center/extent, bearing (degrees clockwise), and pitch (degrees from vertical).
fn ground_projection(camera: Camera3857, bearing_deg: f64, pitch_deg: f64) -> GroundProjection {
    let [l, b, r, t] = camera.bounds;
    let cx = (l + r) * 0.5 / WORLD + 0.5;
    let cy = 0.5 - (b + t) * 0.5 / WORLD;
    let hx = (r - l) * 0.5 / WORLD;
    let hy = (t - b) * 0.5 / WORLD;

    let beta = bearing_deg.to_radians();
    let cb = beta.cos();
    let sb = beta.sin();
    let alpha = pitch_deg.to_radians();
    let ca = alpha.cos();
    let sa = alpha.sin();

    // Camera distance in normalized screen-height units (keeps w > 0 over the viewport).
    let d = 2.0;

    // rx = (x - cx) * cb - (y - cy) * sb
    // ry = -(x - cx) * sb - (y - cy) * cb
    // X = rx / hx, Y = ry / hy
    let x_dx = cb / hx;
    let x_dy = -sb / hx;
    let x_c = -(cx * x_dx + cy * x_dy);

    let y_dx = -sb / hy;
    let y_dy = -cb / hy;
    let y_c = -(cx * y_dx + cy * y_dy);

    let mut m = [0.0; 16];
    if pitch_deg == 0.0 {
        // Pure orthographic (bearing only).
        m[0] = x_dx;
        m[4] = x_dy;
        m[12] = x_c;

        m[1] = y_dx;
        m[5] = y_dy;
        m[13] = y_c;

        m[15] = 1.0;
    } else {
        // Perspective ground homography:
        // u = d * X, v = d * ca * Y, w = d + sa * Y
        m[0] = d * x_dx;
        m[4] = d * x_dy;
        m[12] = d * x_c;

        m[1] = d * ca * y_dx;
        m[5] = d * ca * y_dy;
        m[13] = d * ca * y_c;

        m[3] = sa * y_dx;
        m[7] = sa * y_dy;
        m[15] = d + sa * y_c;
    }

    GroundProjection {
        matrix: m,
        viewport: [camera.width, camera.height],
    }
}

struct Case {
    id: &'static str,
    description: &'static str,
    mesh: SceneMesh,
    camera: PageCamera,
    page: u32,
    window_side: u32,
    finest: usize,
}

fn build_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    const PAGE: u32 = 256;
    const WINDOW: u32 = 32;

    // 1. Aligned EPSG:3857 (1440x900)
    let cam_3857 = Camera3857 {
        bounds: [-13_630_000.0, 4_470_000.0, -13_570_000.0, 4_507_500.0],
        width: 1440,
        height: 900,
    };
    let mesh_3857 = build_scene(
        build_pyramid(
            4096,
            4096,
            256,
            [-13_650_000.0, 4_450_000.0, -13_547_600.0, 4_552_400.0],
            3857,
            4,
        ),
        cam_3857,
    );

    // 2. UTM EPSG:32610 (1440x900)
    let lo_utm = mercator(-122.85, 36.75);
    let hi_utm = mercator(-122.05, 37.35);
    let cam_utm = Camera3857 {
        bounds: [lo_utm[0], lo_utm[1], hi_utm[0], hi_utm[1]],
        width: 1440,
        height: 900,
    };
    let mesh_utm = build_scene(
        build_pyramid(
            4096,
            4096,
            256,
            [500_000.0, 4_050_000.0, 602_400.0, 4_152_400.0],
            32610,
            4,
        ),
        cam_utm,
    );

    // 3. Mosaic-audit 1024x1024 UTM
    let lo_audit = mercator(-122.75, 36.80);
    let hi_audit = mercator(-122.15, 37.30);
    let cam_audit = Camera3857 {
        bounds: [lo_audit[0], lo_audit[1], hi_audit[0], hi_audit[1]],
        width: 1024,
        height: 1024,
    };
    let mesh_audit = build_scene(
        build_pyramid(
            4096,
            4096,
            512,
            [500_000.0, 4_050_000.0, 602_400.0, 4_152_400.0],
            32610,
            4,
        ),
        cam_audit,
    );

    // 4. Polar EPSG:3413 (1440x900)
    let lo_polar = mercator(-60.0, 74.0);
    let hi_polar = mercator(40.0, 85.0);
    let cam_polar = Camera3857 {
        bounds: [lo_polar[0], lo_polar[1], hi_polar[0], hi_polar[1]],
        width: 1440,
        height: 900,
    };
    let mesh_polar = build_scene(
        build_pyramid(
            4096,
            4096,
            256,
            [-1_200_000.0, -1_200_000.0, 1_200_000.0, 1_200_000.0],
            3413,
            4,
        ),
        cam_polar,
    );

    // 5. Three visible world copies (1440x900)
    let cam_3w = Camera3857 {
        bounds: [-1.45 * WORLD, -CAP * 0.7, 1.45 * WORLD, CAP * 0.7],
        width: 1440,
        height: 900,
    };
    let mesh_3w = build_scene(
        build_pyramid(
            4096,
            4096,
            256,
            [-CAP, -CAP * 0.85, CAP, CAP * 0.85],
            3857,
            5,
        ),
        cam_3w,
    );

    // Helper to register nearest + bilinear pairs.
    let mut add_pair =
        |id_bilin: &'static str,
         id_near: &'static str,
         desc: &'static str,
         mesh: &SceneMesh,
         camera: Camera3857,
         proj: Option<GroundProjection>| {
            cases.push(Case {
                id: id_bilin,
                description: desc,
                mesh: mesh.clone(),
                camera: PageCamera {
                    camera,
                    projection: proj,
                    nearest: false,
                },
                page: PAGE,
                window_side: WINDOW,
                finest: 0,
            });
            cases.push(Case {
                id: id_near,
                description: desc,
                mesh: mesh.clone(),
                camera: PageCamera {
                    camera,
                    projection: proj,
                    nearest: true,
                },
                page: PAGE,
                window_side: WINDOW,
                finest: 0,
            });
        };

    // Orthographic cases (nearest + bilinear)
    add_pair(
        "P01_ortho_3857_bilinear",
        "P01_ortho_3857_nearest",
        "Orthographic EPSG:3857 (1440x900)",
        &mesh_3857,
        cam_3857,
        None,
    );
    add_pair(
        "P02_ortho_utm_bilinear",
        "P02_ortho_utm_nearest",
        "Orthographic EPSG:32610 (1440x900)",
        &mesh_utm,
        cam_utm,
        None,
    );
    add_pair(
        "P03_ortho_utm1024_bilinear",
        "P03_ortho_utm1024_nearest",
        "Orthographic EPSG:32610 mosaic-audit (1024x1024)",
        &mesh_audit,
        cam_audit,
        None,
    );
    add_pair(
        "P04_ortho_polar_bilinear",
        "P04_ortho_polar_nearest",
        "Orthographic EPSG:3413 Arctic polar (1440x900)",
        &mesh_polar,
        cam_polar,
        None,
    );
    add_pair(
        "P05_ortho_3worlds_bilinear",
        "P05_ortho_3worlds_nearest",
        "Orthographic three visible world copies (1440x900)",
        &mesh_3w,
        cam_3w,
        None,
    );

    // Bearing 37 deg (orthographic projected)
    add_pair(
        "P06_bearing37_3857_bilinear",
        "P06_bearing37_3857_nearest",
        "Bearing 37 deg EPSG:3857 (1440x900)",
        &mesh_3857,
        cam_3857,
        Some(ground_projection(cam_3857, 37.0, 0.0)),
    );
    add_pair(
        "P07_bearing37_utm_bilinear",
        "P07_bearing37_utm_nearest",
        "Bearing 37 deg EPSG:32610 (1440x900)",
        &mesh_utm,
        cam_utm,
        Some(ground_projection(cam_utm, 37.0, 0.0)),
    );

    // Pitch 60 deg + Bearing 37 deg (perspective)
    add_pair(
        "P08_pitch60_b37_3857_bilinear",
        "P08_pitch60_b37_3857_nearest",
        "Pitch 60 deg + Bearing 37 deg EPSG:3857 (1440x900)",
        &mesh_3857,
        cam_3857,
        Some(ground_projection(cam_3857, 37.0, 60.0)),
    );
    add_pair(
        "P09_pitch60_b37_utm_bilinear",
        "P09_pitch60_b37_utm_nearest",
        "Pitch 60 deg + Bearing 37 deg EPSG:32610 (1440x900)",
        &mesh_utm,
        cam_utm,
        Some(ground_projection(cam_utm, 37.0, 60.0)),
    );
    add_pair(
        "P10_pitch60_b37_polar_bilinear",
        "P10_pitch60_b37_polar_nearest",
        "Pitch 60 deg + Bearing 37 deg EPSG:3413 (1440x900)",
        &mesh_polar,
        cam_polar,
        Some(ground_projection(cam_polar, 37.0, 60.0)),
    );

    cases
}

struct TimingStats {
    iters_per_batch: u32,
    samples_ns: Vec<f64>,
    median_ns: f64,
    p95_ns: f64,
    allocs_per_op: f64,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn measure<F: FnMut()>(
    warmup: usize,
    batches: usize,
    batch_ms: u64,
    mut run: F,
) -> TimingStats {
    let target = Duration::from_millis(batch_ms);
    let mut iters: u32 = 1;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            run();
        }
        let elapsed = t0.elapsed();
        if elapsed >= target || iters >= 100_000 {
            break;
        }
        let scale = if elapsed.is_zero() {
            8
        } else {
            ((target.as_nanos() / elapsed.as_nanos().max(1)) as u32).clamp(2, 8)
        };
        iters = iters.saturating_mul(scale).min(100_000);
    }

    for _ in 0..warmup {
        for _ in 0..iters {
            run();
        }
    }

    let mut samples_ns = Vec::with_capacity(batches);
    let mut total_allocs = 0usize;
    for _ in 0..batches {
        let a0 = ALLOCS.load(Relaxed);
        let t0 = Instant::now();
        for _ in 0..iters {
            run();
        }
        let elapsed = t0.elapsed();
        total_allocs += ALLOCS.load(Relaxed).saturating_sub(a0);
        samples_ns.push(elapsed.as_secs_f64() * 1e9 / f64::from(iters));
    }

    let mut sorted = samples_ns.clone();
    sorted.sort_by(f64::total_cmp);
    TimingStats {
        iters_per_batch: iters,
        samples_ns,
        median_ns: percentile(&sorted, 0.50),
        p95_ns: percentile(&sorted, 0.95),
        allocs_per_op: total_allocs as f64 / (batches as f64 * f64::from(iters)),
    }
}

struct CaseReport {
    id: &'static str,
    description: &'static str,
    is_pitched: bool,
    nearest: bool,
    wanted_count: usize,
    level_counts: BTreeMap<usize, usize>,
    wanted_pages_hash: u64,
    filter_reach_hash: u64,
    filter_reach: Vec<f64>,
    ops: Vec<(&'static str, TimingStats)>,
}

fn run_case(case: &Case, warmup: usize, batches: usize, batch_ms: u64) -> CaseReport {
    let pages = wanted_pages(
        &case.mesh,
        case.camera,
        case.page,
        case.window_side,
        case.finest,
    );
    let reach = filter_reach(&case.mesh, case.camera);
    let mut level_counts = BTreeMap::new();
    for &(lvl, _, _) in pages.keys() {
        *level_counts.entry(lvl).or_insert(0) += 1;
    }

    let t_wanted = measure(warmup, batches, batch_ms, || {
        let out = wanted_pages(
            black_box(&case.mesh),
            black_box(case.camera),
            black_box(case.page),
            black_box(case.window_side),
            black_box(case.finest),
        );
        black_box(out);
    });

    let t_reach = measure(warmup, batches, batch_ms, || {
        let out = filter_reach(black_box(&case.mesh), black_box(case.camera));
        black_box(out);
    });

    CaseReport {
        id: case.id,
        description: case.description,
        is_pitched: case.camera.is_pitched(),
        nearest: case.camera.nearest,
        wanted_count: pages.len(),
        level_counts,
        wanted_pages_hash: hash_wanted(&pages),
        filter_reach_hash: hash_reach(&reach),
        filter_reach: reach,
        ops: vec![("wanted_pages", t_wanted), ("filter_reach", t_reach)],
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out
}

fn print_json(reports: &[CaseReport], warmup: usize, batches: usize, batch_ms: u64) {
    println!("{{");
    println!("  \"schema\": \"rg-target-grid-bench-v1\",");
    println!("  \"suite\": \"rg-plan/page_camera\",");
    println!(
        "  \"config\": {{\"warmup\": {warmup}, \"batches\": {batches}, \"batch_ms\": {batch_ms}}},"
    );
    println!("  \"cases\": {{");
    for (ci, r) in reports.iter().enumerate() {
        let comma_case = if ci + 1 < reports.len() { "," } else { "" };
        println!("    \"{}\": {{", r.id);
        println!("      \"description\": \"{}\",", json_escape(r.description));
        println!("      \"fingerprint\": {{");
        println!("        \"is_pitched\": {},", r.is_pitched);
        println!("        \"nearest\": {},", r.nearest);
        println!("        \"wanted_count\": {},", r.wanted_count);
        print!("        \"level_counts\": {{");
        for (li, (&lvl, &cnt)) in r.level_counts.iter().enumerate() {
            if li > 0 {
                print!(", ");
            }
            print!("\"{lvl}\": {cnt}");
        }
        println!("}},");
        println!(
            "        \"wanted_pages_hash\": \"{:016x}\",",
            r.wanted_pages_hash
        );
        println!(
            "        \"filter_reach_hash\": \"{:016x}\",",
            r.filter_reach_hash
        );
        print!("        \"filter_reach\": [");
        for (ri, &v) in r.filter_reach.iter().enumerate() {
            if ri > 0 {
                print!(", ");
            }
            print!("{v:.6}");
        }
        println!("]");
        println!("      }},");
        println!("      \"timings\": {{");
        for (oi, (name, t)) in r.ops.iter().enumerate() {
            let comma_op = if oi + 1 < r.ops.len() { "," } else { "" };
            print!(
                "        \"{name}\": {{\"iters_per_batch\": {}, \"median_ns\": {:.2}, \"p95_ns\": {:.2}, \"allocs_per_op\": {:.2}, \"samples_ns\": [",
                t.iters_per_batch, t.median_ns, t.p95_ns, t.allocs_per_op
            );
            for (si, &v) in t.samples_ns.iter().enumerate() {
                if si > 0 {
                    print!(", ");
                }
                print!("{v:.2}");
            }
            println!("]}}{comma_op}");
        }
        println!("      }}");
        println!("    }}{comma_case}");
    }
    println!("  }}");
    println!("}}");
}

fn print_table(reports: &[CaseReport]) {
    println!(
        "{:<32} {:>6} {:>6} {:>16} {:>16} {:>10} {:>10}",
        "case", "pitch", "pages", "wanted_hash", "reach_hash", "wanted_us", "reach_us"
    );
    for r in reports {
        println!(
            "{:<32} {:>6} {:>6} {:016x} {:016x} {:>10.2} {:>10.3}",
            r.id,
            r.is_pitched,
            r.wanted_count,
            r.wanted_pages_hash,
            r.filter_reach_hash,
            r.ops[0].1.median_ns / 1e3,
            r.ops[1].1.median_ns / 1e3,
        );
    }
}

fn main() {
    let mut json = false;
    let mut warmup = 2usize;
    let mut batches = 5usize;
    let mut batch_ms = 20u64;
    let mut filter: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => {}
            "--json" => json = true,
            "--warmup" => {
                warmup = args
                    .next()
                    .expect("--warmup value")
                    .parse()
                    .expect("valid usize");
            }
            "--batches" => {
                batches = args
                    .next()
                    .expect("--batches value")
                    .parse()
                    .expect("valid usize");
            }
            "--batch-ms" => {
                batch_ms = args
                    .next()
                    .expect("--batch-ms value")
                    .parse()
                    .expect("valid u64");
            }
            "--filter" => {
                filter = Some(args.next().expect("--filter value"));
            }
            other => panic!("unknown argument: {other}"),
        }
    }

    let cases = build_cases();
    let mut reports = Vec::new();
    for case in &cases {
        if let Some(ref f) = filter
            && !case.id.contains(f.as_str())
        {
            continue;
        }
        reports.push(run_case(case, warmup, batches, batch_ms));
    }

    if json {
        print_json(&reports, warmup, batches, batch_ms);
    } else {
        print_table(&reports);
    }
}
