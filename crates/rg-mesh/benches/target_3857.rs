//! Deterministic Web Mercator (`EPSG:3857`) mesh, projection, and clipping
//! benchmark and output-oracle suite (Issue #54, PR 1).
//!
//! Run with:
//!   cargo bench --locked -p rg-mesh --bench target_3857
//!   cargo bench --locked -p rg-mesh --bench target_3857 -- --json --batches 30 --warmup 5 --batch-ms 100
use cogzilla_raster::Affine2D;
use rg_core::mercator::{CAP, WORLD};
use rg_core::{SourceId, TileCoord};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_format::{PlanarConfig, SourceIndex};
use rg_georef::InputBinding;
use rg_mesh::{
    Camera3857, ClipMask, DEFAULT_GPU_BYTES, MeshLevel, NativeView, SceneMesh, clip_masks,
    plan_native_view_with_residency, plan_paged_scene_with_masks,
};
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

    fn u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    fn u16(&mut self, v: u16) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn f32(&mut self, v: f32) {
        self.write_bytes(&v.to_bits().to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        self.write_bytes(&v.to_bits().to_le_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

fn hash_native_view_geometry(view: &NativeView) -> u64 {
    let mut h = Fnv64::new();
    h.u32(view.tiles.len() as u32);
    for t in &view.tiles {
        h.u16(t.tile.primary_ifd);
        h.u32(t.tile.tx);
        h.u32(t.tile.ty);
        h.u32(t.level as u32);
        h.u32(t.topology.to_wire());
        h.f64(t.origin[0]);
        h.f64(t.origin[1]);
        for b in t.bounds {
            h.f32(b);
        }
        h.u32(t.vertices.len() as u32);
        for v in &t.vertices {
            for f in v.off_hi.into_iter().chain(v.off_lo).chain(v.px) {
                h.f32(f);
            }
        }
        h.u32(t.indices.len() as u32);
        for &idx in &t.indices {
            h.u16(idx);
        }
    }
    h.finish()
}

fn hash_scene_mesh(mesh: Option<&SceneMesh>) -> (u64, u64, u32) {
    let Some(m) = mesh else {
        return (0, 0, 0);
    };
    let mut geom = Fnv64::new();
    geom.f64(m.origin[0]);
    geom.f64(m.origin[1]);
    for b in m.bounds {
        geom.f32(b);
    }
    geom.u32(m.rect.x0);
    geom.u32(m.rect.y0);
    geom.u32(m.rect.x1);
    geom.u32(m.rect.y1);
    geom.u32(m.vertices.len() as u32);
    for v in &m.vertices {
        for f in v.off_hi.into_iter().chain(v.off_lo).chain(v.px) {
            geom.f32(f);
        }
    }
    geom.u32(m.indices.len() as u32);
    for &idx in &m.indices {
        geom.u16(idx);
    }

    let mut levels = Fnv64::new();
    levels.u32(m.levels.len() as u32);
    levels.u16(m.ref_level);
    for l in &m.levels {
        levels.u16(l.ifd);
        levels.u32(l.dims[0]);
        levels.u32(l.dims[1]);
        levels.u32(l.tile[0]);
        levels.u32(l.tile[1]);
        levels.i32(l.anchor[0]);
        levels.i32(l.anchor[1]);
        levels.f32(l.phase[0]);
        levels.f32(l.phase[1]);
        levels.f32(l.scale[0]);
        levels.f32(l.scale[1]);
        levels.f32(l.octave);
    }

    (geom.finish(), levels.finish(), m.key.raw())
}

fn hash_clip_masks(masks: &[ClipMask]) -> u64 {
    let mut h = Fnv64::new();
    h.u32(masks.len() as u32);
    for mask in masks {
        match mask {
            ClipMask::Empty => h.u8(0),
            ClipMask::Full => h.u8(1),
            ClipMask::Rows(rows) => {
                h.u8(2);
                h.u32(rows.height() as u32);
                for y in 0..rows.height() {
                    let spans = rows.row(y);
                    h.u32(spans.len() as u32);
                    for s in spans {
                        h.u32(s.start);
                        h.u32(s.end);
                    }
                }
            }
        }
    }
    h.finish()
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

fn build_rotated_odd_pyramid() -> SourceIndex {
    // 2049x1537 base with odd overview 1025x769 and 513x385, rotated ~14 degrees in EPSG:3857.
    let theta = 14.0_f64.to_radians();
    let cos = theta.cos();
    let sin = theta.sin();
    let base_res = 20.0;
    let origin_x = 1_100_000.0;
    let origin_y = 6_200_000.0;
    let dims = [(2049u32, 1537u32), (1025u32, 769u32), (513u32, 385u32)];
    let ifds = dims
        .into_iter()
        .map(|(w, h)| {
            let sx = base_res * (2049.0 / f64::from(w));
            let sy = base_res * (1537.0 / f64::from(h));
            let affine =
                Affine2D::from_gdal([origin_x, sx * cos, sx * sin, origin_y, sy * sin, -sy * cos]);
            IfdMetaBuilder::new(w, h)
                .tile_size(256, 256)
                .bands(1)
                .planar(PlanarConfig::Chunky)
                .pixel_to_crs(affine)
                .build()
        })
        .collect();
    SourceIndex::Tiff(CogIndexBuilder::from_ifds(ifds).epsg(3857).build())
}

struct Case {
    id: &'static str,
    description: &'static str,
    sources: BTreeMap<SourceId, SourceIndex>,
    inputs: Vec<InputBinding>,
    camera: Camera3857,
    gpu_bytes: u64,
    have: Vec<TileCoord>,
}

fn mercator(lon: f64, lat: f64) -> [f64; 2] {
    const R: f64 = 6_378_137.0;
    let x = R * lon.to_radians();
    let y = R * (std::f64::consts::FRAC_PI_4 + lat.to_radians() * 0.5).tan().ln();
    [x, y]
}

fn build_cases() -> Vec<Case> {
    let sid = SourceId(1);
    let binding = vec![InputBinding::auto(sid, 0)];
    let mut cases = Vec::new();

    // M01: EPSG:3857 -> 3857, aligned north-up (1440x900)
    {
        let bbox = [-13_650_000.0, 4_450_000.0, -13_547_600.0, 4_552_400.0];
        let src = build_pyramid(4096, 4096, 256, bbox, 3857, 4);
        cases.push(Case {
            id: "M01_3857_aligned",
            description: "EPSG:3857 -> 3857 aligned north-up (1440x900)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [-13_630_000.0, 4_470_000.0, -13_570_000.0, 4_507_500.0],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M02: EPSG:4326 -> 3857 (1440x900)
    {
        let bbox = [-124.0, 35.0, -118.0, 41.0];
        let src = build_pyramid(4096, 4096, 256, bbox, 4326, 4);
        let lo = mercator(-122.8, 36.2);
        let hi = mercator(-119.2, 39.0);
        cases.push(Case {
            id: "M02_4326_to_3857",
            description: "EPSG:4326 -> 3857 (1440x900)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [lo[0], lo[1], hi[0], hi[1]],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M03: EPSG:32610 -> 3857 (UTM 10N, 1440x900)
    {
        let bbox = [500_000.0, 4_050_000.0, 602_400.0, 4_152_400.0];
        let src = build_pyramid(4096, 4096, 256, bbox, 32610, 4);
        let lo = mercator(-122.85, 36.75);
        let hi = mercator(-122.05, 37.35);
        cases.push(Case {
            id: "M03_32610_utm",
            description: "EPSG:32610 -> 3857 conservative footprint & masks (1440x900)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [lo[0], lo[1], hi[0], hi[1]],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M03_1024: EPSG:32610 -> 3857 at 1024x1024 matching mosaic audit viewport
    {
        let bbox = [500_000.0, 4_050_000.0, 602_400.0, 4_152_400.0];
        let src = build_pyramid(4096, 4096, 512, bbox, 32610, 4);
        let lo = mercator(-122.75, 36.80);
        let hi = mercator(-122.15, 37.30);
        cases.push(Case {
            id: "M03_32610_1024",
            description: "EPSG:32610 -> 3857 mosaic-audit 1024x1024 viewport",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [lo[0], lo[1], hi[0], hi[1]],
                width: 1024,
                height: 1024,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M04: EPSG:3413 -> 3857 (Arctic polar stereographic, 1440x900)
    {
        let bbox = [-1_200_000.0, -1_200_000.0, 1_200_000.0, 1_200_000.0];
        let src = build_pyramid(4096, 4096, 256, bbox, 3413, 4);
        let lo = mercator(-60.0, 74.0);
        let hi = mercator(40.0, 85.0);
        cases.push(Case {
            id: "M04_3413_arctic",
            description: "EPSG:3413 -> 3857 Arctic polar planning & clipping (1440x900)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [lo[0], lo[1], hi[0], hi[1]],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M05: EPSG:3031 -> 3857 (Antarctic polar stereographic, 1440x900)
    {
        let bbox = [-1_500_000.0, -1_500_000.0, 1_500_000.0, 1_500_000.0];
        let src = build_pyramid(4096, 4096, 256, bbox, 3031, 4);
        let lo = mercator(-70.0, -85.0);
        let hi = mercator(50.0, -72.0);
        cases.push(Case {
            id: "M05_3031_antarctic",
            description: "EPSG:3031 -> 3857 Southern polar clipping (1440x900)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [lo[0], lo[1], hi[0], hi[1]],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M06: Antimeridian crossing (global EPSG:4326, camera spanning +165..+195 deg)
    {
        let bbox = [-180.0, -60.0, 180.0, 60.0];
        let src = build_pyramid(4096, 2048, 256, bbox, 4326, 4);
        let lo = mercator(165.0, -25.0);
        let hi = mercator(195.0, 25.0);
        cases.push(Case {
            id: "M06_antimeridian",
            description: "Antimeridian crossing world pieces, geometry & masks (1440x900)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [lo[0], lo[1], hi[0], hi[1]],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M07: Three visible world copies (~2.9 worlds wide)
    {
        let bbox = [-CAP, -CAP * 0.85, CAP, CAP * 0.85];
        let src = build_pyramid(4096, 4096, 256, bbox, 3857, 5);
        cases.push(Case {
            id: "M07_three_worlds",
            description: "Three visible world copies (~2.9x WORLD, 1440x900)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [-1.45 * WORLD, -CAP * 0.7, 1.45 * WORLD, CAP * 0.7],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M08: Deep zoom at sub-meter resolution (0.25 m pixels in EPSG:32610)
    {
        let bbox = [551_000.0, 4_180_000.0, 552_024.0, 4_181_024.0];
        let src = build_pyramid(4096, 4096, 256, bbox, 32610, 4);
        let lo = mercator(-122.419_5, 37.768_0);
        let hi = mercator(-122.416_0, 37.770_0);
        cases.push(Case {
            id: "M08_deep_zoom",
            description: "Deep zoom sub-meter resolution hi/lo precision (1440x900)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [lo[0], lo[1], hi[0], hi[1]],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M09: Rotated affine with odd-sized overview
    {
        let src = build_rotated_odd_pyramid();
        cases.push(Case {
            id: "M09_rotated_odd",
            description: "Rotated affine with odd-sized overviews (1440x900)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [1_108_000.0, 6_175_000.0, 1_138_000.0, 6_193_750.0],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M10: Fully offscreen source
    {
        let bbox = [-13_650_000.0, 4_450_000.0, -13_547_600.0, 4_552_400.0];
        let src = build_pyramid(4096, 4096, 256, bbox, 3857, 4);
        cases.push(Case {
            id: "M10_offscreen",
            description: "Fully offscreen source (zero unnecessary visible work)",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding.clone(),
            camera: Camera3857 {
                bounds: [2_000_000.0, 6_000_000.0, 2_100_000.0, 6_062_500.0],
                width: 1440,
                height: 900,
            },
            gpu_bytes: DEFAULT_GPU_BYTES,
            have: Vec::new(),
        });
    }

    // M11: Repeated resident pan (80 physical px horizontal pan with resident tiles)
    {
        let bbox = [-13_650_000.0, 4_450_000.0, -13_547_600.0, 4_552_400.0];
        let src = build_pyramid(4096, 4096, 256, bbox, 3857, 4);
        let sources = BTreeMap::from([(sid, src)]);
        let initial_cam = Camera3857 {
            bounds: [-13_620_000.0, 4_480_000.0, -13_584_000.0, 4_502_500.0],
            width: 1440,
            height: 900,
        };
        let initial =
            plan_native_view_with_residency(&sources, &binding, initial_cam, DEFAULT_GPU_BYTES, &[])
                .expect("initial M11 plan");
        let have: Vec<TileCoord> = initial
            .tiles
            .iter()
            .map(|t| TileCoord {
                ifd: t.tile.primary_ifd,
                tx: t.tile.tx,
                ty: t.tile.ty,
            })
            .collect();
        let dx = (initial_cam.bounds[2] - initial_cam.bounds[0]) / f64::from(initial_cam.width)
            * 80.0;
        let panned = Camera3857 {
            bounds: [
                initial_cam.bounds[0] + dx,
                initial_cam.bounds[1],
                initial_cam.bounds[2] + dx,
                initial_cam.bounds[3],
            ],
            width: 1440,
            height: 900,
        };
        cases.push(Case {
            id: "M11_resident_pan",
            description: "Repeated resident 80px pan (geometry reuse & residency)",
            sources,
            inputs: binding.clone(),
            camera: panned,
            gpu_bytes: DEFAULT_GPU_BYTES,
            have,
        });
    }

    // M12: GPU-constrained view (tight budget forcing downgrade / underlay decisions)
    {
        let bbox = [500_000.0, 4_050_000.0, 602_400.0, 4_152_400.0];
        let src = build_pyramid(4096, 4096, 256, bbox, 32610, 4);
        let lo = mercator(-122.85, 36.75);
        let hi = mercator(-122.05, 37.35);
        cases.push(Case {
            id: "M12_gpu_constrained",
            description: "GPU-constrained UTM view forcing downgrade/underlay",
            sources: BTreeMap::from([(sid, src)]),
            inputs: binding,
            camera: Camera3857 {
                bounds: [lo[0], lo[1], hi[0], hi[1]],
                width: 1440,
                height: 900,
            },
            gpu_bytes: 2 << 20, // 2 MiB budget
            have: Vec::new(),
        });
    }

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
    // Calibrate iterations per batch to reach at least `batch_ms` ms.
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
    let median_ns = percentile(&sorted, 0.50);
    let p95_ns = percentile(&sorted, 0.95);
    let allocs_per_op = total_allocs as f64 / (batches as f64 * f64::from(iters));

    TimingStats {
        iters_per_batch: iters,
        samples_ns,
        median_ns,
        p95_ns,
        allocs_per_op,
    }
}

struct CaseReport {
    id: &'static str,
    description: &'static str,
    resolved_ifd: u16,
    tile_coords: Vec<(u16, u32, u32, u32)>,
    fine_tiles: usize,
    underlay_tiles: usize,
    mesh_cells: u32,
    proj_points: u64,
    max_err_micro_px: u32,
    vertex_index_hash: u64,
    clip_mask_hash: u64,
    clip_proj_points: u64,
    paged_resolved_ifd: u16,
    paged_proj_points: u64,
    paged_analytics_proj_points: u64,
    paged_analytics_tile_coords: Vec<(u16, u32, u32, u32)>,
    paged_analytics_mesh_cells: u32,
    paged_analytics_vertex_index_hash: u64,
    paged_analytics_clip_mask_hash: u64,
    paged_scene_rect: Option<[u32; 4]>,
    paged_level_ifds: Vec<u16>,
    paged_levels_hash: u64,
    paged_geometry_key: u32,
    paged_vertex_index_hash: u64,
    paged_cells: u8,
    paged_error_micro_px: u32,
    ops: Vec<(&'static str, TimingStats)>,
}

fn run_case(case: &Case, warmup: usize, batches: usize, batch_ms: u64) -> CaseReport {
    let primary = &case.sources[&SourceId(1)];

    // Deterministic oracle capture outside timed loops.
    let mut view = plan_native_view_with_residency(
        &case.sources,
        &case.inputs,
        case.camera,
        case.gpu_bytes,
        &case.have,
    )
    .expect("plan_native_view_with_residency");
    let proj_points_before_clip = view.proj_points;
    let vertex_index_hash = hash_native_view_geometry(&view);
    let tile_coords: Vec<(u16, u32, u32, u32)> = view
        .tiles
        .iter()
        .map(|t| (t.tile.primary_ifd, t.tile.tx, t.tile.ty, t.level as u32))
        .collect();
    let fine_tiles = view
        .tiles
        .iter()
        .filter(|t| t.level == MeshLevel::Fine)
        .count();
    let underlay_tiles = view
        .tiles
        .iter()
        .filter(|t| t.level == MeshLevel::Underlay)
        .count();

    let masks = view
        .clip_masks(case.camera, primary)
        .expect("NativeView::clip_masks");
    let clip_mask_hash = hash_clip_masks(&masks);
    let clip_proj_points = view.proj_points.saturating_sub(proj_points_before_clip);

    let (paged_view, paged_mesh) =
        plan_paged_scene_with_masks(&case.sources, &case.inputs, case.camera, false)
            .expect("plan_paged_scene_with_masks(false)");
    let (paged_analytics_view, paged_analytics_mesh) =
        plan_paged_scene_with_masks(&case.sources, &case.inputs, case.camera, true)
            .expect("plan_paged_scene_with_masks(true)");
    assert_eq!(paged_mesh, paged_analytics_mesh);
    let paged_analytics_tile_coords: Vec<(u16, u32, u32, u32)> = paged_analytics_view
        .tiles
        .iter()
        .map(|t| (t.tile.primary_ifd, t.tile.tx, t.tile.ty, t.level as u32))
        .collect();
    let paged_analytics_vertex_index_hash = hash_native_view_geometry(&paged_analytics_view);
    let (paged_analytics_masks, _) = clip_masks(
        &paged_analytics_view.tiles,
        paged_analytics_view.resolved_ifd,
        case.camera,
        primary,
    )
    .expect("paged analytics clip_masks");
    let paged_analytics_clip_mask_hash = hash_clip_masks(&paged_analytics_masks);

    let (paged_vertex_index_hash, paged_levels_hash, paged_geometry_key) =
        hash_scene_mesh(paged_mesh.as_ref());
    let paged_scene_rect = paged_mesh
        .as_ref()
        .map(|m| [m.rect.x0, m.rect.y0, m.rect.x1, m.rect.y1]);
    let paged_level_ifds = paged_mesh
        .as_ref()
        .map(|m| m.levels.iter().map(|l| l.ifd).collect())
        .unwrap_or_default();
    let paged_cells = paged_mesh.as_ref().map_or(0, |m| m.cells);
    let paged_error_micro_px = paged_mesh
        .as_ref()
        .map_or(0, |m| (m.error * 1e6).round() as u32);

    // Benchmarks.
    let mut ops = Vec::with_capacity(4);

    let t_native = measure(warmup, batches, batch_ms, || {
        let out = plan_native_view_with_residency(
            black_box(&case.sources),
            black_box(&case.inputs),
            black_box(case.camera),
            black_box(case.gpu_bytes),
            black_box(&case.have),
        )
        .unwrap();
        black_box(out);
    });
    ops.push(("plan_native_view_with_residency", t_native));

    let t_paged = measure(warmup, batches, batch_ms, || {
        let out = plan_paged_scene_with_masks(
            black_box(&case.sources),
            black_box(&case.inputs),
            black_box(case.camera),
            black_box(false),
        )
        .unwrap();
        black_box(out);
    });
    ops.push(("plan_paged_scene_no_masks", t_paged));

    let t_paged_masks = measure(warmup, batches, batch_ms, || {
        let out = plan_paged_scene_with_masks(
            black_box(&case.sources),
            black_box(&case.inputs),
            black_box(case.camera),
            black_box(true),
        )
        .unwrap();
        black_box(out);
    });
    ops.push(("plan_paged_scene_with_masks", t_paged_masks));

    let base_view = plan_native_view_with_residency(
        &case.sources,
        &case.inputs,
        case.camera,
        case.gpu_bytes,
        &case.have,
    )
    .unwrap();
    let t_clip = measure(warmup, batches, batch_ms, || {
        let m = clip_masks(
            black_box(&base_view.tiles),
            black_box(base_view.resolved_ifd),
            black_box(case.camera),
            black_box(primary),
        )
        .unwrap();
        black_box(m);
    });
    ops.push(("clip_masks", t_clip));

    CaseReport {
        id: case.id,
        description: case.description,
        resolved_ifd: view.resolved_ifd,
        tile_coords,
        fine_tiles,
        underlay_tiles,
        mesh_cells: view.mesh_cells,
        proj_points: proj_points_before_clip,
        max_err_micro_px: view.max_err_micro_px,
        vertex_index_hash,
        clip_mask_hash,
        clip_proj_points,
        paged_resolved_ifd: paged_view.resolved_ifd,
        paged_proj_points: paged_view.proj_points,
        paged_analytics_proj_points: paged_analytics_view.proj_points,
        paged_analytics_tile_coords,
        paged_analytics_mesh_cells: paged_analytics_view.mesh_cells,
        paged_analytics_vertex_index_hash,
        paged_analytics_clip_mask_hash,
        paged_scene_rect,
        paged_level_ifds,
        paged_levels_hash,
        paged_geometry_key,
        paged_vertex_index_hash,
        paged_cells,
        paged_error_micro_px,
        ops,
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
    println!("  \"suite\": \"rg-mesh/target_3857\",");
    println!(
        "  \"config\": {{\"warmup\": {warmup}, \"batches\": {batches}, \"batch_ms\": {batch_ms}}},"
    );
    println!("  \"cases\": {{");
    for (ci, r) in reports.iter().enumerate() {
        let comma_case = if ci + 1 < reports.len() { "," } else { "" };
        println!("    \"{}\": {{", r.id);
        println!("      \"description\": \"{}\",", json_escape(r.description));
        println!("      \"fingerprint\": {{");
        println!("        \"resolved_ifd\": {},", r.resolved_ifd);
        print!("        \"tile_coords\": [");
        for (ti, &(ifd, tx, ty, lvl)) in r.tile_coords.iter().enumerate() {
            if ti > 0 {
                print!(", ");
            }
            print!("[{ifd}, {tx}, {ty}, {lvl}]");
        }
        println!("],");
        println!("        \"fine_tiles\": {},", r.fine_tiles);
        println!("        \"underlay_tiles\": {},", r.underlay_tiles);
        println!("        \"mesh_cells\": {},", r.mesh_cells);
        println!("        \"proj_points\": {},", r.proj_points);
        println!("        \"max_err_micro_px\": {},", r.max_err_micro_px);
        println!(
            "        \"vertex_index_hash\": \"{:016x}\",",
            r.vertex_index_hash
        );
        println!("        \"clip_mask_hash\": \"{:016x}\",", r.clip_mask_hash);
        println!("        \"clip_proj_points\": {},", r.clip_proj_points);
        println!("        \"paged_resolved_ifd\": {},", r.paged_resolved_ifd);
        println!("        \"paged_proj_points\": {},", r.paged_proj_points);
        println!(
            "        \"paged_analytics_proj_points\": {},",
            r.paged_analytics_proj_points
        );
        print!("        \"paged_analytics_tile_coords\": [");
        for (ti, &(ifd, tx, ty, lvl)) in r.paged_analytics_tile_coords.iter().enumerate() {
            if ti > 0 {
                print!(", ");
            }
            print!("[{ifd}, {tx}, {ty}, {lvl}]");
        }
        println!("],");
        println!(
            "        \"paged_analytics_mesh_cells\": {},",
            r.paged_analytics_mesh_cells
        );
        println!(
            "        \"paged_analytics_vertex_index_hash\": \"{:016x}\",",
            r.paged_analytics_vertex_index_hash
        );
        println!(
            "        \"paged_analytics_clip_mask_hash\": \"{:016x}\",",
            r.paged_analytics_clip_mask_hash
        );
        match r.paged_scene_rect {
            Some([x0, y0, x1, y1]) => {
                println!("        \"paged_scene_rect\": [{x0}, {y0}, {x1}, {y1}],");
            }
            None => println!("        \"paged_scene_rect\": null,"),
        }
        print!("        \"paged_level_ifds\": [");
        for (li, &ifd) in r.paged_level_ifds.iter().enumerate() {
            if li > 0 {
                print!(", ");
            }
            print!("{ifd}");
        }
        println!("],");
        println!(
            "        \"paged_levels_hash\": \"{:016x}\",",
            r.paged_levels_hash
        );
        println!(
            "        \"paged_geometry_key\": \"{:08x}\",",
            r.paged_geometry_key
        );
        println!(
            "        \"paged_vertex_index_hash\": \"{:016x}\",",
            r.paged_vertex_index_hash
        );
        println!("        \"paged_cells\": {},", r.paged_cells);
        println!(
            "        \"paged_error_micro_px\": {}",
            r.paged_error_micro_px
        );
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
        "{:<20} {:>4} {:>5} {:>5} {:>6} {:>6} {:>16} {:>16} {:>10} {:>10} {:>10} {:>10}",
        "case",
        "ifd",
        "tiles",
        "cells",
        "proj",
        "err_u",
        "vtx_idx_hash",
        "clip_mask_hash",
        "native_us",
        "paged_us",
        "pmask_us",
        "clip_us"
    );
    for r in reports {
        let us = |idx: usize| r.ops[idx].1.median_ns / 1e3;
        println!(
            "{:<20} {:>4} {:>5} {:>5} {:>6} {:>6} {:016x} {:016x} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            r.id,
            r.resolved_ifd,
            r.tile_coords.len(),
            r.mesh_cells,
            r.proj_points,
            r.max_err_micro_px,
            r.vertex_index_hash,
            r.clip_mask_hash,
            us(0),
            us(1),
            us(2),
            us(3),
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
