//! Deterministic 6-Scenario Dynamic Coverage Early-Cancellation & Partial-Order Benchmark.
//!
//! Simulates an 80 ms RTT / 200 Mbps (25 MB/s) / 6-connection HTTP/1.1 S3 link across:
//! - S1: Stacked Cloud-Free Sentinel-2 (4 overlapping COGs with `nodata=65535`, top 100% valid)
//! - S2: Partial Cloud Hole + 1-px Nodata Pinhole (3 stacked COGs; top has 15% center hole + 1-px pinhole)
//! - S3: Disjoint 4-Quadrant Mosaic (4 non-overlapping COGs across UTM 10N / 11N)
//! - S4: Mixed Overlap + Disjoint (2 stacked West UTM 10N + 2 stacked East UTM 11N)
//! - S5: Partial-Overlap Offset Scene (upper scene shifted 50% east: half of lower scene protrudes, half covered)
//! - S6: Rescaled Non-Matching Overlap (upper at 25 m/px over a 20 m/px lower: no exact witness; the
//!   viewport cuts the lower's outer tile ring, so only the neighbours' consumer strips are on screen)
//!
//! For every scenario, verifies bit-exact pixel rendering against an independent source-truth
//! oracle (including explicit verification of the 1-px nodata pinhole in S2 and boundary/protruding
//! tiles in S5).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cogzilla_proj::CrsModel;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
    write_geotiff_with_options,
};
use cogzilla_tiff::{CogIndex, parse_cog};
use rg_core::{FetchId, SourceId, TileCoord, WorkBudget, r32ui};
use rg_exec::{Action, Config, Engine, MosaicScene, ResponseMeta};
use rg_expr::{Expr, Program};
use rg_format::TiffCompression as Compression;
use rg_plan::{Camera3857, InputBinding};

const RTT_MS: f64 = 80.0;
const BW_BYTES_PER_MS: f64 = 25_000.0; // 200 Mbps (25 MB/s)
const MAX_H1_CONNS: usize = 6;
const NODATA_U16: u16 = 65535;

#[derive(Clone, Copy, Debug)]
enum NodataPattern {
    /// No actual nodata pixels (though the TIFF header still declares `nodata=65535`!).
    None,
    /// Center ~14% cloud hole (`320..704` x `320..704`) + single 1-pixel pinhole at `(200, 200)`.
    CloudHoleAndPinhole,
    #[cfg(test)]
    BorderPinhole,
}

#[derive(Clone)]
struct SceneFixture {
    scene_id: usize,
    #[allow(dead_code)]
    name: &'static str,
    source_id: SourceId,
    epsg: u16,
    bbox: [f64; 4],
    pattern: NodataPattern,
    bytes: Vec<u8>,
    cog: CogIndex,
}

fn fixture_value(scene_id: usize, x: u32, y: u32, pattern: NodataPattern) -> u16 {
    let is_nodata = match pattern {
        NodataPattern::None => false,
        #[cfg(test)]
        NodataPattern::BorderPinhole => (x, y) == (511, 512),
        NodataPattern::CloudHoleAndPinhole => {
            (x >= 320 && x < 704 && y >= 320 && y < 704) || (x == 200 && y == 200)
        }
    };
    if is_nodata {
        return NODATA_U16;
    }
    let base_val = ((scene_id as u16) + 1) * 1000;
    let mut h = (scene_id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (y as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    base_val + ((h as u16) % 900)
}

fn make_scene(
    scene_id: usize,
    name: &'static str,
    epsg: u16,
    bbox: [f64; 4],
    pattern: NodataPattern,
) -> SceneFixture {
    let size = 1024u32;
    let spec = GeoTiffSpec {
        width: size,
        height: size,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: Some("65535"),
        bbox,
        epsg,
    };
    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(256),
        overviews: true,
        ..Default::default()
    };
    let bytes = write_geotiff_with_options(&spec, options, |buf| {
        for y in 0..size {
            for x in 0..size {
                let v = fixture_value(scene_id, x, y, pattern);
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    })
    .to_vec();
    let cog = parse_cog(&bytes).expect("parse synthetic COG");
    SceneFixture {
        scene_id,
        name,
        source_id: SourceId(scene_id as u32 + 1),
        epsg,
        bbox,
        pattern,
        bytes,
        cog,
    }
}

fn reference_value(f: &SceneFixture, ifd: u16, x: u32, y: u32) -> u16 {
    if ifd == 0 {
        return fixture_value(f.scene_id, x, y, f.pattern);
    }
    let mut sum = 0u32;
    let mut n = 0;
    for dy in 0..2 {
        for dx in 0..2 {
            let v = reference_value(f, ifd - 1, 2 * x + dx, 2 * y + dy);
            if v != NODATA_U16 {
                sum += u32::from(v);
                n += 1;
            }
        }
    }
    if n == 0 {
        NODATA_U16
    } else {
        ((sum + n / 2) / n) as u16
    }
}

fn scene_spec(f: &SceneFixture) -> MosaicScene {
    let src = CrsModel::from_epsg(f.epsg).unwrap();
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for x in [f.bbox[0], f.bbox[2]] {
        for y in [f.bbox[1], f.bbox[3]] {
            let (x, y) = src.transform_point(&CrsModel::Epsg3857, x, y).unwrap();
            bounds[0] = bounds[0].min(x - 1000.);
            bounds[1] = bounds[1].min(y - 1000.);
            bounds[2] = bounds[2].max(x + 1000.);
            bounds[3] = bounds[3].max(y + 1000.);
        }
    }
    MosaicScene {
        inputs: vec![InputBinding::auto(f.source_id, 0)],
        bounds: Some(bounds),
    }
}

fn camera_centered_on_utm(epsg: u16, bbox: [f64; 4], half_span: f64) -> Camera3857 {
    let src = CrsModel::from_epsg(epsg).unwrap();
    let mx = 0.5 * (bbox[0] + bbox[2]);
    let my = 0.5 * (bbox[1] + bbox[3]);
    let (cx, cy) = src.transform_point(&CrsModel::Epsg3857, mx, my).unwrap();
    Camera3857 {
        bounds: [
            cx - half_span,
            cy - half_span,
            cx + half_span,
            cy + half_span,
        ],
        width: 1024,
        height: 1024,
    }
}

fn build_s1() -> (Vec<SceneFixture>, Camera3857) {
    let bbox = [742_000.0, 4_302_000.0, 762_480.0, 4_322_480.0];
    let fixtures = (0..4)
        .map(|i| {
            let name = ["s1_layer0", "s1_layer1", "s1_layer2", "s1_layer3"][i];
            make_scene(i, name, 32610, bbox, NodataPattern::None)
        })
        .collect();
    (fixtures, camera_centered_on_utm(32610, bbox, 8_000.0))
}

fn build_s2() -> (Vec<SceneFixture>, Camera3857) {
    let bbox = [742_000.0, 4_302_000.0, 762_480.0, 4_322_480.0];
    let fixtures = vec![
        make_scene(0, "s2_bottom", 32610, bbox, NodataPattern::None),
        make_scene(1, "s2_middle", 32610, bbox, NodataPattern::None),
        make_scene(
            2,
            "s2_top_hole",
            32610,
            bbox,
            NodataPattern::CloudHoleAndPinhole,
        ),
    ];
    (fixtures, camera_centered_on_utm(32610, bbox, 8_000.0))
}

fn build_s3() -> (Vec<SceneFixture>, Camera3857) {
    let fixtures = vec![
        make_scene(
            0,
            "s3_sw_32610",
            32610,
            [738_000.0, 4_300_000.0, 758_480.0, 4_320_480.0],
            NodataPattern::None,
        ),
        make_scene(
            1,
            "s3_nw_32610",
            32610,
            [738_000.0, 4_321_500.0, 758_480.0, 4_341_980.0],
            NodataPattern::None,
        ),
        make_scene(
            2,
            "s3_se_32611",
            32611,
            [241_520.0, 4_300_000.0, 262_000.0, 4_320_480.0],
            NodataPattern::None,
        ),
        make_scene(
            3,
            "s3_ne_32611",
            32611,
            [241_520.0, 4_321_500.0, 262_000.0, 4_341_980.0],
            NodataPattern::None,
        ),
    ];
    let geo = CrsModel::from_epsg(4326).unwrap();
    let (cx, cy) = geo
        .transform_point(&CrsModel::Epsg3857, -120.0, 39.0)
        .unwrap();
    let half_span = 18_000.0;
    let camera = Camera3857 {
        bounds: [
            cx - half_span,
            cy - half_span,
            cx + half_span,
            cy + half_span,
        ],
        width: 1024,
        height: 1024,
    };
    (fixtures, camera)
}

fn build_s4() -> (Vec<SceneFixture>, Camera3857) {
    let west = [738_000.0, 4_302_000.0, 758_480.0, 4_322_480.0];
    let east = [241_520.0, 4_302_000.0, 262_000.0, 4_322_480.0];
    let fixtures = vec![
        make_scene(0, "s4_west_bottom", 32610, west, NodataPattern::None),
        make_scene(1, "s4_west_top", 32610, west, NodataPattern::None),
        make_scene(2, "s4_east_bottom", 32611, east, NodataPattern::None),
        make_scene(3, "s4_east_top", 32611, east, NodataPattern::None),
    ];
    let geo = CrsModel::from_epsg(4326).unwrap();
    let (cx, cy) = geo
        .transform_point(&CrsModel::Epsg3857, -120.0, 38.92)
        .unwrap();
    let half_span = 16_000.0;
    let camera = Camera3857 {
        bounds: [
            cx - half_span,
            cy - half_span,
            cx + half_span,
            cy + half_span,
        ],
        width: 1024,
        height: 1024,
    };
    (fixtures, camera)
}

fn build_s5() -> (Vec<SceneFixture>, Camera3857) {
    let bottom = [742_000.0, 4_302_000.0, 762_480.0, 4_322_480.0];
    let top = [752_240.0, 4_302_000.0, 772_720.0, 4_322_480.0]; // shifted 50% east
    let fixtures = vec![
        make_scene(0, "s5_bottom_full", 32610, bottom, NodataPattern::None),
        make_scene(1, "s5_top_east_half", 32610, top, NodataPattern::None),
    ];
    (fixtures, camera_centered_on_utm(32610, bottom, 9_500.0))
}

fn build_s6() -> (Vec<SceneFixture>, Camera3857) {
    let bottom = [742_000.0, 4_302_000.0, 762_480.0, 4_322_480.0];
    // 25 m/px on the same center: a different grid, so no mesh is congruent.
    let top = [739_440.0, 4_299_440.0, 765_040.0, 4_325_040.0];
    let fixtures = vec![
        make_scene(0, "s6_bottom_20m", 32610, bottom, NodataPattern::None),
        make_scene(1, "s6_top_25m", 32610, top, NodataPattern::None),
    ];
    // The camera ends inside the lower's outer ring of tiles: each inner
    // tile has neighbours that extend off screen.
    (fixtures, camera_centered_on_utm(32610, bottom, 11_000.0))
}

#[derive(Clone, Debug)]
struct PendingReq {
    id: FetchId,
    source: SourceId,
    offset: u64,
    end: u64,
}

#[derive(Clone, Debug)]
struct ActiveConn {
    req: PendingReq,
    next_event_ms: f64,
    cursor: u64,
    headers_sent: bool,
}

struct Http11Link {
    files: BTreeMap<SourceId, Vec<u8>>,
    now_ms: f64,
    queue: VecDeque<PendingReq>,
    active: BTreeMap<FetchId, ActiveConn>,
    http_gets: u64,
    bytes_transferred: u64,
    cancels: u64,
    chunk_bytes: u64,
    scene_first_data_ms: BTreeMap<SourceId, f64>,
    meta_done: bool,
}

impl Http11Link {
    fn new(fixtures: &[SceneFixture]) -> Self {
        let mut files = BTreeMap::new();
        for f in fixtures {
            files.insert(f.source_id, f.bytes.clone());
        }
        Self {
            files,
            now_ms: 0.0,
            queue: VecDeque::new(),
            active: BTreeMap::new(),
            http_gets: 0,
            bytes_transferred: 0,
            cancels: 0,
            chunk_bytes: 16_384,
            scene_first_data_ms: BTreeMap::new(),
            meta_done: false,
        }
    }

    fn enqueue(&mut self, id: FetchId, source: SourceId, offset: u64, len: u64) {
        let file_len = self.files[&source].len() as u64;
        let end = offset.saturating_add(len).min(file_len);
        self.http_gets += 1;
        if self.meta_done {
            self.scene_first_data_ms
                .entry(source)
                .or_insert(self.now_ms);
        }
        self.queue.push_back(PendingReq {
            id,
            source,
            offset,
            end,
        });
        self.pump_conns();
    }

    fn cancel(&mut self, id: FetchId) {
        self.cancels += 1;
        self.active.remove(&id);
        self.queue.retain(|r| r.id != id);
        self.pump_conns();
    }

    fn pump_conns(&mut self) {
        while self.active.len() < MAX_H1_CONNS {
            let Some(req) = self.queue.pop_front() else {
                break;
            };
            self.active.insert(
                req.id,
                ActiveConn {
                    cursor: req.offset,
                    next_event_ms: self.now_ms + RTT_MS,
                    headers_sent: false,
                    req,
                },
            );
        }
    }

    fn step_one(&mut self, engine: &mut Engine) -> Result<bool, String> {
        self.pump_conns();
        let Some((&chosen_id, _)) = self
            .active
            .iter()
            .min_by(|a, b| a.1.next_event_ms.total_cmp(&b.1.next_event_ms))
        else {
            return Ok(false);
        };
        let mut conn = self.active.remove(&chosen_id).unwrap();
        self.now_ms = self.now_ms.max(conn.next_event_ms);

        if !conn.headers_sent {
            conn.headers_sent = true;
            let meta = ResponseMeta {
                status: 206,
                content_range_start: Some(conn.req.offset),
                content_range_end_inclusive: Some(conn.req.end.saturating_sub(1)),
                content_length: Some(conn.req.end.saturating_sub(conn.req.offset)),
                validator: Some(format!("\"scene-{}\"", conn.req.source.0)),
            };
            engine
                .response_begin(chosen_id, &meta)
                .map_err(|e| format!("response_begin: {e}"))?;
        }

        let next_cursor = (conn.cursor + self.chunk_bytes).min(conn.req.end);
        let slice = &self.files[&conn.req.source][conn.cursor as usize..next_cursor as usize];
        self.bytes_transferred += slice.len() as u64;
        let xfer_ms = (slice.len() as f64) / BW_BYTES_PER_MS;
        self.now_ms += xfer_ms;
        engine
            .ingest_bytes(chosen_id, slice)
            .map_err(|e| format!("ingest_bytes: {e}"))?;
        conn.cursor = next_cursor;

        if conn.cursor >= conn.req.end {
            engine.fetch_end(chosen_id, Ok(()));
            self.pump_conns();
        } else {
            conn.next_event_ms = self.now_ms;
            self.active.insert(chosen_id, conn);
        }
        Ok(true)
    }
}

#[derive(Debug)]
struct TileInfo {
    scene: usize,
    ifd: u16,
    tx: u32,
    ty: u32,
    w: u32,
    h: u32,
    coarse: bool,
    rows: u32,
}

#[derive(Debug)]
struct PackedMesh {
    key: (usize, TileCoord),
    size: [u32; 2],
    origin: [f64; 2],
    bounds: [f64; 4],
    vertices: Vec<[f64; 4]>,
    indices: Vec<u16>,
}

impl PackedMesh {
    fn sample(&self, world: [f64; 2]) -> Option<[f64; 2]> {
        let p = [world[0] - self.origin[0], world[1] - self.origin[1]];
        if p[0] < self.bounds[0]
            || p[1] < self.bounds[1]
            || p[0] > self.bounds[2]
            || p[1] > self.bounds[3]
        {
            return None;
        }
        for tri in self.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| self.vertices[usize::from(i)]);
            let cross = |x, y, u, v| x * v - y * u;
            let det = cross(b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
            if det == 0. {
                continue;
            }
            let wb = cross(p[0] - a[0], p[1] - a[1], c[0] - a[0], c[1] - a[1]) / det;
            let wc = cross(b[0] - a[0], b[1] - a[1], p[0] - a[0], p[1] - a[1]) / det;
            if wb < 0. || wc < 0. || wb + wc > 1. {
                continue;
            }
            let uv = [2, 3].map(|i| a[i] + wb * (b[i] - a[i]) + wc * (c[i] - a[i]));
            if (0.0..f64::from(self.size[0])).contains(&uv[0])
                && (0.0..f64::from(self.size[1])).contains(&uv[1])
            {
                return Some(uv);
            }
        }
        None
    }
}

type Key = (usize, TileCoord);
type Pixels = BTreeMap<Key, (u32, Vec<f32>)>;

#[derive(Debug, Default, PartialEq)]
struct ScenarioReport {
    name: &'static str,
    coarse_ms: f64,
    sharp_ms: f64,
    http_gets: u64,
    bytes_transferred: u64,
    cancels: u64,
    simd_rows: u64,
    #[allow(dead_code)]
    strips: u64,
    #[cfg(test)]
    tile_rows: BTreeMap<Key, (u32, u32)>,
    #[cfg(test)]
    samples: Vec<tests::BilinearSample>,
    tiles_total: usize,
    #[allow(dead_code)]
    tiles_completed: usize,
    tiles_cancelled_or_skipped: usize,
    missing_pixels: usize,
    wrong_pixels: usize,
    pinhole_ok: bool,
    #[allow(dead_code)]
    scene_first_data_ms: BTreeMap<usize, f64>,
}

fn config(dynamic_coverage: bool) -> Config {
    Config {
        dynamic_coverage,
        max_inflight_fetches: MAX_H1_CONNS,
        coalesce_max_gap_bytes: 256 * 1024,
        coalesce_max_span_bytes: 4 * 1024 * 1024,
        header_probe_bytes: 128 * 1024,
        ..Config::default()
    }
}

fn verify_exactness(
    fixtures: &[SceneFixture],
    camera: Camera3857,
    pixels: &Pixels,
    meshes: &[PackedMesh],
    extra_probes: &[[f64; 2]],
) -> (usize, usize, bool) {
    let [x0, y0, x1, y1] = camera.bounds;

    let check_point = |x: f64, y: f64| -> (bool, bool) {
        let mut expected = None;
        let mut rendered = None;
        for mesh in meshes {
            let Some(uv) = mesh.sample([x, y]) else {
                continue;
            };
            let (sid, TileCoord { ifd, tx, ty }) = mesh.key;
            let f = &fixtures[sid];
            let m = &f.cog.ifds[usize::from(ifd)];
            let (ix, iy) = (
                tx * m.tile_width + uv[0] as u32,
                ty * m.tile_height + uv[1] as u32,
            );
            let v = reference_value(f, ifd, ix, iy);
            if v != NODATA_U16 {
                expected = Some(f32::from(v));
            }
            if let Some((width, rg)) = pixels.get(&mesh.key) {
                let i = ((uv[1] as u32 * *width + uv[0] as u32) * 2) as usize;
                if i + 1 < rg.len() && rg[i + 1] >= 0.5 {
                    rendered = Some(rg[i]);
                }
            }
        }
        let missing = expected.is_some() && rendered.is_none();
        let wrong = expected.is_some() && rendered.is_some() && expected != rendered;
        (missing, wrong)
    };

    let mut missing = 0usize;
    let mut wrong = 0usize;
    for gy in 0..96 {
        for gx in 0..96 {
            let x = x0 + (x1 - x0) * (gx as f64 + 0.5) / 96.0;
            let y = y0 + (y1 - y0) * (gy as f64 + 0.5) / 96.0;
            let (m, w) = check_point(x, y);
            missing += usize::from(m);
            wrong += usize::from(w);
        }
    }

    let mut pinhole_ok = true;
    for &[px, py] in extra_probes {
        let (m, w) = check_point(px, py);
        if m || w {
            pinhole_ok = false;
            missing += usize::from(m);
            wrong += usize::from(w);
        }
    }
    (missing, wrong, pinhole_ok)
}

#[cfg(test)]
fn run_scenario(
    name: &'static str,
    fixtures: &[SceneFixture],
    camera: Camera3857,
    extra_probes: &[[f64; 2]],
) -> ScenarioReport {
    run_scenario_with(name, fixtures, camera, extra_probes, true)
}

fn run_scenario_with(
    name: &'static str,
    fixtures: &[SceneFixture],
    camera: Camera3857,
    extra_probes: &[[f64; 2]],
    dynamic: bool,
) -> ScenarioReport {
    run_scenario_dropping(
        name,
        fixtures,
        camera,
        extra_probes,
        dynamic,
        HostDrops::None,
    )
}

/// How the simulated host reports the coarse tiles it drops from a mosaic
/// manifest (`rg_mosaic_drop_coarse_tiles`).
// Only the tests simulate older or dropping hosts.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, PartialEq)]
enum HostDrops {
    /// An older host that never reports, not even "none dropped".
    Silent,
    /// The current protocol with nothing dropped: an empty report on receipt
    /// of the manifest.
    None,
    /// Scene `scene`'s coarse tiles are dropped, as a GPU budget or texture
    /// size limit would. Reported on receipt of the manifest, or, with
    /// `late`, acknowledged empty then and reported only once the engine has
    /// planned the manifest and issued its first block fetch (before any
    /// block data).
    Scene { scene: usize, late: bool },
}

fn run_scenario_dropping(
    name: &'static str,
    fixtures: &[SceneFixture],
    camera: Camera3857,
    extra_probes: &[[f64; 2]],
    dynamic: bool,
    drop: HostDrops,
) -> ScenarioReport {
    let mut link = Http11Link::new(fixtures);
    let mut engine = Engine::new(config(dynamic));
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let query = engine.submit_native_mosaic(
        fixtures.iter().map(scene_spec).collect(),
        camera,
        prog,
        BTreeMap::new(),
    );
    let mut pending_drop: Option<Vec<u32>> = None;

    let mut tiles = BTreeMap::<u32, TileInfo>::new();
    let mut sharp_meshes = Vec::new();
    let mut pixels = Pixels::new();
    let mut strips = 0u64;
    let mut simd_rows = 0u64;
    // Coarse coverage: when the last streamed tile of every scene's coarse
    // level (or of all its tiles, without one) completed. A cancelled coarse
    // tile is hidden by upper coarse data that arrived before it was cancelled.
    let mut completed_at = BTreeMap::<u32, f64>::new();
    // The published manifest's drawable floor: conservatively set while its
    // overlap DAG is pending, it may only clear afterwards, never rise again.
    let mut floor: Option<bool> = None;

    loop {
        let action = engine.poll(WorkBudget::UNLIMITED);
        if let Some(was) = floor {
            let now = engine.native_stats().mosaic_needs_draw_floor;
            assert!(was || !now, "{name}: the draw floor rose again");
            floor = Some(now);
        }
        match action {
            Action::Fetch {
                id,
                source,
                offset,
                len,
            } => {
                if let Some(ids) = pending_drop.take() {
                    assert!(engine.drop_mosaic_tiles(query, &ids), "{name}: late drop");
                }
                link.enqueue(id, source, offset, len);
            }
            Action::Cancel { id } => link.cancel(id),
            Action::NativeView(blob) => {
                link.meta_done = true;
                floor = Some(engine.native_stats().mosaic_needs_draw_floor);
                let word = |p: usize| u32::from_le_bytes(blob[p..p + 4].try_into().unwrap());
                assert_eq!((word(0), word(4)), (0x52474d32, 3));
                let (header, record) = (32, 88);
                let count = word(header - 24) as usize;
                let vertex_start = header + record * count;
                // MeshVertex: offset hi.xy, offset lo.xy, pixel.xy.
                let index_start = vertex_start + 24 * word(header - 4) as usize;
                for i in 0..count {
                    let p = header + record * i;
                    let role = word(p + 72);
                    let sid = word(p + 80) as usize;
                    let (ifd, tx, ty, w, h) = (
                        word(p + 4) as u16,
                        word(p + 8),
                        word(p + 12),
                        word(p + 16),
                        word(p + 20),
                    );
                    if role == 0 {
                        let vertex = vertex_start + 24 * word(p + 40) as usize;
                        let index = index_start + 2 * word(p + 48) as usize;
                        let float = |offset| f64::from(f32::from_bits(word(offset)));
                        let double = |offset| {
                            f64::from_le_bytes(blob[offset..offset + 8].try_into().unwrap())
                        };
                        sharp_meshes.push(PackedMesh {
                            key: (sid, TileCoord { ifd, tx, ty }),
                            size: [w, h],
                            origin: [double(p + 24), double(p + 32)],
                            bounds: std::array::from_fn(|j| float(p + 56 + j * 4)),
                            vertices: (0..word(p + 44) as usize)
                                .map(|j| {
                                    let at = |i: usize| float(vertex + 24 * j + 4 * i);
                                    // The df64 offset the vertex shader reconstructs.
                                    [at(0) + at(2), at(1) + at(3), at(4), at(5)]
                                })
                                .collect(),
                            indices: blob[index..index + word(p + 52) as usize * 2]
                                .chunks_exact(2)
                                .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
                                .collect(),
                        });
                    }
                    tiles.insert(
                        word(p),
                        TileInfo {
                            scene: sid,
                            ifd,
                            tx,
                            ty,
                            w,
                            h,
                            coarse: role & 1 != 0,
                            rows: 0,
                        },
                    );
                }
                let mut report = Vec::new();
                if let HostDrops::Scene { scene, late } = drop {
                    let ids: Vec<u32> = tiles
                        .iter()
                        .filter(|(_, t)| t.scene == scene && t.coarse)
                        .map(|(&id, _)| id)
                        .collect();
                    assert!(!ids.is_empty(), "{name}: scene {scene} has no coarse tiles");
                    if late {
                        pending_drop = Some(ids);
                    } else {
                        report = ids;
                    }
                }
                // Every current host acknowledges the manifest's drops, even
                // when it drops none, before polling again.
                if drop != HostDrops::Silent {
                    assert!(engine.drop_mosaic_tiles(query, &report), "{name}: drop");
                }
            }
            Action::NativeStrip {
                tile_id,
                row_start,
                row_count,
                data,
                token,
                ifd,
                tx,
                ty,
                ..
            } => {
                let t = tiles.get_mut(&tile_id).unwrap();
                assert_eq!((t.ifd, t.tx, t.ty, t.rows), (ifd, tx, ty, row_start));
                let (_, buf) = pixels
                    .entry((t.scene, TileCoord { ifd, tx, ty }))
                    .or_insert_with(|| (t.w, vec![0.0; (t.w * t.h * 2) as usize]));
                let start = (row_start * t.w * 2) as usize;
                // R32UI words: decode to (value, validity) pairs.
                for (i, word) in data.chunks_exact(4).enumerate() {
                    let word = u32::from_le_bytes(word.try_into().unwrap());
                    let (v, ok) = r32ui::decode(word).map_or((0., 0.), |v| (v, 1.));
                    buf[start + 2 * i] = v;
                    buf[start + 2 * i + 1] = ok;
                }
                t.rows += row_count;
                if t.rows == t.h {
                    completed_at.insert(tile_id, link.now_ms);
                }
                strips += 1;
                simd_rows += u64::from(row_count);
                engine.release(token);
            }
            Action::Done { .. } => break,
            Action::Idle => assert!(link.step_one(&mut engine).unwrap(), "deadlock in {name}"),
            Action::Yield => continue,
            Action::Failed { err, .. } => panic!("{name}: {err}"),
            Action::Emit { .. } => unreachable!(),
        }
    }
    let scenes: BTreeSet<_> = tiles.values().map(|t| t.scene).collect();
    let coarse_at = scenes
        .iter()
        .flat_map(|&sid| {
            let group = || tiles.iter().filter(move |(_, t)| t.scene == sid);
            let has_coarse = group().any(|(_, t)| t.coarse);
            group()
                .filter(move |(_, t)| !has_coarse || t.coarse)
                .filter_map(|(id, _)| completed_at.get(id).copied())
        })
        .fold(None, |a: Option<f64>, b| Some(a.map_or(b, |a| a.max(b))));

    let tiles_total = tiles.len();
    let tiles_completed = tiles.values().filter(|t| t.rows == t.h).count();
    let tiles_cancelled_or_skipped = tiles_total - tiles_completed;
    let (missing_pixels, wrong_pixels, pinhole_ok) =
        verify_exactness(fixtures, camera, &pixels, &sharp_meshes, extra_probes);

    let scene_first_data_ms = fixtures
        .iter()
        .filter_map(|f| {
            link.scene_first_data_ms
                .get(&f.source_id)
                .map(|&t| (f.scene_id, t))
        })
        .collect();

    ScenarioReport {
        name,
        coarse_ms: coarse_at.unwrap_or(link.now_ms),
        sharp_ms: link.now_ms,
        http_gets: link.http_gets,
        bytes_transferred: link.bytes_transferred,
        cancels: link.cancels,
        simd_rows,
        strips,
        #[cfg(test)]
        tile_rows: tiles
            .values()
            .map(|t| (
                    (
                        t.scene,
                        TileCoord {
                            ifd: t.ifd,
                            tx: t.tx,
                            ty: t.ty,
                        },
                    ),
                    (t.rows, t.h),
                ))
            .collect(),
        #[cfg(test)]
        samples: extra_probes
            .iter()
            .map(|&p| tests::bilinear_sample(p, fixtures, &sharp_meshes, &pixels))
            .collect(),
        tiles_total,
        tiles_completed,
        tiles_cancelled_or_skipped,
        missing_pixels,
        wrong_pixels,
        pinhole_ok,
        scene_first_data_ms,
    }
}

fn world_point(f: &SceneFixture, x: f64, y: f64) -> [f64; 2] {
    let m = &f.cog.ifds[0];
    let (sx, sy) = m.pixel_to_crs.forward(x, y);
    let src = CrsModel::from_geo_keys(&f.cog.geo_keys).unwrap();
    let (wx, wy) = src.transform_point(&CrsModel::Epsg3857, sx, sy).unwrap();
    [wx, wy]
}

fn run_all() -> Vec<ScenarioReport> {
    run_all_with(true)
}

/// The same scenarios with dynamic coverage on or off.
fn run_all_with(dynamic: bool) -> Vec<ScenarioReport> {
    let (s1_fix, s1_cam) = build_s1();
    let (s2_fix, s2_cam) = build_s2();
    let s2_probe = world_point(&s2_fix[2], 200.5, 200.5);
    let (s3_fix, s3_cam) = build_s3();
    let (s4_fix, s4_cam) = build_s4();
    let (s5_fix, s5_cam) = build_s5();
    let (s6_fix, s6_cam) = build_s6();

    vec![
        run_scenario_with("S1_stacked_4x", &s1_fix, s1_cam, &[], dynamic),
        run_scenario_with("S2_cloud_hole_1px", &s2_fix, s2_cam, &[s2_probe], dynamic),
        run_scenario_with("S3_disjoint_4quad", &s3_fix, s3_cam, &[], dynamic),
        run_scenario_with("S4_mixed_2x2", &s4_fix, s4_cam, &[], dynamic),
        run_scenario_with("S5_partial_overlap_50pct", &s5_fix, s5_cam, &[], dynamic),
        run_scenario_with("S6_rescaled_no_exact", &s6_fix, s6_cam, &[], dynamic),
    ]
}

fn main() {
    let reports = run_all();
    let baseline = run_all_with(false);
    println!(
        "{:<24} {:>8} {:>8} {:>6} {:>10} {:>7} {:>8} {:>9} {:>7} {:>6} {:>9} {:>10}",
        "Scenario",
        "Coarse",
        "Sharp",
        "GETs",
        "Bytes",
        "Cancels",
        "SimdRows",
        "SkipTiles",
        "Missing",
        "Wrong",
        "OffSharp",
        "OffBytes"
    );
    println!("{}", "-".repeat(125));
    for (r, off) in reports.iter().zip(&baseline) {
        println!(
            "{:<24} {:>8.1} {:>8.1} {:>6} {:>10} {:>7} {:>8} {:>4}/{:<4} {:>7} {:>6} {:>9.1} {:>10}",
            r.name,
            r.coarse_ms,
            r.sharp_ms,
            r.http_gets,
            r.bytes_transferred,
            r.cancels,
            r.simd_rows,
            r.tiles_cancelled_or_skipped,
            r.tiles_total,
            r.missing_pixels,
            r.wrong_pixels,
            off.sharp_ms,
            off.bytes_transferred,
        );
        for r in [r, off] {
            assert_eq!(r.missing_pixels, 0, "{}: missing pixels!", r.name);
            assert_eq!(r.wrong_pixels, 0, "{}: wrong pixels!", r.name);
            assert!(r.pinhole_ok, "{}: 1-px nodata pinhole failed!", r.name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default, PartialEq)]
    pub(super) struct BilinearSample {
        source: Option<f64>,
        rendered: Option<f64>,
        without_lower_east_gutter: Option<f64>,
    }

    // Match gl_native.js: the owning texel controls discard. Each valid tap
    // contributes its weight, including taps copied from neighbouring textures.
    pub(super) fn bilinear_sample(
        point: [f64; 2],
        fixtures: &[SceneFixture],
        meshes: &[PackedMesh],
        pixels: &Pixels,
    ) -> BilinearSample {
        let mut result = BilinearSample::default();
        for mesh in meshes {
            let Some([u, v]) = mesh.sample(point) else {
                continue;
            };
            let (sid, TileCoord { ifd, tx, ty }) = mesh.key;
            let fixture = &fixtures[sid];
            let m = &fixture.cog.ifds[usize::from(ifd)];
            let x = f64::from(tx * m.tile_width) + u;
            let y = f64::from(ty * m.tile_height) + v;
            let sample = |emitted: bool, include_east_gutter: bool| {
                let tap = |ix: i64, iy: i64| -> Option<f64> {
                    let (ix, iy) = (u32::try_from(ix).ok()?, u32::try_from(iy).ok()?);
                    if ix >= m.width || iy >= m.height {
                        return None;
                    }
                    let (cx, cy) = (ix / m.tile_width, iy / m.tile_height);
                    if !include_east_gutter && sid == 0 && cx > tx {
                        return None;
                    }
                    if emitted {
                        let (w, rg) = pixels.get(&(
                            sid,
                            TileCoord {
                                ifd,
                                tx: cx,
                                ty: cy,
                            },
                        ))?;
                        let i = 2 * ((iy % m.tile_height) * w + ix % m.tile_width) as usize;
                        return (rg[i + 1] >= 0.5).then(|| f64::from(rg[i]));
                    }
                    let value = reference_value(fixture, ifd, ix, iy);
                    (value != NODATA_U16).then(|| f64::from(value))
                };
                tap(x.floor() as i64, y.floor() as i64)?;
                let (left, top) = ((x - 0.5).floor(), (y - 0.5).floor());
                let (fx, fy) = (x - 0.5 - left, y - 0.5 - top);
                let (mut sum, mut weight) = (0., 0.);
                for (dy, wy) in [(0, 1. - fy), (1, fy)] {
                    for (dx, wx) in [(0, 1. - fx), (1, fx)] {
                        if let Some(value) = tap(left as i64 + dx, top as i64 + dy) {
                            sum += wx * wy * value;
                            weight += wx * wy;
                        }
                    }
                }
                Some(sum / weight)
            };
            result.source = sample(false, true).or(result.source);
            result.rendered = sample(true, true).or(result.rendered);
            result.without_lower_east_gutter =
                sample(true, false).or(result.without_lower_east_gutter);
        }
        result
    }

    #[test]
    fn partial_overlap_opens_both_sources_together_and_repeats_exactly() {
        let (scenes, camera) = build_s5();
        let [l, b, r, t] = camera.bounds;
        let mut edges = Vec::new();
        for i in 0..camera.width {
            let x = l + (r - l) * (f64::from(i) + 0.5) / f64::from(camera.width);
            for row in [0, camera.height - 1] {
                edges.push([
                    x,
                    b + (t - b) * (f64::from(row) + 0.5) / f64::from(camera.height),
                ]);
            }
        }
        // Probe actual screen-pixel centers along the exposed side of the seam.
        let snap = |world: f64, lo: f64, hi: f64, n: u32| {
            let scale = f64::from(n) / (hi - lo);
            lo + (((world - lo) * scale).floor() + 0.5) / scale
        };
        let seam_start = edges.len();
        for row in (256..768).step_by(8) {
            let [x, y] = world_point(&scenes[0], 511.75, f64::from(row) + 0.5);
            edges.push([snap(x, l, r, camera.width), snap(y, b, t, camera.height)]);
        }
        let run = || run_scenario("partial_overlap", &scenes, camera, &edges);
        let first = run();
        assert_eq!(first.scene_first_data_ms.len(), 2);
        assert_eq!(first.scene_first_data_ms[&0], first.scene_first_data_ms[&1]);
        // The lower scene's easternmost column is covered by the upper, but it
        // carries the lower footprint's refined perimeter, so no upper mesh is
        // congruent with it, and it extends past the viewport, so the screen
        // grid cannot certify it either. An inner covered column needs the
        // consumer strip of its exposed western neighbour. Every tile streams.
        for &(rows, height) in first.tile_rows.values() {
            assert_eq!(rows, height, "visible tile or uncertified covered tile");
        }
        let seam = &first.samples[seam_start..];
        assert!(
            seam.iter()
                .all(|s| s.rendered == s.source && s.source.is_some())
        );
        assert!(
            seam.iter()
                .any(|s| s.rendered != s.without_lower_east_gutter)
        );
        assert!(first.pinhole_ok);
        assert_eq!((first.missing_pixels, first.wrong_pixels), (0, 0));
        assert_eq!(first, run());
    }

    #[test]
    fn rendered_congruent_tile_reveals_the_lower_at_its_border_pinhole() {
        let bbox = [742_000., 4_302_000., 762_480., 4_322_480.];
        let scenes = [
            make_scene(0, "lower", 32610, bbox, NodataPattern::None),
            make_scene(1, "upper", 32610, bbox, NodataPattern::BorderPinhole),
        ];
        let camera = camera_centered_on_utm(32610, bbox, 8000.);
        let point = world_point(&scenes[1], 511.75, 512.25);
        let result = run_scenario("border", &scenes, camera, &[point]);
        assert_eq!(result.tile_rows[&(0, TileCoord { ifd: 0, tx: 1, ty: 2 })], (256, 256));
        // The hole reveals a lower sample whose four taps span a tile corner.
        let sample = &result.samples[0];
        assert!(sample.source.is_some());
        assert_eq!(sample.rendered, sample.source);
        assert_ne!(sample.rendered, sample.without_lower_east_gutter);
        for tx in [1, 2] {
            for ty in [1, 2] {
                assert_eq!(result.tile_rows[&(0, TileCoord { ifd: 0, tx, ty })], (256, 256));
            }
        }
        assert!(result.pinhole_ok);
        assert_eq!((result.missing_pixels, result.wrong_pixels), (0, 0));
    }

    #[test]
    fn all_six_scenarios_are_pixel_exact_including_1px_pinhole() {
        let baseline = run_all_with(false);
        for (i, r) in run_all().into_iter().enumerate() {
            assert_eq!(r.missing_pixels, 0, "{}: missing pixels", r.name);
            assert_eq!(r.wrong_pixels, 0, "{}: wrong pixels", r.name);
            assert!(r.pinhole_ok, "{}: 1-px pinhole failed", r.name);
            assert_eq!(r.cancels, 0);
            assert!(
                r.tile_rows
                    .values()
                    .all(|&(rows, height)| rows == 0 || rows == height)
            );
            let off = &baseline[i];
            assert_eq!((off.missing_pixels, off.wrong_pixels), (0, 0));
            // Never slower and never more bytes than without dynamic coverage.
            assert!(
                r.sharp_ms <= off.sharp_ms,
                "{}: {} > {}",
                r.name,
                r.sharp_ms,
                off.sharp_ms
            );
            assert!(r.bytes_transferred <= off.bytes_transferred);
            let ratio = |on: f64, off: f64| on / off;
            let bytes = ratio(r.bytes_transferred as f64, off.bytes_transferred as f64);
            let sharp = ratio(r.sharp_ms, off.sharp_ms);
            match r.name {
                // Every lower tile is cancelled, coarse ones by the top
                // scene's coarse tiles (the host drops none here).
                "S1_stacked_4x" => {
                    assert_eq!(r.tiles_cancelled_or_skipped, 60);
                    assert!(
                        r.tile_rows
                            .iter()
                            .all(|(&(scene, ..), &(rows, _))| scene == 3 || rows == 0)
                    );
                    assert!(bytes <= 0.21 && sharp <= 0.46, "{bytes} {sharp}");
                    assert!(r.coarse_ms < off.coarse_ms);
                }
                // The bottom level is cancelled (its coarse tiles by the
                // middle's), and the middle fine tiles beside the top's hole:
                // their exact witnesses need valid data only in each
                // neighbour's consumer band. The top's coarse tiles carry the
                // hole too, so the middle's coarse tiles wait one round trip
                // for that failed witness: coarse coverage comes later, but
                // they never hold back the fine stage.
                "S2_cloud_hole_1px" => {
                    assert_eq!(r.tiles_cancelled_or_skipped, 31);
                    assert!(bytes <= 0.47 && sharp <= 0.76, "{bytes} {sharp}");
                }
                "S3_disjoint_4quad" => {
                    assert_eq!(
                        (
                            r.tiles_cancelled_or_skipped,
                            r.http_gets,
                            r.bytes_transferred
                        ),
                        (0, 12, 6_555_102)
                    );
                    assert_eq!(
                        (
                            (r.coarse_ms * 10.).round() as u32,
                            (r.sharp_ms * 10.).round() as u32
                        ),
                        (2421, 5022)
                    );
                }
                // The lower scene of each stack, coarse tiles included.
                "S4_mixed_2x2" => {
                    assert_eq!(r.tiles_cancelled_or_skipped, 32);
                    assert!(bytes <= 0.50 && sharp <= 0.72, "{bytes} {sharp}");
                    assert!(r.coarse_ms < off.coarse_ms);
                }
                // See partial_overlap_opens_both_sources_together_and_repeats_exactly.
                "S5_partial_overlap_50pct" => {
                    assert_eq!(r.tiles_cancelled_or_skipped, 0);
                    assert_eq!(
                        (r.sharp_ms, r.bytes_transferred),
                        (off.sharp_ms, off.bytes_transferred)
                    );
                }
                // No exact witness on a rescaled grid. The screen grid cancels
                // the inner 2x2 lower tiles: their neighbours extend off screen,
                // but only those neighbours' consumer strips must be covered.
                "S6_rescaled_no_exact" => {
                    assert_eq!(r.tiles_cancelled_or_skipped, 4);
                    assert!(r.tile_rows.iter().filter(|&(_, &(rows, _))| rows == 0).all(
                        |(&(scene, TileCoord { ifd, tx, ty }), _)| {
                            scene == 0 && ifd == 0 && (1..=2).contains(&tx) && (1..=2).contains(&ty)
                        }
                    ));
                    assert!(bytes <= 0.91 && sharp <= 0.97, "{bytes} {sharp}");
                }
                _ => unreachable!(),
            }
        }
    }

    // The host drops the top scene's coarse tiles (GPU budget or texture
    // size). Reported on receipt of the manifest or only after the engine
    // planned it, they never witness: the next scene's coarse tiles stream
    // in full, instead of leaving the streaming preview a hole, and still
    // cancel the coarse tiles below them. Fine coverage is unaffected.
    #[test]
    fn coarse_tiles_the_host_drops_never_cancel_lower_coarse_tiles() {
        let (fixtures, camera) = build_s1();
        let normal = run_scenario("S1", &fixtures, camera, &[]);
        let coarse = |r: &ScenarioReport, scene| {
            r.tile_rows
                .iter()
                .filter(move |&(&(s, key), _)| s == scene && key.ifd != 0)
                .map(|(_, &rows)| rows)
                .collect::<Vec<_>>()
        };
        assert!(coarse(&normal, 2).iter().all(|&(rows, _)| rows == 0));
        for late in [false, true] {
            let host = HostDrops::Scene { scene: 3, late };
            let r = run_scenario_dropping("S1", &fixtures, camera, &[], true, host);
            assert_eq!((r.missing_pixels, r.wrong_pixels), (0, 0));
            assert!(r.pinhole_ok);
            let streamed = coarse(&r, 2);
            assert!(!streamed.is_empty());
            assert!(
                streamed.iter().all(|&(rows, h)| rows == h),
                "late={late}: {streamed:?}"
            );
            for scene in [0, 1] {
                assert!(coarse(&r, scene).iter().all(|&(rows, _)| rows == 0));
            }
            // The dropped tiles still stream: only the host leaves them out.
            assert!(coarse(&r, 3).iter().all(|&(rows, h)| rows == h));
            // Every lower fine tile is still cancelled.
            assert_eq!(
                r.tiles_cancelled_or_skipped,
                normal.tiles_cancelled_or_skipped - 4
            );
        }
    }

    // An older host never reports its drops, so the engine cannot tell
    // "none dropped" from silence: no coarse tile witnesses another, and
    // every coarse tile streams (the PR #34 behavior). Fine tiles below the
    // top scene are still cancelled.
    #[test]
    fn a_silent_host_never_has_lower_coarse_tiles_cancelled() {
        let (fixtures, camera) = build_s1();
        let acked = run_scenario("S1", &fixtures, camera, &[]);
        let r = run_scenario_dropping("S1", &fixtures, camera, &[], true, HostDrops::Silent);
        assert_eq!((r.missing_pixels, r.wrong_pixels), (0, 0));
        assert!(r.pinhole_ok);
        let coarse: Vec<_> = r
            .tile_rows
            .iter()
            .filter(|&(&(_, key), _)| key.ifd != 0)
            .map(|(_, &rows)| rows)
            .collect();
        assert!(!coarse.is_empty());
        assert!(coarse.iter().all(|&(rows, h)| rows == h), "{coarse:?}");
        assert_eq!(r.tiles_cancelled_or_skipped, 48);
        assert!(r.tiles_cancelled_or_skipped < acked.tiles_cancelled_or_skipped);
    }
}
