//! Deterministic Multi-COG Spatial Mosaic Benchmark (`rg-sim` + 80 ms RTT / 6-conn HTTP/1.1).
//!
//! Synthesizes 5 Deflate-compressed multi-IFD COGs:
//! - Scene 0 (SW, EPSG:32610, priority 0 - bottom)
//! - Scene 1 (NW, EPSG:32610, priority 1)
//! - Scene 2 (SE, EPSG:32611, priority 2) — overlaps Scene 0 across the 120°W UTM 10N/11N seam,
//!   with explicit nodata windows in the overlap region.
//! - Scene 3 (NE, EPSG:32611, priority 3 - top) — overlaps Scene 1 (cross-UTM) and Scene 2,
//!   with explicit nodata windows in the overlap region.
//! - Scene 4 (Offscreen, EPSG:32610) — completely outside the camera viewport (must be culled).
//!
//! Measures:
//! - Time to full-mosaic coarse coverage (ms)
//! - Time to final sharp mosaic (ms)
//! - HTTP GET count, total bytes fetched, wasted bytes
//! - Cross-UTM seam pixel exactness (0 nodata overwrite of valid lower item)
//! - Peak WASM arena bytes and peak GPU VRAM bytes

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cogzilla_proj::CrsModel;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
    write_geotiff_with_options,
};
use cogzilla_tiff::{CogIndex, parse_cog};
use rg_core::{FetchId, SourceId, WorkBudget};
use rg_exec::{Action, Config, Engine, ResponseMeta};
use rg_expr::{Expr, Program};
use rg_format::TiffCompression as Compression;
use rg_plan::{Camera3857, InputBinding};

const RTT_MS: f64 = 80.0;
const BW_BYTES_PER_MS: f64 = 25_000.0; // 200 Mbps (25 MB/s) S3 link
const MAX_H1_CONNS: usize = 6;
const NODATA_U16: u16 = 65535;

#[derive(Clone)]
pub struct MosaicFixture {
    pub scene_id: usize,
    pub name: &'static str,
    pub source_id: SourceId,
    pub epsg: u16,
    pub bbox: [f64; 4],
    pub bytes: Vec<u8>,
    pub cog: CogIndex,
}

/// Deterministic synthetic COG with 1024x1024 full-res, 256x256 tiles, Deflate, and 2x overviews.
/// Upper scenes (scene_id >= 2) contain deliberate nodata patches in their western/southern overlap
/// zones so cross-UTM nodata transparency can be verified pixel-by-pixel.
fn make_scene(
    scene_id: usize,
    name: &'static str,
    epsg: u16,
    bbox: [f64; 4],
    nodata_in_overlap: bool,
) -> MosaicFixture {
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
    let base_val = ((scene_id as u16) + 1) * 1000;
    let bytes = write_geotiff_with_options(&spec, options, |buf| {
        for y in 0..size {
            for x in 0..size {
                // Deliberate nodata patches in western overlap (x < 192) and southern overlap (y >= 832)
                // on upper scenes to test nodata-transparent compositing over lower valid scenes.
                let is_nodata = nodata_in_overlap
                    && ((x < 160 && (y / 32) % 2 == 0)
                        || (x < 96 && y >= 256 && y < 768)
                        || (y >= 864 && (x / 64) % 2 == 1));
                let v = if is_nodata {
                    NODATA_U16
                } else {
                    // Deterministic high-entropy terrain + micro-noise so Deflate tiles are realistic
                    // (~20-40 KiB/tile, ~500 KiB/COG) and exceed the initial header probe.
                    let mut h = (scene_id as u64 + 1)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                        ^ (y as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                    h ^= h >> 30;
                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    h ^= h >> 27;
                    base_val + ((h as u16) % 900)
                };
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    })
    .to_vec();
    let cog = parse_cog(&bytes).expect("parse synthetic COG");
    MosaicFixture {
        scene_id,
        name,
        source_id: SourceId(scene_id as u32 + 1),
        epsg,
        bbox,
        bytes,
        cog,
    }
}

pub fn build_mosaic_fixtures() -> (Vec<MosaicFixture>, Camera3857) {
    let fixtures = vec![
        // SW: EPSG:32610 (extends east past 120°W into UTM 11N)
        make_scene(0, "sw_32610", 32610, [742_000.0, 4_302_000.0, 762_480.0, 4_322_480.0], false),
        // NW: EPSG:32610 (overlaps SW in Y, extends east past 120°W)
        make_scene(1, "nw_32610", 32610, [742_000.0, 4_318_000.0, 762_480.0, 4_338_480.0], false),
        // SE: EPSG:32611 (extends west past 120°W, overlaps SW with nodata windows)
        make_scene(2, "se_32611", 32611, [237_500.0, 4_302_000.0, 257_980.0, 4_322_480.0], true),
        // NE: EPSG:32611 (overlaps NW across UTM seam and SE in Y, with nodata windows)
        make_scene(3, "ne_32611", 32611, [237_500.0, 4_318_000.0, 257_980.0, 4_338_480.0], true),
        // Offscreen: EPSG:32610 (~250 km south-west, completely outside viewport)
        make_scene(4, "offscreen_32610", 32610, [500_000.0, 4_100_000.0, 520_480.0, 4_120_480.0], false),
    ];

    let geo = CrsModel::from_epsg(4326).unwrap();
    let (cx, cy) = geo.transform_point(&CrsModel::Epsg3857, -120.0, 39.0).unwrap();
    let half_span = 16_000.0; // 32 km x 32 km in EPSG:3857
    let camera = Camera3857 {
        bounds: [cx - half_span, cy - half_span, cx + half_span, cy + half_span],
        width: 1024,
        height: 1024,
    };
    (fixtures, camera)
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

/// Deterministic discrete-event HTTP/1.1 6-connection link simulator (80 ms RTT + 25 MB/s).
struct Http11Link {
    files: BTreeMap<SourceId, Vec<u8>>,
    now_ms: f64,
    queue: VecDeque<PendingReq>,
    active: BTreeMap<FetchId, ActiveConn>,
    http_gets: u64,
    bytes_fetched: u64,
    chunk_bytes: u64,
}

impl Http11Link {
    fn new(fixtures: &[MosaicFixture]) -> Self {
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
            bytes_fetched: 0,
            chunk_bytes: 16_384,
        }
    }

    fn enqueue(&mut self, id: FetchId, source: SourceId, offset: u64, len: u64) {
        let file_len = self.files[&source].len() as u64;
        let end = offset.saturating_add(len).min(file_len);
        self.http_gets += 1;
        self.bytes_fetched += end.saturating_sub(offset);
        self.queue.push_back(PendingReq {
            id,
            source,
            offset,
            end,
        });
        self.pump_conns();
    }

    fn cancel(&mut self, id: FetchId) {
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

/// Parse packed `NativeView` header + tile records (80 bytes each) to extract tile metadata & GPU VRAM.
struct ParsedView {
    resolved_ifd: u16,
    underlay_ifd: Option<u16>,
    tiles: BTreeMap<u32, (u16, u32, u32, u32, u32, u32)>, // tile_id -> (ifd, tx, ty, w, h, level)
    gpu_bytes: u64,
}

fn parse_native_view(blob: &[u8]) -> ParsedView {
    let word = |off: usize| u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
    let count = word(0) as usize;
    let resolved_ifd = word(16) as u16;
    let mut underlay_ifd = None;
    let mut tiles = BTreeMap::new();
    let mut gpu_bytes = 0u64;
    for i in 0..count {
        let p = 24 + i * 80;
        let tile_id = word(p);
        let ifd = word(p + 4) as u16;
        let tx = word(p + 8);
        let ty = word(p + 12);
        let w = word(p + 16);
        let h = word(p + 20);
        let nv = word(p + 44) as u64;
        let ni = word(p + 52) as u64;
        let level = word(p + 72);
        if level == 1 {
            underlay_ifd = Some(ifd);
        }
        gpu_bytes += u64::from(w + 2) * u64::from(h + 2) * 8 + nv * 16 + ni * 2;
        tiles.insert(tile_id, (ifd, tx, ty, w, h, level));
    }
    ParsedView {
        resolved_ifd,
        underlay_ifd,
        tiles,
        gpu_bytes,
    }
}

/// Evaluate cross-UTM seam compositing exactness at 64x64 sample points inside the camera viewport.
/// Returns (total_overlap_samples, nodata_overwrites, value_mismatches).
fn verify_seam_oracle(
    fixtures: &[MosaicFixture],
    camera: Camera3857,
    scene_tiles: &BTreeMap<(usize, u16, u32, u32), (u32, u32, Vec<f32>)>,
    scene_fine_ifd: &BTreeMap<usize, u16>,
    upper_nodata_discards: bool,
) -> (usize, usize, usize) {
    let [x0, y0, x1, y1] = camera.bounds;
    let grid = 64u32;
    let crs_models: Vec<_> = fixtures
        .iter()
        .take(4)
        .map(|f| CrsModel::from_geo_keys(&f.cog.geo_keys).unwrap())
        .collect();

    let mut overlap_samples = 0usize;
    let mut nodata_overwrites = 0usize;
    let mut value_mismatches = 0usize;

    for gy in 0..grid {
        for gx in 0..grid {
            let mx = x0 + (x1 - x0) * (f64::from(gx) + 0.5) / f64::from(grid);
            let my = y0 + (y1 - y0) * (f64::from(gy) + 0.5) / f64::from(grid);

            // Ground-truth oracle: highest-priority scene with a VALID pixel wins.
            let mut oracle_val: Option<f32> = None;
            let mut valid_scenes = 0usize;
            let mut rendered_val: Option<f32> = None;

            for (sid, f) in fixtures.iter().take(4).enumerate() {
                let fine_ifd = scene_fine_ifd.get(&sid).copied().unwrap_or(0);
                let ifd_meta = &f.cog.ifds[usize::from(fine_ifd)];
                let Some((sx, sy)) = CrsModel::Epsg3857.transform_point(&crs_models[sid], mx, my)
                else {
                    continue;
                };
                let (px, py) = ifd_meta.crs_to_pixel.forward(sx, sy);
                if px < 0.0
                    || py < 0.0
                    || px >= f64::from(ifd_meta.width)
                    || py >= f64::from(ifd_meta.height)
                {
                    continue;
                }
                let ix = px.floor() as u32;
                let iy = py.floor() as u32;
                let tx = ix / ifd_meta.tile_width;
                let ty = iy / ifd_meta.tile_height;
                let lx = ix % ifd_meta.tile_width;
                let ly = iy % ifd_meta.tile_height;

                let Some((tw, _th, rg)) = scene_tiles.get(&(sid, fine_ifd, tx, ty)) else {
                    continue;
                };
                let idx = ((ly * *tw + lx) * 2) as usize;
                let val = rg[idx];
                let mask = rg[idx + 1];

                if mask >= 0.5 {
                    valid_scenes += 1;
                    oracle_val = Some(val);
                    rendered_val = Some(val);
                } else if !upper_nodata_discards {
                    // Current gl_native.js line 36 paints `u_bg` on nodata, overwriting lower layers!
                    rendered_val = None;
                }
            }

            if valid_scenes >= 1 && oracle_val.is_some() {
                // Check overlap pixels (where multiple scenes cover this point)
                let covering = (0..4)
                    .filter(|&sid| {
                        let fine_ifd = scene_fine_ifd.get(&sid).copied().unwrap_or(0);
                        let ifd_meta = &fixtures[sid].cog.ifds[usize::from(fine_ifd)];
                        CrsModel::Epsg3857
                            .transform_point(&crs_models[sid], mx, my)
                            .map(|(sx, sy)| {
                                let (px, py) = ifd_meta.crs_to_pixel.forward(sx, sy);
                                px >= 0.0
                                    && py >= 0.0
                                    && px < f64::from(ifd_meta.width)
                                    && py < f64::from(ifd_meta.height)
                            })
                            .unwrap_or(false)
                    })
                    .count();
                if covering >= 2 {
                    overlap_samples += 1;
                    match (oracle_val, rendered_val) {
                        (Some(_), None) => nodata_overwrites += 1,
                        (Some(o), Some(r)) if (o - r).abs() > 1e-3 => value_mismatches += 1,
                        _ => {}
                    }
                }
            }
        }
    }

    (overlap_samples, nodata_overwrites, value_mismatches)
}

fn run_baseline(fixtures: &[MosaicFixture], camera: Camera3857) {
    let mut link = Http11Link::new(fixtures);
    let mut cfg = Config::default();
    cfg.max_inflight_fetches = MAX_H1_CONNS;
    cfg.coalesce_max_gap_bytes = 256 * 1024;
    cfg.coalesce_max_span_bytes = 4 * 1024 * 1024;
    cfg.header_probe_bytes = 128 * 1024;
    let mut engine = Engine::new(cfg);

    let prog = Program::compile(&Expr::band(0)).unwrap();
    let mut scene_tiles: BTreeMap<(usize, u16, u32, u32), (u32, u32, Vec<f32>)> = BTreeMap::new();
    let mut scene_fine_ifd: BTreeMap<usize, u16> = BTreeMap::new();
    let mut total_gpu_bytes = 0u64;
    let mut peak_arena = 0usize;
    let mut coarse_done_scenes: BTreeSet<usize> = BTreeSet::new();
    let mut time_to_full_coarse_ms = None;
    let mut useful_block_bytes = 0u64;

    // Baseline: single-scene native API has no multi-COG mosaic scheduler, so scenes must run
    // sequentially one after another (scene 0 finishes all fine tiles before scene 1 starts!).
    for f in fixtures.iter().take(4) {
        let sid = f.scene_id;
        engine.submit_native_camera(
            vec![InputBinding::auto(f.source_id, 0)],
            camera,
            prog.clone(),
            vec![],
        );

        let mut parsed: Option<ParsedView> = None;
        let mut tile_rows_done: BTreeMap<u32, u32> = BTreeMap::new();

        loop {
            loop {
                match engine.poll(WorkBudget::UNLIMITED) {
                    Action::Fetch {
                        id,
                        source,
                        offset,
                        len,
                    } => {
                        link.enqueue(id, source, offset, len);
                    }
                    Action::Cancel { id } => link.cancel(id),
                    Action::NativeView(blob) => {
                        let pv = parse_native_view(&blob);
                        scene_fine_ifd.insert(sid, pv.resolved_ifd);
                        total_gpu_bytes += pv.gpu_bytes;
                        for &(ifd, tx, ty, _, _, _) in pv.tiles.values() {
                            let idx = (ty * f.cog.ifds[usize::from(ifd)].tiles_across + tx) as usize;
                            useful_block_bytes +=
                                u64::from(f.cog.ifds[usize::from(ifd)].tile_byte_counts[idx]);
                        }
                        parsed = Some(pv);
                    }
                    Action::NativeStrip {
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
                        let entry = scene_tiles
                            .entry((sid, ifd, tx, ty))
                            .or_insert_with(|| (tile_w, tile_h, vec![0.0; (tile_w * tile_h * 2) as usize]));
                        let f32s: &[f32] = bytemuck_cast_f32(&data);
                        let start = (row_start * tile_w * 2) as usize;
                        entry.2[start..start + f32s.len()].copy_from_slice(f32s);
                        let done = tile_rows_done.entry(tile_id).or_insert(0);
                        *done = (*done).max(row_start + row_count);

                        if let Some(pv) = &parsed {
                            let underlay = pv.underlay_ifd.unwrap_or(pv.resolved_ifd);
                            let all_coarse = pv
                                .tiles
                                .iter()
                                .filter(|(_, (tifd, _, _, _, _, _))| *tifd == underlay)
                                .all(|(tid, (_, _, _, _, th, _))| {
                                    tile_rows_done.get(tid).copied().unwrap_or(0) >= *th
                                });
                            if all_coarse {
                                coarse_done_scenes.insert(sid);
                                if coarse_done_scenes.len() == 4 && time_to_full_coarse_ms.is_none()
                                {
                                    time_to_full_coarse_ms = Some(link.now_ms);
                                }
                            }
                        }
                        engine.release(token);
                    }
                    Action::Done { stats, .. } => {
                        peak_arena = peak_arena.max(stats.peak_arena_bytes);
                        break;
                    }
                    Action::Failed { err, .. } => panic!("baseline failed on {}: {err}", f.name),
                    Action::Yield => continue,
                    Action::Idle => {
                        if !link.step_one(&mut engine).unwrap() {
                            panic!("deadlock on {}", f.name);
                        }
                    }
                    Action::Emit { .. } => unreachable!(),
                }
            }
            if parsed.is_some()
                && parsed.as_ref().unwrap().tiles.iter().all(|(tid, (_, _, _, _, th, _))| {
                    tile_rows_done.get(tid).copied().unwrap_or(0) >= *th
                })
            {
                break;
            }
        }
    }

    let time_to_sharp_ms = link.now_ms;
    let wasted_bytes = link.bytes_fetched.saturating_sub(useful_block_bytes);
    // Baseline gl_native.js does NOT discard nodata on upper mosaic layers (paints BG instead).
    let (overlap_samples, nodata_overwrites, value_mismatches) =
        verify_seam_oracle(fixtures, camera, &scene_tiles, &scene_fine_ifd, false);

    println!("=== Multi-COG Mosaic Benchmark (4 visible + 1 offscreen, EPSG:32610 + EPSG:32611) ===");
    println!("Mode:                       BASELINE (sequential single-scene, no mosaic discard)");
    println!(
        "Time to full coarse (ms):   {:.2}",
        time_to_full_coarse_ms.unwrap_or(time_to_sharp_ms)
    );
    println!("Time to sharp mosaic (ms):  {:.2}", time_to_sharp_ms);
    println!("HTTP GETs:                  {}", link.http_gets);
    println!("Bytes fetched:              {}", link.bytes_fetched);
    println!("Useful tile bytes:          {}", useful_block_bytes);
    println!("Wasted bytes:               {}", wasted_bytes);
    println!("Peak arena (bytes):         {}", peak_arena);
    println!("Peak GPU VRAM (bytes):      {}", total_gpu_bytes);
    println!("Overlap seam samples:       {}", overlap_samples);
    println!("Seam nodata overwrites:     {}", nodata_overwrites);
    println!("Seam value mismatches:      {}", value_mismatches);
}

fn bytemuck_cast_f32(bytes: &[u8]) -> &[f32] {
    assert_eq!(bytes.len() % 4, 0);
    assert_eq!(bytes.as_ptr().align_offset(4), 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) }
}

fn main() {
    let (fixtures, camera) = build_mosaic_fixtures();
    for f in &fixtures {
        println!(
            "Fixture {}: EPSG:{} {} bytes, {} IFDs (IFD0={}x{}, tile={}x{})",
            f.name,
            f.epsg,
            f.bytes.len(),
            f.cog.ifds.len(),
            f.cog.ifds[0].width,
            f.cog.ifds[0].height,
            f.cog.ifds[0].tile_width,
            f.cog.ifds[0].tile_height
        );
    }
    run_baseline(&fixtures, camera);
}
