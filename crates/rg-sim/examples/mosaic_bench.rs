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
use rg_core::{FetchId, SourceId, TileCoord, WorkBudget};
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
    let bytes = write_geotiff_with_options(&spec, options, |buf| {
        for y in 0..size {
            for x in 0..size {
                let v = fixture_value(scene_id, x, y, nodata_in_overlap);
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

// The full-resolution oracle reads this source function independently of
// planning, network delivery, strip assembly and the emitted validity channel.
fn fixture_value(scene_id: usize, x: u32, y: u32, nodata_in_overlap: bool) -> u16 {
    let base_val = ((scene_id as u16) + 1) * 1000;
    let is_nodata = nodata_in_overlap
        && ((x < 160 && (y / 32) % 2 == 0)
            || (x < 96 && y >= 256 && y < 768)
            || (y >= 864 && (x / 64) % 2 == 1));
    if is_nodata {
        NODATA_U16
    } else {
        // Deterministic high-entropy terrain + micro-noise so Deflate tiles are realistic
        // (~20-40 KiB/tile, ~500 KiB/COG) and exceed the initial header probe.
        let mut h = (scene_id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (y as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        base_val + ((h as u16) % 900)
    }
}

pub fn build_mosaic_fixtures() -> (Vec<MosaicFixture>, Camera3857) {
    let fixtures = vec![
        // SW: EPSG:32610 (extends east past 120°W into UTM 11N)
        make_scene(
            0,
            "sw_32610",
            32610,
            [742_000.0, 4_302_000.0, 762_480.0, 4_322_480.0],
            false,
        ),
        // NW: EPSG:32610 (overlaps SW in Y, extends east past 120°W)
        make_scene(
            1,
            "nw_32610",
            32610,
            [742_000.0, 4_318_000.0, 762_480.0, 4_338_480.0],
            false,
        ),
        // SE: EPSG:32611 (extends west past 120°W, overlaps SW with nodata windows)
        make_scene(
            2,
            "se_32611",
            32611,
            [237_500.0, 4_302_000.0, 257_980.0, 4_322_480.0],
            true,
        ),
        // NE: EPSG:32611 (overlaps NW across UTM seam and SE in Y, with nodata windows)
        make_scene(
            3,
            "ne_32611",
            32611,
            [237_500.0, 4_318_000.0, 257_980.0, 4_338_480.0],
            true,
        ),
        // Offscreen: EPSG:32610 (~250 km south-west, completely outside viewport)
        make_scene(
            4,
            "offscreen_32610",
            32610,
            [500_000.0, 4_100_000.0, 520_480.0, 4_120_480.0],
            false,
        ),
    ];

    let geo = CrsModel::from_epsg(4326).unwrap();
    let (cx, cy) = geo
        .transform_point(&CrsModel::Epsg3857, -120.0, 39.0)
        .unwrap();
    let half_span = 16_000.0; // 32 km x 32 km in EPSG:3857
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
    gets: BTreeMap<SourceId, u64>,
    seed: u64,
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
            gets: BTreeMap::new(),
            seed: 0,
        }
    }

    fn enqueue(&mut self, id: FetchId, source: SourceId, offset: u64, len: u64) {
        let file_len = self.files[&source].len() as u64;
        let end = offset.saturating_add(len).min(file_len);
        self.http_gets += 1;
        *self.gets.entry(source).or_default() += 1;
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

        let chunk = if self.seed == 0 {
            self.chunk_bytes
        } else {
            self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            512 + (self.seed >> 32) % self.chunk_bytes
        };
        let next_cursor = (conn.cursor + chunk).min(conn.req.end);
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

#[derive(Debug)]
struct Tile {
    scene: usize,
    ifd: u16,
    tx: u32,
    ty: u32,
    w: u32,
    h: u32,
    coarse: bool,
    rows: u32,
}

type Key = (usize, TileCoord);
type Pixels = BTreeMap<Key, (u32, Vec<f32>)>;

#[derive(Default, Debug)]
struct Metrics {
    coarse_ms: f64,
    sharp_ms: f64,
    gets: u64,
    bytes: u64,
    useful: u64,
    arena: usize,
    gpu: u64,
    offscreen: u64,
    seam: (usize, usize, usize),
    mesh_error_texels: f64,
    sharp_meshes: Vec<PackedMesh>,
    scenes: BTreeSet<usize>,
    peak_slots: usize,
    peak_scene_slots: usize,
    strips: usize,
    block_order: Vec<usize>,
}

impl Metrics {
    fn print(&self, name: &str) {
        println!("Mode:                       {name}");
        println!("Time to full coarse (ms):   {:.2}", self.coarse_ms);
        println!("Time to sharp mosaic (ms):  {:.2}", self.sharp_ms);
        println!("HTTP GETs:                  {}", self.gets);
        println!(
            "Peak outstanding GETs:      {} (single scene peak {})",
            self.peak_slots, self.peak_scene_slots
        );
        println!("Bytes fetched:              {}", self.bytes);
        println!("Useful tile bytes:          {}", self.useful);
        println!("Wasted bytes:               {}", self.bytes - self.useful);
        println!("Peak arena (bytes):         {}", self.arena);
        println!("Peak GPU VRAM (bytes):      {}", self.gpu);
        println!(
            "Max inverse UV error (texels): {:.6}",
            self.mesh_error_texels
        );
        println!("Overlap seam samples:       {}", self.seam.0);
        println!("Seam nodata overwrites:     {}", self.seam.1);
        println!("Seam value mismatches:      {}", self.seam.2);
        println!("Offscreen scene fetches:    {}", self.offscreen);
    }
}

/// Final sharp geometry decoded from the byte stream consumed by WebGL.
#[derive(Debug)]
struct PackedMesh {
    key: Key,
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

// The fixture writer downsamples its 1024-square U16 pyramid by rounded
// 2x2 means, excluding nodata. This computes the reference at the selected IFD
// directly from the source function without reading a decoded strip.
fn reference_value(f: &MosaicFixture, ifd: u16, x: u32, y: u32) -> u16 {
    if ifd == 0 {
        return fixture_value(f.scene_id, x, y, matches!(f.scene_id, 2 | 3));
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

fn seam(
    fixtures: &[MosaicFixture],
    camera: Camera3857,
    pixels: &Pixels,
    mosaic: bool,
    meshes: &[PackedMesh],
) -> ((usize, usize, usize), f64) {
    let crs: Vec<_> = fixtures
        .iter()
        .map(|f| CrsModel::from_geo_keys(&f.cog.geo_keys).unwrap())
        .collect();
    let sharp_ifds: BTreeMap<_, _> = meshes.iter().map(|m| (m.key.0, m.key.1.ifd)).collect();
    let [x0, y0, x1, y1] = camera.bounds;
    let mut error = 0f64;
    let (mut samples, mut holes, mut wrong) = (0, 0, 0);
    for gy in 0..64 {
        for gx in 0..64 {
            let x = x0 + (x1 - x0) * (gx as f64 + 0.5) / 64.;
            let y = y0 + (y1 - y0) * (gy as f64 + 0.5) / 64.;
            let (mut covering, mut expected, mut rendered) = (0, None, None);
            for (f, src) in fixtures.iter().zip(&crs) {
                let (sx, sy) = CrsModel::Epsg3857.transform_point(src, x, y).unwrap();
                let ifd = sharp_ifds.get(&f.scene_id).copied().unwrap_or(0);
                let m = &f.cog.ifds[usize::from(ifd)];
                let (px, py) = m.crs_to_pixel.forward(sx, sy);
                if !(0.0..f64::from(m.width)).contains(&px)
                    || !(0.0..f64::from(m.height)).contains(&py)
                {
                    continue;
                }
                covering += 1;
                let (ix, iy) = (px as u32, py as u32);
                let v = reference_value(f, ifd, ix, iy);
                if v != NODATA_U16 {
                    expected = Some(f32::from(v));
                }
            }
            // Rasterize independently: ownership, texture address and sampled value
            // come exclusively from indexed triangles and decoded RG32F strips.
            for mesh in meshes {
                let Some(uv) = mesh.sample([x, y]) else {
                    continue;
                };
                let (sid, TileCoord { ifd, tx, ty }) = mesh.key;
                let m = &fixtures[sid].cog.ifds[usize::from(ifd)];
                let (sx, sy) = CrsModel::Epsg3857.transform_point(&crs[sid], x, y).unwrap();
                let (px, py) = m.crs_to_pixel.forward(sx, sy);
                error = error.max(
                    (f64::from(tx * m.tile_width) + uv[0] - px)
                        .hypot(f64::from(ty * m.tile_height) + uv[1] - py),
                );
                let (width, rg) = &pixels[&mesh.key];
                let i = ((uv[1] as u32 * width + uv[0] as u32) * 2) as usize;
                if rg[i + 1] >= 0.5 {
                    rendered = Some(rg[i]);
                } else if !mosaic {
                    rendered = None;
                }
            }
            if covering >= 2 {
                samples += 1;
                if expected.is_some() && rendered.is_none() {
                    holes += 1;
                } else if expected != rendered {
                    wrong += 1;
                }
            }
        }
    }
    ((samples, holes, wrong), error)
}

fn scene(f: &MosaicFixture) -> rg_exec::MosaicScene {
    // Catalog envelopes for these small UTM fixtures. Expand the transformed
    // corners by 1 km to enclose curved edges as well.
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
    rg_exec::MosaicScene {
        inputs: vec![InputBinding::auto(f.source_id, 0)],
        bounds: Some(bounds),
    }
}

fn config() -> Config {
    Config {
        max_inflight_fetches: MAX_H1_CONNS,
        coalesce_max_gap_bytes: 256 * 1024,
        coalesce_max_span_bytes: 4 * 1024 * 1024,
        header_probe_bytes: 128 * 1024,
        ..Config::default()
    }
}

fn run(
    fixtures: &[MosaicFixture],
    camera: Camera3857,
    mosaic: bool,
    engine: &mut Engine,
    pixels: &mut Pixels,
    seed: u64,
) -> Metrics {
    let mut link = Http11Link::new(fixtures);
    link.seed = seed;
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let mut metrics = Metrics::default();
    let mut covered = BTreeSet::new();
    let mut coarse_at = None;
    // Baseline uses the original four sequential submissions. Mosaic receives all five.
    for batch in 0..if mosaic { 1 } else { 4 } {
        if mosaic {
            engine.submit_native_mosaic(
                fixtures.iter().map(scene).collect(),
                camera,
                prog.clone(),
                fixtures
                    .iter()
                    .map(|f| {
                        (
                            vec![InputBinding::auto(f.source_id, 0)],
                            pixels
                                .keys()
                                .filter(|k| k.0 == f.scene_id)
                                .map(|k| k.1)
                                .collect(),
                        )
                    })
                    .collect(),
            );
        } else {
            engine.submit_native_camera(
                vec![InputBinding::auto(fixtures[batch].source_id, 0)],
                camera,
                prog.clone(),
                vec![],
            );
        }
        let mut tiles = BTreeMap::<u32, Tile>::new();
        loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                } => {
                    if mosaic && !tiles.is_empty() {
                        let sid = fixtures.iter().position(|f| f.source_id == source).unwrap();
                        let group = || tiles.values().filter(|t| t.scene == sid);
                        if group().any(|t| t.coarse)
                            && group().any(|t| {
                                let m = &fixtures[sid].cog.ifds[t.ifd as usize];
                                !t.coarse
                                    && m.tile_offsets[(t.ty * m.tiles_across + t.tx) as usize]
                                        == offset
                            })
                        {
                            assert!(coarse_at.is_some(), "fine GET before full coarse coverage");
                        }
                        metrics.block_order.push(sid);
                    }
                    link.enqueue(id, source, offset, len);
                    metrics.peak_slots =
                        metrics.peak_slots.max(link.active.len() + link.queue.len());
                    let count = link
                        .active
                        .values()
                        .filter(|c| c.req.source == source)
                        .count()
                        + link.queue.iter().filter(|r| r.source == source).count();
                    metrics.peak_scene_slots = metrics.peak_scene_slots.max(count);
                }
                Action::Cancel { id } => link.cancel(id),
                Action::NativeView(blob) => {
                    let word = |p: usize| u32::from_le_bytes(blob[p..p + 4].try_into().unwrap());
                    let (header, record) = if mosaic {
                        assert_eq!((word(0), word(4)), (0x52474d32, 2));
                        (32, 84)
                    } else {
                        (24, 80)
                    };
                    let count = word(header - 24) as usize;
                    let vertex_start = header + record * count;
                    // MeshVertex: offset hi.xy, offset lo.xy, pixel.xy.
                    let index_start = vertex_start + 24 * word(header - 4) as usize;
                    for i in 0..count {
                        let p = header + record * i;
                        let role = word(p + 72);
                        assert!(role <= 1);
                        let sid = if mosaic { word(p + 80) as usize } else { batch };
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
                            metrics.sharp_meshes.push(PackedMesh {
                                key: (sid, TileCoord { ifd, tx, ty }),
                                size: [w, h],
                                origin: [double(p + 24), double(p + 32)],
                                bounds: std::array::from_fn(|i| float(p + 56 + i * 4)),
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
                        let m = &fixtures[sid].cog.ifds[ifd as usize];
                        let resident = pixels.contains_key(&(sid, TileCoord { ifd, tx, ty }));
                        if !resident {
                            metrics.useful +=
                                u64::from(m.tile_byte_counts[(ty * m.tiles_across + tx) as usize]);
                        }
                        metrics.gpu += u64::from(w + 2) * u64::from(h + 2) * 4
                            + u64::from(word(p + 44)) * 24
                            + u64::from(word(p + 52)) * 2;
                        metrics.scenes.insert(sid);
                        tiles.insert(
                            word(p),
                            Tile {
                                scene: sid,
                                ifd,
                                tx,
                                ty,
                                w,
                                h,
                                coarse: role & 1 != 0,
                                rows: if resident { h } else { 0 },
                            },
                        );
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
                        .or_insert_with(|| (t.w, vec![0.; (t.w * t.h * 2) as usize]));
                    // R32UI words decode to the (value, validity) pairs the oracle reads.
                    let start = (row_start * t.w * 2) as usize;
                    for (i, word) in data.chunks_exact(4).enumerate() {
                        let value =
                            rg_core::r32ui::decode(u32::from_le_bytes(word.try_into().unwrap()));
                        buf[start + 2 * i] = value.unwrap_or(0.);
                        buf[start + 2 * i + 1] = f32::from(u8::from(value.is_some()));
                    }
                    t.rows += row_count;
                    metrics.strips += 1;
                    engine.release(token);
                }
                Action::Done { stats, .. } => {
                    assert!(tiles.values().all(|t| t.rows == t.h));
                    metrics.arena = metrics.arena.max(stats.peak_arena_bytes);
                    break;
                }
                Action::Idle => assert!(link.step_one(engine).unwrap(), "deadlock"),
                Action::Yield => continue,
                Action::Failed { err, .. } => panic!("mosaic bench: {err}"),
                Action::Emit { .. } => unreachable!(),
            }
            if coarse_at.is_none() {
                for &sid in &metrics.scenes {
                    let group = || tiles.values().filter(|t| t.scene == sid);
                    let coarse = group().any(|t| t.coarse);
                    if group().next().is_some()
                        && group()
                            .filter(|t| !coarse || t.coarse)
                            .all(|t| t.rows == t.h)
                    {
                        covered.insert(sid);
                    }
                }
                if covered.len() == 4 {
                    coarse_at = Some(link.now_ms);
                }
            }
        }
    }
    metrics.coarse_ms = coarse_at.expect("missed visible scene");
    metrics.sharp_ms = link.now_ms;
    metrics.bytes = link.bytes_fetched;
    metrics.gets = link.http_gets;
    metrics.offscreen = *link.gets.get(&fixtures[4].source_id).unwrap_or(&0);
    (metrics.seam, metrics.mesh_error_texels) =
        seam(fixtures, camera, pixels, mosaic, &metrics.sharp_meshes);
    metrics
}

fn main() {
    let (fixtures, camera) = build_mosaic_fixtures();
    if std::env::args().nth(1).as_deref() == Some("--webgl-fixtures") {
        let dir = std::path::PathBuf::from(std::env::args_os().nth(2).expect("fixture directory"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut items = vec![];
        for f in &fixtures {
            let name = format!("{}.tif", f.name);
            std::fs::write(dir.join(&name), &f.bytes).unwrap();
            let b = scene(f).bounds.unwrap();
            items.push(format!(r#"{{"file":"{name}","bounds3857":{b:?}}}"#));
        }
        let json = format!(
            r#"{{"bounds":{:?},"scenes":[{}]}}"#,
            camera.bounds,
            items.join(",")
        );
        std::fs::write(dir.join("mosaic.json"), json).unwrap();
        return;
    }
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
    for (mosaic, name) in [(false, "BASELINE (sequential)"), (true, "MOSAIC")] {
        let report = run(
            &fixtures,
            camera,
            mosaic,
            &mut Engine::new(config()),
            &mut Pixels::new(),
            0,
        );
        report.print(name);
        assert_eq!(report.offscreen, 0);
        if mosaic {
            assert!(report.seam.0 > 0 && report.seam.1 == 0 && report.seam.2 == 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_plan::{MeshLevel, MosaicPlan};
    use std::sync::OnceLock;

    fn fixtures() -> &'static (Vec<MosaicFixture>, Camera3857) {
        static FIXTURES: OnceLock<(Vec<MosaicFixture>, Camera3857)> = OnceLock::new();
        FIXTURES.get_or_init(build_mosaic_fixtures)
    }

    #[test]
    fn utm_tile_boundary_packs_identical_vertices_across_pans() {
        let sw = &fixtures().0[0];
        let sources = BTreeMap::from([(sw.source_id, rg_format::SourceIndex::from_tiff(sw.cog.clone()))]);
        let inputs = [InputBinding::fixed(sw.source_id, 0, 0)];
        let mut camera = Camera3857 {
            width: 8,
            height: 8,
            bounds: [
                -13361505.482018888,
                4723114.054773314,
                -13361249.482018888,
                4723370.054773314,
            ],
        };
        let edge = |camera| {
            let view = rg_plan::plan_native_view(&sources, &inputs, camera).unwrap();
            let bank = |tx: u32, u: f32| {
                let m = view
                    .tiles
                    .iter()
                    .find(|m| m.tile.tx == tx && m.tile.ty == 0)
                    .unwrap();
                m.vertices
                    .iter()
                    .filter(|v| v.px[0] == u)
                    .map(|&v| (v.px[1].to_bits(), m.position(v)))
                    .collect::<BTreeMap<_, _>>()
            };
            let left = bank(2, 256.);
            let right = bank(3, 0.);
            assert_eq!(left.len(), view.mesh_cells as usize + 1);
            assert_eq!(left, right);
            left
        };
        let before = edge(camera);
        camera.bounds[0] += 32.;
        camera.bounds[2] += 32.;
        assert_eq!(before, edge(camera));
    }

    #[test]
    fn cross_zone_seams_coarse_latency_and_http_slot_bounds() {
        let (files, camera) = fixtures();
        let baseline = run(
            files,
            *camera,
            false,
            &mut Engine::new(config()),
            &mut Pixels::new(),
            0,
        );
        let mut pixels = Pixels::new();
        let mut mosaic = run(
            files,
            *camera,
            true,
            &mut Engine::new(config()),
            &mut pixels,
            0,
        );
        assert_eq!(mosaic.scenes, BTreeSet::from([0, 1, 2, 3]));
        assert_eq!(mosaic.offscreen, 0);
        assert_eq!(mosaic.seam, (1458, 0, 0));
        assert_eq!(baseline.seam, (1458, 518, 0));
        assert!(mosaic.coarse_ms * 2.5 < baseline.coarse_ms, "{mosaic:?}");
        assert!(mosaic.sharp_ms < baseline.sharp_ms);
        assert!((4..=6).contains(&mosaic.peak_slots));
        assert!(mosaic.mesh_error_texels < 0.01);
        // Negative control: altering only packed UVs must break the oracle.
        for mesh in &mut mosaic.sharp_meshes {
            for vertex in &mut mesh.vertices {
                vertex[2] += 1.;
            }
        }
        let ((_, _, bad), error) = seam(files, *camera, &pixels, true, &mosaic.sharp_meshes);
        assert!(bad > 1000 && error > 0.99);
    }

    #[test]
    fn discontiguous_ranges_observe_round_robin_and_transport_limit() {
        let (files, camera) = fixtures();
        let mut engine = Engine::new(Config {
            max_inflight_fetches: 12,
            coalesce_max_gap_bytes: 0,
            coalesce_max_span_bytes: 1,
            ..config()
        });
        let m = run(files, *camera, true, &mut engine, &mut Pixels::new(), 123);
        assert_eq!(&m.block_order[..6], &[0, 1, 2, 3, 0, 1]);
        assert_eq!(m.peak_slots, 12);
        assert_eq!(m.seam, (1458, 0, 0));
    }

    #[test]
    fn large_scene_and_three_edge_slivers_keep_all_connections_busy() {
        // The three adjacent sheets barely enter different corners of the
        // viewport. Removing their overviews isolates one dispatchable stage.
        let camera = Camera3857 {
            bounds: [0., 0., 1024., 1024.],
            width: 1024,
            height: 1024,
        };
        let files = [
            make_scene(0, "large", 3857, camera.bounds, false),
            make_scene(1, "nw", 3857, [-1016., 1016., 8., 2040.], false),
            make_scene(2, "ne", 3857, [1016., 1016., 2040., 2040.], false),
            make_scene(3, "sw", 3857, [-1016., -1016., 8., 8.], false),
        ];
        const CAP: usize = 9;
        let mut engine = Engine::new(Config {
            max_inflight_fetches: CAP,
            coalesce_max_gap_bytes: 0,
            coalesce_max_span_bytes: 1,
            ..config()
        });
        let scenes = files
            .iter()
            .map(|f| {
                let mut index = f.cog.clone();
                index.ifds = index.ifds[..1].into();
                engine.register_source_index(f.source_id, index);
                rg_exec::MosaicScene {
                    inputs: vec![InputBinding::auto(f.source_id, 0)],
                    bounds: Some(f.bbox),
                }
            })
            .collect();
        engine.submit_native_mosaic(
            scenes,
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            Default::default(),
        );

        let mut live = BTreeMap::new();
        let mut finished = 0;
        let mut starts = Vec::new();
        let mut large_alone_at_capacity = false;
        loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                } => {
                    assert!(live.insert(id, (source, offset, len)).is_none());
                    assert!(live.len() <= CAP);
                    starts.push(source);
                }
                Action::NativeView(_) => assert_eq!(engine.native_stats().tiles_visible, 19),
                Action::NativeStrip { token, .. } => engine.release(token),
                Action::Idle => {
                    assert_eq!(live.len(), CAP.min(19 - finished));
                    large_alone_at_capacity |=
                        live.len() == CAP && live.values().all(|v| v.0 == files[0].source_id);
                    // Complete all slivers first, leaving the large scene alone.
                    let (&id, _) = live.iter().max_by_key(|(_, v)| v.0).unwrap();
                    let (source, offset, len) = live.remove(&id).unwrap();
                    let f = files.iter().find(|f| f.source_id == source).unwrap();
                    engine
                        .ingest_bytes(id, &f.bytes[offset as usize..(offset + len) as usize])
                        .unwrap();
                    engine.fetch_end(id, Ok(()));
                    finished += 1;
                }
                Action::Done { .. } => break,
                other => panic!("unexpected action {other:?}"),
            }
        }
        assert_eq!(engine.native_stats().tiles_scheduled, 19);
        assert_eq!(finished, 19);
        assert_eq!(&starts[..4], files.each_ref().map(|f| f.source_id));
        assert!(large_alone_at_capacity);
    }

    #[test]
    fn no_tile_or_metadata_for_empty_view() {
        let &(ref files, mut camera) = fixtures();
        camera.bounds = [0., 0., 1000., 1000.];
        let mut engine = Engine::new(config());
        engine.submit_native_mosaic(
            files.iter().map(scene).collect(),
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            Default::default(),
        );
        assert!(
            matches!(engine.poll(WorkBudget::UNLIMITED),Action::NativeView(b) if b[8..12] == [0;4])
        );
        assert!(
            matches!(engine.poll(WorkBudget::UNLIMITED),Action::Done {stats,..} if stats.bytes_ingested_metadata == 0 && stats.native.tiles_scheduled == 0)
        );
    }

    #[test]
    fn opaque_overlap_prunes_and_nodata_keeps_lower_tiles() {
        let (files, camera) = fixtures();
        let a = scene(&files[0]);
        let mut b = a.clone();
        b.inputs[0] = InputBinding::auto(SourceId(99), 0);
        let scenes = [a, b];
        let mut upper = files[0].cog.clone();
        let plan = |index: CogIndex| {
            let sources = BTreeMap::from([
                (scenes[0].inputs[0].source, rg_format::SourceIndex::from_tiff(files[0].cog.clone())),
                (scenes[1].inputs[0].source, rg_format::SourceIndex::from_tiff(index)),
            ]);
            MosaicPlan::build(
                &sources,
                &scenes,
                *camera,
                rg_plan::DEFAULT_GPU_BYTES,
                config().arena_bytes,
                16,
                true,
                &Default::default(),
            )
            .unwrap()
        };
        let transparent = plan(upper.clone());
        let lower = transparent.scene_ids.iter().filter(|&&i| i == 0).count();
        assert!(lower > 1 && transparent.scene_ids.len() == 2 * lower);
        upper.nodata = None;
        upper.nodata_f64 = None;
        upper.nodata_raw = None;
        upper.nodata_i64 = None;
        upper.nodata_u64 = None;
        let opaque = plan(upper);
        assert_eq!(opaque.scene_ids, vec![1; lower]);
        assert!(
            opaque
                .plan
                .blocks
                .keys()
                .all(|key| key.source == scenes[1].inputs[0].source)
        );
    }

    #[test]
    fn aligned_vertex_rows_have_zero_false_culls_and_zero_raster_holes() {
        // A 1.5-tile X shift makes an interior lower tile straddle two upper tiles.
        let lower = make_scene(0, "lower", 3857, [0., 0., 1024., 1024.], false);
        let mut upper = make_scene(1, "upper", 3857, [384., 0., 1408., 1024.], false);
        let scenes = [scene(&lower), scene(&upper)];
        upper.cog.nodata = None;
        upper.cog.nodata_f64 = None;
        upper.cog.nodata_raw = None;
        upper.cog.nodata_i64 = None;
        upper.cog.nodata_u64 = None;
        let src = BTreeMap::from([
            (lower.source_id, rg_format::SourceIndex::from_tiff(lower.cog)),
            (upper.source_id, rg_format::SourceIndex::from_tiff(upper.cog)),
        ]);
        let camera = Camera3857 {
            bounds: [0., 0., 1408., 1024.],
            width: 1408,
            height: 1024,
        };
        let m = MosaicPlan::build(
            &src,
            &scenes,
            camera,
            rg_plan::DEFAULT_GPU_BYTES,
            config().arena_bytes,
            16,
            true,
            &Default::default(),
        )
        .unwrap();
        let lower_fine: BTreeSet<_> = m
            .view
            .tiles
            .iter()
            .zip(m.scene_ids.iter().copied())
            .filter(|(t, id)| *id == 0 && t.level == MeshLevel::Fine)
            .map(|(t, _)| (t.tile.tx, t.tile.ty))
            .collect();
        assert!(lower_fine.contains(&(0, 1)) && lower_fine.contains(&(1, 1)));
        assert!(!lower_fine.contains(&(2, 1)));
        for ty in 0..4 {
            for tx in 0..4 {
                if !lower_fine.contains(&(tx, ty)) {
                    assert!(tx * 256 >= 384, "falsely culled lower ({tx},{ty})");
                }
            }
        }
        // Rasterize every retained sharp triangle. The analytic painter result
        // for this aligned scene pair is lower left of x=384, upper to its right.
        let mut painted = vec![None; 1408 * 1024];
        for (mesh, &scene) in m.view.tiles.iter().zip(&m.scene_ids) {
            if mesh.level != MeshLevel::Fine {
                continue;
            }
            for tri in mesh.indices.chunks_exact(3) {
                let v = [tri[0], tri[1], tri[2]].map(|idx| {
                    mesh.position(mesh.vertices[usize::from(idx)])
                });
                let range = |d: usize| {
                    let lo = v.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min);
                    let hi = v.iter().map(|p| p[d]).fold(f64::NEG_INFINITY, f64::max);
                    lo.floor() as usize..hi.ceil() as usize
                };
                for y in range(1) {
                    for x in range(0) {
                        let s = [0, 1, 2].map(|i| {
                            let a = v[i];
                            let b = v[(i + 1) % 3];
                            (b[0] - a[0]) * (y as f64 + 0.5 - a[1])
                                - (b[1] - a[1]) * (x as f64 + 0.5 - a[0])
                        });
                        if s.iter().all(|&n| n <= 0.) || s.iter().all(|&n| n >= 0.) {
                            painted[y * 1408 + x] = Some(scene);
                        }
                    }
                }
            }
        }
        for (pixel, scene) in painted.into_iter().enumerate() {
            assert_eq!(
                scene,
                Some(usize::from(pixel % 1408 >= 384)),
                "pixel {pixel}"
            );
        }
    }

    #[test]
    fn exact_occluder_keeps_lower_bilinear_edge_and_corner_taps() {
        // Both grids have one-metre texels. The opaque sheet covers exactly
        // the north-east quadrant of the lower one on whole tile boundaries.
        let lower = make_scene(0, "lower", 3857, [0., 0., 1024., 1024.], false);
        let mut upper = make_scene(1, "upper", 3857, [512., 512., 1536., 1536.], false);
        upper.cog.nodata = None;
        upper.cog.nodata_f64 = None;
        upper.cog.nodata_raw = None;
        upper.cog.nodata_i64 = None;
        upper.cog.nodata_u64 = None;
        let scenes = [scene(&lower), scene(&upper)];
        let src = BTreeMap::from([
            (lower.source_id, rg_format::SourceIndex::from_tiff(lower.cog)),
            (upper.source_id, rg_format::SourceIndex::from_tiff(upper.cog)),
        ]);
        let camera = Camera3857 {
            bounds: [0., 0., 1536., 1536.],
            width: 1536,
            height: 1536,
        };
        let m = MosaicPlan::build(
            &src,
            &scenes,
            camera,
            rg_plan::DEFAULT_GPU_BYTES,
            config().arena_bytes,
            16,
            true,
            &Default::default(),
        )
        .unwrap();
        let available: BTreeSet<_> = m
            .view
            .tiles
            .iter()
            .zip(&m.scene_ids)
            .filter(|(t, id)| **id == 0 && t.level == MeshLevel::Fine)
            .map(|(t, _)| (t.tile.tx, t.tile.ty))
            .collect();
        // Native rows increase southward: the upper sheet owns x>=512 and y<512.
        // The selected points remain lower, but one or more taps cross onto it.
        for [x, y] in [[511.75_f64, 128.5], [511.75, 512.25], [768.5, 512.25]] {
            let (u, v) = (x - 0.5, y - 0.5);
            let (mut expected, mut actual, mut weights) = (0., 0., 0.);
            for dy in 0..2 {
                for dx in 0..2 {
                    let (sx, sy) = (u.floor() as u32 + dx, v.floor() as u32 + dy);
                    let w = (1. - (f64::from(dx) - u.fract()).abs())
                        * (1. - (f64::from(dy) - v.fract()).abs());
                    let value = f64::from(fixture_value(0, sx, sy, false));
                    expected += value * w;
                    if available.contains(&(sx / 256, sy / 256)) {
                        actual += value * w;
                        weights += w;
                    }
                }
            }
            assert_eq!(weights, 1., "missing lower bilinear tap at {x},{y}");
            assert_eq!(actual, expected);
        }
        assert!(
            !available.contains(&(3, 0)),
            "fully hidden interior needs no gutters"
        );
    }

    #[test]
    fn exact_gpu_budget_charges_only_retained_tiles_with_opaque_overlap() {
        fn source(size: u32, bbox: [f64; 4]) -> CogIndex {
            let spec = GeoTiffSpec {
                width: size,
                height: size,
                sample: GeoTiffSample::U16,
                bands: 1,
                layout: GeoTiffLayout::Chunky,
                photometric: GeoTiffPhotometric::MinIsBlack,
                extra_samples: &[],
                sample_format_tag: true,
                nodata: None,
                bbox,
                epsg: 3857,
            };
            let options = GeoTiffWriteOptions {
                tile_size: Some(256),
                overviews: false,
                ..Default::default()
            };
            let bytes = write_geotiff_with_options(&spec, options, |buf| {
                buf.resize(2 * size as usize * size as usize, 25);
            });
            parse_cog(&bytes).unwrap()
        }
        let camera = Camera3857 {
            bounds: [0., 0., 1024., 1024.],
            width: 1024,
            height: 1024,
        };
        let scenes = [1, 2].map(|id| rg_exec::MosaicScene {
            inputs: vec![InputBinding::auto(SourceId(id), 0)],
            bounds: None,
        });
        for right in [1280., 900.] {
            let sources = BTreeMap::from([
                (SourceId(1), rg_format::SourceIndex::from_tiff(source(1024, camera.bounds))),
                (SourceId(2), rg_format::SourceIndex::from_tiff(source(256, [-256., -256., right, 1280.]))),
            ]);
            let build = |gpu| {
                MosaicPlan::build(
                    &sources,
                    &scenes,
                    camera,
                    gpu,
                    config().arena_bytes,
                    16,
                    true,
                    &Default::default(),
                )
            };
            let full = build(rg_plan::DEFAULT_GPU_BYTES).unwrap();
            let lower = full.scene_ids.iter().filter(|&&id| id == 0).count();
            if right == 1280. {
                assert_eq!(full.scene_ids, [1]);
            } else {
                assert!(lower > 0 && lower < 16);
            }
            let cost: u64 = full.view.tiles.iter().map(|m| m.gpu_bytes()).sum();
            let exact = build(cost).unwrap();
            assert_eq!(
                exact.view.pack_scenes(&exact.scene_ids),
                full.view.pack_scenes(&full.scene_ids)
            );
            assert!(matches!(
                build(cost - 1),
                Err(rg_plan::PlanError::GpuBudget)
            ));
        }
    }

    #[test]
    fn peripheral_scene_downgrades_first_and_overlapping_neighbours_track_it() {
        let center = make_scene(0, "center", 3857, [0., 0., 1024., 1024.], false);
        let edge = make_scene(1, "edge", 3857, [900., 0., 1924., 1024.], false);
        let scenes = [scene(&center), scene(&edge)];
        let src = BTreeMap::from([
            (center.source_id, rg_format::SourceIndex::from_tiff(center.cog)),
            (edge.source_id, rg_format::SourceIndex::from_tiff(edge.cog)),
        ]);
        let camera = Camera3857 {
            bounds: [0., 0., 1200., 1024.],
            width: 1200,
            height: 1024,
        };
        let build = |gpu| {
            MosaicPlan::build(
                &src,
                &scenes,
                camera,
                gpu,
                config().arena_bytes,
                16,
                true,
                &Default::default(),
            )
            .unwrap()
        };
        let levels = |m: &MosaicPlan| {
            [0, 1].map(|sid| {
                m.view
                    .tiles
                    .iter()
                    .zip(&m.scene_ids)
                    .find(|(t, id)| t.level == MeshLevel::Fine && **id == sid)
                    .unwrap()
                    .0
                    .tile
                    .primary_ifd
            })
        };
        let bytes = |m: &MosaicPlan| m.view.tiles.iter().map(|t| t.gpu_bytes()).sum::<u64>();
        let full = build(rg_plan::DEFAULT_GPU_BYTES);
        assert_eq!(levels(&full), [0, 0]);
        let first = build(bytes(&full) - 1);
        assert_eq!(levels(&first), [0, 1]);
        let next = build(bytes(&first) - 1);
        assert_eq!(levels(&next), [1, 1]);
        let tight = build(bytes(&next) - 1);
        assert_eq!(levels(&tight), [1, 2]);
        let mut pinned = scenes.clone();
        pinned[1].inputs[0] = InputBinding::fixed(edge.source_id, 2, 0);
        let build_pinned = |scenes: &[rg_plan::MosaicScene], camera| {
            MosaicPlan::build(
                &src,
                scenes,
                camera,
                rg_plan::DEFAULT_GPU_BYTES,
                config().arena_bytes,
                16,
                true,
                &Default::default(),
            )
            .unwrap()
        };
        assert_eq!(levels(&build_pinned(&pinned, camera)), [1, 2]);
        pinned[1].inputs[0] = InputBinding::fixed(edge.source_id, 0, 0);
        // Even when camera resolution naturally selects level 2, a fixed fine
        // neighbour permits a maximum one-level difference.
        let coarse_camera = Camera3857 {
            width: 300,
            height: 256,
            ..camera
        };
        assert_eq!(levels(&build_pinned(&pinned, coarse_camera)), [1, 0]);
    }

    #[test]
    fn shared_gpu_downgrade_and_strict_arena() {
        let (files, camera) = fixtures();
        let sources: BTreeMap<_, _> = files
            .iter()
            .map(|f| (f.source_id, rg_format::SourceIndex::from_tiff(f.cog.clone())))
            .collect();
        let scenes: Vec<_> = files.iter().map(scene).collect();
        let build = |budget| {
            MosaicPlan::build(
                &sources,
                &scenes,
                *camera,
                budget,
                300_000,
                16,
                true,
                &Default::default(),
            )
        };
        let full = build(rg_plan::DEFAULT_GPU_BYTES).unwrap();
        let budget = 8 << 20;
        let reduced = build(budget).unwrap();
        let bytes = |m: &MosaicPlan| m.view.tiles.iter().map(|t| t.gpu_bytes()).sum::<u64>();
        assert!(bytes(&full) > budget && bytes(&reduced) <= budget);
        assert_eq!(
            reduced.scene_ids.iter().copied().collect::<BTreeSet<_>>(),
            BTreeSet::from([0, 1, 2, 3])
        );
        assert!(
            reduced
                .view
                .tiles
                .iter()
                .any(|t| t.level == MeshLevel::Fine && t.tile.primary_ifd > 0)
        );
        assert!(matches!(build(1), Err(rg_plan::PlanError::GpuBudget)));
        let mut engine = Engine::new(Config {
            arena_bytes: 300_000,
            ..config()
        });
        engine.set_native_gpu_budget(budget);
        let m = run(files, *camera, true, &mut engine, &mut Pixels::new(), 3);
        assert!(m.arena > 131_072 && m.arena <= 300_000);
        assert_eq!(m.gpu, bytes(&reduced));
        assert_eq!(m.seam, (1458, 0, 0));
    }

    #[test]
    fn resident_pan_and_bit_exact_network_interleavings() {
        let &(ref files, mut camera) = fixtures();
        let mut reference = Pixels::new();
        let mut engine = Engine::new(config());
        let initial = run(files, camera, true, &mut engine, &mut reference, 0);
        let mut shuffled = Pixels::new();
        run(
            files,
            camera,
            true,
            &mut Engine::new(config()),
            &mut shuffled,
            517,
        );
        assert_eq!(reference.len(), shuffled.len());
        for (key, (_, actual)) in &shuffled {
            assert!(
                actual
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(reference[key].1.iter().map(|x| x.to_bits()))
            );
        }
        camera.bounds[0] += 100.;
        camera.bounds[2] += 100.;
        let reused = run(files, camera, true, &mut engine, &mut reference, 21);
        assert!(reused.strips < initial.strips / 4 && reused.gets < initial.gets / 4);
        assert_eq!((reused.seam.1, reused.seam.2), (0, 0));
    }
}
