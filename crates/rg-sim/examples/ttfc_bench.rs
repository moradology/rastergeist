//! Time to first content (TTFC) vs. completion for row-horizon early-stop inflate.
//!
//! `cargo run --release -p rg-sim --example ttfc_bench`
//!
//! Data: synthetic Sentinel-2-like uint16 reflectance (multi-octave value noise, field
//! edges, ±6 DN sensor noise), written as a real tiled GeoTIFF with DEFLATE and the
//! horizontal-differencing predictor (Predictor=2) by cogzilla-tiff.
//!
//! Each scenario runs the same engine twice: `early_stop: true` (decode each block only to
//! its row horizon and cancel the HTTP range once every block it carries is done) and
//! `early_stop: false` (Rastergeist's streaming decoder inflating whole tiles, the
//! full-tile baseline). A third reference row models a classic whole-tile decoder that
//! downloads and inflates the whole tile before the first pixel.
//!
//! Links:
//! * warm memory: every byte is already local and arrives in 64 KiB slabs (the worker's
//!   ingest slab), so times are pure CPU.
//! * HTTP/1.1: 60 ms request-to-first-byte, 40 Mbit/s shared fairly by active bodies,
//!   6 connections. Bytes keep arriving while the engine computes; engine CPU time is
//!   measured with `Instant` and charged to the same virtual clock.
//!
//! TIFF metadata is pre-registered in every run, so all bytes counted are tile bytes.
//! Times are medians of repeated runs. Every output is checked against the source
//! pixels, and the source pixels against cogzilla's whole-block decoder.

use std::collections::BTreeMap;
use std::time::Instant;

use cogzilla_proj::CrsModel;
use cogzilla_raster::{Affine2D, BandIndex, SampleValue};
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
    write_geotiff_with_options,
};
use cogzilla_tiff::{CogIndex, Compression, Predictor, parse_cog};
use rg_core::{FetchId, PixelFormat, Rect, SourceId, WorkBudget};
use rg_exec::{Action, Config, Engine, OutputSpec, QuerySpec, QueryStats, ResponseMeta};
use rg_expr::{Expr, Program};
use rg_kernel::ResampleMode;
use rg_plan::{InputBinding, ReprojTarget};

const SRC: SourceId = SourceId(0);
const SLAB: u64 = 64 * 1024;
const WARM_REPS: usize = 31;
const HTTP_REPS: usize = 7;

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

fn hash(x: i64, y: i64, seed: u64) -> u64 {
    let mut h = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
        ^ seed.wrapping_mul(0x1656_67b1_9e37_79f9);
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^ (h >> 32)
}

fn unit(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Bilinear value noise at `scale` pixels per cell.
fn value_noise(x: u32, y: u32, scale: u32, seed: u64) -> f64 {
    let (fx, fy) = (f64::from(x) / f64::from(scale), f64::from(y) / f64::from(scale));
    let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
    let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
    let (sx, sy) = (tx * tx * (3. - 2. * tx), ty * ty * (3. - 2. * ty));
    let v = |dx, dy| unit(hash(x0 + dx, y0 + dy, seed));
    let top = v(0, 0) + (v(1, 0) - v(0, 0)) * sx;
    let bottom = v(0, 1) + (v(1, 1) - v(0, 1)) * sx;
    top + (bottom - top) * sy
}

/// Sentinel-2 L2A-like reflectance (DN ≈ 300..4500): terrain-scale fields, parcel-scale
/// patches with sharp edges, fine texture and sensor noise.
fn s2_pixel(x: u32, y: u32) -> u16 {
    let terrain = value_noise(x, y, 512, 1) * 1400.;
    let parcel = (unit(hash(i64::from(x / 48), i64::from(y / 37), 2)) * 900.).round();
    let texture = value_noise(x, y, 24, 3) * 400. + value_noise(x, y, 6, 4) * 180.;
    let noise = (hash(i64::from(x), i64::from(y), 5) % 13) as f64 - 6.;
    (400. + terrain + parcel + texture + noise).clamp(0., 65535.) as u16
}

fn write_cog(width: u32, height: u32, tile: u32, bbox: [f64; 4], epsg: u16, overviews: bool) -> Vec<u8> {
    let spec = GeoTiffSpec {
        width,
        height,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: None,
        bbox,
        epsg,
    };
    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        predictor: Some(Predictor::HorizontalInt),
        tile_size: Some(tile),
        overviews,
        ..Default::default()
    };
    write_geotiff_with_options(&spec, options, |buf| {
        for y in 0..height {
            for x in 0..width {
                buf.extend_from_slice(&s2_pixel(x, y).to_le_bytes());
            }
        }
    })
    .to_vec()
}

// ---------------------------------------------------------------------------
// Timed host
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Link {
    Memory,
    Http1 { mbps: f64, rtt_ms: f64, conns: usize },
}

impl Link {
    const HTTP: Self = Self::Http1 {
        mbps: 40.,
        rtt_ms: 60.,
        conns: 6,
    };

    fn name(self) -> &'static str {
        match self {
            Self::Memory => "warm memory",
            Self::Http1 { .. } => "HTTP/1.1 40 Mbit/s, 60 ms",
        }
    }
}

struct Stream {
    id: FetchId,
    offset: u64,
    len: u64,
    /// Network side: bytes that reached the client.
    arrived: f64,
    /// Engine side: bytes handed to `ingest_bytes`.
    fed: u64,
    headers_at: f64,
    headers_sent: bool,
}

#[derive(Default, Clone)]
struct Run {
    first_strip_ms: f64,
    done_ms: f64,
    cpu_ms: f64,
    /// Bytes that crossed the link, including bytes in flight when a range was cancelled.
    net_bytes: u64,
    /// When the last block byte reached the client.
    last_byte_ms: f64,
    stats: QueryStats,
}

struct Host {
    link: Link,
    file: Vec<u8>,
    now: f64,
    queued: Vec<(FetchId, u64, u64)>,
    streams: Vec<Stream>,
    net_bytes: f64,
    last_byte_ms: f64,
}

impl Host {
    fn new(link: Link, file: Vec<u8>) -> Self {
        Self {
            link,
            file,
            now: 0.,
            queued: Vec::new(),
            streams: Vec::new(),
            net_bytes: 0.,
            last_byte_ms: 0.,
        }
    }

    /// Run `f` on the engine, charging its wall time to the virtual clock. The network
    /// keeps moving bytes meanwhile.
    fn cpu<T>(&mut self, engine: &mut Engine, cpu: &mut f64, f: impl FnOnce(&mut Engine) -> T) -> T {
        engine.set_clock_ms(self.now);
        let t = Instant::now();
        let out = f(engine);
        let dt = t.elapsed().as_secs_f64() * 1e3;
        *cpu += dt;
        self.advance(dt);
        out
    }

    fn rate(&self) -> f64 {
        match self.link {
            Link::Memory => f64::INFINITY,
            Link::Http1 { mbps, .. } => mbps * 1e6 / 8. / 1e3,
        }
    }

    fn downloading(&self) -> usize {
        self.streams
            .iter()
            .filter(|s| s.headers_at <= self.now && s.arrived < s.len as f64)
            .count()
    }

    /// Move the network forward by `dt` ms with fair sharing among active bodies.
    fn advance(&mut self, mut dt: f64) {
        while dt > 1e-12 {
            let active = self.downloading();
            // Next change in the set of active bodies: headers or a body completing.
            let mut step = dt;
            for s in &self.streams {
                if s.headers_at > self.now {
                    step = step.min(s.headers_at - self.now);
                } else if active > 0 && s.arrived < s.len as f64 {
                    step = step.min((s.len as f64 - s.arrived) / (self.rate() / active as f64));
                }
            }
            let share = if active > 0 {
                self.rate() / active as f64
            } else {
                0.
            };
            for s in &mut self.streams {
                if s.headers_at <= self.now && s.arrived < s.len as f64 {
                    let got = (share * step).min(s.len as f64 - s.arrived);
                    s.arrived += got;
                    self.net_bytes += got;
                    if s.arrived >= s.len as f64 {
                        self.last_byte_ms = self.now + step;
                    }
                }
            }
            self.now += step;
            dt -= step;
        }
    }

    fn start_queued(&mut self) {
        let conns = match self.link {
            Link::Memory => usize::MAX,
            Link::Http1 { conns, .. } => conns,
        };
        while self.streams.len() < conns && !self.queued.is_empty() {
            let (id, offset, len) = self.queued.remove(0);
            let (arrived, headers_at) = match self.link {
                Link::Memory => (len as f64, self.now),
                Link::Http1 { rtt_ms, .. } => (0., self.now + rtt_ms),
            };
            if matches!(self.link, Link::Memory) {
                self.net_bytes += len as f64;
                self.last_byte_ms = self.now;
            }
            self.streams.push(Stream {
                id,
                offset,
                len,
                arrived,
                fed: 0,
                headers_at,
                headers_sent: false,
            });
        }
    }

    /// Drive `submit`'s query to `Done`, passing outputs to `sink`.
    fn run(
        &mut self,
        engine: &mut Engine,
        submit: impl FnOnce(&mut Engine),
        mut sink: impl FnMut(&Action),
    ) -> Run {
        let start = self.now;
        let net0 = self.net_bytes;
        let mut cpu = 0.;
        let mut first_strip = None;
        self.cpu(engine, &mut cpu, submit);
        loop {
            loop {
                let action = self.cpu(engine, &mut cpu, |e| e.poll(WorkBudget::UNLIMITED));
                match action {
                    Action::Fetch { id, offset, len, .. } => self.queued.push((id, offset, len)),
                    Action::Cancel { id } => {
                        self.queued.retain(|q| q.0 != id);
                        self.streams.retain(|s| s.id != id);
                    }
                    Action::Emit { token, .. } | Action::NativeStrip { token, .. } => {
                        first_strip.get_or_insert(self.now - start);
                        sink(&action);
                        self.cpu(engine, &mut cpu, |e| e.release(token));
                    }
                    Action::NativeView(_) | Action::Yield => {}
                    Action::Done { stats, .. } => {
                        return Run {
                            first_strip_ms: first_strip.unwrap_or(f64::NAN),
                            done_ms: self.now - start,
                            cpu_ms: cpu,
                            net_bytes: (self.net_bytes - net0).round() as u64,
                            last_byte_ms: self.last_byte_ms - start,
                            stats,
                        };
                    }
                    Action::Failed { err, .. } => panic!("query failed: {err}"),
                    Action::Idle => break,
                }
            }
            self.start_queued();
            // Hand the engine the oldest stream with a full slab (or its tail) ready.
            let ready = self.streams.iter().position(|s| {
                s.headers_at <= self.now
                    && (s.arrived.floor() as u64 - s.fed >= SLAB.min(s.len - s.fed) && s.fed < s.len)
            });
            if let Some(i) = ready {
                let (id, offset, len, fed, headers_sent) = {
                    let s = &self.streams[i];
                    (s.id, s.offset, s.len, s.fed, s.headers_sent)
                };
                if !headers_sent {
                    self.streams[i].headers_sent = true;
                    let meta = ResponseMeta {
                        status: 206,
                        content_range_start: Some(offset),
                        content_range_end_inclusive: Some(offset + len - 1),
                        content_length: Some(len),
                        validator: None,
                    };
                    self.cpu(engine, &mut cpu, |e| e.response_begin(id, &meta)).unwrap();
                }
                let n = SLAB.min(len - fed);
                let at = (offset + fed) as usize;
                let bytes = self.file[at..at + n as usize].to_vec();
                self.cpu(engine, &mut cpu, |e| e.ingest_bytes(id, &bytes)).unwrap();
                if let Some(s) = self.streams.iter_mut().find(|s| s.id == id) {
                    s.fed += n;
                    if s.fed == len {
                        self.streams.retain(|s| s.id != id);
                        self.cpu(engine, &mut cpu, |e| e.fetch_end(id, Ok(())));
                    }
                }
                continue;
            }
            // Nothing to hand over: wait for the network.
            let active = self.downloading().max(1) as f64;
            let wait = self
                .streams
                .iter()
                .map(|s| {
                    if s.headers_at > self.now {
                        s.headers_at - self.now
                    } else {
                        let want = (s.fed + SLAB.min(s.len - s.fed)) as f64;
                        ((want - s.arrived).max(0.) / (self.rate() / active)).max(1e-9)
                    }
                })
                .fold(f64::INFINITY, f64::min);
            assert!(wait.is_finite(), "deadlock: engine idle with nothing in flight");
            self.advance(wait);
        }
    }
}

// ---------------------------------------------------------------------------
// Queries and oracles
// ---------------------------------------------------------------------------

fn program() -> Program {
    Program::compile(&Expr::band(0)).unwrap()
}

fn window_query(window: Rect) -> QuerySpec {
    QuerySpec {
        inputs: vec![InputBinding::fixed(SRC, 0, 0)],
        window,
        reproj: None,
        resample: ResampleMode::Nearest,
        program: program(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    }
}

fn engine(cog: &CogIndex, early_stop: bool) -> Engine {
    let mut e = Engine::new(Config {
        early_stop,
        ..Config::default()
    });
    e.register_source_index(SRC, cog.clone());
    e
}

/// F32 canvas assembled from window fragments.
struct Canvas {
    width: u32,
    data: Vec<u8>,
}

impl Canvas {
    fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            data: vec![0; (width * height * 4) as usize],
        }
    }

    fn blit(&mut self, action: &Action) {
        let Action::Emit { rect, data, .. } = action else {
            return;
        };
        let fw = rect.width() as usize * 4;
        for (i, row) in data.chunks_exact(fw).enumerate() {
            let at = ((rect.y0 as usize + i) * self.width as usize + rect.x0 as usize) * 4;
            self.data[at..at + fw].copy_from_slice(row);
        }
    }
}

/// Rows of `window` that differ from the whole-block oracle (`truth`, row-major u16).
fn bad_rows(window: Rect, canvas: &Canvas, truth: &[u16], width: u32) -> u32 {
    let mut bad = 0;
    for y in window.y0..window.y1 {
        let row = (y - window.y0) as usize * window.width() as usize * 4;
        let ok = (window.x0..window.x1).all(|x| {
            let at = row + (x - window.x0) as usize * 4;
            let got = f32::from_le_bytes(canvas.data[at..at + 4].try_into().unwrap());
            got.to_bits() == f32::from(truth[(y * width + x) as usize]).to_bits()
        });
        bad += u32::from(!ok);
    }
    bad
}

/// Whole-block decode of tile (0, 0) with cogzilla, the independent oracle.
fn whole_tile_decode(cog: &CogIndex, file: &[u8]) -> (Vec<u16>, f64) {
    let block = cog.block(0, (0, 0), BandIndex::new(1).unwrap()).unwrap().unwrap();
    let mut times = Vec::new();
    let mut out = Vec::new();
    for _ in 0..WARM_REPS {
        let t = Instant::now();
        let decoded = block.decode_from_slice(file).unwrap();
        times.push(t.elapsed().as_secs_f64() * 1e3);
        out = (0..decoded.len())
            .map(|i| match decoded.sample(i).unwrap().value {
                SampleValue::U16(v) => v,
                v => panic!("unexpected sample {v:?}"),
            })
            .collect();
    }
    (out, median(&mut times))
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median of `reps` runs (by completion time).
fn repeat(reps: usize, mut f: impl FnMut() -> Run) -> Run {
    let mut runs: Vec<Run> = (0..reps).map(|_| f()).collect();
    let mut first: Vec<f64> = runs.iter().map(|r| r.first_strip_ms).collect();
    let mut cpu: Vec<f64> = runs.iter().map(|r| r.cpu_ms).collect();
    runs.sort_by(|a, b| a.done_ms.total_cmp(&b.done_ms));
    let mut mid = runs.swap_remove(reps / 2);
    mid.first_strip_ms = median(&mut first);
    mid.cpu_ms = median(&mut cpu);
    mid
}

fn ms(v: f64) -> String {
    if v < 10. {
        format!("{v:.2} ms")
    } else {
        format!("{v:.1} ms")
    }
}

fn kib(b: u64) -> String {
    format!("{:.1} KiB", b as f64 / 1024.)
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

struct Tile {
    file: Vec<u8>,
    cog: CogIndex,
    truth: Vec<u16>,
    whole_decode_ms: f64,
    compressed: u64,
}

fn single_tile() -> Tile {
    let file = write_cog(1024, 1024, 1024, [500_000., 4_990_000., 510_240., 5_000_240.], 32633, false);
    let cog = parse_cog(&file).unwrap();
    let (truth, whole_decode_ms) = whole_tile_decode(&cog, &file);
    // The oracle decoder agrees with the pixels we wrote.
    for y in (0..1024).step_by(61) {
        for x in 0..1024 {
            assert_eq!(truth[(y * 1024 + x) as usize], s2_pixel(x, y));
        }
    }
    let compressed = u64::from(cog.ifds[0].tile_byte_counts[0]);
    Tile {
        file,
        cog,
        truth,
        whole_decode_ms,
        compressed,
    }
}

fn run_window(tile: &Tile, link: Link, early_stop: bool, window: Rect) -> (Run, u32) {
    let mut bad = 0;
    let reps = if matches!(link, Link::Memory) { WARM_REPS } else { HTTP_REPS };
    let run = repeat(reps, || {
        let mut e = engine(&tile.cog, early_stop);
        let mut host = Host::new(link, tile.file.clone());
        let mut canvas = Canvas::new(window.width(), window.height());
        let run = host.run(&mut e, |e| {
            e.submit(window_query(window));
        }, |a| canvas.blit(a));
        bad = bad.max(bad_rows(window, &canvas, &tile.truth, 1024));
        run
    });
    (run, bad)
}

struct Gate {
    name: String,
    pass: bool,
}

fn gate(gates: &mut Vec<Gate>, name: impl Into<String>, pass: bool) {
    gates.push(Gate {
        name: name.into(),
        pass,
    });
}

fn scenario_top(tile: &Tile, gates: &mut Vec<Gate>) {
    let window = Rect::new(0, 0, 64, 64);
    println!("## 1. 64×64 top-edge window (y = 0..64) in a 1024×1024 DEFLATE+P2 uint16 tile\n");
    println!(
        "Tile: 2048.0 KiB decoded, {} compressed (ratio {:.2}). cogzilla whole-tile decode: {}.\n",
        kib(tile.compressed),
        2. * 1024. * 1024. / tile.compressed as f64,
        ms(tile.whole_decode_ms)
    );
    println!(
        "| Link | Mode | TTFC (first strip) | Completion | Engine CPU | Rows inflated | Bytes inflated from | Bytes over link | Bit-exact |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|:---:|");
    let mut derived = Vec::new();
    for link in [Link::Memory, Link::HTTP] {
        let (early, bad_e) = run_window(tile, link, true, window);
        let (full, bad_f) = run_window(tile, link, false, window);
        let whole_ttfc = full.last_byte_ms + tile.whole_decode_ms;
        let http = matches!(link, Link::Http1 { .. });
        let over_link = |r: &Run| if http { kib(r.net_bytes) } else { "local".into() };
        let exact = |b: u32| if b == 0 { "yes" } else { "NO" };
        for (mode, r, bad) in [("early stop", &early, bad_e), ("full-tile streaming", &full, bad_f)] {
            println!(
                "| {} | {mode} | {} | {} | {} | {} / 1024 | {} | {} | {} |",
                link.name(),
                ms(r.first_strip_ms),
                ms(r.done_ms),
                ms(r.cpu_ms),
                r.stats.early_stop.rows_decoded,
                kib(r.stats.bytes_ingested_blocks),
                over_link(r),
                exact(bad)
            );
        }
        println!(
            "| {} | whole-tile decoder (model: download, inflate all, then emit) | {} | {} | {} | 1024 / 1024 | {} | {} | n/a |",
            link.name(),
            ms(whole_ttfc),
            ms(whole_ttfc),
            ms(tile.whole_decode_ms),
            kib(tile.compressed),
            if http { kib(tile.compressed) } else { "local".into() },
        );
        let es = early.stats.early_stop;
        let speedup = full.done_ms / early.done_ms;
        let saved = full.net_bytes.saturating_sub(early.net_bytes);
        derived.push(format!(
            "- **{}**: TTFC {} vs {} for a whole-tile decoder (**{:.1}× sooner**); completion {} vs {} full-tile (**{:.1}× faster**); \
             engine CPU {} vs {} (**{:.1}× less**); rows inflated **{} vs 1024 ({:.2}%, {:.0}× fewer)**{}.",
            link.name(),
            ms(early.first_strip_ms),
            ms(whole_ttfc),
            whole_ttfc / early.first_strip_ms,
            ms(early.done_ms),
            ms(full.done_ms),
            speedup,
            ms(early.cpu_ms),
            ms(full.cpu_ms),
            full.cpu_ms / early.cpu_ms,
            es.rows_decoded,
            100. * es.rows_decoded as f64 / 1024.,
            1024. / es.rows_decoded as f64,
            if http {
                format!(
                    "; network **{} saved ({:.1}%)**",
                    kib(saved),
                    100. * saved as f64 / full.net_bytes as f64
                )
            } else {
                String::new()
            }
        ));
        if http {
            let t = early.stats.timeline;
            derived.push(format!(
                "- Engine telemetry (HTTP, early stop): `early_stop_blocks={}`, `rows_saved={}`, `rows_decoded={}`, \
                 `fetches_cancelled={}`, `bytes_cancelled={}`, `timeline.first_emit_ms={:.1}`, `timeline.complete_ms={:.1}`.",
                es.early_stop_blocks,
                es.rows_saved,
                es.rows_decoded,
                es.fetches_cancelled,
                es.bytes_cancelled,
                t.first_emit_ms.unwrap_or(f64::NAN),
                t.complete_ms.unwrap_or(f64::NAN),
            ));
            gate(gates, "top-edge: network bytes saved over HTTP/1.1", saved * 2 > full.net_bytes);
            gate(gates, "top-edge: early-cancel issued", es.fetches_cancelled == 1);
            gate(gates, "top-edge: completion faster over HTTP/1.1", speedup > 2.0);
        } else {
            gate(gates, "top-edge: CPU completion measurably faster (warm)", speedup > 2.0);
        }
        gate(
            gates,
            format!("top-edge ({}): rows inflated <= 8% (>= 10x fewer)", link.name()),
            es.rows_decoded * 100 <= 8 * 1024 && es.rows_decoded * 10 <= 1024,
        );
        gate(gates, format!("top-edge ({}): bit-exact", link.name()), bad_e == 0 && bad_f == 0);
    }
    println!();
    for line in derived {
        println!("{line}");
    }
    println!();
}

fn scenario_positions(tile: &Tile, gates: &mut Vec<Gate>) {
    println!("## 2. Window position inside the tile (64×64 windows, same tile)\n");
    println!("| Window | Rows inflated (early / full) | Rows saved | Warm completion (early / full) | HTTP completion (early / full) | HTTP bytes (early / full) | Bit-exact |");
    println!("|---|---:|---:|---:|---:|---:|:---:|");
    for (name, y0) in [("top y=0..64", 0), ("mid y=512..576", 512), ("bottom y=960..1024", 960)] {
        let window = Rect::new(448, y0, 512, y0 + 64);
        let (we, b1) = run_window(tile, Link::Memory, true, window);
        let (wf, b2) = run_window(tile, Link::Memory, false, window);
        let (he, b3) = run_window(tile, Link::HTTP, true, window);
        let (hf, b4) = run_window(tile, Link::HTTP, false, window);
        let saved = 1. - he.stats.early_stop.rows_decoded as f64 / 1024.;
        let exact = b1 + b2 + b3 + b4 == 0;
        println!(
            "| {name} | {} / {} | {:.1}% | {} / {} | {} / {} | {} / {} | {} |",
            he.stats.early_stop.rows_decoded,
            hf.stats.early_stop.rows_decoded,
            100. * saved,
            ms(we.done_ms),
            ms(wf.done_ms),
            ms(he.done_ms),
            ms(hf.done_ms),
            kib(he.net_bytes),
            kib(hf.net_bytes),
            if exact { "yes" } else { "NO" }
        );
        gate(gates, format!("{name}: bit-exact"), exact);
        match y0 {
            512 => gate(gates, "mid-tile: >= 40% rows saved", saved >= 0.40),
            960 => {
                gate(gates, "bottom-edge: 0 rows saved, 0 rows extra", he.stats.early_stop.rows_decoded == 1024);
                // No regression: same bytes, completion within noise of the baseline.
                gate(
                    gates,
                    "bottom-edge: no regression (same bytes, completion within 5%)",
                    he.net_bytes == hf.net_bytes && he.done_ms <= hf.done_ms * 1.05,
                );
            }
            _ => {}
        }
    }
    println!();
}

/// Polar stereographic (EPSG:3413) 4096² scene with overviews, viewed in Web Mercator.
fn scenario_polar(gates: &mut Vec<Gate>) {
    let res = 10.;
    let (x0, y1) = (400_000., -1_109_040.);
    let size = 4096u32;
    let bbox = [x0, y1 - res * f64::from(size), x0 + res * f64::from(size), y1];
    let file = write_cog(size, size, 1024, bbox, 3413, true);
    let cog = parse_cog(&file).unwrap();
    let src = CrsModel::from_geo_keys(&cog.geo_keys).unwrap();
    let dst = CrsModel::from_epsg(3857).unwrap();
    // Centre on the 2×2 tile junction; one output pixel ≈ one source pixel.
    let (cx, cy) = (x0 + 2048. * res, y1 - 2048. * res);
    let c = src.transform_point(&dst, cx, cy).unwrap();
    let e = src.transform_point(&dst, cx + res, cy).unwrap();
    let px = ((e.0 - c.0).powi(2) + (e.1 - c.1).powi(2)).sqrt();
    let target = |w: u32, h: u32, scale: f64| ReprojTarget {
        dst_crs: dst.clone(),
        dst_pixel_to_crs: Affine2D::from_gdal([
            c.0 - f64::from(w) / 2. * px * scale,
            px * scale,
            0.,
            c.1 + f64::from(h) / 2. * px * scale,
            0.,
            -px * scale,
        ]),
        width: w,
        height: h,
        patch_size: 64,
        resample_halo: 1,
    };
    let coarse = target(192, 128, 4.);
    let fine = target(768, 512, 1.);
    let query = |t: &ReprojTarget| QuerySpec {
        inputs: vec![InputBinding::auto(SRC, 0)],
        window: Rect::new(0, 0, t.width, t.height),
        reproj: Some(t.clone()),
        resample: ResampleMode::Bilinear,
        ..window_query(Rect::new(0, 0, 1, 1))
    };

    println!("## 3. Multi-tile polar coarse-to-fine viewport (EPSG:3413 → EPSG:3857, bilinear)\n");
    println!(
        "Source: 4096×4096 uint16 at 10 m, 1024² DEFLATE+P2 tiles, overviews (IFDs 0–2), {:.1} MiB. \
         Coarse pass: 192×128 viewport at 4× (overview). Fine pass: 768×512 at 1:1 (full resolution), \
         centred on a 2×2 tile junction near 79°N (rotated ~20°). Passes run back to back on one engine.\n",
        file.len() as f64 / (1 << 20) as f64
    );
    println!(
        "| Link | Mode | Time to first strip | TTFC (coarse coverage) | Full fine completion | Blocks (coarse + fine) | Rows inflated | Bytes inflated from | Bytes over link |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
    let mut canvases: BTreeMap<(bool, &str), Vec<u8>> = BTreeMap::new();
    for link in [Link::Memory, Link::HTTP] {
        let mut results = Vec::new();
        for early_stop in [true, false] {
            let reps = if matches!(link, Link::Memory) { 9 } else { 3 };
            let mut rows = Vec::new();
            for _ in 0..reps {
                let mut e = engine(&cog, early_stop);
                let mut host = Host::new(link, file.clone());
                let mut c1 = Canvas::new(coarse.width, coarse.height);
                let a = host.run(&mut e, |e| {
                    e.submit(query(&coarse));
                }, |act| c1.blit(act));
                let mut c2 = Canvas::new(fine.width, fine.height);
                let b = host.run(&mut e, |e| {
                    e.submit(query(&fine));
                }, |act| c2.blit(act));
                canvases.insert((early_stop, "coarse"), c1.data);
                canvases.insert((early_stop, "fine"), c2.data);
                rows.push((a, b));
            }
            rows.sort_by(|x, y| (x.0.done_ms + x.1.done_ms).total_cmp(&(y.0.done_ms + y.1.done_ms)));
            let (a, b) = rows.swap_remove(reps / 2);
            let first = a.first_strip_ms;
            let ttfc = a.done_ms;
            let total = a.done_ms + b.done_ms;
            let decoded = a.stats.early_stop.rows_decoded + b.stats.early_stop.rows_decoded;
            let blocks = (a.stats.blocks_fetched, b.stats.blocks_fetched);
            let ingested = a.stats.bytes_ingested_blocks + b.stats.bytes_ingested_blocks;
            println!(
                "| {} | {} | {} | {} | {} | {} + {} | {} | {} | {} |",
                link.name(),
                if early_stop { "early stop" } else { "full-tile streaming" },
                ms(first),
                ms(ttfc),
                ms(total),
                blocks.0,
                blocks.1,
                decoded,
                kib(ingested),
                if matches!(link, Link::Memory) {
                    "local".into()
                } else {
                    kib(a.net_bytes + b.net_bytes)
                }
            );
            // The engine's own telemetry stamps the same milestones on the host clock.
            assert!(a.stats.timeline.first_emit_ms.is_some() && b.stats.timeline.complete_ms.is_some());
            results.push((first, ttfc, total, decoded, ingested, a.net_bytes + b.net_bytes, blocks.1));
        }
        let (e, f) = (results[0], results[1]);
        println!(
            "| {} | **early stop vs full-tile** | {:.2}× | {:.2}× | {:.2}× | | {:.1}% fewer | {:.1}% fewer | {} |",
            link.name(),
            f.0 / e.0,
            f.1 / e.1,
            f.2 / e.2,
            100. * (1. - e.3 as f64 / f.3 as f64),
            100. * (1. - e.4 as f64 / f.4 as f64),
            if matches!(link, Link::Memory) {
                String::new()
            } else {
                format!("{:.1}% fewer", 100. * (1. - e.5 as f64 / f.5 as f64))
            }
        );
        gate(gates, format!("polar ({}): fine pass spans multiple tiles", link.name()), e.6 >= 4);
        gate(gates, format!("polar ({}): fewer rows inflated", link.name()), e.3 < f.3);
        if matches!(link, Link::Http1 { .. }) {
            gate(gates, "polar (HTTP): full fine completion not slower", e.2 <= f.2 * 1.02);
        }
    }
    let exact = canvases[&(true, "coarse")] == canvases[&(false, "coarse")]
        && canvases[&(true, "fine")] == canvases[&(false, "fine")];
    gate(gates, "polar: early-stop pixels identical to full-tile decode (both passes)", exact);
    println!();
}

fn scenario_pan(tile: &Tile, gates: &mut Vec<Gate>) {
    println!("## 4. Pan-down continuation on one engine (warm cache kept between views)\n");
    println!("| Step | Window | Rows inflated | Partial re-fetches | GETs | Cancelled GETs | Corrupt / missing rows |");
    println!("|---|---|---:|---:|---:|---:|---:|");
    let mut e = engine(&tile.cog, true);
    let mut host = Host::new(Link::HTTP, tile.file.clone());
    let steps = [
        ("1", Rect::new(0, 0, 64, 64)),
        ("2", Rect::new(0, 0, 64, 256)),
        ("3", Rect::new(0, 0, 1024, 1024)),
        ("4 (back up)", Rect::new(0, 0, 64, 64)),
    ];
    let mut total_bad = 0;
    for (step, window) in steps {
        let mut canvas = Canvas::new(window.width(), window.height());
        let run = host.run(&mut e, |e| {
            e.submit(window_query(window));
        }, |a| canvas.blit(a));
        let bad = bad_rows(window, &canvas, &tile.truth, 1024);
        total_bad += bad;
        let es = run.stats.early_stop;
        println!(
            "| {step} | x=0..{}, y={}..{} | {} | {} | {} | {} | {} |",
            window.x1,
            window.y0,
            window.y1,
            es.rows_decoded,
            es.partial_refetches,
            run.stats.http_block_fetches,
            es.fetches_cancelled,
            bad
        );
    }
    println!("\nEvery row of every step is compared with cogzilla's whole-tile decode.\n");
    gate(gates, "pan-down: 100% bit-exact, 0 corrupt/missing rows", total_bad == 0);
}

fn main() {
    let mut gates = Vec::new();
    println!("# Rastergeist TTFC benchmark: early-stop streaming inflate\n");
    let tile = single_tile();
    scenario_top(&tile, &mut gates);
    scenario_positions(&tile, &mut gates);
    scenario_polar(&mut gates);
    scenario_pan(&tile, &mut gates);

    println!("## Gates\n");
    let mut ok = true;
    for g in &gates {
        println!("- [{}] {}", if g.pass { "PASS" } else { "FAIL" }, g.name);
        ok &= g.pass;
    }
    if !ok {
        eprintln!("\nttfc_bench: one or more gates failed");
        std::process::exit(1);
    }
    println!("\nAll {} gates passed.", gates.len());
}
