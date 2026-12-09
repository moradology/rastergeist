//! Time to first content vs. completion for row-horizon early-stop inflate.
//!
//! `cargo run --release -p rg-sim --example ttfc_bench`
//!
//! The methodology is printed at the top of the output; see `print_methodology`.
//! Every scenario runs the same engine with `Config::early_stop` on and off. Every
//! output is checked against the source pixels (themselves checked against cogzilla's
//! whole-block decoder), except the reprojected polar views, which are checked
//! early-stop against full-tile decoding, bit for bit.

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
use rg_geo::{Camera3857, ReprojTarget};
use rg_plan::InputBinding;

const SRC: SourceId = SourceId(0);
/// Warm-memory delivery granularity: the worker's ingest slab.
const MEMORY_SLAB: u64 = 64 * 1024;
/// HTTP delivery granularity: one network read.
const HTTP_CHUNK: u64 = 16 * 1024;
const WARMUP: usize = 5;
const WARM_REPS: usize = 61;
const POLAR_WARM_REPS: usize = 21;
const HTTP_MBPS: f64 = 40.;
const HTTP_RTT_MS: f64 = 60.;
const HTTP_CONNS: usize = 6;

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

/// Smoothstep-interpolated value noise at `scale` pixels per cell.
fn value_noise(x: u32, y: u32, scale: u32, seed: u64) -> f64 {
    let (fx, fy) = (
        f64::from(x) / f64::from(scale),
        f64::from(y) / f64::from(scale),
    );
    let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
    let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
    let (sx, sy) = (tx * tx * (3. - 2. * tx), ty * ty * (3. - 2. * ty));
    let v = |dx, dy| unit(hash(x0 + dx, y0 + dy, seed));
    let top = v(0, 0) + (v(1, 0) - v(0, 0)) * sx;
    let bottom = v(0, 1) + (v(1, 1) - v(0, 1)) * sx;
    top + (bottom - top) * sy
}

/// Sentinel-2 L2A-like reflectance (DN ≈ 400..4300): terrain-scale variation, field
/// parcels with sharp edges, fine texture and ±6 DN sensor noise.
fn s2_pixel(x: u32, y: u32) -> u16 {
    let terrain = value_noise(x, y, 512, 1) * 1400.;
    let parcel = (unit(hash(i64::from(x / 48), i64::from(y / 37), 2)) * 900.).round();
    let texture = value_noise(x, y, 24, 3) * 400. + value_noise(x, y, 6, 4) * 180.;
    let noise = (hash(i64::from(x), i64::from(y), 5) % 13) as f64 - 6.;
    (400. + terrain + parcel + texture + noise).clamp(0., 65535.) as u16
}

fn write_cog(
    width: u32,
    height: u32,
    tile: u32,
    bbox: [f64; 4],
    epsg: u16,
    overviews: bool,
) -> Vec<u8> {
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

#[derive(Clone, Copy, PartialEq)]
enum Link {
    /// Every byte local; times are engine CPU.
    Memory,
    /// Modelled HTTP/1.1 with deterministic network-only time (CPU measured separately).
    Http,
}

impl Link {
    fn label(self) -> &'static str {
        match self {
            Self::Memory => "warm",
            Self::Http => "HTTP/1.1",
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

#[derive(Clone)]
struct Run {
    first_strip_ms: f64,
    done_ms: f64,
    cpu_ms: f64,
    /// Bytes that crossed the link, including bytes in flight when a range was cancelled.
    wire_bytes: u64,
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
    wire_bytes: f64,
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
            wire_bytes: 0.,
            last_byte_ms: 0.,
        }
    }

    fn chunk(&self) -> u64 {
        match self.link {
            Link::Memory => MEMORY_SLAB,
            Link::Http => HTTP_CHUNK,
        }
    }

    /// Run `f` on the engine and measure it. Warm memory charges the CPU time to the
    /// clock. HTTP keeps a network-only clock, so its times are exactly reproducible.
    fn cpu<T>(
        &mut self,
        engine: &mut Engine,
        cpu: &mut f64,
        f: impl FnOnce(&mut Engine) -> T,
    ) -> T {
        engine.set_clock_ms(self.now);
        let t = Instant::now();
        let out = f(engine);
        let dt = t.elapsed().as_secs_f64() * 1e3;
        *cpu += dt;
        if self.link == Link::Memory {
            self.now += dt;
        }
        out
    }

    fn rate(&self) -> f64 {
        HTTP_MBPS * 1e6 / 8. / 1e3
    }

    fn downloading(&self) -> usize {
        self.streams
            .iter()
            .filter(|s| s.headers_at <= self.now && s.arrived < s.len as f64)
            .count()
    }

    /// Advance the network by `dt` ms; active bodies share the bandwidth equally.
    fn advance(&mut self, mut dt: f64) {
        while dt > 1e-12 {
            let active = self.downloading();
            let share = if active > 0 {
                self.rate() / active as f64
            } else {
                0.
            };
            let mut step = dt;
            for s in &self.streams {
                if s.headers_at > self.now {
                    step = step.min(s.headers_at - self.now);
                } else if active > 0 && s.arrived < s.len as f64 {
                    step = step.min((s.len as f64 - s.arrived) / share);
                }
            }
            for s in &mut self.streams {
                if s.headers_at <= self.now && s.arrived < s.len as f64 {
                    let got = (share * step).min(s.len as f64 - s.arrived);
                    s.arrived += got;
                    self.wire_bytes += got;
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
            Link::Http => HTTP_CONNS,
        };
        while self.streams.len() < conns && !self.queued.is_empty() {
            let (id, offset, len) = self.queued.remove(0);
            let local = self.link == Link::Memory;
            if local {
                self.wire_bytes += len as f64;
                self.last_byte_ms = self.now;
            }
            self.streams.push(Stream {
                id,
                offset,
                len,
                arrived: if local { len as f64 } else { 0. },
                fed: 0,
                headers_at: self.now + if local { 0. } else { HTTP_RTT_MS },
                headers_sent: false,
            });
        }
    }

    /// Drive the submitted query to `Done`, passing outputs to `sink`.
    fn run(
        &mut self,
        engine: &mut Engine,
        submit: impl FnOnce(&mut Engine),
        mut sink: impl FnMut(&Action),
    ) -> Run {
        let start = self.now;
        let wire0 = self.wire_bytes;
        let mut cpu = 0.;
        let mut first_strip = None;
        self.cpu(engine, &mut cpu, submit);
        loop {
            loop {
                let action = self.cpu(engine, &mut cpu, |e| e.poll(WorkBudget::UNLIMITED));
                match action {
                    Action::Fetch {
                        id, offset, len, ..
                    } => self.queued.push((id, offset, len)),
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
                            wire_bytes: (self.wire_bytes - wire0).round() as u64,
                            last_byte_ms: self.last_byte_ms - start,
                            stats,
                        };
                    }
                    Action::Failed { err, .. } => panic!("query failed: {err}"),
                    Action::Idle => break,
                }
            }
            self.start_queued();
            let chunk = self.chunk();
            // Hand the engine the oldest stream with a full chunk (or its tail) ready.
            let ready = self.streams.iter().position(|s| {
                s.headers_at <= self.now
                    && s.fed < s.len
                    && s.arrived.floor() as u64 - s.fed >= chunk.min(s.len - s.fed)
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
                    self.cpu(engine, &mut cpu, |e| e.response_begin(id, &meta))
                        .unwrap();
                }
                let n = chunk.min(len - fed);
                let at = (offset + fed) as usize;
                let bytes = self.file[at..at + n as usize].to_vec();
                self.cpu(engine, &mut cpu, |e| e.ingest_bytes(id, &bytes))
                    .unwrap();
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
            let share = self.rate() / self.downloading().max(1) as f64;
            let wait = self
                .streams
                .iter()
                .map(|s| {
                    if s.headers_at > self.now {
                        s.headers_at - self.now
                    } else {
                        let want = (s.fed + chunk.min(s.len - s.fed)) as f64;
                        ((want - s.arrived).max(0.) / share).max(1e-9)
                    }
                })
                .fold(f64::INFINITY, f64::min);
            assert!(
                wait.is_finite(),
                "deadlock: engine idle with nothing in flight"
            );
            self.advance(wait);
        }
    }
}

// ---------------------------------------------------------------------------
// Statistics and formatting
// ---------------------------------------------------------------------------

/// Median with interquartile range.
#[derive(Clone, Copy)]
struct Dist {
    median: f64,
    q1: f64,
    q3: f64,
}

impl Dist {
    fn of(mut v: Vec<f64>) -> Self {
        v.sort_by(f64::total_cmp);
        let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
        Self {
            median: at(0.5),
            q1: at(0.25),
            q3: at(0.75),
        }
    }

    fn exact(v: f64) -> Self {
        Self {
            median: v,
            q1: v,
            q3: v,
        }
    }

    /// `0.31 ms` for exact values, `0.31 ms ±0.01` (half the IQR) for measured ones.
    fn show(self) -> String {
        let spread = (self.q3 - self.q1) / 2.;
        if spread == 0. {
            ms(self.median)
        } else {
            format!("{} ±{}", ms(self.median), num(spread))
        }
    }
}

fn num(v: f64) -> String {
    if v < 10. {
        format!("{v:.2}")
    } else {
        format!("{v:.1}")
    }
}

fn ms(v: f64) -> String {
    format!("{} ms", num(v))
}

fn kib(b: u64) -> String {
    format!("{:.1} KiB", b as f64 / 1024.)
}

/// Timing distributions over repeated runs (the counters are identical in every run).
struct Measured {
    first: Dist,
    done: Dist,
    cpu: Dist,
    run: Run,
}

/// Measure early stop (`f(true)`) and full-tile (`f(false)`) runs. Warm runs alternate
/// the two modes so both see the same machine load; HTTP network-only time is exact, so
/// one run each gives the clock (CPU is measured in the warm rows).
fn measure_pair(link: Link, reps: usize, mut f: impl FnMut(bool) -> Run) -> [Measured; 2] {
    let (warmup, reps) = if link == Link::Http {
        (0, 1)
    } else {
        (WARMUP, reps)
    };
    let mut runs: [Vec<Run>; 2] = [Vec::new(), Vec::new()];
    for i in 0..warmup + reps {
        for (slot, early_stop) in [(0, true), (1, false)] {
            let run = f(early_stop);
            if i >= warmup {
                runs[slot].push(run);
            }
        }
    }
    runs.map(|runs| Measured {
        first: Dist::of(runs.iter().map(|r| r.first_strip_ms).collect()),
        done: Dist::of(runs.iter().map(|r| r.done_ms).collect()),
        cpu: Dist::of(runs.iter().map(|r| r.cpu_ms).collect()),
        run: runs.into_iter().next_back().unwrap(),
    })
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

struct Tile {
    file: Vec<u8>,
    cog: CogIndex,
    truth: Vec<u16>,
    whole_decode: Dist,
    compressed: u64,
}

/// One 1024×1024 DEFLATE+P2 tile, its cogzilla whole-tile decode (the oracle) and the
/// time that decode takes.
fn single_tile() -> Tile {
    let file = write_cog(
        1024,
        1024,
        1024,
        [500_000., 4_990_000., 510_240., 5_000_240.],
        32633,
        false,
    );
    let cog = parse_cog(&file).unwrap();
    let block = cog
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap();
    let mut times = Vec::new();
    let mut truth = Vec::new();
    for i in 0..WARMUP + WARM_REPS {
        let t = Instant::now();
        let decoded = block.decode_from_slice(&file).unwrap();
        if i >= WARMUP {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        truth = (0..decoded.len())
            .map(|i| match decoded.sample(i).unwrap().value {
                SampleValue::U16(v) => v,
                v => panic!("unexpected sample {v:?}"),
            })
            .collect();
    }
    for y in 0..1024 {
        for x in 0..1024 {
            assert_eq!(
                truth[(y * 1024 + x) as usize],
                s2_pixel(x, y),
                "oracle at ({x}, {y})"
            );
        }
    }
    let compressed = u64::from(cog.ifds[0].tile_byte_counts[0]);
    Tile {
        file,
        cog,
        truth,
        whole_decode: Dist::of(times),
        compressed,
    }
}

/// Early-stop and full-tile measurements of one window, plus the worst bad-row count.
fn run_window(tile: &Tile, link: Link, window: Rect) -> ([Measured; 2], u32) {
    let mut bad = 0;
    let m = measure_pair(link, WARM_REPS, |early_stop| {
        let mut e = engine(&tile.cog, early_stop);
        let mut host = Host::new(link, tile.file.clone());
        let mut canvas = Canvas::new(window.width(), window.height());
        let run = host.run(
            &mut e,
            |e| {
                e.submit(window_query(window));
            },
            |a| canvas.blit(a),
        );
        bad = bad.max(bad_rows(window, &canvas, &tile.truth, 1024));
        run
    });
    (m, bad)
}

struct Gates(Vec<(String, bool)>);

impl Gates {
    fn check(&mut self, name: impl Into<String>, pass: bool) {
        self.0.push((name.into(), pass));
    }
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

fn print_methodology(tile: &Tile) {
    println!("# Rastergeist TTFC benchmark: early-stop streaming inflate\n");
    println!("Methodology");
    println!(
        "- Data: synthetic Sentinel-2 L2A-like uint16 reflectance (terrain, field parcels, texture, \
         ±6 DN noise), written by cogzilla-tiff with DEFLATE + Predictor 2; compression {:.2}:1 \
         (real S2 bands with these settings are typically 1.5–2.5:1).",
        2. * 1024. * 1024. / tile.compressed as f64
    );
    println!(
        "- warm: all bytes local, fed in {} KiB slabs (the worker's ingest slab); times are engine \
         CPU on this machine, median ±half-IQR of {WARM_REPS} runs after {WARMUP} warm-up runs.",
        MEMORY_SLAB / 1024
    );
    println!(
        "- HTTP/1.1: {HTTP_RTT_MS} ms to first byte, {HTTP_MBPS} Mbit/s shared fairly by active \
         bodies, {HTTP_CONNS} connections, delivered in {} KiB reads. Times are network-only and \
         deterministic (engine CPU, shown separately, is not added), so they reproduce exactly.",
        HTTP_CHUNK / 1024
    );
    println!(
        "- Modes: early stop (`Config::early_stop`, default) vs full-tile streaming (same engine, \
         whole tiles). The whole-tile decoder row models a classic reader: download the tile, \
         inflate it with cogzilla, then emit."
    );
    println!(
        "- Wire bytes count every byte that crossed the link; `bytes_cancelled` counts requested \
         bytes the engine never received (a real link also delivers what is in flight at the \
         cancel). TIFF metadata is preloaded.\n"
    );
}

fn scenario_top(tile: &Tile, gates: &mut Gates) {
    let window = Rect::new(0, 0, 64, 64);
    println!("## 1. 64×64 top-edge window (rows 0–64) in one 1024×1024 tile\n");
    println!(
        "Tile: 2048 KiB decoded, {} compressed. cogzilla whole-tile decode: {}.\n",
        kib(tile.compressed),
        tile.whole_decode.show()
    );
    println!(
        "| Link | Decoder | First strip | Complete | Engine CPU | Rows inflated | Fed | Wire |"
    );
    println!("|---|---|--:|--:|--:|--:|--:|--:|");
    let mut summary = Vec::new();
    for link in [Link::Memory, Link::Http] {
        let ([early, full], bad) = run_window(tile, link, window);
        let wire = |m: &Measured| {
            if link == Link::Http {
                kib(m.run.wire_bytes)
            } else {
                "local".into()
            }
        };
        for (mode, m) in [("early stop", &early), ("full-tile", &full)] {
            println!(
                "| {} | {mode} | {} | {} | {} | {} | {} | {} |",
                link.label(),
                m.first.show(),
                m.done.show(),
                m.cpu.show(),
                m.run.stats.early_stop.rows_decoded,
                kib(m.run.stats.bytes_ingested_blocks),
                wire(m)
            );
        }
        let whole = match link {
            Link::Memory => tile.whole_decode,
            Link::Http => Dist::exact(full.run.last_byte_ms),
        };
        println!(
            "| {} | whole-tile decoder | {} | {} | {} | 1024 | {} | {} |",
            link.label(),
            whole.show(),
            whole.show(),
            tile.whole_decode.show(),
            kib(tile.compressed),
            if link == Link::Http {
                kib(tile.compressed)
            } else {
                "local".into()
            },
        );
        let es = early.run.stats.early_stop;
        let speedup = full.done.median / early.done.median;
        let saved = full.run.wire_bytes.saturating_sub(early.run.wire_bytes);
        match link {
            Link::Memory => {
                summary.push(format!(
                    "- warm: completion {} vs {} full-tile (**{:.1}× faster**), engine CPU **{:.1}× less**, \
                     first strip {} (both streaming modes) vs {} for the whole-tile decoder.",
                    early.done.show(),
                    full.done.show(),
                    speedup,
                    full.cpu.median / early.cpu.median,
                    early.first.show(),
                    whole.show()
                ));
                gates.check(
                    "top-edge: CPU completion measurably faster (warm)",
                    speedup > 2.,
                );
            }
            Link::Http => {
                summary.push(format!(
                    "- HTTP/1.1: completion {} vs {} (**{:.1}× faster**), wire **{} saved ({:.1}%)**, \
                     first strip {} vs {} for the whole-tile decoder (+ its {} inflate).",
                    ms(early.done.median),
                    ms(full.done.median),
                    speedup,
                    kib(saved),
                    100. * saved as f64 / full.run.wire_bytes as f64,
                    ms(early.first.median),
                    ms(whole.median),
                    tile.whole_decode.show()
                ));
                let t = early.run.stats.timeline;
                summary.push(format!(
                    "- Engine stats (HTTP, early stop): `early_stop_blocks={}` `rows_saved={}` `rows_decoded={}` \
                     `fetches_cancelled={}` `bytes_cancelled={}` `timeline.first_emit_ms={}` `timeline.complete_ms={}`. \
                     The network-only clock cancels on a read boundary, so wire = fed here; on a real link \
                     the bytes already in flight when the cancel is issued still arrive (≤ one read per range).",
                    es.early_stop_blocks,
                    es.rows_saved,
                    es.rows_decoded,
                    es.fetches_cancelled,
                    es.bytes_cancelled,
                    num(t.first_emit_ms.unwrap_or(f64::NAN)),
                    num(t.complete_ms.unwrap_or(f64::NAN)),
                ));
                gates.check(
                    "top-edge: network bytes saved over HTTP/1.1",
                    saved * 2 > full.run.wire_bytes,
                );
                gates.check("top-edge: early-cancel issued", es.fetches_cancelled == 1);
                gates.check("top-edge: completion faster over HTTP/1.1", speedup > 2.);
                gates.check(
                    "top-edge: first strip precedes completion (16 KiB reads)",
                    early.first.median < early.done.median,
                );
            }
        }
        gates.check(
            format!(
                "top-edge ({}): rows inflated <= 8% (>= 10x fewer)",
                link.label()
            ),
            es.rows_decoded * 100 <= 8 * 1024 && es.rows_decoded * 10 <= 1024,
        );
        gates.check(format!("top-edge ({}): bit-exact", link.label()), bad == 0);
    }
    println!();
    for line in summary {
        println!("{line}");
    }
    println!(
        "- Streaming alone already gives the early first strip; early stop adds the completion, CPU and \
         wire-byte savings.\n"
    );
}

fn scenario_positions(tile: &Tile, gates: &mut Gates) {
    println!("## 2. Window depth inside the tile (64×64 windows, x = 448..512)\n");
    println!(
        "| Rows | Rows inflated | Saved | Warm complete (ms) | HTTP complete (ms) | Wire (KiB) | Exact |"
    );
    println!("|---|--:|--:|--:|--:|--:|:-:|");
    for (y0, label) in [
        (0, "0–64 top"),
        (512, "512–576 mid"),
        (960, "960–1024 bottom"),
    ] {
        let window = Rect::new(448, y0, 512, y0 + 64);
        let ([we, wf], b1) = run_window(tile, Link::Memory, window);
        let ([he, hf], b2) = run_window(tile, Link::Http, window);
        let rows = he.run.stats.early_stop.rows_decoded;
        let saved = 1. - rows as f64 / 1024.;
        let exact = b1 + b2 == 0;
        let warm = |d: Dist| format!("{}±{}", num(d.median), num((d.q3 - d.q1) / 2.));
        println!(
            "| {label} | {rows} / 1024 | {:.1}% | {} / {} | {} / {} | {:.1} / {:.1} | {} |",
            100. * saved,
            warm(we.done),
            warm(wf.done),
            num(he.done.median),
            num(hf.done.median),
            he.run.wire_bytes as f64 / 1024.,
            hf.run.wire_bytes as f64 / 1024.,
            if exact { "yes" } else { "NO" }
        );
        gates.check(format!("{label}: bit-exact"), exact);
        match y0 {
            512 => gates.check("mid-tile: >= 40% rows saved", saved >= 0.40),
            960 => {
                gates.check("bottom-edge: 0 rows saved, 0 rows extra", rows == 1024);
                gates.check(
                    "bottom-edge: no regression (identical wire bytes and HTTP time)",
                    he.run.wire_bytes == hf.run.wire_bytes && he.done.median <= hf.done.median,
                );
            }
            _ => {}
        }
    }
    println!("\n(early stop / full-tile; warm: median ±half-IQR; HTTP: network-only, exact)\n");
}

/// Polar stereographic (EPSG:3413) 4096² scene with overviews, viewed in Web Mercator.
fn scenario_polar(gates: &mut Gates) {
    let res = 10.;
    let (x0, y1) = (400_000., -1_109_040.);
    let size = 4096u32;
    let bbox = [
        x0,
        y1 - res * f64::from(size),
        x0 + res * f64::from(size),
        y1,
    ];
    let file = write_cog(size, size, 1024, bbox, 3413, true);
    let cog = parse_cog(&file).unwrap();
    let src = CrsModel::from_geo_keys(&cog.geo_keys).unwrap();
    let dst = CrsModel::from_epsg(3857).unwrap();
    // Centred on the 2×2 tile junction; one output pixel ≈ one source pixel.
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

    println!("## 3. Multi-tile polar coarse-to-fine viewport (EPSG:3413 → EPSG:3857)\n");
    println!(
        "4096×4096 uint16 at 10 m, 1024² tiles + overviews ({:.1} MiB), near 79°N. Screen patches: a \
         192×128 coarse pass (overview, bilinear) then a 768×512 fine pass at 1:1 centred on a 2×2 \
         tile junction, back to back on one engine. **TTFC** (time to first useful coverage) = the \
         whole viewport covered at coarse resolution.\n",
        file.len() as f64 / (1 << 20) as f64
    );
    println!(
        "| Link | Path / decoder | First strip | TTFC (coarse) | Fine complete | Rows | Fed | Wire |"
    );
    println!("|---|---|--:|--:|--:|--:|--:|--:|");
    let mut canvases: BTreeMap<(bool, &str), Vec<u8>> = BTreeMap::new();
    for link in [Link::Memory, Link::Http] {
        let mut last = [None, None];
        let mut samples: [[Vec<f64>; 3]; 2] = Default::default();
        let (warmup, reps) = if link == Link::Memory {
            (WARMUP, POLAR_WARM_REPS)
        } else {
            (0, 1)
        };
        // Alternate the modes so both see the same machine load.
        for i in 0..warmup + reps {
            for (slot, early_stop) in [(0, true), (1, false)] {
                let mut e = engine(&cog, early_stop);
                let mut host = Host::new(link, file.clone());
                let mut c1 = Canvas::new(coarse.width, coarse.height);
                let a = host.run(
                    &mut e,
                    |e| {
                        e.submit(query(&coarse));
                    },
                    |act| c1.blit(act),
                );
                let mut c2 = Canvas::new(fine.width, fine.height);
                let b = host.run(
                    &mut e,
                    |e| {
                        e.submit(query(&fine));
                    },
                    |act| c2.blit(act),
                );
                if i < warmup {
                    continue;
                }
                canvases.insert((early_stop, "coarse"), c1.data);
                canvases.insert((early_stop, "fine"), c2.data);
                for (v, x) in samples[slot].iter_mut().zip([
                    a.first_strip_ms,
                    a.done_ms,
                    a.done_ms + b.done_ms,
                ]) {
                    v.push(x);
                }
                last[slot] = Some((a, b));
            }
        }
        let mut results = Vec::new();
        for (slot, early_stop) in [(0, true), (1, false)] {
            let (a, b) = last[slot].take().unwrap();
            let rows = a.stats.early_stop.rows_decoded + b.stats.early_stop.rows_decoded;
            let fed = a.stats.bytes_ingested_blocks + b.stats.bytes_ingested_blocks;
            let wire = a.wire_bytes + b.wire_bytes;
            let [first, ttfc, total] = std::mem::take(&mut samples[slot]).map(Dist::of);
            println!(
                "| {} | patches, {} | {} | {} | {} | {rows} | {} | {} |",
                link.label(),
                if early_stop {
                    "early stop"
                } else {
                    "full-tile"
                },
                first.show(),
                ttfc.show(),
                total.show(),
                kib(fed),
                if link == Link::Http {
                    kib(wire)
                } else {
                    "local".into()
                }
            );
            results.push((
                first.median,
                ttfc.median,
                total.median,
                rows,
                wire,
                b.stats.blocks_fetched,
            ));
        }
        let (e, f) = (results[0], results[1]);
        println!(
            "| {} | **early stop ÷ full-tile** | {:.2}× | **{:.2}×** | **{:.2}×** | {:.0}% fewer | | {} |",
            link.label(),
            f.0 / e.0,
            f.1 / e.1,
            f.2 / e.2,
            100. * (1. - e.3 as f64 / f.3 as f64),
            if link == Link::Http {
                format!("{:.0}% fewer", 100. * (1. - e.4 as f64 / f.4 as f64))
            } else {
                String::new()
            }
        );
        gates.check(
            format!("polar ({}): fine pass spans multiple tiles", link.label()),
            e.5 >= 4,
        );
        gates.check(
            format!("polar ({}): fewer rows inflated", link.label()),
            e.3 < f.3,
        );
        if link == Link::Http {
            gates.check(
                "polar (HTTP): TTFC and fine completion sooner",
                e.1 < f.1 && e.2 < f.2,
            );
        }
    }

    // Native GPU tiles: the engine stamps coarse coverage itself. Exempt from early stop
    // (a resident texture must hold its whole, validated block), so both modes coincide.
    let camera = {
        let at = |dx: f64, dy: f64| [c.0 + dx * px * 384., c.1 + dy * px * 256.];
        let (lo, hi) = (at(-1., -1.), at(1., 1.));
        Camera3857 {
            bounds: [lo[0], lo[1], hi[0], hi[1]],
            width: 768,
            height: 512,
        }
    };
    let mut native = Vec::new();
    for early_stop in [true, false] {
        let mut e = engine(&cog, early_stop);
        let mut host = Host::new(Link::Http, file.clone());
        let run = host.run(
            &mut e,
            |e| {
                e.submit_native_camera(
                    vec![InputBinding::auto(SRC, 0)],
                    camera,
                    program(),
                    Vec::new(),
                );
            },
            |_| {},
        );
        let t = run.stats.timeline;
        let show = |v: Option<f64>| v.map_or("n/a".into(), ms);
        println!(
            "| HTTP/1.1 | native tiles, early stop {} † | {} | {} | {} | {} | {} | {} |",
            if early_stop { "on" } else { "off" },
            show(t.first_emit_ms),
            show(t.coarse_coverage_ms),
            show(t.complete_ms),
            run.stats.early_stop.rows_decoded,
            kib(run.stats.bytes_ingested_blocks),
            kib(run.wire_bytes)
        );
        native.push(run);
    }
    let exact = canvases[&(true, "coarse")] == canvases[&(false, "coarse")]
        && canvases[&(true, "fine")] == canvases[&(false, "fine")];
    println!(
        "\n† Native GPU tiles are exempt from early stop: a resident texture holds its whole, validated \
         block, so both rows match. Their times are the engine's own `timeline` stamps \
         (`first_emit_ms`, `coarse_coverage_ms` for the coarse underlay, `complete_ms`). Screen-patch \
         TTFC is the coarse pass's completion on the host clock. Early-stop patches are bit-identical \
         to full-tile patches: {}.\n",
        if exact { "yes" } else { "NO" }
    );
    gates.check(
        "polar: early-stop pixels identical to full-tile decoding (both passes)",
        exact,
    );
    let (on, off) = (&native[0].stats, &native[1].stats);
    gates.check(
        "polar native: coarse coverage stamped by the engine, before completion",
        on.timeline
            .coarse_coverage_ms
            .zip(on.timeline.complete_ms)
            .is_some_and(|(c, d)| c < d),
    );
    gates.check(
        "polar native: exempt from early stop (identical rows, bytes and times)",
        on.early_stop.early_stop_blocks == 0
            && on.early_stop.rows_decoded == off.early_stop.rows_decoded
            && on.bytes_ingested_blocks == off.bytes_ingested_blocks
            && on.timeline == off.timeline,
    );
}

fn scenario_pan(tile: &Tile, gates: &mut Gates) {
    println!(
        "## 4. Pan-down continuation on one engine (warm cache kept between views, HTTP/1.1)\n"
    );
    println!("| Step | Window | Rows inflated | Re-fetches | GETs | Wire | Time | Bad rows |");
    println!("|---|---|--:|--:|--:|--:|--:|--:|");
    let mut e = engine(&tile.cog, true);
    let mut host = Host::new(Link::Http, tile.file.clone());
    let steps = [
        ("1", Rect::new(0, 0, 64, 64)),
        ("2", Rect::new(0, 0, 64, 256)),
        ("3", Rect::new(0, 0, 1024, 1024)),
        ("4 (back up)", Rect::new(0, 0, 64, 64)),
    ];
    let mut total_bad = 0;
    let mut wire = 0;
    for (step, window) in steps {
        let mut canvas = Canvas::new(window.width(), window.height());
        let run = host.run(
            &mut e,
            |e| {
                e.submit(window_query(window));
            },
            |a| canvas.blit(a),
        );
        let bad = bad_rows(window, &canvas, &tile.truth, 1024);
        total_bad += bad;
        wire += run.wire_bytes;
        let es = run.stats.early_stop;
        println!(
            "| {step} | x 0–{}, rows {}–{} | {} | {} | {} | {} | {} | {bad} |",
            window.x1,
            window.y0,
            window.y1,
            es.rows_decoded,
            es.partial_refetches,
            run.stats.http_block_fetches,
            kib(run.wire_bytes),
            ms(run.done_ms),
        );
    }
    println!(
        "\nA deeper view re-fetches a partial block from byte 0 (steps 2–3 re-download the rows already \
         seen); total wire {} vs {} for one full-tile view. Every row is compared with cogzilla's \
         whole-tile decode.\n",
        kib(wire),
        kib(tile.compressed)
    );
    gates.check(
        "pan-down: 100% bit-exact, 0 corrupt/missing rows",
        total_bad == 0,
    );
}

fn main() {
    let mut gates = Gates(Vec::new());
    let tile = single_tile();
    print_methodology(&tile);
    scenario_top(&tile, &mut gates);
    scenario_positions(&tile, &mut gates);
    scenario_polar(&mut gates);
    scenario_pan(&tile, &mut gates);

    println!("## Gates\n");
    let mut ok = true;
    for (name, pass) in &gates.0 {
        println!("- [{}] {name}", if *pass { "PASS" } else { "FAIL" });
        ok &= pass;
    }
    if !ok {
        eprintln!("\nttfc_bench: one or more gates failed");
        std::process::exit(1);
    }
    println!("\nAll {} gates passed.", gates.0.len());
}
