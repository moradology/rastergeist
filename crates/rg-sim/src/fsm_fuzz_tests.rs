//! Seeded, stateful FSM property fuzzing of `rg_session::Session` over the real
//! `rg_exec::Engine` (Sweeps #1-#5 explicit FSM invariants).
//!
//! Every seed builds a fresh session over five synthetic EPSG:3857 COGs (tiled
//! with overviews + nodata, tiled zstd-free plain, single-strip, 1-bit internal
//! mask, RGBA with unassociated alpha) and runs a random interleaving of real
//! host operations: native camera / mosaic / composite (with per-scene value
//! and key calibration) / point series / window / probe submits, chunked range
//! delivery, `FetchEnd(Ok|Err)`, validator changes on foreground, speculative and
//! detached fetches (multi-revision sources re-resolved and re-registered),
//! cancel / supersede, feasible and infeasible budgets with and without a decode
//! pool, live and stale `ManifestFailed`, camera samples + forecast ticks,
//! inspect / inspect-series, read credit, fragment release, `peek_len` with an
//! undersized poll buffer, and command replies dropped by an undersized FFI
//! buffer (`requeue_terminals`).
//!
//! Invariants are checked after EVERY step:
//! 1. Arena accounting: `used <= peak`, monotone peak, `used <= arena budget`
//!    (except right after an accepted shrink), and at quiescence a zero-planner
//!    budget is accepted and frees every byte (nothing leaked).
//! 2. Exactly-once terminals: at most one terminal per submitted `QueryId`, none
//!    for unknown queries, the run table agrees, and a terminal dropped by a
//!    rejected command or an undersized reply buffer is delivered by the next
//!    accepted command.
//! 3. Prefetch governor `pending_bytes <= MAX_PENDING` always, and zero after
//!    disable + drain + TTL expiry.
//! 4. A replacement that never publishes (rejected, cancelled or superseded
//!    before planning, or failed while resolving metadata) leaves every inspect
//!    readout and series sample (calibration included) bit-identical.
//! 5. Draining to completion reaches `Idle` with every submitted query terminal.
//!
//! Reproduce a single seed with `RG_FSM_SEED=<seed> RG_FSM_VARIANT=<name>` (`RG_FSM_DEBUG=1`
//! logs every poll); soak with `RG_FSM_SEEDS=<count>` / `RG_FSM_STEPS=<count>`.
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, OnceLock};

use rg_core::Affine2D;
use rg_testkit::geotiff::*;
use rg_format::{
    CogIndex, Compression, MaskBlockLayout, MaskIfdMeta, Predictor,
    fixture::{CogIndexBuilder, IfdMetaBuilder},
    parse_cog,
};
use rg_core::{FetchId, FragToken, QueryId, WorkBudget};
use rg_exec::{FetchClass, PrefetchPolicy, ResponseMeta};
use rg_session::kinematics::{Motion, Sample};
use rg_session::{
    Cmd, Event, Outcome, Payload, PollRecord, PollTag, Reply, RunKind, Session, SessionConfig,
    Submit, SubmitOptions, encode_events,
};

use crate::Rng;

const SIDE: u32 = 256;
const TILE: u32 = 32;
const MAX_PENDING: f64 = (4u64 << 20) as f64;
const DRAIN_LIMIT: usize = 20_000;

/// `b{slot}` with unit scale.
fn band_ir(slot: u8) -> Vec<u8> {
    vec![1, 0, 0, slot, 0, 0, 128, 63, 0, 0, 0, 0]
}
/// `2 * b0 + 1`: a calibration that changes every readout value.
const SCALED_IR: [u8; 12] = [1, 0, 0, 0, 0, 0, 0, 64, 0, 0, 128, 63];

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---- fixtures ------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Tiled,
    Plain,
    Striped,
    Masked,
    Rgba,
}

struct Asset {
    url: &'static str,
    kind: Kind,
    index: CogIndex,
    file: Arc<Vec<u8>>,
}

fn deflate(raw: &[u8]) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(raw).unwrap();
    enc.finish().unwrap()
}

fn value(px: u32, py: u32, salt: u32) -> u16 {
    ((px * 7 + py * 13 + salt * 101) % 4000 + 1) as u16
}

fn u16_cog(salt: u32, tile: Option<u32>, overviews: bool, nodata: bool) -> (CogIndex, Vec<u8>) {
    let spec = GeoTiffSpec {
        width: SIDE,
        height: SIDE,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: nodata.then_some("65535"),
        bbox: [0., 0., f64::from(SIDE), f64::from(SIDE)],
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: rg_testkit::Compression::Deflate,
        tile_size: tile,
        overviews,
        ..Default::default()
    };
    let file = write_geotiff_with_options(&spec, options, |buf| {
        for py in 0..SIDE {
            for px in 0..SIDE {
                let v = if nodata && (px + py) % 37 == 0 {
                    65535
                } else {
                    value(px, py, salt)
                };
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    })
    .to_vec();
    (parse_cog(&file).unwrap(), file)
}

fn rgba_cog() -> (CogIndex, Vec<u8>) {
    let spec = GeoTiffSpec {
        width: SIDE,
        height: SIDE,
        sample: GeoTiffSample::U8,
        bands: 4,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::Rgb,
        extra_samples: &[2],
        sample_format_tag: true,
        nodata: None,
        bbox: [0., 0., f64::from(SIDE), f64::from(SIDE)],
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: rg_testkit::Compression::Deflate,
        tile_size: Some(TILE),
        overviews: true,
        ..Default::default()
    };
    let file = write_geotiff_with_options(&spec, options, |buf| {
        for py in 0..SIDE {
            for px in 0..SIDE {
                let alpha = [0, 128, 255][((px / 4 + py / 4) % 3) as usize];
                buf.extend_from_slice(&[(px * 3 + py) as u8, (py * 2) as u8, 7, alpha]);
            }
        }
    })
    .to_vec();
    (parse_cog(&file).unwrap(), file)
}

/// `u16` COG with deflate data tiles and a deflate 1-bit internal mask (one mask tile unstored).
fn masked_cog() -> (CogIndex, Vec<u8>) {
    let mut file = vec![0u8; 128];
    let mut blob = |raw: Vec<u8>| {
        let b = deflate(&raw);
        let off = file.len() as u64;
        file.extend_from_slice(&b);
        (off, b.len() as u32)
    };
    let across = SIDE / TILE;
    let (mut offsets, mut counts) = (Vec::new(), Vec::new());
    let (mut m_offsets, mut m_counts) = (Vec::new(), Vec::new());
    for t in 0..across * across {
        let (x0, y0) = ((t % across) * TILE, (t / across) * TILE);
        let raw = (0..TILE * TILE)
            .flat_map(|i| value(x0 + i % TILE, y0 + i / TILE, 5).to_le_bytes())
            .collect();
        let (o, n) = blob(raw);
        offsets.push(o);
        counts.push(n);
    }
    for t in 0..across * across {
        let (x0, y0) = ((t % across) * TILE, (t / across) * TILE);
        let mut raw = Vec::new();
        for y in y0..y0 + TILE {
            for group in (x0..x0 + TILE).collect::<Vec<_>>().chunks(8) {
                raw.push(group.iter().enumerate().fold(0u8, |bits, (i, &x)| {
                    bits | (u8::from(!(x * 7 + y * 3).is_multiple_of(4)) << (7 - i))
                }));
            }
        }
        let (o, n) = blob(raw);
        let stored = t != 9;
        m_offsets.push(if stored { o } else { 0 });
        m_counts.push(if stored { n } else { 0 });
    }
    let mut ifd = IfdMetaBuilder::new(SIDE, SIDE)
        .tile_size(TILE, TILE)
        .sample_type(rg_core::SampleType::Uint16)
        .compression(Compression::Deflate)
        .pixel_to_crs(Affine2D {
            a: 1.,
            b: 0.,
            c: 0.,
            d: 0.,
            e: -1.,
            f: f64::from(SIDE),
        })
        .offsets_and_counts(offsets, counts)
        .build();
    ifd.mask_ifd = Some(Box::new(MaskIfdMeta {
        width: SIDE,
        height: SIDE,
        tile_width: TILE,
        tile_height: TILE,
        tiles_across: across,
        tiles_down: across,
        bits_per_sample: 1,
        compression: Compression::Deflate,
        predictor: Predictor::None,
        is_stripped: false,
        layout: MaskBlockLayout {
            tile_width: TILE,
            tile_height: TILE,
            predictor: Predictor::None,
            compression: Compression::Deflate,
            bits_per_sample: 1,
        },
        tile_offsets: m_offsets.into(),
        tile_byte_counts: m_counts.into(),
    }));
    (CogIndexBuilder::from_ifd(ifd).epsg(3857).build(), file)
}

fn assets() -> &'static [Asset] {
    static ASSETS: OnceLock<Vec<Asset>> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let mk = |url, kind, (index, file): (CogIndex, Vec<u8>)| Asset {
            url,
            kind,
            index,
            file: Arc::new(file),
        };
        vec![
            mk(
                "https://fuzz/tiled.tif",
                Kind::Tiled,
                u16_cog(1, Some(TILE), true, true),
            ),
            mk(
                "https://fuzz/plain.tif",
                Kind::Plain,
                u16_cog(2, Some(TILE), false, false),
            ),
            mk(
                "https://fuzz/strip.tif",
                Kind::Striped,
                u16_cog(3, None, false, true),
            ),
            mk("https://fuzz/masked.tif", Kind::Masked, masked_cog()),
            mk("https://fuzz/rgba.tif", Kind::Rgba, rgba_cog()),
        ]
    })
}

// ---- harness -------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Variant {
    name: &'static str,
    decode_pool: bool,
    prefetch: bool,
    paged: bool,
    arena: usize,
    salt: u64,
}

const BASIC: Variant = Variant {
    name: "basic",
    decode_pool: false,
    prefetch: false,
    paged: false,
    arena: 16 << 20,
    salt: 0x0b5e_55ed,
};
const PREFETCH: Variant = Variant {
    name: "prefetch",
    decode_pool: false,
    prefetch: true,
    paged: true,
    arena: 8 << 20,
    salt: 0x9e37_79b9,
};
const POOL: Variant = Variant {
    name: "pool",
    decode_pool: true,
    prefetch: false,
    paged: false,
    arena: 6 << 20,
    salt: 0xdec0_de00,
};
const POOL_WORKER_BYTES: usize = 2 << 20;

#[derive(Clone, Copy)]
struct Inflight {
    source: u32,
    offset: u64,
    end: u64,
    cursor: u64,
    headers: bool,
    parked: bool,
}

struct Track {
    ordinal: u64,
    kind: RunKind,
    terminal: Option<Outcome>,
}

type Readout = Vec<Option<([u64; 10], u32, bool)>>;

struct Host {
    s: Session,
    rng: Rng,
    seed: u64,
    variant: Variant,
    step: usize,
    ids: BTreeMap<u32, usize>,
    current: Vec<u32>,
    rev: Vec<u32>,
    ghosts: u32,
    inflight: BTreeMap<u64, Inflight>,
    frags: BTreeSet<u64>,
    runs: BTreeMap<QueryId, Track>,
    requeued: Vec<QueryId>,
    view: Option<(QueryId, u32)>,
    old_seqs: Vec<u32>,
    arena_bytes: usize,
    over_budget_ok: bool,
    last_peak: usize,
    now: f64,
    draining: bool,
    verbose: bool,
    digest: u64,
    log: Vec<String>,
    cov: BTreeMap<&'static str, u64>,
}

macro_rules! ensure {
    ($h:expr, $c:expr, $($fmt:tt)+) => {
        if !$c {
            $h.fail(format!($($fmt)+));
        }
    };
}

fn rejected(events: &[Event]) -> bool {
    events.iter().any(|e| matches!(e, Event::Rejected { .. }))
}

fn same_outcome(a: &Outcome, b: &Outcome) -> bool {
    match (a, b) {
        (Outcome::Failed { .. }, Outcome::Failed { .. }) => true,
        _ => a == b,
    }
}

impl Host {
    fn new(seed: u64, variant: Variant) -> Self {
        let mut rng = Rng::new(splitmix64(seed ^ variant.salt));
        let rows = [8, 16, 32][rng.range(0, 3)];
        let s = Session::new(SessionConfig {
            arena_bytes: variant.arena,
            streaming_band_rows: rows,
            max_inflight_fetches: rng.range(2, 9),
            gpu_expr: false,
            ..SessionConfig::default()
        });
        let mut h = Self {
            s,
            rng,
            seed,
            variant,
            step: 0,
            ids: BTreeMap::new(),
            current: Vec::new(),
            rev: vec![0; assets().len()],
            ghosts: 0,
            inflight: BTreeMap::new(),
            frags: BTreeSet::new(),
            runs: BTreeMap::new(),
            requeued: Vec::new(),
            view: None,
            old_seqs: Vec::new(),
            arena_bytes: variant.arena,
            over_budget_ok: false,
            last_peak: 0,
            now: 1000.0,
            draining: false,
            verbose: std::env::var("RG_FSM_DEBUG").is_ok(),
            digest: 0xcbf2_9ce4_8422_2325,
            log: Vec::new(),
            cov: BTreeMap::new(),
        };
        if variant.decode_pool {
            let ev = h.command(
                Cmd::SetDecodePool {
                    workers: 1,
                    per_worker_bytes: POOL_WORKER_BYTES,
                    slab_bytes: 4096,
                    slabs: 1,
                    window_rows: 8,
                },
                false,
            );
            ensure!(h, !rejected(&ev), "decode pool rejected: {ev:?}");
        }
        if variant.paged {
            h.command(
                Cmd::SetGpuLimits {
                    max_texture_size: 4096,
                    max_array_layers: 256,
                },
                false,
            );
            h.command(
                Cmd::SetPagedNative {
                    on: true,
                    page_size: 0,
                },
                false,
            );
            h.command(Cmd::SetNativeResidencyCap(64 << 20), false);
        }
        if variant.prefetch {
            h.command(Cmd::UseAdaptiveCoalescing, false);
            h.command(Cmd::SetDrainingEnabled(true), false);
            h.command(
                Cmd::SetPrefetch(PrefetchPolicy {
                    enabled: true,
                    ..Default::default()
                }),
                false,
            );
        }
        h.command(Cmd::SetClockMs(h.now), false);
        for asset in 0..assets().len() {
            let id = h.resolve(asset);
            h.current.push(id);
        }
        h
    }

    fn fail(&self, msg: String) -> ! {
        let tail = self.log[self.log.len().saturating_sub(40)..].join("\n  ");
        panic!(
            "FSM fuzz invariant violated: variant={} seed={} step={}\n{msg}\nrecent ops:\n  {tail}",
            self.variant.name, self.seed, self.step
        );
    }

    fn note(&mut self, s: String) {
        if self.log.len() > 400 {
            self.log.drain(..200);
        }
        self.log.push(format!("[{}] {s}", self.step));
    }

    fn hit(&mut self, k: &'static str) {
        *self.cov.entry(k).or_default() += 1;
    }

    fn mix(&mut self, words: &[u64]) {
        for w in words {
            for b in w.to_le_bytes() {
                self.digest = (self.digest ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }

    fn ordinal(&self, q: QueryId) -> u64 {
        self.runs.get(&q).map_or(0xffff, |t| t.ordinal)
    }

    fn chance(&mut self, n: usize) -> bool {
        self.rng.range(0, n) == 0
    }

    fn etag(&self, asset: usize) -> String {
        format!("\"a{asset}r{}\"", self.rev[asset])
    }

    /// Resolve the asset's current revision to a `SourceId` and register its index.
    fn resolve(&mut self, asset: usize) -> u32 {
        let ev = self.command(
            Cmd::ResolveSource {
                url: assets()[asset].url.into(),
                revision: format!("r{}", self.rev[asset]),
            },
            false,
        );
        let Some(Event::Reply(Reply::Source(id))) = ev.last() else {
            self.fail(format!("ResolveSource answered {ev:?}"));
        };
        let id = *id;
        self.command(
            Cmd::RegisterSource {
                source: id,
                index: Box::new(assets()[asset].index.clone()),
            },
            false,
        );
        self.command(
            Cmd::SetTransport {
                source: id,
                origin: 1,
                connections: 0,
            },
            false,
        );
        self.ids.insert(id.0, asset);
        id.0
    }

    // ---- command / poll wrappers -----------------------------------------------------

    /// Apply `cmd` like `rg_command` does. `lossy` commands may have their reply dropped by
    /// an undersized FFI buffer (the shim then calls `requeue_terminals`).
    fn command(&mut self, cmd: Cmd, lossy: bool) -> Vec<Event> {
        let label = match &cmd {
            Cmd::IngestBytes { fetch, bytes } => {
                format!("IngestBytes({}, {}B)", fetch.0, bytes.len())
            }
            Cmd::RegisterSource { source, .. } => format!("RegisterSource({})", source.0),
            Cmd::Submit(s) | Cmd::SubmitWith(s, _) => format!("Submit({})", submit_label(s)),
            c => {
                let mut s = format!("{c:?}");
                s.truncate(160);
                s
            }
        };
        let is_release = matches!(cmd, Cmd::ReleaseFrag(_));
        let active_before = self.s.active();
        let events = self.s.command(cmd);
        self.mix(&[0xc0, label.len() as u64, events.len() as u64]);
        if rejected(&events) {
            self.note(format!("{label} -> {events:?}"));
            ensure!(
                self,
                events.len() == 1,
                "a rejected command must answer exactly [Rejected]: {events:?}"
            );
            ensure!(
                self,
                encode_events(&events).is_err(),
                "rejected reply must not encode"
            );
            ensure!(
                self,
                self.s.active() == active_before
                    || active_before
                        .is_some_and(|q| self.s.run(q).is_some_and(|r| !r.is_running())),
                "a rejected command changed the active run {active_before:?} -> {:?}",
                self.s.active()
            );
            self.hit("cmd_rejected");
            return events;
        }
        if let Err(e) = encode_events(&events) {
            self.fail(format!("accepted reply failed to encode: {e} ({events:?})"));
        }
        if lossy && !events.is_empty() && self.chance(3) {
            ensure!(
                self,
                !events.iter().any(|e| matches!(e, Event::Submitted { .. })),
                "lossy command submitted"
            );
            self.s.requeue_terminals(&events);
            for e in &events {
                if let Event::Terminal(t) = e {
                    self.requeued.push(t.query);
                    self.hit("terminal_requeued");
                }
            }
            self.note(format!(
                "{label} -> (reply dropped: undersized buffer) {events:?}"
            ));
            return Vec::new();
        }
        if !events.is_empty() {
            self.note(format!("{label} -> {events:?}"));
        } else if !matches!(label.as_str(), l if l.starts_with("IngestBytes")) {
            self.note(label);
        }
        for e in &events {
            match e {
                Event::Terminal(t) => self.terminal(t.query, t.outcome.clone(), "event"),
                Event::Submitted { query, kind } => {
                    ensure!(
                        self,
                        !self.runs.contains_key(query),
                        "QueryId {query:?} submitted twice"
                    );
                    let ordinal = self.runs.len() as u64;
                    self.runs.insert(
                        *query,
                        Track {
                            ordinal,
                            kind: *kind,
                            terminal: None,
                        },
                    );
                    self.mix(&[0x5b, ordinal]);
                }
                _ => {}
            }
        }
        if !is_release && !self.requeued.is_empty() {
            for q in std::mem::take(&mut self.requeued) {
                ensure!(
                    self,
                    self.runs[&q].terminal.is_some(),
                    "terminal of {q:?} dropped by an undersized reply was not redelivered by the next accepted command"
                );
            }
        }
        events
    }

    fn terminal(&mut self, q: QueryId, outcome: Outcome, via: &str) {
        let ordinal = self.ordinal(q);
        let code = match outcome {
            Outcome::Done => 0,
            Outcome::Failed { .. } => 1,
            Outcome::Superseded { .. } => 2,
            Outcome::Cancelled => 3,
        };
        self.mix(&[0x7e, ordinal, code]);
        let Some(track) = self.runs.get_mut(&q) else {
            self.fail(format!(
                "terminal {outcome:?} via {via} for never-submitted {q:?}"
            ));
        };
        if let Some(first) = &track.terminal {
            let first = first.clone();
            self.fail(format!(
                "duplicate terminal for {q:?}: first {first:?}, then {outcome:?} via {via}"
            ));
        }
        track.terminal = Some(outcome.clone());
        self.hit(match outcome {
            Outcome::Done => "terminal_done",
            Outcome::Failed { .. } => "terminal_failed",
            Outcome::Superseded { .. } => "terminal_superseded",
            Outcome::Cancelled => "terminal_cancelled",
        });
        if let Some(o) = self.s.outcome(q) {
            ensure!(
                self,
                same_outcome(&o, &outcome),
                "run table says {o:?} but {via} delivered {outcome:?} for {q:?}"
            );
        }
        ensure!(
            self,
            self.s.active() != Some(q),
            "{q:?} is still active after its terminal"
        );
    }

    fn poll(&mut self, budget: WorkBudget) -> PollRecord {
        if self.verbose {
            self.note(format!("poll budget={}", budget.0));
        }
        let rec = if self.chance(5) {
            // `rg_poll` with an undersized buffer: nothing is consumed until it fits.
            let len = self.s.peek_len(budget);
            let cap = self.rng.range(16, len + 1);
            if len > cap {
                if self.verbose {
                    self.note(format!("peek_len={len} > cap={cap}"));
                }
                self.hit("poll_buffer_small");
                if !self.draining && self.chance(3) {
                    self.interleave();
                }
                let len = self.s.peek_len(budget);
                let rec = self.s.poll(WorkBudget(0));
                ensure!(
                    self,
                    rec.encoded_len() == len,
                    "peek_len {len} != polled record length {} ({rec:?})",
                    rec.encoded_len()
                );
                rec
            } else {
                let rec = self.s.poll(WorkBudget(0));
                ensure!(self, rec.encoded_len() == len, "peek_len {len} != {rec:?}");
                rec
            }
        } else {
            self.s.poll(budget)
        };
        let bytes = rec.encode();
        ensure!(
            self,
            bytes.len() == rec.encoded_len(),
            "encoded_len mismatch"
        );
        let mut small = vec![0u8; bytes.len() - 1];
        ensure!(
            self,
            rec.encode_into(&mut small) == Err(bytes.len()),
            "undersized encode_into must report the needed length"
        );
        match PollRecord::decode(&bytes) {
            Ok((back, n)) => ensure!(
                self,
                n == bytes.len() && back.encode() == bytes,
                "poll record wire round-trip differs: {rec:?} vs {back:?}"
            ),
            Err(e) => self.fail(format!("poll record failed to decode: {e:?} ({rec:?})")),
        }
        self.handle(&rec);
        rec
    }

    fn handle(&mut self, rec: &PollRecord) {
        let q = QueryId(rec.query);
        let ord = self.ordinal(q);
        self.mix(&[
            0x90,
            rec.tag.code() as u64,
            if rec.query == 0 { 0 } else { ord },
        ]);
        if self.verbose || !matches!(rec.tag, PollTag::Idle | PollTag::Yield) {
            let mut s = format!("poll -> {:?} q={}", rec.tag, rec.query);
            if let Payload::Fetch {
                id,
                offset,
                len,
                class,
                source,
            } = &rec.payload
            {
                s += &format!(" fetch={id} src={source} {offset}+{len} {class:?}");
            }
            if let Payload::Failed { message } = &rec.payload {
                s += &format!(" {message}");
            }
            self.note(s);
        }
        match &rec.payload {
            Payload::Fetch {
                id,
                source,
                offset,
                len,
                class,
            } => {
                ensure!(
                    self,
                    !self.inflight.contains_key(id),
                    "fetch id {id} dispatched twice"
                );
                let file_len = self
                    .ids
                    .get(source)
                    .map_or(u64::MAX, |&a| assets()[a].file.len() as u64);
                let end = offset.saturating_add(*len).min(file_len);
                self.mix(&[
                    0xf0,
                    self.ids.get(source).map_or(99, |&a| a as u64),
                    *offset,
                    *len,
                ]);
                self.inflight.insert(
                    *id,
                    Inflight {
                        source: *source,
                        offset: *offset,
                        end,
                        cursor: *offset,
                        headers: false,
                        parked: false,
                    },
                );
                self.hit(match class {
                    FetchClass::Speculative => "fetch_speculative",
                    FetchClass::Foreground => "fetch_foreground",
                });
            }
            Payload::CancelFetch { id } => {
                self.inflight.remove(id);
                self.hit("fetch_cancel_record");
                if self.chance(4) {
                    // A late host abort for a fetch the engine already dropped.
                    self.command(
                        Cmd::FetchEnd {
                            fetch: FetchId(*id),
                            ok: false,
                        },
                        false,
                    );
                }
            }
            Payload::DecodeFetch { worker, .. } | Payload::ExtendDecode { worker, .. } => {
                // The fuzz host has no decode workers: report the lane lost so the
                // engine replays its blocks on the local path.
                let _ = self.s.take_decode_attachment();
                self.hit("decoder_lost");
                self.command(Cmd::DecoderLost { worker: *worker }, false);
            }
            Payload::ExternalDecode {
                key, generation, ..
            } => {
                let _ = self.s.take_decode_attachment();
                self.command(
                    Cmd::ExternalFailed {
                        key: *key,
                        generation: *generation,
                    },
                    false,
                );
            }
            Payload::Emit { token, len, .. } | Payload::NativeStrip { token, len, .. } => {
                ensure!(
                    self,
                    self.runs.contains_key(&q),
                    "fragment for never-submitted {q:?}"
                );
                let got = self.s.fragment(FragToken(*token)).map(|b| b.len() as u64);
                ensure!(
                    self,
                    got == Some(*len),
                    "fragment {token} holds {got:?} bytes, record says {len}"
                );
                ensure!(
                    self,
                    self.frags.insert(*token),
                    "token {token} delivered twice"
                );
                if matches!(rec.tag, PollTag::NativeStrip | PollTag::NativeBandStrip) {
                    ensure!(
                        self,
                        self.runs[&q].terminal.is_none(),
                        "native strip delivered for {q:?} after its terminal {:?}",
                        self.runs[&q].terminal
                    );
                }
                self.hit(if rec.tag == PollTag::Emit {
                    "emit"
                } else {
                    "native_strip"
                });
            }
            Payload::NativeView { len } => {
                let bytes = self.s.view(q);
                ensure!(
                    self,
                    bytes.len() as u64 == *len,
                    "manifest mailbox holds {} bytes, record says {len}",
                    bytes.len()
                );
                if let Some(m) = rg_exec::manifest_v4::decode(bytes)
                    && let Some((_, old)) = self.view.replace((q, m.seq))
                {
                    self.old_seqs.push(old);
                }
                self.hit("native_view");
            }
            Payload::Done(_) | Payload::Failed { .. } => {
                let Some(track) = self.runs.get(&q) else {
                    self.fail(format!(
                        "terminal record for never-submitted {q:?}: {rec:?}"
                    ));
                };
                let Some(t) = rec.terminal(track.kind) else {
                    self.fail(format!("terminal payload without terminal tag: {rec:?}"));
                };
                self.terminal(q, t.outcome, "poll");
            }
            Payload::ReadCredit { id, bytes } => {
                self.hit("read_credit_record");
                if let Some(f) = self.inflight.get_mut(id) {
                    f.parked = false;
                    let n = *bytes as usize;
                    self.deliver(*id, n.max(1));
                }
            }
            Payload::SeriesSample(_) => {
                ensure!(
                    self,
                    self.runs.contains_key(&q),
                    "series sample for unknown {q:?}"
                );
                self.hit("series_sample");
            }
            Payload::ResidentAnalytics(_) | Payload::PageAnalytics { .. } => {
                self.hit("resident_analytics");
            }
            _ => {}
        }
    }

    // ---- network ---------------------------------------------------------------------

    fn meta(&self, asset: usize, offset: u64, end: u64, etag: String) -> ResponseMeta {
        let total = assets()[asset].file.len() as u64;
        ResponseMeta {
            validator: Some(etag),
            ..ResponseMeta::partial(offset..end, total)
        }
    }

    /// Deliver up to `max` bytes of fetch `id` (headers first, `FetchEnd(Ok)` at EOF).
    fn deliver(&mut self, id: u64, max: usize) {
        let Some(f) = self.inflight.get(&id).copied() else {
            return;
        };
        let fetch = FetchId(id);
        let Some(&asset) = self.ids.get(&f.source) else {
            // Never-registered (ghost) source: the object does not exist.
            self.inflight.remove(&id);
            self.hit("ghost_404");
            self.command(
                Cmd::FetchFail {
                    fetch,
                    reason: "HTTP 404".into(),
                },
                false,
            );
            return;
        };
        if !f.headers {
            if !self.draining && self.chance(14) {
                // The object changed between dispatch and response.
                self.validator_change(id);
                return;
            }
            let meta = self.meta(asset, f.offset, f.end, self.etag(asset));
            let ev = self.command(Cmd::ResponseHeaders { fetch, meta }, false);
            if rejected(&ev) {
                self.inflight.remove(&id);
                self.hit("headers_rejected");
                return;
            }
            self.inflight.get_mut(&id).unwrap().headers = true;
        }
        let n = (f.end - f.cursor).min(max as u64);
        if n > 0 {
            let file = &assets()[asset].file;
            let chunk = &file[f.cursor as usize..(f.cursor + n) as usize];
            let ok = if self.chance(2) {
                self.s.ingest_bytes(fetch, chunk).is_ok()
            } else {
                !rejected(&self.command(
                    Cmd::IngestBytes {
                        fetch,
                        bytes: chunk.to_vec(),
                    },
                    false,
                ))
            };
            if !ok {
                self.inflight.remove(&id);
                self.hit("ingest_rejected");
                self.command(Cmd::FetchEnd { fetch, ok: false }, false);
                return;
            }
            self.hit("chunk");
        }
        let f = self.inflight.get_mut(&id).unwrap();
        f.cursor += n;
        if f.cursor >= f.end {
            self.inflight.remove(&id);
            self.command(Cmd::FetchEnd { fetch, ok: true }, false);
            self.hit("fetch_end_ok");
        }
    }

    fn pick_inflight(&mut self, want_unparked: bool) -> Option<u64> {
        let ids: Vec<u64> = self
            .inflight
            .iter()
            .filter(|(_, f)| !want_unparked || !f.parked)
            .map(|(&id, _)| id)
            .collect();
        (!ids.is_empty()).then(|| ids[self.rng.range(0, ids.len())])
    }

    fn op_deliver(&mut self) {
        if let Some(id) = self.pick_inflight(true) {
            let max = [1, 7, 64, 512, 4096, 1 << 20][self.rng.range(0, 6)];
            self.deliver(id, max);
        }
    }

    fn op_fail_fetch(&mut self) {
        if let Some(id) = self.pick_inflight(false) {
            self.inflight.remove(&id);
            let fetch = FetchId(id);
            self.hit("fetch_end_err");
            if self.chance(2) {
                self.command(Cmd::FetchEnd { fetch, ok: false }, false);
            } else {
                self.command(
                    Cmd::FetchFail {
                        fetch,
                        reason: "HTTP 503".into(),
                    },
                    false,
                );
            }
        }
    }

    fn op_read_credit(&mut self) {
        let Some(id) = self.pick_inflight(true) else {
            return;
        };
        let limit = [1u32, 256, 4096, 65536][self.rng.range(0, 4)];
        let ev = self.command(
            Cmd::ReadCredit {
                fetch: FetchId(id),
                limit,
            },
            false,
        );
        let Some(Event::Reply(Reply::ReadCredit(n))) = ev.last() else {
            self.fail(format!("ReadCredit answered {ev:?}"));
        };
        let n = *n;
        ensure!(self, n <= limit, "read credit {n} exceeds limit {limit}");
        if n == 0 {
            self.inflight.get_mut(&id).unwrap().parked = true;
            self.hit("read_credit_parked");
        } else {
            self.hit("read_credit_granted");
            self.deliver(id, n as usize);
        }
    }

    /// The object behind an in-flight GET changed: deliver the new validator, then (like a
    /// host) resolve and register the new revision under a fresh `SourceId`.
    fn op_validator_change(&mut self) {
        let candidates: Vec<u64> = self
            .inflight
            .iter()
            .filter(|(_, f)| !f.headers && self.ids.contains_key(&f.source))
            .map(|(&id, _)| id)
            .collect();
        if candidates.is_empty() {
            return;
        }
        let speculative: Vec<u64> = candidates
            .iter()
            .copied()
            .filter(|&id| self.s.fetch_class(FetchId(id)) == Some(FetchClass::Speculative))
            .collect();
        let id = if !speculative.is_empty() && self.chance(2) {
            speculative[self.rng.range(0, speculative.len())]
        } else {
            candidates[self.rng.range(0, candidates.len())]
        };
        self.validator_change(id);
    }

    fn validator_change(&mut self, id: u64) {
        let f = self.inflight[&id];
        let asset = self.ids[&f.source];
        let detached = self.s.active().is_none();
        self.hit(match self.s.fetch_class(FetchId(id)) {
            Some(_) if detached => "validator_change_detached",
            Some(FetchClass::Speculative) => "validator_change_speculative",
            Some(FetchClass::Foreground) => "validator_change_foreground",
            None => "validator_change_untracked",
        });
        self.rev[asset] += 1;
        let meta = self.meta(asset, f.offset, f.end, self.etag(asset));
        let ev = self.command(
            Cmd::ResponseHeaders {
                fetch: FetchId(id),
                meta,
            },
            false,
        );
        if rejected(&ev) {
            self.inflight.remove(&id);
        } else {
            self.inflight.get_mut(&id).unwrap().headers = true;
        }
        let new = self.resolve(asset);
        self.current[asset] = new;
    }

    // ---- submissions -----------------------------------------------------------------

    fn camera(&mut self) -> ([f64; 4], u32, u32) {
        let w = [24., 48., 96., 160., 256., 400.][self.rng.range(0, 6)];
        let h = w * [0.5, 1.0, 1.5][self.rng.range(0, 3)];
        let x0 = self.rng.range(0, 320) as f64 - 48.;
        let y0 = self.rng.range(0, 320) as f64 - 48.;
        let px = [16, 32, 64, 96][self.rng.range(0, 4)];
        let py = ((f64::from(px) * h / w).round() as u32).max(4);
        ([x0, y0, x0 + w, y0 + h], px, py)
    }

    fn scalar_binding(&mut self) -> (u32, u32) {
        let asset = self.rng.range(0, assets().len());
        let band = if assets()[asset].kind == Kind::Rgba {
            self.rng.range(0, 4) as u32
        } else {
            0
        };
        (self.current[asset], band)
    }

    fn scene_irs(&mut self, n: usize) -> Vec<Vec<u8>> {
        if self.chance(2) {
            return vec![];
        }
        (0..n)
            .map(|_| {
                if self.chance(2) {
                    band_ir(0)
                } else {
                    SCALED_IR.to_vec()
                }
            })
            .collect()
    }

    fn random_submit(&mut self, ghost: Option<u32>) -> (Submit, SubmitOptions) {
        let (bounds, width, height) = self.camera();
        let mut options = SubmitOptions::default();
        if self.chance(3) {
            options.native_histogram = Some((0.0, 4000.0, 16));
        }
        let binding = |h: &mut Self| match ghost {
            Some(g) => (g, 0),
            None => h.scalar_binding(),
        };
        let n_scenes = self.rng.range(1, 4);
        let scenes: Vec<(u32, u32)> = (0..n_scenes).map(|_| binding(self)).collect();
        let ir = if self.chance(3) {
            SCALED_IR.to_vec()
        } else {
            band_ir(0)
        };
        let submit = match self.rng.range(0, 10) {
            0..=2 => Submit::NativeCamera {
                bindings: vec![binding(self)],
                bounds,
                width,
                height,
                ir,
            },
            3 | 4 => {
                options.scene_values = self.scene_irs(n_scenes);
                Submit::NativeMosaic {
                    bindings: scenes,
                    counts: None,
                    n_scenes: n_scenes as u32,
                    envelopes: None,
                    bounds,
                    width,
                    height,
                    ir,
                }
            }
            5 | 6 => {
                let op = self.rng.range(0, 8) as u32;
                options.scene_values = self.scene_irs(n_scenes);
                if op == 5 {
                    options.scene_keys = self.scene_irs(n_scenes);
                }
                Submit::Composite {
                    bindings: scenes,
                    counts: None,
                    n_scenes: n_scenes as u32,
                    envelopes: None,
                    bounds,
                    width,
                    height,
                    ir,
                    op,
                    q: self.rng.range(0, 101) as f32 / 100.0,
                    key_ir: (op == 5).then(|| band_ir(0)),
                    maximize: self.chance(2),
                    grid: self.rng.range(0, 2) as u32,
                }
            }
            7 => {
                options.scene_values = self.scene_irs(n_scenes);
                Submit::PointSeries {
                    bindings: scenes,
                    counts: None,
                    n_scenes: n_scenes as u32,
                    x: self.rng.range(0, 300) as f64 - 20.5,
                    y: self.rng.range(0, 300) as f64 - 20.5,
                    level: [u32::MAX, 0xffff_fffe, 0, 1][self.rng.range(0, 4)],
                    ir,
                }
            }
            8 => {
                let (source, _) = binding(self);
                let x = self.rng.range(0, 200) as u32;
                let y = self.rng.range(0, 200) as u32;
                Submit::SingleBand {
                    source,
                    ifd: 0,
                    band: 0,
                    window: [
                        x,
                        y,
                        self.rng.range(8, 57) as u32,
                        self.rng.range(8, 57) as u32,
                    ],
                    vmin: 0.0,
                    vmax: 4000.0,
                    ramp: 2,
                }
            }
            _ => Submit::Probe {
                sources: scenes.iter().map(|b| b.0).collect(),
            },
        };
        (submit, options)
    }

    fn invalid_submit(&mut self) -> (Submit, SubmitOptions) {
        let (bounds, width, height) = self.camera();
        let id = self.current[0];
        let composite = |op, q, n: u32| Submit::Composite {
            bindings: vec![(id, 0); n as usize],
            counts: None,
            n_scenes: n,
            envelopes: None,
            bounds,
            width,
            height,
            ir: band_ir(0),
            op,
            q,
            key_ir: None,
            maximize: false,
            grid: 0,
        };
        match self.rng.range(0, 5) {
            0 => (composite(7, 1.5, 1), SubmitOptions::default()),
            1 => (composite(5, 0.0, 1), SubmitOptions::default()),
            // A calibration list that does not match the scene count.
            2 => (
                composite(1, 0.0, 2),
                SubmitOptions {
                    scene_values: vec![SCALED_IR.to_vec()],
                    ..Default::default()
                },
            ),
            3 => (
                Submit::NativeMosaic {
                    bindings: vec![],
                    counts: None,
                    n_scenes: 0,
                    envelopes: None,
                    bounds,
                    width,
                    height,
                    ir: band_ir(0),
                },
                SubmitOptions::default(),
            ),
            _ => (
                Submit::PointSeries {
                    bindings: vec![(id, 0)],
                    counts: None,
                    n_scenes: 1,
                    x: f64::NAN,
                    y: 0.0,
                    level: u32::MAX,
                    ir: band_ir(0),
                },
                SubmitOptions::default(),
            ),
        }
    }

    /// Submit and check the Superseded-by / Submitted bookkeeping.
    fn submit(&mut self, submit: Submit, options: SubmitOptions) -> Option<QueryId> {
        let before = self.s.active();
        let ev = self.command(Cmd::SubmitWith(submit, options), false);
        if rejected(&ev) {
            self.hit("submit_rejected");
            return None;
        }
        let Some(&Event::Submitted { query, .. }) =
            ev.iter().find(|e| matches!(e, Event::Submitted { .. }))
        else {
            self.fail(format!("accepted submit without Submitted: {ev:?}"));
        };
        self.hit("submitted");
        if let Some(old) = before {
            ensure!(
                self,
                ev.iter()
                    .any(|e| matches!(e, Event::Terminal(t) if t.query == old
                    && t.outcome == Outcome::Superseded { by: Some(query) })),
                "submit {query:?} did not supersede running {old:?}: {ev:?}"
            );
        }
        ensure!(
            self,
            self.s.active() == Some(query),
            "new submit is not active"
        );
        Some(query)
    }

    fn op_submit(&mut self) {
        let (s, o) = self.random_submit(None);
        self.submit(s, o);
    }

    fn op_invalid_submit(&mut self) {
        let before = self.s.active();
        let points = self.readouts();
        let (s, o) = self.invalid_submit();
        let ev = self.command(Cmd::SubmitWith(s, o), false);
        ensure!(self, rejected(&ev), "invalid submit was accepted: {ev:?}");
        ensure!(
            self,
            self.s.active() == before,
            "rejected submit disturbed the active run"
        );
        if let Some(q) = before {
            ensure!(
                self,
                self.s.outcome(q).is_none(),
                "rejected submit ended {q:?}"
            );
        }
        let after = self.readouts();
        ensure!(
            self,
            points == after,
            "rejected submit changed inspect readout:\n before {points:?}\n after  {after:?}"
        );
        self.hit("invalid_submit_checked");
    }

    // ---- lifecycle / control ops -----------------------------------------------------

    fn op_cancel(&mut self) {
        let before = self.s.active();
        let lossy = self.chance(4);
        let ev = self.command(Cmd::CancelActive, lossy);
        if let Some(q) = before
            && !ev.is_empty()
        {
            ensure!(
                self,
                ev.iter().any(|e| matches!(e, Event::Terminal(t) if t.query == q && t.outcome == Outcome::Cancelled)),
                "CancelActive did not cancel {q:?}: {ev:?}"
            );
        }
        ensure!(
            self,
            self.s.active().is_none(),
            "active run survived CancelActive"
        );
    }

    fn op_supersede(&mut self) {
        let before = self.s.active();
        let lossy = self.chance(4);
        let ev = self.command(Cmd::SupersedeActive, lossy);
        if let Some(q) = before
            && !ev.is_empty()
        {
            ensure!(
                self,
                ev.iter()
                    .any(|e| matches!(e, Event::Terminal(t) if t.query == q
                    && t.outcome == Outcome::Superseded { by: None })),
                "SupersedeActive did not supersede {q:?}: {ev:?}"
            );
        }
        ensure!(
            self,
            self.s.active().is_none(),
            "active run survived SupersedeActive"
        );
    }

    fn op_cancel_stale(&mut self) {
        let done: Vec<QueryId> = self
            .runs
            .iter()
            .filter(|(q, _)| Some(**q) != self.s.active())
            .map(|(q, _)| *q)
            .collect();
        if done.is_empty() {
            return;
        }
        let q = done[self.rng.range(0, done.len())];
        let before = self.s.active();
        // Its terminal may still be owed (requeued after an undersized reply): the session
        // redelivers it with this command, but the Cancel itself must not end anything.
        let finished_before = self.s.run(q).is_none_or(|r| !r.is_running());
        let ev = self.command(Cmd::Cancel(q), false);
        ensure!(
            self,
            finished_before
                || !ev
                    .iter()
                    .any(|e| matches!(e, Event::Terminal(t) if t.query == q)),
            "Cancel of non-running {q:?} produced a terminal: {ev:?}"
        );
        ensure!(
            self,
            ev.iter().all(|e| match e {
                Event::Terminal(t) =>
                    self.s.run(t.query).is_none_or(|r| !r.is_running()) && Some(t.query) != before,
                _ => true,
            }),
            "Cancel of non-running {q:?} ended another run: {ev:?}"
        );
        ensure!(
            self,
            self.s.active() == before,
            "stale Cancel changed the active run"
        );
    }

    fn op_budget(&mut self) {
        let rows = [8, 16, 32][self.rng.range(0, 3)];
        let arena = [
            1 << 10,
            256 << 10,
            1 << 20,
            3 << 20,
            8 << 20,
            16 << 20,
            32 << 20,
        ][self.rng.range(0, 7)];
        let before = (self.s.active(), self.s.planner_budget());
        let ev = self.command(
            Cmd::SetBudget {
                arena_bytes: arena,
                streaming_band_rows: rows,
            },
            false,
        );
        if rejected(&ev) {
            self.hit("budget_infeasible");
            ensure!(
                self,
                (self.s.active(), self.s.planner_budget()) == before,
                "a rejected budget changed the planner budget or active run"
            );
        } else {
            self.hit("budget_feasible");
            if arena < self.arena_bytes {
                self.over_budget_ok = true;
            }
            self.arena_bytes = arena;
        }
    }

    fn op_reactivate_decoder(&mut self) {
        if self.variant.decode_pool && self.s.active().is_none() {
            let ok = self.s.activate_decoder(0, POOL_WORKER_BYTES, 4096, 1, 8);
            self.note(format!("activate_decoder -> {ok}"));
            self.hit(if ok {
                "decoder_activated"
            } else {
                "decoder_activate_refused"
            });
        }
    }

    fn op_manifest_failed(&mut self, live: bool) {
        let (owner, seq) = if live {
            match self.view {
                Some(v) => (Some(v.0), v.1),
                None => return,
            }
        } else if let Some(&old) = self.old_seqs.last()
            && self.view.is_some_and(|(_, s)| s != old)
        {
            (None, old)
        } else {
            (None, 0xdead_0000 + self.rng.range(0, 16) as u32)
        };
        let running = owner.filter(|&q| self.s.active() == Some(q));
        let ev = self.command(Cmd::ManifestFailed { seq }, false);
        let Some(ack) = ev.iter().find_map(|e| match e {
            Event::Reply(Reply::ManifestAck(b)) => Some(*b),
            _ => None,
        }) else {
            self.fail(format!("ManifestFailed answered {ev:?}"));
        };
        if !live {
            ensure!(self, !ack, "stale manifest seq {seq} was acknowledged");
            self.hit("manifest_failed_stale");
        } else {
            self.hit(if ack {
                "manifest_failed_ack"
            } else {
                "manifest_failed_nack"
            });
        }
        if ack {
            self.view = None;
            if let Some(q) = running
                && self.runs[&q].terminal != Some(Outcome::Cancelled)
            {
                let mut after = Vec::new();
                if std::env::var("RG_FSM_DEBUG").is_ok() {
                    for _ in 0..40 {
                        let r = self.s.poll(WorkBudget::UNLIMITED);
                        after.push(format!("{:?}/{}", r.tag, r.query == q.0));
                        if let Payload::Fetch {
                            id,
                            offset,
                            len,
                            source,
                            ..
                        } = r.payload
                        {
                            let a = self.ids[&source];
                            let f = &assets()[a].file;
                            let end = (offset + len).min(f.len() as u64);
                            self.s.command(Cmd::ResponseHeaders {
                                fetch: FetchId(id),
                                meta: self.meta(a, offset, end, self.etag(a)),
                            });
                            self.s.command(Cmd::IngestBytes {
                                fetch: FetchId(id),
                                bytes: f[offset as usize..end as usize].to_vec(),
                            });
                            self.s.command(Cmd::FetchEnd {
                                fetch: FetchId(id),
                                ok: true,
                            });
                        }
                    }
                }
                self.fail(format!(
                    "ManifestAck(true) for seq {seq} left {q:?} running ({ev:?}); run={:?}; then: {after:?}",
                    self.s.run(q).map(|r| &r.state)
                ));
            }
        } else if let Some(q) = running {
            ensure!(
                self,
                self.s.active() == Some(q),
                "ManifestAck(false) still ended {q:?}"
            );
        }
    }

    /// A coherent drag / wheel / programmatic camera burst, then a forecast tick.
    fn op_motion(&mut self) {
        let (mut bounds, width, height) = self.camera();
        let w = bounds[2] - bounds[0];
        let (dx, dy) = (
            (self.rng.range(0, 41) as f64 - 20.0) / 100.0 * w,
            (self.rng.range(0, 41) as f64 - 20.0) / 100.0 * w,
        );
        let mode = self.rng.range(0, 4);
        for _ in 0..self.rng.range(2, 6) {
            self.now += 16.0;
            bounds = [
                bounds[0] + dx,
                bounds[1] + dy,
                bounds[2] + dx,
                bounds[3] + dy,
            ];
            let motion = match mode {
                0 | 1 => Motion::Drag,
                2 => Motion::WheelContinuous,
                _ => Motion::Program {
                    target: [
                        bounds[0] + 4.0 * dx,
                        bounds[1] + 4.0 * dy,
                        bounds[2] + 4.0 * dx,
                        bounds[3] + 4.0 * dy,
                    ],
                    eta_ms: 200.0,
                },
            };
            self.command(
                Cmd::CameraSample(Sample {
                    t_ms: self.now,
                    bounds,
                    width: width * 4,
                    height: height * 4,
                    motion,
                }),
                true,
            );
        }
        self.command(Cmd::ForecastTick(self.now), true);
        self.hit("forecast_tick");
    }

    fn op_inspect(&mut self) {
        let x = self.rng.range(0, 300) as f64 - 20.5;
        let y = self.rng.range(0, 300) as f64 - 20.5;
        if self.chance(2) {
            let ev = self.command(Cmd::Inspect { x, y }, false);
            ensure!(
                self,
                matches!(ev.last(), Some(Event::Inspected(_))),
                "Inspect answered {ev:?}"
            );
        } else {
            let level = [u32::MAX, 0xffff_fffe, 0][self.rng.range(0, 3)];
            let ev = self.command(Cmd::InspectSeries { x, y, level }, false);
            ensure!(
                self,
                matches!(ev.last(), Some(Event::InspectedSeries(_))),
                "InspectSeries answered {ev:?}"
            );
        }
        self.hit("inspect");
    }

    fn release_some(&mut self, all: bool) {
        let tokens: Vec<u64> = self.frags.iter().copied().collect();
        for t in tokens {
            if all || self.chance(2) {
                self.frags.remove(&t);
                if self.chance(2) {
                    self.s.release_frag(FragToken(t));
                } else {
                    self.command(Cmd::ReleaseFrag(FragToken(t)), false);
                }
                self.hit("frag_released");
            }
        }
    }

    /// A command interleaved between `peek_len` and the retried `rg_poll`.
    fn interleave(&mut self) {
        self.hit("interleave_after_peek");
        match self.rng.range(0, 6) {
            0 => self.op_cancel(),
            1 => self.op_supersede(),
            2 => self.op_submit(),
            3 => self.release_some(false),
            4 => self.op_deliver(),
            _ => {
                self.now += 1.0;
                self.command(Cmd::SetClockMs(self.now), true);
            }
        }
    }

    // ---- invariants ------------------------------------------------------------------

    fn check(&mut self) {
        // 1. Arena accounting.
        let used = self.s.arena_used();
        let peak = self.s.arena_peak();
        ensure!(self, used <= peak, "arena used {used} > peak {peak}");
        ensure!(
            self,
            peak >= self.last_peak,
            "arena peak decreased {} -> {peak}",
            self.last_peak
        );
        self.last_peak = peak;
        ensure!(
            self,
            self.over_budget_ok || used <= self.arena_bytes,
            "arena used {used} exceeds the {} byte budget",
            self.arena_bytes
        );
        for &t in &self.frags {
            ensure!(
                self,
                self.s.fragment(FragToken(t)).is_some(),
                "unreleased fragment {t} vanished"
            );
        }
        // 2. Run table: at most one running run, and it is the active one.
        let running: Vec<QueryId> = self
            .runs
            .keys()
            .copied()
            .filter(|&q| self.s.run(q).is_some_and(|r| r.is_running()))
            .collect();
        ensure!(
            self,
            running.len() <= 1 && running.first().copied() == self.s.active(),
            "running runs {running:?} vs active {:?}",
            self.s.active()
        );
        if let Some(q) = self.s.active() {
            ensure!(
                self,
                self.runs.get(&q).is_some_and(|t| t.terminal.is_none()),
                "active {q:?} already delivered a terminal"
            );
        }
        // 3. Prefetch governor bound.
        if self.variant.prefetch || self.step.is_multiple_of(8) {
            let pending = self.prefetch_pending();
            ensure!(
                self,
                pending.is_finite() && pending <= MAX_PENDING,
                "prefetch pending_bytes {pending} exceeds MAX_PENDING"
            );
        }
    }

    fn prefetch_pending(&mut self) -> f64 {
        let ev = self.command(Cmd::PrefetchStats, false);
        let Some(Event::Reply(Reply::PrefetchStats(words))) = ev.last() else {
            self.fail(format!("PrefetchStats answered {ev:?}"));
        };
        if words[1] > 0.0 {
            self.hit("prefetch_issued_nonzero");
        }
        words[6]
    }

    fn readouts(&mut self) -> Readout {
        let mut out = Vec::new();
        for (x, y) in [
            (3.5, 3.5),
            (40.5, 200.5),
            (128.5, 128.5),
            (200.5, 17.5),
            (250.5, 250.5),
            (90.5, 60.5),
        ] {
            let ev = self.s.command(Cmd::Inspect { x, y });
            match ev.as_slice() {
                [.., Event::Inspected(hit)] => {
                    // Requeue any pending terminals the raw command drained.
                    self.observe_raw(&ev);
                    out.push(
                        hit.as_ref()
                            .map(|i| (i.values.map(f64::to_bits), i.scene, i.rgb)),
                    );
                }
                _ => self.fail(format!("Inspect answered {ev:?}")),
            }
        }
        for (x, y) in [(64.5, 64.5), (180.5, 90.5)] {
            let ev = self.s.command(Cmd::InspectSeries {
                x,
                y,
                level: u32::MAX,
            });
            self.observe_raw(&ev);
            if let Some(Event::InspectedSeries(v)) = ev.last() {
                for (i, s) in v.iter().enumerate() {
                    let a = s.to_array().map(f64::to_bits);
                    let mut w = [0u64; 10];
                    w[..8].copy_from_slice(&a);
                    out.push(Some((w, i as u32, false)));
                }
                out.push(None);
            }
        }
        out
    }

    fn observe_raw(&mut self, ev: &[Event]) {
        for e in ev {
            if let Event::Terminal(t) = e {
                self.terminal(t.query, t.outcome.clone(), "inspect-flush");
            }
        }
        if !self.requeued.is_empty() {
            self.requeued.retain(|q| self.runs[q].terminal.is_none());
        }
    }

    /// Run everything to completion; asserts invariant 5.
    fn drain(&mut self) {
        let was = self.draining;
        self.draining = true;
        let mut idle = 0;
        let mut credit_stall = 0;
        let mut done = false;
        for _ in 0..DRAIN_LIMIT {
            let rec = self.poll(WorkBudget::UNLIMITED);
            self.release_some(true);
            if !matches!(rec.tag, PollTag::Idle | PollTag::Yield) {
                idle = 0;
                continue;
            }
            if let Some(id) = self.pick_inflight(true) {
                self.deliver(id, 1 << 20);
                idle = 0;
                continue;
            }
            if let Some(id) = self.pick_inflight(false) {
                // Only parked reads remain: ask again.
                let ev = self.command(
                    Cmd::ReadCredit {
                        fetch: FetchId(id),
                        limit: 65536,
                    },
                    false,
                );
                if let Some(Event::Reply(Reply::ReadCredit(n))) = ev.last()
                    && *n > 0
                {
                    self.inflight.get_mut(&id).unwrap().parked = false;
                    self.deliver(id, *n as usize);
                    credit_stall = 0;
                    continue;
                }
                credit_stall += 1;
                ensure!(
                    self,
                    credit_stall < 64,
                    "read-credit deadlock: fetch {id} parked with zero credit while the engine idles"
                );
                continue;
            }
            if rec.tag == PollTag::Idle {
                idle += 1;
                if idle >= 3 {
                    done = true;
                    break;
                }
            }
        }
        ensure!(
            self,
            done,
            "hang: session did not reach Idle within {DRAIN_LIMIT} polls (active {:?}, inflight {})",
            self.s.active(),
            self.inflight.len()
        );
        // Flush terminals held back by a rejected command.
        self.now += 1.0;
        self.command(Cmd::SetClockMs(self.now), false);
        ensure!(
            self,
            self.requeued.is_empty(),
            "requeued terminals never redelivered"
        );
        ensure!(
            self,
            self.s.active().is_none(),
            "idle with an active run {:?}",
            self.s.active()
        );
        let stuck: Vec<String> = self
            .runs
            .iter()
            .filter(|(_, t)| t.terminal.is_none())
            .map(|(q, t)| {
                format!(
                    "{q:?}#{} state={:?}",
                    t.ordinal,
                    self.s.run(*q).map(|r| &r.state)
                )
            })
            .collect();
        ensure!(
            self,
            stuck.is_empty(),
            "queries never reached a terminal: {stuck:?}"
        );
        self.over_budget_ok = false;
        self.draining = was;
        self.hit("drain");
    }

    /// Invariant 4: a replacement that never publishes leaves every readout untouched.
    fn op_unpublished_replacement(&mut self) {
        self.drain();
        let before = self.readouts();
        let mode = self.rng.range(0, 4);
        let mut compare = true;
        match mode {
            0 | 1 => {
                let (s, o) = self.random_submit(None);
                if self.submit(s, o).is_some() {
                    if mode == 0 {
                        self.op_cancel();
                    } else {
                        self.op_supersede();
                    }
                }
            }
            2 => {
                let (s, o) = self.invalid_submit();
                let ev = self.command(Cmd::SubmitWith(s, o), false);
                ensure!(self, rejected(&ev), "invalid submit accepted: {ev:?}");
            }
            _ => {
                self.ghosts += 1;
                let ev = self.command(
                    Cmd::ResolveSource {
                        url: format!("https://fuzz/ghost-{}.tif", self.ghosts),
                        revision: String::new(),
                    },
                    false,
                );
                let Some(Event::Reply(Reply::Source(g))) = ev.last() else {
                    self.fail(format!("ResolveSource answered {ev:?}"));
                };
                let g = g.0;
                let (s, o) = self.random_submit(Some(g));
                if let Some(q) = self.submit(s, o) {
                    self.drain();
                    match &self.runs[&q].terminal {
                        Some(Outcome::Done) => {
                            // A probe-free view over a missing object may finish empty.
                            self.hit("ghost_done");
                            compare = !matches!(self.s.outcome(q), Some(Outcome::Done));
                        }
                        _ => self.hit("ghost_failed"),
                    }
                }
            }
        }
        self.drain();
        let after = self.readouts();
        if compare {
            let diff: Vec<usize> = (0..before.len().max(after.len()))
                .filter(|&i| before.get(i) != after.get(i))
                .collect();
            ensure!(
                self,
                diff.is_empty(),
                "unpublished replacement (mode {mode}) changed inspect/series readout at {diff:?}:\n before {before:?}\n after  {after:?}"
            );
            if before.iter().any(Option::is_some) {
                self.hit("readout_stable_nonempty");
            }
            self.hit("readout_stable");
        }
    }

    fn op_clear_residency(&mut self) {
        self.command(Cmd::ClearNativeResidency, false);
        self.hit("clear_residency");
    }

    fn op_toggle_prefetch(&mut self) {
        let enabled = self.chance(2);
        self.command(
            Cmd::SetPrefetch(PrefetchPolicy {
                enabled,
                ..Default::default()
            }),
            false,
        );
    }

    fn step_once(&mut self) {
        self.step += 1;
        self.now += self.rng.range(0, 20) as f64;
        let roll = self.rng.range(0, 100);
        match roll {
            0..=29 => {
                let budget = if self.chance(3) {
                    WorkBudget(self.rng.range(1, 256) as u64)
                } else {
                    WorkBudget::UNLIMITED
                };
                self.poll(budget);
            }
            30..=49 => self.op_deliver(),
            50..=56 => self.op_submit(),
            57..=59 => self.op_cancel(),
            60..=62 => self.op_supersede(),
            63 => self.op_cancel_stale(),
            64..=65 => self.op_fail_fetch(),
            66..=68 => self.op_validator_change(),
            69..=71 => self.op_budget(),
            72..=73 => self.op_manifest_failed(true),
            74 => self.op_manifest_failed(false),
            75..=77 => self.op_motion(),
            78..=80 => self.op_inspect(),
            81..=85 => self.release_some(false),
            86..=88 => self.op_read_credit(),
            89 => self.op_invalid_submit(),
            90..=91 => self.op_unpublished_replacement(),
            92 => self.op_clear_residency(),
            93 => {
                if self.variant.prefetch {
                    self.op_toggle_prefetch()
                } else {
                    self.op_reactivate_decoder()
                }
            }
            94..=95 => {
                // Detach the running view, then let its surviving GETs see a new object.
                self.op_supersede();
                self.op_validator_change();
            }
            _ => {
                self.now += 1.0;
                self.command(Cmd::SetClockMs(self.now), true);
            }
        }
        self.check();
    }

    /// End of a seed: drain, then the leak checks of invariants 1 and 3.
    fn finish(&mut self) {
        if self.variant.prefetch {
            self.command(
                Cmd::SetPrefetch(PrefetchPolicy {
                    enabled: false,
                    ..Default::default()
                }),
                false,
            );
        }
        self.drain();
        self.release_some(true);
        self.now += 120_000.0;
        self.command(Cmd::SetClockMs(self.now), false);
        self.command(Cmd::ForecastTick(self.now), false);
        let pending = self.prefetch_pending();
        ensure!(
            self,
            pending == 0.0,
            "prefetch pending_bytes leaked: {pending} after disable + drain + expiry"
        );
        // Shrink the planner to zero bytes: only live reservations could block it, and with
        // nothing running every byte must be reclaimable.
        let capacity = self.arena_bytes.saturating_sub(self.s.planner_budget());
        let used = self.s.arena_used();
        let ev = self.command(
            Cmd::SetBudget {
                arena_bytes: capacity,
                streaming_band_rows: 16,
            },
            false,
        );
        ensure!(
            self,
            !rejected(&ev),
            "arena leak: {used} bytes are not reclaimable at quiescence ({ev:?})"
        );
        let left = self.s.arena_used();
        ensure!(
            self,
            left == 0,
            "arena leak: {left} bytes remain after a zero-byte planner budget"
        );
        self.hit("leak_check");
    }
}

fn submit_label(s: &Submit) -> String {
    let mut d = format!("{s:?}");
    d.truncate(140);
    d
}

/// Run one seed; returns its trace digest and coverage.
fn run_seed(seed: u64, variant: Variant, steps: usize) -> (u64, BTreeMap<&'static str, u64>) {
    let mut h = Host::new(seed, variant);
    for _ in 0..steps {
        h.step_once();
    }
    h.finish();
    (h.digest, h.cov)
}

fn run_variant(variant: Variant, seeds: u64, steps: usize) {
    let only_variant = std::env::var("RG_FSM_VARIANT").ok();
    if only_variant.as_deref().is_some_and(|v| v != variant.name) {
        return;
    }
    let seeds: Vec<u64> = match std::env::var("RG_FSM_SEED") {
        Ok(s) => vec![s.parse().expect("RG_FSM_SEED")],
        Err(_) => {
            let n =
                std::env::var("RG_FSM_SEEDS").map_or(seeds, |n| n.parse().expect("RG_FSM_SEEDS"));
            (1..=n).collect()
        }
    };
    let steps = std::env::var("RG_FSM_STEPS").map_or(steps, |n| n.parse().expect("RG_FSM_STEPS"));
    let start = std::time::Instant::now();
    let mut cov: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut failures = Vec::new();
    for &seed in &seeds {
        match catch_unwind(AssertUnwindSafe(|| run_seed(seed, variant, steps))) {
            Ok((_, c)) => {
                for (k, v) in c {
                    *cov.entry(k).or_default() += v;
                }
            }
            Err(e) => {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                failures.push((seed, msg));
            }
        }
    }
    eprintln!(
        "fsm_fuzz[{}]: {} seeds x {steps} steps in {:?}; coverage {cov:?}",
        variant.name,
        seeds.len(),
        start.elapsed()
    );
    if let Some((seed, msg)) = failures.first() {
        panic!(
            "{} of {} seeds failed (seeds {:?}); minimal failing seed {seed}:\n{msg}",
            failures.len(),
            seeds.len(),
            failures.iter().map(|f| f.0).collect::<Vec<_>>()
        );
    }
}

#[test]
fn fsm_fuzz_basic_session_engine_invariants() {
    run_variant(BASIC, 64, 120);
}

#[test]
fn fsm_fuzz_prefetch_paged_session_invariants() {
    run_variant(PREFETCH, 64, 120);
}

#[test]
fn fsm_fuzz_decode_pool_budget_invariants() {
    run_variant(POOL, 64, 120);
}

#[test]
fn fsm_fuzz_is_deterministic_per_seed() {
    for (seed, variant) in [(7, BASIC), (11, PREFETCH), (5, POOL)] {
        let (a, _) = run_seed(seed, variant, 80);
        let (b, _) = run_seed(seed, variant, 80);
        assert_eq!(
            a, b,
            "seed {seed} ({}) replayed a different trace",
            variant.name
        );
    }
}

/// Minimal reproduction of the first fuzz finding (variant `prefetch`, seed 4): a native
/// view with viewport analytics publishes its manifest from staged planning, before the
/// query reaches `Running`. `ManifestFailed(seq)` then acknowledges the rollback (`true`)
/// but `cancel_residency_run` skips the still-planning query, so no `Cancelled` terminal
/// is produced and the run keeps streaming against a re-planned manifest. The documented
/// contract (`Cmd::ManifestFailed`, `Engine::manifest_failed`) is that the query planned
/// around a rolled-back manifest is cancelled.
#[test]
fn fsm_fuzz_manifest_failed_during_staged_planning_cancels_query() {
    for (mosaic, histogram) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut s = Session::new(SessionConfig::default());
        let id = rg_core::SourceId(1);
        s.command(Cmd::RegisterSource {
            source: id,
            index: Box::new(assets()[1].index.clone()),
        });
        let bounds = [216.0, 117.0, 264.0, 165.0];
        let submit = if mosaic {
            Submit::NativeMosaic {
                bindings: vec![(1, 0)],
                counts: None,
                n_scenes: 1,
                envelopes: None,
                bounds,
                width: 32,
                height: 32,
                ir: band_ir(0),
            }
        } else {
            Submit::NativeCamera {
                bindings: vec![(1, 0)],
                bounds,
                width: 32,
                height: 32,
                ir: band_ir(0),
            }
        };
        let options = SubmitOptions {
            native_histogram: histogram.then_some((0.0, 4000.0, 16)),
            ..Default::default()
        };
        let ev = s.command(Cmd::SubmitWith(submit, options));
        let [Event::Submitted { query, .. }] = ev.as_slice() else {
            panic!("{ev:?}")
        };
        let query = *query;
        let rec = s.poll(WorkBudget::UNLIMITED);
        assert_eq!(rec.tag, PollTag::NativeView, "{rec:?}");
        let seq = rg_exec::manifest_v4::decode(s.view(query)).unwrap().seq;
        let ev = s.command(Cmd::ManifestFailed { seq });
        assert_eq!(
            ev,
            [
                Event::Reply(Reply::ManifestAck(true)),
                Event::Terminal(rg_session::Terminal {
                    query,
                    kind: RunKind::Render,
                    outcome: Outcome::Cancelled,
                }),
            ],
            "mosaic={mosaic} histogram={histogram}: an acknowledged manifest rollback must cancel its query"
        );
        assert_eq!(s.active(), None);
    }
}
