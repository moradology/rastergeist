//! Paired real-engine simulations. The indexed, tiled EPSG:3857 swath has two
//! physical overviews, deterministic non-constant pixels, and ordinary TIFF
//! decoder payloads. Pair members share the file, script and packet boundaries.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock},
};

use cogzilla_tiff::{CogIndex, geotiff::*, parse_cog};
use rg_core::{BlockKey, SourceId, TileCoord};
use rg_exec::{Action, Config, Engine, FetchClass, PrefetchPolicy, PrefetchStats, QueryStats};
use rg_expr::{Expr, Program};
use rg_plan::InputBinding;
use rg_session::kinematics::{CameraKinematics, Motion, Sample};

use crate::{
    Rng,
    timed::{Profile, Request, TimedNet},
    trajectory::{self, EventKind, Trajectory},
};

const SOURCE: SourceId = SourceId(1);
const TILE: u32 = 64;

struct Fixture {
    index: CogIndex,
    file: Arc<[u8]>,
    blocks: BTreeMap<u64, (u32, BlockKey)>,
}

impl Fixture {
    fn new(height: u32) -> Self {
        let width = if height > 128 { 4096 } else { 8192 };
        let mut file = Vec::new();
        let mut index = None;
        let mut levels = vec![];
        let mut blocks = BTreeMap::new();
        for ifd in 0..3 {
            let w = width >> ifd;
            let h = height >> ifd;
            let spec = GeoTiffSpec {
                width: w,
                height: h,
                sample: GeoTiffSample::U16,
                bands: 1,
                layout: GeoTiffLayout::Chunky,
                photometric: GeoTiffPhotometric::MinIsBlack,
                extra_samples: &[],
                sample_format_tag: true,
                nodata: None,
                bbox: [0., 0., f64::from(width), f64::from(height)],
                epsg: 3857,
            };
            let mut rng = Rng::new(101 + ifd as u64);
            let tiff = write_geotiff_with_options(
                &spec,
                GeoTiffWriteOptions {
                    tile_size: Some(TILE),
                    compression: cogzilla_tiff::Compression::Deflate,
                    ..Default::default()
                },
                |buf| {
                    for _ in 0..w * h {
                        buf.extend_from_slice(&(rng.next_u64() as u16).to_le_bytes());
                    }
                },
            );
            let cog = parse_cog(&tiff).unwrap();
            let mut level = cog.ifds[0].clone();
            // Preserve the first level's TIFF header for range/validator controls.
            let base = file.len() as u64;
            file.extend_from_slice(&tiff);
            for (i, off) in level.tile_offsets.iter_mut().enumerate() {
                *off += base;
                blocks.insert(
                    *off,
                    (
                        level.tile_byte_counts[i],
                        BlockKey {
                            source: SOURCE,
                            ifd: ifd as u16,
                            block_idx: i as u32,
                        },
                    ),
                );
            }
            levels.push(level);
            index.get_or_insert(cog);
        }
        let mut index = index.unwrap();
        index.ifds = levels.into();
        Self {
            index,
            file: file.into(),
            blocks,
        }
    }
}

fn fixture() -> &'static Fixture {
    static FILE: OnceLock<Fixture> = OnceLock::new();
    FILE.get_or_init(|| Fixture::new(128))
}

#[derive(Default)]
struct Frames {
    completed: BTreeMap<usize, QueryStats>,
    pixels: BTreeMap<TileCoord, Vec<u8>>,
    in_progress: BTreeMap<TileCoord, Vec<u8>>,
    visible: Vec<TileCoord>,
    have: BTreeSet<TileCoord>,
    demanded: BTreeMap<usize, BTreeSet<TileCoord>>,
    view: usize,
}

impl Frames {
    fn record(&mut self, e: &mut Engine, a: Action) {
        match a {
            Action::NativeStrip {
                ifd,
                tx,
                ty,
                row_start,
                row_count,
                tile_h,
                tile_w,
                data,
                token,
                ..
            } => {
                let key = TileCoord { ifd, tx, ty };
                self.demanded.entry(self.view).or_default().insert(key);
                let rows = self.in_progress.entry(key).or_default();
                assert_eq!(rows.len(), (row_start * tile_w * 4) as usize);
                rows.extend_from_slice(&data);
                if row_start + row_count == tile_h {
                    self.pixels
                        .insert(key, self.in_progress.remove(&key).unwrap());
                }
                e.release(token);
            }
            Action::PlannedGeometry(groups) => {
                self.visible = groups.iter().map(|(_, m)| m.tile.coord()).collect();
                self.demanded.entry(self.view).or_default().extend(
                    self.visible
                        .iter()
                        .copied()
                        .filter(|c| !self.have.contains(c)),
                );
            }
            Action::Done { stats, .. } => {
                self.completed.insert(self.view, stats);
            }
            Action::Failed { err, .. } => panic!("view {} failed: {err}", self.view),
            a => panic!("unexpected camera output {a:?}"),
        }
    }
    fn begin(&mut self, view: usize) {
        self.view = view;
        self.in_progress.clear();
    }
}

struct Trial {
    net: TimedNet,
    frames: Frames,
    stats: PrefetchStats,
    last_view: usize,
    disables: Vec<(f64, u64, u64, f64)>,
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Off,
    Auto,
    Excluded,
    Paced,
}

fn trial(fx: &Fixture, path: Trajectory, profile: Profile, seed: u64, mode: Mode) -> Trial {
    trial_with_budget(fx, path, profile, seed, mode, 768 * 1024, false)
}

fn trial_with_budget(
    fx: &Fixture,
    path: Trajectory,
    profile: Profile,
    seed: u64,
    mode: Mode,
    t4_arena: usize,
    score_only: bool,
) -> Trial {
    let t4 = path == Trajectory::T4;
    let display = |mut c: rg_plan::Camera3857| {
        c.width *= trajectory::DPR as u32;
        c.height *= trajectory::DPR as u32;
        c
    };
    let mut e = Engine::new(Config {
        // Compare prediction alone against the historical uncached baseline.
        // Excluded and paced trials exercise the explicit retention vetoes.
        demotion_tee: matches!(mode, Mode::Excluded | Mode::Paced),
        // A second zoom-in competes with the coarser query for a fixed decoded arena.
        arena_bytes: if t4 { t4_arena } else { 8 << 20 },
        streaming_band_rows: TILE,
        compressed_bytes: if score_only {
            0
        } else if path == Trajectory::T3 {
            256 << 10
        } else {
            Config::default().compressed_bytes
        },
        ..Config::default()
    });
    let mut policy = PrefetchPolicy {
        enabled: !matches!(mode, Mode::Off),
        ..Default::default()
    };
    if matches!(mode, Mode::Excluded) {
        policy.source_opt_out.insert(SOURCE);
    }
    e.set_prefetch(policy);
    e.set_forecast_scale(trajectory::DPR);
    if matches!(mode, Mode::Paced) {
        e.set_draining_enabled(false);
    }
    let mut net = TimedNet::new(seed);
    if seed == 31 {
        net.action_digest = Some(0xcbf29ce484222325);
    }
    net.add_source(&mut e, SOURCE, 1, profile, Arc::clone(&fx.file), "\"v1\"");
    e.register_source_index(SOURCE, fx.index.clone());
    let y = match path {
        Trajectory::T2 => -640.,
        Trajectory::T4 => 380.,
        Trajectory::T3 => 1536.,
        _ => 64.,
    };
    let res = match path {
        Trajectory::T2 => 2.9,
        Trajectory::T4 => 6.4,
        _ => 1.,
    };
    let script = trajectory::script(path, seed, [2600., y], res);
    let mut kin = CameraKinematics::default();
    let mut frames = Frames::default();
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let mut tick = 100.;
    let mut view = 0;
    let mut disables = vec![];
    let mut was_disabled = false;
    let mut observe = |e: &Engine, t: f64| {
        let s = e.prefetch_stats();
        let disabled = s.state == rg_exec::GovernorState::Disabled;
        if disabled && !was_disabled {
            disables.push((t, s.hit_bytes, s.miss_bytes, s.hit_rate));
        }
        was_disabled = disabled;
    };
    // T3 begins from an already rendered view; only the subsequent erratic
    // pan is graded. P3 otherwise spends most of the gesture loading the
    // initial cold viewport. Both pair members get the same warm-up interval.
    let ramp = if path == Trajectory::T3 { 30_000. } else { 0. };
    if ramp > 0. {
        e.submit_native_camera(
            vec![InputBinding::auto(SOURCE, 0)],
            display(script[0].camera),
            prog.clone(),
            vec![],
        );
        net.run_until(&mut e, ramp, |e, a| frames.record(e, a));
        assert!(frames.completed.contains_key(&0));
        tick += ramp;
    }
    for mut event in script {
        event.ms += ramp;
        while tick <= event.ms {
            net.run_until(&mut e, tick, |e, a| frames.record(e, a));
            e.set_forecast(kin.forecast(tick));
            e.forecast_tick();
            observe(&e, tick);
            tick += 100.;
        }
        net.run_until(&mut e, event.ms, |e, a| frames.record(e, a));
        match event.kind {
            EventKind::Submit => {
                view += 1;
                frames.begin(view);
                net.cohort = view;
                // T4 isolates the decoded tier by dropping display textures between
                // views. For ordinary pans completed tiles stay in the pan cache.
                let have = if t4 {
                    vec![]
                } else {
                    frames.pixels.keys().copied().collect()
                };
                frames.have = have.iter().copied().collect();
                e.submit_native_camera(
                    vec![InputBinding::auto(SOURCE, 0)],
                    display(event.camera),
                    prog.clone(),
                    have,
                );
            }
            motion => kin.observe(Sample {
                t_ms: event.ms,
                bounds: event.camera.bounds,
                width: event.camera.width,
                height: event.camera.height,
                motion: if motion == EventKind::Wheel {
                    Motion::WheelNotch
                } else {
                    Motion::Drag
                },
            }),
        }
    }
    // Finish the final view and let unresolved predictions reach their actual TTL.
    let expiry = net.now_ms() + 31_000.;
    for _ in 0..6 {
        net.run_until(&mut e, tick, |e, a| frames.record(e, a));
        e.set_forecast(kin.forecast(tick));
        e.forecast_tick();
        observe(&e, tick);
        tick += 100.;
    }
    net.run_until(&mut e, expiry, |e, a| frames.record(e, a));
    observe(&e, expiry);
    e.forecast_tick();
    assert!(
        frames.completed.contains_key(&view),
        "final query did not finish {path:?} {profile:?} seed={seed} {mode:?} q={:?} stats={:?} live={:?}",
        e.active_query_id(),
        e.prefetch_stats(),
        net.requests
            .iter()
            .filter(|r| r.end_ms.is_none())
            .map(|r| (r.id.0, r.class, r.offset, r.len, r.delivery.last()))
            .collect::<Vec<_>>()
    );
    Trial {
        net,
        frames,
        stats: e.prefetch_stats(),
        last_view: view,
        disables,
    }
}

#[derive(Clone, Copy, Debug)]
struct Times {
    dispatch: f64,
    headers: Option<f64>,
    complete: Option<f64>,
}

fn blocks(fx: &Fixture, r: &Request) -> impl Iterator<Item = (u64, u32, BlockKey)> {
    fx.blocks
        .range(r.offset..r.offset + r.len)
        .filter_map(move |(&off, &(len, key))| {
            (off + u64::from(len) <= r.offset + r.len).then_some((off, len, key))
        })
}

fn final_refetches(fx: &Fixture, t: &Trial) -> usize {
    let mut seen = BTreeSet::new();
    let mut refetched = BTreeSet::new();
    for r in &t.net.requests {
        for (_, _, key) in blocks(fx, r) {
            if r.cohort < t.last_view {
                seen.insert(key);
            } else if r.class == FetchClass::Foreground && seen.contains(&key) {
                refetched.insert(key);
            }
        }
    }
    refetched.len()
}

fn simultaneous_duplicates(fx: &Fixture, t: &Trial) -> Vec<BlockKey> {
    let mut carrying = BTreeMap::<BlockKey, (f64, FetchClass)>::new();
    let mut duplicates = vec![];
    for r in &t.net.requests {
        for (_, _, key) in blocks(fx, r) {
            if let Some(&(end, class)) = carrying.get(&key)
                && end > r.dispatch_ms + 1e-7
                && (class == FetchClass::Speculative || r.class == FetchClass::Speculative)
            {
                duplicates.push(key);
            }
            carrying.insert(key, (r.end_ms.unwrap(), r.class));
        }
    }
    duplicates
}

fn physical_times(fx: &Fixture, t: &Trial) -> BTreeMap<(usize, BlockKey), Times> {
    let mut result = BTreeMap::<_, Times>::new();
    for r in &t.net.requests {
        for (off, len, key) in blocks(fx, r) {
            let end = off + u64::from(len);
            let cols = fx.index.ifds[key.ifd as usize].tiles_across;
            let tile = TileCoord {
                ifd: key.ifd,
                tx: key.block_idx % cols,
                ty: key.block_idx / cols,
            };
            let mut cohorts = Vec::new();
            if r.class == FetchClass::Foreground {
                cohorts.push(r.cohort);
            }
            for (&cohort, claimed) in &r.claims {
                if claimed.iter().any(|s| s.start < end && off < s.end) {
                    cohorts.push(cohort);
                }
            }
            for cohort in cohorts {
                // Exclude incidental bytes crossing resident blocks in coalescing
                // gaps. Only physical GETs carrying this foreground tile qualify.
                if !t
                    .frames
                    .demanded
                    .get(&cohort)
                    .is_some_and(|keys| keys.contains(&tile))
                {
                    continue;
                }
                let last = (end - r.offset) as f64;
                let complete = r
                    .wire_service
                    .iter()
                    .find(|(_, hi, _, _)| *hi + 1e-7 >= last)
                    .map(|&(lo, hi, start, end)| start + (end - start) * (last - lo) / (hi - lo));
                let clock = result.entry((cohort, key)).or_insert(Times {
                    dispatch: r.dispatch_ms,
                    headers: None,
                    complete: None,
                });
                clock.dispatch = clock.dispatch.min(r.dispatch_ms);
                if let Some(h) = r.headers_ms {
                    clock.headers = Some(clock.headers.map_or(h, |old| old.min(h)));
                }
                if let Some(c) = complete {
                    clock.complete = Some(clock.complete.map_or(c, |old| old.min(c)));
                }
            }
        }
    }
    result
}

fn assert_pixels(off: &Trial, auto: &Trial) {
    assert_eq!(off.frames.visible, auto.frames.visible);
    assert!(!off.frames.visible.is_empty());
    for tile in &off.frames.visible {
        let a = &auto.frames.pixels[tile];
        let b = &off.frames.pixels[tile];
        assert!(a == b, "pixel mismatch in {tile:?}");
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.
    } else {
        values[mid]
    }
}

fn run_paired_camera_network_cell(i: usize, profile: Profile, path: Trajectory) {
    static FIELD: OnceLock<Fixture> = OnceLock::new();
    // An erratic diagonal trajectory leaves the narrow swath entirely.
    // Use a two-dimensional survey for T3 so its direction changes
    // continue to encounter actual tiles and charge real missed bytes.
    let fx = if path == Trajectory::T3 {
        FIELD.get_or_init(|| Fixture::new(3072))
    } else {
        fixture()
    };
    let mut disabled = 0;
    let mut resolved = 0;
    let mut elapsed = [Vec::new(), Vec::new()];
    let mut bytes = [0u64; 2];
    let mut final_blocks = [0; 2];
    let mut promoted = 0;
    let mut hits = 0;
    let mut misses = 0;
    let mut peak_waste = 0;
    let mut issued = 0;
    let mut worst = None;
    let mut worst_body = None;
    let mut max_dispatch = 0f64;
    let mut max_headers = 0f64;
    let mut max_body = 0f64;
    let mut body_regressions = vec![];
    let mut duplicate_blocks = vec![];
    let mut calibration = 0.;
    for seed in 1..=20 {
        let off = trial(fx, path, profile, seed, Mode::Off);
        let auto = trial(fx, path, profile, seed, Mode::Auto);
        assert_eq!(off.stats.issued_bytes, 0);
        assert_pixels(&off, &auto);
        disabled += usize::from(!auto.disables.is_empty());
        resolved += usize::from(auto.stats.hit_bytes + auto.stats.miss_bytes >= 512 << 10);
        duplicate_blocks.extend(simultaneous_duplicates(fx, &auto));
        calibration += (auto.stats.predicted_hit_rate - auto.stats.hit_rate).abs();
        promoted += auto.stats.promoted_blocks;
        hits += auto.stats.hit_bytes;
        misses += auto.stats.miss_bytes;
        peak_waste = peak_waste.max(auto.stats.miss_bytes);
        issued += auto.stats.issued_bytes;
        // Measure the same completed submissions in both arms; a
        // superseded query has no submit-to-Done latency.
        for (&view, s) in off.frames.completed.range(2..) {
            if let Some(other) = auto.frames.completed.get(&view) {
                elapsed[0].push(s.timeline.complete_ms.unwrap());
                elapsed[1].push(other.timeline.complete_ms.unwrap());
            }
        }
        for (k, t) in [&off, &auto].into_iter().enumerate() {
            bytes[k] += t
                .net
                .foreground_bytes_by_view
                .range(2..)
                .map(|(_, n)| *n)
                .sum::<u64>();
            final_blocks[k] += final_refetches(fx, t);
        }
        let auto_times = physical_times(fx, &auto);
        for (key, o) in physical_times(fx, &off) {
            if let Some(a) = auto_times.get(&key) {
                if a.dispatch - o.dispatch > max_dispatch + 1e-6 {
                    let carrying = |t: &Trial| {
                        t.net
                            .requests
                            .iter()
                            .filter(|r| r.cohort == key.0 && r.class == FetchClass::Foreground)
                            .find(|r| blocks(fx, r).any(|(_, _, k)| k == key.1))
                            .map(|r| (r.offset, r.len))
                    };
                    worst = Some((
                        seed,
                        key,
                        carrying(&off),
                        carrying(&auto),
                        o.dispatch,
                        a.dispatch,
                    ));
                }
                max_dispatch = max_dispatch.max(a.dispatch - o.dispatch);
                if let Some((early, late)) = o.headers.zip(a.headers) {
                    max_headers = max_headers.max(late - early);
                }
                if let Some((early, late)) = o.complete.zip(a.complete) {
                    if late - early > max_body + 1e-6 {
                        worst_body = Some((seed, key, early, late, o.dispatch, a.dispatch));
                    }
                    max_body = max_body.max(late - early);
                    body_regressions.push((late - early).max(0.));
                }
            }
        }
        if path == Trajectory::T3 {
            for &(_, hit, miss, h) in &auto.disables {
                assert!(h < 0.4 && hit + miss >= 512 << 10);
            }
            assert!(
                !auto.disables.is_empty(),
                "P{} T3 seed {seed} never disabled after {} resolved bytes",
                i + 1,
                auto.stats.hit_bytes + auto.stats.miss_bytes
            );
            assert!(auto.stats.miss_bytes <= 1 << 20);
        }
    }
    let median_regression = median(&mut body_regressions);
    let calibration = calibration / 20.;
    let paired_views = elapsed[0].len();
    let [a, b] = &mut elapsed;
    eprintln!(
        "P{} {path:?} seeds=20 paired_views={paired_views} median_ms={:.3}/{:.3} fg_bytes={}/{} final_refetched_blocks={}/{} issued={issued} hits={hits} misses={misses} max_miss_bytes_per_seed={peak_waste} promoted={promoted} disabled={disabled} resolved_512k={resolved} calibration_error={calibration:.3} p50_body_regression_ms={median_regression:.3} max_regression_dispatch_headers_body_ms={max_dispatch:.3}/{max_headers:.3}/{max_body:.3}",
        i + 1,
        median(a),
        median(b),
        bytes[0],
        bytes[1],
        final_blocks[0],
        final_blocks[1]
    );
    if !duplicate_blocks.is_empty() {
        eprintln!(
            "duplicate GET blocks P{} {path:?}: {duplicate_blocks:?}",
            i + 1
        );
    }
    let violated = !duplicate_blocks.is_empty()
        || median_regression > 1e-6
        || max_dispatch > 1e-6
        || ((path != Trajectory::T3 || i != 1) && max_headers > 1e-6)
        || max_body > profile.rwnd as f64 / profile.bytes_per_ms() + 1e-6;
    if violated {
        eprintln!(
            "P{} {path:?} worst dispatch (seed, block, ranges, OFF/AUTO clocks) {worst:?}; worst body (seed, block, OFF/AUTO completion then dispatch) {worst_body:?}",
            i + 1
        );
    }
    assert!(
        !violated,
        "timing regression P{} {path:?}: dispatch={max_dispatch} headers={max_headers} body={max_body}",
        i + 1
    );
}

#[test]
fn paired_camera_network_p1_t1() {
    run_paired_camera_network_cell(0, Profile::P1, Trajectory::T1);
}

#[test]
fn paired_camera_network_p1_t2() {
    run_paired_camera_network_cell(0, Profile::P1, Trajectory::T2);
}

#[test]
fn paired_camera_network_p1_t3() {
    run_paired_camera_network_cell(0, Profile::P1, Trajectory::T3);
}

#[test]
fn paired_camera_network_p1_t4() {
    run_paired_camera_network_cell(0, Profile::P1, Trajectory::T4);
}

#[test]
fn paired_camera_network_p2_t1() {
    run_paired_camera_network_cell(1, Profile::P2, Trajectory::T1);
}

#[test]
fn paired_camera_network_p2_t2() {
    run_paired_camera_network_cell(1, Profile::P2, Trajectory::T2);
}

#[test]
fn paired_camera_network_p2_t3() {
    run_paired_camera_network_cell(1, Profile::P2, Trajectory::T3);
}

#[test]
fn paired_camera_network_p2_t4() {
    run_paired_camera_network_cell(1, Profile::P2, Trajectory::T4);
}

#[test]
fn paired_camera_network_p3_t1() {
    run_paired_camera_network_cell(2, Profile::P3, Trajectory::T1);
}

#[test]
fn paired_camera_network_p3_t2() {
    run_paired_camera_network_cell(2, Profile::P3, Trajectory::T2);
}

#[test]
fn paired_camera_network_p3_t3() {
    run_paired_camera_network_cell(2, Profile::P3, Trajectory::T3);
}

#[test]
fn paired_camera_network_p3_t4() {
    run_paired_camera_network_cell(2, Profile::P3, Trajectory::T4);
}

#[test]
fn per_source_hard_off_preserves_foreground_requests_and_pixels() {
    let fx = fixture();
    let off = trial(fx, Trajectory::T1, Profile::P1, 31, Mode::Off);
    // Independently recorded on c32b7d2 with this range server, seed 31 and T1.
    assert_eq!(
        (off.net.action_count, off.net.action_digest),
        (651, Some(0x7fb1f20d3a25337e))
    );
    for mode in [Mode::Excluded, Mode::Paced] {
        let other = trial(fx, Trajectory::T1, Profile::P1, 31, mode);
        assert_pixels(&off, &other);
        assert_eq!(other.stats.issued_blocks, 0);
        assert_eq!(other.stats.compressed_bytes, 0);
        let ranges = |t: &Trial| {
            t.net
                .requests
                .iter()
                .map(|r| (r.source, r.offset, r.len, r.dispatch_ms, r.cancelled))
                .collect::<Vec<_>>()
        };
        assert_eq!(ranges(&off), ranges(&other));
        assert_eq!(off.net.action_digest, other.net.action_digest);
    }
}

fn moving_engine(profile: Profile) -> (Engine, TimedNet, Frames) {
    use rg_plan::{Camera3857, predict::CameraForecast};
    let fx = fixture();
    let mut engine = Engine::new(Config::default());
    engine.set_prefetch(PrefetchPolicy {
        enabled: true,
        ..Default::default()
    });
    let mut net = TimedNet::new(9);
    net.add_source(
        &mut engine,
        SOURCE,
        1,
        profile,
        Arc::clone(&fx.file),
        "\"v1\"",
    );
    engine.register_source_index(SOURCE, fx.index.clone());
    let camera = Camera3857 {
        bounds: [0., 0., 256., 128.],
        width: 256,
        height: 128,
    };
    let mut frames = Frames::default();
    engine.submit_native_camera(
        vec![InputBinding::auto(SOURCE, 0)],
        camera,
        Program::compile(&Expr::band(0)).unwrap(),
        vec![],
    );
    net.run_until(&mut engine, 1500., |e, a| frames.record(e, a));
    assert_eq!(frames.completed.len(), 1);
    let before = engine.arena_used();
    engine.set_forecast(Some(CameraForecast {
        bounds: camera.bounds,
        viewport_px: [256, 128],
        v: [1600., 0.],
        vz: 0.,
        sigma: 0.,
        sigma_z: 0.,
        tau_d: None,
        anchor: None,
        reversal_rate: 0.,
        intent: None,
    }));
    engine.forecast_tick();
    net.run_until(&mut engine, 1500., |_, a| {
        panic!("speculation produced {a:?}")
    });
    assert!(
        net.requests
            .iter()
            .any(|r| r.class == FetchClass::Speculative)
    );
    assert_eq!(before, engine.arena_used());
    (engine, net, frames)
}

fn demand(engine: &mut Engine, key: BlockKey) -> TileCoord {
    let level = &fixture().index.ifds[key.ifd as usize];
    let coord = TileCoord {
        ifd: key.ifd,
        tx: key.block_idx % level.tiles_across,
        ty: key.block_idx / level.tiles_across,
    };
    engine.submit_native(rg_exec::NativeQuerySpec {
        tiles: vec![rg_plan::NativeTileSpec {
            tile_id: 0,
            primary_ifd: key.ifd,
            tx: coord.tx,
            ty: coord.ty,
            valid_rect: rg_plan::NativeTileSpec::physical(level, coord.tx, coord.ty),
        }],
        inputs: vec![InputBinding::fixed(SOURCE, key.ifd, 0)],
        program: Program::compile(&Expr::band(0)).unwrap(),
        output_format: rg_core::PixelFormat::R32ui,
        have: vec![],
        band_rows: TILE,
    });
    coord
}

#[test]
fn partial_prefix_promotes_without_another_get_and_replays_identically() {
    let (mut e, mut net, mut frames) = moving_engine(Profile::P3);
    let mut partial = None;
    for step in 1..=200 {
        net.run_until(&mut e, 1500. + f64::from(step) * 4., |_, a| {
            panic!("background emitted {a:?}")
        });
        for r in net
            .requests
            .iter()
            .filter(|r| r.class == FetchClass::Speculative && r.end_ms.is_none())
        {
            let Some(&(cursor, _)) = r.delivery.last() else {
                continue;
            };
            if let Some((off, _, key)) = blocks(fixture(), r).find(|(off, len, _)| {
                *off < r.offset + cursor && r.offset + cursor < off + u64::from(*len)
            }) {
                partial = Some((key, r.offset + cursor - off));
                break;
            }
        }
        if partial.is_some() {
            break;
        }
    }
    let (key, prefix) = partial.expect("observed a nonempty partial block on the wire");
    e.set_forecast(None);
    frames.begin(1);
    let coord = demand(&mut e, key);
    net.run_until(&mut e, 6000., |e, a| frames.record(e, a));
    let stats = e.prefetch_stats();
    let producer = net
        .requests
        .iter()
        .find(|r| {
            r.class == FetchClass::Speculative && blocks(fixture(), r).any(|(_, _, k)| k == key)
        })
        .unwrap();
    assert!(
        producer
            .claims
            .get(&net.cohort)
            .is_some_and(|claimed| !claimed.is_empty())
    );
    assert_eq!(stats.promoted_blocks, 1);
    assert_eq!(stats.promoted_bytes_saved, prefix);
    assert_eq!(
        net.requests
            .iter()
            .filter(|r| blocks(fixture(), r).any(|(_, _, k)| k == key))
            .count(),
        1
    );

    let mut cold = Engine::new(Config::default());
    let mut oracle = TimedNet::new(9);
    let mut truth = Frames::default();
    oracle.add_source(
        &mut cold,
        SOURCE,
        1,
        Profile::P3,
        fixture().file.clone(),
        "\"v1\"",
    );
    cold.register_source_index(SOURCE, fixture().index.clone());
    demand(&mut cold, key);
    oracle.run_until(&mut cold, 5000., |e, a| truth.record(e, a));
    assert!(truth.pixels[&coord] == frames.pixels[&coord]);
}

#[test]
fn speculative_fetch_survives_supersede_and_completion_but_hard_cancel_aborts() {
    let (mut engine, mut net, mut frames) = moving_engine(Profile::P2);
    let id = net
        .requests
        .iter()
        .find(|r| r.class == FetchClass::Speculative)
        .unwrap()
        .id;
    let known = BlockKey {
        source: SOURCE,
        ifd: 0,
        block_idx: 0,
    };
    demand(&mut engine, known);
    engine.supersede_active();
    assert!(engine.fetch_is_speculative(id));
    demand(&mut engine, known);
    frames.begin(1);
    net.run_until(&mut engine, 1500., |e, a| frames.record(e, a));
    assert!(frames.completed.contains_key(&1));
    assert!(engine.fetch_is_speculative(id));
    engine.cancel_active();
    net.run_until(&mut engine, 1500., |_, a| {
        panic!("hard cancel emitted {a:?}")
    });
    assert!(!engine.fetch_is_speculative(id));
    assert!(net.requests.iter().find(|r| r.id == id).unwrap().cancelled);
    assert_eq!(engine.prefetch_stats().pending_bytes, 0);
}

#[test]
fn speculative_etag_change_discards_previous_pixels_and_recovers_active_query() {
    let (mut e, mut net, mut frames) = moving_engine(Profile::P1);
    let stale = frames.pixels.clone();
    // Alter only the native TIFF values. Keep a valid GeoTIFF for metadata rediscovery.
    let original = parse_cog(&fixture().file).unwrap();
    let level = &original.ifds[0];
    let mut rng = Rng::new(789654);
    let spec = GeoTiffSpec {
        width: level.width,
        height: level.height,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: None,
        bbox: [0., 0., f64::from(level.width), f64::from(level.height)],
        epsg: 3857,
    };
    let replacement = write_geotiff_with_options(
        &spec,
        GeoTiffWriteOptions {
            tile_size: Some(TILE),
            compression: cogzilla_tiff::Compression::Deflate,
            ..Default::default()
        },
        |buf| {
            for _ in 0..level.width * level.height {
                buf.extend_from_slice(&(rng.next_u64() as u16).to_le_bytes());
            }
        },
    );
    let file: Arc<[u8]> = replacement.as_ref().into();
    net.replace(SOURCE, file.clone(), "\"v2\"");
    // Start a real query while the speculative request is waiting for headers.
    // Keep this foreground GET's TTFB later than the speculative validator check.
    net.run_until(&mut e, 1510., |_, a| panic!("speculation emitted {a:?}"));
    let key = BlockKey {
        source: SOURCE,
        ifd: 0,
        block_idx: 90,
    };
    let coord = demand(&mut e, key);
    frames.begin(1);
    net.run_until(&mut e, 6000., |e, a| frames.record(e, a));
    assert!(frames.completed.contains_key(&1));
    assert_eq!(e.prefetch_stats().pending_bytes, 0);
    e.set_forecast(None);
    // Verify a block cached under v1 too, so invalidating just the producer cannot pass.
    let old = BlockKey {
        source: SOURCE,
        ifd: 0,
        block_idx: 0,
    };
    let old_coord = demand(&mut e, old);
    frames.begin(2);
    net.run_until(&mut e, 7500., |e, a| frames.record(e, a));
    assert!(frames.pixels[&old_coord] != stale[&old_coord]);
    let mut cold = Engine::new(Config::default());
    let mut oracle = TimedNet::new(13);
    oracle.add_source(&mut cold, SOURCE, 1, Profile::P1, file, "\"v2\"");
    let mut truth = Frames::default();
    for (i, k) in [key, old].into_iter().enumerate() {
        demand(&mut cold, k);
        truth.begin(i);
        oracle.run_until(&mut cold, 1000. * (i + 1) as f64, |e, a| truth.record(e, a));
    }
    assert!(
        truth.pixels[&coord] == frames.pixels[&coord]
            && truth.pixels[&old_coord] == frames.pixels[&old_coord]
    );
}

#[test]
fn t4_cost_only_matches_pixels_at_equal_decoded_budgets() {
    let fx = fixture();
    for arena in [512, 768, 1024, 1152, 1280, 1408, 1536] {
        let seeds = if arena == 1024 { 20 } else { 1 };
        let mut final_refs = [0; 2];
        for seed in 1..=seeds {
            let run = |mode| {
                trial_with_budget(
                    fx,
                    Trajectory::T4,
                    Profile::P1,
                    seed,
                    mode,
                    arena * 1024,
                    true,
                )
            };
            let off = run(Mode::Off);
            let auto = run(Mode::Auto);
            assert_eq!(auto.stats.issued_bytes, 0);
            assert_pixels(&off, &auto);
            final_refs[0] += final_refetches(fx, &off);
            final_refs[1] += final_refetches(fx, &auto);
        }
        eprintln!(
            "T4 isolated P1 {arena} KiB, {seeds} seeds, second zoom-in refetched blocks OFF/AUTO {}/{}",
            final_refs[0], final_refs[1]
        );
        if arena == 1024 {
            assert!(
                final_refs[0] > 0 && 2 * final_refs[1] <= final_refs[0],
                "T4 equal 1 MiB arena {final_refs:?}"
            );
        }
    }
}

#[test]
fn six_foreground_sources_sharing_one_h1_pool_preempt_one_speculative_socket() {
    let (mut engine, mut net, mut frames) = moving_engine(Profile::P2);
    // This speculative body starts with a paid-for connection on the H1 pool.
    net.run_until(&mut engine, 1580.2, |_, a| {
        panic!("background emitted {a:?}")
    });
    let before = net
        .requests
        .iter()
        .find(|r| r.class == FetchClass::Speculative && r.end_ms.is_none())
        .unwrap();
    let victim = before.id;
    let remaining_at_arrival = before.len - before.delivery.last().map_or(0, |d| d.0);
    assert!(before.headers_ms.is_some());
    let mut inputs = vec![InputBinding::fixed(SOURCE, 0, 0)];
    let mut expr = Expr::band(0);
    for i in 1..6 {
        let source = SourceId(1 + i);
        net.add_source(
            &mut engine,
            source,
            1,
            Profile::P2,
            fixture().file.clone(),
            "\"v1\"",
        );
        engine.register_source_index(source, fixture().index.clone());
        inputs.push(InputBinding::fixed(source, 0, 0));
        expr = Expr::add(expr, Expr::band(i as u8));
    }
    let level = &fixture().index.ifds[0];
    net.cohort = 2;
    frames.begin(2);
    engine.set_forecast(None);
    engine.submit_native(rg_exec::NativeQuerySpec {
        tiles: vec![rg_plan::NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 90,
            ty: 0,
            valid_rect: rg_plan::NativeTileSpec::physical(level, 90, 0),
        }],
        inputs,
        program: Program::compile(&expr).unwrap(),
        output_format: rg_core::PixelFormat::R32ui,
        have: vec![],
        band_rows: TILE,
    });
    net.run_until(&mut engine, 4000., |e, a| frames.record(e, a));
    assert!(frames.completed.contains_key(&2));
    let fg: Vec<_> = net
        .requests
        .iter()
        .filter(|r| r.cohort == 2 && r.class == FetchClass::Foreground)
        .collect();
    assert_eq!(fg.len(), 6);
    let bg = net.requests.iter().find(|r| r.id == victim).unwrap();
    if bg.cancelled {
        assert_eq!(fg.iter().map(|r| r.handshake_rtts).sum::<u32>(), 1);
    } else {
        assert!(remaining_at_arrival <= 8192);
        assert_eq!(fg.iter().map(|r| r.handshake_rtts).sum::<u32>(), 0);
    }
}

#[test]
fn speculative_etag_change_clears_caller_have_and_matches_cold_v2() {
    let (mut e, mut net, mut frames) = moving_engine(Profile::P1);
    let tile_a_coord = TileCoord {
        ifd: 0,
        tx: 0,
        ty: 0,
    };
    let tile_b_coord = TileCoord {
        ifd: 0,
        tx: 90,
        ty: 0,
    };
    let stale_a = frames.pixels[&tile_a_coord].clone();

    let original = parse_cog(&fixture().file).unwrap();
    let level = &original.ifds[0];
    let mut rng = Rng::new(424242);
    let spec = GeoTiffSpec {
        width: level.width,
        height: level.height,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: None,
        bbox: [0., 0., f64::from(level.width), f64::from(level.height)],
        epsg: 3857,
    };
    let replacement = write_geotiff_with_options(
        &spec,
        GeoTiffWriteOptions {
            tile_size: Some(TILE),
            compression: cogzilla_tiff::Compression::Deflate,
            ..Default::default()
        },
        |buf| {
            for _ in 0..level.width * level.height {
                buf.extend_from_slice(&(rng.next_u64() as u16).to_le_bytes());
            }
        },
    );
    let file: Arc<[u8]> = replacement.as_ref().into();
    net.replace(SOURCE, file.clone(), "\"v2\"");

    // Let the speculative request be in flight awaiting headers before submitting A+B with have=[A].
    net.run_until(&mut e, 1510., |_, a| panic!("speculation emitted {a:?}"));
    frames.begin(1);
    let qid = e.submit_native(rg_exec::NativeQuerySpec {
        tiles: vec![
            rg_plan::NativeTileSpec {
                tile_id: 0,
                primary_ifd: 0,
                tx: tile_a_coord.tx,
                ty: tile_a_coord.ty,
                valid_rect: rg_plan::NativeTileSpec::physical(
                    level,
                    tile_a_coord.tx,
                    tile_a_coord.ty,
                ),
            },
            rg_plan::NativeTileSpec {
                tile_id: 1,
                primary_ifd: 0,
                tx: tile_b_coord.tx,
                ty: tile_b_coord.ty,
                valid_rect: rg_plan::NativeTileSpec::physical(
                    level,
                    tile_b_coord.tx,
                    tile_b_coord.ty,
                ),
            },
        ],
        inputs: vec![InputBinding::fixed(SOURCE, 0, 0)],
        program: Program::compile(&Expr::band(0)).unwrap(),
        output_format: rg_core::PixelFormat::R32ui,
        have: vec![tile_a_coord],
        band_rows: TILE,
    });
    let _ = qid;
    net.run_until(&mut e, 6000., |e, a| frames.record(e, a));
    assert!(
        frames.completed.contains_key(&1),
        "original query must complete after validator-mismatch restart"
    );
    assert!(
        frames.pixels[&tile_a_coord] != stale_a,
        "tile A must be re-rendered under v2 rather than retaining stale v1 pixels"
    );

    // Cold v2 oracle render of both tile A and tile B.
    let mut cold = Engine::new(Config::default());
    let mut oracle = TimedNet::new(13);
    oracle.add_source(&mut cold, SOURCE, 1, Profile::P1, file, "\"v2\"");
    let mut truth = Frames::default();
    truth.begin(0);
    cold.submit_native(rg_exec::NativeQuerySpec {
        tiles: vec![
            rg_plan::NativeTileSpec {
                tile_id: 0,
                primary_ifd: 0,
                tx: tile_a_coord.tx,
                ty: tile_a_coord.ty,
                valid_rect: rg_plan::NativeTileSpec::physical(
                    level,
                    tile_a_coord.tx,
                    tile_a_coord.ty,
                ),
            },
            rg_plan::NativeTileSpec {
                tile_id: 1,
                primary_ifd: 0,
                tx: tile_b_coord.tx,
                ty: tile_b_coord.ty,
                valid_rect: rg_plan::NativeTileSpec::physical(
                    level,
                    tile_b_coord.tx,
                    tile_b_coord.ty,
                ),
            },
        ],
        inputs: vec![InputBinding::fixed(SOURCE, 0, 0)],
        program: Program::compile(&Expr::band(0)).unwrap(),
        output_format: rg_core::PixelFormat::R32ui,
        have: vec![],
        band_rows: TILE,
    });
    oracle.run_until(&mut cold, 3000., |e, a| truth.record(e, a));
    assert!(truth.completed.contains_key(&0));
    assert_eq!(
        frames.pixels[&tile_a_coord], truth.pixels[&tile_a_coord],
        "tile A must match cold v2 render bit-for-bit"
    );
    assert_eq!(
        frames.pixels[&tile_b_coord], truth.pixels[&tile_b_coord],
        "tile B must match cold v2 render bit-for-bit"
    );
}

#[test]
fn h1_preemption_tiny_tail_boundaries() {
    use rg_core::WorkBudget;
    use rg_exec::{DrainPolicy, ResponseMeta, Transport};
    use rg_plan::{Camera3857, predict::CameraForecast};

    let tiny_tail = DrainPolicy::default().tiny_tail_bytes;
    for (tail_bytes, expect_cancel) in [(1u64, false), (tiny_tail, false), (tiny_tail + 1, true)] {
        let fx = fixture();
        let mut engine = Engine::new(Config::default());
        engine.set_prefetch(PrefetchPolicy {
            enabled: true,
            ..Default::default()
        });
        let mut net = TimedNet::new(9);
        net.add_source(
            &mut engine,
            SOURCE,
            1,
            Profile::P2,
            Arc::clone(&fx.file),
            "\"v1\"",
        );
        engine.register_source_index(SOURCE, fx.index.clone());
        let camera = Camera3857 {
            bounds: [0., 0., 256., 128.],
            width: 256,
            height: 128,
        };
        let mut frames = Frames::default();
        engine.submit_native_camera(
            vec![InputBinding::auto(SOURCE, 0)],
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            vec![],
        );
        net.run_until(&mut engine, 1500., |e, a| frames.record(e, a));
        assert_eq!(frames.completed.len(), 1);

        // Trigger one speculative GET on the 6-socket H1 pool and capture it directly.
        engine.set_forecast(Some(CameraForecast {
            bounds: camera.bounds,
            viewport_px: [256, 128],
            v: [1600., 0.],
            vz: 0.,
            sigma: 0.,
            sigma_z: 0.,
            tau_d: None,
            anchor: None,
            reversal_rate: 0.,
            intent: None,
        }));
        engine.forecast_tick();
        let (spec_id, spec_off, spec_len) = loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    class: FetchClass::Speculative,
                    id,
                    offset,
                    len,
                    ..
                } => break (id, offset, len),
                Action::Yield => continue,
                other => panic!("unexpected action waiting for speculative fetch: {other:?}"),
            }
        };
        assert!(
            spec_len > tiny_tail + 1,
            "speculative fetch ({spec_len} B) must exceed tiny_tail_bytes + 1 ({})",
            tiny_tail + 1
        );

        // Deliver exact bytes so that `tail_bytes` remain on the speculative H1 socket.
        let deliver = spec_len - tail_bytes;
        engine
            .response_begin(
                spec_id,
                &ResponseMeta {
                    status: 206,
                    content_range_start: Some(spec_off),
                    content_range_end_inclusive: Some(spec_off + spec_len - 1),
                    content_length: Some(spec_len),
                    complete_length: Some(fx.file.len() as u64),
                    validator: Some("\"v1\"".to_owned()),
                },
            )
            .unwrap();
        let slice = &fx.file[spec_off as usize..(spec_off + deliver) as usize];
        engine.ingest_bytes(spec_id, slice).unwrap();
        assert!(engine.fetch_is_speculative(spec_id));

        // Add 5 more sources sharing the same 6-socket H1 pool (origin 1).
        let mut inputs = vec![InputBinding::fixed(SOURCE, 0, 0)];
        let mut expr = Expr::band(0);
        for i in 1..6 {
            let source = SourceId(1 + i);
            engine.set_transport(source, 1, Transport::Http1 { connections: 6 });
            engine.register_source_index(source, fx.index.clone());
            inputs.push(InputBinding::fixed(source, 0, 0));
            expr = Expr::add(expr, Expr::band(i as u8));
        }

        // Submit a 6-source foreground query that demands all 6 sockets on origin 1.
        engine.set_forecast(None);
        let level = &fx.index.ifds[0];
        engine.submit_native(rg_exec::NativeQuerySpec {
            tiles: vec![rg_plan::NativeTileSpec {
                tile_id: 0,
                primary_ifd: 0,
                tx: 90,
                ty: 0,
                valid_rect: rg_plan::NativeTileSpec::physical(level, 90, 0),
            }],
            inputs,
            program: Program::compile(&expr).unwrap(),
            output_format: rg_core::PixelFormat::R32ui,
            have: vec![],
            band_rows: TILE,
        });

        let mut fg_fetches = 0usize;
        let mut cancelled = Vec::new();
        loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    class: FetchClass::Foreground,
                    ..
                } => fg_fetches += 1,
                Action::Cancel { id } => cancelled.push(id),
                Action::PlannedGeometry(_) | Action::Yield => {}
                Action::Idle => break,
                other => panic!("unexpected action during H1 boundary test: {other:?}"),
            }
        }
        assert_eq!(
            fg_fetches, 6,
            "tail={tail_bytes}: all 6 foreground GETs issued"
        );
        assert_eq!(
            cancelled.contains(&spec_id),
            expect_cancel,
            "tail={tail_bytes}: expect_cancel={expect_cancel}"
        );
        assert_eq!(
            engine.fetch_is_speculative(spec_id),
            !expect_cancel,
            "tail={tail_bytes}: speculative fetch liveness"
        );
        assert_eq!(
            engine.prefetch_stats().preemptions,
            u64::from(expect_cancel),
            "tail={tail_bytes}: preemption count"
        );
    }
}

#[test]
fn demotion_replays_after_arena_pressure_without_speculative_accounting() {
    let fx = fixture();
    let first_len = fx.index.ifds[0].tile_byte_counts[0];
    let budget = (first_len + fx.index.ifds[0].tile_byte_counts[1]) as usize;
    let run = |tee, enabled, moving, capacity| {
        let mut e = Engine::new(Config {
            demotion_tee: tee,
            compressed_bytes: capacity,
            arena_bytes: (TILE * TILE * 6) as usize,
            streaming_band_rows: TILE,
            ..Config::default()
        });
        let mut net = TimedNet::new(31);
        net.action_digest = Some(0xcbf29ce484222325);
        net.add_source(
            &mut e,
            SOURCE,
            1,
            Profile::P1,
            Arc::clone(&fx.file),
            "\"v1\"",
        );
        e.register_source_index(SOURCE, fx.index.clone());
        e.set_prefetch(PrefetchPolicy {
            enabled,
            ..Default::default()
        });
        if moving {
            e.set_forecast(Some(rg_plan::predict::CameraForecast {
                bounds: [0., 0., 64., 64.],
                viewport_px: [64, 64],
                v: [128., 0.],
                vz: 0.,
                sigma: 0.,
                sigma_z: 0.,
                tau_d: None,
                anchor: None,
                reversal_rate: 0.,
                intent: None,
            }));
        }
        let mut frames = Frames::default();
        let mut bytes = vec![];
        let mut fetches = vec![];
        for (i, tx) in [0, 1, 0].into_iter().enumerate() {
            let start = net.requests.len();
            frames.begin(i);
            e.submit_native(rg_exec::NativeQuerySpec {
                tiles: vec![rg_plan::NativeTileSpec {
                    tile_id: 0,
                    primary_ifd: 0,
                    tx,
                    ty: 0,
                    valid_rect: rg_plan::NativeTileSpec::physical(&fx.index.ifds[0], tx, 0),
                }],
                inputs: vec![InputBinding::fixed(SOURCE, 0, 0)],
                program: Program::compile(&Expr::band(0)).unwrap(),
                output_format: rg_core::PixelFormat::R32ui,
                have: vec![],
                band_rows: TILE,
            });
            net.run_until(&mut e, (i + 1) as f64 * 1500., |e, a| {
                assert!(e.prefetch_stats().compressed_bytes <= capacity as u64);
                frames.record(e, a)
            });
            assert!(frames.completed.contains_key(&i));
            fetches.push(net.requests.len() - start);
            bytes.push(net.requests[start..].iter().map(|r| r.len).sum::<u64>());
        }
        let stats = e.prefetch_stats();
        assert_eq!(
            (
                stats.issued_blocks,
                stats.hit_blocks,
                stats.hit_bytes,
                stats.miss_bytes,
                stats.pending_bytes
            ),
            (0, 0, 0, 0, 0)
        );
        (fetches, bytes, frames.pixels, net.action_digest)
    };
    let baseline = run(false, true, true, budget);
    let active = run(true, true, true, budget);
    assert_eq!(baseline.0, [1, 1, 1]);
    assert_eq!(active.0, [1, 1, 0]);
    assert_eq!(active.1[2], 0);
    assert_eq!(baseline.1[2], u64::from(first_len));
    assert_eq!(baseline.2, active.2);
    assert_eq!(run(true, true, true, first_len as usize - 1), baseline);
    for (enabled, moving) in [(false, false), (true, false), (false, true)] {
        let revisit = run(true, enabled, moving, budget);
        assert_eq!(revisit.0, [1, 1, 0]);
        assert_eq!(revisit.1[2], 0);
        assert_eq!(revisit.2, baseline.2);
    }
    assert_eq!(run(true, false, false, 0).0, [1, 1, 1]);
}

#[test]
fn offscreen_page_eviction_retains_the_zoom_reversal_anchor() {
    use rg_exec::manifest_v4::{OP_EVICT, OP_MAP, OP_WIN, decode};
    let fx = fixture();
    let pair = |enabled, motion| {
        let mut e = Engine::new(Config {
            page_size: TILE,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        let table = rg_exec::PageTableGeometry::choose(TILE.ilog2() as u8, 2048);
        let slots = 16u64;
        let cap =
            (1 << 20) + table.bytes() + ((u64::from(TILE * TILE * 4) * slots) * 16).div_ceil(15);
        e.set_native_residency_cap(cap);
        e.set_gpu_limits(2048, 256);
        let mut net = TimedNet::new(13);
        net.add_source(
            &mut e,
            SOURCE,
            1,
            Profile::P1,
            Arc::clone(&fx.file),
            "\"v1\"",
        );
        e.register_source_index(SOURCE, fx.index.clone());
        e.set_prefetch(PrefetchPolicy {
            enabled,
            ..Default::default()
        });
        let mut installed = BTreeMap::new();
        let mut manifests = vec![];
        let mut evicted = vec![];
        let mut windows = BTreeMap::new();
        for (i, x) in [512., 2048.].into_iter().enumerate() {
            let camera = rg_plan::Camera3857 {
                bounds: [x - 160., 0., x + 160., 128.],
                width: 320,
                height: 128,
            };
            if i == 1 && motion {
                e.set_forecast(Some(rg_plan::predict::CameraForecast {
                    bounds: camera.bounds,
                    viewport_px: [320, 128],
                    v: [0., 0.],
                    vz: 1.,
                    sigma: 0.,
                    sigma_z: 0.,
                    tau_d: None,
                    anchor: Some([544., 96.]),
                    reversal_rate: 4.,
                    intent: None,
                }));
            }
            e.submit_native_camera(
                vec![InputBinding::auto(SOURCE, 0)],
                camera,
                Program::compile(&Expr::band(0)).unwrap(),
                vec![],
            );
            net.run_until(&mut e, 1500. * (i + 1) as f64, |e, a| match a {
                Action::NativeView(blob) => {
                    for [op, a, b, c, d] in decode(&blob).unwrap().commands {
                        match op {
                            OP_WIN => {
                                windows.insert(a & 65535, a >> 16);
                            }
                            OP_MAP => {
                                installed.insert(d & 65535, (windows[&a], b, c));
                            }
                            OP_EVICT => evicted.push(installed.remove(&a).unwrap()),
                            _ => {}
                        }
                    }
                    manifests.push(blob);
                }
                Action::NativeStrip { token, .. } => e.release(token),
                Action::Done { .. } => {}
                other => panic!("unexpected page view event {other:?}"),
            });
            assert_eq!(manifests.len(), i + 1);
            e.check_page_pool().unwrap();
        }
        (evicted, manifests)
    };
    let idle = pair(true, false);
    let off = pair(false, true);
    let active = pair(true, true);
    assert_eq!(off, idle);
    assert!(idle.0.contains(&(0, 8, 0)));
    assert!(!active.0.contains(&(0, 8, 0)));
    assert_eq!(idle.0.len(), active.0.len());
}

#[test]
fn predicted_histogram_survives_pressure_and_idle_keeps_lru() {
    let fx = fixture();
    let run = |enabled, motion| {
        let mut e = Engine::new(Config {
            retain_warm: false,
            streaming_band_rows: TILE,
            ..Default::default()
        });
        let mut net = TimedNet::new(19);
        net.add_source(
            &mut e,
            SOURCE,
            1,
            Profile::P1,
            Arc::clone(&fx.file),
            "\"v1\"",
        );
        e.register_source_index(SOURCE, fx.index.clone());
        e.set_prefetch(PrefetchPolicy {
            enabled,
            ..Default::default()
        });
        let mut frames = Frames::default();
        for (i, (tx, width)) in [(8, 1), (12, 2), (8, 1)].into_iter().enumerate() {
            let camera = rg_plan::Camera3857 {
                bounds: [
                    f64::from(tx * TILE),
                    64.,
                    f64::from((tx + width) * TILE),
                    128.,
                ],
                width: width * TILE,
                height: TILE,
            };
            if i == 1 && motion {
                e.set_forecast(Some(rg_plan::predict::CameraForecast {
                    bounds: camera.bounds,
                    viewport_px: [camera.width, camera.height],
                    v: [0., 0.],
                    vz: 1.,
                    sigma: 0.,
                    sigma_z: 0.,
                    tau_d: None,
                    anchor: Some([544., 96.]),
                    reversal_rate: 4.,
                    intent: None,
                }));
            }
            frames.begin(i);
            let have = if i == 2 {
                frames.pixels.keys().copied().collect()
            } else {
                vec![]
            };
            e.submit_native_camera_with_histogram(
                vec![InputBinding::auto(SOURCE, 0)],
                camera,
                Program::compile(&Expr::band(0)).unwrap(),
                have,
                Some((0., 65536., 180_000)),
            );
            net.run_until(&mut e, 1500. * (i + 1) as f64, |e, a| frames.record(e, a));
            assert!(frames.completed.contains_key(&i));
        }
        let last = &frames.completed[&2];
        (
            last.blocks_fetched,
            last.histogram.as_ref().unwrap().bins.clone(),
        )
    };
    let idle = run(true, false);
    let active = run(true, true);
    assert_eq!(idle, run(false, true));
    assert_eq!(active.1, idle.1);
    assert_eq!(idle.0, 1);
    assert_eq!(active.0, 0);
}

mod demand;
