//! `Session`: the run table, per-query records, and the command/poll loop.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};

use rg_core::{BlockKey, FetchId, FragToken, QueryId, SourceId, WorkBudget};
use rg_exec::{
    Action, Config, DrainPolicy, Engine, NetworkCost, QueryStats, StripData, StripId, Transport,
};
use rg_kernel::ColorRamp;

use crate::cmd::{
    Cmd, Event, Inspection, Outcome, Reply, RunKind, Submit, SubmitOptions, Terminal,
};
use crate::limits::Limits;
use crate::prepare::{Ctx, Prepared, pick_ramp, prepare};
use crate::record::{DoneSummary, Payload, PollRecord, PollTag};
use crate::registry::Registry;

/// How many finished run records are retained per history (running runs are always retained).
const FINISHED_RETAINED: usize = 32;

#[derive(Debug, Clone, Copy)]
pub struct SessionConfig {
    /// Soft bounds on retained COG metadata. Live sources can exceed either.
    pub source_cache_bytes: usize,
    pub source_cache_entries: usize,
    pub arena_bytes: usize,
    pub streaming_band_rows: u32,
    pub max_inflight_fetches: usize,
    pub gpu_expr: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            source_cache_bytes: Config::default().source_cache_bytes,
            source_cache_entries: Config::default().source_cache_entries,
            arena_bytes: 16 * 1024 * 1024,
            streaming_band_rows: 16,
            // Multiplexed origins can use more streams than an HTTP/1.1 pool.
            max_inflight_fetches: 8,
            gpu_expr: false,
        }
    }
}

/// Width of the per-engine `QueryId` range: engine `n` of this process numbers its queries
/// from `n << QUERIES_PER_ENGINE_BITS`, so ids never repeat across engine replacements.
const QUERIES_PER_ENGINE_BITS: u32 = 20;
/// Engine epochs handed out so far in this process (WASM instance); epoch 0 is never used so
/// a `QueryId` is never 0.
static ENGINE_EPOCH: AtomicU32 = AtomicU32::new(0);

/// How a run ended. `Done` is the only variant that owns stats, so "failed with stats" and
/// "running with stats" cannot be represented.
#[derive(Debug)]
pub enum RunOutcome {
    Done(Box<QueryStats>),
    Failed { error: String, code: i32 },
    Superseded { by: Option<QueryId> },
    Cancelled,
}

impl RunOutcome {
    /// The wire-level [`Outcome`] of this run.
    pub fn outcome(&self) -> Outcome {
        match self {
            Self::Done(_) => Outcome::Done,
            Self::Failed { error, code } => Outcome::Failed {
                error: error.clone(),
                code: *code,
            },
            Self::Superseded { by } => Outcome::Superseded { by: *by },
            Self::Cancelled => Outcome::Cancelled,
        }
    }
}

#[derive(Debug)]
pub enum RunState {
    Running,
    Finished(RunOutcome),
}

/// Everything known about one submitted query. Replaces the legacy `last_stats` /
/// `last_error` mailboxes: each query owns its own, so nothing needs clearing on submit.
#[derive(Debug)]
pub struct RunRecord {
    pub kind: RunKind,
    pub state: RunState,
}

impl RunRecord {
    pub fn is_running(&self) -> bool {
        matches!(self.state, RunState::Running)
    }

    /// Failure text, if the run failed.
    pub fn error(&self) -> Option<&str> {
        match &self.state {
            RunState::Finished(RunOutcome::Failed { error, .. }) => Some(error),
            _ => None,
        }
    }
}

enum Frag {
    Pixels(Vec<u8>),
    Strip(StripData),
}

impl Frag {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Pixels(v) => v,
            Self::Strip(s) => s,
        }
    }
}

/// Owned bulk data transferred alongside a decode poll record.
#[derive(Debug)]
pub enum DecodeAttachment {
    Descriptor {
        bytes: Vec<u8>,
        tables: Vec<(SourceId, u16, Vec<u8>)>,
    },
    Jpeg {
        epoch: u32,
        key: BlockKey,
        generation: u32,
        bytes: Vec<u8>,
        spec: rg_format::BlockSpec,
    },
}

impl DecodeAttachment {
    pub fn native_jpeg_supported(&self) -> bool {
        matches!(self, Self::Jpeg {bytes, spec, ..} if rg_format::jpeg_fits_worker(bytes,*spec))
    }
}

/// The pure-Rust driver of an [`Engine`].
pub struct Session {
    kinematics: crate::kinematics::CameraKinematics,
    engine: Engine,
    decode_attachment: Option<DecodeAttachment>,
    parked_reads: BTreeMap<FetchId, u32>,
    runs: BTreeMap<QueryId, RunRecord>,
    /// The one `Running` run, if any. It is always the engine's active query.
    active: Option<QueryId>,
    frags: BTreeMap<u64, Frag>,
    /// The latest `NativeView` manifest and the query it belongs to.
    view: Option<(QueryId, Vec<u8>)>,
    /// Manifest bytes awaiting consumption, query-scoped like the poll record.
    held_view: Option<(QueryId, Vec<u8>)>,
    /// The most recently submitted query (any kind). The engine's live `NativeStats` and
    /// manifest flags describe exactly this query and reset at its successor's submission.
    latest: Option<QueryId>,
    /// A polled record the host's buffer could not hold yet (see [`Session::peek_len`]); the
    /// next [`Session::poll`] returns it before advancing the engine.
    held: Option<PollRecord>,
    /// [`Engine::run_incarnation`] when `held` was produced. A replay restarts its run under
    /// the same `QueryId`, so the id alone cannot tell a held pre-restart strip from a live one.
    held_incarnation: u64,
    /// Terminal events produced alongside a `Rejected` command, held until the
    /// next accepted command so wire encoding (`Err(msg)`) never drops them.
    pending_terminals: Vec<Terminal>,
    registry: Registry,
}

/// Write the 256 RGBA8 LUT entries of a built-in ramp (0..=5) as 1024 bytes.
pub fn ramp_lut(kind: u32) -> Option<[u8; 1024]> {
    if kind > 5 {
        return None;
    }
    let mut lut = [0u8; 1024];
    pick_ramp(kind, 0.0, 1.0).fill_lut(&mut lut);
    Some(lut)
}

/// Write the 256 RGBA8 LUT entries of any named colormap (`cmaps` catalog, plus
/// `"nlcd"` and `"worldcover"`) as 1024 bytes, or `None` if unknown.
pub fn ramp_lut_by_name(name: &str) -> Option<[u8; 1024]> {
    let ramp = match name.trim().to_ascii_lowercase().as_str() {
        "nlcd" => ColorRamp::nlcd(),
        "worldcover" => ColorRamp::worldcover(),
        _ => ColorRamp::from_name(name, 0.0, 1.0).ok()?,
    };
    let mut lut = [0u8; 1024];
    ramp.fill_lut(&mut lut);
    Some(lut)
}

impl Session {
    /// Cached COG source count and logical metadata bytes, charging shared IFDs per source.
    pub fn source_cache_usage(&self) -> (usize, u64) {
        self.engine.source_cache_usage()
    }

    pub fn new(config: SessionConfig) -> Self {
        let cfg = Config {
            // Foreground retention is gated by active motion and the host prefetch policy.
            demotion_tee: true,
            gpu_expr: config.gpu_expr,
            source_cache_bytes: config.source_cache_bytes,
            source_cache_entries: config.source_cache_entries,
            arena_bytes: config.arena_bytes,
            max_inflight_fetches: config.max_inflight_fetches,
            streaming_band_rows: config.streaming_band_rows.max(1),
            ..Config::default()
        };
        // Each session (engine instance) numbers its queries in its own range.
        let epoch = ENGINE_EPOCH.fetch_add(1, Ordering::Relaxed) + 1;
        let first_query = epoch.wrapping_shl(QUERIES_PER_ENGINE_BITS).max(1);
        Self {
            kinematics: Default::default(),
            engine: {
                let mut engine = Engine::new(cfg);
                // A session is driven by a GPU host: the ledger owns residency.
                engine.set_ledger_residency(true);
                engine.set_first_query_id(first_query);
                engine
            },
            decode_attachment: None,
            parked_reads: BTreeMap::new(),
            runs: BTreeMap::new(),
            active: None,
            frags: BTreeMap::new(),
            view: None,
            held_view: None,
            latest: None,
            held: None,
            held_incarnation: 0,
            pending_terminals: Vec::new(),
            registry: Registry::default(),
        }
    }

    fn install_header_pack(&mut self, bytes: &[u8], trust: rg_exec::PackTrust) -> Event {
        use rg_exec::{IndexOrigin, InstallStatus, PackTrust};
        let mut entries = Vec::new();
        if let Ok(pack) = rg_format::pack::HeaderPackView::parse(bytes) {
            let origin = IndexOrigin::Pack {
                pack_rev: pack.pack_rev(),
            };
            let mut installer = self.engine.pack_installer();
            let mut admitted = Vec::new();
            for page in pack.pages() {
                for entry in page.entries() {
                    let mut install = || {
                        let entry = entry.ok()?;
                        // Packed timestamps are seconds. Live response validators and RGBS
                        // both use the canonical HTTP Last-Modified header.
                        let modified = (1..253_402_300_800)
                            .contains(&entry.last_modified_s)
                            .then(|| {
                                std::time::UNIX_EPOCH.checked_add(std::time::Duration::from_secs(
                                    entry.last_modified_s as u64,
                                ))
                            })
                            .flatten()
                            .map(httpdate::fmt_http_date);
                        let validator = if entry.validator_kind == 1
                            && entry.validator.starts_with('"')
                            && entry.validator.ends_with('"')
                            && entry.validator.len() >= 2
                        {
                            Some(entry.validator.to_owned())
                        } else {
                            modified.clone()
                        };
                        if validator.is_none() && trust == PackTrust::Verified {
                            return None;
                        }
                        let payload = entry.payload().ok()?;
                        let sections = entry.sections(&payload).ok()?;
                        match entry.format {
                            2 => {
                                let (key, json) = sections.zarr_json?;
                                let url = entry.url.split(['?', '#']).next()?;
                                let base = url.strip_suffix(key)?.strip_suffix('/')?;
                                let id = self.registry.pack_source(base);
                                return installer
                                    .document(id, base, key, json.to_vec(), validator, trust)
                                    .then_some(InstallStatus::Installed);
                            }
                            3 => {
                                let snapshot = sections.snapshot?;
                                let mut ranges = snapshot.chunks();
                                let (off, bytes) = ranges.next()?;
                                if ranges.next().is_some() {
                                    return None;
                                }
                                return installer
                                    .shard(
                                        entry.url,
                                        entry.object_size,
                                        off,
                                        bytes.to_vec(),
                                        validator,
                                        trust,
                                    )
                                    .then_some(InstallStatus::Installed);
                            }
                            1 => {}
                            _ => return None,
                        }
                        let snapshot = sections.snapshot?;
                        let id = self.registry.pack_source(entry.url);
                        let status = installer.install(
                            id,
                            snapshot.chunks().map(|(off, b)| (off, b.to_vec())),
                            validator,
                            entry.object_size,
                            origin,
                            modified,
                            trust,
                            sections.stats,
                        );
                        if status != InstallStatus::Rejected {
                            admitted.push((entries.len(), id));
                        }
                        Some(status)
                    };
                    entries.push(install().unwrap_or(InstallStatus::Rejected));
                }
            }
            // A later entry in this pack may have displaced an earlier one.
            for (i, id) in admitted {
                if !installer.retained(id) {
                    entries[i] = InstallStatus::Rejected;
                }
            }
        }
        Event::PackInstalled { entries }
    }

    // ---- run table -------------------------------------------------------------------

    /// The running run (the engine's active query), if any.
    pub fn active(&self) -> Option<QueryId> {
        self.active
    }

    pub fn run(&self, query: QueryId) -> Option<&RunRecord> {
        self.runs.get(&query)
    }

    pub fn outcome(&self, query: QueryId) -> Option<Outcome> {
        match &self.runs.get(&query)?.state {
            RunState::Finished(o) => Some(o.outcome()),
            RunState::Running => None,
        }
    }

    /// Mark `query` terminal. Returns the event only for the single `Running` -> `Finished`
    /// transition; any later attempt is a no-op, which is what makes the terminal exactly-once.
    fn finish(&mut self, query: QueryId, outcome: RunOutcome) -> Option<Terminal> {
        let run = self.runs.get_mut(&query)?;
        if !run.is_running() {
            return None;
        }
        let event_outcome = outcome.outcome();
        run.state = RunState::Finished(outcome);
        if self.active == Some(query) {
            self.active = None;
        }
        let kind = run.kind;
        self.prune();
        Some(Terminal {
            query,
            kind,
            outcome: event_outcome,
        })
    }

    fn prune(&mut self) {
        // Analyses never replace the displayed frame. Keep their terminal records
        // separately bounded so they cannot evict its sketch.
        let mut retained = [0; 2];
        let mut expired = Vec::new();
        for (&q, run) in self.runs.iter().rev() {
            if run.is_running() {
                continue;
            }
            let history = match run.kind {
                #[cfg(any(feature = "zonal-stats", feature = "contours"))]
                RunKind::Analysis => 1,
                _ => 0,
            };
            retained[history] += 1;
            if retained[history] > FINISHED_RETAINED {
                expired.push(q);
            }
        }
        for q in expired {
            self.runs.remove(&q);
        }
    }

    fn begin(&mut self, query: QueryId, kind: RunKind) -> Vec<Event> {
        let mut events = Vec::new();
        // The engine already detached the previous active query when it accepted this one.
        if let Some(old) = self.active
            && let Some(t) = self.finish(old, RunOutcome::Superseded { by: Some(query) })
        {
            events.push(Event::Terminal(t));
        }
        self.runs.insert(
            query,
            RunRecord {
                kind,
                state: RunState::Running,
            },
        );
        self.active = Some(query);
        self.latest = Some(query);
        events.push(Event::Submitted { query, kind });
        events
    }

    fn submit(&mut self, submit: Submit, options: SubmitOptions) -> Vec<Event> {
        let kind = submit.kind();
        let ctx = Ctx {
            custom_palette: options.custom_palette.filter(|b| b.len() == 1024).map(|b| {
                let mut lut = [[0u8; 4]; 256];
                for (dst, px) in lut.iter_mut().zip(b.as_chunks::<4>().0) {
                    *dst = *px;
                }
                ColorRamp {
                    min: 0.0,
                    max: 255.0,
                    discrete: true,
                    lut,
                }
            }),
            native_histogram: options
                .native_histogram
                .filter(|&(_, _, bins)| bins > 0)
                .map(|(min, max, bins)| (min, max, bins as usize)),
        };
        let mut prepared = match prepare(&ctx, submit) {
            Ok(p) => p,
            Err(error) => return vec![Event::Rejected { error }],
        };
        if let rg_exec::MosaicStrategy::Overview {
            scratch_cap,
            max_batch_scenes,
        } = options.mosaic_strategy
            && (scratch_cap == 0
                || max_batch_scenes == 0
                || options.projection.is_some()
                || !matches!(
                    &prepared,
                    Prepared::Mosaic {
                        histogram: None,
                        ..
                    }
                ))
        {
            return vec![Event::Rejected{error:"overview requires an unprojected mosaic without exact analytics and positive limits".into()}];
        }
        // RGB uses the existing length-prefixed scene value list in RGB order.
        // Validate every triplet before changing the active engine query.
        let mut scene_values = options.scene_values;
        if let Prepared::Mosaic {
            scenes, program, ..
        } = &mut prepared
            && let rg_exec::QueryProgram::Scalar(_) = program
            && !scene_values.is_empty()
        {
            *program = match crate::prepare::scene_programs(&scene_values, scenes) {
                Ok(programs) => rg_exec::QueryProgram::SceneScalar(programs),
                Err(error) => return vec![Event::Rejected { error }],
            };
            scene_values.clear();
        }
        if let Prepared::Mosaic {
            scenes, program, ..
        } = &mut prepared
            && let rg_exec::QueryProgram::Rgb { stretch, .. } = program
            && !scene_values.is_empty()
        {
            let (triplets, tail) = scene_values.as_chunks::<3>();
            if !tail.is_empty() || triplets.len() != scenes.len() {
                return vec![Event::Rejected {
                    error: "expected one RGB triplet per scene".into(),
                }];
            }
            let mut programs = Vec::with_capacity(scenes.len());
            for (scene, irs) in scenes.iter().zip(triplets) {
                match crate::prepare::compile_rgb(scene.inputs.len(), irs) {
                    Ok(rgb) => programs.push(rgb),
                    Err(error) => return vec![Event::Rejected { error }],
                }
            }
            *program = rg_exec::QueryProgram::SceneRgb {
                programs,
                stretch: *stretch,
            };
            scene_values.clear();
        }
        let scenes = match &prepared {
            Prepared::Composite { scenes, .. } | Prepared::PointSeries { scenes, .. } => {
                scenes.as_slice()
            }
            _ => &[],
        };
        let programs = |irs: &[Vec<u8>]| crate::prepare::scene_programs(irs, scenes);
        let (values, keys) = match (programs(&scene_values), programs(&options.scene_keys)) {
            (Ok(values), Ok(keys)) => (values, keys),
            (Err(error), _) | (_, Err(error)) => return vec![Event::Rejected { error }],
        };
        let e = &mut self.engine;
        e.set_page_readback(options.resident_analytics);
        e.set_lut_opaque(options.lut_opaque);
        let display = |camera| rg_plan::PageCamera {
            camera,
            projection: options.projection,
            nearest: options.nearest_filter,
        };
        let query = match prepared {
            Prepared::Window(spec) => e.submit(*spec),
            #[cfg(feature = "stencils")]
            Prepared::WindowSpatial {
                inputs,
                window,
                program,
                output,
            } => e.submit_window_spatial(inputs, window, *program, output),
            Prepared::Rgb {
                inputs,
                window,
                reproj,
                resample,
                programs,
                stretch,
            } => e.submit_rgb(inputs, window, reproj, resample, programs, stretch),
            Prepared::Camera {
                inputs,
                camera,
                program,
                have,
                histogram,
            } => e.submit_native_camera_with_histogram(
                inputs,
                display(camera),
                program,
                have,
                histogram,
            ),
            #[cfg(feature = "stencils")]
            Prepared::CameraSpatial {
                inputs,
                camera,
                program,
                have,
                histogram,
            } => e.submit_native_camera_spatial(
                inputs,
                display(camera),
                *program,
                have,
                histogram.is_some(),
                histogram,
            ),
            Prepared::CameraRgb {
                inputs,
                camera,
                programs,
                stretch,
                have,
            } => e.submit_native_camera_rgb(inputs, display(camera), programs, stretch, have),
            #[cfg(feature = "pixel-grid")]
            Prepared::PixelCamera {
                inputs,
                camera,
                program,
                have,
                histogram,
            } => match histogram {
                Some(_) => {
                    e.submit_pixel_camera_with_sketch(inputs, camera, program, have, histogram)
                }
                None => e.submit_pixel_camera(inputs, camera, program, have),
            },
            Prepared::Mosaic {
                scenes,
                camera,
                program,
                resident,
                histogram,
            } => e.submit_native_mosaic_with_strategy(
                scenes,
                display(camera),
                program,
                resident,
                rg_exec::ResidentPixels {
                    // With the ledger in charge the engine certifies opacity itself.
                    opaque: Default::default(),
                    bilinear: !options.nearest_filter,
                },
                histogram.is_some(),
                histogram,
                options.mosaic_strategy,
            ),
            Prepared::PointSeries {
                scenes,
                x,
                y,
                level,
                program,
            } => e.submit_point_series_calibrated(scenes, x, y, level, program, values),
            Prepared::Composite {
                scenes,
                camera,
                program,
                op,
                force_viewport,
                histogram,
            } => e.submit_composite_calibrated(
                scenes,
                camera,
                program,
                op,
                force_viewport,
                histogram.is_some(),
                histogram,
                values,
                keys,
            ),
            #[cfg(any(feature = "zonal-stats", feature = "contours"))]
            Prepared::Analysis(spec) => e.submit_analysis(*spec),
            Prepared::Probe(sources) => e.submit_probe(&sources),
        };
        self.begin(query, kind)
    }

    // ---- commands --------------------------------------------------------------------

    pub fn ingest_bytes(&mut self, fetch: FetchId, bytes: &[u8]) -> Result<(), rg_exec::ExecError> {
        self.engine.ingest_bytes(fetch, bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn remote_tee(
        &mut self,
        worker: u8,
        epoch: u32,
        fetch: FetchId,
        key: BlockKey,
        generation: u32,
        at: usize,
        bytes: &[u8],
    ) -> bool {
        self.engine
            .remote_tee(worker, epoch, fetch, key, generation, at, bytes)
    }

    pub fn ingest_rows(
        &mut self,
        worker: u8,
        epoch: u32,
        key: BlockKey,
        generation: u32,
        row_start: u32,
        bytes: &[u8],
    ) -> Result<bool, rg_exec::ExecError> {
        self.engine
            .ingest_rows(worker, epoch, key, generation, row_start, bytes)
    }

    /// See [`rg_exec::Engine::reserve_rows`].
    pub fn reserve_rows(
        &mut self,
        strip: StripId,
        len: usize,
    ) -> Result<Option<&mut [u8]>, rg_exec::ExecError> {
        self.engine.reserve_rows(strip, len)
    }

    /// See [`rg_exec::Engine::clear_strip_reservation`].
    pub fn clear_strip_reservation(&mut self) {
        self.engine.clear_strip_reservation();
    }

    /// See [`rg_exec::Engine::commit_rows`].
    pub fn commit_rows(&mut self, strip: StripId, len: usize) -> Result<bool, rg_exec::ExecError> {
        self.engine.commit_rows(strip, len)
    }

    pub fn with_decoder_host_scratch(mut self, bytes: usize) -> Self {
        self.engine.set_decoder_host_scratch(bytes);
        self
    }
    pub fn planner_budget(&self) -> usize {
        self.engine.planner_budget()
    }
    pub fn decode_epoch(&self) -> u32 {
        self.engine.epoch()
    }
    pub fn decode_backlog(&self) -> bool {
        self.engine.decode_backlog()
    }
    pub fn activate_decoder(
        &mut self,
        worker: u8,
        budget: usize,
        slab: u32,
        slabs: u16,
        rows: u16,
    ) -> bool {
        self.engine
            .activate_decoder(worker, budget, slab, slabs, rows)
    }

    pub fn decode_attachment(&self) -> Option<&DecodeAttachment> {
        self.decode_attachment
            .as_ref()
            .filter(|_| self.held.is_none())
    }

    pub fn set_bitmap_upload(&mut self, enabled: bool) {
        self.engine.set_bitmap_upload(enabled);
    }

    pub fn bitmap_target(
        &self,
        query: QueryId,
        key: BlockKey,
        gen_id: u32,
        epoch: u32,
    ) -> Option<[u32; 11]> {
        let tile = self.engine.bitmap_tile(query, key, gen_id, epoch)?;
        Some([
            query.0,
            tile.tile_id,
            u32::from(tile.primary_ifd),
            tile.tx,
            tile.ty,
            0,
            tile.valid_rect.height(),
            tile.valid_rect.width(),
            tile.valid_rect.height(),
            rg_core::PixelFormat::Rgba8 as u32,
            self.engine.strip_group(query, tile.tile_id),
        ])
    }

    pub fn finish_bitmap(
        &mut self,
        query: QueryId,
        key: BlockKey,
        gen_id: u32,
        epoch: u32,
    ) -> bool {
        self.engine.finish_bitmap(query, key, gen_id, epoch)
    }

    /// Parent source for an interned child object (e.g. a Zarr chunk), if any.
    pub fn source_parent(&self, source: SourceId) -> Option<SourceId> {
        self.registry.parent(source)
    }

    /// Enable external JPEG jobs for a Rust host that can consume decode attachments.
    pub fn set_external_jpeg(&mut self, enabled: bool) {
        self.engine.set_external_jpeg(enabled);
    }

    /// Release an emitted fragment buffer directly without draining pending terminal events.
    pub fn release_frag(&mut self, token: FragToken) {
        match self.frags.remove(&token.0) {
            Some(Frag::Pixels(buf)) => self.engine.release_with_buf(token, buf),
            Some(Frag::Strip(strip)) => self.engine.release_with_strip(token, strip),
            None => self.engine.release(token),
        }
    }

    /// Requeue any `Event::Terminal` events that could not be delivered to the host
    /// (for example, because an FFI reply buffer was too small), preserving order.
    pub fn requeue_terminals(&mut self, events: &[Event]) {
        let mut restored: Vec<Terminal> = events
            .iter()
            .filter_map(|e| match e {
                Event::Terminal(t) => Some(t.clone()),
                _ => None,
            })
            .collect();
        if !restored.is_empty() {
            restored.append(&mut self.pending_terminals);
            self.pending_terminals = restored;
        }
    }

    /// Apply one command and return the events it caused.
    pub fn command(&mut self, cmd: Cmd) -> Vec<Event> {
        let is_release = matches!(cmd, Cmd::ReleaseFrag(_));
        let mut events = self.apply_command(cmd);
        if let Some(q) = self.engine.take_residency_cancellation()
            && let Some(t) = self.finish(q, RunOutcome::Cancelled)
        {
            events.push(Event::Terminal(t));
        }
        // A command can cancel an external job while peek_len still owns its blob.
        if let Some(DecodeAttachment::Jpeg {
            epoch,
            key,
            generation,
            ..
        }) = self.decode_attachment
            && !self.engine.external_pending(key, generation, epoch)
        {
            self.discard_external_attachment();
        }
        if events.iter().any(|e| matches!(e, Event::Rejected { .. })) {
            events.retain(|e| {
                if let Event::Terminal(t) = e {
                    self.pending_terminals.push(t.clone());
                    false
                } else {
                    true
                }
            });
        } else if !is_release && !self.pending_terminals.is_empty() {
            let mut out: Vec<Event> = self
                .pending_terminals
                .drain(..)
                .map(Event::Terminal)
                .collect();
            out.extend(events);
            events = out;
        }
        events
    }

    fn discard_external_attachment(&mut self) {
        self.decode_attachment = None;
        if self
            .held
            .as_ref()
            .is_some_and(|r| r.tag == PollTag::ExternalDecode)
        {
            self.held = None;
        }
    }

    fn apply_command(&mut self, cmd: Cmd) -> Vec<Event> {
        let rejected = |error: String| vec![Event::Rejected { error }];
        match cmd {
            Cmd::SetBudget {
                arena_bytes,
                streaming_band_rows,
            } => {
                if let Err(e) = self.engine.try_set_budget(arena_bytes, streaming_band_rows) {
                    return rejected(e.to_string());
                }
            }
            Cmd::SetNativeGpuBudget(bytes) => self.engine.set_native_gpu_budget(bytes),
            Cmd::SetNativeFixedGpuBytes(bytes) => self.engine.set_native_fixed_gpu_bytes(bytes),
            Cmd::SetNativeResidencyCap(bytes) => self.engine.set_native_residency_cap(bytes),
            Cmd::SetNativeMaxTextureSize(size) => self.engine.set_native_max_texture_size(size),
            Cmd::SetGpuLimits {
                max_texture_size,
                max_array_layers,
            } => self
                .engine
                .set_gpu_limits(max_texture_size, max_array_layers),
            Cmd::SetStackLimit(k) => self.engine.set_stack_limit(k),
            Cmd::SetGpuExpr(on) => self.engine.set_gpu_expr(on),
            Cmd::SetPagedNative { on, page_size } => self.engine.set_paged_native(on, page_size),
            Cmd::ManifestFailed { seq } => {
                let ok = self.engine.manifest_failed(seq);
                return vec![Event::Reply(Reply::ManifestAck(ok))];
            }
            Cmd::OverviewAck(query, seq) => {
                if !self.engine.acknowledge_overview(query, seq) {
                    return rejected("stale overview batch".into());
                }
            }
            Cmd::ClearNativeResidency => self.engine.clear_native_residency(),
            Cmd::SetTransport {
                source,
                origin,
                connections,
            } => {
                let transport = match connections {
                    0 => Transport::Multiplexed,
                    n => Transport::Http1 {
                        connections: n as usize,
                    },
                };
                self.engine.set_transport(source, origin, transport);
            }
            Cmd::ObserveFetch {
                fetch,
                rtt_ms,
                start_ms,
                end_ms,
            } => self.engine.observe_fetch(fetch, rtt_ms, start_ms, end_ms),
            Cmd::UseAdaptiveCoalescing => self.engine.use_adaptive_coalescing(),
            Cmd::SetCoalescing {
                max_gap_bytes,
                max_span_bytes,
                max_inflight,
                header_probe_bytes,
            } => self.engine.set_coalescing(
                max_gap_bytes,
                max_span_bytes,
                max_inflight as usize,
                header_probe_bytes,
            ),
            Cmd::SetFetchTransport { fetch, multiplexed } => {
                let policy = if multiplexed {
                    DrainPolicy::MULTIPLEXED
                } else {
                    DrainPolicy::default()
                };
                self.engine.set_fetch_drain_policy(fetch, policy);
            }
            Cmd::SetDrainingEnabled(on) => self.engine.set_draining_enabled(on),
            Cmd::SetForecastScale(scale) => self.engine.set_forecast_scale(scale),
            Cmd::CameraSample(sample) => self.kinematics.observe(sample),
            Cmd::SetPrefetch(policy) => {
                if !policy.enabled {
                    self.kinematics = Default::default();
                }
                self.engine.set_prefetch(policy);
            }
            Cmd::ForecastTick(now) if now.is_finite() => {
                self.engine.set_clock_ms(now);
                self.engine.set_forecast(self.kinematics.forecast(now));
                self.engine.forecast_tick();
            }
            Cmd::ForecastTick(_) => {}
            Cmd::PrefetchStats => {
                let s = self.engine.prefetch_stats();
                let mut words = vec![
                    s.state as u8 as f64,
                    s.issued_bytes as f64,
                    s.issued_blocks as f64,
                    s.hit_bytes as f64,
                    s.hit_blocks as f64,
                    s.miss_bytes as f64,
                    s.pending_bytes as f64,
                    s.promoted_blocks as f64,
                    s.promoted_bytes_saved as f64,
                    s.superseded_blocks as f64,
                    s.preemptions as f64,
                    s.compressed_bytes as f64,
                    s.compressed_budget as f64,
                    s.predicted_hit_rate,
                    s.hit_rate,
                    s.brier,
                ];
                words.extend(s.forecast.as_ref().map_or([1., 0., 0., 0., 0.], |f| {
                    [0., f.v[0], f.v[1], f.vz, f.sigma]
                }));
                for (origin, horizon) in &s.horizon_ms_by_origin {
                    words.extend([*origin as f64, *horizon]);
                }
                return vec![Event::Reply(Reply::PrefetchStats(words))];
            }
            Cmd::SetClockMs(ms) => self.engine.set_clock_ms(ms),
            Cmd::InstallHeaderPack { bytes, trust } => {
                return vec![self.install_header_pack(&bytes, trust)];
            }
            Cmd::AttachBlockStats { source, bytes } => {
                if let Ok(table) = rg_format::stats::BlockStatsTable::parse(bytes) {
                    self.engine.attach_stats(source, table);
                }
            }
            Cmd::RegisterIndex { source, index } => self.engine.register_index(source, *index),
            Cmd::RegisterSource { source, index } => {
                // A replaced source fails the active query inside the engine; the
                // `Failed` action is delivered by the next poll.
                self.engine.register_source_index(source, *index);
            }

            #[cfg(feature = "format-virtual-zarr")]
            Cmd::ResolveKerchunk {
                url,
                revision,
                path,
            } => {
                let id = self
                    .registry
                    .virtual_source(crate::registry::VirtualSourceKey::kerchunk(
                        url.clone(),
                        path.clone(),
                        revision,
                    ));
                self.engine.declare_reader(id, move || {
                    rg_format::probe::SourceProbe::Indexed(Box::new(
                        rg_format::zarr::kerchunk::KerchunkProbe::new(url.clone(), path.clone()),
                    ))
                });
                return vec![Event::Reply(Reply::Source(id))];
            }
            #[cfg(feature = "format-virtual-zarr")]
            Cmd::ResolveIcechunk {
                url,
                revision,
                path,
                ref_kind,
                ref_value,
            } => {
                use rg_format::zarr::icechunk::{IcechunkProbe, IcechunkSelector};
                let selector = match ref_kind {
                    0 => {
                        let name = if ref_value.is_empty() {
                            "main".to_owned()
                        } else {
                            ref_value
                        };
                        IcechunkSelector::Branch(name)
                    }
                    1 => IcechunkSelector::Tag(ref_value),
                    2 => IcechunkSelector::Snapshot(ref_value),
                    _ => return rejected("invalid Icechunk ref_kind".to_owned()),
                };
                if selector.to_icechunk_ref().is_err() {
                    return rejected("invalid Icechunk ref value".to_owned());
                }
                let id = self
                    .registry
                    .virtual_source(crate::registry::VirtualSourceKey::icechunk(
                        url.clone(),
                        path.clone(),
                        &selector,
                        revision,
                    ));
                self.engine.declare_reader(id, move || {
                    rg_format::probe::SourceProbe::Indexed(Box::new(IcechunkProbe::new(
                        url.clone(),
                        path.clone(),
                        selector.clone(),
                    )))
                });
                return vec![Event::Reply(Reply::Source(id))];
            }
            Cmd::ResolveSource { url, revision } => {
                let path = url
                    .split(['?', '#'])
                    .next()
                    .unwrap_or(&url)
                    .trim_end_matches('/');
                let is_zarr = path.ends_with(".zarr") || path.ends_with("/zarr.json");
                let id = if is_zarr {
                    let base = crate::registry::zarr_base(&url);
                    let id = self.registry.source(&base, &revision);
                    self.engine.declare_zarr_url(id, &base);
                    id
                } else {
                    self.registry.source(&url, &revision)
                };
                return vec![Event::Reply(Reply::Source(id))];
            }
            Cmd::ResolveOrigin(origin) => {
                return vec![Event::Reply(Reply::Origin(self.registry.origin(&origin)))];
            }
            Cmd::SourceUrl(source) => {
                let url = self.registry.url(source).map(str::to_owned);
                return vec![Event::Reply(Reply::Url(url))];
            }
            Cmd::Limits => return vec![Event::Reply(Reply::Limits(Limits::current()))],

            Cmd::Submit(s) => return self.submit(s, SubmitOptions::default()),
            Cmd::SubmitWith(s, options) => return self.submit(s, options),
            Cmd::SourceBounds(source) => {
                return vec![Event::Reply(Reply::SourceBounds(
                    self.source_bounds_3857(source),
                ))];
            }
            Cmd::NativeStats(q) => {
                return vec![Event::Reply(Reply::NativeStats(self.native_stats(q)))];
            }
            Cmd::ArenaStats => {
                return vec![Event::Reply(Reply::Arena {
                    used: self.arena_used() as u64,
                    peak: self.arena_peak() as u64,
                })];
            }
            Cmd::ResidentStats(q) => {
                let stats = self.is_latest(q).then(|| {
                    let s = self.engine.native_stats();
                    [
                        s.resident_tiles_skipped,
                        s.resident_hidden_tiles,
                        u64::from(s.filter_donors_omitted),
                        s.retained_rows,
                    ]
                });
                return vec![Event::Reply(Reply::ResidentStats(stats))];
            }
            Cmd::PagePoolStats => {
                let mut s = self.engine.page_pool_stats();
                let mut pool_bytes = s.pool.map_or(0, |p| p.bytes());
                let mut table_bytes = s.table.map_or(0, |p| p.bytes());
                for b in self.engine.band_pool_stats() {
                    pool_bytes += b.pool.map_or(0, |p| p.bytes());
                    table_bytes += b.table.map_or(0, |p| p.bytes());
                    s.resident += b.resident;
                    s.complete += b.complete;
                    s.mapped += b.mapped;
                    s.streaming += b.streaming;
                    s.truncated += b.truncated;
                }
                return vec![Event::Reply(Reply::PagePoolStats([
                    self.engine.residency_gpu_bytes(),
                    pool_bytes,
                    table_bytes,
                    u64::from(s.resident),
                    u64::from(s.mapped),
                    u64::from(s.complete),
                    u64::from(s.truncated),
                    u64::from(s.streaming),
                    self.engine.residency_overflows(),
                ]))];
            }
            Cmd::SupplyResidentAnalytics {
                query,
                tile,
                y,
                words,
            } => {
                if !self
                    .engine
                    .supply_resident_analytics(query, tile, y, &words)
                {
                    return rejected("stale resident analytics strip".into());
                }
            }
            Cmd::CompletedNativeTiles { query, cap } => {
                let mut ids = self.completed_native_tiles(query);
                ids.truncate(cap as usize);
                return vec![Event::Reply(Reply::CompletedNativeTiles(ids))];
            }
            Cmd::EarlyStop(q) => return vec![Event::Reply(Reply::EarlyStop(self.early_stop(q)))],
            Cmd::Timeline(q) => return vec![Event::Reply(Reply::Timeline(self.timeline(q)))],
            Cmd::SketchSummary(q) => {
                return vec![Event::Reply(Reply::SketchSummary(self.sketch_summary(q)))];
            }
            Cmd::SketchRebin {
                query,
                vmin,
                vmax,
                bins,
            } => {
                let bins = bins.min(4096) as usize;
                let mut out = vec![0u32; bins];
                let ok = self.sketch_rebin(query, vmin, vmax, &mut out);
                return vec![Event::Reply(Reply::SketchRebin(ok.then_some(out)))];
            }
            Cmd::RampLut(kind) => {
                let lut = ramp_lut(kind).map(Box::new);
                return vec![Event::Reply(Reply::RampLut(lut))];
            }
            Cmd::RampLutByName(name) => {
                let lut = ramp_lut_by_name(&name).map(Box::new);
                return vec![Event::Reply(Reply::RampLut(lut))];
            }
            Cmd::ReadCredit { fetch, limit } => {
                let credit = self.engine.read_credit(fetch, limit as usize);
                if credit == 0 && limit != 0 {
                    self.parked_reads.insert(fetch, limit);
                } else {
                    // The host holds this credit now; an older parked request is answered.
                    self.parked_reads.remove(&fetch);
                }
                return vec![Event::Reply(Reply::ReadCredit(credit as u32))];
            }
            Cmd::ForegroundBytes { fetch, len } => {
                let n = self.foreground_bytes(fetch, len as usize) as u64;
                return vec![Event::Reply(Reply::ForegroundBytes(n))];
            }
            Cmd::CancelActive => {
                self.engine.cancel_active();
                self.prune_parked_reads();
                return self.cancel_run(self.active);
            }
            Cmd::Cancel(query) => {
                if self.active == Some(query) {
                    self.engine.cancel_active();
                    self.prune_parked_reads();
                    return self.cancel_run(Some(query));
                }
            }
            Cmd::SupersedeActive => {
                self.engine.supersede_active();
                self.prune_parked_reads();
                return self
                    .active
                    .and_then(|q| self.finish(q, RunOutcome::Superseded { by: None }))
                    .map(Event::Terminal)
                    .into_iter()
                    .collect();
            }
            Cmd::InspectSeries { x, y, level } => {
                if !x.is_finite() || !y.is_finite() {
                    return vec![Event::Rejected {
                        error: "invalid point coordinates".into(),
                    }];
                }
                return match crate::prepare::series_level(level) {
                    Ok(level) => vec![Event::InspectedSeries(
                        self.engine.inspect_series_3857(x, y, level),
                    )],
                    Err(error) => vec![Event::Rejected { error }],
                };
            }
            Cmd::InspectStack {
                stack: s @ Submit::PointSeries { .. },
                scene_values,
            } => {
                let ctx = Ctx {
                    custom_palette: None,
                    native_histogram: None,
                };
                return match prepare(&ctx, s) {
                    Ok(Prepared::PointSeries {
                        scenes,
                        x,
                        y,
                        level,
                        program,
                    }) => match crate::prepare::scene_programs(&scene_values, &scenes) {
                        Ok(v) if v.is_empty() => vec![Event::InspectedSeries(
                            self.engine
                                .inspect_stack_3857(&scenes, x, y, level, &program),
                        )],
                        Ok(v) => vec![Event::InspectedSeries(
                            self.engine
                                .inspect_stack_programs_3857(&scenes, x, y, level, &v),
                        )],
                        Err(error) => vec![Event::Rejected { error }],
                    },
                    Err(error) => vec![Event::Rejected { error }],
                    _ => unreachable!(),
                };
            }
            Cmd::InspectStack { .. } => {
                return vec![Event::Rejected {
                    error: "expected point series request".into(),
                }];
            }
            Cmd::Inspect { x, y } => {
                let hit = self.engine.inspect_point_3857(x, y).map(|hit| Inspection {
                    values: hit.to_array_ex(),
                    scene: hit.scene,
                    rgb: hit.rgb.is_some(),
                });
                return vec![Event::Inspected(hit)];
            }
            #[cfg(feature = "pixel-grid")]
            Cmd::InspectPixel { u, v } => {
                let hit = self.engine.inspect_point_pixel(u, v).map(|hit| Inspection {
                    values: hit.to_array_ex(),
                    scene: hit.scene,
                    rgb: hit.rgb.is_some(),
                });
                return vec![Event::Inspected(hit)];
            }

            Cmd::SetDecodePool {
                workers,
                per_worker_bytes,
                slab_bytes,
                slabs,
                window_rows,
            } => {
                if let Err(e) = self.engine.set_decode_pool(
                    workers,
                    per_worker_bytes,
                    slab_bytes,
                    slabs,
                    window_rows,
                ) {
                    return rejected(e.to_string());
                }
            }
            Cmd::DecoderLost { worker } => {
                self.engine.decoder_lost(worker);
                if self.held.as_ref().is_some_and(|r| matches!(r.payload, Payload::DecodeFetch { worker: w, .. } | Payload::ExtendDecode {worker: w, ..} if w == worker)) {
                    self.held = None;
                    self.decode_attachment = None;
                }
            }
            Cmd::ResponseHeaders { fetch, meta } => {
                if let Err(e) = self.engine.response_begin(fetch, &meta) {
                    return rejected(e.to_string());
                }
            }
            #[cfg(feature = "format-virtual-zarr")]
            Cmd::VirtualResponseHeaders {
                fetch,
                meta,
                etag,
                last_modified_secs,
            } => {
                if let Err(e) = self.engine.virtual_response_begin(
                    fetch,
                    &meta,
                    etag.as_deref(),
                    last_modified_secs,
                ) {
                    return rejected(e.to_string());
                }
            }
            Cmd::RemoteResponse { fetch, meta } => {
                if let Err(e) = self.engine.remote_response(fetch, &meta) {
                    return rejected(e.to_string());
                }
            }
            Cmd::RemoteProgress { fetch, cursor } => {
                if let Err(e) = self.engine.remote_progress(fetch, cursor) {
                    return rejected(e.to_string());
                }
            }
            Cmd::RemoteBlock {
                worker,
                epoch,
                key,
                generation,
                end,
            } => {
                if let Err(e) = self
                    .engine
                    .remote_block_event(worker, epoch, key, generation, end)
                {
                    return rejected(e.to_string());
                }
            }
            Cmd::RemoteCancelled {
                worker,
                epoch,
                fetch,
                freed,
            } => self.engine.remote_cancelled(worker, epoch, fetch, freed),
            Cmd::ExternalFailed { key, generation } => {
                if matches!(self.decode_attachment, Some(DecodeAttachment::Jpeg { key: k, generation: g, .. }) if key == k && generation == g)
                {
                    self.discard_external_attachment();
                }
                if let Err(e) = self.engine.external_failed(key, generation) {
                    return rejected(e.to_string());
                }
            }
            Cmd::IngestRows {
                worker,
                epoch,
                key,
                generation,
                row_start,
                bytes,
            } => {
                if let Err(e) = self
                    .engine
                    .ingest_rows(worker, epoch, key, generation, row_start, &bytes)
                {
                    return rejected(e.to_string());
                }
            }
            Cmd::IngestBytes { fetch, bytes } => {
                if let Err(e) = self.engine.ingest_bytes(fetch, &bytes) {
                    return rejected(e.to_string());
                }
            }
            Cmd::FetchEnd { fetch, ok } => {
                let res = if ok {
                    Ok(())
                } else {
                    Err("host fetch failed".to_string())
                };
                self.parked_reads.remove(&fetch);
                self.engine.fetch_end(fetch, res);
            }
            Cmd::FetchFail { fetch, reason } => {
                let reason = if reason.is_empty() {
                    "host fetch failed".to_string()
                } else {
                    reason
                };
                self.parked_reads.remove(&fetch);
                self.engine.fetch_end(fetch, Err(reason));
            }
            Cmd::ReleaseFrag(token) => self.release_frag(token),
        }
        Vec::new()
    }

    /// Drop parked read-credit requests whose fetch the engine no longer tracks (a cancel
    /// tears its fetches down); otherwise `advance` would grant credit to a dead fetch.
    fn prune_parked_reads(&mut self) {
        let engine = &self.engine;
        self.parked_reads.retain(|&id, _| engine.has_fetch(id));
    }

    fn cancel_run(&mut self, query: Option<QueryId>) -> Vec<Event> {
        query
            .and_then(|q| self.finish(q, RunOutcome::Cancelled))
            .map(Event::Terminal)
            .into_iter()
            .collect()
    }

    // ---- poll ------------------------------------------------------------------------

    fn query_hint(&self) -> u32 {
        self.engine.active_query_id().map_or(0, |q| q.0)
    }

    /// Return the next record, advancing the engine by up to `budget` work units unless a
    /// record is already held by [`Session::peek_len`].
    pub fn poll(&mut self, budget: WorkBudget) -> PollRecord {
        self.discard_stale_held();
        let record = self.held.take().unwrap_or_else(|| self.advance(budget));
        match (&record.tag, &record.payload) {
            (_, Payload::Fetch { id, .. } | Payload::DecodeFetch { id, .. }) => {
                self.engine.ack_fetch(FetchId(*id));
            }
            (PollTag::NativeView | PollTag::GpuLayer, _) => {
                self.engine.ack_manifest();
                self.view = self.held_view.take();
            }
            (
                PollTag::NativeStrip,
                Payload::NativeStrip {
                    tile_id,
                    row_start,
                    row_count,
                    tile_w,
                    format,
                    token,
                    ..
                },
            ) => {
                if let Some(Frag::Strip(bytes)) = self.frags.get(token) {
                    let format = match format {
                        0 => rg_core::PixelFormat::Rgba8,
                        1 => rg_core::PixelFormat::F32,
                        _ => rg_core::PixelFormat::R32ui,
                    };
                    self.engine.ack_native_strip(
                        QueryId(record.query),
                        *tile_id,
                        *row_start,
                        *row_count,
                        *tile_w,
                        format,
                        bytes,
                    );
                }
            }
            (
                PollTag::NativeBandStrip,
                Payload::NativeStrip {
                    group,
                    tile_id,
                    row_start,
                    row_count,
                    token,
                    ..
                },
            ) => {
                if let Some(Frag::Strip(bytes)) = self.frags.get(token) {
                    self.engine.ack_band_strip(
                        QueryId(record.query),
                        *group,
                        *tile_id,
                        *row_start,
                        *row_count,
                        bytes,
                    );
                }
            }
            _ => {}
        }
        record
    }

    fn discard_stale_held(&mut self) {
        let Some(r) = &self.held else {
            return;
        };
        if let Payload::Fetch { id, .. }
        | Payload::DecodeFetch { id, .. }
        | Payload::ReadCredit { id, .. } = r.payload
            && !self.engine.has_fetch(FetchId(id))
        {
            self.held = None;
            self.decode_attachment = None;
            return;
        }
        let q = QueryId(r.query);
        let active = self.engine.active_query_id();
        // The run that produced the record was replaced, possibly by a replay under `q`.
        let restarted = self.held_incarnation != self.engine.run_incarnation();
        let stale = match r.tag {
            PollTag::NativeView | PollTag::GpuLayer => !self.engine.queued_manifest(q),
            PollTag::OverviewBegin
            | PollTag::OverviewBatchReady
            | PollTag::NativeStrip
            | PollTag::NativeBandStrip => active != Some(q) || restarted,
            // A finished or superseded query's pixels still belong to it (the host routes by
            // id); only a restart under the same id makes them pre-restart garbage.
            PollTag::Emit => restarted && active == Some(q),
            _ => false,
        };
        if stale {
            self.held_view = None;
            if let Some(PollRecord {
                payload: Payload::NativeStrip { token, .. } | Payload::Emit { token, .. },
                ..
            }) = self.held.take()
            {
                self.release_frag(FragToken(token));
            }
        }
    }

    /// Encoded byte length of the record the next [`Session::poll`] returns. The record is
    /// produced (advancing the engine with `budget`) at most once and held by the session
    /// until `poll` consumes it, so a host whose buffer is too small can grow it and retry
    /// without losing, replaying or skipping a record.
    pub fn peek_len(&mut self, budget: WorkBudget) -> usize {
        self.discard_stale_held();
        if self.held.is_none() {
            self.held = Some(self.advance(budget));
            self.held_incarnation = self.engine.run_incarnation();
        }
        #[cfg(any(feature = "zonal-stats", feature = "contours"))]
        {
            self.held.as_ref().map_or(0, PollRecord::encoded_len)
        }
        #[cfg(not(any(feature = "zonal-stats", feature = "contours")))]
        {
            self.held.as_ref().map_or(0, |r| r.encode().len())
        }
    }

    /// Advance the engine by up to `budget` work units.
    ///
    /// `Done` / `Failed` records are the terminal of their run; a `Done`/`Failed` for a run
    /// that is already terminal (for example a failure queued before a superseding submit)
    /// is dropped here so that no query ever reports two terminals. The drop spends this
    /// poll: a `Yield` is returned instead of polling again with a fresh full budget.
    fn advance(&mut self, budget: WorkBudget) -> PollRecord {
        self.prune_parked_reads();
        if let Some((id, bytes)) = self.parked_reads.iter().find_map(|(&id, &limit)| {
            let bytes = self.engine.read_credit(id, limit as usize) as u32;
            (bytes != 0).then_some((id, bytes))
        }) {
            self.parked_reads.remove(&id);
            return PollRecord {
                tag: PollTag::ReadCredit,
                query: self.query_hint(),
                payload: Payload::ReadCredit { id: id.0, bytes },
            };
        }
        self.decode_attachment = None;
        let action = self.engine.poll_held(budget);
        if matches!(action, Action::Yield) && self.engine.take_overview_begin() {
            return PollRecord {
                tag: PollTag::OverviewBegin,
                query: self.query_hint(),
                payload: Payload::None,
            };
        }
        if matches!(action, Action::Yield)
            && budget.0 > 0
            && let Some((seq, last, bytes)) = self.engine.overview_ready()
        {
            return PollRecord {
                tag: PollTag::OverviewBatchReady,
                query: self.query_hint(),
                payload: Payload::OverviewBatchReady { seq, last, bytes },
            };
        }
        let gpu_layer = matches!(action, Action::GpuLayer(_));
        match action {
            Action::ProvisionalStretch {
                query, p02, p98, ..
            } => PollRecord {
                tag: PollTag::ProvisionalStretch,
                query: query.0,
                payload: Payload::ProvisionalStretch { p02, p98 },
            },
            Action::Idle => PollRecord::idle(),
            // A dispatch-only poll never asks the host for analytics work.
            Action::Yield if budget.0 > 0 => match self.engine.resident_analytics_request() {
                Some(request) => PollRecord {
                    tag: PollTag::ResidentAnalytics,
                    query: self.query_hint(),
                    payload: match self.engine.analytics_address(request[0]) {
                        Some(address) => Payload::PageAnalytics { request, address },
                        None => Payload::ResidentAnalytics(request),
                    },
                },
                None => PollRecord {
                    tag: PollTag::Yield,
                    query: self.query_hint(),
                    payload: Payload::None,
                },
            },
            Action::Yield => PollRecord {
                tag: PollTag::Yield,
                query: self.query_hint(),
                payload: Payload::None,
            },
            Action::DecodeFetch {
                id,
                worker,
                epoch,
                desc,
                tables,
            } => {
                let len = desc.len() as u64;
                self.decode_attachment = Some(DecodeAttachment::Descriptor {
                    bytes: desc,
                    tables,
                });
                PollRecord {
                    tag: PollTag::DecodeFetch,
                    query: self.query_hint(),
                    payload: Payload::DecodeFetch {
                        worker,
                        epoch,
                        id: id.0,
                        len,
                    },
                }
            }
            Action::ExternalDecode {
                epoch,
                key,
                generation,
                spec,
                bytes,
            } => {
                let len = bytes.len() as u64;
                self.decode_attachment = Some(DecodeAttachment::Jpeg {
                    epoch,
                    key,
                    generation,
                    bytes,
                    spec,
                });
                PollRecord {
                    tag: PollTag::ExternalDecode,
                    query: self.query_hint(),
                    payload: Payload::ExternalDecode {
                        epoch,
                        key,
                        generation,
                        len,
                    },
                }
            }
            Action::ExtendDecode {
                worker,
                epoch,
                key,
                generation,
                stop_row,
            } => PollRecord {
                tag: PollTag::ExtendDecode,
                query: self.query_hint(),
                payload: Payload::ExtendDecode {
                    worker,
                    epoch,
                    key,
                    generation,
                    stop_row,
                },
            },
            Action::Fetch {
                class,
                id,
                source,
                object,
                offset,
                len,
            } => {
                let target = match self.engine.object_uri(source, object) {
                    Some(uri) => self.registry.resolve_object(source, uri),
                    None if object == rg_core::ObjectId::ROOT => Some(source),
                    None => None,
                };
                let Some(source) = target else {
                    self.engine
                        .fetch_end(id, Err("unsupported object target".into()));
                    return PollRecord {
                        tag: PollTag::Yield,
                        query: self.query_hint(),
                        payload: Payload::None,
                    };
                };
                PollRecord {
                    tag: if self.engine.fetch_mode(id) == Some(rg_core::FetchMode::Whole) {
                        PollTag::FetchWhole
                    } else {
                        PollTag::Fetch
                    },
                    query: self.query_hint(),
                    payload: Payload::Fetch {
                        class,
                        id: id.0,
                        source: source.0,
                        offset,
                        len,
                    },
                }
            }
            Action::Cancel { id } => {
                self.parked_reads.remove(&id);
                PollRecord {
                    tag: PollTag::CancelFetch,
                    query: self.query_hint(),
                    payload: Payload::CancelFetch { id: id.0 },
                }
            }
            Action::PlannedGeometry(_) => unreachable!("sessions enable the GPU residency ledger"),
            Action::NativeBandStrip {
                query,
                pool,
                tile,
                row_start,
                row_count,
                dtype,
                data,
                token,
            } => {
                let len = data.len() as u64;
                self.frags.insert(token.0, Frag::Strip(data));
                PollRecord {
                    tag: PollTag::NativeBandStrip,
                    query: query.0,
                    payload: Payload::NativeStrip {
                        group: pool,
                        tile_id: tile.tile_id,
                        ifd: u32::from(tile.primary_ifd),
                        tx: tile.tx,
                        ty: tile.ty,
                        row_start,
                        row_count,
                        tile_w: tile.valid_rect.width(),
                        tile_h: tile.valid_rect.height(),
                        format: dtype as u32,
                        token: token.0,
                        len,
                    },
                }
            }
            Action::GpuLayer(blob) | Action::NativeView(blob) => {
                let len = blob.len() as u64;
                let query = self.query_hint();
                self.held_view = Some((QueryId(query), blob));
                PollRecord {
                    tag: if gpu_layer {
                        PollTag::GpuLayer
                    } else {
                        PollTag::NativeView
                    },
                    query,
                    payload: Payload::NativeView { len },
                }
            }
            Action::Emit {
                query,
                rect,
                format,
                data,
                token,
            } => {
                let len = data.len() as u64;
                self.frags.insert(token.0, Frag::Pixels(data));
                PollRecord {
                    tag: PollTag::Emit,
                    query: query.0,
                    payload: Payload::Emit {
                        rect: [rect.x0, rect.y0, rect.width(), rect.height()],
                        format: format as u32,
                        token: token.0,
                        len,
                    },
                }
            }
            Action::NativeStrip {
                query,
                tile_id,
                ifd,
                tx,
                ty,
                row_start,
                row_count,
                tile_w,
                tile_h,
                format,
                data,
                token,
            } => {
                let len = data.len() as u64;
                self.frags.insert(token.0, Frag::Strip(data));
                PollRecord {
                    tag: PollTag::NativeStrip,
                    query: query.0,
                    payload: Payload::NativeStrip {
                        group: self.engine.strip_group(query, tile_id),
                        tile_id,
                        ifd: u32::from(ifd),
                        tx,
                        ty,
                        row_start,
                        row_count,
                        tile_w,
                        tile_h,
                        format: format as u32,
                        token: token.0,
                        len,
                    },
                }
            }
            Action::SeriesSample { query, sample } => PollRecord {
                query: query.0,
                tag: PollTag::SeriesSample,
                payload: Payload::SeriesSample(sample.to_array().map(f64::to_bits)),
            },
            Action::Done { query, stats } => {
                if !self.runs.get(&query).is_some_and(RunRecord::is_running) {
                    return self.stale_terminal_yield();
                }
                let summary = summarize(&stats);
                #[cfg(any(feature = "zonal-stats", feature = "contours"))]
                let mut stats = stats;
                #[cfg(any(feature = "zonal-stats", feature = "contours"))]
                if let Some(result) = stats.analysis.take() {
                    self.finish(query, RunOutcome::Done(Box::new(stats)));
                    return PollRecord::analysis(query, summary.counters, *result);
                }
                self.finish(query, RunOutcome::Done(Box::new(stats)));
                PollRecord {
                    tag: PollTag::Done,
                    query: query.0,
                    payload: Payload::Done(summary),
                }
            }
            Action::Failed { query, err } => {
                if !self.runs.get(&query).is_some_and(RunRecord::is_running) {
                    return self.stale_terminal_yield();
                }
                let code = err.poll_code();
                let message = err.to_string();
                self.finish(
                    query,
                    RunOutcome::Failed {
                        error: message.clone(),
                        code,
                    },
                );
                PollRecord {
                    tag: match code {
                        -2 => PollTag::GridMismatch,
                        -5 => PollTag::GpuBudget,
                        _ => PollTag::Failed,
                    },
                    query: query.0,
                    payload: Payload::Failed { message },
                }
            }
        }
    }

    /// Record returned in place of a dropped duplicate terminal.
    fn stale_terminal_yield(&self) -> PollRecord {
        PollRecord {
            tag: PollTag::Yield,
            query: self.query_hint(),
            payload: Payload::None,
        }
    }

    fn is_latest(&self, query: QueryId) -> bool {
        self.latest == Some(query)
    }

    // ---- buffers owned by the session -----------------------------------------------

    /// Take the attachment of the last delivered decode record before polling or peeking
    /// another record. A peek alone does not transfer ownership.
    pub fn take_decode_attachment(&mut self) -> Option<DecodeAttachment> {
        if self.held.is_some() {
            return None;
        }
        self.decode_attachment.take()
    }

    /// Bytes of an emitted fragment or strip until `Cmd::ReleaseFrag`.
    pub fn fragment(&self, token: FragToken) -> Option<&[u8]> {
        self.frags.get(&token.0).map(Frag::bytes)
    }

    /// Evaluate the installed GPU layer on one raw texel per binding. Word
    /// samples use native low bits. Results are packed R32UI per channel.
    pub fn eval_lane(&self, query: QueryId, samples: &[u32]) -> Option<Vec<u32>> {
        self.engine.eval_lane(query, samples)
    }

    /// Evaluate a texel from the delivered raw pages at the renderer's selected level.
    pub fn resident_lane(
        &self,
        query: QueryId,
        scene: u32,
        level: usize,
        x: u32,
        y: u32,
    ) -> Option<Vec<u32>> {
        self.engine.resident_lane(query, scene, level, x, y)
    }

    /// The delivered manifest, or the still-queued proposal for the requested query.
    /// An unconsumed proposal never replaces the delivered mailbox.
    pub fn view(&self, query: QueryId) -> &[u8] {
        // A peek may inspect the proposed manifest (e.g. to reject its sequence).
        // Keep the last delivered blob valid and hide a proposal immediately on rollback.
        if let Some((owner, blob)) = &self.held_view
            && *owner == query
            && self.engine.queued_manifest(query)
        {
            return blob;
        }
        match &self.view {
            Some((owner, blob)) if *owner == query => blob,
            _ => &[],
        }
    }

    // ---- read-only queries ----------------------------------------------------------

    pub fn arena_used(&self) -> usize {
        self.engine.arena_used()
    }

    pub fn arena_peak(&self) -> usize {
        self.engine.arena_peak()
    }

    pub fn observe_decode_us(&mut self, fetch: FetchId, bytes: u32, micros: f64) {
        self.engine.observe_decode_us(fetch, bytes, micros);
    }

    pub fn fetch_validator(&self, id: FetchId) -> Option<&str> {
        self.engine.fetch_validator(id)
    }

    pub fn fetch_is_metadata(&self, id: FetchId) -> bool {
        self.engine.fetch_is_metadata(id)
    }

    pub fn fetch_class(&self, id: FetchId) -> Option<rg_exec::FetchClass> {
        self.engine.has_fetch(id).then(|| {
            if self.engine.fetch_is_speculative(id) {
                rg_exec::FetchClass::Speculative
            } else {
                rg_exec::FetchClass::Foreground
            }
        })
    }

    pub fn foreground_bytes(&self, fetch: FetchId, len: usize) -> usize {
        self.engine.foreground_bytes(fetch, len)
    }

    pub fn network_estimate(&self, source: SourceId) -> Option<NetworkCost> {
        self.engine.network_estimate(source)
    }

    /// `[min_x, min_y, max_x, max_y, width, height]` of `source`'s footprint.
    pub fn source_bounds_3857(&self, source: SourceId) -> Option<[f64; 6]> {
        self.engine.source_bounds_3857(source).map(|b| b.to_array())
    }

    /// Query-local tile ids safe to retain when interrupting a partial native generation
    /// (empty unless `query` is the latest submitted query).
    pub fn completed_native_tiles(&self, query: QueryId) -> Vec<u32> {
        if !self.is_latest(query) {
            return Vec::new();
        }
        self.engine.completed_native_tiles().collect()
    }

    /// The live `NativeStats` counters in declaration order (`None` unless `query` is
    /// the latest submitted query).
    pub fn native_stats(&self, query: QueryId) -> Option<[u64; 13]> {
        if !self.is_latest(query) {
            return None;
        }
        let s = self.engine.native_stats();
        Some([
            s.warp_calls,
            s.warp_px,
            s.proj_points,
            s.tiles_visible,
            s.tiles_scheduled,
            s.strips,
            s.rows,
            s.mesh_verts,
            s.mesh_tris,
            s.max_err_micro_px,
            s.first_strip_bytes_seen,
            s.first_strip_block_len,
            s.missing_shards,
        ])
    }

    // ---- per-query results ----------------------------------------------------------

    fn stats(&self, query: QueryId) -> Option<&QueryStats> {
        match &self.runs.get(&query)?.state {
            RunState::Finished(RunOutcome::Done(stats)) => Some(stats),
            _ => None,
        }
    }

    /// The eight `rg_last_stats` counters of a completed `query`.
    pub fn counters(&self, query: QueryId) -> Option<[u64; 8]> {
        Some(summarize(self.stats(query)?).counters)
    }

    /// Early-stop counters of a completed `query`:
    /// `[early_stop_blocks, rows_saved, rows_decoded, fetches_cancelled, bytes_cancelled,
    /// partial_refetches]`.
    pub fn early_stop(&self, query: QueryId) -> Option<[u64; 6]> {
        let e = self.stats(query)?.early_stop;
        Some([
            u64::from(e.early_stop_blocks),
            e.rows_saved,
            e.rows_decoded,
            u64::from(e.fetches_cancelled),
            e.bytes_cancelled,
            u64::from(e.partial_refetches),
        ])
    }

    /// Host-clock milestones of a completed `query`:
    /// `[first_emit_ms, coarse_coverage_ms, complete_ms]`, NaN when unset.
    pub fn timeline(&self, query: QueryId) -> Option<[f64; 3]> {
        let t = self.stats(query)?.timeline;
        let ms = |v: Option<f64>| v.unwrap_or(f64::NAN);
        Some([
            ms(t.first_emit_ms),
            ms(t.coarse_coverage_ms),
            ms(t.complete_ms),
        ])
    }

    /// Resolved IFD chosen by the planner for a completed `query`.
    pub fn resolved_ifd(&self, query: QueryId) -> Option<u32> {
        Some(u32::from(self.stats(query)?.resolved_ifd))
    }

    /// Final histogram bins (saturated to `u32`) of a completed `query`.
    pub fn histogram(&self, query: QueryId) -> Option<Vec<u32>> {
        let h = self.stats(query)?.histogram.as_ref()?;
        Some(
            h.bins
                .iter()
                .map(|&b| b.min(u64::from(u32::MAX)) as u32)
                .collect(),
        )
    }

    /// Viewport sketch summary: `[valid, invalid, min, max, mean, stddev, p02, p50, p98, buckets]`.
    pub fn sketch_summary(&self, query: QueryId) -> Option<[f64; 10]> {
        let sketch = self.stats(query)?.sketch.as_ref()?;
        let observed = |v| {
            if sketch.valid_count() == 0 {
                f64::NAN
            } else {
                v
            }
        };
        let percentile = |q| sketch.quantile(q).map_or(f64::NAN, f64::from);
        Some([
            sketch.valid_count() as f64,
            sketch.invalid_count() as f64,
            observed(sketch.min_val),
            observed(sketch.max_val),
            observed(sketch.mean()),
            sketch.stddev(),
            percentile(0.02),
            percentile(0.5),
            percentile(0.98),
            sketch.bucket_count() as f64,
        ])
    }

    /// Re-bin the completed sketch into `out`. `false` if `query` has no sketch.
    pub fn sketch_rebin(&self, query: QueryId, vmin: f32, vmax: f32, out: &mut [u32]) -> bool {
        match self.stats(query).and_then(|s| s.sketch.as_ref()) {
            Some(sketch) => {
                sketch.rebin(vmin, vmax, out);
                true
            }
            None => false,
        }
    }
}

fn summarize(s: &QueryStats) -> DoneSummary {
    DoneSummary {
        key_first: [s.key_first_value_blocks_skipped, s.key_first_bytes_saved],
        series: s
            .series
            .as_ref()
            .map(|s| s.iter().map(|v| v.to_array().map(f64::to_bits)).collect()),
        counters: [
            s.bytes_ingested_metadata,
            s.bytes_ingested_blocks,
            s.total_planned_block_bytes,
            s.first_emit_at_block_bytes.unwrap_or(0),
            u64::from(s.units_emitted),
            u64::from(s.blocks_fetched),
            u64::from(s.http_block_fetches),
            s.peak_arena_bytes as u64,
        ],
        decode_paths: [
            s.decode_paths.native_jpeg,
            s.decode_paths.zune_jpeg,
            s.decode_paths.native_fallbacks,
        ],
        resolved_ifd: u32::from(s.resolved_ifd),
        histogram: s
            .histogram
            .as_ref()
            .map(|h| {
                h.bins
                    .iter()
                    .map(|&b| b.min(u64::from(u32::MAX)) as u32)
                    .collect()
            })
            .unwrap_or_default(),
    }
}

#[cfg(test)]
mod held_run_tests {
    //! Held-record run incarnation and parked read-credit lifetime. These reach into the
    //! session's private hold/park state, so they live beside it.
    use super::*;

    /// A running probe whose first record is a metadata GET for an unregistered source.
    fn probing() -> (Session, QueryId, FetchId) {
        let mut s = Session::new(SessionConfig::default());
        let q = s
            .command(Cmd::Submit(Submit::Probe { sources: vec![3] }))
            .iter()
            .find_map(|e| match e {
                Event::Submitted { query, .. } => Some(*query),
                _ => None,
            })
            .expect("probe submitted");
        let id = (0..16)
            .find_map(|_| match s.poll(WorkBudget::UNLIMITED).payload {
                Payload::Fetch { id, .. } => Some(id),
                _ => None,
            })
            .expect("metadata request");
        assert_eq!(s.engine.active_query_id(), Some(q));
        (s, q, FetchId(id))
    }

    fn strip(q: QueryId, token: u64) -> PollRecord {
        PollRecord {
            tag: PollTag::NativeStrip,
            query: q.0,
            payload: Payload::NativeStrip {
                group: 0,
                tile_id: 1,
                ifd: 0,
                tx: 0,
                ty: 0,
                row_start: 0,
                row_count: 1,
                tile_w: 1,
                tile_h: 1,
                format: 0,
                token,
                len: 0,
            },
        }
    }

    fn emit(q: QueryId, token: u64) -> PollRecord {
        PollRecord {
            tag: PollTag::Emit,
            query: q.0,
            payload: Payload::Emit {
                rect: [0, 0, 1, 1],
                format: 0,
                token,
                len: 0,
            },
        }
    }

    /// Hold `record` as if `peek_len` had produced it `runs_ago` engine runs earlier.
    fn hold(s: &mut Session, record: PollRecord, token: u64, runs_ago: u64) {
        s.frags.insert(token, Frag::Pixels(Vec::new()));
        s.held = Some(record);
        s.held_incarnation = s.engine.run_incarnation().wrapping_sub(runs_ago);
    }

    #[test]
    fn replay_under_the_same_query_id_discards_held_pre_restart_strips() {
        for (make, tag) in [
            (
                strip as fn(QueryId, u64) -> PollRecord,
                PollTag::NativeStrip,
            ),
            (emit, PollTag::Emit),
        ] {
            // Same run: the held record is delivered intact.
            let (mut s, q, _) = probing();
            hold(&mut s, make(q, 41), 41, 0);
            assert_eq!(s.poll(WorkBudget(0)).tag, tag);

            // The engine restarted `q` (same id) after the record was produced: the
            // pre-restart record and its fragment are dropped instead of delivered.
            let (mut s, q, _) = probing();
            hold(&mut s, make(q, 42), 42, 1);
            assert_eq!(s.peek_len(WorkBudget(0)), s.peek_len(WorkBudget(0)));
            assert!(!s.frags.contains_key(&42));
            assert_ne!(s.poll(WorkBudget(0)).tag, tag);
        }
    }

    #[test]
    fn a_new_query_keeps_a_held_emit_of_its_predecessor() {
        // Pixels of a different (superseded) query still belong to it: only a restart
        // under the same id invalidates them.
        let (mut s, q, _) = probing();
        hold(&mut s, emit(QueryId(q.0 + 1000), 7), 7, 1);
        assert_eq!(s.poll(WorkBudget(0)).tag, PollTag::Emit);
        assert!(s.frags.contains_key(&7));
    }

    #[test]
    fn engine_run_incarnation_advances_on_every_start() {
        let (mut s, _, _) = probing();
        let before = s.engine.run_incarnation();
        s.command(Cmd::Submit(Submit::Probe { sources: vec![4] }));
        assert_ne!(s.engine.run_incarnation(), before);
    }

    #[test]
    fn nonzero_read_credit_reply_clears_a_parked_read() {
        let (mut s, _, fetch) = probing();
        s.parked_reads.insert(fetch, 64);
        assert_eq!(
            s.command(Cmd::ReadCredit { fetch, limit: 64 }),
            [Event::Reply(Reply::ReadCredit(64))]
        );
        assert!(s.parked_reads.is_empty());
    }

    #[test]
    fn fetch_end_and_fetch_fail_clear_parked_reads() {
        for fail in [false, true] {
            let (mut s, _, fetch) = probing();
            s.parked_reads.insert(fetch, 64);
            if fail {
                s.command(Cmd::FetchFail {
                    fetch,
                    reason: String::new(),
                });
            } else {
                s.command(Cmd::FetchEnd { fetch, ok: false });
            }
            assert!(s.parked_reads.is_empty());
            // No credit is ever granted to the ended fetch.
            for _ in 0..8 {
                assert_ne!(s.poll(WorkBudget::UNLIMITED).tag, PollTag::ReadCredit);
            }
        }
    }

    #[test]
    fn cancel_clears_parked_reads_of_torn_down_fetches() {
        for cmd in [0, 1, 2] {
            let (mut s, q, fetch) = probing();
            let dead = FetchId(u64::MAX);
            assert!(!s.engine.has_fetch(dead));
            s.parked_reads.insert(fetch, 64);
            s.parked_reads.insert(dead, 64);
            s.command(match cmd {
                0 => Cmd::Cancel(q),
                1 => Cmd::CancelActive,
                _ => Cmd::SupersedeActive,
            });
            assert!(!s.parked_reads.contains_key(&dead));
            assert!(s.parked_reads.keys().all(|&id| s.engine.has_fetch(id)));
            for _ in 0..8 {
                let r = s.poll(WorkBudget::UNLIMITED);
                assert!(
                    !matches!(r.payload, Payload::ReadCredit { id, .. } if id == dead.0),
                    "credit granted to a cancelled fetch"
                );
            }
        }
    }

    #[test]
    fn dead_fetch_in_parked_reads_or_held_credit_never_emits_read_credit() {
        // 1) A dead/implicitly-discarded fetch sitting in `parked_reads` is pruned
        //    on advance and never receives `PollTag::ReadCredit`.
        let (mut s, _, live) = probing();
        let dead = FetchId(u64::MAX - 1);
        assert!(!s.engine.has_fetch(dead));
        s.parked_reads.insert(dead, 64);
        for _ in 0..4 {
            let r = s.poll(WorkBudget::UNLIMITED);
            assert!(
                !matches!(r.payload, Payload::ReadCredit { id, .. } if id == dead.0),
                "dead fetch must not receive ReadCredit"
            );
        }
        assert!(!s.parked_reads.contains_key(&dead));

        // 2) A held `Payload::ReadCredit` whose fetch dies before `poll` consumes it
        //    is discarded as stale instead of being delivered.
        s.held = Some(PollRecord {
            tag: PollTag::ReadCredit,
            query: 0,
            payload: Payload::ReadCredit {
                id: live.0,
                bytes: 64,
            },
        });
        s.command(Cmd::FetchFail {
            fetch: live,
            reason: "gone".into(),
        });
        assert!(!s.engine.has_fetch(live));
        let r = s.poll(WorkBudget::UNLIMITED);
        assert_ne!(
            r.tag,
            PollTag::ReadCredit,
            "held ReadCredit for dead fetch must be discarded"
        );
    }
}
