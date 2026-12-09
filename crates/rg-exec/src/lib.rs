//! Sans-IO deterministic streaming execution engine with fixed byte-budgeted arena,
//! atomic consumer-side admission, streaming HTTP range coalescing, Belady's MIN eviction,
//! dual output ports (display + deterministic histogram), `cogzilla-proj` reprojection,
//! and monotone row-watermark readiness.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cogzilla_proj::CrsModel;
use cogzilla_tiff::{CogIndex, SparseParseResult};
use rg_core::{BlockKey, FetchId, FragToken, QueryId, SourceId, WorkBudget};
use rg_expr::{Expr, Program};
use rg_format::{FormatError, SparseCogParser};
use rg_kernel::{Frame, Histogram};
use rg_plan::{CoalescedRange, InputBinding, PlanError};

mod admit;
mod api;
mod arena;
mod dispatch;
mod execute;
mod ingest;
mod plan_stage;
mod query;
mod submit;

pub use api::*;
use arena::{BlockState, CachedBlock};
use dispatch::FetchKind;
use query::{ActiveQuery, MosaicReady, QueryProgram, StagedView, Target, enqueue_ready};

mod coverage;
use coverage::{MosaicFrontier, ValidityCache};
mod first_paint;
use first_paint::SplitBlock;

mod inspect;
pub use inspect::{
    MERCATOR_CAP, MERCATOR_MAX_LAT, PointInspection, SourceBounds3857, footprint_3857,
};

mod native;
use native::{HistogramCache, NativeHistogram, SceneSlots, TileAnalytics};
mod network;
mod retention;
pub use native::{NativeQuerySpec, NativeRgbQuerySpec, NativeStats, StripData};
pub use retention::DrainPolicy;
use retention::RangeUse;
pub use rg_geo::{Camera3857, MosaicResidency, MosaicScene};
pub use rg_plan::{NativeTileSpec, NetworkCost, Transport};

/// Deterministic, sans-IO streaming raster execution engine.
pub struct Engine {
    cfg: Config,
    network: network::Network,
    fixed_coalescing: bool,
    split_block: Option<SplitBlock>,
    native_gpu_bytes: u64,
    next_query_id: u32,
    next_fetch_id: u64,
    next_frag_token: u64,
    tick: u64,

    /// Engine-wide metadata cache & sparse parsers.
    sources: BTreeMap<SourceId, CogIndex>,
    level_boundaries: BTreeMap<SourceId, Vec<u64>>,
    validators: BTreeMap<SourceId, String>,
    meta_parsers: BTreeMap<SourceId, SparseCogParser>,
    pending_meta_sources: BTreeSet<SourceId>,

    /// Engine-wide decoded block cache + arena accounting + reusable buffer pools.
    blocks: BTreeMap<BlockKey, CachedBlock>,
    /// Blocks that reached their row horizon during the current ingest. Their remaining
    /// bytes are dropped from every range that carries them (see `retire_stopped_blocks`).
    stopped_blocks: Vec<BlockKey>,
    /// Host-supplied monotonic clock for `QueryStats::timeline`.
    clock_ms: Option<f64>,
    arena_used: usize,
    arena_peak: usize,
    unreleased_frags: BTreeMap<FragToken, usize>,
    block_buf_pool: Vec<Vec<u8>>,
    frag_buf_pool: Vec<Vec<u8>>,
    pool_bytes: usize,

    /// Active fetches & pending actions.
    fetches: BTreeMap<FetchId, FetchKind>,
    pending_meta_ranges: VecDeque<(SourceId, u64, u64)>,
    planned_ranges: VecDeque<CoalescedRange>,
    drain: Option<FetchId>,
    draining_enabled: bool,
    pending_actions: VecDeque<Action>,

    /// Active query.
    query: Option<ActiveQuery>,
    native_stats: NativeStats,
    histogram_cache: HistogramCache,
    /// Validity of fully streamed mosaic textures, for later coverage proofs.
    validity: ValidityCache,

    /// Reusable L1-resident SIMD VM frame + on-the-fly reprojection coordinate scratch.
    frame: Frame,
    warp_u_scratch: Vec<f32>,
    warp_v_scratch: Vec<f32>,

    /// Inputs + program of the last non-probe submission, kept after completion for
    /// `inspect_point_3857`, plus lazily built per-source CRS models.
    /// Painter-ordered binding groups (one for a single layer), bottom to top.
    inspect_ctx: Option<(Vec<Vec<InputBinding>>, QueryProgram)>,
    identity_program: Program,
    crs_cache: BTreeMap<SourceId, Option<CrsModel>>,
}

impl Engine {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            network: network::Network::default(),
            fixed_coalescing: false,
            split_block: None,
            native_gpu_bytes: rg_plan::DEFAULT_GPU_BYTES,
            next_query_id: 1,
            next_fetch_id: 1,
            next_frag_token: 1,
            tick: 0,
            sources: BTreeMap::new(),
            level_boundaries: BTreeMap::new(),
            validators: BTreeMap::new(),
            meta_parsers: BTreeMap::new(),
            pending_meta_sources: BTreeSet::new(),
            blocks: BTreeMap::new(),
            stopped_blocks: Vec::new(),
            clock_ms: None,
            arena_used: 0,
            arena_peak: 0,
            unreleased_frags: BTreeMap::new(),
            block_buf_pool: Vec::new(),
            frag_buf_pool: Vec::new(),
            pool_bytes: 0,
            fetches: BTreeMap::new(),
            pending_meta_ranges: VecDeque::new(),
            planned_ranges: VecDeque::new(),
            drain: None,
            draining_enabled: true,
            pending_actions: VecDeque::new(),
            query: None,
            native_stats: NativeStats::default(),
            histogram_cache: HistogramCache::default(),
            validity: ValidityCache::default(),
            frame: Frame::new(),
            warp_u_scratch: Vec::new(),
            warp_v_scratch: Vec::new(),
            inspect_ctx: None,
            identity_program: Program::compile(&Expr::band(0)).expect("b0 compiles"),
            crs_cache: BTreeMap::new(),
        }
    }

    pub fn arena_used(&self) -> usize {
        self.arena_used
    }

    pub fn arena_peak(&self) -> usize {
        self.arena_peak
    }

    pub fn set_budget(&mut self, arena_bytes: usize, streaming_band_rows: u32) {
        self.cfg.arena_bytes = arena_bytes;
        self.cfg.streaming_band_rows = streaming_band_rows.max(1);
        let empty = BTreeSet::new();
        if !self.evict_for(0, usize::MAX, &empty) {
            if let Some(q) = self.query.as_mut() {
                q.failed = Some(
                    PlanError::BudgetInfeasible {
                        needed: self.arena_used,
                        budget: arena_bytes,
                    }
                    .into(),
                );
            }
        }
    }

    pub fn set_native_gpu_budget(&mut self, bytes: u64) {
        self.native_gpu_bytes = bytes;
    }

    /// Live counters, retained through completion and reset at the next submission.
    pub fn native_stats(&self) -> &NativeStats {
        &self.native_stats
    }

    /// Host monotonic clock in milliseconds. Stamps `QueryStats::timeline`; the engine
    /// itself never reads time, so scheduling stays deterministic. Non-finite values are ignored.
    pub fn set_clock_ms(&mut self, now_ms: f64) {
        if now_ms.is_finite() {
            self.clock_ms = Some(now_ms);
        }
    }

    /// Host-clock milliseconds since `start`, when the host supplies a clock.
    fn since(clock: Option<f64>, start: Option<f64>) -> Option<f64> {
        Some((clock? - start?).max(0.0))
    }

    /// `poll(WorkBudget(0))`: queued actions, a built manifest and already
    /// planned ranges only. Returns `Yield` while CPU work (metadata parsing,
    /// planning steps, admission, decoding) is deferred to a budgeted poll.
    fn dispatch_only(&mut self) -> Action {
        if let Some(blob) = self.query.as_mut().and_then(|q| q.pending_view.take()) {
            return Action::NativeView(blob);
        }
        if self.query.as_ref().is_some_and(|q| q.plan.is_some()) {
            self.isolate_first_paint();
            if let Some(act) = self.dispatch_range() {
                self.pending_actions.push_back(act);
            }
            if let Some(act) = self.pending_actions.pop_front() {
                return act;
            }
        }
        Action::Yield
    }

    /// Advance the sans-IO state machine by up to `budget` deterministic work units.
    /// Planning is incremental: while a query's plan is staged, each poll
    /// performs one bounded planning step and returns `Yield` (or `NativeView`).
    pub fn poll(&mut self, budget: WorkBudget) -> Action {
        if let Some(q) = self.query.as_mut() {
            if let Some(err) = q.failed.take() {
                let qid = q.id;
                self.teardown_active_query();
                return Action::Failed { query: qid, err };
            }
        }
        if let Some(act) = self.pending_actions.pop_front() {
            return act;
        }
        if self.query.is_none() {
            return Action::Idle;
        }
        // A zero budget is a dispatch-only poll for a host whose frame slice is
        // spent: hand out a manifest that is already built or the next range
        // that admission already planned, but never parse, plan, admit or decode.
        if budget.0 == 0 {
            return self.dispatch_only();
        }

        // Phase 1: Sans-IO sparse metadata discovery.
        if !self.pending_meta_sources.is_empty() {
            let sources: Vec<SourceId> = self.pending_meta_sources.iter().copied().collect();
            for source in sources {
                if self.sources.contains_key(&source) {
                    self.pending_meta_sources.remove(&source);
                    continue;
                }
                if self.pending_meta_ranges.iter().any(|r| r.0 == source)
                    || self.fetches.values().any(|f| f.source() == source)
                {
                    continue;
                }
                let budget = self.cfg.header_probe_bytes;
                let probe = self
                    .query
                    .as_ref()
                    .and_then(|q| q.mosaic_slots.as_ref())
                    .map_or(budget, |s| s.probe_bytes(source, budget));
                let Some(parser) = self.meta_parsers.get_mut(&source) else {
                    continue;
                };
                match parser.poll_parse(probe) {
                    Ok(SparseParseResult::Complete(index)) => {
                        self.crs_cache.remove(&source);
                        self.sources.insert(source, *index);
                        self.meta_parsers.remove(&source);
                        self.pending_meta_sources.remove(&source);
                    }
                    Ok(SparseParseResult::NeedsRanges(ranges)) => {
                        self.pending_meta_sources.remove(&source);
                        for (start, end) in ranges {
                            let len = end.saturating_sub(start);
                            if len == 0 {
                                continue;
                            }
                            self.pending_meta_ranges.push_back((source, start, len));
                        }
                    }
                    Err(e) => {
                        let qid = self.query.as_ref().unwrap().id;
                        self.teardown_active_query();
                        return Action::Failed {
                            query: qid,
                            err: ExecError::Format(e),
                        };
                    }
                }
            }
        }

        if !self.pending_meta_ranges.is_empty() {
            if let Some(idx) =
                self.fair_position(self.pending_meta_ranges.iter().map(|r| r.0).collect())
            {
                let (source, offset, len) = self.pending_meta_ranges.remove(idx).unwrap();
                self.preempt_drain_for(source);
                let id = self.alloc_fetch_id();
                self.fetches.insert(
                    id,
                    FetchKind::Metadata {
                        source,
                        offset,
                        len,
                        buf: Vec::with_capacity(len as usize),
                    },
                );
                self.pending_actions.push_back(Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                });
                return self.pending_actions.pop_front().unwrap();
            }
            return Action::Idle;
        }

        if self
            .fetches
            .values()
            .any(|f| matches!(f, FetchKind::Metadata { .. }))
        {
            return Action::Idle;
        }

        // Phase 2: Build static bipartite Plan (aligned or reprojected). Staged
        // (mosaic / analytics) planning advances one bounded step at a time,
        // each charged to the budget in native pixels like decoding. A newly
        // published manifest is returned before any further planning.
        let mut remaining = budget.0;
        while self
            .query
            .as_ref()
            .is_some_and(|q| q.plan.is_none() && q.pending_view.is_none())
        {
            let cost = self.prepare_plan();
            if let Some(q) = self.query.as_mut()
                && let Some(err) = q.failed.take()
            {
                let query = q.id;
                self.teardown_active_query();
                return Action::Failed { query, err };
            }
            if self.query.as_ref().is_some_and(|q| q.plan.is_some()) {
                self.reconcile_ranges();
                break;
            }
            remaining = remaining.saturating_sub(cost.max(1));
            if remaining == 0 {
                break;
            }
        }
        if let Some(blob) = self.query.as_mut().and_then(|q| q.pending_view.take()) {
            return Action::NativeView(blob);
        }
        // The budget ran out mid-plan; the host polls again for the next step.
        if self.query.as_ref().is_some_and(|q| q.plan.is_none()) {
            return Action::Yield;
        }

        loop {
            // Phase 3: Atomic consumer-side admission + streaming range coalescing.
            if let Err(err) = self.admit_units() {
                let query = self.query.as_ref().unwrap().id;
                self.teardown_active_query();
                return Action::Failed { query, err };
            }
            self.isolate_first_paint();
            // Admission or dispatch may preempt the speculative drain. Hand its Cancel
            // to the host before the GET that needs the freed connection.
            if let Some(act) = self.dispatch_range() {
                self.pending_actions.push_back(act);
            }
            if let Some(act) = self.pending_actions.pop_front() {
                return act;
            }
            // The network is occupied or waiting for headers. Use the CPU budget now.
            if remaining == 0 {
                break;
            }
            match self.execute_next_ready_unit(&mut remaining) {
                // A histogram-only unit consumed budget without emitting an
                // output. Admission and completion still run on this poll.
                Some(Action::Yield) => continue,
                Some(action) => return action,
                None => break,
            }
        }

        let has_ready = self
            .query
            .as_ref()
            .is_some_and(|q| !q.ready_queue.is_empty());
        if remaining == 0 && has_ready {
            return Action::Yield;
        }
        if budget.0 == 0 {
            return Action::Idle;
        }

        // The host reduces its resident expression words in bounded strips when
        // physical I/O and display work yield. Full cached tile reductions bypass this.
        if self.resident_analytics_request().is_some() {
            return Action::Yield;
        }

        // Phase 4: Completion and deterministic histogram reduction.
        let is_done = self.query.as_ref().is_some_and(|q| {
            q.plan
                .as_ref()
                .is_some_and(|p| q.resolved_units() == p.units.len())
        });
        if is_done
            && self.planned_ranges.is_empty()
            && self.fetches.values().all(FetchKind::is_background)
        {
            let mut q = self.query.take().unwrap();
            q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
            let histogram = q
                .output
                .histogram
                .map(|(lo, hi, bins)| Histogram::new(lo, hi, bins));
            if let Some(native) = q.native_hist {
                let mut merged = TileAnalytics {
                    histogram,
                    ..Default::default()
                };
                native.finish(&mut self.histogram_cache, &mut merged);
                q.stats.histogram = merged.histogram;
                q.stats.sketch = Some(merged.sketch);
            } else if let Some(mut merged) = histogram {
                for partial in q.hist_partials.values() {
                    merged.merge(partial);
                }
                q.stats.histogram = Some(merged);
            }
            self.reset_block_uses();
            q.stats.native = self.native_stats;
            q.stats.timeline.complete_ms = Self::since(self.clock_ms, q.submitted_ms);
            return Action::Done {
                query: q.id,
                stats: q.stats,
            };
        }

        Action::Idle
    }

    fn alloc_fetch_id(&mut self) -> FetchId {
        let id = FetchId(self.next_fetch_id);
        self.next_fetch_id += 1;
        id
    }

    fn alloc_frag_token(&mut self) -> FragToken {
        let tok = FragToken(self.next_frag_token);
        self.next_frag_token += 1;
        tok
    }
}
