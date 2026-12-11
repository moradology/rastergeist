//! Scheduling of compressed speculative ranges and budgeted foreground replay.
use super::*;
use compressed::{CompressedStore, Governor};
use rg_plan::predict::{
    CameraForecast, NativePredictionGrid, adaptive_horizon_ms, lookahead_bytes,
    predict_future_blocks,
};

const INGEST_SLAB_BYTES: usize = 65536;
const SPAN_CAP: u64 = 256 << 10;

#[derive(Default)]
pub(super) struct Prefetch {
    pub store: CompressedStore,
    pub policy: PrefetchPolicy,
    pub governor: Governor,
    pub forecast: Option<CameraForecast>,
    planning_ratio: Option<f64>,
    pub predicted: BTreeMap<BlockKey, f64>,
    pub recent: BTreeMap<BlockKey, f64>,
    pub previous_view: BTreeMap<BlockKey, f64>,
    pub previous_complete: bool,
    pub current_complete: bool,
    pub decode_us: BTreeMap<u16, f64>,
    pub next_expiry: Option<f64>,
    pub(super) native: bool,
    pub(super) combined_grid: bool,
    pub(super) resident_delta: bool,
    // Exponentially weighted distribution of foreground wave sizes on this pool.
    waves: BTreeMap<u32, BTreeMap<usize, f64>>,
    mean_len: BTreeMap<u32, f64>,
    ranges: VecDeque<CoalescedRange>,
    cursor: PredictionCursor,
    native_grids: BTreeMap<usize, NativePredictionGrid>,
    combined_bindings: Vec<InputBinding>,
}

// Each tick visits a bounded number of scenes and projects at most eight
// input slots. A wide scene retains its common grid across successive ticks.
const BINDINGS_PER_TICK: usize = 8;
const GRID_CHECKS_PER_TICK: usize = 32;
#[derive(Default)]
struct PredictionCursor {
    group: usize,
    slot: usize,
}

impl PredictionCursor {
    fn batch(&mut self, groups: &[Vec<InputBinding>]) -> Vec<(usize, std::ops::Range<usize>)> {
        let mut batch = Vec::new();
        let mut remaining = BINDINGS_PER_TICK;
        for _ in 0..BINDINGS_PER_TICK {
            let Some(group) = groups.get(self.group) else {
                break;
            };
            let pending = group.len().saturating_sub(self.slot);
            if pending <= BINDINGS_PER_TICK && pending > remaining {
                break;
            }
            let count = pending.min(remaining);
            if count != 0 {
                batch.push((self.group, self.slot..self.slot + count));
                remaining -= count;
                self.slot += count;
            }
            if self.slot >= group.len() {
                self.group += 1;
                self.slot = 0;
            }
            if remaining == 0 {
                break;
            }
        }
        if self.group >= groups.len() {
            *self = Self::default();
        }
        batch
    }
}

impl Prefetch {
    pub(super) fn clear_ranges(&mut self) {
        self.ranges.clear();
    }

    pub(super) fn set_combined_bindings(&mut self, bindings: &[InputBinding]) {
        self.combined_bindings.clear();
        self.combined_bindings.extend_from_slice(bindings);
    }

    pub(super) fn reset_scene_predictions(&mut self) {
        self.cursor = PredictionCursor::default();
        self.native_grids.clear();
        self.combined_bindings.clear();
        self.ranges.clear();
        self.predicted.clear();
    }
}

impl Engine {
    pub fn set_prefetch(&mut self, policy: PrefetchPolicy) {
        if self.prefetch.policy == policy {
            return;
        }
        self.prefetch.policy = policy;
        self.install_tile_priority(None);
        self.prefetch.ranges.clear();
        self.prefetch.predicted.clear();
        if !self.prefetch.policy.enabled {
            self.set_forecast(None);
        }
        self.limit_speculative();
    }

    pub(super) fn prefetch_allowed(&self, source: SourceId) -> bool {
        self.prefetch.policy.enabled
            && self.draining_enabled
            && self.link.is_adaptive()
            && !self.prefetch.policy.source_opt_out.contains(&source)
    }

    /// Ratio of planning pixels to CSS pixels for this camera. Kinematic
    /// estimates and their telemetry always retain their CSS units.
    pub fn set_forecast_scale(&mut self, ratio: f64) {
        let scale = (ratio.is_finite() && ratio > 0.).then_some(ratio);
        if self.prefetch.planning_ratio != scale {
            self.prefetch.ranges.clear();
            self.prefetch.predicted.clear();
            self.prefetch.planning_ratio = scale;
            self.install_tile_priority(None);
        }
    }

    pub fn set_forecast(&mut self, forecast: Option<CameraForecast>) {
        let forecast = forecast.filter(|_| self.prefetch.policy.enabled && self.draining_enabled);
        if self.prefetch.forecast != forecast || forecast.is_none() {
            self.prefetch.forecast = forecast;
            self.install_tile_priority(None);
            self.prefetch.predicted.clear();
            self.prefetch.ranges.clear();
        }
    }

    pub fn prefetch_stats(&self) -> PrefetchStats {
        let mut stats = self.prefetch.governor.stats.clone();
        stats.compressed_bytes = self.prefetch.store.reserved;
        stats.compressed_budget = self.cfg.compressed_bytes as u64;
        stats.forecast = self.prefetch.forecast;
        stats
    }

    pub fn has_fetch(&self, id: FetchId) -> bool {
        self.fetches.contains_key(&id)
    }

    pub fn fetch_is_speculative(&self, id: FetchId) -> bool {
        self.fetches.get(&id).and_then(Fetch::owner) == Some(FetchOwner::Speculative)
    }

    pub(super) fn observe_wave(&mut self, spans: &[CoalescedRange]) {
        if !self.prefetch.policy.enabled {
            return;
        }
        let mut waves = BTreeMap::<u32, (usize, u64, usize)>::new();
        for span in spans {
            if let Some(o) = self.network.origin(span.source) {
                let w = waves.entry(o).or_default();
                w.0 += 1;
                for b in &span.blocks {
                    w.1 += u64::from(b.len);
                    w.2 += 1;
                }
            }
        }
        for (o, (count, bytes, blocks)) in waves {
            if self.prefetch.resident_delta {
                let histogram = self.prefetch.waves.entry(o).or_default();
                for weight in histogram.values_mut() {
                    *weight *= 0.875;
                }
                histogram.retain(|_, w| *w > 0.0001);
                *histogram.entry(count).or_default() += 1.;
            }
            self.prefetch
                .mean_len
                .insert(o, bytes as f64 / blocks.max(1) as f64);
        }
    }

    pub fn forecast_tick(&mut self) {
        let now = self.clock_ms.unwrap_or(0.0);
        self.expire_speculative(now);
        self.prefetch.governor.tick(now);
        self.limit_speculative();
        self.prefetch.ranges.clear();
        self.prefetch.predicted.clear();
        let Some(forecast) = self.prefetch.forecast else {
            return;
        };
        let Some((groups, _)) = self.last_rendered_layers.as_ref() else {
            return;
        };
        let groups = if self.prefetch.combined_grid {
            std::slice::from_ref(&self.prefetch.combined_bindings)
        } else {
            groups.as_slice()
        };
        let batch = self.prefetch.cursor.batch(groups);
        let throttled = self.prefetch_throttled();
        let mut caps = BTreeMap::new();
        let pool = |s| self.network.origin(s).unwrap_or(u32::MAX);
        let mut horizons = BTreeMap::new();
        for (group, slots) in &batch {
            for b in &groups[*group][slots.clone()] {
                let o = pool(b.source);
                let net = self.network.estimate(o);
                let mut horizon = adaptive_horizon_ms(
                    self.network.is_learned(o),
                    net.rtt_us,
                    net.throughput_bps,
                    self.prefetch.mean_len.get(&o).copied().unwrap_or(32_768.),
                    &forecast,
                );
                if throttled {
                    horizon = (horizon * 0.5).max(150.);
                }
                horizons.insert(o, horizon);
                caps.insert(o, lookahead_bytes(net.throughput_bps, horizon));
            }
        }
        let ratio = self.prefetch.planning_ratio.unwrap_or(1.0);
        let physical = CameraForecast {
            viewport_px: forecast
                .viewport_px
                .map(|n| (f64::from(n) * ratio).round().max(1.0) as u32),
            v: forecast.v.map(|v| v * ratio),
            sigma: forecast.sigma * ratio,
            ..forecast
        };
        let mut merged = BTreeMap::new();
        let enabled =
            self.prefetch.policy.enabled && self.draining_enabled && self.link.is_adaptive();
        let opt_out = &self.prefetch.policy.source_opt_out;
        let allow = |s| {
            if enabled
                && !opt_out.contains(&s)
                && !self.sources.needs_identity(s)
                && !self.zarr.contains(s)
            {
                u64::MAX
            } else {
                0
            }
        };
        let mut grid_work = GRID_CHECKS_PER_TICK;
        for (scene, slots) in batch {
            let group = &groups[scene];
            if !group[slots.clone()].iter().any(|i| allow(i.source) > 0) {
                continue;
            }
            let horizon = |s| horizons.get(&pool(s)).copied().unwrap_or(150.);
            let candidates = if self.prefetch.native {
                let paged = self.prefetch.combined_grid
                    || cfg!(target_arch = "wasm32")
                    || self.ledger_residency && self.residency.is_paged();
                let grid = self.prefetch.native_grids.entry(scene).or_default();
                if !grid.advance(self.sources.indices(), group, &mut grid_work) {
                    continue;
                }
                grid.predict(
                    self.sources.indices(),
                    group,
                    slots,
                    &physical,
                    horizon,
                    |_| false,
                    allow,
                    paged,
                )
            } else {
                predict_future_blocks(
                    self.sources.indices(),
                    &group[slots],
                    &physical,
                    horizon,
                    |_| false,
                    allow,
                )
            };
            for c in candidates {
                let (p, eta) = (c.p_use, c.eta_ms);
                let entry = merged.entry(c.block.key).or_insert(c);
                // Multiple layers can use a physical key. The earliest demand and
                // strongest forecast across the layers determine its priority.
                entry.p_use = entry.p_use.max(p);
                entry.eta_ms = entry.eta_ms.min(eta);
            }
        }
        let mut candidates: Vec<_> = merged.into_values().collect();
        candidates.sort_by(|a, b| {
            (b.p_use / b.eta_ms)
                .total_cmp(&(a.p_use / a.eta_ms))
                .then(a.block.key.cmp(&b.block.key))
        });
        let mut urgency = BTreeMap::new();
        let mut pools: BTreeMap<u32, Vec<CoalescedBlock>> = BTreeMap::new();
        for f in self
            .fetches
            .values()
            .filter(|f| f.owner() == Some(FetchOwner::Speculative))
        {
            if let Some(cap) = caps.get_mut(&pool(f.source)) {
                *cap = cap.saturating_sub(f.remaining_bytes());
            }
        }
        for c in candidates {
            let block = &c.block;
            let key = block.key;
            self.prefetch.predicted.insert(key, f64::from(c.p_use));
            if c.p_use < (if throttled { 0.65 } else { 0.5 })
                || self.blocks.contains_key(&key)
                || self.prefetch.store.entries.contains_key(&key)
                || self
                    .fetches
                    .values()
                    .any(|f| f.shares().iter().any(|s| s.block.key == key))
                || self
                    .query
                    .as_ref()
                    .and_then(|q| q.plan())
                    .is_some_and(|p| p.blocks.contains_key(&key))
            {
                continue;
            }
            let len = u64::from(block.compressed_len);
            let o = pool(key.source);
            let cap = caps.get_mut(&o).unwrap();
            if len == 0 || len > *cap || len > SPAN_CAP {
                continue;
            }
            *cap -= len;
            urgency.insert(key, c.p_use / c.eta_ms.max(1.));
            pools.entry(o).or_default().push(CoalescedBlock {
                key,
                object: block.object,
                offset: block.offset,
                len: block.compressed_len,
            });
        }
        self.prefetch.recent.retain(|k, t| {
            now - *t < 30_000.0
                && (self.blocks.contains_key(k) || self.prefetch.store.entries.contains_key(k))
        });
        self.prefetch.governor.stats.horizon_ms_by_origin = horizons;
        for (o, blocks) in pools {
            let network = self.network.estimate(o);
            // A full viewport moving to a different overview can need a whole
            // H1 wave, even when the last view used only one or two sockets.
            // Bound the body that a promotion can put in front of that wave.
            // The optimizer preserves indivisible blocks larger than this cap.
            let cold_level = !self.prefetch.resident_delta
                && matches!(network.transport, Transport::Http1 { .. })
                && blocks.iter().any(|b| {
                    let first = BlockKey {
                        block_idx: 0,
                        ..b.key
                    };
                    let last = BlockKey {
                        block_idx: u32::MAX,
                        ..b.key
                    };
                    self.prefetch.recent.range(first..=last).next().is_none()
                });
            let span_cap = if cold_level {
                SPAN_CAP.min(self.cfg.drain_policy.tiny_tail_bytes)
            } else {
                SPAN_CAP
            };
            let mut pending = 0;
            let mut count = 0;
            for f in self.fetches.values().filter(|f| pool(f.source) == o) {
                pending += f.remaining_bytes();
                count += 1;
            }
            // Keep the forecast's physical-byte cap exact. Bridging a hole could
            // also request bytes already covered by a live foreground GET.
            let mut spans =
                optimize_block_ranges(blocks, network, count, pending, span_cap, |_, a, b| a != b);
            spans.sort_by(|a, b| {
                let p = |s: &CoalescedRange| {
                    s.blocks.iter().map(|b| urgency[&b.key]).fold(0.0, f32::max)
                };
                p(b).total_cmp(&p(a))
            });
            self.prefetch.ranges.extend(spans);
        }
        self.refresh_tile_priority();
    }

    fn prefetch_throttled(&self) -> bool {
        self.prefetch.policy.throttled_ceiling
            || self.prefetch.governor.stats.state == GovernorState::Throttled
    }

    pub(super) fn dispatch_speculative(&mut self) -> Option<Action> {
        if self.query.as_ref().is_some_and(|q| {
            q.retry_target.is_none()
                || !q.codec_headers.queue.is_empty()
                || !q.codec_headers.inflight.is_empty()
        }) {
            return None;
        }
        if self.prefetch.ranges.is_empty()
            || self.prefetch.forecast.is_none()
            || !self.planned_ranges.is_empty()
            || self.fetches.dispatch_gated()
            || self.prefetch.governor.allowance() == 0
            || self.prefetch_throttled()
                && self
                    .fetches
                    .values()
                    .any(|f| f.owner() == Some(FetchOwner::Speculative))
        {
            return None;
        }
        // A single parked transfer per pool bounds foreground contention to one
        // receive window. Opening its successor during a foreground body would
        // spend another window before the first foreground wave completed.
        if self.fetches.values().any(|f| !f.is_background()) {
            return None;
        }
        let budget = self.budget();
        let index = self.prefetch.ranges.iter().position(|r| {
            let o = self.network.origin(r.source);
            let reserve = o
                .and_then(|o| self.prefetch.waves.get(&o))
                .and_then(|waves| {
                    let mut threshold = 0.95 * waves.values().sum::<f64>();
                    waves.iter().find_map(|(&size, weight)| {
                        threshold -= weight;
                        (threshold <= 0.).then_some(size)
                    })
                })
                .unwrap_or(1);
            let physical = match o.map(|o| self.network.estimate(o).transport) {
                Some(Transport::Http1 { connections }) => reserve < connections,
                _ => true,
            };
            let live = self
                .fetches
                .values()
                .filter(|f| {
                    f.owner() == Some(FetchOwner::Speculative) && self.network.origin(f.source) == o
                })
                .count();
            // Multiplexed origins can overlap low-priority handshakes. On H1
            // each body can occupy a socket through cancellation and reconnect.
            let concurrency = if o
                .is_some_and(|o| self.network.estimate(o).transport == Transport::Multiplexed)
            {
                self.cfg.max_inflight_fetches
            } else {
                1
            };
            physical
                && live < concurrency
                && self.prefetch_allowed(r.source)
                && budget.speculative_fits(o, reserve)
        })?;
        let span = self.prefetch.ranges.remove(index)?;
        let needed: u64 = span.blocks.iter().map(|b| u64::from(b.len)).sum();
        if needed > self.prefetch.governor.allowance()
            || needed > self.cfg.compressed_bytes as u64
            || span.blocks.iter().any(|b| {
                self.blocks.contains_key(&b.key)
                    || self.prefetch.store.entries.contains_key(&b.key)
                    || self
                        .fetches
                        .values()
                        .any(|f| f.shares().iter().any(|s| s.block.key == b.key))
            })
        {
            return None;
        }
        while self.prefetch.store.reserved + needed > self.cfg.compressed_bytes as u64 {
            let k = self
                .prefetch
                .store
                .eviction_candidate(|k, e| self.score_bucket(k, e.block.len as usize, false))?;
            self.remove_compressed(k);
        }
        if needed > self.prefetch.governor.allowance() {
            return None;
        }
        let id = self.alloc_fetch_id();
        for b in &span.blocks {
            let p = self.prefetch.predicted[&b.key];
            self.tick += 1;
            self.prefetch.store.reserve(
                *b,
                id,
                CompressedOrigin::Speculative,
                p,
                self.clock_ms.unwrap_or(0.0),
                self.tick,
            );
            self.prefetch.governor.issue(u64::from(b.len), p);
        }
        self.prefetch
            .next_expiry
            .get_or_insert(self.clock_ms.unwrap_or(0.0) + 30_000.0);
        self.fetches.insert(
            id,
            Fetch::blocks(
                span.source,
                span.start..span.end,
                span.blocks,
                FetchOwner::Speculative,
                self.initial_drain_policy(span.source),
            ),
        );
        Some(Action::Fetch {
            class: FetchClass::Speculative,
            object: span.object,
            id,
            source: span.source,
            offset: span.start,
            len: span.end - span.start,
        })
    }

    /// Only whole foreground shares can be replayed. Speculative entries
    /// keep their reservations so tee pressure never resolves a prediction.
    pub(super) fn reserve_foreground_tees(&mut self, id: FetchId, fetch: &Fetch) {
        if !self.cfg.demotion_tee
            || self.prefetch.forecast.is_none()
            || !self.prefetch_allowed(fetch.source)
            || self.zarr.contains(fetch.source)
        {
            return;
        }
        let budget = self.cfg.compressed_bytes as u64;
        for share in fetch.shares() {
            let b = share.block;
            let len = u64::from(b.len);
            if len == 0
                || len > budget
                || b.offset < fetch.range.start
                || share.end() > fetch.range.end
                || self.prefetch.store.entries.contains_key(&b.key)
                || !self.blocks.get(&b.key).is_some_and(|cb| {
                    matches!(cb.state, BlockState::Decoding { .. })
                        && !(cb.state.spec().compression == cogzilla_codec::Compression::Jpeg
                            && self.external_jpeg_enabled(b.key))
                })
            {
                continue;
            }
            while self.prefetch.store.reserved > budget - len {
                let oldest = self
                    .prefetch
                    .store
                    .entries
                    .iter()
                    .filter(|(_, e)| {
                        e.origin == CompressedOrigin::Tee
                            && e.producer.is_none()
                            && e.replay.is_none()
                    })
                    .min_by_key(|(key, e)| (e.touched, **key))
                    .map(|(&k, _)| k);
                let Some(key) = oldest else { break };
                self.remove_compressed(key);
            }
            if self.prefetch.store.reserved <= budget - len {
                self.tick += 1;
                self.prefetch.store.reserve(
                    b,
                    id,
                    CompressedOrigin::Tee,
                    0.,
                    self.clock_ms.unwrap_or_default(),
                    self.tick,
                );
            }
        }
    }

    fn resolve_compressed(&mut self, key: BlockKey, hit: bool) {
        if let Some(e) = self.prefetch.store.entries.get_mut(&key)
            && !e.resolved
            && e.origin == CompressedOrigin::Speculative
        {
            e.resolved = true;
            self.prefetch.governor.resolve(
                u64::from(e.block.len),
                e.p_use,
                hit,
                self.clock_ms.unwrap_or(0.0),
                self.prefetch.policy.min_hit_rate,
            );
        }
    }

    pub(super) fn remove_compressed(&mut self, key: BlockKey) {
        self.resolve_compressed(key, false);
        if let Some(e) = self.prefetch.store.entries.remove(&key) {
            self.prefetch.store.reserved -= u64::from(e.block.len);
        }
    }

    pub(super) fn expire_speculative(&mut self, now: f64) {
        if !self.prefetch.next_expiry.is_some_and(|t| now >= t) {
            return;
        }
        for k in self.prefetch.store.expired(now) {
            let producer = self.prefetch.store.entries.get(&k).and_then(|e| e.producer);
            if let Some(id) = producer {
                if self.fetch_is_speculative(id) {
                    self.discard_fetch(id, true);
                }
            } else {
                self.remove_compressed(k);
            }
        }
        self.prefetch.next_expiry = self
            .prefetch
            .store
            .entries
            .values()
            .filter(|e| !e.resolved)
            .map(|e| (e.issued_ms + 30_000.0).max(now + 100.))
            .min_by(f64::total_cmp);
        self.limit_speculative();
    }

    pub(super) fn limit_speculative(&mut self) {
        let cancel: Vec<_> = self
            .fetches
            .iter()
            .filter(|(_, f)| {
                f.owner() == Some(FetchOwner::Speculative)
                    && (!self.prefetch_allowed(f.source)
                        || self.prefetch.governor.stats.state == GovernorState::Disabled)
            })
            .map(|(&id, _)| id)
            .collect();
        for id in cancel {
            self.discard_fetch(id, true);
        }
        if self.prefetch.governor.stats.state == GovernorState::Disabled {
            // Discard outstanding predictions from the failed probation window;
            // re-entry starts with its own byte allowance and observations.
            let stale: Vec<_> = self
                .prefetch
                .store
                .entries
                .iter()
                .filter(|(_, e)| !e.resolved && e.producer.is_none())
                .map(|(&k, _)| k)
                .collect();
            for key in stale {
                self.remove_compressed(key);
            }
        }
    }

    pub(super) fn subscribe_compressed(&mut self, b: CoalescedBlock, generation: u32) -> bool {
        if !self.prefetch_allowed(b.key.source)
            || self.query.as_ref().is_none_or(|q| q.retry_target.is_none())
        {
            return false;
        }
        let store = &self.prefetch.store;
        let Some(e) = store.entries.get(&b.key) else {
            return false;
        };
        if !e.can_subscribe(self.prefetch.forecast.is_some()) {
            return false;
        }
        if e.block.offset != b.offset
            || e.block.len != b.len
            || e.block.object != b.object
            || e.validator_epoch != store.epoch(b.key.source)
        {
            return false;
        }
        if e.bytes.len() != b.len as usize {
            let Some(id) = e.producer else { return false };
            if !self.fetches.promote(id, b.key, generation) {
                return false;
            }
            self.prefetch.governor.stats.promoted_blocks += 1;
            self.prefetch.governor.stats.promoted_bytes_saved += e.bytes.len() as u64;
        }
        self.resolve_compressed(b.key, true);
        let e = self.prefetch.store.entries.get_mut(&b.key).unwrap();
        e.touched = self.tick;
        e.replay = Some((generation, 0));
        self.query.as_mut().unwrap().warmup = Warmup::Warm;
        true
    }

    /// All incoming suffixes append to the same reserved buffer while a promoted
    /// decoder catches up. A fast network callback can never overtake its prefix.
    pub(super) fn append_compressed(
        &mut self,
        id: FetchId,
        slice: &rg_transport::BlockSlice,
        chunk: &[u8],
    ) -> bool {
        let Some(e) = self
            .prefetch
            .store
            .entries
            .get_mut(&slice.key)
            .filter(|e| e.producer == Some(id))
        else {
            return false;
        };
        debug_assert_eq!(slice.offset, e.block.offset + e.bytes.len() as u64);
        e.bytes.extend_from_slice(&chunk[slice.range.clone()]);
        // A tee also feeds the original foreground decoder on this callback.
        e.origin == CompressedOrigin::Speculative
    }

    pub(super) fn producer_ended(&mut self, id: FetchId, fetch: &Fetch, accepted_eof: bool) {
        for share in fetch.shares() {
            let k = share.block.key;
            if let Some(e) = self.prefetch.store.entries.get_mut(&k)
                && e.producer == Some(id)
            {
                e.producer = None;
                // A cancelled tail may follow a complete share whose foreground
                // decoder still owes replay work. Its bytes remain valid.
                if e.bytes.len() != e.block.len as usize
                    || e.origin == CompressedOrigin::Tee && !accepted_eof
                {
                    self.remove_compressed(k);
                }
            }
        }
    }

    /// Feed at most one slab per poll, also respecting row-ring backpressure.
    pub(super) fn replay_slab(&mut self, budget: u64) -> Result<bool, ExecError> {
        if budget == 0 {
            return Ok(false);
        }
        let Some((key, generation, start, end, last)) =
            self.prefetch.store.entries.iter().find_map(|(&k, e)| {
                let (generation, start) = e.replay?;
                let available = e.bytes.len().saturating_sub(start);
                if available == 0 {
                    return None;
                }
                let credit = self
                    .blocks
                    .get(&k)
                    .and_then(|b| b.state.row_window())
                    .map_or(INGEST_SLAB_BYTES, |(r, d)| {
                        if d.window_full() {
                            0
                        } else {
                            r.pending.capacity() - r.pending.len()
                        }
                    });
                let take = available
                    .min(credit)
                    .min(INGEST_SLAB_BYTES)
                    .min(budget.min(usize::MAX as u64) as usize);
                (take > 0).then_some((
                    k,
                    generation,
                    start,
                    start + take,
                    start + take == e.block.len as usize,
                ))
            })
        else {
            return Ok(false);
        };
        if self.blocks.get(&key).is_some_and(|b| {
            b.generation == generation && matches!(b.state, BlockState::Decoding { .. })
        }) {
            let slab = self.prefetch.store.entries[&key].bytes[start..end].to_vec();
            let advanced = match self.decode_block_chunk(key, &slab, last) {
                Ok(advanced) => advanced,
                Err(err) => {
                    // Reset all derived rows before a foreground refetch. The original
                    // query id and output contract survive the bad cached stream.
                    self.remove_compressed(key);
                    if self.restart_after_speculation(key.source, false) {
                        return Ok(true);
                    }
                    return Err(err.into());
                }
            };
            if advanced {
                self.notify_watermark_advanced(key);
            }
        }
        let streaming = self.blocks.get(&key).is_some_and(|b| {
            b.generation == generation && matches!(b.state, BlockState::Decoding { .. })
        });
        if let Some(e) = self.prefetch.store.entries.get_mut(&key) {
            e.replay = (!last && streaming).then_some((generation, end));
        }
        Ok(true)
    }

    /// Re-run a foreground request against fresh bytes under its original id.
    /// A validator change additionally invalidates metadata and both cache tiers.
    pub(super) fn restart_after_speculation(&mut self, source: SourceId, changed: bool) -> bool {
        let retry = self.query.as_ref().and_then(|q| {
            if !q.inputs.iter().any(|b| b.source == source) {
                return None;
            }
            Some((
                q.id,
                q.inputs.clone(),
                q.program.clone(),
                q.output.clone(),
                q.resample,
                q.retry_target.clone()?,
            ))
        });
        if let Some((id, inputs, program, output, resample, mut target)) = retry {
            if changed {
                match &mut target {
                    Target::Native { have, .. } | Target::Camera { have, .. } => have.clear(),
                    Target::Mosaic { have, pixels, .. } => {
                        have.retain(|bindings, _| !bindings.iter().any(|b| b.source == source));
                        pixels
                            .opaque
                            .retain(|bindings, _| !bindings.iter().any(|b| b.source == source));
                    }
                    _ => {}
                }
            }
            let calibration = self.take_replay_calibration(&target);
            self.finish_query(QueryExit::Cancelled);
            if changed {
                self.sources.remove(source);
            }
            self.invalidate_source_state(source);
            self.start_query_with_id(id, inputs, program, output, resample, target, calibration);
            true
        } else {
            if changed {
                self.sources.remove(source);
                self.invalidate_source_state(source);
                if self
                    .query
                    .as_ref()
                    .is_some_and(|q| q.inputs.iter().any(|b| b.source == source))
                {
                    self.sources.want_parse(source);
                }
            }
            false
        }
    }

    /// Drop foreground copies on a validator mismatch. If the active query
    /// was still decoding one, invalidate all of its partial output and retry.
    pub(super) fn invalidate_stale_tees(&mut self, source: SourceId) -> bool {
        let mut replaying = false;
        self.prefetch.store.entries.retain(|k, e| {
            if k.source != source || e.origin != CompressedOrigin::Tee {
                return true;
            }
            replaying |= e.replay.is_some();
            self.prefetch.store.reserved -= u64::from(e.block.len);
            false
        });
        replaying
    }

    pub(super) fn clear_source_prefetch(&mut self, source: SourceId) {
        self.install_tile_priority(None);
        let keys: Vec<_> = self
            .prefetch
            .store
            .entries
            .keys()
            .filter(|k| k.source == source)
            .copied()
            .collect();
        for k in keys {
            self.remove_compressed(k);
        }
        *self.prefetch.store.epochs.entry(source).or_default() += 1;
        self.prefetch.native_grids.clear();
        self.prefetch.cursor = PredictionCursor::default();
        self.prefetch.ranges.clear();
        self.prefetch.predicted.clear();
        self.prefetch.recent.retain(|k, _| k.source != source);
        self.prefetch
            .previous_view
            .retain(|k, _| k.source != source);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreground_pending_prices_only_shared_until_prefix() {
        let mut engine = Engine::new(Config::default());
        let source = SourceId(1);
        let origin = 7;
        engine.set_transport(source, origin, Transport::Multiplexed);

        let prefix: u32 = 4 * 1024;
        let suffix: u32 = 200 * 1024;
        let b0 = CoalescedBlock {
            object: rg_core::ObjectId::ROOT,
            key: BlockKey {
                source,
                ifd: 0,
                block_idx: 0,
            },
            offset: 0,
            len: prefix,
        };
        let b1 = CoalescedBlock {
            object: rg_core::ObjectId::ROOT,
            key: BlockKey {
                source,
                ifd: 0,
                block_idx: 1,
            },
            offset: u64::from(prefix),
            len: suffix,
        };
        let id = FetchId(1);
        engine.fetches.insert(
            id,
            Fetch::blocks(
                source,
                0..u64::from(prefix + suffix),
                vec![b0, b1],
                FetchOwner::Speculative,
                DrainPolicy::MULTIPLEXED,
            )
            .issued(),
        );
        // Unpromoted speculative fetch contributes nothing to foreground pending.
        assert_eq!(engine.foreground_pending(origin), (0, 0));

        // Promoting only the 4 KiB prefix sets SharedUntil(4096).
        assert!(engine.fetches.promote(id, b0.key, 1));
        assert_eq!(engine.foreground_pending(origin), (1, u64::from(prefix)));

        // After 3 KiB arrive, only 1 KiB of foreground prefix remains (not 201 KiB).
        let chunk1 = vec![0u8; 3 * 1024];
        engine
            .fetches
            .ingest(id, &chunk1, false, |k| (*k == b0.key).then_some(1))
            .unwrap();
        assert_eq!(engine.foreground_pending(origin), (1, 1024));

        // Once the cursor reaches live_end (4 KiB), the foreground prefix has
        // 0 remaining bytes and after reassignment the 200 KiB compressed suffix
        // reverts to Speculative, contributing (0, 0) to foreground pending.
        let chunk2 = vec![0u8; 1024];
        engine
            .fetches
            .ingest(id, &chunk2, false, |k| (*k == b0.key).then_some(1))
            .unwrap();
        assert_eq!(engine.foreground_pending(origin).1, 0);
        engine.fetches.reassign(id, None);
        assert_eq!(engine.foreground_pending(origin), (0, 0));
    }
}
