//! Scheduling of compressed speculative ranges and budgeted foreground replay.
use super::*;
use compressed::{CompressedStore, Governor};
use rg_plan::predict::{
    CameraForecast, NativePredictionGrid, adaptive_horizon_ms, lookahead_bytes,
    predict_future_blocks,
};

const INGEST_SLAB_BYTES: usize = 65536;
const SPAN_CAP: u64 = 256 << 10;

/// One slab of a compressed entry to feed its decoder: `bytes[start..end]`,
/// with `last` set when it completes the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReplaySlab {
    pub key: BlockKey,
    pub generation: u32,
    pub start: usize,
    pub end: usize,
    pub last: bool,
}

/// Why a compressed entry leaves the store, and so how its prediction resolves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RemovalCause {
    /// Displaced before use by budget pressure: an unresolved prediction is a miss.
    Evicted,
    /// Outlived its speculative TTL unused: an unresolved prediction is a miss.
    Expired,
    /// Torn down by a cancellation (governor disable, `CancelAll`, source
    /// invalidation, producer ended early, failed stream). The prediction was
    /// never tested: its pending bytes are refunded without a hit or a miss.
    Cancelled,
}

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
    pub decode_us: [Option<f64>; rg_format::BlockEncoding::COST_CLASSES],
    pub next_expiry: Option<f64>,
    pub(super) native: bool,
    pub(super) combined_grid: bool,
    pub(super) resident_delta: bool,
    // Exponentially weighted distribution of foreground wave sizes on this pool.
    waves: BTreeMap<u32, BTreeMap<usize, f64>>,
    mean_len: BTreeMap<u32, f64>,
    pub(super) ranges: VecDeque<CoalescedRange>,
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
        // Resolve stale predictions while they still belong to the disabled window.
        self.limit_speculative();
        self.prefetch.governor.tick(now);
        self.prefetch.ranges.clear();
        self.prefetch.predicted.clear();
        let Some(forecast) = self.prefetch.forecast else {
            return;
        };
        // Forecast over the view being planned (it is what the camera moves
        // over), falling back to the last published one.
        let Some(Rendered { groups, .. }) = self
            .query
            .as_ref()
            .and_then(|q| q.rendered.as_ref())
            .or(self.last_rendered.as_ref())
        else {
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
                && !self.zarr.discovering(s)
                && matches!(self.sources.index(s), Some(SourceIndex::Tiff(_)))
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
        // No fetch starts or ends while candidates are admitted: collect the
        // in-flight block keys once, and only if a candidate gets that far.
        let mut in_flight: Option<BTreeSet<BlockKey>> = None;
        for c in candidates {
            let block = &c.block;
            let key = block.key;
            self.prefetch.predicted.insert(key, f64::from(c.p_use));
            if c.p_use < (if throttled { 0.65 } else { 0.5 })
                || self.blocks.contains_key(&key)
                || self.prefetch.store.entries().contains_key(&key)
                || in_flight
                    .get_or_insert_with(|| {
                        self.fetches
                            .values()
                            .flat_map(|f| f.shares().iter().map(|s| s.block.key))
                            .collect()
                    })
                    .contains(&key)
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
                && (self.blocks.contains_key(k) || self.prefetch.store.entries().contains_key(k))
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
                optimize_block_ranges(blocks, network, count, pending, span_cap, |_, _, a, b| {
                    a != b
                });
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
        let span = &self.prefetch.ranges[index];
        let needed: u64 = span.blocks.iter().map(|b| u64::from(b.len)).sum();
        // A span that can never fit, or whose blocks are already cached or in
        // flight, is dropped without touching the cache.
        if needed > self.cfg.compressed_bytes as u64
            || span.blocks.iter().any(|b| {
                self.blocks.contains_key(&b.key)
                    || self.prefetch.store.entries().contains_key(&b.key)
                    || self
                        .fetches
                        .values()
                        .any(|f| f.shares().iter().any(|s| s.block.key == b.key))
            })
        {
            self.prefetch.ranges.remove(index);
            return None;
        }
        // Preflight: pick the eviction victims and check the evictable charge and
        // the post-eviction allowance before evicting anything or dropping the
        // span. A span that does not fit yet stays queued.
        let victims = self.speculative_victims(needed)?;
        let refund: u64 = victims
            .iter()
            .filter_map(|k| self.prefetch.store.entries().get(k))
            .filter(|e| !e.resolved && e.origin == CompressedOrigin::Speculative)
            .map(|e| u64::from(e.block.len))
            .sum();
        if needed > self.prefetch.governor.allowance_after_refund(refund) {
            return None;
        }
        let span = self.prefetch.ranges.remove(index)?;
        for k in victims {
            self.remove_compressed(k, RemovalCause::Evicted);
        }
        // Scoring the evicted predictions can still disable the governor.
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
            || self.is_zarr(fetch.source)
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
                || self.prefetch.store.entries().contains_key(&b.key)
                || !self.blocks.get(&b.key).is_some_and(|cb| {
                    matches!(cb.state, BlockState::Decoding { .. })
                        && !(cb.state.spec().encoding.is_jpeg()
                            && self.external_jpeg_enabled(b.key))
                })
            {
                continue;
            }
            while self.prefetch.store.reserved > budget - len {
                let oldest = self
                    .prefetch
                    .store
                    .entries()
                    .iter()
                    .filter(|(_, e)| {
                        e.origin != CompressedOrigin::Speculative
                            && e.producer.is_none()
                            && e.replay().is_none()
                    })
                    .min_by_key(|(key, e)| (e.touched, **key))
                    .map(|(&k, _)| k);
                let Some(key) = oldest else { break };
                self.remove_compressed(key, RemovalCause::Evicted);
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

    /// Entries to evict, in eviction order, so `needed` more bytes fit the
    /// compressed budget; `None` when the evictable charge is insufficient.
    fn speculative_victims(&self, needed: u64) -> Option<Vec<BlockKey>> {
        let budget = self.cfg.compressed_bytes as u64;
        let mut excess = (self.prefetch.store.reserved + needed).saturating_sub(budget);
        if excess == 0 {
            return Some(Vec::new());
        }
        let mut victims = Vec::new();
        let order = self
            .prefetch
            .store
            .eviction_order(|k, e| self.score_bucket(k, e.block.len as usize, false));
        for (key, charge) in order {
            victims.push(key);
            excess = excess.saturating_sub(charge);
            if excess == 0 {
                return Some(victims);
            }
        }
        None
    }

    fn resolve_compressed(&mut self, key: BlockKey, hit: bool) {
        if let Some(e) = self.prefetch.store.entry_mut(&key)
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

    /// Retire an unresolved prediction without scoring it: the prediction was
    /// cancelled, not proven wrong.
    fn refund_compressed(&mut self, key: BlockKey) {
        if let Some(e) = self.prefetch.store.entry_mut(&key)
            && !e.resolved
            && e.origin == CompressedOrigin::Speculative
        {
            e.resolved = true;
            self.prefetch.governor.refund(u64::from(e.block.len));
        }
    }

    pub(super) fn remove_compressed(&mut self, key: BlockKey, cause: RemovalCause) {
        match cause {
            RemovalCause::Evicted | RemovalCause::Expired => self.resolve_compressed(key, false),
            RemovalCause::Cancelled => self.refund_compressed(key),
        }
        self.prefetch.store.remove(&key);
    }

    pub(super) fn expire_speculative(&mut self, now: f64) {
        if !self.prefetch.next_expiry.is_some_and(|t| now >= t) {
            return;
        }
        let expired = self.prefetch.store.expired(now);
        // Resolve every expired entry as a miss BEFORE cancelling any shared
        // speculative producer so incomplete siblings sharing a GET are all
        // scored as expired misses rather than refunded as cancelled.
        for &k in &expired {
            self.resolve_compressed(k, false);
        }
        for k in expired {
            let producer = self
                .prefetch
                .store
                .entries()
                .get(&k)
                .and_then(|e| e.producer);
            if let Some(id) = producer {
                if self.fetch_is_speculative(id) {
                    self.discard_fetch(id, true);
                }
            } else {
                self.remove_compressed(k, RemovalCause::Expired);
            }
        }
        self.prefetch.next_expiry = self
            .prefetch
            .store
            .entries()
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
                .entries()
                .iter()
                .filter(|(_, e)| !e.resolved && e.producer.is_none())
                .map(|(&k, _)| k)
                .collect();
            for key in stale {
                self.remove_compressed(key, RemovalCause::Cancelled);
            }
            // Also retire unresolved prediction accounting on entries whose
            // producer was promoted to foreground, without disturbing the fetch.
            // Cancelled predictions are refunded, never scored as misses.
            let unresolved: Vec<_> = self
                .prefetch
                .store
                .entries()
                .iter()
                .filter(|(_, e)| !e.resolved)
                .map(|(&k, _)| k)
                .collect();
            for key in unresolved {
                self.refund_compressed(key);
            }
        }
    }

    pub(super) fn subscribe_compressed(&mut self, b: CoalescedBlock, generation: u32) -> bool {
        let Some(e) = self.prefetch.store.matching(b) else {
            return false;
        };
        if !e.can_subscribe(self.prefetch.forecast.is_some())
            || (e.origin != CompressedOrigin::Probe
                && (!self.prefetch_allowed(b.key.source)
                    || self.query.as_ref().is_none_or(|q| q.retry_target.is_none())))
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
        self.prefetch.store.entry_mut(&b.key).unwrap().touched = self.tick;
        self.prefetch
            .store
            .set_replay(&b.key, Some((generation, 0)));
        self.query.as_mut().unwrap().warmup = Warmup::Warm;
        true
    }

    /// Trim only after coalescing so a boundary tile and its neighbours
    /// still share one GET. Aliased ranges must keep all their input bytes.
    pub(super) fn reuse_probe_prefix(&mut self, span: &mut CoalescedRange) {
        let Some(b) = span.blocks.first() else { return };
        let Some(e) = self.prefetch.store.matching(*b) else {
            return;
        };
        if e.origin != CompressedOrigin::Probe
            || span.start != b.offset
            || e.bytes.len() >= b.len as usize
        {
            return;
        }
        let end = b.offset + e.bytes.len() as u64;
        if span.blocks.iter().skip(1).any(|other| other.offset < end) {
            return;
        }
        let generation = self.blocks[&b.key].generation;
        self.prefetch.store.entry_mut(&b.key).unwrap().touched = self.tick;
        self.prefetch
            .store
            .set_replay(&b.key, Some((generation, 0)));
        span.start = end;
        self.query.as_mut().unwrap().warmup = Warmup::Warm;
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
            .entry_mut(&slice.key)
            .filter(|e| e.producer == Some(id))
        else {
            return false;
        };
        debug_assert_eq!(slice.offset, e.block.offset + e.bytes.len() as u64);
        e.bytes_mut().extend_from_slice(&chunk[slice.range.clone()]);
        // A tee also feeds the original foreground decoder on this callback.
        e.origin == CompressedOrigin::Speculative
    }

    pub(super) fn producer_ended(&mut self, id: FetchId, fetch: &Fetch, accepted_eof: bool) {
        for share in fetch.shares() {
            let k = share.block.key;
            if let Some(e) = self.prefetch.store.entry_mut(&k)
                && e.producer == Some(id)
            {
                e.producer = None;
                // A cancelled tail may follow a complete share whose foreground
                // decoder still owes replay work. Its bytes remain valid.
                if e.bytes.len() != e.block.len as usize
                    || e.origin == CompressedOrigin::Tee && !accepted_eof
                {
                    self.remove_compressed(k, RemovalCause::Cancelled);
                }
            }
        }
    }

    /// The first replaying entry, in key order, with bytes its decoder can
    /// accept within `budget`. Only replaying entries are visited, so a poll
    /// with no active replay costs nothing however large the store is.
    pub(super) fn next_replay(&self, budget: u64) -> Option<ReplaySlab> {
        self.prefetch.store.replaying().find_map(|(key, e)| {
            let (generation, start) = e.replay()?;
            let available = e.bytes.len().saturating_sub(start);
            if available == 0 {
                return None;
            }
            let credit = self
                .blocks
                .get(&key)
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
            (take > 0).then_some(ReplaySlab {
                key,
                generation,
                start,
                end: start + take,
                last: start + take == e.block.len as usize,
            })
        })
    }

    /// Feed at most one slab per poll, also respecting row-ring backpressure.
    pub(super) fn replay_slab(&mut self, budget: u64) -> Result<bool, ExecError> {
        if budget == 0 {
            return Ok(false);
        }
        #[cfg(test)]
        let next = if self.reference_scans {
            self.next_replay_reference(budget)
        } else {
            self.next_replay(budget)
        };
        #[cfg(not(test))]
        let next = self.next_replay(budget);
        let Some(ReplaySlab {
            key,
            generation,
            start,
            end,
            last,
        }) = next
        else {
            return Ok(false);
        };
        if self.blocks.get(&key).is_some_and(|b| {
            b.generation == generation && matches!(b.state, BlockState::Decoding { .. })
        }) {
            // Share the entry's buffer for the duration of the decode: the
            // decoder mutates the engine, but never needs a copy of the slab.
            let bytes = std::sync::Arc::clone(&self.prefetch.store.entries()[&key].bytes);
            let advanced = match self.decode_block_chunk(key, &bytes[start..end], last) {
                Ok(advanced) => advanced,
                Err(err) => {
                    // Reset all derived rows before a foreground refetch. The original
                    // query id and output contract survive the bad cached stream.
                    let probe =
                        self.prefetch.store.entries()[&key].origin == CompressedOrigin::Probe;
                    self.remove_compressed(key, RemovalCause::Cancelled);
                    if !probe
                        && self.restart_after_speculation(ReplayCause::SpeculativeStreamFailed {
                            source: key.source,
                            key: Some(key),
                        })
                    {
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
        if let Some(e) = self.prefetch.store.entries().get(&key) {
            let prefix_done = e.origin == CompressedOrigin::Probe && end == e.bytes.len();
            let replay = (!last && !prefix_done && streaming).then_some((generation, end));
            self.prefetch.store.set_replay(&key, replay);
        }
        Ok(true)
    }

    /// Re-run a foreground request against fresh bytes under its original id.
    /// A validator change additionally invalidates metadata and both cache tiers.
    pub(super) fn restart_after_speculation(&mut self, cause: ReplayCause) -> bool {
        debug_assert!(matches!(
            cause,
            ReplayCause::SpeculativeValidatorChanged { .. }
                | ReplayCause::SpeculativeStreamFailed { .. }
        ));
        self.replay_active_query(cause).unwrap_or(false)
    }

    /// Same-revision cleanup for a failed speculative stream: drop the failed
    /// key's compressed entry and its partially decoded block. Settled blocks,
    /// remote JPEG tables and GPU residency for the source stay valid.
    pub(super) fn drop_failed_stream(&mut self, key: Option<BlockKey>) {
        let Some(key) = key else {
            return;
        };
        if self.prefetch.store.entries().contains_key(&key) {
            self.remove_compressed(key, RemovalCause::Cancelled);
        }
        if self.residency(&key) == Some(Residency::Streaming) {
            self.forget_block(key);
        }
    }

    /// Drop foreground copies on a validator mismatch. If the active query
    /// was still decoding one, invalidate all of its partial output and retry.
    pub(super) fn invalidate_stale_foreground(&mut self, source: SourceId) -> bool {
        let stale: Vec<_> = self
            .prefetch
            .store
            .entries()
            .iter()
            .filter(|(k, e)| k.source == source && e.origin != CompressedOrigin::Speculative)
            .map(|(&k, _)| k)
            .collect();
        let mut replaying = false;
        for key in stale {
            if let Some(e) = self.prefetch.store.remove(&key) {
                replaying |= e.replay().is_some();
            }
        }
        replaying
    }

    pub(super) fn clear_source_prefetch(&mut self, source: SourceId) {
        self.install_tile_priority(None);
        self.remove_source_compressed(source);
        *self.prefetch.store.epochs.entry(source).or_default() += 1;
        self.prefetch.native_grids.clear();
        self.prefetch.cursor = PredictionCursor::default();
        self.prefetch.ranges.clear();
        self.prefetch.predicted.clear();
    }

    pub(super) fn evict_source_prefetch(&mut self, source: SourceId) {
        self.remove_source_compressed(source);
        self.prefetch.store.epochs.remove(&source);
        self.prefetch.ranges.retain(|r| r.source != source);
        self.prefetch.predicted.retain(|k, _| k.source != source);
    }

    fn remove_source_compressed(&mut self, source: SourceId) {
        let keys: Vec<_> = self
            .prefetch
            .store
            .entries()
            .range(sources::source_blocks(source))
            .map(|(&key, _)| key)
            .collect();
        for k in keys {
            self.remove_compressed(k, RemovalCause::Cancelled);
        }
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
