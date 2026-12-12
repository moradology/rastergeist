//! Reservations cover a block's full compressed length from dispatch to eviction.
//! In-flight and replaying entries are pinned, including their unwritten suffix.
use super::*;
use rg_plan::predict::CameraForecast;

pub const MAX_PENDING: u64 = 4 << 20;
const SPEC_TTL_MS: f64 = 30_000.0;

#[derive(Clone, Debug, PartialEq)]
pub struct PrefetchPolicy {
    pub enabled: bool,
    pub throttled_ceiling: bool,
    pub source_opt_out: BTreeSet<SourceId>,
    pub min_hit_rate: f64,
}

impl Default for PrefetchPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            throttled_ceiling: false,
            source_opt_out: BTreeSet::new(),
            min_hit_rate: 0.4,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GovernorState {
    #[default]
    Probation,
    Active,
    Throttled,
    Disabled,
}

#[derive(Debug, Default, Clone)]
pub struct PrefetchStats {
    pub state: GovernorState,
    pub issued_bytes: u64,
    pub issued_blocks: u64,
    pub hit_bytes: u64,
    pub hit_blocks: u64,
    pub miss_bytes: u64,
    pub pending_bytes: u64,
    pub promoted_blocks: u64,
    pub promoted_bytes_saved: u64,
    pub superseded_blocks: u64,
    pub preemptions: u64,
    pub compressed_bytes: u64,
    pub compressed_budget: u64,
    pub predicted_hit_rate: f64,
    pub hit_rate: f64,
    pub brier: f64,
    pub horizon_ms_by_origin: BTreeMap<u32, f64>,
    pub forecast: Option<CameraForecast>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressedOrigin {
    Speculative,
    Tee,
}

pub(super) struct Entry {
    pub bytes: Vec<u8>,
    pub block: CoalescedBlock,
    pub validator_epoch: u64,
    pub origin: CompressedOrigin,
    pub p_use: f64,
    pub resolved: bool,
    pub producer: Option<FetchId>,
    pub touched: u64,
    pub last_query: Option<QueryId>,
    pub issued_ms: f64,
}

impl Entry {
    /// A speculative range supports promotion while its producer runs. A tee
    /// is private to its foreground decoder until the entire GET passed EOF.
    pub fn can_subscribe(&self, allow_prediction: bool) -> bool {
        match self.origin {
            CompressedOrigin::Speculative => allow_prediction,
            CompressedOrigin::Tee => {
                self.producer.is_none() && self.bytes.len() == self.block.len as usize
            }
        }
    }
}

/// Recent demand for foreground copies, including misses. Keep only keys,
/// never compressed payloads. A sliding window ages out former hot spots.
#[derive(Default)]
pub(super) struct DemandHistory {
    consecutive_replays: usize,
    capped: bool,
    recency: Option<(SourceId, usize)>,
    recent: VecDeque<BlockKey>,
    counts: BTreeMap<BlockKey, usize>,
}

impl DemandHistory {
    fn advance(&mut self) {
        if let Some((source, left)) = self.recency {
            self.recency = (left > 1).then_some((source, left - 1));
        }
    }

    fn prefer_recent(&self, source: SourceId) -> bool {
        self.recency.is_some_and(|(s, _)| s == source)
    }

    pub fn miss(&mut self, key: BlockKey, residents: usize) {
        self.advance();
        let seen = self.frequency(&key);
        let recent = seen > 0 && self.recent.iter().rev().take(residents).any(|&k| k == key);
        let retracing = residents > 1 && self.consecutive_replays >= residents && seen == 1;
        self.consecutive_replays = 0;
        self.capped = false;
        if recent || retracing {
            self.cap_frequencies();
            // A rapid refetch indicates that frequency displaced a
            // useful neighbor. Favor recency for this source until the
            // history window turns over or another source needs it.
            self.recency = Some((key.source, Self::window(residents)));
        }
        self.record(key, residents);
    }

    pub fn replay(&mut self, key: BlockKey, residents: usize) {
        self.advance();
        // Two cachefuls of uninterrupted hits indicate that demand fits.
        // Drop the frequency bias until pressure resumes, so a new working
        // set can replace a formerly hot loop in a single pass.
        // The number of residents can shrink or grow mid-streak. Cap
        // once when we cross the current threshold, even if it moved.
        if self.capped {
            return;
        }
        self.consecutive_replays = self.consecutive_replays.saturating_add(1);
        let threshold = residents.saturating_mul(2);
        if self.consecutive_replays >= threshold {
            self.capped = true;
            self.cap_frequencies();
        } else if self.counts.len() >= residents
            && let Some(i) = self
                .recent
                .iter()
                .rev()
                .take(residents.saturating_sub(1))
                .position(|&k| k == key)
        {
            // Overlapping views can demand the same block on every frame.
            // Move the recent observation instead of amplifying its vote.
            self.recent.remove(self.recent.len() - 1 - i);
            self.recent.push_back(key);
        } else {
            self.record(key, residents);
        }
    }

    fn cap_frequencies(&mut self) {
        // Retain only the latest observation of each key. A returning
        // block gets credit without pinning an entire former viewport.
        self.recent.retain(|key| {
            let count = self.counts.get_mut(key).unwrap();
            if *count == 1 {
                return true;
            }
            *count -= 1;
            false
        });
    }

    fn window(residents: usize) -> usize {
        // Sample roughly ten cache turnovers, with a hard metadata ceiling.
        residents.max(1).saturating_mul(10).min(4096)
    }

    fn record(&mut self, key: BlockKey, residents: usize) {
        let window = Self::window(residents);
        self.trim(window - 1);
        self.recent.push_back(key);
        *self.counts.entry(key).or_default() += 1;
    }

    fn trim(&mut self, limit: usize) {
        while self.recent.len() > limit {
            let old = self.recent.pop_front().unwrap();
            let count = self.counts.get_mut(&old).unwrap();
            *count -= 1;
            if *count == 0 {
                self.counts.remove(&old);
            }
        }
    }

    pub fn frequency(&self, key: &BlockKey) -> usize {
        self.counts.get(key).copied().unwrap_or_default()
    }

    pub fn forget(&mut self, source: SourceId) {
        if self.prefer_recent(source) {
            self.recency = None;
        }
        self.consecutive_replays = 0;
        self.capped = false;
        self.recent.retain(|k| k.source != source);
        self.counts.retain(|k, _| k.source != source);
    }
}

#[derive(Default)]
pub(super) struct CompressedStore {
    pub demand: DemandHistory,
    pub tees: usize,
    pub entries: BTreeMap<BlockKey, Entry>,
    /// Only active subscribers, in deterministic block order. Polling and
    /// cancellation must not scan every retained block on every frame.
    pub replays: BTreeMap<BlockKey, (u32, usize)>, // decoder generation, byte cursor
    pub reserved: u64,
    pub epochs: BTreeMap<SourceId, u64>,
}

impl CompressedStore {
    pub fn epoch(&self, source: SourceId) -> u64 {
        self.epochs.get(&source).copied().unwrap_or(0)
    }
    pub fn reserve(
        &mut self,
        block: CoalescedBlock,
        producer: FetchId,
        origin: CompressedOrigin,
        p_use: f64,
        now: f64,
        tick: u64,
    ) {
        let epoch = self.epoch(block.key.source);
        let previous = self.entries.insert(
            block.key,
            Entry {
                bytes: Vec::with_capacity(block.len as usize),
                block,
                validator_epoch: epoch,
                origin,
                p_use,
                resolved: origin == CompressedOrigin::Tee,
                producer: Some(producer),
                touched: tick,
                last_query: None,
                issued_ms: now,
            },
        );
        debug_assert!(previous.is_none());
        self.tees += usize::from(origin == CompressedOrigin::Tee);
        self.reserved += u64::from(block.len);
    }

    /// Count each admitted key once per query, including decoded arena hits.
    /// Several output strips may use the same physical block.
    pub fn touch_tee(&mut self, key: BlockKey, query: QueryId, tick: u64) {
        if let Some(entry) = self.entries.get_mut(&key)
            && entry.origin == CompressedOrigin::Tee
            && entry.producer.is_none()
            && entry.last_query != Some(query)
        {
            entry.last_query = Some(query);
            entry.touched = tick;
            self.demand.replay(key, self.tees);
        }
    }

    pub fn eviction_candidate(&self, score: impl Fn(&BlockKey, &Entry) -> i8) -> Option<BlockKey> {
        self.entries
            .iter()
            .filter(|(k, e)| e.producer.is_none() && !self.replays.contains_key(*k))
            .min_by_key(|(k, e)| (score(k, e), e.touched, **k))
            .map(|(k, _)| *k)
    }

    /// Keep LRU behavior for single-use blocks. Displace a reused one
    /// only for stronger demand. Check total space before evicting anything
    /// so a large rejected admission cannot flush smaller copies.
    pub fn tee_victim(&self, incoming: BlockKey, needed: u64) -> Option<BlockKey> {
        debug_assert_eq!(
            self.tees,
            self.entries
                .values()
                .filter(|e| e.origin == CompressedOrigin::Tee)
                .count()
        );
        let threshold = self.demand.frequency(&incoming).max(2);
        let mut available = 0;
        let mut victim = None;
        for (&key, entry) in &self.entries {
            if entry.origin != CompressedOrigin::Tee
                || entry.producer.is_some()
                || self.replays.contains_key(&key)
            {
                continue;
            }
            let frequency = if self.demand.prefer_recent(incoming.source) {
                0
            } else {
                self.demand.frequency(&key)
            };
            if frequency < threshold {
                available += u64::from(entry.block.len);
                let rank = (frequency, entry.touched, key);
                if victim.is_none_or(|best| rank < best) {
                    victim = Some(rank);
                }
            }
        }
        victim
            .filter(|_| available >= needed)
            .map(|(_, _, key)| key)
    }

    pub fn expired(&self, now: f64) -> Vec<BlockKey> {
        self.entries
            .iter()
            .filter(|(_, e)| !e.resolved && now - e.issued_ms >= SPEC_TTL_MS)
            .map(|(&k, _)| k)
            .collect()
    }
}

pub(super) struct Governor {
    pub stats: PrefetchStats,
    probation_left: u64,
    probation_resolved: u64,
    resolved_gate: u64,
    backoff_ms: f64,
    retry_ms: f64,
    weight: f64,
    hits: f64,
    squared_error: f64,
}

impl Default for Governor {
    fn default() -> Self {
        Self {
            stats: Default::default(),
            probation_left: 1 << 20,
            probation_resolved: 0,
            resolved_gate: 512 << 10,
            backoff_ms: 5000.0,
            retry_ms: 0.0,
            weight: 0.0,
            hits: 0.0,
            squared_error: 0.0,
        }
    }
}

impl Governor {
    pub fn allowance(&self) -> u64 {
        MAX_PENDING
            .saturating_sub(self.stats.pending_bytes)
            .min(match self.stats.state {
                GovernorState::Disabled => 0,
                GovernorState::Probation => self.probation_left,
                _ => u64::MAX,
            })
    }

    pub fn issue(&mut self, size: u64, p: f64) {
        let s = &mut self.stats;
        s.issued_blocks += 1;
        s.issued_bytes += size;
        s.pending_bytes += size;
        s.predicted_hit_rate += (p - s.predicted_hit_rate) * size as f64 / s.issued_bytes as f64;
        if s.state == GovernorState::Probation {
            self.probation_left -= size;
        }
    }

    pub fn resolve(&mut self, size: u64, p: f64, hit: bool, now: f64, min_rate: f64) {
        let s = &mut self.stats;
        s.pending_bytes -= size;
        let outcome = if hit {
            s.hit_bytes += size;
            s.hit_blocks += 1;
            1.0
        } else {
            s.miss_bytes += size;
            0.0
        };
        // Normalize the startup weights so the first 512 KiB has no invented prior hits.
        let a = (size as f64 / (2 << 20) as f64).min(1.0);
        self.weight += a * (1.0 - self.weight);
        self.hits += a * (outcome - self.hits);
        self.squared_error += a * ((p - outcome).powi(2) - self.squared_error);
        s.hit_rate = self.hits / self.weight;
        s.brier = self.squared_error / self.weight;
        self.probation_resolved += size;
        if s.state == GovernorState::Disabled
            || (s.state == GovernorState::Probation && self.probation_resolved < self.resolved_gate)
        {
            return;
        }
        s.state = if s.hit_rate < min_rate {
            self.retry_ms = now + self.backoff_ms;
            self.backoff_ms = (2.0 * self.backoff_ms).min(60_000.0);
            GovernorState::Disabled
        } else if s.hit_rate >= 0.55 {
            self.backoff_ms = 5000.0;
            GovernorState::Active
        } else {
            GovernorState::Throttled
        };
    }

    pub fn tick(&mut self, now: f64) {
        if self.stats.state == GovernorState::Disabled && now >= self.retry_ms {
            self.stats.state = GovernorState::Probation;
            self.probation_left = 256 << 10;
            self.probation_resolved = 0;
            self.resolved_gate = 128 << 10;
            self.weight = 0.0;
            self.hits = 0.0;
            self.squared_error = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_to_probation_resets_accumulators_and_recovers_to_active() {
        let mut gov = Governor::default();
        // Drive hit rate below threshold with enough resolved bytes to disable.
        gov.issue(512 << 10, 0.9);
        gov.resolve(512 << 10, 0.9, false, 100.0, 0.2);
        assert_eq!(gov.stats.state, GovernorState::Disabled);

        // Advance past backoff to enter Probation.
        gov.tick(10_000.0);
        assert_eq!(gov.stats.state, GovernorState::Probation);

        // 100% hits during probation must transition to Active, not stay dragged down by pre-disable misses.
        gov.issue(128 << 10, 0.9);
        gov.resolve(128 << 10, 0.9, true, 10_050.0, 0.2);
        assert_eq!(gov.stats.state, GovernorState::Active);
        assert!((gov.stats.hit_rate - 1.0).abs() < 1e-9);
    }

    #[test]
    fn fallback_expires_and_protection_resumes() {
        let mut demand = DemandHistory::default();
        let source = SourceId(1);
        let key = |block_idx| BlockKey {
            source,
            ifd: 0,
            block_idx,
        };
        demand.miss(key(0), 2);
        demand.replay(key(0), 2);
        demand.miss(key(1), 2);
        demand.miss(key(0), 2);
        assert!(demand.prefer_recent(source));
        assert!(!demand.prefer_recent(SourceId(2)));
        demand.forget(SourceId(2));
        for i in 2..21 {
            demand.miss(key(i), 2);
            assert!(demand.prefer_recent(source));
        }
        demand.replay(key(19), 2);
        assert!(!demand.prefer_recent(source));
        assert_eq!(demand.frequency(&key(19)), 2);
        demand.miss(key(19), 2);
        assert!(demand.prefer_recent(source));
        demand.forget(source);
        assert!(!demand.prefer_recent(source));
    }
}
