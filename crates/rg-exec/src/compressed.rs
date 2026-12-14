//! Producers reserve the full compressed length from dispatch to eviction.
//! A completed metadata probe is charged only for the bytes it supplied.
//! In-flight and replaying entries are pinned, including their unwritten suffix.
use super::*;
use rg_plan::predict::CameraForecast;
use std::sync::Arc;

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
    /// Already validated metadata GET. May cover only the start of a tile.
    Probe,
}

pub(super) struct Entry {
    /// Shared so a replay can feed a slab to the decoder without copying it.
    /// Only this entry appends, so `Arc::make_mut` never clones in practice.
    pub bytes: Arc<Vec<u8>>,
    pub block: CoalescedBlock,
    pub validator_epoch: u64,
    pub origin: CompressedOrigin,
    pub p_use: f64,
    pub resolved: bool,
    pub producer: Option<FetchId>,
    /// Decoder generation and next byte of an active replay. Private so that
    /// [`CompressedStore::set_replay`] keeps the replay index exact.
    replay: Option<(u32, usize)>,
    pub touched: u64,
    pub issued_ms: f64,
}

impl Entry {
    pub fn replay(&self) -> Option<(u32, usize)> {
        self.replay
    }

    /// The buffer for appending. A replay's slab is released before any later
    /// append, so this does not copy.
    pub fn bytes_mut(&mut self) -> &mut Vec<u8> {
        Arc::make_mut(&mut self.bytes)
    }

    pub fn charge(&self) -> u64 {
        if self.origin == CompressedOrigin::Probe {
            self.bytes.len() as u64
        } else {
            u64::from(self.block.len)
        }
    }

    /// A speculative range supports promotion while its producer runs. A tee
    /// is private to its foreground decoder until the entire GET passed EOF.
    pub fn can_subscribe(&self, moving: bool) -> bool {
        match self.origin {
            CompressedOrigin::Speculative => true,
            CompressedOrigin::Probe => self.bytes.len() == self.block.len as usize,
            CompressedOrigin::Tee => {
                moving && self.producer.is_none() && self.bytes.len() == self.block.len as usize
            }
        }
    }
}

#[derive(Default)]
pub(super) struct CompressedStore {
    entries: BTreeMap<BlockKey, Entry>,
    /// Exactly the keys whose entry has a replay cursor, ascending: iterating
    /// it visits the replaying entries in the same order as a scan of
    /// `entries`. Only the blocks of the active view replay, so it stays small.
    replaying: BTreeSet<BlockKey>,
    pub reserved: u64,
    pub epochs: BTreeMap<SourceId, u64>,
}

impl CompressedStore {
    pub fn entries(&self) -> &BTreeMap<BlockKey, Entry> {
        &self.entries
    }

    pub fn entry_mut(&mut self, key: &BlockKey) -> Option<&mut Entry> {
        self.entries.get_mut(key)
    }

    /// Entries with a replay cursor, in key order.
    pub fn replaying(&self) -> impl Iterator<Item = (BlockKey, &Entry)> {
        self.replaying
            .iter()
            .filter_map(|k| Some((*k, self.entries.get(k)?)))
    }

    pub fn set_replay(&mut self, key: &BlockKey, replay: Option<(u32, usize)>) {
        let Some(e) = self.entries.get_mut(key) else {
            return;
        };
        let was_replaying = e.replay.is_some();
        e.replay = replay;
        match (was_replaying, replay.is_some()) {
            (false, true) => {
                self.replaying.insert(*key);
            }
            (true, false) => {
                self.replaying.remove(key);
            }
            _ => {}
        }
    }

    /// End every replay, returning each one's key, generation and producer.
    pub fn take_replays(&mut self) -> Vec<(BlockKey, u32, Option<FetchId>)> {
        let entries = &mut self.entries;
        std::mem::take(&mut self.replaying)
            .into_iter()
            .filter_map(|k| {
                let e = entries.get_mut(&k)?;
                let (generation, _) = e.replay.take()?;
                Some((k, generation, e.producer))
            })
            .collect()
    }

    /// Remove an entry and release its charge.
    pub fn remove(&mut self, key: &BlockKey) -> Option<Entry> {
        let e = self.entries.remove(key)?;
        self.reserved -= e.charge();
        if e.replay.is_some() {
            self.replaying.remove(key);
        }
        Some(e)
    }

    /// The replay index must mirror the entries' replay cursors.
    #[cfg(test)]
    pub fn assert_replay_index(&self) {
        let scanned: BTreeSet<_> = self
            .entries
            .iter()
            .filter(|(_, e)| e.replay.is_some())
            .map(|(k, _)| *k)
            .collect();
        assert_eq!(self.replaying, scanned);
    }

    pub fn epoch(&self, source: SourceId) -> u64 {
        self.epochs.get(&source).copied().unwrap_or(0)
    }

    pub fn matching(&self, block: CoalescedBlock) -> Option<&Entry> {
        self.entries.get(&block.key).filter(|e| {
            e.validator_epoch == self.epoch(block.key.source)
                && e.block.offset == block.offset
                && e.block.len == block.len
                && e.block.object == block.object
        })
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
                bytes: Arc::new(Vec::with_capacity(block.len as usize)),
                block,
                validator_epoch: epoch,
                origin,
                p_use,
                resolved: origin == CompressedOrigin::Tee,
                producer: Some(producer),
                replay: None,
                touched: tick,
                issued_ms: now,
            },
        );
        debug_assert!(previous.is_none());
        self.reserved += u64::from(block.len);
    }

    /// Evictable entries (no producer, no replay) with their charges, in
    /// eviction order: lowest score, then least recently touched.
    pub fn eviction_order(&self, score: impl Fn(&BlockKey, &Entry) -> i8) -> Vec<(BlockKey, u64)> {
        let mut order: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, e)| e.producer.is_none() && e.replay.is_none())
            .map(|(k, e)| ((score(k, e), e.touched, *k), e.charge()))
            .collect();
        order.sort_unstable_by_key(|(rank, _)| *rank);
        order.into_iter().map(|((_, _, k), c)| (k, c)).collect()
    }

    #[cfg(test)]
    pub fn eviction_candidate(&self, score: impl Fn(&BlockKey, &Entry) -> i8) -> Option<BlockKey> {
        self.eviction_order(score).first().map(|(k, _)| *k)
    }

    pub fn expired(&self, now: f64) -> Vec<BlockKey> {
        self.entries
            .iter()
            .filter(|(_, e)| !e.resolved && now - e.issued_ms >= SPEC_TTL_MS)
            .map(|(&k, _)| k)
            .collect()
    }
}

impl Engine {
    /// Seed only pixel bytes. Never evict a pinned decoder or resolve a
    /// prediction to make room for incidental data from a metadata GET.
    pub(super) fn seed_probe(&mut self, source: SourceId, index: &CogIndex, prefix: &[u8]) {
        let budget = self.cfg.compressed_bytes.min(prefix.len());
        if budget == 0 {
            return;
        }
        let store = &mut self.prefetch.store;
        let validator_epoch = store.epoch(source);
        let mut remaining = budget;
        for (ifd, level) in index.ifds.iter().enumerate() {
            for (block_idx, (&offset, &len)) in level
                .tile_offsets
                .iter()
                .zip(&level.tile_byte_counts)
                .enumerate()
            {
                if len == 0 || offset == 0 || offset >= prefix.len() as u64 {
                    continue;
                }
                let bytes = &prefix[offset as usize..];
                let bytes = &bytes[..bytes.len().min(len as usize)];
                let key = BlockKey {
                    source,
                    ifd: ifd as u16,
                    block_idx: block_idx as u32,
                };
                if bytes.len() > remaining || store.entries.contains_key(&key) {
                    continue;
                }
                let limit = (self.cfg.compressed_bytes - bytes.len()) as u64;
                while store.reserved > limit {
                    let Some(old) = store
                        .entries
                        .iter()
                        .filter(|(_, e)| e.origin == CompressedOrigin::Probe && e.replay.is_none())
                        .min_by_key(|(_, e)| e.touched)
                        .map(|(&k, _)| k)
                    else {
                        return;
                    };
                    store.remove(&old);
                }
                self.tick += 1;
                store.entries.insert(
                    key,
                    Entry {
                        block: CoalescedBlock {
                            key,
                            offset,
                            len,
                            object: rg_core::ObjectId::ROOT,
                        },
                        bytes: Arc::new(bytes.to_vec()),
                        validator_epoch,
                        origin: CompressedOrigin::Probe,
                        p_use: 0.,
                        resolved: true,
                        producer: None,
                        replay: None,
                        touched: self.tick,
                        issued_ms: 0.,
                    },
                );
                remaining -= bytes.len();
                store.reserved += bytes.len() as u64;
                if remaining == 0 {
                    return;
                }
            }
        }
    }
}

pub(super) struct Governor {
    pub stats: PrefetchStats,
    probation_budget: u64,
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
            probation_budget: 1 << 20,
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
        self.allowance_after_refund(0)
    }

    /// Allowance once `refund` pending bytes are retired (resolved or refunded).
    pub fn allowance_after_refund(&self, refund: u64) -> u64 {
        MAX_PENDING
            .saturating_sub(self.stats.pending_bytes.saturating_sub(refund))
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

    /// Retire a cancelled prediction: its bytes leave the pending window
    /// without counting as a hit or a miss.
    pub fn refund(&mut self, size: u64) {
        self.stats.pending_bytes -= size;
        if self.stats.state == GovernorState::Probation {
            let cap = self.probation_budget.saturating_sub(self.probation_resolved);
            self.probation_left = self.probation_left.saturating_add(size).min(cap);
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
            self.probation_budget = 256 << 10;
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
}
