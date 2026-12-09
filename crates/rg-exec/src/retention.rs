//! Physical range ownership across query generations.
use super::{Action, BlockKey, BlockState, Engine, FetchId, FetchKind, QueryId};

pub(super) enum RangeUse {
    Foreground,
    /// A replacement only needs the prefix ending at this absolute file offset.
    SharedUntil(u64),
    /// Unclaimed while planning, or draining solely for the warm cache.
    Detached,
}

/// A detached GET may finish if it has delivered data, its unpaid tail fits the
/// byte cap, and that tail is tiny or sufficiently small relative to progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrainPolicy {
    pub max_drain_bytes: u64,
    pub tiny_tail_bytes: u64,
    /// Minimum received bytes per remaining byte for a non-tiny tail.
    pub progress_ratio: u64,
}

impl Default for DrainPolicy {
    /// HTTP/1.1 cancellation can cost a connection, so allow a 75%-complete GET to drain.
    fn default() -> Self {
        Self {
            max_drain_bytes: 64 * 1024,
            tiny_tail_bytes: 8 * 1024,
            progress_ratio: 3,
        }
    }
}

impl DrainPolicy {
    /// HTTP/2 and HTTP/3 can reset a stream independently of its connection.
    pub const MULTIPLEXED: Self = Self {
        max_drain_bytes: 16 * 1024,
        tiny_tail_bytes: 1024,
        progress_ratio: 7,
    };
}

impl FetchKind {
    fn drain_cost(&self) -> Option<u64> {
        let Self::CoalescedBlocks {
            usage: RangeUse::Detached,
            start,
            cursor,
            expected_end,
            drain_policy: policy,
            ..
        } = self
        else {
            return None;
        };
        let left = expected_end.saturating_sub(*cursor);
        let received = cursor.saturating_sub(*start);
        (received > 0
            && left <= policy.max_drain_bytes
            && (left <= policy.tiny_tail_bytes
                || left
                    .checked_mul(policy.progress_ratio)
                    .is_some_and(|min| received >= min)))
        .then_some(left)
    }
}

impl Engine {
    /// Bind the transport policy to the physical GET when its headers arrive.
    /// A replacement may use a different origin while this GET is still in flight.
    pub fn set_fetch_drain_policy(&mut self, id: FetchId, policy: DrainPolicy) {
        if let Some(FetchKind::CoalescedBlocks { drain_policy, .. }) = self.fetches.get_mut(&id) {
            *drain_policy = policy;
        }
    }

    /// Disable speculative work during paced playback, including an already detached tail.
    pub fn set_draining_enabled(&mut self, enabled: bool) {
        self.draining_enabled = enabled;
        if !enabled && self.drain.is_some() {
            self.limit_detached();
        }
    }

    /// Supersede without a replacement plan. Only a bounded warm-cache tail may survive.
    pub fn supersede_active(&mut self) {
        self.detach_query();
        self.limit_detached();
    }

    pub(super) fn detach_query(&mut self) {
        let Some(q) = self.query.take() else { return };
        if q.failed.is_some() {
            self.teardown_active_query();
            return;
        }
        self.histogram_cache.release_leases();
        self.reset_block_uses();

        self.discard_unissued_fetches();
        let mut metadata = Vec::new();
        for (&id, fetch) in &mut self.fetches {
            match fetch {
                FetchKind::CoalescedBlocks { usage, .. } => *usage = RangeUse::Detached,
                FetchKind::Metadata { .. } => metadata.push(id),
            }
        }
        for id in metadata {
            self.discard_fetch(id, true);
        }
        self.meta_parsers.clear();
        self.pending_meta_sources.clear();
        self.pending_meta_ranges.clear();
    }

    /// Hard cancel, including detached streams still draining after query completion.
    pub fn cancel_active(&mut self) {
        self.teardown_active_query();
    }

    pub fn cancel(&mut self, qid: QueryId) {
        if self.query.as_ref().is_some_and(|q| q.id == qid) {
            self.cancel_active();
        }
    }

    pub(super) fn reset_block_uses(&mut self) {
        self.blocks.retain(|_, cb| {
            cb.pins = 0;
            cb.remaining_uses = 0;
            if !self.cfg.retain_warm && matches!(cb.state, BlockState::Complete { .. }) {
                Self::release_arena_bytes(&mut self.arena_used, cb.state.allocated_bytes());
                return false;
            }
            true
        });
    }

    fn discard_unissued_fetches(&mut self) {
        // Planned ranges reserved decoders but were never handed to the host.
        for span in std::mem::take(&mut self.planned_ranges) {
            for block in span.blocks {
                self.forget_block(block.key);
            }
        }
        // These GETs have no network progress and no host controller to cancel.
        let mut queued = Vec::new();
        self.pending_actions.retain(|action| match action {
            Action::Fetch { id, .. } => {
                queued.push(*id);
                false
            }
            _ => true,
        });
        for id in queued {
            self.discard_fetch(id, false);
        }
    }

    pub(super) fn discard_fetch(&mut self, id: FetchId, cancel: bool) {
        if self.drain == Some(id) {
            self.drain = None;
        }
        self.network.end(id, false);
        if let Some(q) = self.query.as_mut()
            && q.awaiting_first_headers.is_some_and(|(first, _)| first == id)
        {
            q.awaiting_first_headers = None;
        }
        if let Some(FetchKind::CoalescedBlocks {
            blocks, finished, ..
        }) = self.fetches.remove(&id)
        {
            for (block, finished) in blocks.into_iter().zip(finished) {
                // A finished key may already have been evicted and fetched again.
                if !finished {
                    self.forget_block(block.key);
                }
            }
        }
        if cancel {
            self.pending_actions.push_back(Action::Cancel { id });
        }
        self.assert_arena_accounting();
    }

    /// Drop an incomplete block whose bytes will not arrive. A first-paint split
    /// block has a second reader. Cancel it too so a stale GET can never feed a
    /// later decoder for the same key.
    pub(super) fn forget_block(&mut self, key: BlockKey) {
        if let Some(cb) = self.blocks.remove(&key) {
            Self::release_arena_bytes(&mut self.arena_used, cb.state.allocated_bytes());
        }
        if self.split_block_key() == Some(key) {
            self.clear_split_block();
            let siblings: Vec<_> = self
                .fetches
                .iter()
                .filter(|(_, f)| {
                    matches!(f, FetchKind::CoalescedBlocks { blocks, finished, .. }
                        if blocks.iter().zip(finished).any(|(b, done)| b.key == key && !done))
                })
                .map(|(&id, _)| id)
                .collect();
            for id in siblings {
                self.discard_fetch(id, true);
            }
        }
    }

    pub(super) fn teardown_active_query(&mut self) {
        self.query = None;
        self.histogram_cache.release_leases();
        self.reset_block_uses();
        self.meta_parsers.clear();
        self.pending_meta_sources.clear();
        self.pending_meta_ranges.clear();
        self.clear_split_block();
        self.discard_unissued_fetches();
        for id in self.fetches.keys().copied().collect::<Vec<_>>() {
            self.discard_fetch(id, true);
        }
        // Admission and decode errors can precede creation of a transport request.
        self.blocks.retain(|_, cb| {
            if matches!(cb.state, BlockState::Decoding { .. }) {
                Self::release_arena_bytes(&mut self.arena_used, cb.state.allocated_bytes());
                return false;
            }
            true
        });
    }

    pub(super) fn reconcile_ranges(&mut self) {
        let Some(q) = self.query.as_ref() else { return };
        if let Some(plan) = &q.plan {
            for fetch in self.fetches.values_mut() {
                let FetchKind::CoalescedBlocks {
                    blocks,
                    finished,
                    expected_end,
                    usage,
                    ..
                } = fetch
                else {
                    continue;
                };
                if !matches!(usage, RangeUse::Detached) {
                    continue;
                }
                let needed_end = blocks
                    .iter()
                    .zip(finished.iter())
                    .filter(|(b, done)| {
                        !**done
                            && plan.blocks.contains_key(&b.key)
                            // A cancelled tile's block has no remaining consumer.
                            && q.frontier.as_ref().is_none_or(|f| !f.cancelled(plan, &b.key))
                    })
                    .map(|(b, _)| b.offset + u64::from(b.len))
                    .max();
                if let Some(end) = needed_end {
                    *usage = if end == *expected_end {
                        RangeUse::Foreground
                    } else {
                        RangeUse::SharedUntil(end)
                    };
                }
            }
        }
        self.limit_detached();
    }

    pub(super) fn limit_detached(&mut self) {
        // Prefer the shortest tail across ALL generations, breaking ties by ID.
        // Leave at least one connection available for foreground work, both
        // engine-wide and in the tail's own HTTP/1.1 origin pool.
        let foreground = self.fetches.values().filter(|f| !f.is_background()).count();
        self.drain = if self.draining_enabled
            && self.cfg.retain_warm
            && self.cfg.max_inflight_fetches.saturating_sub(foreground) > 1
        {
            self.fetches
                .iter()
                .filter_map(|(&id, f)| Some((f.drain_cost()?, id)))
                .filter(|&(_, id)| self.origin_has_room_for_drain(id))
                .min()
                .map(|(_, id)| id)
        } else {
            None
        };
        let cancel: Vec<_> = self
            .fetches
            .iter()
            .filter(|(id, f)| f.is_background() && Some(**id) != self.drain)
            .map(|(&id, _)| id)
            .collect();
        for id in cancel {
            self.discard_fetch(id, true);
        }
        self.assert_arena_accounting();
    }

    /// Bytes that still belong to this query. A read may straddle a shared prefix.
    pub fn foreground_bytes(&self, id: FetchId, len: usize) -> usize {
        match self.fetches.get(&id) {
            None
            | Some(FetchKind::CoalescedBlocks {
                usage: RangeUse::Detached,
                ..
            }) => 0,
            Some(FetchKind::CoalescedBlocks {
                usage: RangeUse::SharedUntil(end),
                cursor,
                ..
            }) => end.saturating_sub(*cursor).min(len as u64) as usize,
            Some(_) => len,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;
    use rg_core::SourceId;

    fn detached(received: u64, remaining: u64) -> FetchKind {
        FetchKind::CoalescedBlocks {
            source: SourceId(1),
            start: 100,
            cursor: 100 + received,
            expected_end: 100 + received + remaining,
            blocks: Vec::new(),
            finished: Vec::new(),
            usage: RangeUse::Detached,
            drain_policy: DrainPolicy::default(),
        }
    }

    #[test]
    fn drain_requires_progress_and_a_bounded_tail() {
        let policy = DrainPolicy::default();
        let tiny = policy.tiny_tail_bytes;
        let max = policy.max_drain_bytes;
        let cost = |received, left| detached(received, left).drain_cost();
        assert_eq!(cost(0, 1), None);
        assert_eq!(cost(1, tiny), Some(tiny));
        assert_eq!(cost(1, tiny + 1), None);
        assert_eq!(cost(3 * max, max), Some(max));
        assert_eq!(cost(3 * max - 1, max), None);
        assert_eq!(cost(4 * max, max + 1), None);
    }

    #[test]
    fn multiplexed_transport_changes_which_tail_survives() {
        for (policy, survivor) in [
            (DrainPolicy::default(), FetchId(1)),
            (DrainPolicy::MULTIPLEXED, FetchId(2)),
        ] {
            let mut engine = Engine::new(Config::default());
            engine.fetches.insert(FetchId(1), detached(1024, 2048));
            engine.fetches.insert(FetchId(2), detached(32 * 1024, 4096));
            engine.set_fetch_drain_policy(FetchId(1), policy);
            engine.set_fetch_drain_policy(FetchId(2), policy);
            engine.supersede_active();
            assert_eq!(engine.drain, Some(survivor));
            assert_eq!(engine.fetches.len(), 1);
        }
    }

    #[test]
    fn registered_origin_transport_sets_the_initial_drain_policy() {
        let mut engine = Engine::new(Config::default());
        assert_eq!(engine.initial_drain_policy(SourceId(1)), DrainPolicy::default());
        engine.set_transport(SourceId(1), 7, crate::Transport::Multiplexed);
        assert_eq!(engine.initial_drain_policy(SourceId(1)), DrainPolicy::MULTIPLEXED);
        engine.set_transport(SourceId(1), 7, crate::Transport::Http1 { connections: 6 });
        assert_eq!(engine.initial_drain_policy(SourceId(1)), DrainPolicy::default());
    }

    #[test]
    fn a_drain_must_leave_its_http1_origin_a_foreground_connection() {
        for (connections, survivor) in [(2, None), (3, Some(FetchId(2)))] {
            let mut engine = Engine::new(Config::default());
            engine.set_transport(SourceId(1), 1, crate::Transport::Http1 { connections });
            let mut live = detached(1, 1);
            if let FetchKind::CoalescedBlocks { usage, .. } = &mut live {
                *usage = RangeUse::Foreground;
            }
            engine.fetches.insert(FetchId(1), live);
            engine.fetches.insert(FetchId(2), detached(100, 1));
            engine.limit_detached();
            assert_eq!(engine.drain, survivor);
            assert_eq!(engine.fetches.len(), 1 + usize::from(survivor.is_some()));
        }
    }

    #[test]
    fn every_query_exit_releases_histogram_leases() {
        let mut engine = Engine::new(Config::default());
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let exits: [fn(&mut Engine); 4] = [
            |e| {
                assert!(matches!(
                    e.poll(crate::WorkBudget::UNLIMITED),
                    Action::Done { .. }
                ));
            },
            Engine::supersede_active,
            Engine::cancel_active,
            |e| {
                e.submit_probe(&[]);
                assert!(e.histogram_cache.leased.is_empty(), "replacement");
            },
        ];
        for (i, exit) in exits.into_iter().enumerate() {
            engine.submit_probe(&[]);
            engine.histogram_cache.select(&[], &program, None, 16);
            assert_eq!(engine.histogram_cache.leased.len(), 1);
            exit(&mut engine);
            assert!(engine.histogram_cache.leased.is_empty(), "exit {i}");
        }
    }

    #[test]
    fn reconcile_without_a_query_is_idle() {
        let mut engine = Engine::new(Config::default());
        engine.reconcile_ranges();
        assert!(engine.pending_actions.is_empty());
    }

    #[test]
    fn successive_supersedes_share_one_reservation_and_break_ties_by_fetch_id() {
        let mut engine = Engine::new(Config::default());
        engine.fetches.insert(FetchId(3), detached(100, 3));
        engine.supersede_active();
        assert_eq!(engine.drain, Some(FetchId(3)));
        engine.fetches.insert(FetchId(5), detached(100, 1));
        engine.fetches.insert(FetchId(4), detached(100, 1));
        engine.supersede_active();
        assert_eq!(engine.drain, Some(FetchId(4)));
        assert_eq!(engine.fetches.len(), 1);
        assert!(matches!(
            engine.pending_actions.pop_front(),
            Some(Action::Cancel { id: FetchId(3) })
        ));
        assert!(matches!(
            engine.pending_actions.pop_front(),
            Some(Action::Cancel { id: FetchId(5) })
        ));
        engine.cancel_active();
        assert!(engine.drain.is_none());
    }
}
