//! Physical range ownership across query generations.
use super::{
    Action, ActiveQuery, Analytics, BlockKey, Engine, ExecError, FetchId, Histogram, QueryId,
    QueryPhase, Residency, TileAnalytics,
};
use rg_transport::FetchOwner;
use std::collections::BTreeSet;

pub use rg_transport::DrainPolicy;

/// Why a query left the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueryExit {
    /// A replacement query is starting; warm tails may outlive it.
    Superseded,
    /// Hard cancel by the host.
    Cancelled,
    /// Planning, parsing, admission or a source replacement failed.
    Failed,
    /// Every output was delivered.
    Completed,
}

/// What happens to in-flight block GETs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FetchFate {
    /// Leave them (all are already background tails).
    Keep,
    /// Hand block GETs to the drain pool; cancel metadata GETs.
    Detach,
    /// Cancel everything, including a draining tail.
    CancelAll,
}

/// The explicit cleanup table. Histogram leases and block pins are always
/// released, so they are not columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExitPlan {
    pub(crate) fetches: FetchFate,
    /// Drop `SourceTable` parsing entries (their headers will never be polled).
    pub(crate) drop_parsing: bool,
    /// Forget planned ranges and queued `Action::Fetch`es never handed to the host.
    pub(crate) discard_unissued: bool,
    pub(crate) clear_head_start: bool,
    /// Drop `Streaming` blocks (and split tails) with no live fetch.
    pub(crate) sweep_orphans: bool,
    /// Also drop `AwaitingHost` native-JPEG tiles. A supersede or completion
    /// keeps them (same epoch, the host result still lands); a hard cancel or
    /// failure tears them down with everything else.
    pub(crate) drop_awaiting_host: bool,
    /// Re-elect or cancel detached tails now. A superseding query reconciles
    /// them against its own plan instead.
    pub(crate) reconcile_drain: bool,
}

impl QueryExit {
    pub(crate) const fn plan(self) -> ExitPlan {
        match self {
            Self::Superseded => ExitPlan {
                fetches: FetchFate::Detach,
                drop_parsing: true,
                discard_unissued: true,
                clear_head_start: true,
                sweep_orphans: true,
                reconcile_drain: false,
                drop_awaiting_host: false,
            },
            Self::Cancelled | Self::Failed => ExitPlan {
                fetches: FetchFate::CancelAll,
                drop_parsing: true,
                discard_unissued: true,
                clear_head_start: false,
                sweep_orphans: true,
                reconcile_drain: false,
                drop_awaiting_host: true,
            },
            Self::Completed => ExitPlan {
                fetches: FetchFate::Keep,
                drop_parsing: false,
                discard_unissued: false,
                clear_head_start: false,
                sweep_orphans: true,
                reconcile_drain: true,
                drop_awaiting_host: false,
            },
        }
    }
}

impl Engine {
    /// Bind the transport policy to the physical GET when its headers arrive.
    /// A replacement may use a different origin while this GET is still in flight.
    pub fn set_fetch_drain_policy(&mut self, id: FetchId, policy: DrainPolicy) {
        // A tail's drain eligibility depends on its policy: re-elect.
        if self.fetches.set_drain_policy(id, policy) {
            self.limit_detached();
        }
    }

    /// Disable speculative work during paced playback, including an already detached tail.
    pub fn set_draining_enabled(&mut self, enabled: bool) {
        self.draining_enabled = enabled;
        if !enabled {
            self.set_forecast(None);
            self.limit_speculative();
        }
        if !enabled && self.fetches.draining().is_some() {
            self.limit_detached();
        }
    }

    /// Supersede without a replacement plan. Only a bounded warm-cache tail may survive.
    pub fn supersede_active(&mut self) {
        self.detach_query();
        self.limit_detached();
        self.trim_source_cache();
    }

    /// Supersede the active query for a replacement; see [`QueryExit`].
    pub(super) fn detach_query(&mut self) {
        self.detach_query_inner(None);
    }

    /// Supersede the active query for a replacement that still references `keep_sources`,
    /// preserving their in-flight metadata fetches and `Parsing` state across the handoff.
    pub(super) fn detach_query_keeping(&mut self, keep_sources: &BTreeSet<rg_core::SourceId>) {
        self.detach_query_inner(Some(keep_sources));
    }

    fn detach_query_inner(&mut self, keep_sources: Option<&BTreeSet<rg_core::SourceId>>) {
        // A query that already failed is not handed to a successor.
        let reason = if self.query.as_ref().is_some_and(ActiveQuery::is_failed) {
            QueryExit::Failed
        } else {
            QueryExit::Superseded
        };
        // A failed query still owes the host its terminal `Failed` action.
        if let Some(failed) = self.finish_query_keeping(reason, keep_sources) {
            self.pending_actions.push_back(failed);
        }
    }

    /// Fail the active query with `err` and report it.
    pub(super) fn fail_query(&mut self, err: ExecError) -> Action {
        if let Some(q) = self.query.as_mut() {
            q.fail(err);
        }
        self.finish_query(QueryExit::Failed)
            .expect("an active query reports its failure")
    }

    /// The only way a query leaves the engine, whatever the exit. In order:
    /// 1. a manifest the host never received is dropped and undone (an
    ///    unfinished query's views are never delivered);
    /// 2. residency settles for the active view: tiles whose strips all
    ///    executed commit, so none is stranded as `Resume(id, h)`;
    /// 3. the query is taken and its stats and analytics collected;
    /// 4. the [`ExitPlan`] for `exit` applies. `Cancelled` and `Failed` run
    ///    even when no query is active: they also tear down detached tails.
    ///
    /// Returns the terminal action for the host: `Done` for `Completed`,
    /// `Failed` for a query in the failed phase, otherwise `None`.
    pub(super) fn finish_query(&mut self, exit: QueryExit) -> Option<Action> {
        self.finish_query_keeping(exit, None)
    }

    fn finish_query_keeping(
        &mut self,
        exit: QueryExit,
        keep_sources: Option<&BTreeSet<rg_core::SourceId>>,
    ) -> Option<Action> {
        if exit != QueryExit::Completed {
            self.clear_pending_manifests();
            self.residency.rollback();
        }
        if self.query.as_ref().is_some_and(|q| q.overview.is_some()) {
            // Aborted scratch never becomes warm native residency.
            self.residency.clear();
        } else {
            self.settle_residency();
        }
        let Some(mut q) = self.query.take() else {
            if !matches!(exit, QueryExit::Superseded | QueryExit::Completed) {
                self.apply_exit(exit, None);
            }
            return None;
        };
        if exit != QueryExit::Completed
            && q.published
            && matches!(q.program, crate::QueryProgram::Composite { .. })
        {
            self.readout_cache.trim(&mut self.arena, 0);
        }
        self.arena.release(q.charged());
        self.sources.refresh_charges(&q.inputs);
        let action = match exit {
            QueryExit::Completed => {
                if !q.inputs.is_empty() && q.is_view {
                    self.prefetch.current_complete = true;
                }
                q.stats.peak_arena_bytes = self.arena.query_peak();
                let histogram = q
                    .output
                    .histogram
                    .map(|(lo, hi, bins)| Histogram::new(lo, hi, bins));
                let QueryPhase::Running(run) = q.phase else {
                    unreachable!("completion requires a running query")
                };
                let cache_valid = q.residency_gen == self.residency.generation();
                match run.analytics {
                    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
                    Analytics::Analysis(port) => match port.finish() {
                        Ok(result) => q.stats.analysis = Some(Box::new(result)),
                        Err(err) => {
                            self.apply_exit(QueryExit::Failed, None);
                            return Some(Action::Failed { query: q.id, err });
                        }
                    },
                    Analytics::Native(native) => {
                        let mut merged = TileAnalytics {
                            histogram,
                            ..Default::default()
                        };
                        native.finish(
                            cache_valid.then_some(&mut self.histogram_cache),
                            &mut merged,
                        );
                        q.stats.histogram = merged.histogram;
                        q.stats.sketch = Some(merged.sketch);
                    }
                    Analytics::Window(partials) => {
                        q.stats.histogram = histogram.map(|mut merged| {
                            for partial in partials.values() {
                                merged.merge(partial);
                            }
                            merged
                        });
                    }
                    Analytics::None => q.stats.histogram = histogram,
                }
                if q.is_probe {
                    self.completed_probe = q.inputs;
                }
                // After `finish`, which fills the leased layers.
                self.apply_exit(exit, None);
                q.stats.native = self.native_stats;
                q.stats.timeline.complete_ms = Self::since(self.clock_ms, q.submitted_ms);
                return Some(Action::Done {
                    query: q.id,
                    stats: q.stats,
                });
            }
            QueryExit::Failed => match q.phase {
                QueryPhase::Failed(err) => Some(Action::Failed { query: q.id, err }),
                _ => None,
            },
            QueryExit::Superseded | QueryExit::Cancelled => None,
        };
        self.apply_exit(exit, keep_sources);
        action
    }

    /// Apply the cleanup table for a query that is already out of `self.query`.
    pub(super) fn apply_exit(
        &mut self,
        reason: QueryExit,
        keep_sources: Option<&BTreeSet<rg_core::SourceId>>,
    ) {
        let plan = reason.plan();
        let keep = (reason == QueryExit::Superseded)
            .then_some(keep_sources)
            .flatten();
        // A parser may wait for every response in a wave. If even one request
        // will be discarded, restart the entire wave with a fresh parser.
        let keep_parsing = keep.map(|k| {
            let mut issued = BTreeSet::new();
            let mut discarded = BTreeSet::new();
            for f in self.fetches.values().filter(|f| f.is_metadata()) {
                let source = f.source();
                if !f.phase.is_issued() || f.object != rg_core::ObjectId::ROOT {
                    discarded.insert(source);
                } else if k.contains(&source) && self.sources.is_parsing(source) {
                    issued.insert(source);
                }
            }
            issued.retain(|s| !discarded.contains(s) && !self.sources.has_queued(*s));
            issued
        });
        // Leases are released after the caller's final `finish` filled the layers.
        self.histogram_cache.release_leases();
        // Subscriptions are owned by this query, the compressed producer is
        // independent. A replacement may replay the same bytes from offset zero.
        for (key, generation, producer) in self.prefetch.store.take_replays() {
            if let Some(id) = producer {
                self.fetches.unpromote(id, key, generation);
            }
            if self
                .blocks
                .get(&key)
                .is_some_and(|b| b.generation == generation)
            {
                self.drop_if(&key, |r| r == Residency::Streaming);
            }
        }
        // Ring offsets and acknowledgement floors belong to one plan. Never
        // let a successor adopt a stream missing already-released rows.
        let rings: BTreeSet<_> = self
            .blocks
            .iter()
            .filter(|(_, b)| b.state.row_window().is_some())
            .map(|(k, _)| *k)
            .collect();
        if !rings.is_empty() {
            let ids: Vec<_> = self
                .fetches
                .iter()
                .filter(|(_, f)| f.shares().iter().any(|s| rings.contains(&s.block.key)))
                .map(|(id, _)| *id)
                .collect();
            for id in ids {
                self.discard_fetch(id, true);
            }
            for key in rings {
                self.forget_block(key);
            }
        }
        self.reset_block_uses();
        if plan.drop_parsing {
            self.sources.drop_parsing_except(keep_parsing.as_ref());
        }
        if plan.discard_unissued {
            self.discard_unissued_fetches();
        }
        if plan.clear_head_start {
            // The superseded query's stagger gate no longer applies.
            self.fetches.clear_head_start();
        }
        match plan.fetches {
            FetchFate::Keep => {}
            FetchFate::Detach => {
                self.fetches.detach_all();
                let metadata: Vec<_> = self
                    .fetches
                    .iter()
                    .filter(|(_, f)| {
                        f.is_metadata()
                            && !(keep_parsing
                                .as_ref()
                                .is_some_and(|k| k.contains(&f.source()))
                                && f.phase.is_issued()
                                && f.object == rg_core::ObjectId::ROOT)
                    })
                    .map(|(&id, _)| id)
                    .collect();
                for id in metadata {
                    self.discard_fetch(id, true);
                }
            }
            FetchFate::CancelAll => {
                self.prefetch.clear_ranges();
                for id in self.fetches.keys().copied().collect::<Vec<_>>() {
                    self.discard_fetch(id, true);
                }
            }
        }
        if plan.sweep_orphans {
            self.sweep_orphaned_streams(plan.drop_awaiting_host);
        }
        if plan.reconcile_drain {
            self.limit_detached();
        }
        #[cfg(feature = "format-virtual-zarr")]
        self.sources.clear_active_job_bytes();
        if reason != QueryExit::Superseded {
            self.trim_source_cache();
        }
        self.assert_arena_accounting();
    }

    /// Drop every `Streaming` block (including a `Feed::Split` tail) that no
    /// remaining fetch will ever feed: admission and decode errors can precede
    /// creation of a transport request, and a planned range never issued.
    /// `AwaitingHost` tiles are fed by the host decoder, not a fetch, so they
    /// are only dropped when `drop_awaiting_host` says the exit tears them down.
    fn sweep_orphaned_streams(&mut self, drop_awaiting_host: bool) {
        let fed: BTreeSet<BlockKey> = self
            .fetches
            .values()
            .flat_map(|f| {
                f.pending_shares()
                    .filter(|s| matches!(s.sink, rg_transport::ShareSink::Decoder(_)))
                    .map(|s| s.block.key)
            })
            .collect();
        for key in self.blocks.keys().copied().collect::<Vec<_>>() {
            if !fed.contains(&key) {
                self.drop_if(&key, |r| {
                    r == Residency::Streaming || drop_awaiting_host && r == Residency::AwaitingHost
                });
            }
        }
    }

    /// Hard cancel, including detached streams still draining after query completion.
    pub fn cancel_active(&mut self) {
        self.epoch = crate::remote::next_epoch();
        self.set_forecast(None);
        self.finish_query(QueryExit::Cancelled);
    }

    pub fn cancel(&mut self, qid: QueryId) {
        if self.query.as_ref().is_some_and(|q| q.id == qid) {
            self.cancel_active();
        }
    }

    pub(super) fn reset_block_uses(&mut self) {
        // Pins live in the query's liveness ledger and left with the query.
        if !self.cfg.retain_warm {
            for key in self.blocks.keys().copied().collect::<Vec<_>>() {
                self.drop_if(&key, |r| r == Residency::Warm);
            }
        }
    }

    fn discard_unissued_fetches(&mut self) {
        // Planned ranges reserved decoders but were never handed to the host.
        for span in std::mem::take(&mut self.planned_ranges) {
            for block in span.blocks {
                self.forget_block(block.key);
            }
        }
        // Include records held outside the engine by a sizing poll.
        let unissued: Vec<_> = self
            .fetches
            .iter()
            .filter_map(|(&id, f)| (!f.phase.is_issued()).then_some(id))
            .collect();
        for id in unissued {
            self.discard_fetch(id, false);
        }
    }

    // A finished key may already have been evicted and fetched again.
    fn current_decoder(&self, share: &rg_transport::BlockShare) -> bool {
        matches!(share.sink, rg_transport::ShareSink::Decoder(g)
            if self.blocks.get(&share.block.key).is_some_and(|b| b.generation == g))
    }

    /// Mirror discard_fetch and forget_block without releasing any reservations.
    pub(super) fn draining_blocks(&self) -> BTreeSet<BlockKey> {
        let Some(fetch) = self.fetches.draining().and_then(|id| self.fetches.get(&id)) else {
            return BTreeSet::new();
        };
        let collect = |keys: &mut BTreeSet<BlockKey>, f: &rg_transport::Fetch| {
            keys.extend(
                f.pending_shares()
                    .filter(|s| self.current_decoder(s))
                    .map(|s| s.block.key),
            );
        };
        let mut keys = BTreeSet::new();
        collect(&mut keys, fetch);
        // The one split block also cancels its sibling reader.
        if let Some(split) = keys.iter().copied().find(|&k| self.is_split_block(k)) {
            for (_, sibling) in self.fetches.iter() {
                if sibling.pending_shares().any(|s| s.block.key == split) {
                    collect(&mut keys, sibling);
                }
            }
        }
        keys
    }

    pub(super) fn discard_fetch(&mut self, id: FetchId, cancel: bool) {
        // Removal closes the transport to late events. Only an issued worker
        // lease can outlive it, cancelling until the worker acknowledges.
        let Some(fetch) = self.fetches.remove(&id) else {
            return;
        };
        self.network.end(id, false);
        if fetch.phase == crate::FetchPhase::Prepared {
            self.pending_actions.retain(|a| {
                !matches!(a,
                Action::Fetch { id: fid, .. } | Action::DecodeFetch { id: fid, .. } if *fid == id)
            });
        }
        let cancel = cancel && fetch.phase.is_issued();
        self.producer_ended(id, &fetch, false);
        if cancel {
            self.decode_pool.cancel(id);
        } else {
            self.decode_pool.withdraw(id);
        }
        for share in fetch.pending_shares() {
            if self.current_decoder(share) {
                self.forget_block(share.block.key);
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
        let was_split = self.is_split_block(key);
        self.drop_if(&key, |_| true);
        if was_split {
            let siblings: Vec<_> = self
                .fetches
                .iter()
                .filter(|(_, f)| f.pending_shares().any(|s| s.block.key == key))
                .map(|(&id, _)| id)
                .collect();
            for id in siblings {
                self.discard_fetch(id, true);
            }
        }
    }

    pub(super) fn reclaim_ranges(&mut self) {
        if self.query.as_ref().and_then(|q| q.phase.run()).is_some() {
            // Background tails a block of this plan still needs are reclaimed.
            let claims: Vec<_> = self
                .fetches
                .iter()
                .filter(|(_, f)| f.is_background() && !f.compressed_only())
                .map(|(&id, _)| id)
                .collect();
            for id in claims {
                self.reassign_fetch(id);
            }
        }
    }

    pub(super) fn reconcile_ranges(&mut self) {
        self.reclaim_ranges();
        self.limit_detached();
    }

    pub(super) fn limit_detached(&mut self) {
        self.limit_speculative();
        // Prefer the shortest tail across ALL generations, breaking ties by ID.
        // Leave at least one connection available for foreground work, both
        // engine-wide and in the tail's own HTTP/1.1 origin pool.
        let budget = self.budget();
        let pick = (self.draining_enabled && self.cfg.retain_warm && budget.allows_any_drain())
            .then(|| {
                self.fetches
                    .best_drain_candidate(|id| budget.drain_fits(id))
            })
            .flatten();
        self.fetches.elect_drain(pick);
        let cancel: Vec<_> = self
            .fetches
            .iter()
            .filter(|(_, f)| f.owner() == Some(FetchOwner::Detached))
            .map(|(&id, _)| id)
            .collect();
        for id in cancel {
            self.discard_fetch(id, true);
        }
        self.assert_arena_accounting();
    }

    /// Bytes that still belong to this query. A read may straddle a shared prefix.
    pub fn foreground_bytes(&self, id: FetchId, len: usize) -> usize {
        self.fetches.foreground_bytes(id, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;
    use rg_core::SourceId;
    use rg_transport::Fetch;

    fn detached(received: u64, remaining: u64) -> Fetch {
        let mut f = Fetch::blocks(
            SourceId(1),
            100..100 + received + remaining,
            Vec::new(),
            FetchOwner::Detached,
            DrainPolicy::default(),
        );
        f.cursor = 100 + received;
        f.issued()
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
            assert_eq!(engine.fetches.draining(), Some(survivor));
            assert_eq!(engine.fetches.len(), 1);
        }
    }

    #[test]
    fn registered_origin_transport_sets_the_initial_drain_policy() {
        let mut engine = Engine::new(Config::default());
        assert_eq!(
            engine.initial_drain_policy(SourceId(1)),
            DrainPolicy::default()
        );
        engine.set_transport(SourceId(1), 7, crate::Transport::Multiplexed);
        assert_eq!(
            engine.initial_drain_policy(SourceId(1)),
            DrainPolicy::MULTIPLEXED
        );
        engine.set_transport(SourceId(1), 7, crate::Transport::Http1 { connections: 6 });
        assert_eq!(
            engine.initial_drain_policy(SourceId(1)),
            DrainPolicy::default()
        );
    }

    #[test]
    fn a_drain_must_leave_its_http1_origin_a_foreground_connection() {
        for (connections, survivor) in [(2, None), (3, Some(FetchId(2)))] {
            let mut engine = Engine::new(Config::default());
            engine.set_transport(SourceId(1), 1, crate::Transport::Http1 { connections });
            let mut live = Fetch::blocks(
                SourceId(1),
                100..102,
                Vec::new(),
                FetchOwner::Foreground,
                DrainPolicy::default(),
            );
            live.cursor = 101;
            engine.fetches.insert(FetchId(1), live);
            engine.fetches.insert(FetchId(2), detached(100, 1));
            engine.limit_detached();
            assert_eq!(engine.fetches.draining(), survivor);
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
    fn preemption_precedes_delivery_and_headers_release_the_gate() {
        use crate::{FetchPhase, WorkBudget};
        let mut e = Engine::new(Config::default());
        let source = SourceId(1);
        e.set_transport(source, 1, crate::Transport::Multiplexed);
        e.submit_probe(&[source]);
        // A multiplexed link keeps the nearer speculative completion.
        for n in [10, 11] {
            e.fetches.insert(
                FetchId(n),
                Fetch::blocks(
                    source,
                    0..n,
                    vec![],
                    FetchOwner::Speculative,
                    DrainPolicy::MULTIPLEXED,
                )
                .issued(),
            );
        }
        let len = 1 << 20;
        for start in [0, 2 * len] {
            e.planned_ranges.push_back(crate::CoalescedRange {
                source,
                object: rg_core::ObjectId::ROOT,
                start,
                end: start + len,
                blocks: vec![],
            });
        }
        let request = e.dispatch_range().unwrap();
        let Action::Fetch { id, .. } = request else {
            panic!("expected range")
        };
        e.pending_actions.push_back(request);
        assert!(matches!(
            e.poll(WorkBudget(0)),
            Action::Cancel { id: FetchId(11) }
        ));
        assert_eq!(e.fetches[&id].phase, FetchPhase::Prepared);
        assert!(e.dispatch_range().is_none());
        assert!(matches!(e.poll_held(WorkBudget(0)), Action::Fetch { id: i, .. } if i == id));
        assert_eq!(e.fetches[&id].phase, FetchPhase::Held);
        assert!(e.dispatch_range().is_none());
        e.ack_fetch(id);
        assert_eq!(e.fetches[&id].phase, FetchPhase::AwaitingHeaders);
        assert!(e.dispatch_range().is_none());
        e.response_begin(
            id,
            &crate::ResponseMeta {
                status: 206,
                content_range_start: Some(0),
                content_length: Some(len),
                content_range_end_inclusive: Some(len - 1),
                complete_length: Some(3 * len),
                validator: None,
            },
        )
        .unwrap();
        assert_eq!(e.fetches[&id].phase, FetchPhase::Streaming);
        assert!(
            matches!(e.dispatch_range(), Some(Action::Fetch { offset, .. }) if offset == 2 * len)
        );
        e.fetches.advance(id, len).unwrap();
        e.fetch_end(id, Ok(()));
        assert!(!e.has_fetch(id));
        assert!(e.pending_actions.is_empty());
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
        assert_eq!(engine.fetches.draining(), Some(FetchId(3)));
        engine.fetches.insert(FetchId(5), detached(100, 1));
        engine.fetches.insert(FetchId(4), detached(100, 1));
        engine.supersede_active();
        assert_eq!(engine.fetches.draining(), Some(FetchId(4)));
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
        assert!(engine.fetches.draining().is_none());
    }

    fn streaming_block(engine: &mut Engine, key: BlockKey, split: bool) {
        use cogzilla_raster::SampleType;
        use rg_format::{BandLayout, BlockEncoding, SampleEncoding};
        use rg_format::{BlockSpec, StreamBlockDecoder};
        let spec = BlockSpec {
            width: 1,
            height: 1,
            sample_type: SampleType::Uint8,
            layout: rg_format::SampleLayout::Interleaved { spp: 1 },
            band_layout: BandLayout::Together,
            encoding: BlockEncoding::Raw,
            predictor: SampleEncoding::None,
            byte_order: rg_core::ByteOrder::Little,
            interpretation: rg_format::SampleInterpretation::Gray,
            nodata: None,
        };
        let feed = if split {
            crate::Feed::Split {
                middle: 0,
                end: 1,
                tail: Vec::with_capacity(64),
            }
        } else {
            crate::Feed::Single
        };
        let state = crate::BlockState::Decoding {
            decoder: StreamBlockDecoder::new(spec).unwrap(),
            allocated_bytes: 1,
            feed,
        };
        engine.arena.charge(state.allocated_bytes());
        engine.blocks.insert(
            key,
            crate::CachedBlock {
                bytes_seen: 0,
                last_ingest: 0,
                state,
                generation: 0,
                last_touch: 0,
            },
        );
    }

    fn block_key(n: u32) -> BlockKey {
        BlockKey {
            source: SourceId(1),
            ifd: 0,
            block_idx: n,
        }
    }

    fn feeder(key: BlockKey, owner: FetchOwner) -> Fetch {
        let mut f = Fetch::blocks(
            SourceId(1),
            0..10,
            vec![rg_transport::CoalescedBlock {
                object: rg_core::ObjectId::ROOT,
                key,
                offset: 0,
                len: 10,
            }],
            owner,
            DrainPolicy::default(),
        );
        // Some progress, so a detached tail is eligible for the drain election.
        f.cursor = 4;
        f
    }

    #[test]
    fn rejected_budget_preserves_disposable_memory_and_drain() {
        let mut e = Engine::new(Config::default());
        e.set_decode_pool(1, 3 << 20, 64, 1, 2).unwrap();
        let capacity = e.decode_pool.capacity();
        let (warm, drain, live) = (block_key(0), block_key(1), block_key(2));
        for key in [warm, drain, live] {
            streaming_block(&mut e, key, false);
        }
        e.decode_block_chunk(warm, &[42], true).unwrap();
        assert_eq!(e.residency(&warm), Some(Residency::Warm));
        e.fetches
            .insert(FetchId(1), feeder(drain, FetchOwner::Draining).issued());
        e.readout_cache.seed_pixel(&mut e.arena);
        e.block_buf_pool.push(Vec::with_capacity(8));
        e.pool_bytes = e.block_buf_pool[0].capacity();
        e.arena.charge(e.pool_bytes);
        let before = (e.arena.used(), e.arena.budget(), e.pool_bytes);

        assert!(matches!(
            e.try_set_budget(capacity, 1),
            Err(ExecError::DecodeProtocol(
                "budget smaller than live reservations"
            ))
        ));
        assert_eq!((e.arena.used(), e.arena.budget(), e.pool_bytes), before);
        assert_eq!(e.readout_cache.bytes, 6);
        assert_eq!(e.residency(&warm), Some(Residency::Warm));
        assert_eq!(e.fetches.draining(), Some(FetchId(1)));
        assert!(e.pending_actions.is_empty());
        e.assert_arena_accounting();

        // Only the one-byte foreground decoder must survive.
        e.try_set_budget(capacity + 1, 1).unwrap();
        assert_eq!(e.arena.used(), 1);
        assert!(e.blocks.contains_key(&live));
        assert!(e.fetches.draining().is_none());
        e.assert_arena_accounting();
    }

    #[test]
    fn rejected_budget_without_decode_pool_is_atomic() {
        let mut e = Engine::new(Config::default());
        assert_eq!(e.decode_pool.capacity(), 0);
        let live = block_key(0);
        streaming_block(&mut e, live, false);
        assert!(e.arena.used() > 0);
        let before = (e.arena.used(), e.arena.budget(), e.cfg.arena_bytes);

        assert!(matches!(
            e.try_set_budget(0, 1),
            Err(ExecError::DecodeProtocol(
                "budget smaller than live reservations"
            ))
        ));
        assert_eq!(
            (e.arena.used(), e.arena.budget(), e.cfg.arena_bytes),
            before
        );
        assert!(e.blocks.contains_key(&live));
        e.assert_arena_accounting();
    }

    #[test]
    fn background_validator_change_fails_live_query_on_wiped_source() {
        let mut e = Engine::new(Config::default());
        let source = SourceId(1);
        let ifd = rg_format::fixture::IfdMetaBuilder::new(16, 16)
            .tile_size(16, 16)
            .offsets_and_counts(vec![4096], vec![64])
            .build();
        e.register_source_index(
            source,
            rg_format::fixture::CogIndexBuilder::from_ifd(ifd).build(),
        );
        // Pin an initial validator on `source`.
        let pin = crate::ResponseMeta {
            status: 206,
            content_range_start: Some(0),
            content_range_end_inclusive: Some(9),
            content_length: Some(10),
            complete_length: Some(8192),
            validator: Some("\"v1\"".into()),
        };
        e.sources.observe_response(source, &pin);
        // Submit a live query referencing `source`.
        let q = e.submit(crate::QuerySpec {
            inputs: vec![rg_plan::InputBinding::fixed(source, 0, 0)],
            window: rg_core::Rect::new(0, 0, 16, 16),
            reproj: None,
            resample: crate::ResampleMode::Nearest,
            program: rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap(),
            output: crate::OutputSpec {
                format: rg_core::PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        });
        // Attach a background (draining) fetch for `source` and deliver a changed validator.
        let bg = FetchId(99);
        e.fetches.insert(
            bg,
            feeder(
                BlockKey {
                    source,
                    ifd: 0,
                    block_idx: 0,
                },
                FetchOwner::Draining,
            )
            .issued(),
        );
        let changed = crate::ResponseMeta {
            validator: Some("\"v2\"".into()),
            ..pin
        };
        assert!(matches!(
            e.response_begin(bg, &changed),
            Err(ExecError::RangeContract(id, _)) if id == bg
        ));
        assert!(e.query.is_none());
        assert!(!e.sources.is_ready(source));
        assert!(e.pending_actions.iter().any(|a| matches!(
            a,
            Action::Failed {
                query,
                err: ExecError::SourceReplaced(s),
            } if *query == q && *s == source
        )));
    }

    #[test]
    fn superseding_a_failed_query_still_reports_its_failure() {
        for supersede in [
            Engine::supersede_active as fn(&mut Engine),
            |e: &mut Engine| {
                e.submit_probe(&[]);
            },
        ] {
            let mut e = Engine::new(Config::default());
            let q = e.submit_probe(&[]);
            e.query.as_mut().unwrap().fail(ExecError::InvalidInputs);
            supersede(&mut e);
            assert!(e.pending_actions.iter().any(|a| matches!(
                a,
                Action::Failed {
                    query,
                    err: ExecError::InvalidInputs,
                } if *query == q
            )));
        }
    }

    /// What each exit must release or preserve.
    struct Expect {
        exit: QueryExit,
        parsing_dropped: bool,
        queued_fetch_discarded: bool,
        foreground_fetch_survives: bool,
        /// Owner of the former `Detached` tail afterwards (`None` = cancelled).
        tail: Option<FetchOwner>,
    }

    #[test]
    fn query_exit_table_releases_and_preserves_per_reason() {
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let expectations = [
            // Foreground GETs become detached tails; the tail stays detached
            // because the successor reconciles it against its own plan.
            Expect {
                exit: QueryExit::Superseded,
                parsing_dropped: true,
                queued_fetch_discarded: true,
                foreground_fetch_survives: true,
                tail: Some(FetchOwner::Detached),
            },
            Expect {
                exit: QueryExit::Cancelled,
                parsing_dropped: true,
                queued_fetch_discarded: true,
                foreground_fetch_survives: false,
                tail: None,
            },
            Expect {
                exit: QueryExit::Failed,
                parsing_dropped: true,
                queued_fetch_discarded: true,
                foreground_fetch_survives: false,
                tail: None,
            },
            // Completion keeps tails, and now reconciles the drain election.
            Expect {
                exit: QueryExit::Completed,
                parsing_dropped: false,
                queued_fetch_discarded: false,
                foreground_fetch_survives: false, // unchecked: one of two tails is elected
                tail: Some(FetchOwner::Draining),
            },
        ];
        for e in expectations {
            let ctx = format!("{:?}", e.exit);
            let completed = e.exit == QueryExit::Completed;
            let mut engine = Engine::new(Config::default());
            engine.submit_probe(&[]);
            engine.histogram_cache.select(&[], &program, None, 16);
            engine.sources.want_parse(SourceId(9));
            // Orphans: no fetch feeds them (one holds a split-feed tail).
            streaming_block(&mut engine, block_key(1), false);
            streaming_block(&mut engine, block_key(2), true);
            // A tail left by an earlier generation.
            streaming_block(&mut engine, block_key(4), false);
            engine.fetches.insert(
                FetchId(2),
                feeder(block_key(4), FetchOwner::Detached).issued(),
            );
            // The query's own GET is already a tail once it has completed.
            streaming_block(&mut engine, block_key(3), false);
            let owner = if completed {
                FetchOwner::Detached
            } else {
                FetchOwner::Foreground
            };
            engine
                .fetches
                .insert(FetchId(1), feeder(block_key(3), owner).issued());
            if !completed {
                // A GET planned and queued but never handed to the host.
                streaming_block(&mut engine, block_key(5), false);
                engine
                    .fetches
                    .insert(FetchId(3), feeder(block_key(5), FetchOwner::Foreground));
                engine.pending_actions.push_back(Action::Fetch {
                    class: crate::FetchClass::Foreground,
                    object: rg_core::ObjectId::ROOT,
                    id: FetchId(3),
                    source: SourceId(1),
                    offset: 0,
                    len: 1,
                });
            }

            if completed {
                engine.query = None;
                engine.apply_exit(e.exit, None);
            } else {
                assert!(engine.query.is_some(), "{ctx}");
                engine.finish_query(e.exit);
            }

            assert!(engine.query.is_none(), "{ctx}");
            assert!(engine.histogram_cache.leased.is_empty(), "{ctx}: leases");
            assert_eq!(
                engine.sources.parser_mut(SourceId(9)).is_none(),
                e.parsing_dropped,
                "{ctx}: parsing"
            );
            assert_eq!(
                engine
                    .pending_actions
                    .iter()
                    .any(|a| matches!(a, Action::Fetch { .. })),
                !e.queued_fetch_discarded && !completed,
                "{ctx}: queued fetch action"
            );
            assert!(
                !engine.fetches.contains_key(&FetchId(3)),
                "{ctx}: queued fetch"
            );
            assert!(!engine.blocks.contains_key(&block_key(1)), "{ctx}: orphan");
            assert!(
                !engine.blocks.contains_key(&block_key(2)),
                "{ctx}: split orphan"
            );
            assert!(!engine.has_split_block(), "{ctx}: split feed");
            assert!(
                !engine.blocks.contains_key(&block_key(5)),
                "{ctx}: unissued block"
            );
            if !completed {
                assert_eq!(
                    engine.fetches.contains_key(&FetchId(1)),
                    e.foreground_fetch_survives,
                    "{ctx}: query GET"
                );
            }
            let tail = engine.fetches.get(&FetchId(2)).and_then(Fetch::owner);
            if completed {
                // One of the two detached tails is elected; the other is cancelled.
                assert!(engine.fetches.draining().is_some(), "{ctx}: drain elected");
                assert_eq!(engine.fetches.len(), 1, "{ctx}");
            } else {
                assert_eq!(tail, e.tail, "{ctx}: tail");
            }
            // A block lives exactly as long as the fetch that feeds it.
            for (id, key) in [(1, 3), (2, 4)] {
                assert_eq!(
                    engine.blocks.contains_key(&block_key(key)),
                    engine.fetches.contains_key(&FetchId(id)),
                    "{ctx}: block {key} follows fetch {id}"
                );
            }
            engine.assert_arena_accounting();
        }
    }

    #[test]
    fn supersede_restarts_mixed_object_probe_wave() {
        use crate::WorkBudget;
        use rg_core::{FetchMode, ObjectId, ReadRequest};
        use rg_format::FormatError;
        use rg_format::probe::{IndexedProbe, ProbeResponse, ProbeStep, SourceProbe};

        struct MixedProbe(bool);
        impl IndexedProbe for MixedProbe {
            fn poll(&mut self) -> Result<ProbeStep, FormatError> {
                assert!(!self.0, "polled a parser still waiting for its wave");
                self.0 = true;
                Ok(ProbeStep::Need(
                    [ObjectId::ROOT, ObjectId(7)]
                        .map(|object| ReadRequest {
                            object,
                            mode: FetchMode::Range,
                            offset: 0,
                            len: 16,
                        })
                        .to_vec(),
                ))
            }

            fn push(
                &mut self,
                _: ReadRequest,
                _: ProbeResponse<'_>,
                _: Vec<u8>,
            ) -> Result<(), FormatError> {
                unreachable!()
            }

            fn retained_meta_bytes(&self) -> usize {
                0
            }
        }

        for issued in [1, 2] {
            let mut engine = Engine::new(Config::default());
            let source = SourceId(1);
            engine.declare_reader(source, || SourceProbe::Indexed(Box::new(MixedProbe(false))));
            engine.submit_probe(&[source]);
            let mut old = BTreeSet::new();
            for _ in 0..issued {
                let Action::Fetch { id, .. } = engine.poll(WorkBudget::UNLIMITED) else {
                    panic!("expected probe request");
                };
                old.insert(id);
            }
            engine.submit_probe(&[source]);
            let mut fresh = Vec::new();
            for _ in 0..issued + 2 {
                match engine.poll(WorkBudget::UNLIMITED) {
                    Action::Cancel { id } => assert!(old.remove(&id)),
                    Action::Fetch { object, .. } => fresh.push(object),
                    other => panic!("unexpected action: {other:?}"),
                }
            }
            assert!(old.is_empty());
            assert_eq!(fresh, [ObjectId::ROOT, ObjectId(7)]);
        }
    }

    #[test]
    fn supersede_preserves_inflight_metadata_fetches_for_shared_sources() {
        use crate::WorkBudget;
        let mut engine = Engine::new(Config::default());
        let shared = SourceId(1);
        let dropped = SourceId(2);
        let added = SourceId(3);

        // Query 1: probes `shared` and `dropped`. Poll until both header GETs are issued.
        engine.submit_probe(&[shared, dropped]);
        let mut issued = std::collections::BTreeMap::new();
        for _ in 0..4 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch { id, source, .. } => {
                    issued.insert(source, id);
                }
                Action::Idle => break,
                other => panic!("unexpected action: {other:?}"),
            }
        }
        assert_eq!(issued.len(), 2);
        let shared_fid = issued[&shared];
        let dropped_fid = issued[&dropped];

        // Query 2 supersedes Query 1, sharing `shared`, dropping `dropped`, and adding `added`.
        engine.submit_probe(&[shared, added]);

        // `shared`'s in-flight metadata fetch and Parsing state survive; `dropped` is cancelled.
        assert!(
            engine.fetches.contains_key(&shared_fid),
            "shared source's in-flight metadata fetch must survive supersede"
        );
        assert!(
            !engine.fetches.contains_key(&dropped_fid),
            "unshared source's metadata fetch must be cancelled on supersede"
        );
        assert!(
            engine.sources.parser_mut(shared).is_some(),
            "shared source's Parsing state must survive supersede"
        );
        assert!(
            engine.sources.parser_mut(dropped).is_none(),
            "unshared source's Parsing state must be dropped on supersede"
        );

        // Polling Query 2 emits Cancel for `dropped` and Fetch only for `added` (NOT a duplicate for `shared`).
        let mut saw_cancel_dropped = false;
        let mut fetched_sources = Vec::new();
        for _ in 0..8 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Cancel { id } if id == dropped_fid => saw_cancel_dropped = true,
                Action::Fetch { source, .. } => fetched_sources.push(source),
                Action::Idle => break,
                other => panic!("unexpected action: {other:?}"),
            }
        }
        assert!(saw_cancel_dropped, "expected Cancel for dropped source");
        assert_eq!(
            fetched_sources,
            vec![added],
            "must only fetch newly added source, not re-fetch shared source"
        );
    }
}
