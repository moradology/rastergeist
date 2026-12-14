//! The replay index and the batched warm-victim ranking must make exactly the
//! decisions of the linear scans they replaced. Those scans are kept here
//! verbatim as the reference, selectable per engine with `reference_scans`,
//! and every test drives both and compares victims, GETs and prefetch stats.
use super::prefetch_tests::{SOURCE, block, cached, engine, index, moving, response, submit};
use super::*;
use cogzilla_codec::Compression;
use prefetch::ReplaySlab;
use rg_plan::predict::CameraForecast;

const INGEST_SLAB_BYTES: usize = 65536;
const TILE: u32 = 4;
const TILE_BYTES: u32 = TILE * TILE;

impl Engine {
    /// The scan of every compressed entry that `next_replay` replaced.
    pub(super) fn next_replay_reference(&self, budget: u64) -> Option<ReplaySlab> {
        self.prefetch.store.entries().iter().find_map(|(&k, e)| {
            let (generation, start) = e.replay()?;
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
            (take > 0).then_some(ReplaySlab {
                key: k,
                generation,
                start,
                end: start + take,
                last: start + take == e.block.len as usize,
            })
        })
    }

    /// The warm victim of one full scoring scan.
    fn warm_victim_reference(&self, protected: &BTreeSet<BlockKey>) -> Option<BlockKey> {
        self.blocks
            .iter()
            .filter(|(k, _)| self.residency(k) == Some(Residency::Warm) && !protected.contains(k))
            .min_by_key(|(key, cb)| {
                (
                    self.score_bucket(key, cb.state.allocated_bytes(), true),
                    cb.last_touch,
                    **key,
                )
            })
            .map(|(k, _)| *k)
    }

    /// `evict_for` as it was: one scoring scan of every warm block per victim.
    pub(super) fn evict_for_reference(
        &mut self,
        needed: usize,
        current_order_idx: usize,
        protected: &BTreeSet<BlockKey>,
    ) -> bool {
        self.trim_pools_for(needed);
        let reclaim = self
            .arena
            .used()
            .saturating_sub(self.arena.budget().saturating_sub(needed));
        self.readout_cache.trim(
            &mut self.arena,
            self.readout_cache.bytes.saturating_sub(reclaim),
        );
        while self.arena.used() > self.arena.budget().saturating_sub(needed)
            || needed > self.arena.budget()
        {
            if let Some(id) = self.fetches.draining() {
                self.discard_fetch(id, true);
                continue;
            }
            let victim = {
                let plan = self.query.as_ref().and_then(|q| q.plan());
                let warm = self.warm_victim_reference(protected);
                if warm.is_some() {
                    warm
                } else {
                    self.blocks
                        .iter()
                        .filter(|(k, _)| !protected.contains(k) && self.evictable_block(k))
                        .max_by_key(|(k, _)| {
                            (
                                plan.map_or(usize::MAX, |p| {
                                    p.next_use_after(**k, current_order_idx)
                                }),
                                **k,
                            )
                        })
                        .map(|(k, _)| *k)
                }
            };
            let Some(v) = victim else {
                return false;
            };
            if let Some(removed) = self.drop_if(&v, |_| true) {
                if let BlockState::Settled { block, .. } = removed.state {
                    self.recycle_block_buf(block.buf, needed);
                }
                if let Some(q) = self.query.as_mut() {
                    q.stats.blocks_evicted += 1;
                }
            }
        }
        true
    }

    /// `reclaim_warm_for` as it was: one scoring scan per victim.
    pub(super) fn reclaim_warm_for_reference(&mut self, limit: usize, headroom: usize) -> bool {
        if headroom > limit {
            return false;
        }
        let target = limit - headroom;
        if self.arena.used() <= target {
            return true;
        }
        let warm_bytes: usize = self
            .blocks
            .iter()
            .filter(|(k, _)| self.residency(k) == Some(Residency::Warm))
            .map(|(_, cb)| cb.state.allocated_bytes())
            .sum();
        let reclaimable = self
            .pool_bytes
            .saturating_add(self.readout_cache.bytes)
            .saturating_add(warm_bytes);
        if self.arena.used().saturating_sub(target) > reclaimable {
            return false;
        }
        while self.arena.used() > target {
            if let Some(buf) = self.block_buf_pool.pop() {
                let cap = buf.capacity();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena.release(cap);
            } else if let Some(buf) = self.frag_buf_pool.pop() {
                let cap = buf.capacity();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena.release(cap);
            } else if let Some(buf) = self.strip_buf_pool.pop() {
                let cap = buf.capacity() * size_of::<u32>();
                self.pool_bytes = self.pool_bytes.saturating_sub(cap);
                self.arena.release(cap);
            } else {
                break;
            }
        }
        if self.arena.used() > target {
            let excess = self.arena.used() - target;
            self.readout_cache.trim(
                &mut self.arena,
                self.readout_cache.bytes.saturating_sub(excess),
            );
        }
        while self.arena.used() > target {
            let Some(victim) = self.warm_victim_reference(&BTreeSet::new()) else {
                break;
            };
            if self.drop_if(&victim, |_| true).is_some()
                && let Some(q) = self.query.as_mut()
            {
                q.stats.blocks_evicted += 1;
            }
        }
        self.arena.used() <= target
    }
}

fn key(i: u32) -> BlockKey {
    block(i, TILE_BYTES).key
}

/// The byte every pixel of tile `i` carries.
fn tile_value(i: u32) -> u8 {
    (i % 251) as u8
}

/// Serve a GET of whole tiles with each tile's own value.
fn serve(e: &mut Engine, id: FetchId, offset: u64, len: u64) {
    let body: Vec<u8> = (offset..offset + len)
        .map(|at| tile_value(((at - 4096) / u64::from(TILE_BYTES)) as u32))
        .collect();
    e.response_begin(id, &response(offset, body.len(), "v1"))
        .unwrap();
    e.ingest_bytes(id, &body).unwrap();
    e.fetch_end(id, Ok(()));
}

/// Run the active query to completion, serving foreground GETs. Returns the
/// number of GETs and the first byte of every emitted fragment's pixels.
fn drain(e: &mut Engine) -> (usize, Vec<f32>) {
    let (mut gets, mut pixels) = (0, Vec::new());
    for _ in 0..1_000_000 {
        match e.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id, offset, len, ..
            } => {
                gets += 1;
                serve(e, id, offset, len);
            }
            Action::Emit { token, data, .. } => {
                pixels.extend(
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| f32::from_le_bytes(*p)),
                );
                e.release(token);
            }
            Action::Done { .. } => return (gets, pixels),
            Action::Yield | Action::Idle | Action::Cancel { .. } => {}
            other => panic!("unexpected action {other:?}"),
        }
    }
    panic!("query did not terminate");
}

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 33
}

/// A camera that turned around: previously visible blocks may be needed again.
fn reversed() -> CameraForecast {
    CameraForecast {
        v: [-32., 0.],
        reversal_rate: 6.,
        intent: None,
        ..moving()
    }
}

/// An engine holding `n` settled warm blocks. With `reversal`, the forecast,
/// the previous view and the prediction cone spread them over several score
/// buckets; without it, every block scores alike and only touch order ranks.
fn warm_engine(n: u32, reversal: bool, reference: bool) -> Engine {
    let mut e = engine();
    e.reference_scans = reference;
    index(&mut e, TILE, n, TILE_BYTES, Compression::None);
    submit(&mut e, Rect::new(0, 0, TILE * n, TILE));
    drain(&mut e);
    assert_eq!(e.blocks.len(), n as usize);
    let mut rng = 92;
    for i in 0..n {
        // Coarse touches leave many ties for the key to break.
        e.blocks.get_mut(&key(i)).unwrap().last_touch = lcg(&mut rng) % 64;
    }
    if reversal {
        e.set_clock_ms(10_000.);
        e.set_forecast(Some(reversed()));
        e.prefetch.previous_complete = true;
        for i in 0..n {
            let r = lcg(&mut rng);
            if r.is_multiple_of(3) {
                e.prefetch
                    .previous_view
                    .insert(key(i), 10_000. - (r % 9_000) as f64);
            }
            if r.is_multiple_of(5) {
                e.prefetch.predicted.insert(key(i), (r % 100) as f64 / 100.);
            }
            if r.is_multiple_of(7) {
                e.prefetch.recent.insert(key(i), 9_000.);
            }
        }
    }
    e
}

fn warm_keys(e: &Engine) -> BTreeSet<BlockKey> {
    e.blocks
        .keys()
        .filter(|k| e.residency(k) == Some(Residency::Warm))
        .copied()
        .collect()
}

/// Reclaim `count` warm blocks one call at a time, returning them in order.
fn reclaim_one_by_one(e: &mut Engine, count: usize) -> Vec<BlockKey> {
    let mut order = Vec::new();
    for _ in 0..count {
        let before = warm_keys(e);
        let limit = e.arena.used() - 1;
        assert!(e.reclaim_warm_for(limit, 0));
        let gone: Vec<_> = before.difference(&warm_keys(e)).copied().collect();
        assert_eq!(gone.len(), 1, "one tile over the limit evicts one block");
        order.push(gone[0]);
    }
    order
}

#[test]
fn batched_warm_reclaim_evicts_the_reference_victims_in_reference_order() {
    for n in [1024, 4096] {
        for reversal in [false, true] {
            let probe = warm_engine(n, reversal, false);
            let buckets: BTreeSet<_> = (0..n)
                .map(|i| probe.score_bucket(&key(i), TILE_BYTES as usize, true))
                .collect();
            if reversal {
                assert!(
                    buckets.len() >= 4,
                    "reversal must spread scores: {buckets:?}"
                );
            } else {
                assert_eq!(buckets, BTreeSet::from([0]));
            }
            let block_bytes = probe.arena.used() / n as usize;

            // Victim by victim, the batched ranking and the per-victim scan agree.
            let order = reclaim_one_by_one(&mut warm_engine(n, reversal, true), 160);
            assert_eq!(
                order,
                reclaim_one_by_one(&mut warm_engine(n, reversal, false), 160)
            );
            // The oracle: ascending (score, touch, key) over the initial state.
            let mut ranked: Vec<_> = (0..n)
                .map(|i| {
                    (
                        probe.score_bucket(&key(i), TILE_BYTES as usize, true),
                        probe.blocks[&key(i)].last_touch,
                        key(i),
                    )
                })
                .collect();
            ranked.sort_unstable();
            let ranked: Vec<_> = ranked.into_iter().map(|(_, _, k)| k).collect();
            assert_eq!(order, ranked[..160]);

            // The complete pop sequence of `warm_victims` matches the oracle
            // and the reference single-victim sequence element-for-element.
            let mut heap = probe.warm_victims(&BTreeSet::new());
            let mut popped = Vec::with_capacity(heap.len());
            while let Some(std::cmp::Reverse((_, _, k))) = heap.pop() {
                popped.push(k);
            }
            assert_eq!(popped, ranked);
            let mut ref_engine = warm_engine(n, reversal, true);
            let mut ref_order = Vec::with_capacity(n as usize);
            while let Some(v) = ref_engine.warm_victim_reference(&BTreeSet::new()) {
                assert!(ref_engine.drop_if(&v, |_| true).is_some());
                ref_order.push(v);
            }
            assert_eq!(popped, ref_order);

            // One batched call evicts exactly the first `victims` of that order.
            for victims in [1, 2, 127, 128] {
                let expected: BTreeSet<_> = (0..n)
                    .map(key)
                    .filter(|k| !order[..victims].contains(k))
                    .collect();
                for reference in [true, false] {
                    let mut e = warm_engine(n, reversal, reference);
                    let limit = e.arena.used() - victims * block_bytes;
                    assert!(e.reclaim_warm_for(limit, 0));
                    assert_eq!(e.arena.used(), limit);
                    assert_eq!(warm_keys(&e), expected);
                    e.assert_arena_accounting();
                }
            }
            // An unreachable target mutates nothing.
            let mut e = warm_engine(n, reversal, false);
            assert!(!e.reclaim_warm_for(0, 1));
            let used = e.arena.used();
            e.block_buf_pool.clear();
            assert!(!e.reclaim_warm_for(used, used + 1));
            assert_eq!(e.blocks.len(), n as usize);
        }
    }
}

/// Start a query over tiles `first..first + count` of a warm engine and run it
/// until some of its units executed, so its blocks split into pinned, live
/// and (once fully used) warm.
fn partial_query(e: &mut Engine, first: u32, count: u32, polls: usize) {
    submit(e, Rect::new(TILE * first, 0, TILE * (first + count), TILE));
    for _ in 0..polls {
        match e.poll(WorkBudget(1)) {
            Action::Emit { token, .. } => e.release(token),
            Action::Yield | Action::Idle => {}
            other => panic!("unexpected action {other:?}"),
        }
    }
}

#[test]
fn batched_eviction_matches_the_reference_and_never_takes_protected_or_pinned_blocks() {
    for n in [1024, 4096] {
        for reversal in [false, true] {
            // Blocks 100..148 belong to an active query: none is warm unless
            // every one of its uses already ran.
            let build = |reference| {
                let mut e = warm_engine(n, reversal, reference);
                partial_query(&mut e, 100, 48, 40);
                e
            };
            let probe = build(false);
            let pinned: BTreeSet<_> = (100..148)
                .map(key)
                .filter(|k| probe.residency(k) == Some(Residency::Pinned))
                .collect();
            let live: BTreeSet<_> = (100..148)
                .map(key)
                .filter(|k| probe.residency(k) == Some(Residency::Live))
                .collect();
            assert!(!pinned.is_empty() || !live.is_empty());
            let warm = warm_keys(&probe);
            // Protect every eleventh warm block: eviction must walk around them.
            let protected: BTreeSet<_> = warm.iter().copied().step_by(11).collect();
            let block_bytes = probe.blocks[&key(0)].state.allocated_bytes();

            // The reference rescans per victim: drain the whole cache only
            // at the smaller size.
            let all_warm = warm.len() - protected.len();
            let drain_all = n == 1024;
            for victims in [1, 128, all_warm] {
                if victims == all_warm && !drain_all {
                    continue;
                }
                let run = |reference| {
                    let mut e = build(reference);
                    e.trim_pools_for(e.arena.budget());
                    let needed = e.arena.free() + victims * block_bytes;
                    let done = e.evict_for(needed, 0, &protected);
                    e.assert_arena_accounting();
                    let evicted = e.query.as_ref().unwrap().stats.blocks_evicted;
                    let kept: Vec<_> = e.blocks.keys().copied().collect();
                    (done, evicted, kept, e.arena.used(), e.pool_bytes)
                };
                let (reference, batched) = (run(true), run(false));
                assert_eq!(
                    reference, batched,
                    "n={n} reversal={reversal} victims={victims}"
                );
                let kept: BTreeSet<_> = batched.2.iter().copied().collect();
                assert!(batched.0);
                assert!(protected.is_subset(&kept));
                assert!(pinned.is_subset(&kept));
                assert!(live.is_subset(&kept), "warm blocks go before live ones");
                assert!(batched.1 as usize >= victims);
            }
            if !drain_all {
                continue;
            }
            // With every warm block gone, eviction falls back to live blocks
            // exactly as before, and still refuses pinned ones.
            let run = |reference| {
                let mut e = build(reference);
                let done = e.evict_for(e.arena.budget(), 0, &BTreeSet::new());
                let kept: Vec<_> = e.blocks.keys().copied().collect();
                (done, kept, e.arena.used())
            };
            let (reference, batched) = (run(true), run(false));
            assert_eq!(reference, batched);
            assert!(pinned.iter().all(|k| batched.1.contains(k)));
            assert!(warm.iter().all(|k| !batched.1.contains(k)));
        }
    }
}

/// `entries` complete compressed entries, of which the tiles `0..active` are
/// demanded by a query and replay. The rest sit on both sides of them in key
/// order and never replay.
fn replay_engine(entries: u32, active: u32, reference: bool) -> Engine {
    let mut e = engine();
    e.reference_scans = reference;
    e.cfg.compressed_bytes = 64 << 20;
    index(&mut e, TILE, active.max(1), TILE_BYTES, Compression::None);
    let filler = entries - active;
    for i in 0..filler {
        let source = SourceId(if i % 2 == 0 { 1 } else { 9 });
        let mut b = block(i, TILE_BYTES);
        b.key.source = source;
        cached(&mut e, b);
    }
    for i in 0..active {
        cached(&mut e, block(i, TILE_BYTES));
        let bytes = vec![tile_value(i); TILE_BYTES as usize];
        *e.prefetch.store.entry_mut(&key(i)).unwrap().bytes_mut() = bytes;
    }
    assert_eq!(e.prefetch.store.entries().len(), entries as usize);
    e
}

#[test]
fn replay_index_selects_the_reference_slab_on_every_poll() {
    for entries in [1024, 4096] {
        for active in [0, 1, 16] {
            let mut outcomes = Vec::new();
            for reference in [true, false] {
                let mut e = replay_engine(entries, active, reference);
                e.prefetch.store.assert_replay_index();
                assert_eq!(e.next_replay(u64::MAX), None);
                assert!(!e.replay_slab(u64::MAX).unwrap());
                submit(&mut e, Rect::new(0, 0, TILE * active.max(1), TILE));
                let (mut gets, mut pixels, mut slabs, mut peak) = (0, Vec::new(), Vec::new(), 0);
                loop {
                    e.prefetch.store.assert_replay_index();
                    peak = peak.max(e.prefetch.store.replaying().count());
                    // Every budget a poll can pass selects the same slab.
                    for budget in [1, 5, u64::MAX] {
                        assert_eq!(e.next_replay(budget), e.next_replay_reference(budget));
                    }
                    slabs.extend(e.next_replay(3));
                    // A small budget splits each tile over several slabs.
                    match e.poll(WorkBudget(3)) {
                        Action::Fetch {
                            id, offset, len, ..
                        } => {
                            gets += 1;
                            serve(&mut e, id, offset, len);
                        }
                        Action::Emit { token, data, .. } => {
                            pixels.extend_from_slice(&data);
                            e.release(token);
                        }
                        Action::Done { .. } => break,
                        Action::Yield | Action::Idle | Action::Cancel { .. } => {}
                        other => panic!("unexpected action {other:?}"),
                    }
                }
                e.prefetch.store.assert_replay_index();
                assert_eq!(e.prefetch.store.replaying().count(), 0);
                assert_eq!(peak, active as usize);
                // Replayed tiles are never fetched; with none cached, one GET.
                assert_eq!(gets, usize::from(active == 0));
                let stats = e.prefetch_stats();
                assert_eq!(stats.hit_blocks, u64::from(active));
                assert_eq!(stats.miss_bytes, 0);
                let expected: Vec<u8> = (0..active.max(1))
                    .flat_map(|i| f32::from(tile_value(i)).to_le_bytes())
                    .collect();
                assert_eq!(pixels.len(), expected.len() * TILE_BYTES as usize);
                assert!(pixels.chunks(4).all(|p| expected.chunks(4).any(|q| p == q)));
                outcomes.push((gets, pixels, slabs, format!("{stats:?}")));
            }
            assert_eq!(
                outcomes[0], outcomes[1],
                "entries={entries} active={active}"
            );
        }
    }
}

#[test]
fn replay_index_follows_every_cursor_change_and_removal() {
    let mut e = replay_engine(64, 16, false);
    submit(&mut e, Rect::new(0, 0, TILE * 16, TILE));
    while e.prefetch.store.replaying().count() < 16 {
        assert!(matches!(
            e.poll(WorkBudget(1)),
            Action::Yield | Action::Idle
        ));
    }
    // Removal, in whichever way an entry leaves the store.
    e.remove_compressed(key(3), prefetch::RemovalCause::Cancelled);
    e.prefetch.store.assert_replay_index();
    assert_eq!(e.prefetch.store.replaying().count(), 15);
    // A replay holds the slab it is feeding even when its entry is removed.
    let slab = e.next_replay(u64::MAX).unwrap();
    assert_eq!(slab.key, key(0));
    assert!(e.replay_slab(u64::MAX).unwrap());
    e.prefetch.store.assert_replay_index();
    assert_eq!(e.prefetch.store.entries()[&key(0)].replay(), None);
    // Ending the query ends every replay at once.
    e.cancel_active();
    e.prefetch.store.assert_replay_index();
    assert_eq!(e.prefetch.store.replaying().count(), 0);
    let reserved = e.prefetch.store.reserved;
    e.clear_source_prefetch(SOURCE);
    e.prefetch.store.assert_replay_index();
    assert_eq!(
        e.prefetch.store.reserved,
        reserved - 15 * u64::from(TILE_BYTES)
    );
    let charge: u64 = e
        .prefetch
        .store
        .entries()
        .values()
        .map(|e| e.charge())
        .sum();
    assert_eq!(e.prefetch.store.reserved, charge);
}

/// One engine panning a 16-tile viewport right across the strip and back
/// under a tight arena and compressed budget, with speculative GETs that
/// arrive in two halves. Returns every observable decision.
fn pan_and_reverse(reference: bool, tiles: u32) -> (Vec<String>, PanTotals) {
    const VIEW: u32 = 16;
    let mut e = Engine::new(Config {
        arena_bytes: 2 << 10,
        compressed_bytes: 24 * TILE_BYTES as usize,
        ..Default::default()
    });
    e.reference_scans = reference;
    e.set_prefetch(PrefetchPolicy {
        enabled: true,
        ..Default::default()
    });
    e.set_transport(SOURCE, 1, Transport::Multiplexed);
    index(&mut e, TILE, tiles, TILE_BYTES, Compression::None);
    let mut log = Vec::new();
    let mut totals = PanTotals::default();
    // Speculative GETs whose second half is still owed.
    let mut owed: Vec<(FetchId, u64, u64)> = Vec::new();
    // Turn around short of the strip's end: the blocks fetched ahead of the
    // turn are never shown, and resolve as waste when they are evicted or expire.
    let turn = (tiles - VIEW) / 4 * 3 / 4;
    let path = (0..=turn).chain((0..turn).rev());
    for (step, at) in path.enumerate() {
        let x = at * 4 * TILE;
        let right = step as u32 <= turn;
        e.set_clock_ms(step as f64 * 1500.);
        let bounds = [
            f64::from(x),
            0.,
            f64::from(x + VIEW * TILE),
            f64::from(TILE),
        ];
        e.set_forecast(Some(CameraForecast {
            bounds,
            viewport_px: [VIEW * TILE, TILE],
            // Every fifth forecast is a feint against the real motion: its
            // speculative blocks go unused and are evicted or expire.
            v: [
                if right == (step % 5 != 4) {
                    160.
                } else {
                    -160.
                },
                0.,
            ],
            reversal_rate: if right { 1. } else { 4. },
            intent: None,
            ..moving()
        }));
        submit(&mut e, Rect::new(x, 0, x + VIEW * TILE, TILE));
        let mut done = false;
        let mut idle = 0;
        while idle < 4 {
            e.prefetch.store.assert_replay_index();
            for budget in [1, u64::MAX] {
                assert_eq!(e.next_replay(budget), e.next_replay_reference(budget));
            }
            totals.replay_polls += usize::from(e.prefetch.store.replaying().next().is_some());
            let action = e.poll(WorkBudget(64));
            match &action {
                Action::Fetch {
                    class,
                    id,
                    offset,
                    len,
                    ..
                } => {
                    log.push(format!("{step} GET {class:?} {offset}+{len}"));
                    if *class == FetchClass::Speculative {
                        totals.speculative_gets += 1;
                        let half = len / 2;
                        let body: Vec<u8> = (*offset..offset + len)
                            .map(|at| tile_value(((at - 4096) / u64::from(TILE_BYTES)) as u32))
                            .collect();
                        e.response_begin(*id, &response(*offset, body.len(), "v1"))
                            .unwrap();
                        e.ingest_bytes(*id, &body[..half as usize]).unwrap();
                        owed.push((*id, *offset + half, len - half));
                    } else {
                        totals.foreground_gets += 1;
                        serve(&mut e, *id, *offset, *len);
                    }
                }
                Action::Emit {
                    token, rect, data, ..
                } => {
                    log.push(format!("{step} EMIT {rect:?} {:?}", &data[..4]));
                    e.release(*token);
                }
                Action::Done { stats, .. } => {
                    totals.evicted += stats.blocks_evicted;
                    log.push(format!("{step} DONE evicted={}", stats.blocks_evicted));
                    done = true;
                    // Predict from the view that just rendered.
                    e.forecast_tick();
                }
                Action::Cancel { id } => {
                    log.push(format!("{step} CANCEL {id:?}"));
                    owed.retain(|(owed, ..)| owed != id);
                }
                Action::Yield => {}
                Action::Idle => {
                    idle += 1;
                    // The rest of each parked speculative body lands while the
                    // next view may already be replaying its first half.
                    if done || idle == 2 {
                        for (id, offset, len) in owed.drain(..) {
                            if !e.has_fetch(id) {
                                continue;
                            }
                            let body: Vec<u8> = (offset..offset + len)
                                .map(|at| tile_value(((at - 4096) / u64::from(TILE_BYTES)) as u32))
                                .collect();
                            e.ingest_bytes(id, &body).unwrap();
                            e.fetch_end(id, Ok(()));
                        }
                    }
                    if !done && idle >= 4 {
                        panic!("step {step} stalled");
                    }
                }
                other => panic!("unexpected action {other:?}"),
            }
            if !matches!(action, Action::Idle) {
                idle = 0;
            }
        }
        let blocks: Vec<u32> = e.blocks.keys().map(|k| k.block_idx).collect();
        let stored: Vec<u32> = e
            .prefetch
            .store
            .entries()
            .keys()
            .map(|k| k.block_idx)
            .collect();
        log.push(format!("{step} blocks {blocks:?} stored {stored:?}"));
        e.assert_arena_accounting();
    }
    let stats = e.prefetch_stats();
    log.push(format!("{stats:?}"));
    totals.hit_blocks = stats.hit_blocks;
    totals.waste_bytes = stats.miss_bytes;
    (log, totals)
}

#[derive(Debug, Default, PartialEq)]
struct PanTotals {
    foreground_gets: usize,
    speculative_gets: usize,
    evicted: u32,
    hit_blocks: u64,
    waste_bytes: u64,
    replay_polls: usize,
}

#[test]
fn camera_reversal_keeps_gets_evictions_and_speculative_waste_identical() {
    let (reference_log, reference) = pan_and_reverse(true, 256);
    let (log, totals) = pan_and_reverse(false, 256);
    for (i, (a, b)) in reference_log.iter().zip(&log).enumerate() {
        assert_eq!(a, b, "first divergence at event {i}");
    }
    assert_eq!(reference_log.len(), log.len());
    assert_eq!(reference, totals);
    // The scenario must exercise what it compares.
    assert!(totals.foreground_gets > 0 && totals.speculative_gets > 0);
    assert!(totals.evicted > 0 && totals.hit_blocks > 0 && totals.replay_polls > 0);
    assert!(totals.waste_bytes > 0);
}

/// Replays start, move, end and vanish in arbitrary key order: the index
/// stays exact and sorted, and selection keeps matching the full scan.
#[test]
fn replay_index_stays_sorted_under_arbitrary_cursor_updates() {
    let mut e = engine();
    let blocks: Vec<_> = (0..64).map(|i| block(i, TILE_BYTES)).collect();
    for &b in &blocks {
        cached(&mut e, b);
    }
    let (mut rng, mut most) = (7, 0);
    for step in 0..4000 {
        let r = lcg(&mut rng);
        let b = blocks[(r % 64) as usize];
        match (r >> 8) % 8 {
            0..=3 => {
                let cursor = Some((1, (r >> 16) as usize % 16));
                e.prefetch.store.set_replay(&b.key, cursor);
            }
            4 => e.prefetch.store.set_replay(&b.key, None),
            5 => e.remove_compressed(b.key, prefetch::RemovalCause::Cancelled),
            6 if step % 50 == 6 => drop(e.prefetch.store.take_replays()),
            _ => {
                if !e.prefetch.store.entries().contains_key(&b.key) {
                    cached(&mut e, b);
                }
            }
        }
        e.prefetch.store.assert_replay_index();
        let visited: Vec<_> = e.prefetch.store.replaying().map(|(k, _)| k).collect();
        let scanned: Vec<_> = e
            .prefetch
            .store
            .entries()
            .iter()
            .filter(|(_, e)| e.replay().is_some())
            .map(|(k, _)| *k)
            .collect();
        assert_eq!(visited, scanned);
        most = most.max(visited.len());
        for budget in [1, u64::MAX] {
            assert_eq!(e.next_replay(budget), e.next_replay_reference(budget));
        }
    }
    assert!(most >= 16, "only {most} concurrent replays");
}
