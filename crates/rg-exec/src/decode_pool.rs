//! The planner's shadow of each worker's live memory. Withdrawal refunds a
//! reservation immediately. Issued work stays charged until disposal is acknowledged.
use super::*;
use rg_decode::{BlockDescriptor, FetchDescriptor};

pub(super) struct WaitForCredit;
type Tables = Vec<(SourceId, u16, Vec<u8>)>;
type Assignment = Result<(u8, Tables), WaitForCredit>;

#[derive(Debug)]
pub struct WorkerLedger {
    budget: usize,
    fixed: usize,
    reserved: usize,
    load: u64,
    alive: bool,
    tables: BTreeMap<(SourceId, u16), TableRevision>,
}

impl WorkerLedger {
    pub fn used(&self) -> usize {
        self.fixed + self.reserved
    }
    pub fn reserved(&self) -> usize {
        self.reserved
    }
    pub fn budget(&self) -> usize {
        self.budget
    }
}

// Worker registries are immutable within a lifetime. Once an index is
// replaced, a lane with its old DQT/DHT data cannot serve the new JPEGs.
#[derive(Debug)]
enum TableRevision {
    Queued { id: FetchId, bytes: usize },
    Current,
    Replaced,
}

struct Lease {
    worker: u8,
    epoch: u32,
    blocks: BTreeMap<(BlockKey, u32), (u64, u32, usize, u64)>,
    cancelling: bool,
    overhead: usize,
    reserved_overlap: usize,
}

#[derive(Default)]
pub struct DecodePool {
    workers: Vec<WorkerLedger>,
    leases: BTreeMap<FetchId, Lease>,
    pub(super) slab_bytes: usize,
    pub(super) window_rows: u16,
}

impl DecodePool {
    pub(super) fn live_lanes(&self) -> usize {
        self.workers.iter().filter(|w| w.alive).count()
    }

    pub fn workers(&self) -> &[WorkerLedger] {
        &self.workers
    }

    pub(super) fn invalidate_tables(&mut self, source: SourceId) {
        for w in &mut self.workers {
            for (_, revision) in w.tables.range_mut((source, 0)..=(source, u16::MAX)) {
                // Keep queued reservations intact for withdraw to refund.
                if matches!(revision, TableRevision::Current) {
                    *revision = TableRevision::Replaced;
                }
            }
        }
    }

    pub(super) fn capacity(&self) -> usize {
        self.workers.iter().map(WorkerLedger::budget).sum()
    }

    pub(super) fn new(n: u8, budget: usize, slab: u32, slabs: u16, rows: u16) -> Option<Self> {
        if n == 0 {
            return Some(Self::default());
        }
        let fixed = (slab as usize)
            .checked_mul(slabs.into())?
            .checked_add(rg_decode::STAGING_BYTES)?;
        if fixed > budget || slab == 0 || slabs == 0 {
            return None;
        }
        budget.checked_mul(n.into())?;
        Some(Self {
            workers: (0..n)
                .map(|_| WorkerLedger {
                    budget,
                    fixed,
                    reserved: 0,
                    load: 0,
                    alive: true,
                    tables: BTreeMap::new(),
                })
                .collect(),
            leases: BTreeMap::new(),
            slab_bytes: slab as usize,
            window_rows: rows,
        })
    }

    // Keep a span indivisible. Account table installations before choosing a
    // lane, including the initial copy of tables retained by its JPEG codec.
    pub(super) fn assign(
        &mut self,
        desc: &FetchDescriptor,
        tables: &BTreeMap<(SourceId, u16), &[u8]>,
    ) -> Option<Assignment> {
        let mut blocks = BTreeMap::new();
        let overhead = rg_decode::fetch_overhead(desc.blocks.len())?;
        let mut cost = 0u64;
        for b in &desc.blocks {
            let charge = b.footprint_with_tables(
                tables
                    .get(&(b.key.source, b.key.ifd))
                    .map_or(0, |t| t.len()),
            )?;
            let weight = match b.spec.compression {
                cogzilla_codec::Compression::None => 1,
                cogzilla_codec::Compression::Jpeg => 5,
                _ => 3,
            };
            let work = (b.spec.total_decoded_bytes().ok()? as u64).checked_mul(weight)?;
            cost = cost.checked_add(work)?;
            blocks.insert((b.key, b.generation), (b.offset, b.len, charge, work));
        }
        let reserved_overlap = rg_decode::max_overlap_footprint(
            blocks
                .values()
                .map(|&(offset, len, charge, _)| (offset, len, charge)),
        )?;
        let bytes = overhead.checked_add(reserved_overlap)?;
        // A temporarily full lane waits for an ACK. A span which cannot
        // fit even an idle lane must use the planner's local codec.
        let candidates = self.workers.iter().enumerate().filter_map(|(i, w)| {
            if desc.blocks.iter().any(|b| {
                b.spec.compression == cogzilla_codec::Compression::Jpeg
                    && matches!(
                        w.tables.get(&(b.key.source, b.key.ifd)),
                        Some(TableRevision::Replaced)
                    )
            }) {
                return None;
            }
            let need = tables
                .iter()
                .filter(|(k, _)| !w.tables.contains_key(k))
                .try_fold(bytes, |sum, (_, t)| {
                    sum.checked_add(rg_decode::table_overhead(t.len())?)
                })?;
            (w.alive && need <= w.budget - w.fixed).then_some((
                need > w.budget - w.used()
                    || tables
                        .keys()
                        .any(|key| matches!(w.tables.get(key), Some(TableRevision::Queued { .. }))),
                w.load,
                i,
            ))
        });
        let (wait, _, i) = candidates.min()?;
        if wait {
            return Some(Err(WaitForCredit));
        }
        let w = &mut self.workers[i];
        let mut install = Vec::new();
        for (&key, &t) in tables {
            if let std::collections::btree_map::Entry::Vacant(e) = w.tables.entry(key) {
                let charge = rg_decode::table_overhead(t.len()).expect("validated table size");
                e.insert(TableRevision::Queued {
                    id: desc.fetch,
                    bytes: charge,
                });
                w.fixed += charge;
                install.push((key.0, key.1, t.to_vec()));
            }
        }
        w.reserved += bytes;
        w.load += cost;
        let worker = i as u8;
        self.leases.insert(
            desc.fetch,
            Lease {
                worker,
                epoch: desc.epoch,
                blocks,
                cancelling: false,
                overhead,
                reserved_overlap,
            },
        );
        Some(Ok((worker, install)))
    }

    // Tables travel with the descriptor. A queued request cancelled before
    // poll hands it to the host has installed nothing on the worker.
    pub(super) fn issued(&mut self, id: FetchId) {
        if let Some(l) = self.leases.get(&id) {
            for t in self.workers[l.worker as usize].tables.values_mut() {
                if matches!(t,TableRevision::Queued{id:i,..} if *i==id) {
                    *t = TableRevision::Current;
                }
            }
        }
    }
    pub(super) fn withdraw(&mut self, id: FetchId) {
        if let Some(l) = self.leases.get(&id) {
            let w = &mut self.workers[l.worker as usize];
            w.tables.retain(|_, t| {
                if let TableRevision::Queued { id: i, bytes } = t
                    && *i == id
                {
                    w.fixed -= *bytes;
                    return false;
                }
                true
            });
        }
        self.finish(id);
    }

    pub(super) fn release_block(&mut self, id: FetchId, key: BlockKey, generation: u32) {
        if let Some(l) = self.leases.get_mut(&id)
            && !l.cancelling
            && let Some((_, _, _, cost)) = l.blocks.remove(&(key, generation))
        {
            let new_overlap = rg_decode::max_overlap_footprint(
                l.blocks
                    .values()
                    .map(|&(offset, len, charge, _)| (offset, len, charge)),
            )
            .expect("validated overlap");
            let freed = l.reserved_overlap - new_overlap;
            l.reserved_overlap = new_overlap;
            let w = &mut self.workers[l.worker as usize];
            w.reserved -= freed;
            w.load -= cost;
        }
    }

    pub(super) fn is_active(&self, id: FetchId) -> bool {
        self.leases.get(&id).is_some_and(|l| !l.cancelling)
    }
    pub(super) fn cancel(&mut self, id: FetchId) {
        if let Some(l) = self.leases.get_mut(&id) {
            l.cancelling = true;
        }
    }
    pub(super) fn unfinished(&self, id: FetchId) -> bool {
        self.leases.get(&id).is_some_and(|l| !l.blocks.is_empty())
    }
    pub(super) fn outstanding(&self) -> bool {
        !self.leases.is_empty()
    }
    pub(super) fn finish(&mut self, id: FetchId) {
        if let Some(l) = self.leases.remove(&id) {
            let w = &mut self.workers[l.worker as usize];
            w.reserved -= l.overhead + l.reserved_overlap;
            for (_, (_, _, _, cost)) in l.blocks {
                w.load -= cost;
            }
        }
    }
    pub(super) fn acknowledge(&mut self, worker: u8, epoch: u32, id: FetchId) {
        if self
            .leases
            .get(&id)
            .is_some_and(|l| l.worker == worker && l.epoch == epoch && l.cancelling)
        {
            self.finish(id);
        }
    }
    pub(super) fn lost(&mut self, worker: u8) -> (Vec<FetchId>, usize) {
        let ids: Vec<_> = self
            .leases
            .iter()
            .filter_map(|(id, l)| (l.worker == worker).then_some(*id))
            .collect();
        for id in &ids {
            self.finish(*id);
        }
        let released = if let Some(w) = self.workers.get_mut(worker as usize) {
            w.alive = false;
            w.fixed = 0;
            w.tables.clear();
            std::mem::take(&mut w.budget)
        } else {
            0
        };
        (ids, released)
    }
}

impl Engine {
    pub fn set_decoder_host_scratch(&mut self, bytes: usize) {
        self.decoder_host_scratch = bytes;
    }

    fn new_pool(
        &self,
        n: u8,
        budget: usize,
        slab: u32,
        slabs: u16,
        rows: u16,
    ) -> Option<DecodePool> {
        let mut pool = DecodePool::new(n, budget, slab, slabs, rows)?;
        for w in &mut pool.workers {
            w.fixed = w.fixed.checked_add(self.decoder_host_scratch)?;
            if w.fixed > budget {
                return None;
            }
        }
        Some(pool)
    }

    pub fn decode_pool(&self) -> &DecodePool {
        &self.decode_pool
    }
    pub fn planner_budget(&self) -> usize {
        self.arena.budget()
    }
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Add a ready browser lane without replacing any live lease. A plan
    /// built before the partition changed must still fit every unit.
    pub fn activate_decoder(
        &mut self,
        worker: u8,
        budget: usize,
        slab: u32,
        slabs: u16,
        rows: u16,
    ) -> bool {
        let i = usize::from(worker);
        let pool = &self.decode_pool;
        if i > pool.workers.len()
            || pool.workers.get(i).is_some_and(|w| w.alive)
            || (!pool.workers.is_empty()
                && (slab as usize != pool.slab_bytes || rows != pool.window_rows))
        {
            return false;
        }
        let Some(mut new) = self.new_pool(1, budget, slab, slabs, rows) else {
            return false;
        };
        let previous = pool.workers.get(i).map_or(0, WorkerLedger::budget);
        let Some(limit) = self
            .cfg
            .arena_bytes
            .checked_sub(pool.capacity() - previous)
            .and_then(|n| n.checked_sub(budget))
        else {
            return false;
        };
        if let Some(q) = &self.query
            && let Some(run) = q.phase.run()
        {
            let output = run
                .plan
                .units
                .iter()
                .map(|u| u.output_bytes(q.output.format))
                .max()
                .unwrap_or(0);
            if q.stats
                .min_sim
                .is_none_or(|m| m.peak_decoded_bytes.saturating_add(output) > limit)
                || (!run.plan.accumulators.is_empty() && run.plan.simulate_min(limit).is_err())
            {
                return false;
            }
        }
        let headroom = self.query.as_ref().map_or(0, |q| q.largest_admitted_output);
        if !self.reclaim_warm_for(limit, headroom) {
            return false;
        }
        self.arena.set_budget(limit);
        self.next_fetch_id = self.next_fetch_id.max(u64::from(self.epoch) << 32);
        self.decode_pool.slab_bytes = slab as usize;
        self.decode_pool.window_rows = rows;
        let lane = new.workers.pop().unwrap();
        if i == self.decode_pool.workers.len() {
            self.decode_pool.workers.push(lane);
        } else {
            self.decode_pool.workers[i] = lane;
        }
        true
    }

    pub fn decode_backlog(&self) -> bool {
        self.query.as_ref().is_some_and(|q| {
            q.stats
                .total_planned_block_bytes
                .saturating_sub(q.stats.issued_block_bytes)
                >= 1 << 20
        }) || self.planned_ranges.len() >= 4
            || self
                .planned_ranges
                .iter()
                .map(|s| s.end - s.start)
                .sum::<u64>()
                >= 1 << 20
    }

    pub fn set_decode_pool(
        &mut self,
        workers: u8,
        per_worker_bytes: usize,
        slab_bytes: u32,
        slabs: u16,
        window_rows: u16,
    ) -> Result<(), ExecError> {
        if !self.decode_pool.leases.is_empty() || self.query.is_some() {
            return Err(ExecError::DecodeProtocol("pool reconfiguration while busy"));
        }
        let pool = self
            .new_pool(workers, per_worker_bytes, slab_bytes, slabs, window_rows)
            .ok_or(ExecError::DecodeProtocol(
                "invalid worker budget or slab configuration",
            ))?;
        let planner = self
            .cfg
            .arena_bytes
            .checked_sub(pool.capacity())
            .filter(|&p| p >= self.arena.used())
            .ok_or(ExecError::DecodeProtocol(
                "worker allocation exceeds available arena",
            ))?;
        // The control-plane progress and headers commands name only a FetchId.
        // Give remote-capable handles disjoint ID ranges across replacements.
        if workers != 0 {
            self.next_fetch_id = self.next_fetch_id.max(u64::from(self.epoch) << 32);
        }
        self.arena.set_budget(planner);
        self.decode_pool = pool;
        Ok(())
    }

    pub(super) fn remote_action(
        &mut self,
        id: FetchId,
        fetch: &Fetch,
    ) -> Option<Result<Action, WaitForCredit>> {
        // Pack identity (including complete length) is checked on the coordinator
        // before any compressed bytes can reach a local or delegated decoder.
        if self.decode_pool.workers.is_empty() || self.sources.packed(fetch.source) {
            return None;
        }
        let mut descriptors = Vec::new();
        let mut tables = BTreeMap::new();
        for s in fetch.shares() {
            let cb = self.blocks.get(&s.block.key)?;
            let BlockState::Decoding {
                decoder,
                feed: Feed::Single,
                ..
            } = &cb.state
            else {
                return None;
            };
            if cb.bytes_seen != 0 || s.block.offset < fetch.range.start || s.end() > fetch.range.end
            {
                return None;
            }
            let spec = decoder.spec();
            if spec.zarr_codec.is_some() {
                return None;
            }
            let stride = spec.row_stride_bytes().ok()?;
            if stride == 0 || stride > self.decode_pool.slab_bytes {
                return None;
            }
            let rows = self.decode_pool.window_rows;
            let sink_mode = if rows != 0
                && !spec.packed_mask()
                && matches!(
                    spec.compression,
                    cogzilla_codec::Compression::None
                        | cogzilla_codec::Compression::Lzw
                        | cogzilla_codec::Compression::Deflate
                        | cogzilla_codec::Compression::Zstd
                ) {
                rg_format::SinkMode::Window { rows: rows.into() }
            } else {
                rg_format::SinkMode::Full
            };
            let key = s.block.key;
            if self.external_jpeg_enabled(key)
                && self.query.as_ref().is_some_and(|q| {
                    self.bitmap_query_slots(q).is_some()
                        && crate::remote::bitmap_layer(
                            &q.program,
                            &q.inputs,
                            &self.sources,
                            key.ifd,
                        )
                })
            {
                // The local renderer owns the GL context. Keep this span on its planner.
                return None;
            }
            if spec.compression == cogzilla_codec::Compression::Jpeg
                && let Some(table) = self
                    .sources
                    .index(key.source)?
                    .ifds
                    .get(key.ifd as usize)?
                    .jpeg_tables
                    .as_deref()
            {
                tables.insert((key.source, key.ifd), table);
            }
            descriptors.push(BlockDescriptor {
                key,
                generation: cb.generation,
                offset: s.block.offset,
                len: s.block.len,
                stop_row: (decoder.stop_row() < spec.height).then_some(decoder.stop_row()),
                spec,
                sink_mode,
                tee: false,
                jpeg_path: if self.external_jpeg_enabled(key)
                    && spec.compression == cogzilla_codec::Compression::Jpeg
                {
                    rg_decode::JpegPath::Native
                } else {
                    rg_decode::JpegPath::Zune
                },
            });
        }
        let mut d = FetchDescriptor {
            epoch: self.epoch,
            fetch: id,
            source: fetch.source,
            start: fetch.range.start,
            end: fetch.range.end,
            validator: self.sources.validator(fetch.source).map(str::to_owned),
            blocks: descriptors,
        };
        let (worker, tables) = match self.decode_pool.assign(&d, &tables)? {
            Ok(a) => a,
            Err(wait) => return Some(Err(wait)),
        };
        self.reserve_foreground_tees(id, fetch);
        for b in &mut d.blocks {
            b.tee = self
                .prefetch
                .store
                .entries()
                .get(&b.key)
                .is_some_and(|e| e.origin == CompressedOrigin::Tee && e.producer == Some(id));
        }
        let desc = match d.encode() {
            Ok(desc) => desc,
            Err(_) => {
                self.decode_pool.withdraw(id);
                self.producer_ended(id, fetch, false);
                return None;
            }
        };
        for b in d.blocks {
            let mut cb = self.blocks.remove(&b.key).expect("validated above");
            let BlockState::Decoding { decoder, .. } = cb.state else {
                unreachable!()
            };
            let stop_row = decoder.stop_row();
            let dest = DecodedBlock {
                spec: b.spec,
                buf: decoder.into_buffer(),
                stride: b.spec.row_stride_bytes().unwrap(),
                height: b.spec.height,
                rows: 0,
            };
            cb.state = BlockState::Remote {
                worker,
                fetch: id,
                native_jpeg: b.jpeg_path == rg_decode::JpegPath::Native,
                dest,
                stop_row,
            };
            self.blocks.insert(b.key, cb);
        }
        Some(Ok(Action::DecodeFetch {
            id,
            worker,
            epoch: self.epoch,
            desc,
            tables,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::{Compression, PlanarConfig, Predictor};
    use rg_core::{ByteOrder, SampleType};
    use rg_decode::JpegPath;
    use rg_format::{BlockSpec, SinkMode};

    fn descriptor(id: u64) -> FetchDescriptor {
        let source = SourceId(1);
        let spec = BlockSpec {
            width: 4,
            height: 8,
            sample_type: SampleType::Uint8,
            layout: rg_format::SampleLayout::Interleaved { spp: 1 },
            zarr_codec: None,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            nodata: None,
        };
        FetchDescriptor {
            epoch: 7,
            fetch: FetchId(id),
            source,
            start: 0,
            end: 32,
            validator: None,
            blocks: vec![BlockDescriptor {
                key: BlockKey {
                    source,
                    ifd: 0,
                    block_idx: id as u32,
                },
                generation: 2,
                offset: 0,
                len: 32,
                stop_row: None,
                spec,
                sink_mode: SinkMode::Window { rows: 2 },
                tee: false,
                jpeg_path: JpegPath::Zune,
            }],
        }
    }

    #[test]
    fn cancelled_work_holds_credit_until_matching_ack() {
        let fixed = rg_decode::STAGING_BYTES + 8;
        let size =
            descriptor(1).blocks[0].footprint().unwrap() + rg_decode::fetch_overhead(1).unwrap();
        let mut pool = DecodePool::new(2, fixed + size, 8, 1, 2).unwrap();
        let tables = BTreeMap::new();
        let a = descriptor(1);
        let b = descriptor(2);
        let c = descriptor(3);
        assert_eq!(pool.assign(&a, &tables).unwrap().ok().unwrap().0, 0);
        assert_eq!(pool.assign(&b, &tables).unwrap().ok().unwrap().0, 1);
        pool.cancel(a.fetch);
        pool.release_block(a.fetch, a.blocks[0].key, 2);
        pool.acknowledge(0, 8, a.fetch);
        pool.acknowledge(1, 7, a.fetch);
        assert!(pool.assign(&c, &tables).unwrap().is_err());
        assert_eq!(pool.workers()[0].used(), fixed + size);
        pool.acknowledge(0, 7, a.fetch);
        pool.acknowledge(0, 7, a.fetch);
        assert_eq!(pool.assign(&c, &tables).unwrap().ok().unwrap().0, 0);
        assert_eq!(pool.lost(0), (vec![c.fetch], fixed + size));
        assert_eq!(pool.workers()[0].used(), 0);
        pool.finish(b.fetch);
        assert!(!pool.outstanding());
    }

    #[test]
    fn delivery_controls_worker_credit_and_table_installation() {
        for phase in [
            FetchPhase::Prepared,
            FetchPhase::Held,
            FetchPhase::AwaitingHeaders,
        ] {
            let mut e = Engine::new(Config::default());
            e.decode_pool = DecodePool::new(1, 2 << 20, 256, 1, 0).unwrap();
            let base = e.decode_pool.workers()[0].used();
            let mut d = descriptor(1);
            d.blocks[0].spec.compression = Compression::Jpeg;
            d.blocks[0].sink_mode = SinkMode::Full;
            let id = d.fetch;
            let tables = BTreeMap::from([((d.source, 0), &[1, 2, 3][..])]);
            let (worker, tables) = e.decode_pool.assign(&d, &tables).unwrap().ok().unwrap();
            let charged = e.decode_pool.workers()[0].used();
            assert!(charged > base);
            let mut fetch = Fetch::blocks(
                d.source,
                d.start..d.end,
                vec![],
                FetchOwner::Foreground,
                DrainPolicy::default(),
            );
            fetch.head_start = Some(0);
            e.fetches.insert(id, fetch);
            e.pending_actions.push_back(Action::DecodeFetch {
                id,
                worker,
                epoch: d.epoch,
                desc: d.encode().unwrap(),
                tables,
            });
            if phase != FetchPhase::Prepared {
                assert!(matches!(
                    e.poll_held(WorkBudget(0)),
                    Action::DecodeFetch { .. }
                ));
            }
            if phase == FetchPhase::AwaitingHeaders {
                e.ack_fetch(id);
            }
            assert_eq!(e.fetches[&id].phase, phase);
            assert!(e.fetches.dispatch_gated());
            e.decode_pool.invalidate_tables(d.source);
            e.cancel_active();
            assert!(!e.has_fetch(id));
            assert!(!e.fetches.dispatch_gated());
            if phase == FetchPhase::AwaitingHeaders {
                assert!(matches!(e.poll(WorkBudget(0)), Action::Cancel { id: i } if i == id));
                e.ingest_bytes(id, &[1]).unwrap();
                e.fetch_end(id, Ok(()));
                assert!(e.decode_pool.leases[&id].cancelling);
                assert_eq!(e.decode_pool.workers()[0].used(), charged);
                e.remote_cancelled(worker, d.epoch, id, 0);
                assert_eq!(
                    e.decode_pool.workers()[0].used(),
                    base + rg_decode::table_overhead(3).unwrap()
                );
            } else {
                assert_eq!(e.decode_pool.workers()[0].used(), base);
                assert!(e.decode_pool.workers()[0].tables.is_empty());
            }
            assert!(!e.decode_pool.outstanding());
            assert!(matches!(e.poll(WorkBudget(0)), Action::Idle));
        }
    }

    #[test]
    fn withdrawn_or_replaced_table_does_not_suppress_installation() {
        let mut p = DecodePool::new(1, 2 << 20, 256, 1, 0).unwrap();
        let mut d = descriptor(1);
        d.blocks[0].spec.compression = Compression::Jpeg;
        d.blocks[0].sink_mode = SinkMode::Full;
        let tables = BTreeMap::from([((d.source, 0), &[1, 2, 3][..])]);
        let base = p.workers()[0].used();
        assert_eq!(p.assign(&d, &tables).unwrap().ok().unwrap().1.len(), 1);
        p.withdraw(d.fetch);
        assert_eq!(p.workers()[0].used(), base);
        assert_eq!(p.assign(&d, &tables).unwrap().ok().unwrap().1.len(), 1);
        p.invalidate_tables(d.source);
        p.withdraw(d.fetch);
        assert_eq!(p.workers()[0].used(), base);

        assert_eq!(p.assign(&d, &tables).unwrap().ok().unwrap().1.len(), 1);
        p.issued(d.fetch);
        let issued = p.workers()[0].used();
        p.invalidate_tables(d.source);
        p.cancel(d.fetch);
        p.acknowledge(0, d.epoch + 1, d.fetch);
        assert_eq!(p.workers()[0].used(), issued);
        p.acknowledge(0, d.epoch, d.fetch);
        assert_eq!(
            p.workers()[0].used(),
            base + rg_decode::table_overhead(3).unwrap()
        );
        assert!(p.assign(&d, &tables).is_none());
    }

    #[test]
    fn coalesced_non_overlapping_span_reserves_max_overlap_not_sum() {
        const N: usize = 16;
        let source = SourceId(1);
        let spec = BlockSpec {
            width: 512,
            height: 512,
            sample_type: SampleType::Uint16,
            layout: rg_format::SampleLayout::Interleaved { spp: 1 },
            zarr_codec: None,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Deflate,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            nodata: None,
        };
        let blocks: Vec<_> = (0..N)
            .map(|i| BlockDescriptor {
                key: BlockKey {
                    source,
                    ifd: 0,
                    block_idx: i as u32,
                },
                generation: 1,
                offset: (i as u64) * 10_000,
                len: 10_000,
                stop_row: None,
                spec,
                sink_mode: SinkMode::Window { rows: 64 },
                tee: false,
                jpeg_path: JpegPath::Zune,
            })
            .collect();
        let single_fp = blocks[0].footprint().unwrap();
        let d = FetchDescriptor {
            epoch: 1,
            fetch: FetchId(1),
            source,
            start: 0,
            end: (N as u64) * 10_000,
            validator: None,
            blocks,
        };
        // 2 MiB worker with 6 x 64 KiB slabs (~1.56 MiB usable). Sum of 16
        // footprints exceeds usable budget, but max-overlap fits easily.
        let mut pool = DecodePool::new(1, 2 << 20, 64 << 10, 6, 64).unwrap();
        let usable = pool.workers()[0].budget() - pool.workers()[0].used();
        assert!(single_fp * N > usable);

        let tables = BTreeMap::new();
        let (worker, _) = pool.assign(&d, &tables).unwrap().ok().unwrap();
        assert_eq!(worker, 0);
        let overhead = rg_decode::fetch_overhead(N).unwrap();
        assert_eq!(pool.workers()[0].reserved(), overhead + single_fp);

        // Releasing blocks keeps reservation at single_fp until the last block retires.
        for b in &d.blocks[..N - 1] {
            pool.release_block(d.fetch, b.key, b.generation);
            assert_eq!(pool.workers()[0].reserved(), overhead + single_fp);
        }
        pool.release_block(d.fetch, d.blocks[N - 1].key, d.blocks[N - 1].generation);
        assert_eq!(pool.workers()[0].reserved(), overhead);
        pool.finish(d.fetch);
        assert_eq!(pool.workers()[0].reserved(), 0);
    }

    #[test]
    fn max_overlap_footprint_distinguishes_adjacent_and_overlapping_intervals() {
        assert_eq!(rg_decode::max_overlap_footprint([]), Some(0));
        // Adjacent half-open intervals [0, 10) and [10, 20) do not overlap.
        assert_eq!(
            rg_decode::max_overlap_footprint([(0, 10, 100), (10, 10, 80)]),
            Some(100)
        );
        // Overlapping intervals [0, 12) and [10, 20) sum to 180.
        assert_eq!(
            rg_decode::max_overlap_footprint([(0, 12, 100), (10, 10, 80), (20, 10, 150)]),
            Some(180)
        );
    }
}
