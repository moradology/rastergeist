//! Seeded, message-at-a-time simulation of a planner and shared-nothing decode
//! actors. Each worker has two independent FIFO ports. A strip physically owns
//! its slab until the return-credit message reaches the worker.
use std::collections::{BTreeMap, VecDeque};

use rg_core::{BlockKey, FetchId, SourceId, WorkBudget};
use rg_decode::{BlockEnd, DecodeError, DecodeWorker, Event, FetchDescriptor};
use rg_exec::{Action, Engine, QueryStats, ResponseMeta};
use rg_format::{BlockSpec, StreamBlockDecoder};

use crate::{InflightStream, Rng, SimNet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fault {
    #[default]
    None,
    CancelQueued,
    Supersede,
    StaleEpoch,
    Crash,
    Truncated206,
    Http503,
    ExtendAfterStop,
    CrossedExtend,
}

/// External JPEG completion uses the same byte-plane contract as a host codec.
pub trait JpegOracle {
    fn decode(&mut self, spec: BlockSpec, spliced: &[u8]) -> Result<Vec<u8>, String>;
}

pub struct ExactJpeg;

impl JpegOracle for ExactJpeg {
    fn decode(&mut self, spec: BlockSpec, spliced: &[u8]) -> Result<Vec<u8>, String> {
        let mut decoder = StreamBlockDecoder::new(spec).map_err(|e| e.to_string())?;
        decoder.push_bytes(spliced).map_err(|e| e.to_string())?;
        let block = decoder.finish().map_err(|e| e.to_string())?;
        Ok(block.buf)
    }
}

#[derive(Clone, Copy)]
pub struct PoolConfig {
    pub workers: u8,
    pub worker_bytes: usize,
    pub slab_bytes: u32,
    pub slabs: u16,
    pub window_rows: u16,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            workers: 1,
            worker_bytes: 3 << 20,
            slab_bytes: 4096,
            slabs: 1,
            window_rows: 8,
        }
    }
}

enum P2D {
    Fetch(Vec<u8>, Vec<(SourceId, u16, Vec<u8>)>),
    Cancel(FetchId, u32),
    Credit(Vec<u8>),
    Extend(BlockKey, u32, u32),
}

enum D2P {
    JpegFallback(BlockKey, u32),
    Response(FetchId, ResponseMeta),
    Progress(FetchId, u64),
    Strip {
        id: FetchId,
        key: BlockKey,
        generation: u32,
        row: u32,
        slab: Vec<u8>,
    },
    Block(FetchId, BlockKey, u32, BlockEnd),
    End(FetchId, Result<(), String>),
    Cancelled(FetchId, u32, u64),
}

struct Port {
    actor: DecodeWorker,
    alive: bool,
    epoch: Option<u32>,
    held_terminal: Option<(BlockKey, u32)>,
    held_strip: Option<D2P>,
    retry_end: BTreeMap<FetchId, u64>,
    free: Vec<Vec<u8>>,
    p2d: VecDeque<P2D>,
    d2p: VecDeque<D2P>,
    net: BTreeMap<FetchId, InflightStream>,
    eof: Vec<FetchId>,
}

impl Port {
    fn new(cfg: PoolConfig) -> Self {
        Self {
            actor: DecodeWorker::with_budget(
                cfg.worker_bytes - cfg.slab_bytes as usize * usize::from(cfg.slabs),
            ),
            alive: true,
            epoch: None,
            held_terminal: None,
            held_strip: None,
            retry_end: BTreeMap::new(),
            free: (0..cfg.slabs)
                .map(|_| Vec::with_capacity(cfg.slab_bytes as usize))
                .collect(),
            p2d: VecDeque::new(),
            d2p: VecDeque::new(),
            net: BTreeMap::new(),
            eof: Vec::new(),
        }
    }

    fn export(&mut self, oracle: &mut dyn JpegOracle) -> Result<(), String> {
        loop {
            let room = self.free.last().map_or(0, Vec::capacity);
            match self.actor.next_event(room) {
                None => break,
                Some(Event::Strip {
                    fetch,
                    key,
                    generation,
                    rows,
                    bytes,
                }) => {
                    let mut slab = self.free.pop().expect("strip consumed a credit");
                    assert!(bytes.len() <= slab.capacity());
                    slab.clear();
                    slab.extend_from_slice(bytes);
                    self.d2p.push_back(D2P::Strip {
                        id: fetch,
                        key,
                        generation,
                        row: rows.start,
                        slab,
                    });
                    self.actor.ack_rows(key, generation, rows.end);
                }
                Some(Event::Progress { fetch, cursor }) => {
                    self.d2p.push_back(D2P::Progress(fetch, cursor));
                }
                Some(Event::Block {
                    fetch,
                    key,
                    generation,
                    kind,
                }) => {
                    self.d2p.push_back(D2P::Block(fetch, key, generation, kind));
                }
                Some(Event::External {
                    key,
                    generation,
                    spliced,
                    spec,
                    ..
                }) => {
                    match oracle.decode(spec, &spliced) {
                        Ok(pixels) => self.actor.complete_external(key, generation, pixels),
                        Err(_) => {
                            self.d2p.push_back(D2P::JpegFallback(key, generation));
                            self.actor.fallback_zune(key, generation)
                        }
                    }
                    .map_err(|e| e.to_string())?;
                }
            }
        }
        self.eof.retain(|id| {
            if self.actor.has_fetch(*id) {
                true
            } else {
                self.d2p.push_back(D2P::End(*id, Ok(())));
                false
            }
        });
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Poll,
    Local(FetchId),
    Net(u8, FetchId),
    DeliverP2D(u8),
    DeliverD2P(u8),
    Fault(u8),
}

#[derive(Default, Debug)]
pub struct PoolStats {
    #[cfg(test)]
    pub ranges: Vec<(SourceId, u64, u64)>,
    pub steps: usize,
    pub remote_fetches: usize,
    pub local_fetches: usize,
    pub crossed_extends: usize,
    pub external_decodes: usize,
    pub strips: usize,
    pub stale_strips: usize,
    pub fault_injected: bool,
    pub starved_turns: usize,
    pub held_while_starved: usize,
    pub combined_peak: usize,
}

pub struct SimPool {
    net: SimNet,
    ports: Vec<Port>,
    // A cancel can race the worker's final event or its queued fetch command.
    routes: BTreeMap<FetchId, (u8, u32)>,
    cfg: PoolConfig,
    total: usize,
    rng: Rng,
    fault: Fault,
    oracle: Box<dyn JpegOracle>,
    pub stats: PoolStats,
}

impl SimPool {
    pub fn new(
        engine: &mut Engine,
        net: SimNet,
        seed: u64,
        cfg: PoolConfig,
        fault: Fault,
    ) -> Result<Self, String> {
        let total = engine.planner_budget();
        engine
            .set_decode_pool(
                cfg.workers,
                cfg.worker_bytes,
                cfg.slab_bytes,
                cfg.slabs,
                cfg.window_rows,
            )
            .map_err(|e| e.to_string())?;
        Ok(Self {
            ports: (0..cfg.workers).map(|_| Port::new(cfg)).collect(),
            routes: BTreeMap::new(),
            cfg,
            total,
            rng: Rng::new(seed),
            net,
            fault,
            oracle: Box::new(ExactJpeg),
            stats: PoolStats::default(),
        })
    }

    pub fn set_jpeg_oracle(&mut self, oracle: impl JpegOracle + 'static) {
        self.oracle = Box::new(oracle);
    }

    fn check(&mut self, engine: &Engine) {
        let mut used = engine.arena_used();
        assert!(used <= engine.planner_budget());
        for (port, ledger) in self.ports.iter().zip(engine.decode_pool().workers()) {
            assert!(ledger.used() <= ledger.budget());
            used = used.checked_add(ledger.used()).unwrap();
            if port.alive {
                let actual =
                    port.actor.used() + self.cfg.slab_bytes as usize * usize::from(self.cfg.slabs);
                assert!(
                    actual <= ledger.used(),
                    "worker owns {actual} bytes, planner charged {}",
                    ledger.used()
                );
                let returning = port
                    .p2d
                    .iter()
                    .filter(|m| matches!(m, P2D::Credit(_)))
                    .count();
                let in_transit = port
                    .d2p
                    .iter()
                    .filter(|m| matches!(m, D2P::Strip { .. }))
                    .count();
                assert_eq!(
                    port.free.len()
                        + returning
                        + in_transit
                        + usize::from(port.held_strip.is_some()),
                    self.cfg.slabs as usize
                );
            }
        }
        assert!(used <= self.total, "combined usage {used} > {}", self.total);
        self.stats.combined_peak = self.stats.combined_peak.max(used);
        self.stats.steps += 1;
    }

    fn stream(
        &self,
        source: SourceId,
        object: rg_core::ObjectId,
        mode: rg_core::FetchMode,
        offset: u64,
        len: u64,
    ) -> InflightStream {
        InflightStream {
            object,
            mode,
            source,
            offset,
            cursor: offset,
            headers_sent: false,
            end: (offset + len).min(self.net.files[&(source, object)].len() as u64),
        }
    }

    fn fault_enabled(&self, port: &Port) -> bool {
        if self.stats.fault_injected {
            return false;
        }
        match self.fault {
            Fault::Crash | Fault::CancelQueued | Fault::Supersede | Fault::StaleEpoch => {
                port.d2p.iter().any(|m| matches!(m, D2P::Strip { .. }))
            }
            Fault::Http503 | Fault::Truncated206 => port.net.values().any(|s| !s.headers_sent),
            Fault::ExtendAfterStop | Fault::CrossedExtend => port
                .d2p
                .iter()
                .any(|m| matches!(m, D2P::Block(_, _, _, BlockEnd::Stopped { .. }))),
            Fault::None => false,
        }
    }

    fn enabled(&self, poll: bool) -> Vec<Step> {
        let mut steps = Vec::new();
        if poll {
            steps.push(Step::Poll);
        }
        steps.extend(self.net.inflight.keys().copied().map(Step::Local));
        for (i, port) in self.ports.iter().enumerate() {
            if !port.alive {
                continue;
            }
            let w = i as u8;
            let inject = self.fault_enabled(port);
            if inject {
                steps.push(Step::Fault(w));
            }
            if !port.p2d.is_empty() {
                steps.push(Step::DeliverP2D(w));
            }
            // Hold the triggering message until Fault executes. Earlier messages
            // on another port can still race with it.
            let holding = matches!(port.d2p.front(),Some(D2P::Block(_,key,generation,_)) if port.held_terminal==Some((*key,*generation)));
            if port.held_strip.is_some() || (!port.d2p.is_empty() && !inject && !holding) {
                steps.push(Step::DeliverD2P(w));
            }
            if !port.free.is_empty() {
                steps.extend(
                    port.net
                        .iter()
                        .filter(|(_, s)| s.headers_sent || !inject)
                        .map(|(&id, _)| Step::Net(w, id)),
                );
            }
        }
        steps
    }

    /// Drive the current query, passing emitted actions to the host. A restart
    /// callback submits the replacement view for pan/cancel and failed-HTTP tests.
    pub fn drive(
        &mut self,
        engine: &mut Engine,
        mut output: impl FnMut(&mut Engine, Action) -> Result<(), String>,
        mut restart: impl FnMut(&mut Engine),
    ) -> Result<QueryStats, String> {
        let mut poll = true;
        let mut done = None;
        let mut retry_failure = false;
        loop {
            self.check(engine);
            if done.is_some()
                && self.ports.iter().all(|p| {
                    p.p2d.is_empty()
                        && p.d2p.is_empty()
                        && p.held_strip.is_none()
                        && p.net.is_empty()
                        && p.eof.is_empty()
                })
            {
                assert!(
                    self.routes
                        .iter()
                        .all(|(id, (w, _))| !self.ports[*w as usize].actor.has_fetch(*id))
                );
                self.routes.clear();
                return Ok(done.take().unwrap());
            }
            let steps = self.enabled(poll && done.is_none());
            if steps.is_empty() || self.stats.steps > 4_000_000 {
                return Err(format!(
                    "deadlock after {} steps; routes={:?}",
                    self.stats.steps, self.routes
                ));
            }
            if self.ports.iter().any(|p| p.alive)
                && self
                    .ports
                    .iter()
                    .filter(|p| p.alive)
                    .all(|p| p.free.is_empty())
            {
                self.stats.starved_turns += 1;
                self.stats.held_while_starved +=
                    usize::from(self.ports.iter().any(|p| p.held_strip.is_some()));
            }
            match steps[self.rng.range(0, steps.len())] {
                Step::Poll => match engine.poll(WorkBudget::UNLIMITED) {
                    Action::Fetch {
                        object,
                        id,
                        source,
                        offset,
                        len,
                        ..
                    } => {
                        #[cfg(test)]
                        self.stats.ranges.push((source, offset, offset + len));
                        self.stats.local_fetches += 1;
                        self.net.inflight.insert(
                            id,
                            self.stream(
                                source,
                                object,
                                engine.fetch_mode(id).unwrap(),
                                offset,
                                len,
                            ),
                        );
                    }
                    Action::DecodeFetch {
                        id,
                        worker,
                        epoch,
                        desc,
                        tables,
                    } => {
                        self.stats.remote_fetches += 1;
                        self.routes.insert(id, (worker, epoch));
                        self.ports[worker as usize]
                            .p2d
                            .push_back(P2D::Fetch(desc, tables));
                    }
                    Action::Cancel { id } => {
                        if let Some(&(w, epoch)) = self.routes.get(&id) {
                            self.ports[w as usize].p2d.push_back(P2D::Cancel(id, epoch));
                        } else {
                            self.net.inflight.remove(&id);
                        }
                    }
                    Action::ExtendDecode {
                        worker,
                        key,
                        generation,
                        stop_row,
                        ..
                    } => {
                        self.ports[worker as usize]
                            .p2d
                            .push_back(P2D::Extend(key, generation, stop_row));
                    }
                    Action::ExternalDecode {
                        epoch,
                        key,
                        generation,
                        spec,
                        bytes,
                    } => {
                        self.stats.external_decodes += 1;
                        match self.oracle.decode(spec, &bytes) {
                            Ok(pixels) => {
                                engine
                                    .ingest_rows(u8::MAX, epoch, key, generation, 0, &pixels)
                                    .map_err(|e| e.to_string())?;
                                engine
                                    .remote_block_event(
                                        u8::MAX,
                                        epoch,
                                        key,
                                        generation,
                                        BlockEnd::Settled { rows: spec.height },
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                            Err(_) => {
                                engine
                                    .external_failed(key, generation)
                                    .map_err(|e| e.to_string())?;
                            }
                        }
                    }
                    Action::Idle => poll = false,
                    Action::Yield if engine.resident_analytics_request().is_none() => {}
                    Action::Failed { .. } if retry_failure => {
                        retry_failure = false;
                        restart(engine);
                    }
                    Action::Failed { err, .. } => return Err(err.to_string()),
                    Action::Done { stats, .. } => {
                        assert!(
                            engine
                                .decode_pool()
                                .workers()
                                .iter()
                                .all(|w| w.reserved() == 0),
                            "reservation survived Done"
                        );
                        done = Some(stats);
                    }
                    a => output(engine, a)?,
                },
                Step::Local(id) => {
                    self.local(engine, id)?;
                    poll = true;
                }
                Step::Net(w, id) => {
                    self.remote_net(w, id)?;
                }
                Step::DeliverP2D(w) => {
                    self.deliver_command(w)?;
                }
                Step::DeliverD2P(w) => {
                    self.deliver_event(engine, w)?;
                    poll = true;
                }
                Step::Fault(w) => {
                    self.stats.fault_injected = true;
                    self.inject(engine, w, &mut restart)?;
                    retry_failure = matches!(self.fault, Fault::Http503 | Fault::Truncated206);
                    poll = true;
                }
            }
        }
    }

    fn local(&mut self, engine: &mut Engine, id: FetchId) -> Result<(), String> {
        let s = self.net.inflight.get_mut(&id).unwrap();
        if !s.headers_sent {
            let meta = response(
                s,
                self.net.etags.get(&(s.source, s.object)).cloned(),
                self.net.files[&(s.source, s.object)].len() as u64,
            );
            engine
                .response_begin(id, &meta)
                .map_err(|e| e.to_string())?;
            s.headers_sent = true;
        }
        let n = self.rng.range(self.net.min_chunk, self.net.max_chunk + 1);
        let next = s.end.min(s.cursor + n as u64);
        engine
            .ingest_bytes(
                id,
                &self.net.files[&(s.source, s.object)][s.cursor as usize..next as usize],
            )
            .map_err(|e| e.to_string())?;
        s.cursor = next;
        if s.cursor == s.end {
            self.net.inflight.remove(&id);
            engine.fetch_end(id, Ok(()));
        }
        Ok(())
    }

    fn remote_net(&mut self, w: u8, id: FetchId) -> Result<(), String> {
        let p = &mut self.ports[w as usize];
        let s = p.net.get_mut(&id).unwrap();
        if !s.headers_sent {
            let meta = response(
                s,
                self.net.etags.get(&(s.source, s.object)).cloned(),
                self.net.files[&(s.source, s.object)].len() as u64,
            );
            p.actor
                .response_begin(id, &meta)
                .map_err(|e| e.to_string())?;
            p.d2p.push_back(D2P::Response(id, meta));
            s.headers_sent = true;
        } else {
            let n = self
                .rng
                .range(self.net.min_chunk, self.net.max_chunk + 1)
                .min(65536);
            let next = *p
                .retry_end
                .entry(id)
                .or_insert_with(|| s.end.min(s.cursor + n as u64));
            match p.actor.ingest(
                id,
                &self.net.files[&(s.source, s.object)][s.cursor as usize..next as usize],
            ) {
                Ok(()) => {
                    s.cursor = next;
                    p.retry_end.remove(&id);
                }
                Err(DecodeError::WouldOverrun) => {}
                Err(e) => return Err(e.to_string()),
            }
            if s.cursor == s.end {
                p.net.remove(&id);
                p.actor.fetch_end(id, true).map_err(|e| e.to_string())?;
                p.eof.push(id);
            }
        }
        p.export(&mut *self.oracle)
    }

    fn deliver_command(&mut self, w: u8) -> Result<(), String> {
        let m = self.ports[w as usize].p2d.pop_front().unwrap();
        let p = &mut self.ports[w as usize];
        match m {
            P2D::Fetch(blob, tables) => {
                let d = FetchDescriptor::decode(&blob).map_err(|e| e.to_string())?;
                if p.epoch.is_some_and(|epoch| epoch != d.epoch) {
                    p.actor.reset(d.epoch);
                }
                p.epoch = Some(d.epoch);
                for (src, ifd, bytes) in tables {
                    p.actor
                        .register_tables(src, ifd, bytes)
                        .map_err(|e| e.to_string())?;
                }
                let id = p.actor.begin_fetch(&blob).map_err(|e| e.to_string())?;
                #[cfg(test)]
                self.stats.ranges.push((d.source, d.start, d.end));
                p.net.insert(
                    id,
                    InflightStream {
                        object: rg_core::ObjectId::ROOT,
                        mode: rg_core::FetchMode::Range,
                        source: d.source,
                        offset: d.start,
                        cursor: d.start,
                        end: d.end,
                        headers_sent: false,
                    },
                );
            }
            P2D::Cancel(id, epoch) => {
                p.net.remove(&id);
                p.eof.retain(|f| *f != id);
                p.retry_end.remove(&id);
                let freed = p.actor.cancel(id);
                assert!(!p.actor.has_fetch(id));
                p.d2p.push_back(D2P::Cancelled(id, epoch, freed as u64));
            }
            P2D::Extend(key, generation, row) => {
                let in_time = p.actor.extend_stop_row(key, generation, Some(row));
                if p.held_terminal == Some((key, generation)) {
                    assert!(!in_time);
                    self.stats.crossed_extends += 1;
                    p.held_terminal = None;
                }
            }
            P2D::Credit(slab) => {
                p.free.push(slab);
            }
        }
        p.export(&mut *self.oracle)
    }

    fn deliver_event(&mut self, engine: &mut Engine, w: u8) -> Result<(), String> {
        let p = &mut self.ports[w as usize];
        // Transferring a slab into the planner and spending a planner turn to
        // ingest it are separate enabled steps. Later messages on this FIFO
        // wait behind the held strip. Other workers continue independently.
        let message = if let Some(held) = p.held_strip.take() {
            held
        } else {
            let m = p.d2p.pop_front().unwrap();
            if matches!(m, D2P::Strip { .. }) {
                p.held_strip = Some(m);
                return Ok(());
            }
            m
        };
        match message {
            D2P::Response(id, meta) => {
                engine
                    .remote_response(id, &meta)
                    .map_err(|e| e.to_string())?;
            }
            D2P::Progress(id, cursor) => {
                engine
                    .remote_progress(id, cursor)
                    .map_err(|e| e.to_string())?;
            }
            D2P::Strip {
                id,
                key,
                generation,
                row,
                slab,
            } => {
                let epoch = self.routes[&id].1;
                let accepted = engine
                    .ingest_rows(w, epoch, key, generation, row, &slab)
                    .map_err(|e| e.to_string())?;
                self.stats.strips += 1;
                self.stats.stale_strips += usize::from(!accepted);
                p.p2d.push_back(P2D::Credit(slab));
            }
            D2P::Block(id, key, generation, end) => {
                let epoch = self.routes[&id].1;
                engine
                    .remote_block_event(w, epoch, key, generation, end)
                    .map_err(|e| e.to_string())?;
            }
            D2P::JpegFallback(key, generation) => engine
                .external_failed(key, generation)
                .map_err(|e| e.to_string())?,
            D2P::End(id, result) => {
                engine.fetch_end(id, result);
            }
            D2P::Cancelled(id, epoch, freed) => {
                engine.remote_cancelled(w, epoch, id, freed);
            }
        }
        Ok(())
    }

    fn inject(
        &mut self,
        engine: &mut Engine,
        w: u8,
        restart: &mut impl FnMut(&mut Engine),
    ) -> Result<(), String> {
        let p = &mut self.ports[w as usize];
        match self.fault {
            Fault::Crash => {
                *p = Port::new(self.cfg);
                p.alive = false;
                p.free.clear();
                self.routes.retain(|_, (worker, _)| *worker != w);
                engine.decoder_lost(w);
            }
            Fault::CancelQueued => {
                engine.cancel_active();
                restart(engine);
            }
            Fault::Supersede => {
                restart(engine);
            }
            Fault::StaleEpoch => {
                // Keep the transfer queued across a real epoch change. The
                // replacement query uses the same key and must reject it.
                let epoch = engine.epoch();
                engine.cancel_active();
                assert_ne!(epoch, engine.epoch());
                restart(engine);
            }
            Fault::Http503 | Fault::Truncated206 => {
                let id = *p.net.iter().find(|(_, s)| !s.headers_sent).unwrap().0;
                let s = p.net.remove(&id).unwrap();
                let mut meta = response(
                    &s,
                    self.net.etags.get(&(s.source, s.object)).cloned(),
                    self.net.files[&(s.source, s.object)].len() as u64,
                );
                let reason = if self.fault == Fault::Http503 {
                    meta.status = 503;
                    p.actor
                        .response_begin(id, &meta)
                        .expect_err("503 accepted")
                        .to_string()
                } else {
                    p.actor
                        .response_begin(id, &meta)
                        .map_err(|e| e.to_string())?;
                    p.d2p.push_back(D2P::Response(id, meta));
                    let half = s.cursor + (s.end - s.cursor) / 2;
                    p.actor
                        .ingest(
                            id,
                            &self.net.files[&(s.source, s.object)]
                                [s.cursor as usize..half as usize],
                        )
                        .map_err(|e| e.to_string())?;
                    p.actor
                        .fetch_end(id, true)
                        .expect_err("truncated 206 accepted")
                        .to_string()
                };
                let freed = p.actor.cancel(id) as u64;
                p.d2p.push_back(D2P::End(id, Err(reason)));
                p.d2p
                    .push_back(D2P::Cancelled(id, self.routes[&id].1, freed));
            }
            Fault::ExtendAfterStop | Fault::CrossedExtend => {
                let (key, generation, rows) = p
                    .d2p
                    .iter()
                    .find_map(|e| match e {
                        D2P::Block(_, key, generation, BlockEnd::Stopped { rows }) => {
                            Some((*key, *generation, *rows))
                        }
                        _ => None,
                    })
                    .unwrap();
                if self.fault == Fault::CrossedExtend {
                    // Hold only the terminal at the head of this FIFO until
                    // the replacement plan sends its larger horizon.
                    p.held_terminal = Some((key, generation));
                    restart(engine);
                } else {
                    assert!(!p.actor.extend_stop_row(key, generation, Some(rows + 1)));
                }
            }
            Fault::None => unreachable!(),
        }
        Ok(())
    }
}

pub(super) fn response(s: &InflightStream, validator: Option<String>, total: u64) -> ResponseMeta {
    if s.mode != rg_core::FetchMode::Range {
        return ResponseMeta {
            status: 200,
            content_range_start: None,
            content_range_end_inclusive: None,
            content_length: Some(total),
            complete_length: None,
            validator,
        };
    }
    ResponseMeta {
        status: 206,
        content_range_start: Some(s.offset),
        content_range_end_inclusive: Some(s.end.saturating_sub(1)),
        content_length: Some(s.end - s.offset),
        complete_length: Some(total),
        validator,
    }
}
