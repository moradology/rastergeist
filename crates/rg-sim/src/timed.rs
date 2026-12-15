//! Discrete-event range server. Each origin has its own bottleneck and HTTP pool.
//! A body has separate wire and application cursors so pausing a reader leaves
//! real receive-window contention, even on a multiplexed connection.
use std::{collections::BTreeMap, sync::Arc};

use rg_core::{FetchId, SourceId, WorkBudget};
use rg_exec::{Action, Engine, FetchClass, ResponseMeta, Transport};

use crate::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    Http1 { n: usize, handshake_rtts: u32 },
    Multiplexed,
}

#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub protocol: Protocol,
    pub rtt_ms: f64,
    pub mbps: f64,
    pub rwnd: usize,
}

impl Profile {
    pub const P1: Self = Self {
        protocol: Protocol::Multiplexed,
        rtt_ms: 60.,
        mbps: 40.,
        rwnd: 16 * 1024,
    };
    pub const P2: Self = Self {
        protocol: Protocol::Http1 {
            n: 6,
            handshake_rtts: 1,
        },
        rtt_ms: 80.,
        mbps: 20.,
        ..Self::P1
    };
    pub const P3: Self = Self {
        rtt_ms: 250.,
        mbps: 5.,
        ..Self::P1
    };

    pub fn bytes_per_ms(self) -> f64 {
        self.mbps * 125.
    }
}

struct Pool {
    profile: Profile,
    // Occupied sockets retain their slot through TTFB and while readers park.
    sockets: Vec<Option<FetchId>>,
    reconnect: Vec<bool>,
}

impl Pool {
    fn new(profile: Profile) -> Self {
        let n = match profile.protocol {
            Protocol::Http1 { n, .. } => n,
            Protocol::Multiplexed => 0,
        };
        Self {
            profile,
            sockets: vec![None; n],
            reconnect: vec![false; n],
        }
    }

    fn acquire(&mut self, id: FetchId) -> Option<u32> {
        match self.profile.protocol {
            Protocol::Multiplexed => Some(0),
            Protocol::Http1 { handshake_rtts, .. } => {
                // Browsers prefer an idle keep-alive socket over opening another.
                let i = (0..self.sockets.len())
                    .filter(|&i| self.sockets[i].is_none())
                    .min_by_key(|&i| self.reconnect[i])?;
                self.sockets[i] = Some(id);
                Some(if std::mem::take(&mut self.reconnect[i]) {
                    handshake_rtts
                } else {
                    0
                })
            }
        }
    }

    fn release(&mut self, id: FetchId, reset: bool) {
        if let Some(slot) = self.sockets.iter().position(|s| *s == Some(id)) {
            self.sockets[slot] = None;
            self.reconnect[slot] = reset;
        }
    }
}

/// Observed clocks and byte counters for one real engine GET.
#[derive(Debug)]
pub struct Request {
    pub object: rg_core::ObjectId,
    pub mode: rg_core::FetchMode,
    pub id: FetchId,
    pub source: SourceId,
    pub offset: u64,
    pub len: u64,
    pub class: FetchClass,
    pub cohort: usize,
    pub dispatch_ms: f64,
    pub headers_ms: Option<f64>,
    pub end_ms: Option<f64>,
    pub cancelled: bool,
    pub foreground_bytes: u64,
    pub speculative_bytes: u64,
    pub parked: bool,
    pub handshake_rtts: u32,
    /// Absolute byte intervals claimed while this initially speculative GET
    /// served a particular foreground view. A promoted block may straddle
    /// the start of its interval when a prefix arrived before admission.
    pub claims: BTreeMap<usize, Vec<std::ops::Range<u64>>>,
    /// Bytes delivered to the engine at each application read (relative end offset, clock).
    pub delivery: Vec<(u64, f64)>,
    /// Piecewise-linear wire service segments (wire start, wire end, time start,
    /// time end). These measure arrival independent of application read size.
    pub wire_service: Vec<(f64, f64, f64, f64)>,
}

struct Body {
    req: usize,
    origin: u32,
    ready: Option<f64>,
    wire: f64,
    app: u64,
    parked: bool,
    next_chunk: u64,
}

pub struct TimedNet {
    now: f64,
    pools: BTreeMap<u32, Pool>,
    files: BTreeMap<(SourceId, rg_core::ObjectId), (u32, Arc<[u8]>, String)>,
    bodies: BTreeMap<FetchId, Body>,
    pub requests: Vec<Request>,
    pub cohort: usize,
    /// Foreground-owned bytes arriving while each viewport was active.
    pub foreground_bytes_by_view: BTreeMap<usize, u64>,
    quantum: u64,
    /// Optional FNV-1a of every emitted action and its fields, including output
    /// bytes. Fetches use their ABI-4 foreground representation for comparison
    /// against the pre-prefetch engine.
    pub action_digest: Option<u64>,
    pub action_count: usize,
}

impl TimedNet {
    pub fn new(seed: u64) -> Self {
        Self {
            now: 0.,
            pools: BTreeMap::new(),
            files: BTreeMap::new(),
            bodies: BTreeMap::new(),
            requests: vec![],
            cohort: 0,
            foreground_bytes_by_view: BTreeMap::new(),
            action_digest: None,
            action_count: 0,
            quantum: Rng::new(seed).range(8192, 16385) as u64,
        }
    }

    pub fn add_source(
        &mut self,
        engine: &mut Engine,
        id: SourceId,
        origin: u32,
        profile: Profile,
        bytes: Arc<[u8]>,
        etag: &str,
    ) {
        let transport = match profile.protocol {
            Protocol::Http1 { n, .. } => Transport::Http1 { connections: n },
            Protocol::Multiplexed => Transport::Multiplexed,
        };
        engine.set_transport(id, origin, transport);
        self.pools
            .entry(origin)
            .or_insert_with(|| Pool::new(profile));
        self.files.insert(
            (id, rg_core::ObjectId::ROOT),
            (origin, bytes, etag.to_owned()),
        );
    }
    pub fn add_object(
        &mut self,
        id: SourceId,
        object: rg_core::ObjectId,
        bytes: Arc<[u8]>,
        etag: &str,
    ) {
        let origin = self.files[&(id, rg_core::ObjectId::ROOT)].0;
        self.files
            .insert((id, object), (origin, bytes, etag.to_owned()));
    }

    pub fn replace(&mut self, source: SourceId, bytes: Arc<[u8]>, etag: &str) {
        let file = self
            .files
            .get_mut(&(source, rg_core::ObjectId::ROOT))
            .unwrap();
        file.1 = bytes;
        file.2 = etag.to_owned();
    }

    pub fn now_ms(&self) -> f64 {
        self.now
    }

    fn start(
        &mut self,
        id: FetchId,
        source: SourceId,
        object: rg_core::ObjectId,
        mode: rg_core::FetchMode,
        offset: u64,
        len: u64,
        class: FetchClass,
    ) {
        let (origin, file, _) = &self.files[&(source, object)];
        let len = len.min((file.len() as u64).checked_sub(offset).unwrap());
        let req = self.requests.len();
        self.requests.push(Request {
            object,
            mode,
            id,
            source,
            offset,
            len,
            class,
            cohort: self.cohort,
            dispatch_ms: self.now,
            headers_ms: None,
            end_ms: None,
            cancelled: false,
            foreground_bytes: 0,
            speculative_bytes: 0,
            parked: false,
            handshake_rtts: 0,
            claims: BTreeMap::new(),
            delivery: vec![],
            wire_service: vec![],
        });
        self.bodies.insert(
            id,
            Body {
                req,
                origin: *origin,
                ready: None,
                wire: 0.,
                app: 0,
                parked: false,
                next_chunk: len.min(self.quantum),
            },
        );
    }

    fn close(&mut self, id: FetchId, cancelled: bool) {
        if let Some(b) = self.bodies.remove(&id) {
            let r = &mut self.requests[b.req];
            r.end_ms = Some(self.now);
            r.cancelled = cancelled;
            self.pools.get_mut(&b.origin).unwrap().release(
                id,
                cancelled && r.headers_ms.is_some() && b.wire < r.len as f64,
            );
        }
    }

    fn headers(&mut self, e: &mut Engine) -> bool {
        let mut changed = false;
        let mut rejected = vec![];
        // A resident foreground wave gets priority among requests queued in the browser.
        let mut ids: Vec<_> = self.bodies.keys().copied().collect();
        ids.sort_by_key(|&id| (e.fetch_is_speculative(id), id));
        for id in ids {
            let b = self.bodies.get_mut(&id).unwrap();
            let pool = self.pools.get_mut(&b.origin).unwrap();
            let r = &mut self.requests[b.req];
            if b.ready.is_none() {
                let Some(extra) = pool.acquire(id) else {
                    continue;
                };
                r.handshake_rtts = extra;
                b.ready = Some(self.now + pool.profile.rtt_ms * f64::from(1 + extra));
            }
            if r.headers_ms.is_none() && b.ready.unwrap() <= self.now + 1e-8 {
                changed = true;
                r.headers_ms = Some(self.now);
                let (_, file, etag) = &self.files[&(r.source, r.object)];
                let result = e.response_begin(
                    id,
                    &ResponseMeta {
                        status: if r.mode == rg_core::FetchMode::Range {
                            206
                        } else {
                            200
                        },
                        content_range_start: (r.mode == rg_core::FetchMode::Range)
                            .then_some(r.offset),
                        content_range_end_inclusive: (r.mode == rg_core::FetchMode::Range)
                            .then(|| (r.offset + r.len).saturating_sub(1)),
                        content_length: Some(if r.mode == rg_core::FetchMode::Range {
                            r.len
                        } else {
                            file.len() as u64
                        }),
                        complete_length: Some(file.len() as u64),
                        validator: Some(etag.clone()),
                    },
                );
                if let Err(err) = result {
                    rejected.push((id, err.to_string()));
                }
            }
        }
        for (id, err) in rejected {
            e.fetch_end(id, Err(err));
            self.close(id, true);
        }
        changed
    }

    fn flush(&mut self, e: &mut Engine) -> bool {
        let mut changed = false;
        let fg = self.bodies.iter().any(|(id, b)| {
            self.requests[b.req].headers_ms.is_some() && !e.fetch_is_speculative(*id)
        });
        let mut done = vec![];
        for (&id, b) in &mut self.bodies {
            let r = &mut self.requests[b.req];
            let spec = e.fetch_is_speculative(id);
            if !spec && (r.class == FetchClass::Speculative || r.cohort != self.cohort) {
                let fg = e.foreground_bytes(id, (r.len - b.app) as usize) as u64;
                if fg > 0 {
                    let start = r.offset + b.app;
                    let end = start + fg;
                    let intervals = r.claims.entry(self.cohort).or_default();
                    if let Some(last) = intervals.last_mut().filter(|last| last.end >= start) {
                        last.end = last.end.max(end);
                    } else {
                        intervals.push(start..end);
                    }
                }
            }
            b.parked = fg && spec && r.headers_ms.is_some();
            r.parked |= b.parked;
            if b.parked || r.headers_ms.is_none() {
                continue;
            }
            let available = ((b.wire + 1e-7).floor() as u64).min(r.len);
            if available < b.next_chunk {
                continue;
            }
            let credit = e.read_credit(id, (available - b.app) as usize) as u64;
            if credit == 0 && r.len != 0 {
                continue;
            }
            changed = true;
            let end = b.app + credit;
            let (_, file, _) = &self.files[&(r.source, r.object)];
            let bytes = &file[(r.offset + b.app) as usize..(r.offset + end) as usize];
            // Account before ingest: a read may release SharedUntil or finish
            // the query mid-span, and the remaining suffix is background.
            let fg_bytes = e.foreground_bytes(id, bytes.len()) as u64;
            *self
                .foreground_bytes_by_view
                .entry(self.cohort)
                .or_default() += fg_bytes;
            r.foreground_bytes += fg_bytes;
            let result = e.ingest_bytes(id, bytes).map_err(|err| err.to_string());
            if spec {
                r.speculative_bytes += credit
            }
            r.delivery.push((end, self.now));
            b.app = end;
            b.next_chunk = (end + self.quantum).min(r.len);
            if result.is_err() || end == r.len {
                done.push((id, result));
            }
        }
        for (id, result) in done {
            let r = &self.requests[self.bodies[&id].req];
            if !r.parked {
                let start = r.headers_ms.unwrap();
                e.observe_fetch(
                    id,
                    (start - r.dispatch_ms).round() as u32,
                    start as u64,
                    self.now as u64,
                );
            }
            let cancelled = result.is_err();
            e.fetch_end(id, result);
            self.close(id, cancelled);
        }
        changed
    }

    /// Advance to the next camera/debounce/timer boundary, delivering all earlier
    /// transport events and ready engine actions at their actual virtual times.
    pub fn run_until(
        &mut self,
        e: &mut Engine,
        deadline: f64,
        mut output: impl FnMut(&mut Engine, Action),
    ) {
        assert!(deadline >= self.now);
        loop {
            e.set_clock_ms(self.now);
            loop {
                let action = e.poll(WorkBudget::UNLIMITED);
                if let Some(h) = &mut self.action_digest {
                    let repr = match &action {
                        Action::Fetch {
                            object,
                            id,
                            source,
                            offset,
                            len,
                            class: FetchClass::Foreground,
                        } => format!(
                            "Fetch {{ object: {object:?}, id: {id:?}, source: {source:?}, offset: {offset}, len: {len} }}"
                        ),
                        _ => format!("{action:?}"),
                    };
                    for c in repr.bytes().chain([0]) {
                        *h = (*h ^ u64::from(c)).wrapping_mul(0x100000001b3);
                    }
                    self.action_count += 1;
                }
                match action {
                    Action::Fetch {
                        id,
                        source,
                        offset,
                        len,
                        class,
                        object,
                    } => self.start(
                        id,
                        source,
                        object,
                        e.fetch_mode(id).unwrap(),
                        offset,
                        len,
                        class,
                    ),
                    Action::Cancel { id } => self.close(id, true),
                    Action::Yield => continue,
                    Action::Idle => break,
                    a => output(e, a),
                }
            }
            let headers = self.headers(e);
            if self.flush(e) || headers {
                continue;
            }
            if self.now >= deadline {
                return;
            }
            let mut dt = deadline - self.now;
            let mut targets = vec![];
            let mut counts = BTreeMap::<u32, usize>::new();
            // An H2 connection shares one flow-control window across its parked
            // streams. An H1 connection has an independent receive window.
            let mut parked = BTreeMap::<u32, (usize, f64)>::new();
            for b in self.bodies.values().filter(|b| b.parked) {
                let state = parked.entry(b.origin).or_default();
                state.0 += 1;
                state.1 += b.wire - b.app as f64;
            }
            for (&id, b) in &self.bodies {
                let r = &self.requests[b.req];
                if let Some(ready) = b.ready
                    && r.headers_ms.is_none()
                {
                    dt = dt.min((ready - self.now).max(0.));
                }
                if r.headers_ms.is_none() {
                    continue;
                }
                let target = if b.parked {
                    let (count, used) = parked[&b.origin];
                    let profile = self.pools[&b.origin].profile;
                    if profile.protocol == Protocol::Multiplexed {
                        (b.wire + (profile.rwnd as f64 - used).max(0.) / count as f64)
                            .min(r.len as f64)
                    } else {
                        (b.app as f64 + profile.rwnd as f64).min(r.len as f64)
                    }
                } else {
                    b.next_chunk as f64
                };
                if target > b.wire + 1e-7 {
                    *counts.entry(b.origin).or_default() += 1;
                    targets.push((id, target));
                }
            }
            for &(id, target) in &targets {
                let b = &self.bodies[&id];
                let rate = self.pools[&b.origin].profile.bytes_per_ms() / counts[&b.origin] as f64;
                dt = dt.min((target - b.wire) / rate);
            }
            assert!(dt > 0., "stalled network clock at {} ms", self.now);
            for (id, target) in targets {
                let b = self.bodies.get_mut(&id).unwrap();
                let rate = self.pools[&b.origin].profile.bytes_per_ms() / counts[&b.origin] as f64;
                let next = (b.wire + dt * rate).min(target);
                self.requests[b.req]
                    .wire_service
                    .push((b.wire, next, self.now, self.now + dt));
                b.wire = next;
            }
            self.now = (self.now + dt).min(deadline);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h1_burst_reuses_five_healthy_sockets_and_reconnects_once() {
        let mut p = Pool::new(Profile::P2);
        assert_eq!(p.acquire(FetchId(0)), Some(0));
        for id in 1..6 {
            assert_eq!(p.acquire(FetchId(id)), Some(0));
        }
        assert_eq!(p.acquire(FetchId(6)), None);
        p.release(FetchId(0), true);
        assert_eq!(p.acquire(FetchId(6)), Some(1));
        p.release(FetchId(6), false);
        assert_eq!(p.acquire(FetchId(7)), Some(0));
        let mut h2 = Pool::new(Profile::P1);
        assert_eq!(h2.acquire(FetchId(0)), Some(0));
        h2.release(FetchId(0), true);
        assert_eq!(h2.acquire(FetchId(1)), Some(0));
    }
}
