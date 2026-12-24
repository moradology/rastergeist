use std::collections::BTreeMap;

use rg_core::{FetchId, FragToken, QueryId, SourceId, WorkBudget};
use rg_format::parse_cog;
use rg_testkit::Compression as TiffCompression;
use rg_testkit::geotiff::*;

use super::*;

const BAND0_IR: [u8; 12] = [1, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0];
const SIZE: u32 = 256;
const BBOX: [f64; 4] = [-1_000_000.0, -1_000_000.0, 1_000_000.0, 1_000_000.0];

fn cog_bytes() -> Vec<u8> {
    let spec = GeoTiffSpec {
        width: SIZE,
        height: SIZE,
        sample: GeoTiffSample::U16,
        bands: 1,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: Some("65535"),
        bbox: BBOX,
        epsg: 3857,
    };
    let options = GeoTiffWriteOptions {
        compression: TiffCompression::Deflate,
        tile_size: Some(128),
        overviews: false,
        ..Default::default()
    };
    write_geotiff_with_options(&spec, options, |buf| {
        for py in 0..SIZE {
            for px in 0..SIZE {
                let v = ((px * 7 + py * 13) % 4000 + 1) as u16;
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    })
    .to_vec()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn session() -> Session {
    Session::new(SessionConfig::default())
}

fn viewport(sources: &[u32]) -> Submit {
    Submit::Viewport {
        sources: sources.to_vec(),
        bands: None,
        bounds: BBOX,
        width: 64,
        height: 64,
        resample: 0,
        vmin: 0.0,
        vmax: 4000.0,
        ramp: 2,
        ir: BAND0_IR.to_vec(),
    }
}

fn submit(s: &mut Session, sub: Submit) -> (QueryId, Vec<Event>) {
    let events = s.command(Cmd::Submit(sub));
    let q = events
        .iter()
        .find_map(|e| match e {
            Event::Submitted { query, .. } => Some(*query),
            _ => None,
        })
        .unwrap_or_else(|| panic!("submit rejected: {events:?}"));
    (q, events)
}

/// Counts terminal outcomes per query from both event and poll channels.
#[derive(Default)]
struct Ledger {
    kinds: BTreeMap<QueryId, RunKind>,
    terminals: BTreeMap<QueryId, Vec<Outcome>>,
}

impl Ledger {
    fn events(&mut self, events: &[Event]) {
        for e in events {
            match e {
                Event::Submitted { query, kind } => {
                    assert!(self.kinds.insert(*query, *kind).is_none(), "id reuse");
                }
                Event::Terminal(t) => self
                    .terminals
                    .entry(t.query)
                    .or_default()
                    .push(t.outcome.clone()),
                _ => {}
            }
        }
    }

    fn poll(&mut self, r: &PollRecord) {
        if let Some(&kind) = self.kinds.get(&QueryId(r.query))
            && let Some(t) = r.terminal(kind)
        {
            self.terminals.entry(t.query).or_default().push(t.outcome);
        }
    }

    fn assert_exactly_once(&self) {
        for q in self.kinds.keys() {
            let n = self.terminals.get(q).map_or(0, Vec::len);
            assert_eq!(n, 1, "{q:?} had {n} terminals: {:?}", self.terminals.get(q));
        }
        assert!(self.terminals.keys().all(|q| self.kinds.contains_key(q)));
    }
}

/// A simulated network that serves the synthetic COG for sources `1..=3`.
struct Host {
    file: Vec<u8>,
    inflight: BTreeMap<u64, Flight>,
    fail_per_mille: usize,
}

struct Flight {
    source: u32,
    offset: u64,
    cursor: u64,
    end: u64,
    began: bool,
}

impl Host {
    fn new(file: Vec<u8>) -> Self {
        Self {
            file,
            inflight: BTreeMap::new(),
            fail_per_mille: 0,
        }
    }

    /// One poll, then (maybe) one network delivery. Returns the poll record.
    fn step(
        &mut self,
        s: &mut Session,
        led: &mut Ledger,
        rng: &mut Rng,
        budget: u64,
    ) -> PollRecord {
        let rec = s.poll(WorkBudget(budget));
        led.poll(&rec);
        match &rec.payload {
            Payload::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                let end = (offset + len).min(self.file.len() as u64);
                self.inflight.insert(
                    *id,
                    Flight {
                        source: *source,
                        offset: *offset,
                        cursor: *offset,
                        end,
                        began: false,
                    },
                );
            }
            Payload::CancelFetch { id } => {
                self.inflight.remove(id);
            }
            Payload::Emit { token, len, .. } | Payload::NativeStrip { token, len, .. } => {
                assert_eq!(
                    s.fragment(FragToken(*token)).map(<[u8]>::len),
                    Some(*len as usize)
                );
                led.events(&s.command(Cmd::ReleaseFrag(FragToken(*token))));
                assert!(s.fragment(FragToken(*token)).is_none());
            }
            _ => {}
        }
        if self.inflight.is_empty() || !matches!(rec.tag, PollTag::Idle | PollTag::Yield) {
            return rec;
        }
        let keys: Vec<u64> = self.inflight.keys().copied().collect();
        let id = keys[rng.below(keys.len())];
        let fl = self.inflight.get_mut(&id).unwrap();
        if fl.source > 3 || rng.below(1000) < self.fail_per_mille {
            self.inflight.remove(&id);
            led.events(&s.command(Cmd::FetchFail {
                fetch: FetchId(id),
                reason: "simulated outage".into(),
            }));
            return rec;
        }
        if !fl.began {
            fl.began = true;
            led.events(&s.command(Cmd::ResponseHeaders {
                fetch: FetchId(id),
                meta: rg_exec::ResponseMeta::partial(fl.offset..fl.end, self.file.len() as u64),
            }));
        }
        let next = (fl.cursor + 1 + rng.below(8192) as u64).min(fl.end);
        let bytes = self.file[fl.cursor as usize..next as usize].to_vec();
        fl.cursor = next;
        let done = fl.cursor >= fl.end;
        led.events(&s.command(Cmd::IngestBytes {
            fetch: FetchId(id),
            bytes,
        }));
        if done {
            self.inflight.remove(&id);
            led.events(&s.command(Cmd::FetchEnd {
                fetch: FetchId(id),
                ok: true,
            }));
        }
        rec
    }

    /// Run until the active run reaches a terminal poll record or `max` steps pass.
    fn run_to_terminal(&mut self, s: &mut Session, led: &mut Ledger, rng: &mut Rng, max: usize) {
        for _ in 0..max {
            if s.active().is_none() {
                return;
            }
            self.step(s, led, rng, u64::MAX);
        }
        panic!("run did not terminate in {max} steps");
    }
}

fn register(s: &mut Session, source: u32, file: &[u8]) {
    let index = parse_cog(file).unwrap();
    s.command(Cmd::RegisterSource {
        source: SourceId(source),
        index: Box::new(index),
    });
}

// ---- wire encoding ---------------------------------------------------------------------

#[test]
fn poll_record_wire_round_trips_every_payload() {
    let records = [
        PollRecord::idle(),
        PollRecord {
            tag: PollTag::ReadCredit,
            query: 4,
            payload: Payload::ReadCredit {
                id: 42,
                bytes: 16384,
            },
        },
        PollRecord {
            tag: PollTag::Yield,
            query: 3,
            payload: Payload::None,
        },
        PollRecord {
            tag: PollTag::Fetch,
            query: 4,
            payload: Payload::Fetch {
                class: rg_exec::FetchClass::Speculative,
                id: u64::MAX - 1,
                source: 9,
                offset: 1 << 40,
                len: 65_536,
            },
        },
        PollRecord {
            tag: PollTag::CancelFetch,
            query: 4,
            payload: Payload::CancelFetch { id: 77 },
        },
        PollRecord {
            tag: PollTag::Emit,
            query: 5,
            payload: Payload::Emit {
                rect: [1, 2, 3, 4],
                format: 1,
                token: 99,
                len: 48,
            },
        },
        PollRecord {
            tag: PollTag::NativeStrip,
            query: 6,
            payload: Payload::NativeStrip {
                group: 42,
                tile_id: 1,
                ifd: 2,
                tx: 3,
                ty: 4,
                row_start: 5,
                row_count: 6,
                tile_w: 7,
                tile_h: 8,
                format: 3,
                token: 10,
                len: 1024,
            },
        },
        PollRecord {
            tag: PollTag::NativeView,
            query: 6,
            payload: Payload::NativeView { len: 333 },
        },
        PollRecord {
            tag: PollTag::ResidentAnalytics,
            query: 6,
            payload: Payload::ResidentAnalytics([3, 16, 8, 512]),
        },
        PollRecord {
            tag: PollTag::Done,
            query: 7,
            payload: Payload::Done(DoneSummary {
                counters: [1, 2, 3, 4, 5, 6, 7, 8],
                key_first: [4, 2048],
                series: Some(vec![[1, 0, 0, 0, 0, 0, 0, 0]; 2]),
                decode_paths: [2, 3, 1],
                resolved_ifd: 2,
                histogram: vec![0, 1, 2, u32::MAX, 5],
            }),
        },
        PollRecord {
            tag: PollTag::Failed,
            query: 8,
            payload: Payload::Failed {
                message: "fetch failed: ünïcode".into(),
            },
        },
        PollRecord {
            tag: PollTag::GridMismatch,
            query: 8,
            payload: Payload::Failed {
                message: String::new(),
            },
        },
        PollRecord {
            tag: PollTag::GpuBudget,
            query: 8,
            payload: Payload::Failed {
                message: "over budget".into(),
            },
        },
    ];
    let mut stream = Vec::new();
    for r in &records {
        let bytes = r.encode();
        assert_eq!(bytes.len() % 8, 0, "{r:?}");
        assert_eq!(bytes.len(), r.encoded_len());
        // Exact-size and oversize buffers both work; undersize reports the need.
        let mut exact = vec![0xAA; bytes.len()];
        assert_eq!(r.encode_into(&mut exact), Ok(bytes.len()));
        assert_eq!(exact, bytes);
        if !bytes.is_empty() {
            let mut small = vec![0xAA; bytes.len() - 1];
            assert_eq!(r.encode_into(&mut small), Err(bytes.len()));
            assert!(small.iter().all(|&b| b == 0xAA), "no partial write");
        }
        assert_eq!(PollRecord::decode(&bytes), Ok((r.clone(), bytes.len())));
        assert_eq!(
            PollRecord::decode(&bytes[..bytes.len() - 1]),
            Err(WireError::Truncated)
        );
        stream.extend_from_slice(&bytes);
    }
    // Back-to-back records decode in order.
    let mut at = 0;
    for r in &records {
        let (d, n) = PollRecord::decode(&stream[at..]).unwrap();
        assert_eq!(&d, r);
        at += n;
    }
    assert_eq!(at, stream.len());
    assert_eq!(
        PollRecord::decode(&[0xFE, 0xFF, 0xFF, 0x7F, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        Err(WireError::BadTag(0x7FFF_FFFE))
    );
}

#[test]
fn poll_tags_keep_the_legacy_rg_poll_codes() {
    for (tag, code) in [
        (PollTag::Idle, 0),
        (PollTag::Fetch, 1),
        (PollTag::Emit, 2),
        (PollTag::Done, 3),
        (PollTag::Yield, 4),
        (PollTag::CancelFetch, 5),
        (PollTag::NativeView, 6),
        (PollTag::NativeStrip, 7),
        (PollTag::ResidentAnalytics, 8),
        (PollTag::GpuLayer, 9),
        (PollTag::NativeBandStrip, 10),
        (PollTag::Failed, -1),
        (PollTag::GridMismatch, -2),
        (PollTag::GpuBudget, -5),
    ] {
        assert_eq!(tag.code(), code);
        assert_eq!(PollTag::from_code(code), Some(tag));
    }
    assert_eq!(PollTag::from_code(11), None);
}

// ---- supersession / cancel -------------------------------------------------------------

#[test]
fn render_supersedes_render() {
    let mut s = session();
    let (a, _) = submit(&mut s, viewport(&[1]));
    let (b, events) = submit(&mut s, viewport(&[2]));
    assert_ne!(a, b);
    assert_eq!(
        events,
        vec![
            Event::Terminal(Terminal {
                query: a,
                kind: RunKind::Render,
                outcome: Outcome::Superseded { by: Some(b) }
            }),
            Event::Submitted {
                query: b,
                kind: RunKind::Render
            },
        ]
    );
    assert_eq!(s.active(), Some(b));
    assert_eq!(s.outcome(a), Some(Outcome::Superseded { by: Some(b) }));
    assert_eq!(s.outcome(b), None);
}

#[test]
fn render_supersedes_probe_and_probe_supersedes_render() {
    let mut s = session();
    let (p, _) = submit(&mut s, Submit::Probe { sources: vec![1] });
    assert_eq!(s.run(p).unwrap().kind, RunKind::Probe);
    let (r, events) = submit(&mut s, viewport(&[1]));
    assert_eq!(
        events[0],
        Event::Terminal(Terminal {
            query: p,
            kind: RunKind::Probe,
            outcome: Outcome::Superseded { by: Some(r) }
        })
    );
    let (p2, events) = submit(&mut s, Submit::Probe { sources: vec![2] });
    assert_eq!(
        events[0],
        Event::Terminal(Terminal {
            query: r,
            kind: RunKind::Render,
            outcome: Outcome::Superseded { by: Some(p2) }
        })
    );
    assert_eq!(s.active(), Some(p2));
    // Nothing from the superseded runs leaks out of poll.
    for _ in 0..8 {
        let rec = s.poll(WorkBudget(u64::MAX));
        assert!(rec.query == 0 || rec.query == p2.0, "{rec:?}");
    }
}

#[test]
fn cancel_is_exactly_once_and_ignores_stale_ids() {
    let mut s = session();
    let (a, _) = submit(&mut s, viewport(&[1]));
    // Cancelling a different id does nothing.
    assert!(s.command(Cmd::Cancel(QueryId(a.0 + 100))).is_empty());
    assert_eq!(s.active(), Some(a));
    let events = s.command(Cmd::Cancel(a));
    assert_eq!(
        events,
        vec![Event::Terminal(Terminal {
            query: a,
            kind: RunKind::Render,
            outcome: Outcome::Cancelled
        })]
    );
    assert!(s.command(Cmd::Cancel(a)).is_empty());
    assert!(s.command(Cmd::CancelActive).is_empty());
    assert_eq!(s.active(), None);
    // Cancelling must not make a later query's own terminal go missing.
    let (b, _) = submit(&mut s, viewport(&[1]));
    assert_eq!(s.command(Cmd::CancelActive).len(), 1);
    assert_eq!(s.outcome(b), Some(Outcome::Cancelled));
    assert_eq!(s.outcome(a), Some(Outcome::Cancelled));
}

#[test]
fn supersede_active_without_replacement() {
    let mut s = session();
    let (a, _) = submit(&mut s, viewport(&[1]));
    let events = s.command(Cmd::SupersedeActive);
    assert_eq!(
        events,
        vec![Event::Terminal(Terminal {
            query: a,
            kind: RunKind::Render,
            outcome: Outcome::Superseded { by: None }
        })]
    );
    assert!(s.command(Cmd::SupersedeActive).is_empty());
    assert_eq!(s.poll(WorkBudget(1)).tag, PollTag::Idle);
}

// ---- rejection / error scoping ---------------------------------------------------------

#[test]
fn a_continuous_palette_ramp_without_its_palette_is_rejected() {
    let mut s = session();
    let mut sub = viewport(&[1]);
    if let Submit::Viewport { ramp, .. } = &mut sub {
        *ramp = 7;
    }
    for (custom_palette, accepted) in [
        (None, false),
        (Some(vec![7; 10]), false),
        (Some(vec![7; 1024]), true),
    ] {
        let options = SubmitOptions {
            custom_palette,
            ..Default::default()
        };
        let events = s.command(Cmd::SubmitWith(sub.clone(), options));
        match events.last() {
            Some(Event::Submitted { .. }) => assert!(accepted),
            Some(Event::Rejected { error }) => {
                assert!(!accepted);
                assert_eq!(error, "ramp 7 needs a 1024-byte palette");
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn rejected_submit_reports_its_own_error_and_disturbs_nothing() {
    let mut s = session();
    let junk = vec![0xffu8; 3];
    let ir_submit = |ir: Vec<u8>| Submit::Ir {
        sources: None,
        num_inputs: 1,
        ifd: 0,
        window: [0, 0, 1, 1],
        vmin: 0.0,
        vmax: 1.0,
        ramp: 0,
        ir,
    };
    let vp = |ir: Vec<u8>| match viewport(&[1]) {
        Submit::Viewport {
            sources,
            bands,
            bounds,
            width,
            height,
            resample,
            vmin,
            vmax,
            ramp,
            ..
        } => Submit::Viewport {
            sources,
            bands,
            bounds,
            width,
            height,
            resample,
            vmin,
            vmax,
            ramp,
            ir,
        },
        _ => unreachable!(),
    };
    let rejected = |s: &mut Session, sub: Submit| match s.command(Cmd::Submit(sub)).as_slice() {
        [Event::Rejected { error }] => error.clone(),
        other => panic!("expected a single rejection, got {other:?}"),
    };

    let (live, _) = submit(&mut s, viewport(&[1]));
    for make in [&(|ir| ir_submit(ir)) as &dyn Fn(Vec<u8>) -> Submit, &|ir| {
        vp(ir)
    }] {
        assert!(rejected(&mut s, make(junk.clone())).starts_with("IR compile error"));
        // The empty-IR error is its own, not the previous rejection's.
        assert_eq!(rejected(&mut s, make(Vec::new())), "empty expression IR");
        assert!(rejected(&mut s, make(junk.clone())).starts_with("IR compile error"));
    }
    // The running query was not superseded and no run was created.
    assert_eq!(s.active(), Some(live));
    assert_eq!(s.outcome(live), None);
    // A successful submission after rejections carries no error.
    let (next, _) = submit(&mut s, viewport(&[1]));
    assert_eq!(s.run(next).unwrap().error(), None);
    assert_eq!(
        s.outcome(live),
        Some(Outcome::Superseded { by: Some(next) })
    );
}

#[test]
fn validation_errors_match_legacy_text() {
    let mut s = session();
    let err = |s: &mut Session, sub| match s.command(Cmd::Submit(sub)).pop() {
        Some(Event::Rejected { error }) => error,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        err(&mut s, Submit::Probe { sources: vec![] }),
        "probe needs 1..=256 source IDs"
    );
    let Submit::Viewport { .. } = viewport(&[1]) else {
        unreachable!()
    };
    let mut bad = viewport(&[1]);
    if let Submit::Viewport { width, .. } = &mut bad {
        *width = 0;
    }
    assert_eq!(
        err(&mut s, bad),
        "invalid EPSG:3857 viewport bounds or dimensions"
    );
    assert_eq!(
        err(
            &mut s,
            Submit::XyzTile {
                sources: vec![1],
                z: 31,
                x: 0,
                y: 0,
                tms_flip: false,
                tile_size: 256,
                resample: 0,
                vmin: 0.0,
                vmax: 1.0,
                ramp: 0,
                ir: BAND0_IR.to_vec()
            }
        ),
        "invalid XYZ tile z=31, tile_size=256"
    );
    assert!(
        err(&mut s, viewport(&[]))
            .starts_with("IR requires 1 inputs but only 0 source IDs were supplied")
    );
    assert_eq!(s.active(), None);
}

#[test]
fn host_io_errors_are_rejections_not_run_failures() {
    let mut s = session();
    let (q, _) = submit(&mut s, Submit::Probe { sources: vec![3] });
    let rec = s.poll(WorkBudget(u64::MAX));
    let Payload::Fetch { id, offset, .. } = rec.payload else {
        panic!("expected a metadata fetch, got {rec:?}")
    };
    // A 206 whose Content-Range starts elsewhere violates the range contract.
    let events = s.command(Cmd::ResponseHeaders {
        fetch: FetchId(id),
        meta: rg_exec::ResponseMeta::partial(offset + 1..100, 100),
    });
    assert!(
        matches!(events.as_slice(), [Event::Rejected { .. }]),
        "{events:?}"
    );
    // The refused header is the host's error to handle; the run is still the engine's.
    assert_eq!(s.outcome(q), None);
}

// ---- end to end ------------------------------------------------------------------------

#[test]
fn render_runs_to_done_with_per_query_results() {
    let file = cog_bytes();
    let mut s = session();
    let mut led = Ledger::default();
    let mut host = Host::new(file.clone());
    let mut rng = Rng(0x9E37_79B9);
    register(&mut s, 1, &file);

    let (q, events) = submit(&mut s, viewport(&[1]));
    led.events(&events);
    let mut done = None;
    let mut emits = 0;
    for _ in 0..10_000 {
        let rec = host.step(&mut s, &mut led, &mut rng, u64::MAX);
        emits += (rec.tag == PollTag::Emit) as u32;
        if rec.tag == PollTag::Done {
            done = Some(rec);
            break;
        }
    }
    let rec = done.expect("render completes");
    assert_eq!(rec.query, q.0);
    assert!(emits > 0);
    let Payload::Done(summary) = &rec.payload else {
        panic!()
    };
    assert_eq!(summary.histogram.len(), 32);
    assert!(summary.counters[1] > 0, "block bytes ingested");
    assert_eq!(s.outcome(q), Some(Outcome::Done));
    assert_eq!(s.histogram(q).unwrap(), summary.histogram);
    assert_eq!(s.resolved_ifd(q), Some(summary.resolved_ifd));
    assert_eq!(s.active(), None);
    // The wire form of the record decodes to itself.
    assert_eq!(PollRecord::decode(&rec.encode()).unwrap().0, rec);

    // A finished query cannot be cancelled or superseded a second time.
    assert!(s.command(Cmd::Cancel(q)).is_empty());
    assert!(s.command(Cmd::CancelActive).is_empty());
    let (q2, events) = submit(&mut s, viewport(&[1]));
    assert!(matches!(events.as_slice(), [Event::Submitted { .. }]));
    led.events(&events);
    // New run starts with no stats of its own (nothing to clear) and q's results survive.
    assert!(s.run(q2).unwrap().is_running());
    assert!(s.histogram(q).is_some());

    // Inspect reads the warm cache of the finished render.
    let hit = s.command(Cmd::Inspect { x: 0.0, y: 0.0 });
    let [Event::Inspected(Some(hit))] = hit.as_slice() else {
        panic!("{hit:?}")
    };
    assert!(!hit.rgb);
    assert_eq!(hit.values[0], 1.0);

    s.command(Cmd::CancelActive);
    led.events(&[]);
    assert_eq!(led.terminals.get(&q), Some(&vec![Outcome::Done]));
}

#[test]
fn fetch_failure_fails_once_and_error_stays_with_its_query() {
    let file = cog_bytes();
    let mut s = session();
    let mut led = Ledger::default();
    let mut rng = Rng(7);
    let mut host = Host::new(file.clone());
    host.fail_per_mille = 1000;
    register(&mut s, 1, &file);

    let (q, events) = submit(&mut s, viewport(&[1]));
    led.events(&events);
    host.run_to_terminal(&mut s, &mut led, &mut rng, 1000);
    let Some(Outcome::Failed { error, code }) = s.outcome(q) else {
        panic!("expected failure, got {:?}", s.outcome(q))
    };
    assert_eq!(code, -1);
    assert!(error.contains("simulated outage"), "{error}");
    assert_eq!(s.run(q).unwrap().error(), Some(error.as_str()));
    // Further polls never re-report the failure.
    for _ in 0..4 {
        assert_eq!(s.poll(WorkBudget(u64::MAX)).tag, PollTag::Idle);
    }
    // Submitting again: the new run has no error, the old one keeps its own.
    let (q2, _) = submit(&mut s, viewport(&[1]));
    assert_eq!(s.run(q2).unwrap().error(), None);
    assert_eq!(s.run(q).unwrap().error(), Some(error.as_str()));
    led.poll(&PollRecord {
        tag: PollTag::Failed,
        query: q.0,
        payload: Payload::Failed { message: error },
    });
}

#[test]
fn failure_queued_before_a_superseding_submit_is_not_a_second_terminal() {
    let file = cog_bytes();
    let mut s = session();
    let mut led = Ledger::default();
    register(&mut s, 1, &file);
    let (a, events) = submit(&mut s, viewport(&[1]));
    led.events(&events);
    // Replacing a source the active query reads fails it inside the engine.
    register(&mut s, 1, &file);
    let (b, events) = submit(&mut s, Submit::Probe { sources: vec![1] });
    led.events(&events);
    for _ in 0..8 {
        let rec = s.poll(WorkBudget(u64::MAX));
        led.poll(&rec);
        assert_ne!(rec.tag, PollTag::Failed, "stale failure leaked: {rec:?}");
    }
    assert_eq!(led.terminals.get(&a).map(Vec::len), Some(1));
    assert_eq!(s.outcome(a), Some(Outcome::Superseded { by: Some(b) }));
}

#[test]
fn probe_completes_for_a_registered_source_and_exposes_bounds() {
    let file = cog_bytes();
    let mut s = session();
    let mut led = Ledger::default();
    let mut rng = Rng(3);
    let mut host = Host::new(file);
    let (p, events) = submit(&mut s, Submit::Probe { sources: vec![3] });
    led.events(&events);
    host.run_to_terminal(&mut s, &mut led, &mut rng, 10_000);
    assert_eq!(s.outcome(p), Some(Outcome::Done));
    let b = s
        .source_bounds_3857(SourceId(3))
        .expect("bounds after probe");
    assert!(
        (b[0] + 1_000_000.0).abs() < 1.0 && (b[2] - 1_000_000.0).abs() < 1.0,
        "{b:?}"
    );
    assert_eq!((b[4], b[5]), (f64::from(SIZE), f64::from(SIZE)));
}

#[test]
fn config_commands_and_palette() {
    let mut s = session();
    assert!(
        s.command(Cmd::SetBudget {
            arena_bytes: 1 << 20,
            streaming_band_rows: 0
        })
        .is_empty()
    );
    s.command(Cmd::SetNativeGpuBudget(1 << 20));
    s.command(Cmd::SetNativeFixedGpuBytes(4096));
    s.command(Cmd::SetNativeResidencyCap(1 << 20));
    s.command(Cmd::ClearNativeResidency);
    // No query: a supplied strip is stale; counters read zero.
    assert!(matches!(
        s.command(Cmd::SupplyResidentAnalytics {
            query: QueryId(1),
            tile: 0,
            y: 0,
            words: vec![0],
        })
        .as_slice(),
        [Event::Rejected { .. }]
    ));
    assert_eq!(
        s.command(Cmd::ResidentStats(QueryId(1))),
        [Event::Reply(Reply::ResidentStats(None))]
    );
    for cmd in [
        Cmd::SetNativeFixedGpuBytes(u64::MAX),
        Cmd::SetNativeResidencyCap(7),
        Cmd::SetNativeMaxTextureSize(16384),
        Cmd::SetGpuLimits {
            max_texture_size: 8192,
            max_array_layers: 2048,
        },
        Cmd::SetPagedNative {
            on: true,
            page_size: 128,
        },
        Cmd::ManifestFailed { seq: u32::MAX },
        Cmd::PagePoolStats,
        Cmd::ClearNativeResidency,
        Cmd::ResidentStats(QueryId(6)),
        Cmd::SupplyResidentAnalytics {
            query: QueryId(4),
            tile: 2,
            y: 16,
            words: vec![1, 2, u32::MAX],
        },
    ] {
        let bytes = encode_cmd(&cmd);
        assert_eq!(
            format!("{:?}", decode_cmd(&bytes).unwrap()),
            format!("{cmd:?}")
        );
        assert!(decode_cmd(&bytes[..bytes.len() - 1]).is_err());
    }
    // Reporting failure for a manifest that has no rollback snapshot is refused, not an error.
    assert_eq!(
        s.command(Cmd::ManifestFailed { seq: 9 }),
        [Event::Reply(Reply::ManifestAck(false))]
    );
    s.command(Cmd::SetTransport {
        source: SourceId(1),
        origin: 0,
        connections: 0,
    });
    s.command(Cmd::SetTransport {
        source: SourceId(2),
        origin: 1,
        connections: 6,
    });
    s.command(Cmd::SetCoalescing {
        max_gap_bytes: 1,
        max_span_bytes: 2,
        max_inflight: 0,
        header_probe_bytes: 0,
    });
    s.command(Cmd::UseAdaptiveCoalescing);
    s.command(Cmd::SetFetchTransport {
        fetch: FetchId(1),
        multiplexed: true,
    });
    s.command(Cmd::SetDrainingEnabled(false));
    s.command(Cmd::ObserveFetch {
        fetch: FetchId(1),
        rtt_ms: 5,
        start_ms: 0,
        end_ms: 10,
    });
    assert!(s.network_estimate(SourceId(1)).is_some());
    // Custom palette: a 1024-byte LUT makes ramp 6 discrete; a wrong length clears it.
    let mut sub = viewport(&[1]);
    if let Submit::Viewport { ramp, resample, .. } = &mut sub {
        *ramp = 6;
        *resample = 1;
    }
    let events = s.command(Cmd::SubmitWith(
        sub.clone(),
        SubmitOptions {
            native_histogram: Some((0.0, 1.0, 8)),
            custom_palette: Some(vec![7; 1024]),
            ..Default::default()
        },
    ));
    assert!(matches!(events.last(), Some(Event::Submitted { .. })));
    // A wrong-length palette is ignored (ramp 6 falls back to the built-in ramp).
    let events = s.command(Cmd::SubmitWith(
        sub,
        SubmitOptions {
            native_histogram: None,
            custom_palette: Some(vec![7; 10]),
            ..Default::default()
        },
    ));
    assert!(matches!(events.last(), Some(Event::Submitted { .. })));
    assert_eq!(ramp_lut(2).unwrap().len(), 1024);
    assert!(ramp_lut(6).is_none());
    assert_eq!(ramp_lut_by_name("turbo").unwrap().len(), 1024);
    assert_eq!(ramp_lut_by_name("viridis_r").unwrap().len(), 1024);
    assert_eq!(ramp_lut_by_name("nlcd").unwrap(), ramp_lut(4).unwrap());
    assert_eq!(
        ramp_lut_by_name("worldcover").unwrap(),
        ramp_lut(5).unwrap()
    );
    assert!(ramp_lut_by_name("nonexistent_cmap").is_none());

    // Wire roundtrip for Cmd::RampLutByName (opcode 75) -> Reply::RampLut (EV_RAMP_LUT).
    let wire_ok = crate::wire::encode_cmd(&Cmd::RampLutByName("turbo".into()));
    let decoded = crate::wire::decode_cmd(&wire_ok).unwrap();
    let reply = s.command(decoded);
    assert!(matches!(
        reply.as_slice(),
        [Event::Reply(Reply::RampLut(Some(lut)))] if lut.as_slice() == ramp_lut_by_name("turbo").unwrap().as_slice()
    ));
    let wire_miss = crate::wire::encode_cmd(&Cmd::RampLutByName("nonexistent_cmap".into()));
    let decoded_miss = crate::wire::decode_cmd(&wire_miss).unwrap();
    assert!(matches!(
        s.command(decoded_miss).as_slice(),
        [Event::Reply(Reply::RampLut(None))]
    ));
    assert_eq!(s.arena_used(), 0);
    assert_eq!(s.native_stats(QueryId(1)), None);
    assert_eq!(s.foreground_bytes(FetchId(1), 10), 0);
}

// ---- property test ---------------------------------------------------------------------

fn random_submit(rng: &mut Rng, ids: usize) -> Submit {
    match rng.below(8) {
        0 | 1 => viewport(&[1]),
        2 => viewport(&[3]),
        3 => Submit::SingleBand {
            source: 3,
            ifd: 0,
            band: 0,
            window: [0, 0, 32, 32],
            vmin: 0.0,
            vmax: 4000.0,
            ramp: 1,
        },
        4 => Submit::Ir {
            sources: Some(vec![2]),
            num_inputs: 1,
            ifd: 0,
            window: [0, 0, 16, 16],
            vmin: 0.0,
            vmax: 4000.0,
            ramp: 0,
            ir: BAND0_IR.to_vec(),
        },
        5 => Submit::Probe {
            sources: if ids.is_multiple_of(2) {
                vec![3]
            } else {
                vec![1, 9]
            },
        },
        6 => Submit::NativeCamera {
            bindings: vec![(1, 0)],
            bounds: BBOX,
            width: 128,
            height: 128,
            ir: BAND0_IR.to_vec(),
        },
        // Always rejected: no run may be created.
        _ => Submit::Ir {
            sources: None,
            num_inputs: 1,
            ifd: 0,
            window: [0, 0, 1, 1],
            vmin: 0.0,
            vmax: 1.0,
            ramp: 0,
            ir: Vec::new(),
        },
    }
}

fn run_sequence(seed: u64, steps: usize) {
    let file = cog_bytes();
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut s = session();
    let mut led = Ledger::default();
    let mut host = Host::new(file.clone());
    host.fail_per_mille = [0, 20, 200][rng.below(3)];
    register(&mut s, 1, &file);
    register(&mut s, 2, &file);
    let mut submitted: Vec<QueryId> = Vec::new();

    let check_invariants = |s: &Session, submitted: &[QueryId]| {
        let running: Vec<_> = submitted
            .iter()
            .filter(|&&q| s.run(q).is_some_and(RunRecord::is_running))
            .collect();
        assert!(running.len() <= 1, "two running runs: {running:?}");
        assert_eq!(running.first().map(|q| **q), s.active());
    };

    for _ in 0..steps {
        match rng.below(16) {
            0..=4 => {
                let sub = random_submit(&mut rng, submitted.len());
                let events = s.command(Cmd::Submit(sub));
                led.events(&events);
                for e in &events {
                    match e {
                        Event::Submitted { query, .. } => submitted.push(*query),
                        Event::Rejected { .. } => {}
                        Event::Terminal(t) => {
                            assert!(matches!(t.outcome, Outcome::Superseded { .. }))
                        }
                        e => panic!("{e:?}"),
                    }
                }
            }
            5 => led.events(&s.command(Cmd::CancelActive)),
            6 => {
                if !submitted.is_empty() {
                    let q = submitted[rng.below(submitted.len())];
                    led.events(&s.command(Cmd::Cancel(q)));
                }
            }
            7 => led.events(&s.command(Cmd::SupersedeActive)),
            8 => {
                let file = host.file.clone();
                register(&mut s, 1, &file);
            }
            _ => {
                let budget = [0, 1, 64, u64::MAX][rng.below(4)];
                for _ in 0..1 + rng.below(3) {
                    host.step(&mut s, &mut led, &mut rng, budget);
                }
            }
        }
        check_invariants(&s, &submitted);
    }

    // Wind down: whatever is still running gets cancelled, then drain every queued action.
    led.events(&s.command(Cmd::CancelActive));
    for _ in 0..64 {
        let rec = s.poll(WorkBudget(u64::MAX));
        led.poll(&rec);
        if rec.tag == PollTag::Idle {
            break;
        }
    }
    check_invariants(&s, &submitted);
    assert_eq!(s.active(), None, "seed {seed}");
    assert_eq!(led.kinds.len(), submitted.len());
    led.assert_exactly_once();
    // Rejected empty-IR submits never produced a run.
    for q in &submitted {
        if let Some(run) = s.run(*q) {
            assert!(!run.is_running());
        }
    }
}

#[test]
fn every_submitted_query_has_exactly_one_terminal_under_random_commands() {
    for seed in 1..=300 {
        run_sequence(seed, 80);
    }
}

#[test]
fn randomized_sequences_reach_every_outcome() {
    // Guard against the property test degenerating into only one kind of outcome.
    let file = cog_bytes();
    let mut seen = [false; 4];
    for seed in 1..=300u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut s = session();
        let mut led = Ledger::default();
        let mut host = Host::new(file.clone());
        host.fail_per_mille = [0, 20, 200][rng.below(3)];
        register(&mut s, 1, &file);
        for _ in 0..40 {
            match rng.below(6) {
                0 | 1 => led.events(&s.command(Cmd::Submit(random_submit(&mut rng, 0)))),
                2 => led.events(&s.command(Cmd::CancelActive)),
                _ => {
                    host.step(&mut s, &mut led, &mut rng, u64::MAX);
                }
            }
        }
        for outs in led.terminals.values() {
            for o in outs {
                seen[match o {
                    Outcome::Done => 0,
                    Outcome::Failed { .. } => 1,
                    Outcome::Superseded { .. } => 2,
                    Outcome::Cancelled => 3,
                }] = true;
            }
        }
    }
    assert_eq!(
        seen, [true; 4],
        "Done/Failed/Superseded/Cancelled all exercised"
    );
}

// ---- wire codec, registry, limits ----------------------------------------------------------

#[test]
fn wire_round_trips_submits_and_rejects_malformed_commands() {
    let subs = [
        viewport(&[1, 2]),
        Submit::Probe {
            sources: vec![3, 4],
        },
        Submit::NativeMosaic {
            bindings: vec![(1, 0), (2, 1)],
            counts: Some(vec![1, 1]),
            n_scenes: 2,
            envelopes: Some(vec![[0.0, 1.0, 2.0, 3.0], [f64::NAN; 4]]).map(|v| v[..1].to_vec()),
            bounds: BBOX,
            width: 4,
            height: 4,
            ir: BAND0_IR.to_vec(),
        },
    ];
    for sub in subs {
        let opts = SubmitOptions {
            mosaic_strategy: rg_exec::MosaicStrategy::Overview {
                scratch_cap: 4096,
                max_batch_scenes: 3,
            },
            native_histogram: Some((0.0, 9.0, 32)),
            custom_palette: Some(vec![9; 1024]),
            nearest_filter: true,
            projection: Some(rg_plan::GroundProjection {
                viewport: [600, 400],
                matrix: [1.; 16],
            }),
            resident_analytics: true,
            scene_values: vec![],
            scene_keys: vec![],
            lut_opaque: false,
        };
        let bytes = encode_cmd(&Cmd::SubmitWith(sub.clone(), opts.clone()));
        match decode_cmd(&bytes).unwrap() {
            Cmd::SubmitWith(back, o) => {
                assert_eq!(format!("{back:?}"), format!("{sub:?}"));
                assert_eq!(o, opts);
            }
            other => panic!("{other:?}"),
        }
        // Every strict prefix is rejected, never a panic or a huge allocation.
        for n in 0..bytes.len() {
            assert!(decode_cmd(&bytes[..n]).is_err());
        }
    }
    assert!(decode_cmd(&[0xff, 0, 0, 0]).is_err());
    let mut huge = encode_cmd(&Cmd::Submit(Submit::Probe { sources: vec![] }));
    let at = huge.len() - 4;
    huge[at..].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_cmd(&huge).is_err());
    let mut trailing = encode_cmd(&Cmd::CancelActive);
    trailing.push(0);
    assert!(decode_cmd(&trailing).is_err());
}

#[test]
fn registry_assigns_stable_ids_and_limits_are_shared() {
    let mut s = session();
    let reply = |s: &mut Session, cmd| match s.command(cmd).pop() {
        Some(Event::Reply(r)) => r,
        other => panic!("{other:?}"),
    };
    let a = reply(
        &mut s,
        Cmd::ResolveSource {
            url: "a.tif".into(),
            revision: "".into(),
        },
    );
    let b = reply(
        &mut s,
        Cmd::ResolveSource {
            url: "b.tif".into(),
            revision: "".into(),
        },
    );
    let a2 = reply(
        &mut s,
        Cmd::ResolveSource {
            url: "a.tif".into(),
            revision: "2".into(),
        },
    );
    let again = reply(
        &mut s,
        Cmd::ResolveSource {
            url: "a.tif".into(),
            revision: "".into(),
        },
    );
    assert_eq!(
        (&a, &b, &again),
        (&Reply::Source(SourceId(1)), &Reply::Source(SourceId(2)), &a)
    );
    assert_eq!(a2, Reply::Source(SourceId(3)));
    assert_eq!(
        reply(&mut s, Cmd::SourceUrl(SourceId(2))),
        Reply::Url(Some("b.tif".into()))
    );
    assert_eq!(reply(&mut s, Cmd::SourceUrl(SourceId(9))), Reply::Url(None));
    assert_eq!(
        reply(&mut s, Cmd::ResolveOrigin("https://x".into())),
        Reply::Origin(1)
    );
    assert_eq!(
        reply(&mut s, Cmd::ResolveOrigin("https://y".into())),
        Reply::Origin(2)
    );
    assert_eq!(
        reply(&mut s, Cmd::ResolveOrigin("https://x".into())),
        Reply::Origin(1)
    );
    assert_eq!(reply(&mut s, Cmd::Limits), Reply::Limits(Limits::current()));
    // The mosaic input cap is enforced by the session, not by the host.
    let too_many = Submit::NativeMosaic {
        bindings: vec![(1, 0); MAX_MOSAIC_INPUTS as usize + 1],
        counts: Some(vec![MAX_INPUTS_PER_SCENE; 17]),
        n_scenes: 17,
        envelopes: None,
        bounds: BBOX,
        width: 1,
        height: 1,
        ir: BAND0_IR.to_vec(),
    };
    match s.command(Cmd::Submit(too_many)).as_slice() {
        [Event::Rejected { error }] => assert_eq!(error, "invalid mosaic size"),
        other => panic!("{other:?}"),
    }
}

// ---- early-stop counters and the host clock -------------------------------------------------

#[test]
fn early_stop_counters_and_timeline_are_readable_after_done() {
    let file = cog_bytes();
    let mut s = session();
    let mut led = Ledger::default();
    let mut host = Host::new(file.clone());
    let mut rng = Rng(0x9E37_79B9);
    register(&mut s, 1, &file);
    // Non-finite clocks are ignored; without any clock every milestone is NaN.
    s.command(Cmd::SetClockMs(f64::NAN));
    let (q0, events) = submit(&mut s, viewport(&[1]));
    led.events(&events);
    assert_eq!(s.early_stop(q0), None, "nothing before Done");
    assert_eq!(s.timeline(q0), None);
    for _ in 0..10_000 {
        if host.step(&mut s, &mut led, &mut rng, u64::MAX).tag == PollTag::Done {
            break;
        }
    }
    assert!(s.timeline(q0).unwrap().iter().all(|t| t.is_nan()));
    // The cold run decoded rows; the warm one below decodes none.
    assert!(s.early_stop(q0).unwrap()[2] > 0);

    s.command(Cmd::SetClockMs(100.0));
    let (q, events) = submit(&mut s, viewport(&[1]));
    led.events(&events);
    for _ in 0..10_000 {
        if host.step(&mut s, &mut led, &mut rng, u64::MAX).tag == PollTag::Done {
            break;
        }
    }
    let [first, _coarse, complete] = s.timeline(q).expect("done");
    // The clock never advanced: stamped milestones are exactly zero.
    assert_eq!((first, complete), (0.0, 0.0));
    assert_eq!(s.early_stop(q).expect("done")[2], 0, "warm re-render");

    // Both read-only commands answer on the wire, and decode from their encoded form.
    for cmd in [Cmd::SetClockMs(12.5), Cmd::EarlyStop(q), Cmd::Timeline(q)] {
        let back = decode_cmd(&encode_cmd(&cmd)).unwrap();
        assert_eq!(format!("{back:?}"), format!("{cmd:?}"));
    }
    let events = s.command(Cmd::EarlyStop(q));
    assert!(matches!(
        events.as_slice(),
        [Event::Reply(Reply::EarlyStop(Some(_)))]
    ));
    let bytes = crate::wire::encode_events(&events).unwrap();
    assert_eq!(&bytes[..4], &crate::wire::EV_EARLY_STOP.to_le_bytes());
    assert_eq!(bytes.len(), 8 + 6 * 8);
    let bytes = crate::wire::encode_events(&s.command(Cmd::Timeline(q))).unwrap();
    assert_eq!(&bytes[..4], &crate::wire::EV_TIMELINE.to_le_bytes());
    assert_eq!(bytes.len(), 8 + 3 * 8);
    assert!(matches!(
        s.command(Cmd::Timeline(QueryId(999))).as_slice(),
        [Event::Reply(Reply::Timeline(None))]
    ));
}

// ---- epochs, scoped mailboxes, held poll record ----------------------------------------

#[test]
fn query_ids_never_collide_across_sessions() {
    let mut ids = std::collections::BTreeSet::new();
    for _ in 0..4 {
        let mut s = session();
        for _ in 0..3 {
            let (q, _) = submit(&mut s, viewport(&[1]));
            assert_ne!(q.0, 0);
            assert!(ids.insert(q), "{q:?} reused by a later engine");
        }
    }
}

#[test]
fn latest_mailboxes_are_scoped_to_their_query() {
    let mut s = session();
    let (a, _) = submit(&mut s, viewport(&[1]));
    assert!(s.native_stats(a).is_some());
    let (p, _) = submit(&mut s, Submit::Probe { sources: vec![1] });
    // The probe replaced the render: its mailboxes must not answer for `a`.
    assert_eq!(s.native_stats(a), None);
    assert!(s.completed_native_tiles(a).is_empty());
    assert!(s.view(a).is_empty());
    assert_eq!(
        s.command(Cmd::ResidentStats(a)),
        [Event::Reply(Reply::ResidentStats(None))]
    );
    assert!(s.native_stats(p).is_some());
}

#[test]
fn only_consumed_fetch_records_require_host_cancellation() {
    for issued in [false, true] {
        let mut s = session();
        let (q, _) = submit(&mut s, Submit::Probe { sources: vec![3] });
        let size = s.peek_len(WorkBudget::UNLIMITED);
        assert_eq!(size, s.peek_len(WorkBudget(0)));
        let fetch = issued.then(|| {
            let Payload::Fetch { id, .. } = s.poll(WorkBudget(0)).payload else {
                panic!("expected metadata request")
            };
            id
        });
        s.command(Cmd::Cancel(q));
        if let Some(id) = fetch {
            assert_eq!(s.poll(WorkBudget(0)).payload, Payload::CancelFetch { id });
            s.ingest_bytes(FetchId(id), &[1]).unwrap();
            assert!(
                s.command(Cmd::FetchEnd {
                    fetch: FetchId(id),
                    ok: true
                })
                .is_empty()
            );
        }
        assert_eq!(s.poll(WorkBudget::UNLIMITED).tag, PollTag::Idle);
    }
}

#[test]
fn peek_len_holds_the_record_until_poll_consumes_it() {
    let mut s = session();
    let (q, _) = submit(&mut s, viewport(&[1]));
    let n = s.peek_len(WorkBudget(u64::MAX));
    assert!(n >= 16);
    // Peeking again neither advances the engine nor changes the record.
    assert_eq!(s.peek_len(WorkBudget(u64::MAX)), n);
    let record = s.poll(WorkBudget(0));
    assert_eq!(record.encode().len(), n);
    assert_ne!(record.tag, PollTag::Idle);
    let _ = q;
    // Consumed: the next record is a fresh one.
    let next = s.poll(WorkBudget(0));
    assert_ne!(next.encode(), record.encode());
}

#[test]
fn duplicate_terminal_is_dropped_without_a_fresh_full_budget_poll() {
    let mut s = session();
    let (a, _) = submit(&mut s, viewport(&[1]));
    // Superseding leaves the engine's failure of `a` (unknown source) possibly queued.
    let (b, _) = submit(&mut s, viewport(&[2]));
    let mut seen = Vec::new();
    for _ in 0..64 {
        let r = s.poll(WorkBudget(0));
        if let Some(kind) = s.run(QueryId(r.query)).map(|run| run.kind)
            && let Some(t) = r.terminal(kind)
        {
            seen.push(t.query);
        }
    }
    assert!(
        !seen.contains(&a),
        "superseded {a:?} reported a second terminal"
    );
    let _ = b;
}

#[test]
fn resident_band_formula_changes_and_one_missing_band() {
    // Same physical B08 moves from slot 0 to slot 1 for NDWI.
    fn normalized_difference(shift: bool) -> Vec<u8> {
        let mut ir = vec![if shift { 7 } else { 5 }, 0];
        for slot in [0, 1] {
            ir.extend([0, slot]);
            ir.extend(1f32.to_le_bytes());
            ir.extend(0f32.to_le_bytes());
        }
        ir.extend([3, 0, 0, 1, 0, 2, 0, 0, 1, 0]);
        if shift {
            ir.push(1);
            ir.extend(0.5f32.to_le_bytes());
            ir.extend([2, 3, 0, 4, 0]);
        }
        ir.extend([5, 2, 0, if shift { 5 } else { 3 }, 0]);
        ir
    }
    let mut s = Session::new(SessionConfig {
        gpu_expr: true,
        ..Default::default()
    });
    let file = cog_bytes();
    for id in 1..=3 {
        register(&mut s, id, &file);
    }
    let mut host = Host::new(file);
    let mut rng = Rng(9345);
    let mut ledger = Ledger::default();
    let mut b08_pool = None;
    for (step, (ids, shift)) in [
        ([1, 2], false),
        ([1, 2], true),
        ([1, 2], false),
        ([3, 1], false),
    ]
    .into_iter()
    .enumerate()
    {
        let (q, events) = submit(
            &mut s,
            Submit::NativeCamera {
                bindings: ids.map(|s| (s, 0)).to_vec(),
                bounds: BBOX,
                width: 256,
                height: 256,
                ir: normalized_difference(shift),
            },
        );
        ledger.events(&events);
        let mut fetches = Vec::new();
        let mut strips = BTreeMap::<u32, usize>::new();
        let mut layers = 0;
        let mut terminal = false;
        for _ in 0..10000 {
            let rec = host.step(&mut s, &mut ledger, &mut rng, u64::MAX);
            match (rec.tag, rec.payload) {
                (PollTag::GpuLayer, _) => {
                    layers += 1;
                    let blob = s.view(q);
                    let d = rg_exec::manifest_v4::decode(blob).unwrap();
                    let layer = d.gpu_layer.unwrap();
                    let binding = &layer.bindings[0];
                    if step == 0 {
                        b08_pool = Some(binding.pool_id);
                    }
                    assert_eq!(binding.source, ids[0]);
                    assert_eq!(layer.segments[0].outputs.len(), 1);
                    assert!(
                        d.commands
                            .iter()
                            .all(|w| !matches!(w[0] & 255, 2 | 3 | 5 | 10))
                    );
                    if step == 1 || step == 2 {
                        assert!(d.commands.iter().all(|w| w[0] & 255 != 1));
                    }
                }
                (PollTag::NativeBandStrip, Payload::NativeStrip { group, format, .. }) => {
                    assert_eq!(format, rg_expr::gpu::GpuDtype::U16 as u32);
                    *strips.entry(group).or_default() += 1;
                }
                (PollTag::Fetch, Payload::Fetch { source, .. }) => fetches.push(source),
                (PollTag::Done, _) => {
                    terminal = true;
                    break;
                }
                (PollTag::Idle | PollTag::Yield, _) => {}
                other => panic!("unexpected poll {other:?}"),
            }
        }
        eprintln!("formula {step}: fetches={fetches:?} strips={strips:?} layers={layers}");
        assert!(terminal);
        assert_eq!(layers, 1);
        match step {
            0 => {
                assert_eq!(strips.len(), 2);
                assert!(fetches.contains(&1) && fetches.contains(&2));
            }
            1 | 2 => {
                assert!(strips.is_empty());
                assert!(fetches.is_empty());
            }
            _ => {
                assert_eq!(strips.len(), 1);
                assert!(!strips.contains_key(&b08_pool.unwrap()));
                assert!(!fetches.is_empty());
                assert!(fetches.iter().all(|&id| id == 3));
            }
        }
    }
}

fn native_camera() -> Submit {
    Submit::NativeCamera {
        bindings: vec![(1, 0)],
        bounds: BBOX,
        width: 256,
        height: 256,
        ir: BAND0_IR.to_vec(),
    }
}

fn hold_gpu_manifest(s: &mut Session) -> QueryId {
    let (q, _) = submit(s, native_camera());
    assert_eq!(s.peek_len(WorkBudget::UNLIMITED), 24);
    assert!(
        rg_exec::manifest_v4::decode(s.view(q))
            .unwrap()
            .gpu_layer
            .is_some()
    );
    q
}

#[test]
fn dropping_a_held_gpu_manifest_cancels_the_running_query_once() {
    let file = cog_bytes();
    for cmd in [
        Cmd::ClearNativeResidency,
        Cmd::SetNativeFixedGpuBytes(1024),
        Cmd::SetNativeResidencyCap(64 << 20),
        Cmd::SetNativeMaxTextureSize(4096),
        Cmd::SetGpuLimits {
            max_texture_size: 4096,
            max_array_layers: 64,
        },
        Cmd::SetPagedNative {
            on: true,
            page_size: 128,
        },
        // Replacing an unrelated source also invalidates the queued proposal.
        Cmd::RegisterSource {
            source: SourceId(2),
            index: Box::new(parse_cog(&file).unwrap()),
        },
    ] {
        let mut s = Session::new(SessionConfig {
            gpu_expr: true,
            ..Default::default()
        });
        register(&mut s, 1, &file);
        register(&mut s, 2, &file);
        let q = hold_gpu_manifest(&mut s);
        assert!(s.command(Cmd::SetNativeFixedGpuBytes(0)).is_empty());
        assert!(!s.view(q).is_empty());
        assert_eq!(
            s.command(cmd),
            [Event::Terminal(Terminal {
                query: q,
                kind: RunKind::Render,
                outcome: Outcome::Cancelled,
            })]
        );
        assert_eq!(s.active(), None);
        assert_eq!(s.outcome(q), Some(Outcome::Cancelled));
        assert!(s.view(q).is_empty());
        assert_eq!(s.poll(WorkBudget::UNLIMITED), PollRecord::idle());
        assert!(s.command(Cmd::ClearNativeResidency).is_empty());
        assert!(s.command(Cmd::CancelActive).is_empty());
    }
}

#[test]
fn clearing_a_staged_analytics_manifest_replans_the_same_query() {
    let mut s = Session::new(SessionConfig {
        gpu_expr: false,
        ..Default::default()
    });
    register(&mut s, 1, &cog_bytes());
    let events = s.command(Cmd::SubmitWith(
        native_camera(),
        SubmitOptions {
            native_histogram: Some((0., 9., 32)),
            ..Default::default()
        },
    ));
    let [Event::Submitted { query, .. }] = events.as_slice() else {
        panic!("{events:?}")
    };
    let q = *query;
    assert_eq!(s.peek_len(WorkBudget::UNLIMITED), 24);
    let seq = rg_exec::manifest_v4::decode(s.view(q)).unwrap().seq;
    assert!(s.command(Cmd::ClearNativeResidency).is_empty());
    assert!(s.view(q).is_empty());
    let rec = s.poll(WorkBudget::UNLIMITED);
    assert_eq!((rec.query, rec.tag), (q.0, PollTag::NativeView));
    assert!(rg_exec::manifest_v4::decode(s.view(q)).unwrap().seq > seq);
    assert_eq!(s.active(), Some(q));
    assert_eq!(s.outcome(q), None);
}

#[test]
fn clearing_residency_preserves_a_queued_source_failure() {
    let mut s = Session::new(SessionConfig {
        gpu_expr: true,
        ..Default::default()
    });
    let file = cog_bytes();
    register(&mut s, 1, &file);
    let q = hold_gpu_manifest(&mut s);
    register(&mut s, 1, &file);
    assert!(s.command(Cmd::ClearNativeResidency).is_empty());
    assert_eq!(s.active(), Some(q));
    let rec = s.poll(WorkBudget::UNLIMITED);
    assert_eq!((rec.query, rec.tag), (q.0, PollTag::Failed));
    assert!(matches!(s.outcome(q), Some(Outcome::Failed { .. })));
    assert_eq!(s.active(), None);
    assert_eq!(s.poll(WorkBudget::UNLIMITED), PollRecord::idle());
}

#[test]
fn superseding_a_held_gpu_manifest_reissues_its_allocations() {
    let mut s = Session::new(SessionConfig {
        gpu_expr: true,
        ..Default::default()
    });
    let file = cog_bytes();
    register(&mut s, 1, &file);
    let (first, _) = submit(&mut s, native_camera());
    // The WASM host asked for the record's length, but has not consumed it.
    assert_eq!(s.peek_len(WorkBudget(u64::MAX)), 24);
    let rejected = rg_exec::manifest_v4::decode(s.view(first)).unwrap();
    let (second, _) = submit(&mut s, native_camera());
    let r = s.poll(WorkBudget(u64::MAX));
    assert_eq!((r.query, r.tag), (second.0, PollTag::GpuLayer));
    let retried = rg_exec::manifest_v4::decode(s.view(second)).unwrap();
    assert!(retried.seq > rejected.seq);
    assert_eq!(retried.commands, rejected.commands);
    assert!(
        retried
            .commands
            .iter()
            .any(|w| w[0] & 255 == rg_exec::manifest_v4::OP_POOL)
    );
    assert!(s.eval_lane(first, &[2]).is_none());
}

#[test]
fn rejected_held_native_view_preserves_delivered_mailboxes() {
    let mut s = Session::new(SessionConfig {
        gpu_expr: true,
        ..Default::default()
    });
    let file = cog_bytes();
    register(&mut s, 1, &file);
    let (first, _) = submit(&mut s, native_camera());
    let record = s.poll(WorkBudget::UNLIMITED);
    assert_eq!((record.query, record.tag), (first.0, PollTag::GpuLayer));
    let installed = s.view(first).to_vec();
    let lane = s.eval_lane(first, &[7]).unwrap();
    let stats = s.command(Cmd::PagePoolStats);

    s.command(Cmd::SetGpuExpr(false));
    let (next, _) = submit(&mut s, native_camera());
    assert_eq!(s.peek_len(WorkBudget::UNLIMITED), 24);
    let proposed = rg_exec::manifest_v4::decode(s.view(next)).unwrap();
    assert_eq!(
        proposed.commands[0],
        [256 | rg_exec::manifest_v4::OP_FREE_POOL, 0, 0, 0, 0]
    );
    assert_eq!(
        s.command(Cmd::ManifestFailed {
            seq: proposed.seq - 1
        }),
        [Event::Reply(Reply::ManifestAck(false))]
    );
    assert_eq!(s.peek_len(WorkBudget(0)), 24);
    assert_eq!(s.view(first), installed);
    assert_eq!(s.command(Cmd::PagePoolStats), stats);
    assert_eq!(s.eval_lane(first, &[7]), Some(lane.clone()));

    assert_eq!(
        s.command(Cmd::ManifestFailed { seq: proposed.seq }),
        [
            Event::Reply(Reply::ManifestAck(true)),
            Event::Terminal(Terminal {
                query: next,
                kind: RunKind::Render,
                outcome: Outcome::Cancelled,
            }),
        ]
    );
    assert_eq!(s.active(), None);
    assert_eq!(s.outcome(next), Some(Outcome::Cancelled));
    assert!(s.view(next).is_empty());
    assert_eq!(s.view(first), installed);
    assert_eq!(s.command(Cmd::PagePoolStats), stats);
    assert_eq!(s.eval_lane(first, &[7]), Some(lane));
    assert_eq!(s.poll(WorkBudget::UNLIMITED), PollRecord::idle());
}

#[test]
fn decode_protocol_round_trips_records_and_strictly_frames_commands() {
    use rg_core::BlockKey;
    use rg_exec::{BlockEnd, ResponseMeta};
    let key = BlockKey {
        source: SourceId(0x1234),
        ifd: 513,
        block_idx: 9999,
    };
    let id = FetchId((1 << 48) + 23);
    let meta = ResponseMeta {
        status: 206,
        content_range_start: Some(0),
        content_range_end_inclusive: Some(u64::MAX),
        content_length: None,
        complete_length: None,
        validator: Some("é-tag".into()),
    };
    let commands = [
        (
            51,
            Cmd::SetDecodePool {
                workers: 4,
                per_worker_bytes: 1234567,
                slab_bytes: 65536,
                slabs: 1,
                window_rows: 17,
            },
        ),
        (52, Cmd::DecoderLost { worker: 2 }),
        (53, Cmd::RemoteResponse { fetch: id, meta }),
        (
            54,
            Cmd::RemoteProgress {
                fetch: id,
                cursor: 1 << 52,
            },
        ),
        (
            55,
            Cmd::RemoteBlock {
                worker: 2,
                epoch: 3,
                key,
                generation: 9,
                end: BlockEnd::Stopped { rows: 55 },
            },
        ),
        (
            55,
            Cmd::RemoteBlock {
                worker: 2,
                epoch: 3,
                key,
                generation: 9,
                end: BlockEnd::Settled { rows: 0 },
            },
        ),
        (
            55,
            Cmd::RemoteBlock {
                worker: 2,
                epoch: 3,
                key,
                generation: 9,
                end: BlockEnd::Failed,
            },
        ),
        (
            55,
            Cmd::RemoteBlock {
                worker: 2,
                epoch: 3,
                key,
                generation: 9,
                end: BlockEnd::NeedsLocal,
            },
        ),
        (
            56,
            Cmd::RemoteCancelled {
                worker: 2,
                epoch: 3,
                fetch: id,
                freed: 1 << 40,
            },
        ),
        (57, Cmd::ExternalFailed { key, generation: 9 }),
    ];
    for (tag, cmd) in commands {
        let bytes = encode_cmd(&cmd);
        assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), tag);
        let decoded = decode_cmd(&bytes).unwrap();
        assert_eq!(format!("{decoded:?}"), format!("{cmd:?}"));
        for n in 0..bytes.len() {
            assert!(decode_cmd(&bytes[..n]).is_err());
        }
        assert!(decode_cmd(&[bytes.as_slice(), &[0]].concat()).is_err());
    }
    let bad_worker = [52u32.to_le_bytes(), 256u32.to_le_bytes()].concat();
    assert!(decode_cmd(&bad_worker).is_err());

    for (tag, payload) in [
        (
            PollTag::DecodeFetch,
            Payload::DecodeFetch {
                worker: 1,
                epoch: 6,
                id: id.0,
                len: 93,
            },
        ),
        (
            PollTag::ExtendDecode,
            Payload::ExtendDecode {
                worker: 2,
                epoch: 3,
                key,
                generation: 9,
                stop_row: 777,
            },
        ),
        (
            PollTag::ExternalDecode,
            Payload::ExternalDecode {
                epoch: 3,
                key,
                generation: 9,
                len: 1 << 40,
            },
        ),
    ] {
        let record = PollRecord {
            tag,
            query: 19,
            payload,
        };
        let bytes = record.encode();
        assert_eq!(PollRecord::decode(&bytes).unwrap(), (record, bytes.len()));
    }
}

fn single_worker_pool() -> Cmd {
    Cmd::SetDecodePool {
        workers: 1,
        per_worker_bytes: 2 << 20,
        slab_bytes: 65536,
        slabs: 1,
        window_rows: 2,
    }
}

#[test]
fn cancelling_a_held_descriptor_frees_the_pool_before_the_next_poll() {
    let file = cog_bytes();
    let mut s = session();
    register(&mut s, 1, &file);
    assert!(s.command(single_worker_pool()).is_empty());
    let (q, _) = submit(&mut s, viewport(&[1]));
    // A registered source can dispatch its first block immediately.
    let size = s.peek_len(WorkBudget::UNLIMITED);
    assert!(s.take_decode_attachment().is_none());
    s.command(Cmd::Cancel(q));
    // Reconfiguration rejects any outstanding lease.
    assert!(s.command(single_worker_pool()).is_empty());
    assert_eq!(s.poll(WorkBudget(0)).tag, PollTag::Idle);
    assert!(s.take_decode_attachment().is_none());

    submit(&mut s, viewport(&[1]));
    let record = s.poll(WorkBudget::UNLIMITED);
    assert_eq!(record.tag, PollTag::DecodeFetch);
    assert_eq!(record.encode().len(), size);
    assert!(s.take_decode_attachment().is_some());
}

#[test]
fn session_decode_attachment_survives_peeks_and_worker_loss_replays_to_done() {
    let file = cog_bytes();
    let mut s = session();
    register(&mut s, 1, &file);
    let configure = single_worker_pool();
    assert!(
        s.command(decode_cmd(&encode_cmd(&configure)).unwrap())
            .is_empty()
    );
    let (q, events) = submit(&mut s, viewport(&[1]));
    let mut ledger = Ledger::default();
    ledger.events(&events);
    let mut host = Host::new(file);
    let mut rng = Rng(12345);
    let mut dispatched = false;
    for _ in 0..10_000 {
        let len = s.peek_len(WorkBudget::UNLIMITED);
        assert_eq!(s.peek_len(WorkBudget(0)), len);
        assert!(s.take_decode_attachment().is_none());
        let rec = host.step(&mut s, &mut ledger, &mut rng, u64::MAX);
        if let Payload::DecodeFetch { worker, len, .. } = rec.payload {
            assert!(!dispatched);
            let Some(DecodeAttachment::Descriptor { bytes, tables }) = s.take_decode_attachment()
            else {
                panic!("missing descriptor")
            };
            assert_eq!(&bytes[..4], b"RGFD");
            assert_eq!(bytes.len() as u64, len);
            assert!(tables.is_empty());
            assert!(s.take_decode_attachment().is_none());
            assert!(s.command(Cmd::DecoderLost { worker }).is_empty());
            dispatched = true;
        }
        if rec.tag == PollTag::Done {
            break;
        }
    }
    assert!(dispatched);
    assert_eq!(s.outcome(q), Some(Outcome::Done));
}

#[test]
fn cancelled_held_external_decode_discards_its_spliced_attachment() {
    let file = cog_bytes();
    for cancelled in [false, true] {
        let mut index = parse_cog(&file).unwrap();
        let ifd = &mut std::sync::Arc::make_mut(&mut index.ifds)[0];
        ifd.compression = rg_format::TiffCompression::Jpeg;
        ifd.predictor = rg_format::TiffPredictor::None;
        ifd.sample_type = rg_core::SampleType::Uint8;
        let mut s = session();
        s.set_external_jpeg(true);
        s.command(Cmd::RegisterSource {
            source: SourceId(1),
            index: Box::new(index),
        });
        submit(
            &mut s,
            Submit::SingleBand {
                source: 1,
                ifd: 0,
                band: 0,
                window: [0, 0, 16, 16],
                vmin: 0.,
                vmax: 255.,
                ramp: 0,
            },
        );
        // The fake JPEG need only reach the compressed-data mailbox. Cancel it
        // before either the external decoder or its fallback consumes the bytes.
        let mut dispatched = false;
        for _ in 0..100 {
            s.peek_len(WorkBudget::UNLIMITED);
            if dispatched {
                if cancelled {
                    s.command(Cmd::CancelActive);
                    assert_ne!(s.poll(WorkBudget::UNLIMITED).tag, PollTag::ExternalDecode);
                    assert!(s.take_decode_attachment().is_none());
                } else {
                    assert_eq!(s.poll(WorkBudget::UNLIMITED).tag, PollTag::ExternalDecode);
                    assert!(matches!(
                        s.take_decode_attachment(),
                        Some(DecodeAttachment::Jpeg { .. })
                    ));
                }
                break;
            }
            let r = s.poll(WorkBudget::UNLIMITED);
            if let Payload::Fetch {
                id, offset, len, ..
            } = r.payload
            {
                let fetch = FetchId(id);
                assert!(
                    s.command(Cmd::ResponseHeaders {
                        fetch,
                        meta: rg_exec::ResponseMeta::partial(
                            offset..offset + len,
                            file.len() as u64
                        )
                    })
                    .is_empty()
                );
                assert!(
                    s.command(Cmd::IngestBytes {
                        fetch,
                        bytes: file[offset as usize..(offset + len) as usize].to_vec()
                    })
                    .is_empty()
                );
                assert!(s.command(Cmd::FetchEnd { fetch, ok: true }).is_empty());
                dispatched = true;
            }
        }
        assert!(dispatched);
    }
}

#[test]
fn prefetch_wire_carries_motion_policy_and_expiry() {
    use crate::kinematics::{Motion, Sample};
    let mut session = session();
    let send = |session: &mut Session, cmd: Cmd| {
        let back = decode_cmd(&encode_cmd(&cmd)).unwrap();
        assert_eq!(format!("{back:?}"), format!("{cmd:?}"));
        session.command(back)
    };
    send(
        &mut session,
        Cmd::SetPrefetch(rg_exec::PrefetchPolicy {
            enabled: true,
            throttled_ceiling: true,
            source_opt_out: [SourceId(7)].into_iter().collect(),
            min_hit_rate: 0.45,
        }),
    );
    for (i, motion) in [
        Motion::Unknown,
        Motion::Drag,
        Motion::WheelNotch,
        Motion::WheelContinuous,
        Motion::Program {
            target: [30., 0., 130., 100.],
            eta_ms: 250.,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let x = i as f64 * 4.;
        send(
            &mut session,
            Cmd::CameraSample(Sample {
                t_ms: i as f64 * 16.,
                bounds: [x, 0., 100. + x, 100.],
                width: 100,
                height: 100,
                motion,
            }),
        );
    }
    for (time, idle) in [(64., 0.), (564., 1.)] {
        send(&mut session, Cmd::ForecastTick(time));
        let stats = send(&mut session, Cmd::PrefetchStats);
        let [Event::Reply(Reply::PrefetchStats(words))] = stats.as_slice() else {
            panic!("expected prefetch counters")
        };
        assert_eq!(words[16], idle);
        assert_eq!(words[1], 0.0, "no source has been opened");
    }
}

#[test]
fn invalid_rgb_scene_programs_preserve_active_query() {
    let mut s = session();
    let (live, _) = submit(&mut s, viewport(&[1]));
    let mut unbound = BAND0_IR.to_vec();
    unbound[3] = 1;
    for last in [None, Some(vec![0xff]), Some(unbound)] {
        let mut scene_values = vec![BAND0_IR.to_vec(); 5];
        scene_values.extend(last);
        let events = s.command(Cmd::SubmitWith(
            Submit::NativeMosaicRgb {
                bindings: vec![(1, 0), (2, 0)],
                counts: Some(vec![1, 1]),
                n_scenes: 2,
                envelopes: None,
                bounds: BBOX,
                width: 64,
                height: 64,
                ir: std::array::from_fn(|_| BAND0_IR.to_vec()),
                vmin: 0.0,
                vmax: 255.0,
                gamma: 1.0,
            },
            SubmitOptions {
                scene_values,
                ..Default::default()
            },
        ));
        assert!(matches!(events.as_slice(), [Event::Rejected { .. }]));
        assert_eq!(s.active(), Some(live));
        assert_eq!(s.outcome(live), None);
    }
}

#[test]
fn scalar_mosaic_takes_one_valid_program_per_scene() {
    let mut s = session();
    let (live, _) = submit(&mut s, viewport(&[1]));
    let mut unbound = BAND0_IR.to_vec();
    unbound[3] = 1;
    let mosaic = |scene_values, scene_keys| {
        Cmd::SubmitWith(
            Submit::NativeMosaic {
                bindings: vec![(1, 0), (2, 0)],
                counts: Some(vec![1, 1]),
                n_scenes: 2,
                envelopes: None,
                bounds: BBOX,
                width: 64,
                height: 64,
                ir: BAND0_IR.to_vec(),
            },
            SubmitOptions {
                scene_values,
                scene_keys,
                ..Default::default()
            },
        )
    };
    let valid = || vec![BAND0_IR.to_vec(); 2];
    for (values, keys) in [
        (vec![BAND0_IR.to_vec()], vec![]),
        (vec![BAND0_IR.to_vec(), vec![0xff]], vec![]),
        (vec![BAND0_IR.to_vec(), unbound], vec![]),
        (valid(), valid()),
    ] {
        let events = s.command(mosaic(values, keys));
        assert!(matches!(events.as_slice(), [Event::Rejected { .. }]));
        assert_eq!(s.active(), Some(live));
    }
    let events = s.command(mosaic(valid(), vec![]));
    assert!(!events.iter().any(|e| matches!(e, Event::Rejected { .. })));
    assert_ne!(s.active(), Some(live));
}

#[test]
fn registry_object_tracks_parent_and_separates_revisions() {
    let mut reg = crate::Registry::default();
    let s1 = reg.source("https://example.com/store.zarr", "\"v1\"");
    let s2 = reg.source("https://example.com/store.zarr", "\"v2\"");
    assert_ne!(s1, s2);
    assert_eq!(reg.parent(s1), None);
    assert_eq!(reg.parent(s2), None);

    let c1 = reg.object(s1, "c/0/0").expect("child 1");
    let c2 = reg.object(s2, "c/0/0").expect("child 2");
    assert_ne!(c1, c2);
    assert_eq!(reg.parent(c1), Some(s1));
    assert_eq!(reg.parent(c2), Some(s2));
    assert_eq!(reg.url(c1), Some("https://example.com/store.zarr/c/0/0"));
    assert_eq!(reg.url(c2), Some("https://example.com/store.zarr/c/0/0"));

    // Child objects live in their own keyspace and never collide with explicit public revisions.
    let explicit_empty = reg.source("https://example.com/store.zarr/c/0/0", "");
    let explicit_tagged = reg.source(
        "https://example.com/store.zarr/c/0/0",
        &format!("object:{}", s1.0),
    );
    assert_ne!(explicit_empty, c1);
    assert_ne!(explicit_tagged, c1);
    assert_eq!(reg.parent(explicit_empty), None);
    assert_eq!(reg.parent(explicit_tagged), None);
    assert_eq!(reg.object(s1, "c/0/0"), Some(c1));
}

#[test]
fn rejected_command_retains_terminal_for_next_accepted_command() {
    let file = cog_bytes();
    let mut s = session();
    let src_a = match s
        .command(Cmd::ResolveSource {
            url: "https://example.com/a.tif".into(),
            revision: "".into(),
        })
        .into_iter()
        .next()
    {
        Some(Event::Reply(crate::Reply::Source(id))) => id,
        other => panic!("expected Source reply, got {other:?}"),
    };
    let src_b = match s
        .command(Cmd::ResolveSource {
            url: "https://example.com/b.tif".into(),
            revision: "".into(),
        })
        .into_iter()
        .next()
    {
        Some(Event::Reply(crate::Reply::Source(id))) => id,
        other => panic!("expected Source reply, got {other:?}"),
    };
    register(&mut s, src_a.0, &file);
    register(&mut s, src_b.0, &file);
    s.command(Cmd::SetPagedNative {
        on: true,
        page_size: 256,
    });
    s.command(Cmd::SetPrefetch(rg_exec::PrefetchPolicy {
        enabled: true,
        ..Default::default()
    }));
    s.command(Cmd::SetTransport {
        source: src_a,
        origin: 1,
        connections: 0,
    });

    // Start a query on src_a and fetch its tile, pinning validator "v1".
    let (q1, _) = submit(
        &mut s,
        Submit::SingleBand {
            source: src_a.0,
            ifd: 0,
            band: 0,
            window: [0, 0, 128, 128],
            vmin: 0.0,
            vmax: 4000.0,
            ramp: 0,
        },
    );
    let (fetch_a, offset_a, len_a) = match s.poll(WorkBudget::UNLIMITED).payload {
        Payload::Fetch {
            id, offset, len, ..
        } => (id, offset, len),
        other => panic!("expected Fetch for src_a, got {other:?}"),
    };
    let evs = s.command(Cmd::ResponseHeaders {
        fetch: FetchId(fetch_a),
        meta: rg_exec::ResponseMeta {
            status: 206,
            content_range_start: Some(offset_a),
            content_range_end_inclusive: Some(offset_a + len_a - 1),
            content_length: Some(len_a),
            complete_length: Some(file.len() as u64),
            validator: Some("\"v1\"".into()),
        },
    });
    assert!(evs.is_empty());
    s.ingest_bytes(
        FetchId(fetch_a),
        &file[offset_a as usize..offset_a as usize + 1],
    )
    .unwrap();

    // Supersede q1 with a native camera view on src_b so fetch_a becomes a background tail,
    // and peek (without delivering) so src_b queues an undelivered manifest.
    let (q2, _) = submit(
        &mut s,
        Submit::NativeCamera {
            bindings: vec![(src_b.0, 0)],
            bounds: BBOX,
            width: 256,
            height: 256,
            ir: BAND0_IR.to_vec(),
        },
    );
    assert_ne!(q1, q2);
    let _ = s.peek_len(WorkBudget::UNLIMITED);

    // Deliver a 412 on fetch_a (for src_a, NOT src_b).
    // `invalidate_source_state(src_a)` calls `residency.invalidate(src_a)` which drops
    // the queued manifest for q2 and cancels q2, while `ResponseHeaders` itself returns
    // `Event::Rejected`.
    let rejected = s.command(Cmd::ResponseHeaders {
        fetch: FetchId(fetch_a),
        meta: rg_exec::ResponseMeta {
            status: 412,
            content_range_start: None,
            content_range_end_inclusive: None,
            content_length: Some(0),
            complete_length: None,
            validator: None,
        },
    });
    assert!(matches!(rejected.as_slice(), [Event::Rejected { .. }]));
    assert!(crate::wire::encode_events(&rejected).is_err());

    // Releasing fragments between the rejected command and the next accepted command
    // must not consume retained terminal events.
    s.release_frag(FragToken(0));
    assert!(s.command(Cmd::ReleaseFrag(FragToken(0))).is_empty());

    // The next accepted command must deliver the retained `Terminal::Cancelled` for q2.
    let next = s.command(Cmd::SetClockMs(1.0));
    assert!(matches!(
        next.as_slice(),
        [Event::Terminal(Terminal {
            query,
            outcome: Outcome::Cancelled,
            ..
        })] if *query == q2
    ));
    assert!(crate::wire::encode_events(&next).is_ok());

    // A subsequent command must not duplicate the terminal event.
    assert!(s.command(Cmd::SetClockMs(2.0)).is_empty());
}

fn probe_headers(s: &mut Session, sources: &[u32], file: &[u8]) -> usize {
    let (q, _) = submit(
        s,
        Submit::Probe {
            sources: sources.to_vec(),
        },
    );
    let mut requests = 0;
    for _ in 0..10 * sources.len() {
        let record = s.poll(WorkBudget::UNLIMITED);
        match record.payload {
            Payload::Fetch {
                id,
                source: requested,
                offset,
                len,
                ..
            } => {
                assert!(sources.contains(&requested));
                let fetch = FetchId(id);
                let end = (offset + len).min(file.len() as u64);
                s.command(Cmd::ResponseHeaders {
                    fetch,
                    meta: rg_exec::ResponseMeta::partial(offset..end, file.len() as u64),
                });
                s.ingest_bytes(fetch, &file[offset as usize..end as usize])
                    .unwrap();
                s.command(Cmd::FetchEnd { fetch, ok: true });
                requests += 1;
            }
            _ if s.outcome(q) == Some(Outcome::Done) => return requests,
            _ => assert_eq!(record.tag, PollTag::Yield),
        }
    }
    panic!("probe did not finish");
}

#[test]
fn completed_probe_at_capacity_preserves_all_bounds_beside_rendered_view() {
    let mut s = session();
    let mut host = Host::new(cog_bytes());
    let mut led = Ledger::default();
    let (view, events) = submit(&mut s, viewport(&[1]));
    led.events(&events);
    host.run_to_terminal(&mut s, &mut led, &mut Rng(3), 10_000);
    assert_eq!(s.outcome(view), Some(Outcome::Done));

    let cap = SessionConfig::default().source_cache_entries;
    assert_eq!(cap, 256);
    let sources: Vec<_> = (2..2 + cap as u32).collect();
    assert_eq!(probe_headers(&mut s, &sources, &host.file), cap);
    let missing: Vec<_> = sources
        .iter()
        .copied()
        .filter(|&id| s.source_bounds_3857(SourceId(id)).is_none())
        .collect();
    assert!(
        missing.is_empty(),
        "missing bounds after Done for {missing:?}"
    );
    assert!(s.source_bounds_3857(SourceId(1)).is_some());
    assert_eq!(probe_headers(&mut s, &[1], &host.file), 0);
    assert_eq!(s.source_cache_usage().0, cap);
}

#[test]
fn long_pan_500_sources_plateaus_and_revisits_from_cached_bytes() {
    let file = include_bytes!("../../../js/demo/fixtures/seam_3857.tif");
    let run = |config: SessionConfig| {
        let mut s = Session::new(config);
        let resolve = |s: &mut Session, n| match s
            .command(Cmd::ResolveSource {
                url: format!("https://example.org/{n}.tif"),
                revision: String::new(),
            })
            .pop()
        {
            Some(Event::Reply(Reply::Source(id))) => id,
            other => panic!("{other:?}"),
        };
        let probe = |s: &mut Session, source: SourceId| probe_headers(s, &[source.0], file);
        let mut samples = Vec::new();
        for n in 1..=500 {
            let id = resolve(&mut s, n);
            assert_eq!(probe(&mut s, id), 1);
            if n % 100 == 0 {
                samples.push(s.source_cache_usage());
            }
        }
        let first = resolve(&mut s, 1);
        assert_eq!(first, SourceId(1));
        let evicted = config.source_cache_entries < 500;
        assert_eq!(s.source_bounds_3857(first).is_none(), evicted);
        assert_eq!(probe(&mut s, first), usize::from(evicted));
        assert_eq!(
            s.source_bounds_3857(first),
            s.source_bounds_3857(SourceId(500))
        );
        assert_eq!(probe(&mut s, first), 0);
        samples
    };
    let before = run(SessionConfig {
        source_cache_entries: usize::MAX,
        source_cache_bytes: usize::MAX,
        ..Default::default()
    });
    let after = run(SessionConfig::default());
    eprintln!("COG (entries, bytes) every 100 sources: unlimited {before:?}, bounded {after:?}");
    assert_eq!(before[4].0, 500);
    assert_eq!(after[4].0, SessionConfig::default().source_cache_entries);
    assert_eq!(after[2..], [after[4]; 3]);
    assert!(after[4].1 > 0 && after[4].1 < before[4].1);
}

#[test]
fn pack_reports_only_retained_entries_with_and_without_probe_pins() {
    use rg_format::pack::{PackEntry, encode_pack};
    let file = include_bytes!("../../../js/demo/fixtures/seam_3857.tif");
    let entries: Vec<_> = (0..32)
        .map(|i| {
            PackEntry::tiff(
                format!("https://example.org/pack-{i:02}.tif"),
                file.len() as u64,
                vec![(0, file.to_vec())],
            )
        })
        .collect();
    let bytes = encode_pack(&entries, 8, false).unwrap();
    for pinned in [false, true] {
        let mut s = Session::new(SessionConfig {
            source_cache_entries: 1,
            ..Default::default()
        });
        if pinned {
            assert_eq!(probe_headers(&mut s, &[100], file), 1);
        }
        let events = s.command(Cmd::InstallHeaderPack {
            bytes: bytes.clone(),
            trust: rg_exec::PackTrust::Unverified,
        });
        let [Event::PackInstalled { entries }] = events.as_slice() else {
            panic!("{events:?}")
        };
        assert_eq!(entries.len(), 32);
        assert!(
            entries[..31]
                .iter()
                .all(|s| *s == rg_exec::InstallStatus::Rejected)
        );
        assert_eq!(
            entries[31],
            if pinned {
                rg_exec::InstallStatus::Rejected
            } else {
                rg_exec::InstallStatus::Installed
            }
        );
        assert_eq!(s.source_cache_usage().0, 1);
        assert_eq!(s.source_bounds_3857(SourceId(100)).is_some(), pinned);
    }
}

#[cfg(feature = "zonal-stats")]
fn zonal_submission() -> Submit {
    use rg_exec::analysis::*;
    Submit::Analysis {
        bindings: vec![(1, 0)],
        ir: BAND0_IR.to_vec(),
        grid: AnalysisGrid::Source { ifd: 0 },
        operation: AnalysisOp::Zonal(ZonalSpec {
            geometry: ZoneGeometry::Polygon(vec![vec![
                [-1., -1.],
                [1., -1.],
                [1., 1.],
                [-1., 1.],
                [-1., -1.],
            ]]),
            crs: GeometryCrs::Wgs84,
            weighting: Weighting::Coverage,
            quantiles: vec![0., 0.5, 1.],
        }),
    }
}

#[cfg(feature = "zonal-stats")]
#[test]
fn zonal_wire_and_single_terminal() {
    let mut bytes = encode_cmd(&Cmd::SubmitWith(
        zonal_submission(),
        SubmitOptions::default(),
    ));
    for n in 0..bytes.len() {
        assert!(decode_cmd(&bytes[..n]).is_err());
    }
    let cmd = decode_cmd(&bytes).unwrap();
    assert_eq!(encode_cmd(&cmd), bytes);
    bytes.push(0);
    assert!(decode_cmd(&bytes).is_err());

    let file = cog_bytes();
    let mut s = session();
    register(&mut s, 1, &file);
    let mut host = Host::new(file);
    let mut led = Ledger::default();
    let mut rng = Rng(82);
    led.events(&s.command(cmd));
    for _ in 0..10_000 {
        let rec = host.step(&mut s, &mut led, &mut rng, u64::MAX);
        if rec.tag == PollTag::AnalysisDone {
            assert_eq!(rec.tag.code(), 24);
            assert_eq!(rec.encoded_len(), 16 + 72 + 80 + 24);
            assert_eq!(PollRecord::decode(&rec.encode()).unwrap().0, rec);
            assert_eq!(s.poll(WorkBudget::UNLIMITED).tag, PollTag::Idle);
            led.assert_exactly_once();
            return;
        }
        assert!(
            matches!(rec.tag, PollTag::Fetch | PollTag::Yield | PollTag::Idle),
            "{rec:?}"
        );
    }
    panic!("missing analysis terminal");
}

#[cfg(feature = "zonal-stats")]
#[test]
fn oversized_zones_leave_active_query_running() {
    use rg_exec::analysis::*;
    let mut s = session();
    let (q, _) = submit(&mut s, viewport(&[1]));
    for (rings, vertices) in [(1, 65_536), (4_096, 4)] {
        let mut sub = zonal_submission();
        let Submit::Analysis { operation, .. } = &mut sub else {
            unreachable!()
        };
        #[allow(irrefutable_let_patterns)]
        let AnalysisOp::Zonal(spec) = &mut *operation else {
            panic!("expected zonal analysis")
        };
        spec.geometry = ZoneGeometry::Polygon(vec![vec![[0., 0.]; vertices]; rings]);
        assert!(operation.validate().is_ok());
        #[allow(irrefutable_let_patterns)]
        let AnalysisOp::Zonal(spec) = operation else {
            panic!("expected zonal analysis")
        };
        let ZoneGeometry::Polygon(poly) = &mut spec.geometry else {
            unreachable!()
        };
        if rings == 1 {
            poly[0].push([0., 0.]);
        } else {
            poly.push(poly[0].clone());
        }
        assert!(matches!(
            s.command(Cmd::Submit(sub)).as_slice(),
            [Event::Rejected { .. }]
        ));
        assert_eq!(s.active(), Some(q));
    }
}

#[cfg(feature = "zonal-stats")]
#[test]
fn analysis_terminal_quantile_limit() {
    for count in [65_536, 65_537] {
        let rec = PollRecord {
            tag: PollTag::AnalysisDone,
            query: 1,
            payload: Payload::AnalysisDone {
                counters: [0; 8],
                kind: 0,
                data: vec![0; 80 + 8 * count],
            },
        };
        assert_eq!(PollRecord::decode(&rec.encode()).is_ok(), count == 65_536);
    }
}

#[cfg(feature = "zonal-stats")]
#[test]
fn analyses_preserve_displayed_sketch_and_bound_their_own_history() {
    let file = cog_bytes();
    let mut s = Session::new(SessionConfig {
        gpu_expr: false,
        ..Default::default()
    });
    register(&mut s, 1, &file);
    let mut host = Host::new(file);
    let mut led = Ledger::default();
    let mut rng = Rng(82);
    let mut complete = |s: &mut Session, cmd, expected| {
        led.events(&s.command(cmd));
        let q = s.active().unwrap();
        for _ in 0..10_000 {
            let rec = host.step(s, &mut led, &mut rng, u64::MAX);
            if rec.tag == expected {
                assert_eq!(rec.query, q.0);
                return q;
            }
        }
        panic!("missing {expected:?}");
    };
    let render = complete(
        &mut s,
        Cmd::SubmitWith(
            native_camera(),
            SubmitOptions {
                native_histogram: Some((0., 4000., 32)),
                ..Default::default()
            },
        ),
        PollTag::Done,
    );
    let sketch = s.sketch_summary(render).unwrap();
    let analyses: Vec<_> = (0..33)
        .map(|_| {
            complete(
                &mut s,
                Cmd::Submit(zonal_submission()),
                PollTag::AnalysisDone,
            )
        })
        .collect();
    assert_eq!(s.sketch_summary(render).unwrap(), sketch);
    assert!(s.run(analyses[0]).is_none());
    assert_eq!(s.outcome(analyses[1]), Some(Outcome::Done));
    led.assert_exactly_once();
}

#[cfg(feature = "contours")]
#[test]
fn vector_wire_round_trip_and_terminal_padding() {
    use rg_exec::analysis::*;
    for operation in [
        VectorOp::Contours(vec![0.5]),
        VectorOp::Isobands(vec![0., 1.]),
        VectorOp::Polygonize,
    ] {
        let grid = VectorGrid {
            bounds: [0., 0., 32., 32.],
            width: 32,
            height: 32,
            resample: rg_kernel::ResampleMode::Nearest,
        };
        let cmd = Cmd::Submit(Submit::Analysis {
            bindings: vec![(1, 0)],
            ir: BAND0_IR.to_vec(),
            grid: AnalysisGrid::WebMercator(grid),
            operation: AnalysisOp::Vector(VectorSpec {
                operation,
                output: VectorOutput::Mvt {
                    layer: "test".into(),
                    tile_bbox: [1., 1., 31., 31.],
                    extent: 512,
                    buffer: 8,
                },
            }),
        });
        let bytes = encode_cmd(&cmd);
        for n in 0..bytes.len() {
            assert!(decode_cmd(&bytes[..n]).is_err());
        }
        assert_eq!(encode_cmd(&decode_cmd(&bytes).unwrap()), bytes);
    }
    for n in 1..=8 {
        let rec = PollRecord {
            tag: PollTag::AnalysisDone,
            query: 1,
            payload: Payload::AnalysisDone {
                counters: [0; 8],
                kind: 2,
                data: vec![1; n],
            },
        };
        let mut bytes = rec.encode();
        assert_eq!(PollRecord::decode(&bytes).unwrap().0, rec);
        if n < 8 {
            *bytes.last_mut().unwrap() = 7;
            assert!(PollRecord::decode(&bytes).is_err());
        }
    }
}
