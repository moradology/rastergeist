//! Residency ledger (work item 3.9): the engine plans every native submit against
//! its own ledger (the host never reports `have`) and a host that only executes
//! Manifest v3 `evict`/`alloc`/`commit` commands stays in lockstep with it,
//! across pans, zooms, aborted queries, mosaics and a binding GPU budget.
use super::*;
use cogzilla_tiff::parse_cog;
use rg_core::TileCoord;
use rg_exec::Config;
use rg_expr::{Expr, Program};
use rg_mosaic::MosaicScene;
use rg_plan::{Camera3857, InputBinding};
use std::collections::BTreeSet;

const GRADIENT: &[u8] = include_bytes!("../../../js/demo/fixtures/seam_3857.tif");

fn view(x: f64, y: f64, size: u32, res: f64) -> Camera3857 {
    let half = f64::from(size) * res / 2.;
    Camera3857 {
        bounds: [x - half, y - half, x + half, y + half],
        width: size,
        height: size,
    }
}

type Group = Vec<InputBinding>;
type Step<'a> = (&'a [MosaicScene], (f64, f64, u32, f64), Option<usize>);

/// A command-only host: it holds exactly what Rust's `alloc` commands created.
#[derive(Default)]
struct Host {
    /// Tiles Rust committed (a COMMIT command names a resident tile).
    complete: BTreeMap<Group, BTreeSet<TileCoord>>,
    /// Current manifest: tile id -> (group, coord).
    view: BTreeMap<u32, (Group, TileCoord)>,
    /// Manifest v3 executor state: last sequence number and the tiles it allocated.
    seq: u32,
    resident: BTreeSet<(Group, TileCoord)>,
    evicted: usize,
    /// `(group id, key)` as named by commands, to resolve `group` words.
    groups: BTreeMap<u32, Group>,
}

impl Host {
    /// Execute a v3 manifest as `gl_native.js` does and return its geometry.
    fn execute_v3<'a>(
        &mut self,
        blob: &'a [u8],
        scenes: Option<&[Group]>,
        single: &Group,
    ) -> &'a [u8] {
        use rg_exec::manifest_v3::*;
        let d = decode(blob).expect("v3 manifest");
        assert!(d.seq > self.seq, "sequence must be strictly increasing");
        self.seq = d.seq;
        self.install(d.geometry, scenes, single);
        let key = |groups: &BTreeMap<u32, Group>, g: u32, ifd: u32, tx, ty| {
            (
                groups[&g].clone(),
                TileCoord {
                    ifd: ifd as u16,
                    tx,
                    ty,
                },
            )
        };
        let mut rank = 0;
        for [op, a, b, c, e] in d.commands {
            let at = match op {
                OP_COMMIT => 0,
                OP_EVICT => 1,
                _ => 2,
            };
            assert!(at >= rank, "commands must be COMMIT* EVICT* (SKIP|ALLOC)*");
            rank = at;
            match op {
                OP_COMMIT => {
                    let (g, coord) = key(&self.groups, a, b, c, e);
                    if self.resident.contains(&(g.clone(), coord)) {
                        self.complete.entry(g).or_default().insert(coord);
                    }
                }
                OP_EVICT => {
                    let (g, coord) = key(&self.groups, a, b, c, e);
                    assert!(
                        self.resident.remove(&(g.clone(), coord)),
                        "evicted a tile the host never allocated"
                    );
                    self.complete.entry(g).or_default().remove(&coord);
                    self.evicted += 1;
                }
                OP_SKIP => assert!(self.view.contains_key(&a)),
                OP_ALLOC => {
                    let (g, coord) = self.view[&a].clone();
                    self.groups.insert(b, g.clone());
                    self.resident.insert((g, coord));
                }
                _ => panic!("unknown op {op}"),
            }
        }
        d.geometry
    }

    fn install(&mut self, blob: &[u8], scenes: Option<&[Group]>, single: &Group) {
        let w = |i: usize| u32::from_le_bytes(blob[i..i + 4].try_into().unwrap());
        let (head, stride) = if scenes.is_some() { (8, 84) } else { (0, 80) };
        self.view.clear();
        for i in 0..w(head) as usize {
            let p = head + 24 + i * stride;
            let group = scenes.map_or(single.clone(), |s| s[w(p + 80) as usize].clone());
            let coord = TileCoord {
                ifd: w(p + 4) as u16,
                tx: w(p + 8),
                ty: w(p + 12),
            };
            self.view.insert(w(p), (group, coord));
        }
    }
}

/// Drive one query to its end (or abort it after `abort_after` strips). Returns
/// `(aborted, strips streamed)`; a failed query is an `Err` with the engine's message.
fn run(
    engine: &mut Engine,
    net: &mut SimNet,
    host: &mut Host,
    scenes: Option<&[Group]>,
    single: &Group,
    abort_after: Option<usize>,
) -> Result<(bool, usize), String> {
    let mut strips = 0;
    let result = net.drive(engine, |e, action| {
        match action {
            Action::NativeView(blob) => {
                host.execute_v3(&blob, scenes, single);
            }
            Action::NativeStrip { token, .. } => {
                e.release(token);
                strips += 1;
                if abort_after == Some(strips) {
                    return Err("abort".into());
                }
            }
            a => panic!("{a:?}"),
        }
        Ok(())
    });
    match result {
        Ok(_) => Ok((false, strips)),
        Err(e) if e == "abort" => Ok((true, strips)),
        Err(e) => Err(e),
    }
}

fn ledger_engine() -> Engine {
    let mut engine = Engine::new(Config::default());
    engine.set_ledger_residency(true);
    engine
}

#[test]
fn camera_pans_zooms_and_aborts_replan_from_the_ledger_alone() {
    let single: Group = vec![InputBinding::auto(SourceId(1), 0)];
    let mut engine = ledger_engine();
    let mut net = SimNet::new(5, 37, 509);
    engine.register_source_index(SourceId(1), parse_cog(GRADIENT).unwrap());
    net.add_source(SourceId(1), GRADIENT.to_vec(), "g");
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut host = Host::default();
    let sequence = [
        (1042., 1957., 100, 1., Some(1)), // cold, superseded after the first strip
        (1042., 1957., 100, 1., None),    // finishes it
        (1042., 1957., 100, 1., None),    // warm: nothing left to stream
        (1090., 1957., 100, 1., None),    // pan east
        (1090., 2010., 100, 1., Some(1)), // pan north, superseded mid-stream
        (1000., 1990., 100, 1., None),    // pan west, finishing the aborted tiles
        (1042., 1957., 300, 2., None),    // zoom out: coarse level
        (1042., 1957., 100, 1., Some(1)), // zoom in, aborted at once
        (1042., 1957., 100, 1., None),
        (1500., 1500., 64, 8., None), // zoom far out
    ];
    let (mut aborted, mut last) = (0, 0);
    let mut warm_strips = None;
    for (i, &(x, y, size, res, abort)) in sequence.iter().enumerate() {
        // The submitted `have` is ignored: the ledger is the single source of truth.
        engine.submit_native_camera(
            single.clone(),
            view(x, y, size, res),
            program.clone(),
            vec![TileCoord {
                ifd: 0,
                tx: 99,
                ty: 99,
            }],
        );
        let (was_aborted, strips) =
            run(&mut engine, &mut net, &mut host, None, &single, abort).unwrap();
        aborted += usize::from(was_aborted);
        assert!(host.seq > last, "step {i}: no v3 manifest");
        last = host.seq;
        if i == 2 {
            warm_strips = Some(strips);
        }
        assert_eq!(engine.residency_overflows(), 0, "step {i}");
    }
    assert!(aborted >= 1, "no query was superseded mid-stream");
    assert_eq!(warm_strips, Some(0), "a resident view re-streamed tiles");
    assert!(engine.residency_gpu_bytes() > 0);
}

#[test]
fn a_view_that_cannot_fit_the_real_gpu_cap_fails_with_an_explicit_error() {
    let single: Group = vec![InputBinding::auto(SourceId(1), 0)];
    let mut engine = ledger_engine();
    let mut net = SimNet::new(5, 37, 509);
    engine.register_source_index(SourceId(1), parse_cog(GRADIENT).unwrap());
    net.add_source(SourceId(1), GRADIENT.to_vec(), "g");
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut host = Host::default();
    engine.set_native_residency_cap(1);
    engine.submit_native_camera(single.clone(), view(1042., 1957., 100, 1.), program, vec![]);
    let err = run(&mut engine, &mut net, &mut host, None, &single, None).unwrap_err();
    assert!(
        err.contains("no common IFD fits the native GPU budget"),
        "{err}"
    );
    assert_eq!((host.seq, engine.residency_overflows()), (0, 1));
}

#[test]
fn mosaic_queries_with_reordered_and_dropped_scenes_keep_residency() {
    let mut engine = ledger_engine();
    let mut net = SimNet::new(9, 41, 700);
    let mut scenes = Vec::new();
    for id in 0..3u32 {
        let mut cog = parse_cog(GRADIENT).unwrap();
        for d in std::sync::Arc::make_mut(&mut cog.ifds).iter_mut() {
            d.pixel_to_crs.c += f64::from(id) * 60.;
            d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
        }
        engine.register_source_index(SourceId(id), cog);
        net.add_source(SourceId(id), GRADIENT.to_vec(), "g");
        scenes.push(MosaicScene {
            inputs: vec![InputBinding::auto(SourceId(id), 0)],
            bounds: None,
        });
    }
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut host = Host::default();
    let none = Group::new();
    let all = [scenes[0].clone(), scenes[1].clone(), scenes[2].clone()];
    let sequence: [Step; 7] = [
        (&all, (1042., 1957., 100, 1.), None),
        (&all, (1042., 1957., 100, 1.), None),    // warm
        (&all, (1100., 1980., 100, 1.), Some(3)), // pan, superseded
        (&all, (1100., 1980., 100, 1.), None),
        (
            &[all[2].clone(), all[0].clone(), all[1].clone()],
            (1100., 1980., 100, 1.),
            None,
        ), // reorder: residency is keyed by scene inputs
        (&[all[1].clone()], (1100., 1980., 100, 1.), None), // scenes dropped from the painter set
        (&all, (1042., 1957., 200, 2.), None),              // zoom out with every scene back
    ];
    let mut aborted = 0;
    let mut strips_by_step = Vec::new();
    for (i, (set, (x, y, size, res), abort)) in sequence.iter().enumerate() {
        let groups: Vec<Group> = set.iter().map(|s| s.inputs.clone()).collect();
        engine.submit_native_mosaic(
            set.to_vec(),
            view(*x, *y, *size, *res),
            program.clone(),
            BTreeMap::new(),
        );
        let (was_aborted, strips) = run(
            &mut engine,
            &mut net,
            &mut host,
            Some(&groups),
            &none,
            *abort,
        )
        .unwrap();
        aborted += usize::from(was_aborted);
        strips_by_step.push(strips);
        assert_eq!(engine.residency_overflows(), 0, "step {i}");
    }
    assert!(aborted >= 1, "no query was superseded mid-stream");
    assert_eq!(strips_by_step[1], 0, "warm mosaic re-streamed tiles");
    assert_eq!(strips_by_step[4], 0, "reordering scenes lost residency");
}

/// A host that only executes Rust's commands (no eviction search of its own)
/// stays in lockstep with the ledger under a budget that forces evictions.
#[test]
fn manifest_v3_mosaic_budget_evictions_are_executed_not_searched() {
    let mut engine = ledger_engine();
    let mut net = SimNet::new(9, 41, 700);
    let mut scenes = Vec::new();
    for id in 0..3u32 {
        let mut cog = parse_cog(GRADIENT).unwrap();
        for d in std::sync::Arc::make_mut(&mut cog.ifds).iter_mut() {
            d.pixel_to_crs.c += f64::from(id) * 600.;
            d.crs_to_pixel = d.pixel_to_crs.invert().unwrap();
        }
        engine.register_source_index(SourceId(id), cog);
        net.add_source(SourceId(id), GRADIENT.to_vec(), "g");
        scenes.push(MosaicScene {
            inputs: vec![InputBinding::auto(SourceId(id), 0)],
            bounds: None,
        });
    }
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut host = Host::default();
    let none = Group::new();
    // Each scene alone, one after another, under a budget for about one and a half.
    let mut cap = 0;
    let mut last = 0;
    for (i, scene) in [0usize, 1, 2, 0, 1].into_iter().enumerate() {
        let set = [scenes[scene].clone()];
        let groups: Vec<Group> = vec![set[0].inputs.clone()];
        let cam = view(1042. + 600. * scene as f64, 1957., 100, 1.);
        engine.submit_native_mosaic(set.to_vec(), cam, program.clone(), BTreeMap::new());
        run(&mut engine, &mut net, &mut host, Some(&groups), &none, None).unwrap();
        assert!(host.seq > last, "step {i}: no v3 manifest");
        last = host.seq;
        if i == 0 {
            cap = engine.residency_gpu_bytes() * 3 / 2;
            engine.set_native_residency_cap(cap);
        }
        assert_eq!(engine.residency_overflows(), 0, "step {i}");
        assert!(engine.residency_gpu_bytes() <= cap || i == 0, "step {i}");
    }
    assert!(host.evicted > 0, "the budget never forced an eviction");
}
