//! Shadow residency ledger (work item 3.9): a host that mirrors `gl_native.js`
//! (`have()` = complete textures, committed at `done` or from
//! `completed_native_tiles()` on supersede) must never disagree with the
//! engine's ledger, across pans, zooms, aborted queries and mosaics.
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

/// What the JS renderer keeps: per binding group, tiles whose rows all arrived.
#[derive(Default)]
struct Host {
    complete: BTreeMap<Group, BTreeSet<TileCoord>>,
    /// Current manifest: tile id -> (group, coord, height).
    view: BTreeMap<u32, (Group, TileCoord, u32)>,
    rows: BTreeMap<u32, u32>,
}

impl Host {
    fn install(&mut self, blob: &[u8], scenes: Option<&[Group]>, single: &Group) {
        let w = |i: usize| u32::from_le_bytes(blob[i..i + 4].try_into().unwrap());
        let (head, stride) = if scenes.is_some() { (8, 84) } else { (0, 80) };
        self.view.clear();
        self.rows.clear();
        for i in 0..w(head) as usize {
            let p = head + 24 + i * stride;
            let group = scenes.map_or(single.clone(), |s| s[w(p + 80) as usize].clone());
            let coord = TileCoord {
                ifd: w(p + 4) as u16,
                tx: w(p + 8),
                ty: w(p + 12),
            };
            self.view.insert(w(p), (group, coord, w(p + 20)));
        }
    }

    fn commit(&mut self, ids: impl IntoIterator<Item = u32>) {
        for id in ids {
            let (group, coord, _) = self.view[&id].clone();
            self.complete.entry(group).or_default().insert(coord);
        }
    }

    /// `done`: every visible tile whose rows all arrived.
    fn commit_done(&mut self) {
        let ids: Vec<_> = self
            .rows
            .iter()
            .filter(|(id, rows)| self.view[id].2 == **rows)
            .map(|(&id, _)| id)
            .collect();
        self.commit(ids);
    }

    fn have_single(&self, group: &Group) -> Vec<TileCoord> {
        self.complete
            .get(group)
            .into_iter()
            .flatten()
            .copied()
            .collect()
    }

    /// `have()` reports only tiles of scenes in the current painter set.
    fn have_mosaic(&self, scenes: &[Group]) -> BTreeMap<Group, BTreeSet<TileCoord>> {
        self.complete
            .iter()
            .filter(|(g, _)| scenes.contains(g))
            .map(|(g, c)| (g.clone(), c.clone()))
            .collect()
    }
}

fn run(
    engine: &mut Engine,
    net: &mut SimNet,
    host: &mut Host,
    scenes: Option<&[Group]>,
    single: &Group,
    abort_after: Option<usize>,
) -> bool {
    let mut strips = 0;
    let result = net.drive(engine, |e, action| {
        match action {
            Action::NativeView(blob) => host.install(&blob, scenes, single),
            Action::NativeStrip {
                tile_id,
                row_count,
                token,
                ..
            } => {
                *host.rows.entry(tile_id).or_default() += row_count;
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
        Ok(_) => {
            host.commit_done();
            false
        }
        // Superseded mid-stream: the worker commits what the engine reports complete.
        Err(e) => {
            assert_eq!(e, "abort");
            let ids: Vec<_> = engine.completed_native_tiles().collect();
            host.commit(ids);
            true
        }
    }
}

#[test]
fn camera_pans_zooms_and_aborts_never_diverge_from_the_shadow_ledger() {
    let single: Group = vec![InputBinding::auto(SourceId(1), 0)];
    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(5, 37, 509);
    engine.register_source_index(SourceId(1), parse_cog(GRADIENT).unwrap());
    net.add_source(SourceId(1), GRADIENT.to_vec(), "g");
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut host = Host::default();
    let sequence = [
        (1042., 1957., 100, 1., Some(1)), // cold, superseded after the first strip
        (1042., 1957., 100, 1., None),    // finishes it, then warm
        (1090., 1957., 100, 1., None),    // pan east
        (1090., 2010., 100, 1., Some(1)), // pan north, superseded mid-stream
        (1000., 1990., 100, 1., None),    // pan west, finishing the aborted tiles
        (1042., 1957., 300, 2., None),    // zoom out: coarse level
        (1042., 1957., 100, 1., Some(1)), // zoom in, aborted at once
        (1042., 1957., 100, 1., None),
        (1500., 1500., 64, 8., None), // zoom far out
    ];
    let mut aborted = 0;
    for (i, &(x, y, size, res, abort)) in sequence.iter().enumerate() {
        engine.submit_native_camera(
            single.clone(),
            view(x, y, size, res),
            program.clone(),
            host.have_single(&single),
        );
        aborted += usize::from(run(&mut engine, &mut net, &mut host, None, &single, abort));
        assert_eq!(engine.shadow_residency_compares(), i as u64 + 1);
        assert_eq!(engine.shadow_residency_mismatches(), 0, "step {i}");
    }
    assert!(aborted >= 1, "no query was superseded mid-stream");
    // One more submit settles the last query and compares it.
    engine.submit_native_camera(
        single.clone(),
        view(1042., 1957., 100, 1.),
        program,
        host.have_single(&single),
    );
    assert_eq!(
        (
            engine.shadow_residency_compares(),
            engine.shadow_residency_mismatches()
        ),
        (sequence.len() as u64 + 1, 0)
    );
    assert_eq!(engine.shadow_residency_overflows(), 0);
    assert!(engine.shadow_gpu_bytes() > 0);
}

#[test]
fn a_host_that_forgets_or_invents_tiles_is_counted() {
    let single: Group = vec![InputBinding::auto(SourceId(1), 0)];
    let mut engine = Engine::new(Config::default());
    let mut net = SimNet::new(5, 37, 509);
    engine.register_source_index(SourceId(1), parse_cog(GRADIENT).unwrap());
    net.add_source(SourceId(1), GRADIENT.to_vec(), "g");
    let program = Program::compile(&Expr::band(0)).unwrap();
    let mut host = Host::default();
    engine.submit_native_camera(
        single.clone(),
        view(1042., 1957., 100, 1.),
        program.clone(),
        vec![],
    );
    assert!(!run(&mut engine, &mut net, &mut host, None, &single, None));
    let have = host.have_single(&single);
    assert!(have.len() >= 2);
    // The host dropped one tile (e.g. a trim the engine never heard of) and invented another.
    let mut wrong = have[1..].to_vec();
    wrong.push(TileCoord {
        ifd: 0,
        tx: 9,
        ty: 9,
    });
    engine.submit_native_camera(single, view(1042., 1957., 100, 1.), program, wrong);
    assert_eq!(engine.shadow_residency_mismatches(), 2);
}

#[test]
fn mosaic_queries_with_reordered_and_dropped_scenes_match_the_ledger() {
    let mut engine = Engine::new(Config::default());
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
        ), // reorder
        (&[all[1].clone()], (1100., 1980., 100, 1.), None), // scenes dropped from `have`
        (&all, (1042., 1957., 200, 2.), None),              // zoom out with every scene back
    ];
    let mut aborted = 0;
    for (i, (set, (x, y, size, res), abort)) in sequence.iter().enumerate() {
        let groups: Vec<Group> = set.iter().map(|s| s.inputs.clone()).collect();
        engine.submit_native_mosaic(
            set.to_vec(),
            view(*x, *y, *size, *res),
            program.clone(),
            host.have_mosaic(&groups),
        );
        aborted += usize::from(run(
            &mut engine,
            &mut net,
            &mut host,
            Some(&groups),
            &none,
            *abort,
        ));
        assert_eq!(engine.shadow_residency_compares(), i as u64 + 1);
        assert_eq!(engine.shadow_residency_mismatches(), 0, "step {i}");
    }
    assert!(aborted >= 1, "no query was superseded mid-stream");
    assert_eq!(engine.shadow_residency_overflows(), 0);
}
