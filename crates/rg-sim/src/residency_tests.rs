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
    /// Rows uploaded into each allocated texture (`genRows`). A manifest keeps
    /// them only for a tile Rust names in a RESUME command.
    rows: BTreeMap<(Group, TileCoord), u32>,
    /// RESUME commands executed, and rows they kept.
    resumed: usize,
    layer_commands: usize,
    resumed_rows: u64,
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
        let mut resumes = BTreeMap::new();
        for [op, a, b, c, e] in d.commands {
            let at = match op {
                OP_CLEAR_LAYER | OP_DROP_TEXTURES => 0,
                OP_COMMIT => 0,
                OP_EVICT => 1,
                _ => 2,
            };
            assert!(
                at >= rank,
                "commands must be (CLEAR_LAYER|DROP_TEXTURES)? COMMIT* EVICT* (SKIP|ALLOC|RESUME)*"
            );
            rank = at;
            match op {
                OP_CLEAR_LAYER | OP_DROP_TEXTURES => {
                    // Both leave the host with no texture; a clear also forgets geometry.
                    self.resident.clear();
                    self.complete.clear();
                    self.rows.clear();
                    self.layer_commands += 1;
                }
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
                    self.complete.entry(g.clone()).or_default().remove(&coord);
                    self.rows.remove(&(g, coord));
                    self.evicted += 1;
                }
                OP_SKIP => assert!(self.view.contains_key(&a)),
                OP_ALLOC => {
                    let (g, coord) = self.view[&a].clone();
                    self.groups.insert(b, g.clone());
                    self.resident.insert((g.clone(), coord));
                    self.rows.insert((g, coord), 0);
                }
                OP_RESUME => {
                    let tile = self.view[&a].clone();
                    assert!(self.resident.contains(&tile), "resumed an unallocated tile");
                    assert!(
                        !self
                            .complete
                            .get(&tile.0)
                            .is_some_and(|c| c.contains(&tile.1)),
                        "resumed a complete tile"
                    );
                    assert_eq!(
                        self.rows.get(&tile),
                        Some(&b),
                        "RESUME must name exactly the rows the host holds"
                    );
                    resumes.insert(a, b);
                    self.resumed += 1;
                    self.resumed_rows += u64::from(b);
                }
                _ => panic!("unknown op {op}"),
            }
        }
        // Every other incomplete texture of the view restarts at row 0.
        for (id, tile) in &self.view {
            if let Some(rows) = self.rows.get_mut(tile)
                && !self
                    .complete
                    .get(&tile.0)
                    .is_some_and(|c| c.contains(&tile.1))
            {
                *rows = resumes.get(id).copied().unwrap_or(0);
            }
        }
        d.geometry
    }

    /// `upload()`: a strip continues the texture's row sequence. A resumed
    /// tile may restart inside its prefix (its last row keeps a dependency).
    fn upload(&mut self, id: u32, start: u32, count: u32) {
        let tile = self.view[&id].clone();
        let rows = self
            .rows
            .get_mut(&tile)
            .expect("strip for an unallocated tile");
        assert!(
            start <= *rows,
            "strip at row {start} skips rows after {rows}"
        );
        *rows = (*rows).max(start + count);
    }

    fn install(&mut self, blob: &[u8], scenes: Option<&[Group]>, single: &Group) {
        let w = |i: usize| u32::from_le_bytes(blob[i..i + 4].try_into().unwrap());
        let (head, stride) = if scenes.is_some() { (8, 88) } else { (0, 80) };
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
                e.manifest_applied(host.seq);
            }
            Action::NativeStrip {
                token,
                tile_id,
                row_start,
                row_count,
                ..
            } => {
                host.upload(tile_id, row_start, row_count);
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
    assert!(host.resumed > 0, "no aborted prefix was resumed");
    assert_eq!(warm_strips, Some(0), "a resident view re-streamed tiles");
    assert!(engine.residency_gpu_bytes() > 0);
}

/// Stream a query and stop it before its `stop`-th strip executes. Returns the
/// tiles all of whose rows reached the host, and the strips streamed.
fn stream_and_stop(
    engine: &mut Engine,
    net: &mut SimNet,
    host: &mut Host,
    single: &Group,
    stop: Option<usize>,
) -> (BTreeSet<TileCoord>, usize) {
    let mut rows: BTreeMap<u32, (u32, u32, TileCoord)> = BTreeMap::new();
    let mut strips = 0;
    let result = net.drive(engine, |e, action| {
        match action {
            Action::NativeView(blob) => {
                host.execute_v3(&blob, None, single);
                e.manifest_applied(host.seq);
            }
            Action::NativeStrip {
                token,
                tile_id,
                row_start,
                row_count,
                tile_h,
                tx,
                ty,
                ifd,
                ..
            } => {
                host.upload(tile_id, row_start, row_count);
                e.release(token);
                let coord = TileCoord {
                    ifd: ifd as u16,
                    tx,
                    ty,
                };
                let r = rows.entry(tile_id).or_insert((0, tile_h, coord));
                r.0 = r.0.max(row_start + row_count);
                strips += 1;
                if stop == Some(strips) {
                    return Err("stop".into());
                }
            }
            a => panic!("{a:?}"),
        }
        Ok(())
    });
    assert!(result.is_ok() || result.unwrap_err() == "stop");
    let whole = rows
        .values()
        .filter(|(got, h, _)| got == h)
        .map(|(_, _, c)| *c)
        .collect();
    (whole, strips)
}

/// Cancelling or superseding a query settles its residency like any other
/// exit: a tile whose strips all streamed is committed, not stranded as an
/// incomplete texture that every later view `Resume`s at full height.
#[test]
fn cancel_and_supersede_commit_tiles_whose_strips_all_streamed() {
    let single: Group = vec![InputBinding::auto(SourceId(1), 0)];
    let program = Program::compile(&Expr::band(0)).unwrap();
    let new_engine = || {
        let mut engine = ledger_engine();
        engine.register_source_index(SourceId(1), parse_cog(GRADIENT).unwrap());
        let mut net = SimNet::new(5, 37, 509);
        net.add_source(SourceId(1), GRADIENT.to_vec(), "g");
        (engine, net)
    };
    let submit = |engine: &mut Engine| {
        engine.submit_native_camera(
            single.clone(),
            view(1042., 1957., 100, 1.),
            program.clone(),
            vec![],
        )
    };
    // How many strips a whole query streams.
    let (mut engine, mut net) = new_engine();
    submit(&mut engine);
    let total = stream_and_stop(&mut engine, &mut net, &mut Host::default(), &single, None).1;
    assert!(total > 2);

    let exits: [(&str, fn(&mut Engine)); 2] = [
        ("cancel_active", Engine::cancel_active),
        ("supersede_active", Engine::supersede_active),
    ];
    for (name, exit) in exits {
        let (mut engine, mut net) = new_engine();
        let mut host = Host::default();
        submit(&mut engine);
        // Stop before the last strip: every other tile has all its rows.
        let (whole, _) =
            stream_and_stop(&mut engine, &mut net, &mut host, &single, Some(total - 1));
        assert!(!whole.is_empty(), "{name}");
        exit(&mut engine);
        // The same view again. Its manifest commits what streamed completely
        // (instead of resuming each whole tile at full height, forever).
        submit(&mut engine);
        let (_, strips) = stream_and_stop(&mut engine, &mut net, &mut host, &single, Some(1));
        assert_eq!(strips, 1, "{name}");
        let committed = host.complete.get(&single).cloned().unwrap_or_default();
        assert!(
            whole.is_subset(&committed),
            "{name}: {whole:?} streamed completely but only {committed:?} committed"
        );
    }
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

/// Incremental pan with the ledger in charge (work item 3.9 + #29): the host
/// never reports opacity or row frontiers. The ledger saw every strip it
/// emitted, certifies the hole-free textures, hides the lower scene under them,
/// and asks the host for its committed words instead of decoding them for
/// viewport analytics. Every histogram matches a cold engine's exactly.
#[test]
fn ledger_certified_pixels_drive_the_pan_delta_and_resident_analytics() {
    use cogzilla_tiff::geotiff::*;
    use rg_core::r32ui;
    use rg_exec::{QueryStats, ResidentPixels};
    use rg_format::TiffCompression;
    // Two 64x32 strips of 16x16 tiles, one tile apart, each with declared nodata
    // (so only streamed pixels, never TIFF metadata, can prove them opaque).
    let file = |left: f64, bias: u16| {
        let spec = GeoTiffSpec {
            width: 64,
            height: 32,
            bands: 1,
            sample: GeoTiffSample::U16,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: Some("65535"),
            bbox: [left, 0., left + 64., 32.],
            epsg: 3857,
        };
        let options = GeoTiffWriteOptions {
            compression: TiffCompression::None,
            tile_size: Some(16),
            ..Default::default()
        };
        write_geotiff_with_options(&spec, options, |buf| {
            for i in 0..2048u16 {
                buf.extend_from_slice(&(i + bias).to_le_bytes());
            }
        })
        .to_vec()
    };
    let files = [file(0., 0), file(16., 4096)];
    let scene = |id: u32| MosaicScene {
        inputs: vec![InputBinding::auto(SourceId(id), 0)],
        bounds: None,
    };
    let camera = |left| Camera3857 {
        bounds: [left, 0., left + 64., 32.],
        width: 64,
        height: 32,
    };
    let program = Program::compile(&Expr::band(0)).unwrap();
    let register = |engine: &mut Engine, net: Option<&mut SimNet>| {
        let mut net = net;
        for (i, bytes) in files.iter().enumerate() {
            engine.register_source_index(SourceId(i as u32), parse_cog(bytes).unwrap());
            if let Some(net) = net.as_deref_mut() {
                net.add_source(SourceId(i as u32), bytes.clone(), "v1");
            }
        }
    };
    let mut engine = ledger_engine();
    engine.set_resident_analytics(true);
    let mut net = SimNet::new(71, 17, 121);
    register(&mut engine, Some(&mut net));
    let mut host = Host::default();
    // The host's word mirror of each texture, as gl_native.js keeps `t.values`.
    let mut words: BTreeMap<(Group, TileCoord), Vec<u32>> = BTreeMap::new();
    let mut drive =
        |engine: &mut Engine, host: &mut Host, groups: &[Group]| -> (QueryStats, usize) {
            let query = engine.active_query_id().unwrap();
            let mut shadows = 0;
            let stats = net
                .drive(engine, |e, action| {
                    match action {
                        Action::NativeView(blob) => {
                            host.execute_v3(&blob, Some(groups), &Group::new());
                            e.manifest_applied(host.seq);
                        }
                        Action::NativeStrip {
                            token,
                            tile_id,
                            row_start,
                            row_count,
                            tile_w,
                            tile_h,
                            data,
                            ..
                        } => {
                            host.upload(tile_id, row_start, row_count);
                            let tile = host.view[&tile_id].clone();
                            let texture = words
                                .entry(tile)
                                .or_insert_with(|| vec![0; (tile_w * tile_h) as usize]);
                            let at = (row_start * tile_w) as usize;
                            for (i, p) in data.as_chunks::<4>().0.iter().enumerate() {
                                texture[at + i] = u32::from_le_bytes(*p);
                            }
                            e.release(token);
                        }
                        Action::Yield => {
                            let [id, y, rows, w] = e.resident_analytics_request().unwrap();
                            let texture = &words[&host.view[&id]];
                            let strip = &texture[(y * w) as usize..((y + rows) * w) as usize];
                            assert!(e.supply_resident_analytics(query, id, y, strip));
                            // Anything but the outstanding request is refused.
                            assert!(!e.supply_resident_analytics(query, id, y, strip));
                            shadows += 1;
                        }
                        a => panic!("{a:?}"),
                    }
                    Ok(())
                })
                .unwrap();
            (stats, shadows)
        };
    let cold = |scenes: Vec<MosaicScene>, analytics: bool| {
        let mut engine = Engine::new(Config::default());
        let mut net = SimNet::new(71, 17, 121);
        register(&mut engine, Some(&mut net));
        engine.submit_native_mosaic_with_sketch(
            scenes,
            camera(16.),
            program.clone(),
            BTreeMap::new(),
            analytics,
            analytics.then_some((0., 8192., 64)),
        );
        net.drive(&mut engine, |e, a| {
            if let Action::NativeStrip { token, .. } = a {
                e.release(token);
            }
            Ok(())
        })
        .unwrap()
    };
    let g = |ids: &[u32]| ids.iter().map(|&i| scene(i).inputs).collect::<Vec<_>>();

    // 1. Cold view of scene 0 alone.
    engine.submit_native_mosaic(vec![scene(0)], camera(0.), program.clone(), BTreeMap::new());
    drive(&mut engine, &mut host, &g(&[0]));

    // 2. Pan east by one tile with scene 1 newly underneath. The submitted
    // `have` and opacity are ignored: the ledger certifies scene 0 itself.
    engine.submit_native_mosaic_with_pixels(
        vec![scene(1), scene(0)],
        camera(16.),
        program.clone(),
        BTreeMap::new(),
        ResidentPixels {
            opaque: BTreeMap::new(),
            bilinear: false,
        },
        false,
        None,
    );
    let (delta, _) = drive(&mut engine, &mut host, &g(&[1, 0]));
    let baseline = cold(vec![scene(1), scene(0)], false);
    // A cold engine reads every visible tile of both scenes.
    assert_eq!(
        (baseline.blocks_fetched, baseline.bytes_ingested_blocks),
        (12, 6144)
    );
    // Only the newcomer's two eastern tiles stream: one block each.
    assert_eq!(
        (delta.blocks_fetched, delta.bytes_ingested_blocks),
        (2, 1024)
    );
    assert_eq!(delta.native.resident_hidden_tiles, 6);
    assert_eq!(delta.native.resident_tiles_skipped, 14);
    assert!(delta.native.filter_donors_omitted);

    // 3. The same view with viewport analytics: every resident texture's
    // reduction comes from the host's words, and matches a cold decode.
    engine.submit_native_mosaic_with_sketch(
        vec![scene(1), scene(0)],
        camera(16.),
        program.clone(),
        BTreeMap::new(),
        true,
        Some((0., 8192., 64)),
    );
    let (analytics, shadows) = drive(&mut engine, &mut host, &g(&[1, 0]));
    let reference = cold(vec![scene(1), scene(0)], true);
    // Analytics may only drop exactly coincident tiles (never a rectangle
    // union): 4 of the 6 display-hidden tiles. The other two, never resident,
    // stream for display. No resident texture is decoded again: its words come
    // from the host, one request per resident tile here.
    assert_eq!(analytics.native.resident_hidden_tiles, 4);
    assert_eq!(analytics.native.tiles_scheduled, 2);
    assert_eq!(
        (analytics.blocks_fetched, analytics.bytes_ingested_blocks),
        (2, 1024)
    );
    assert_eq!(shadows, 8);
    assert_eq!(analytics.histogram, reference.histogram);
    assert_eq!(analytics.sketch, reference.sketch);
    let sketch = analytics.sketch.unwrap();
    assert!(sketch.valid_count() > 0);
    assert_eq!(r32ui::NODATA, 0);
}
