//! Replay decoded wire commands independently of the ledger. A single 256² tile
//! spans one or four pages, with one window per allocated pool.
use super::*;
use crate::{
    QueryProgram, band_pool::BandScene, gpu_layer::Expression, manifest_v4::*, sources::SourceTable,
};
use rg_core::QueryId;
use rg_expr::Expr;
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
use rg_plan::Camera3857;

const SOURCE: SourceId = SourceId(7);
const CAP: u64 = 64 << 20;
const CAMERA: Camera3857 = Camera3857 {
    bounds: [0., 0., 256., 256.],
    width: 256,
    height: 256,
};

#[derive(Clone, Default)]
struct Host {
    pools: BTreeMap<u32, Pool>,
    mesh: u64,
    fixed: u64,
}

#[derive(Clone, Default)]
struct Pool {
    bytes: u64,
    bpp: u32,
    slots: u32,
    windows: u32,
    window: Option<u32>,
    side: u32,
    // Slot -> (page x, page y, contiguous uploaded rows).
    pages: BTreeMap<u32, (u32, u32, u32)>,
}

impl Host {
    fn apply(&mut self, [word, a, b, c, d]: [u32; 5]) {
        let id = word >> 8;
        match word & 255 {
            OP_FREE_POOL => assert!(self.pools.remove(&id).is_some(), "free of absent pool {id}"),
            OP_POOL => {
                // v4 POOL itself deletes any prior storage before allocating.
                self.pools.remove(&id);
                let side = 1u32 << (a & 255);
                assert!(matches!(side, 128 | 256));
                let slots = b << (2 * ((a >> 8) & 255));
                let windows = d << (c >> 16);
                let bpp = [4, 4, 1, 2, 2, 4][(a >> 16) as usize];
                let bytes = u64::from(slots) * u64::from(side * side * bpp)
                    + (4 * u64::from(windows) << (2 * (c & 65535)));
                self.pools.insert(
                    id,
                    Pool {
                        bytes,
                        bpp,
                        side,
                        slots,
                        windows,
                        ..Pool::default()
                    },
                );
            }
            op => {
                let pool = self.pools.get_mut(&id).expect("command before allocation");
                match op {
                    OP_CLEAR_LAYER | OP_DROP_PAGES => {
                        assert_eq!(id, 0);
                        pool.pages.clear();
                        pool.window = None;
                        if op == OP_CLEAR_LAYER {
                            self.mesh = 0;
                        }
                    }
                    OP_COMMIT => assert_eq!(pool.pages[&a].2, pool.side),
                    OP_EVICT => assert!(pool.pages.remove(&a).is_some()),
                    OP_WIN_FREE => {
                        assert!(pool.pages.is_empty());
                        assert_eq!(pool.window.take(), Some(a));
                    }
                    OP_WIN => {
                        assert!(a < pool.windows); // IFD zero
                        pool.window = Some(a);
                    }
                    OP_MAP => {
                        assert_eq!(pool.window, Some(a));
                        assert!(b < 256 / pool.side && c < 256 / pool.side);
                        assert!(d < pool.slots && d >> 16 == 0, "cold slot, zero ready rows");
                        assert!(!pool.pages.values().any(|&(x, y, _)| (x, y) == (b, c)));
                        assert!(pool.pages.insert(d, (b, c, 0)).is_none());
                    }
                    _ => panic!("unexpected single-window command {op}"),
                }
            }
        }
    }

    fn install(&mut self, m: &Decoded) {
        let mut allocated = BTreeSet::new();
        for &cmd in &m.commands {
            if cmd[0] & 255 == OP_POOL {
                assert!(allocated.insert(cmd[0] >> 8));
            }
            self.apply(cmd);
        }
        let index_bytes = if m.flags & FLAG_U32_INDICES != 0 {
            4
        } else {
            2
        };
        self.mesh = 24 * u64::from(m.vertex_count) + index_bytes * u64::from(m.index_count);
    }

    fn check(&self, l: &ResidencyLedger) {
        let bytes = self.fixed + self.mesh + self.pools.values().map(|p| p.bytes).sum::<u64>();
        assert_eq!(l.gpu_bytes(), bytes, "host allocation mismatch");
        l.pages.check().unwrap();
        l.bands.check().unwrap();
        let mut slots = BTreeSet::new();
        for cmd in &l.page_outbox {
            assert!(!l.has_pending());
            assert!(self.pools.contains_key(&0));
            match cmd {
                PageCmd::ClearLayer | PageCmd::DropPages => assert_eq!(l.page_outbox.len(), 1),
                PageCmd::Evict(slot) => {
                    assert!(slots.insert(slot.0));
                    assert!(self.pools[&0].pages.contains_key(&u32::from(slot.0)));
                }
                _ => panic!("view decision leaked into outbox"),
            }
        }
    }
}

struct Model {
    l: ResidencyLedger,
    host: Host,
    sources: SourceTable,
    inputs: [InputBinding; 1],
    program: Program,
}

impl Model {
    fn new() -> Self {
        let mut sources = SourceTable::default();
        let ifd = IfdMetaBuilder::new(256, 256)
            .tile_size(256, 256)
            .bbox(CAMERA.bounds)
            .offsets_and_counts(vec![4096], vec![65536])
            .build();
        sources.install_external(SOURCE, CogIndexBuilder::from_ifd(ifd).epsg(3857).build());
        let mut l = ResidencyLedger::default();
        l.set_paged(true, 256);
        let inputs = [InputBinding::auto(SOURCE, 0)];
        let program = Program::compile(&Expr::band(0)).unwrap();
        l.select_layer(false, &inputs, std::slice::from_ref(&program), None, false);
        Self {
            l,
            host: Host::default(),
            sources,
            inputs,
            program,
        }
    }

    fn plan(&mut self, bands: bool, camera: Camera3857) -> Result<Decoded, Overflow> {
        let (view, mesh) = rg_plan::plan_paged_scene_with_masks(
            self.sources.indices(),
            &self.inputs,
            camera,
            false,
        )
        .unwrap();
        let tiles: Vec<_> = view
            .tiles
            .iter()
            .map(|t| PagedTile {
                id: t.tile.tile_id,
                coord: t.tile.coord(),
                rect: t.tile.valid_rect,
                root: false,
            })
            .collect();
        let levels = vec![LevelGeometry {
            dims: [256; 2],
            tile: [256; 2],
        }];
        let cap = self.l.cap_or(CAP);
        let seq = self.l.seq + 1;
        let query = QueryId(seq);
        let bytes = if bands {
            let expr = Expression::resolve(
                &self.sources,
                &self.inputs,
                &QueryProgram::Scalar(self.program.clone()),
                0,
                mesh.as_ref(),
                false,
            )
            .unwrap();
            let scene = BandScene {
                can_occlude: false,
                index: 0,
                group: GroupId::ZERO,
                expr,
                mesh: mesh.as_ref(),
                tiles,
                levels,
            };
            self.l
                .plan_bands(
                    query,
                    vec![scene],
                    false,
                    self.l.paged_limits(cap),
                    camera.into(),
                    CAP,
                    true,
                )?
                .manifest
        } else {
            let group = self.l.group(&self.inputs);
            self.l
                .plan_paged_view(
                    query,
                    cap,
                    group,
                    &tiles,
                    mesh.as_ref(),
                    Some((camera.into(), CAP)),
                    &levels,
                    true,
                )?
                .manifest
        };
        let m = decode(&bytes).unwrap();
        assert_eq!(m.seq, seq);
        assert!(self.l.queued_view(query));
        assert!(self.l.page_outbox.is_empty());
        self.host.check(&self.l);
        Ok(m)
    }

    fn deliver(&mut self, m: &Decoded) {
        self.host.install(m);
        self.l.delivered();
        assert!(!self.l.has_pending());
        assert!(self.l.gpu_bytes() <= self.l.cap_or(CAP));
        self.host.check(&self.l);
    }

    fn upload(&mut self, m: &Decoded, start: u32, end: u32) {
        let (id, window) = match &m.gpu_layer {
            Some(layer) => (layer.bindings[0].pool_id, layer.bindings[0].windows[0].1),
            None => (0, m.scenes[0].levels[0].window),
        };
        assert_eq!(self.host.pools.len(), 1);
        let pool = self
            .host
            .pools
            .get_mut(&id)
            .expect("upload before allocation");
        assert_eq!(pool.window, window.map(u32::from));
        assert!(start < end && end <= 256);
        let count = (256 / pool.side).pow(2);
        assert_eq!(pool.pages.len(), count as usize);
        let mut complete = 0;
        for (_, y, rows) in pool.pages.values_mut() {
            let local = |row: u32| row.saturating_sub(*y * pool.side).min(pool.side);
            assert_eq!(*rows, local(start));
            *rows = local(end);
            complete += u32::from(*rows == pool.side);
        }
        let query = QueryId(m.seq);
        if id == 0 {
            self.l.observe_strip(query, 0, start, end, None);
        } else {
            let data = vec![17; ((end - start) * 256 * pool.bpp) as usize];
            self.l.observe_band(query, id, 0, start, end, &data);
        }
        assert!(!self.l.failed(m.seq), "strip retired the snapshot");
        self.host.check(&self.l);
        let stats = if id == 0 {
            self.l.pages.stats()
        } else {
            self.l.band_stats().next().unwrap()
        };
        assert_eq!(
            (stats.resident, stats.mapped, stats.complete),
            (count, count, complete)
        );
    }

    fn install(&mut self, bands: bool) {
        let m = self.plan(bands, CAMERA).unwrap();
        self.deliver(&m);
        self.upload(&m, 0, 91);
        self.upload(&m, 91, 256);
        self.l.commit();
    }
}

#[test]
fn derived_reset_keeps_installed_mesh_accounted_until_delivery() {
    let mut t = Model::new();
    t.install(false);
    assert!(t.host.mesh > 0);
    t.l.reset_derived_layer(&t.inputs, std::slice::from_ref(&t.program));
    assert_eq!(t.l.page_outbox, [PageCmd::ClearLayer]);
    t.host.check(&t.l);
    let m = t.retry(false);
    t.upload(&m, 0, 256);
}

#[test]
fn composite_planning_residency_overflow_rolls_back_derived_reset() {
    let mut e = crate::Engine::new(crate::Config::default());
    e.set_ledger_residency(true);
    e.set_paged_native(true, 256);
    let source = SourceId(1);
    let ifd = rg_format::fixture::IfdMetaBuilder::new(256, 256)
        .tile_size(256, 256)
        .bbox([0., 0., 256., 256.])
        .offsets_and_counts(vec![4096], vec![256 * 256])
        .build();
    e.register_source_index(
        source,
        rg_format::fixture::CogIndexBuilder::from_ifd(ifd)
            .epsg(3857)
            .build(),
    );
    // Establish an initial resident single-view layer.
    let program = Program::compile(&rg_expr::Expr::band(0)).unwrap();
    let inputs = vec![InputBinding::fixed(source, 0, 0)];
    e.residency
        .select_layer(false, &inputs, std::slice::from_ref(&program), None, false);
    let group = e.residency.group(&inputs);
    let initial = e
        .residency
        .plan_paged_view(
            QueryId(1),
            64 << 20,
            group,
            &[PagedTile {
                id: 0,
                coord: rg_core::TileCoord {
                    ifd: 0,
                    tx: 0,
                    ty: 0,
                },
                rect: Rect::new(0, 0, 256, 256),
                root: false,
            }],
            None,
            None,
            &[LevelGeometry {
                dims: [256, 256],
                tile: [256, 256],
            }],
            false,
        )
        .unwrap();
    let _ = initial;
    e.residency.delivered();
    let before_gen = e.residency.generation();
    let before_mode = e.residency.mode;
    let before_outbox = e.residency.page_outbox.clone();
    assert_eq!(before_mode, Some(Mode::Single));

    // Force `plan_paged_view` inside composite planning to overflow with a 1-byte cap.
    e.set_native_residency_cap(1);
    let q = e.submit_composite(
        vec![crate::MosaicScene {
            inputs: inputs.clone(),
            bounds: None,
        }],
        CAMERA,
        program,
        crate::CompositeOp::Max,
        false,
        false,
        None,
    );
    let action = e.poll(rg_core::WorkBudget::UNLIMITED);
    assert!(matches!(
        action,
        crate::Action::Failed {
            query,
            err: crate::ExecError::Plan(rg_plan::PlanError::ResidencyOverflow { .. }),
        } if query == q
    ));
    // `reset_derived_layer` + `plan_paged_view` must have rolled back atomically.
    assert_eq!(e.residency.generation(), before_gen);
    assert_eq!(e.residency.mode, before_mode);
    assert_eq!(e.residency.page_outbox, before_outbox);
    assert!(!e.residency.has_pending());
}

#[test]
fn composite_planning_simulate_min_failure_rolls_back_derived_reset() {
    let mut e = crate::Engine::new(crate::Config {
        arena_bytes: 16,
        ..crate::Config::default()
    });
    e.set_ledger_residency(true);
    e.set_paged_native(true, 256);
    let source = SourceId(1);
    let ifd = rg_format::fixture::IfdMetaBuilder::new(256, 256)
        .tile_size(256, 256)
        .bbox([0., 0., 256., 256.])
        .offsets_and_counts(vec![4096], vec![256 * 256])
        .build();
    e.register_source_index(
        source,
        rg_format::fixture::CogIndexBuilder::from_ifd(ifd)
            .epsg(3857)
            .build(),
    );
    let program = Program::compile(&rg_expr::Expr::band(0)).unwrap();
    let inputs = vec![InputBinding::fixed(source, 0, 0)];
    e.residency
        .select_layer(false, &inputs, std::slice::from_ref(&program), None, false);
    let group = e.residency.group(&inputs);
    let _ = e
        .residency
        .plan_paged_view(
            QueryId(1),
            64 << 20,
            group,
            &[PagedTile {
                id: 0,
                coord: rg_core::TileCoord {
                    ifd: 0,
                    tx: 0,
                    ty: 0,
                },
                rect: Rect::new(0, 0, 256, 256),
                root: false,
            }],
            None,
            None,
            &[LevelGeometry {
                dims: [256, 256],
                tile: [256, 256],
            }],
            false,
        )
        .unwrap();
    e.residency.delivered();
    let before_gen = e.residency.generation();
    let before_mode = e.residency.mode;
    let before_outbox = e.residency.page_outbox.clone();

    // Generous GPU residency cap so `plan_paged_view` succeeds, but tiny 16-byte arena
    // so `simulate_min()` fails with `BudgetInfeasible`.
    let q = e.submit_composite(
        vec![crate::MosaicScene {
            inputs: inputs.clone(),
            bounds: None,
        }],
        CAMERA,
        program,
        crate::CompositeOp::Max,
        false,
        false,
        None,
    );
    let action = e.poll(rg_core::WorkBudget::UNLIMITED);
    assert!(matches!(
        action,
        crate::Action::Failed {
            query,
            err: crate::ExecError::Plan(rg_plan::PlanError::BudgetInfeasible { .. }),
        } if query == q
    ));
    assert_eq!(e.residency.generation(), before_gen);
    assert_eq!(e.residency.mode, before_mode);
    assert_eq!(e.residency.page_outbox, before_outbox);
    assert!(!e.residency.has_pending());
}

#[test]
fn offscreen_band_binding_never_frees_unallocated_storage() {
    for bands in [false, true] {
        let mut t = Model::new();
        let m = t
            .plan(
                true,
                Camera3857 {
                    bounds: [512., 512., 768., 768.],
                    ..CAMERA
                },
            )
            .unwrap();
        assert!(m.scenes.is_empty() && m.commands.is_empty());
        t.deliver(&m);
        if bands {
            t.l.invalidate(SOURCE);
        }
        t.install(bands);
    }
}

impl Model {
    fn fingerprint(&self) -> (Option<QueryId>, PageState, String, Vec<PageCmd>) {
        (
            self.l.view_query(),
            self.l.pages.clone(),
            self.l.bands.fingerprint(),
            self.l.page_outbox.clone(),
        )
    }

    // Reject after every possible command prefix. Stage commands on a
    // private host copy: a failed install leaves the old view live.
    fn retry(&mut self, bands: bool) -> Decoded {
        let before = self.fingerprint();
        let mut m = self.plan(bands, CAMERA).unwrap();
        let commands = m.commands.clone();
        for cut in 0..=commands.len() {
            let generation = self.l.generation();
            self.l.delivered();
            let mut staged = self.host.clone();
            for &cmd in &commands[..cut] {
                staged.apply(cmd);
            }
            assert!(!self.l.failed(m.seq - 1));
            assert!(self.l.failed(m.seq), "failure at command {cut}");
            assert_ne!(generation, self.l.generation());
            assert!(!self.l.failed(m.seq));
            assert_eq!(self.fingerprint(), before);
            self.host.check(&self.l);
            m = self.plan(bands, CAMERA).unwrap();
            assert_eq!(m.commands, commands);
        }
        self.deliver(&m);
        m
    }
}

#[test]
fn replacement_rolls_back_every_prefix_and_restores_partial_rows() {
    for bands in [false, true] {
        let mut t = Model::new();
        let first = t.plan(bands, CAMERA).unwrap();
        t.deliver(&first);
        t.upload(&first, 0, 91);
        t.l.commit();
        let before = t.fingerprint();
        let queued = t.plan(!bands, CAMERA).unwrap();
        assert_eq!(
            queued.commands[0][0],
            OP_FREE_POOL | (u32::from(bands) << 8)
        );
        assert_eq!(queued.commands[1][0], OP_POOL | (u32::from(!bands) << 8));
        t.l.rollback();
        assert_eq!(before, t.fingerprint());
        t.host.check(&t.l);
        assert!(!t.l.failed(queued.seq));
        let replacement = t.retry(!bands);
        assert_eq!(replacement.commands, queued.commands);
        t.upload(&replacement, 0, 256);
        t.l.commit();
        t.install(bands);
    }
}

#[test]
fn invalidation_survives_supersession_overflow_and_failed_replacement() {
    for bands in [false, true] {
        let mut t = Model::new();
        t.install(bands);
        let queued = t.plan(!bands, CAMERA).unwrap();
        let generation = t.l.generation();
        assert!(t.l.invalidate(SOURCE));
        assert_ne!(generation, t.l.generation());
        assert!(!t.l.failed(queued.seq));
        assert!(!t.l.invalidate(SOURCE));
        if !bands {
            assert!(matches!(t.l.page_outbox.as_slice(), [PageCmd::Evict(_)]));
        }
        let before = t.fingerprint();
        t.l.set_cap(1);
        for next in [false, true] {
            assert!(t.plan(next, CAMERA).is_err());
            assert_eq!(before, t.fingerprint());
            t.host.check(&t.l);
        }
        t.l.set_cap(CAP);
        let old = t.plan(!bands, CAMERA).unwrap();
        let newer = t.plan(bands, CAMERA).unwrap();
        assert!(!t.l.failed(old.seq));
        assert!(t.l.failed(newer.seq));
        assert_eq!(before, t.fingerprint());
        let m = t.retry(bands);
        let ops: Vec<_> = m.commands.iter().map(|c| c[0] & 255).collect();
        if bands {
            assert_eq!(ops, [OP_FREE_POOL, OP_POOL, OP_WIN, OP_MAP]);
        } else {
            assert_eq!(ops, [OP_EVICT, OP_MAP]);
        }
        t.upload(&m, 0, 256);
    }
}

#[test]
fn config_changes_cancel_only_queued_views_and_survive_failure() {
    let mut t = Model::new();
    t.install(false);
    t.l.invalidate(SOURCE);
    let before = t.fingerprint();
    for event in 0..3 {
        let m = t.plan(true, CAMERA).unwrap();
        let generation = t.l.generation();
        assert!(!t.l.set_cap(t.l.cap.unwrap_or(0)));
        assert!(t.l.has_pending());
        assert!(match event {
            0 => t.l.set_cap(CAP / 2),
            1 => t.l.set_fixed_bytes(137),
            _ => t.l.set_gpu_limits(4096, 512),
        });
        if event == 1 {
            t.host.fixed = 137;
        }
        assert_ne!(generation, t.l.generation());
        assert!(!t.l.failed(m.seq));
        assert_eq!(before, t.fingerprint());
        t.host.check(&t.l);
    }
    let m = t.plan(true, CAMERA).unwrap();
    let old = t.host.clone();
    t.deliver(&m);
    assert!(!t.l.set_fixed_bytes(777));
    assert!(!t.l.set_cap(CAP));
    assert!(t.l.failed(m.seq));
    t.host = Host { fixed: 777, ..old };
    assert_eq!(t.l.cap_or(0), CAP);
    assert_eq!(before, t.fingerprint());
    t.host.check(&t.l);
    t.install(true);
}

#[test]
fn layer_commands_replace_evictions_and_context_loss_discards_everything() {
    let mut t = Model::new();
    t.install(false);
    t.l.invalidate(SOURCE);
    let queued = t.plan(true, CAMERA).unwrap();
    t.l.select_layer(true, &t.inputs, &[], None, false);
    assert!(!t.l.failed(queued.seq));
    assert_eq!(t.l.page_outbox, [PageCmd::ClearLayer]);
    t.l.select_layer(
        false,
        &t.inputs,
        std::slice::from_ref(&t.program),
        None,
        false,
    );
    let m = t.retry(false);
    assert_eq!(m.commands[0][0], OP_CLEAR_LAYER);
    t.upload(&m, 0, 256);
    let changed = Program::compile(&Expr::constant(3.)).unwrap();
    t.l.select_layer(false, &t.inputs, &[changed], None, false);
    assert_eq!(t.l.page_outbox, [PageCmd::DropPages]);
    let m = t.retry(false);
    assert_eq!(m.commands[0][0], OP_DROP_PAGES);
    // A tile event retires a delivered snapshot, even before a strip.
    assert!(!t.l.invalidate(SOURCE));
    assert!(!t.l.failed(m.seq));
    let pending = t.plan(true, CAMERA).unwrap();
    let generation = t.l.generation();
    assert!(t.l.clear());
    assert_ne!(generation, t.l.generation());
    assert!(!t.l.failed(pending.seq));
    assert!(t.l.page_outbox.is_empty());
    t.host = Host::default();
    t.host.check(&t.l);
    t.install(false);
}

#[test]
fn four_evictions_replay_once_or_are_subsumed_by_a_pool_release() {
    let mut t = Model::new();
    t.l.set_paged(true, 128);
    t.install(false);
    t.l.invalidate(SOURCE);
    let evictions = t.l.page_outbox.clone();
    assert_eq!(evictions.len(), 4);
    t.host.check(&t.l);
    t.l.prepare_band_camera();
    let band = t.plan(true, CAMERA).unwrap();
    assert_eq!(band.commands[0][0], OP_FREE_POOL);
    assert!(!band.commands.iter().any(|c| c[0] & 255 == OP_EVICT));
    t.l.delivered();
    assert!(t.l.failed(band.seq));
    assert_eq!(t.l.page_outbox, evictions);
    let m = t.retry(false);
    assert_eq!(
        m.commands[..4],
        evictions.iter().map(PageCmd::words).collect::<Vec<_>>()
    );
    t.upload(&m, 0, 171);
    t.upload(&m, 171, 256);
}

#[test]
fn warm_reuse_commits_completed_pages_and_retires_old_failure_ids() {
    for bands in [false, true] {
        let mut t = Model::new();
        t.install(bands);
        let generation = t.l.generation();
        let m = t.plan(bands, CAMERA).unwrap();
        assert_eq!(m.commands.len(), 1);
        assert_eq!(m.commands[0][0] & 255, OP_COMMIT);
        t.deliver(&m);
        let next = t.plan(bands, CAMERA).unwrap();
        assert!(next.commands.is_empty());
        assert!(!t.l.failed(m.seq));
        t.deliver(&next);
        t.l.rollback();
        assert_eq!(generation, t.l.generation());
        t.host.check(&t.l);
    }
}

#[test]
fn planning_overflow_keeps_a_delivered_manifests_rollback_snapshot() {
    for bands in [false, true] {
        let mut t = Model::new();
        t.install(bands);
        t.l.invalidate(SOURCE);
        let before = t.fingerprint();
        let m = t.plan(bands, CAMERA).unwrap();
        let old = t.host.clone();
        t.deliver(&m);
        // A re-plan that overflows (or bails) emits nothing and must not
        // retire the delivered manifest's snapshot.
        t.l.set_cap(1);
        for next in [false, true] {
            assert!(t.plan(next, CAMERA).is_err());
        }
        t.l.set_cap(CAP);
        assert!(
            t.l.failed(m.seq),
            "delivered snapshot survived the overflow"
        );
        t.host = old;
        assert_eq!(before, t.fingerprint());
        t.host.check(&t.l);
        // A successful plan does replace it.
        let m = t.plan(bands, CAMERA).unwrap();
        t.deliver(&m);
        let next = t.plan(!bands, CAMERA).unwrap();
        assert!(!t.l.failed(m.seq));
        t.l.rollback();
        assert!(!t.l.failed(next.seq));
    }
}

#[test]
fn commit_retires_a_delivered_commit_only_view() {
    for bands in [false, true] {
        let mut t = Model::new();
        t.install(bands);
        let m = t.plan(bands, CAMERA).unwrap();
        assert_eq!(m.commands.len(), 1);
        assert_eq!(m.commands[0][0] & 255, OP_COMMIT);
        t.deliver(&m);
        // The warm view's query completes without a single strip.
        t.l.commit();
        let generation = t.l.generation();
        assert!(
            !t.l.failed(m.seq),
            "a late failure for a finished view must not undo the ledger"
        );
        assert_eq!(generation, t.l.generation());
    }
}

/// A paged-ledger engine with one registered 256² source and a delivered
/// single view of it.
fn composite_engine(arena_bytes: usize) -> (crate::Engine, Vec<InputBinding>, Program) {
    let mut e = crate::Engine::new(crate::Config {
        arena_bytes,
        ..crate::Config::default()
    });
    e.set_ledger_residency(true);
    e.set_paged_native(true, 256);
    let source = SourceId(1);
    let ifd = rg_format::fixture::IfdMetaBuilder::new(256, 256)
        .tile_size(256, 256)
        .bbox([0., 0., 256., 256.])
        .offsets_and_counts(vec![4096], vec![256 * 256])
        .build();
    e.register_source_index(
        source,
        rg_format::fixture::CogIndexBuilder::from_ifd(ifd)
            .epsg(3857)
            .build(),
    );
    let program = Program::compile(&rg_expr::Expr::band(0)).unwrap();
    let inputs = vec![InputBinding::fixed(source, 0, 0)];
    (e, inputs, program)
}

fn submit_max(e: &mut crate::Engine, inputs: &[InputBinding], program: &Program) -> QueryId {
    e.submit_composite(
        vec![crate::MosaicScene {
            inputs: inputs.to_vec(),
            bounds: None,
        }],
        CAMERA,
        program.clone(),
        crate::CompositeOp::Max,
        false,
        false,
        None,
    )
}

#[test]
fn failed_composite_plan_leaves_published_view_and_composite_state_untouched() {
    let (mut e, inputs, program) = composite_engine(16);
    // The displayed view: an earlier composite over another source.
    let shown = vec![vec![InputBinding::fixed(SourceId(9), 0, 0)]];
    e.last_rendered = Some(crate::Rendered {
        overview: false,
        groups: shown.clone(),
        program: QueryProgram::Scalar(program.clone()),
        levels: shown.clone(),
        scene_programs: Vec::new(),
        scene_keys: Vec::new(),
    });
    e.composite_viewport = Some(CAMERA);
    e.composite_mask_only = true;
    e.composite_key_first = true;
    let q = submit_max(&mut e, &inputs, &program);
    // Until the new view publishes, readouts still see the displayed one.
    assert_eq!(e.last_rendered.as_ref().unwrap().groups, shown);
    // The combined grid is planned, then `simulate_min` fails on the 16-byte arena.
    assert!(matches!(
        e.poll(rg_core::WorkBudget::UNLIMITED),
        crate::Action::Failed {
            query,
            err: crate::ExecError::Plan(rg_plan::PlanError::BudgetInfeasible { .. }),
        } if query == q
    ));
    let rendered = e.last_rendered.as_ref().unwrap();
    assert_eq!((&rendered.groups, &rendered.levels), (&shown, &shown));
    assert!(
        e.composite_viewport
            .is_some_and(|c| c.bounds == CAMERA.bounds)
    );
    assert!(e.composite_mask_only && e.composite_key_first);
    assert!(!e.prefetch.combined_grid && !e.prefetch.native);
}

#[test]
fn successful_composite_plan_publishes_layers_levels_and_state_together() {
    let (mut e, inputs, program) = composite_engine(crate::Config::default().arena_bytes);
    e.composite_viewport = Some(CAMERA);
    e.composite_mask_only = true;
    let q = submit_max(&mut e, &inputs, &program);
    assert!(e.last_rendered.is_none(), "nothing published at submit");
    for _ in 0..8 {
        e.poll(rg_core::WorkBudget::UNLIMITED);
        if e.query.as_ref().is_some_and(|q| q.phase.run().is_some()) {
            break;
        }
    }
    assert_eq!(e.active_query_id(), Some(q));
    let rendered = e.last_rendered.as_ref().expect("published with the plan");
    assert_eq!(rendered.groups, vec![inputs.clone()]);
    assert_eq!(rendered.levels, vec![inputs.clone()]);
    assert!(matches!(rendered.program, QueryProgram::Composite { .. }));
    // Native combined grid: no viewport warp, Max is not mask-only.
    assert!(e.composite_viewport.is_none());
    assert!(!e.composite_mask_only);
    assert!(e.prefetch.combined_grid && e.prefetch.native);

    // A replaced source empties the scene that referenced it, in place.
    e.invalidate_source_state(inputs[0].source);
    let rendered = e.last_rendered.as_ref().unwrap();
    assert_eq!(
        (&rendered.groups, &rendered.levels),
        (&vec![vec![]], &vec![vec![]])
    );
    assert!(e.inspect_point_3857(128., 128.).is_none());
}

#[test]
fn source_invalidation_empties_only_the_groups_that_reference_it() {
    let (mut e, _, program) = composite_engine(crate::Config::default().arena_bytes);
    let group = |s| vec![InputBinding::fixed(SourceId(s), 0, 0)];
    e.last_rendered = Some(crate::Rendered {
        overview: false,
        groups: vec![group(1), group(2), group(3)],
        program: QueryProgram::Scalar(program),
        levels: vec![group(1), group(2), group(3)],
        scene_programs: Vec::new(),
        scene_keys: Vec::new(),
    });
    e.invalidate_source_state(SourceId(2));
    let rendered = e.last_rendered.as_ref().unwrap();
    // Scene indices stay aligned: only scene 1 is emptied.
    assert_eq!(rendered.groups, vec![group(1), vec![], group(3)]);
    assert_eq!(rendered.levels, vec![group(1), vec![], group(3)]);
}

#[test]
fn failed_calibrated_replacement_preserves_displayed_inspect_readout_and_cache() {
    // Enough arena to hold the resident block + readout cache.
    let (mut e, inputs, base) = composite_engine(256 * 256 + 1024);
    let key = rg_core::BlockKey {
        source: SourceId(1),
        ifd: 0,
        block_idx: 0,
    };
    let spec = rg_format::BlockSpec {
        width: 256,
        height: 256,
        sample_type: cogzilla_raster::SampleType::Uint8,
        layout: rg_format::SampleLayout::Interleaved { spp: 1 },
        zarr_codec: None,
        samples_per_pixel: 1,
        planar_config: cogzilla_codec::PlanarConfig::Chunky,
        compression: cogzilla_codec::Compression::None,
        predictor: cogzilla_codec::Predictor::None,
        byte_order: rg_core::ByteOrder::Little,
        photometric: 1,
        nodata: None,
    };
    let block = rg_format::DecodedBlock {
        spec,
        buf: vec![10u8; 256 * 256],
        stride: 256,
        height: 256,
        rows: 256,
    };
    let allocated_bytes = block.buf.len();
    let state = crate::BlockState::Settled {
        block,
        extent: crate::BlockExtent::Full,
        allocated_bytes,
    };
    e.arena.charge(allocated_bytes);
    e.blocks.insert(
        key,
        crate::CachedBlock {
            bytes_seen: allocated_bytes as u64,
            last_ingest: 0,
            state,
            generation: 0,
            last_touch: 0,
        },
    );
    let old_val = Program::compile(&rg_expr::Expr::add(
        rg_expr::Expr::band(0),
        rg_expr::Expr::constant(100.),
    ))
    .unwrap();
    let old_key = Program::compile(&rg_expr::Expr::constant(1.)).unwrap();
    e.last_rendered = Some(crate::Rendered {
        overview: false,
        groups: vec![inputs.clone()],
        program: QueryProgram::Composite {
            value: base.clone(),
            op: crate::CompositeOp::BestByKey {
                key_expr: base.clone(),
                maximize: true,
            },
        },
        levels: vec![inputs.clone()],
        scene_programs: vec![old_val],
        scene_keys: vec![old_key],
    });
    e.readout_cache.enabled = true;
    e.readout_cache.seed_pixel(&mut e.arena);
    assert_eq!(e.readout_cache.bytes, 6);
    assert_eq!(e.inspect_point_3857(128., 128.).unwrap().value, 110.);

    // Submit a replacement composite with different scene_programs / scene_keys
    // that will fail planning (`BudgetInfeasible` because the arena is tiny).
    let new_val = Program::compile(&rg_expr::Expr::add(
        rg_expr::Expr::band(0),
        rg_expr::Expr::constant(999.),
    ))
    .unwrap();
    let new_key = Program::compile(&rg_expr::Expr::constant(500.)).unwrap();
    let bad_inputs = vec![InputBinding::fixed(SourceId(1), 0, 99)];
    let q = e.submit_composite_calibrated(
        vec![crate::MosaicScene {
            inputs: bad_inputs,
            bounds: None,
        }],
        CAMERA,
        base.clone(),
        crate::CompositeOp::BestByKey {
            key_expr: base,
            maximize: true,
        },
        false,
        false,
        None,
        vec![new_val],
        vec![new_key],
    );
    // While pending, inspect readout and readout_cache still reflect the displayed view.
    assert_eq!(e.inspect_point_3857(128., 128.).unwrap().value, 110.);
    assert_eq!(e.readout_cache.bytes, 6);
    assert!(e.readout_cache.enabled);

    // Planning fails because band 99 does not exist on the 1-band source.
    assert!(matches!(
        e.poll(rg_core::WorkBudget::UNLIMITED),
        crate::Action::Failed { query, .. } if query == q
    ));
    // After failure, displayed view's calibration and readout cache remain untouched.
    assert_eq!(e.inspect_point_3857(128., 128.).unwrap().value, 110.);
    assert_eq!(e.readout_cache.bytes, 6);
    assert!(e.readout_cache.enabled);
}

#[test]
fn packed_source_withheld_manifest_defers_rendered_publish_until_verified() {
    const TIFF: &[u8] = include_bytes!("../../../../js/demo/fixtures/seam_3857.tif");
    const ETAG: &str = "\"pack-v1\"";

    let setup = || {
        let mut e = crate::Engine::new(crate::Config::default());
        e.set_ledger_residency(true);
        e.set_paged_native(true, 256);
        let packed = SourceId(7);
        assert_eq!(
            e.install_pack_snapshot(
                packed,
                [(0, TIFF.to_vec())],
                Some(ETAG.into()),
                TIFF.len() as u64,
                crate::IndexOrigin::Pack { pack_rev: [1; 16] },
                None,
                crate::PackTrust::Verified,
            ),
            crate::InstallStatus::Installed
        );
        let program = Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let shown = vec![vec![InputBinding::fixed(SourceId(99), 0, 0)]];
        e.last_rendered = Some(crate::Rendered {
            overview: false,
            groups: shown.clone(),
            program: QueryProgram::Scalar(program.clone()),
            levels: shown.clone(),
            scene_programs: Vec::new(),
            scene_keys: Vec::new(),
        });
        e.composite_mask_only = true;
        // Camera completely outside `seam_3857.tif` so `run.plan.blocks` is empty
        // and the packed source must be verified via an identity fetch before
        // releasing the manifest.
        let offscreen = Camera3857 {
            bounds: [-9_000_000., -9_000_000., -8_999_000., -8_999_000.],
            width: 256,
            height: 256,
        };
        let q = e.submit_native_camera(
            vec![InputBinding::auto(packed, 0)],
            offscreen,
            program,
            Vec::new(),
        );
        // Poll until the identity verification fetch is issued.
        let (fetch_id, fetch_len) = loop {
            match e.poll(rg_core::WorkBudget::UNLIMITED) {
                crate::Action::Yield => continue,
                crate::Action::Fetch {
                    id, source, len, ..
                } if source == packed => break (id, len),
                other => panic!("expected identity fetch before manifest, got {other:?}"),
            }
        };
        (e, q, packed, shown, fetch_id, fetch_len)
    };

    // Case 1: While verification is pending, and if verification fails, displayed view is untouched.
    let (mut e, q, _, shown, fetch_id, _) = setup();
    assert_eq!(e.last_rendered.as_ref().unwrap().groups, shown);
    assert!(e.composite_mask_only);
    e.fetch_end(fetch_id, Err("network error".into()));
    assert!(matches!(
        e.poll(rg_core::WorkBudget::UNLIMITED),
        crate::Action::Failed { query, .. } if query == q
    ));
    assert_eq!(e.last_rendered.as_ref().unwrap().groups, shown);
    assert!(e.composite_mask_only);

    // Case 2: Once verification passes, the withheld manifest releases and `last_rendered` updates.
    let (mut e, q, packed, shown, fetch_id, fetch_len) = setup();
    assert_eq!(e.last_rendered.as_ref().unwrap().groups, shown);
    let len = fetch_len.min(TIFF.len() as u64);
    e.response_begin(
        fetch_id,
        &crate::ResponseMeta {
            status: 206,
            content_range_start: Some(0),
            content_range_end_inclusive: Some(len - 1),
            content_length: Some(len),
            complete_length: Some(TIFF.len() as u64),
            validator: Some(ETAG.into()),
        },
    )
    .unwrap();
    e.ingest_bytes(fetch_id, &TIFF[..len as usize]).unwrap();
    e.fetch_end(fetch_id, Ok(()));
    let mut saw_manifest = false;
    for _ in 0..8 {
        match e.poll(rg_core::WorkBudget::UNLIMITED) {
            crate::Action::NativeView(_) | crate::Action::GpuLayer(_) => {
                saw_manifest = true;
                break;
            }
            crate::Action::Yield => {}
            other => panic!("unexpected action after verification: {other:?}"),
        }
    }
    assert!(
        saw_manifest,
        "withheld manifest should release once verified"
    );
    assert_eq!(e.active_query_id(), Some(q));
    assert_eq!(
        e.last_rendered.as_ref().unwrap().groups,
        vec![vec![InputBinding::auto(packed, 0)]]
    );
    assert!(!e.composite_mask_only);
}

#[test]
fn source_cache_pins_pages_across_manifest_rollback() {
    for bands in [false, true] {
        let mut t = Model::new();
        t.install(bands);
        let mut e = crate::Engine::new(crate::Config::default());
        e.register_source_index(SOURCE, t.sources.index(SOURCE).unwrap().clone());
        e.cfg.source_cache_entries = 0;
        t.plan(!bands, CAMERA).unwrap();
        e.residency = t.l;
        e.trim_source_cache();
        assert!(e.has_source_metadata(SOURCE));
        e.residency.rollback();
        e.trim_source_cache();
        assert!(e.has_source_metadata(SOURCE));
        e.residency.clear();
        e.trim_source_cache();
        assert!(!e.has_source_metadata(SOURCE));
    }
}
