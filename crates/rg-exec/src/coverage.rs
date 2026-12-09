//! Validity cache for mosaic textures; the frontier itself lives in `rg-mosaic`.
use crate::cache::{Budget, Limits, TileCache};
use rg_core::{Rect, SourceId, TileCoord};
use rg_expr::Program;
use rg_plan::InputBinding;

/// Invalid-texel bounds of fully streamed mosaic textures, per binding group
/// and expression. A later query reads them for textures the host still has
/// resident, so warm upper scenes keep certifying the tiles they hide.
/// Both layers and their tiles are evicted least recently used first.
pub(super) struct ValidityCache(TileCache<Option<Rect>>);

const VALIDITY_LAYERS: usize = 16;
const VALIDITY_TILES: usize = 1 << 14;

impl Default for ValidityCache {
    fn default() -> Self {
        Self(TileCache::new(Limits {
            budget: Budget::PerLayer(VALIDITY_TILES),
            max_layers: VALIDITY_LAYERS,
            // Fixed-size records: the budget counts tiles.
            tile_weight: |_| 1,
            layer_weight: |_| 0,
        }))
    }
}

impl ValidityCache {
    pub fn get(
        &mut self,
        inputs: &[InputBinding],
        program: &Program,
        key: TileCoord,
    ) -> Option<Option<Rect>> {
        let layer = self.0.find(inputs, program, &())?;
        self.0.lookup((layer, key))
    }

    pub fn insert(
        &mut self,
        inputs: &[InputBinding],
        program: &Program,
        key: TileCoord,
        invalid: Option<Rect>,
    ) {
        let layer = self.0.intern(inputs, program, ());
        self.0.insert((layer, key), invalid);
    }

    pub fn invalidate(&mut self, source: SourceId) {
        self.0.invalidate(source);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::UnitTable;
    use rg_core::{BlockKey, UnitId, r32ui};
    use rg_mosaic::{Host, MosaicFrontier, OverlapDag, UnprimedFrontier};
    use rg_plan::Plan;
    use rg_plan::{
        Camera3857, MeshLevel, MeshVertex, NativeOutput, NativeTileSpec, PlanKind, PlannedUnit,
        TileMesh, UnitKind,
    };
    use std::collections::{BTreeMap, BTreeSet};
    use std::ops::Range;
    use std::sync::Arc;

    /// Construct and preload in one step, as the engine does.
    fn primed(
        dag: impl Into<Arc<OverlapDag>>,
        plan: &Plan,
        pinned: impl Fn(usize) -> bool,
        known: impl Fn(usize) -> Option<Option<Rect>>,
        coarse_units: usize,
    ) -> Option<MosaicFrontier> {
        primed_resumed(
            dag,
            plan,
            pinned,
            known,
            |_| false,
            Host::default(),
            coarse_units,
        )
    }

    fn primed_resumed(
        dag: impl Into<Arc<OverlapDag>>,
        plan: &Plan,
        pinned: impl Fn(usize) -> bool,
        known: impl Fn(usize) -> Option<Option<Rect>>,
        is_resumed: impl Fn(usize) -> bool,
        host: Host<'_>,
        coarse_units: usize,
    ) -> Option<MosaicFrontier> {
        UnprimedFrontier::new_with_resumed(dag, plan, pinned, known, is_resumed, host, coarse_units)
            .map(|u| u.preload(plan, &UnitTable::for_plan(plan, false, 0)).0)
    }

    const VALID: [u8; 4] = r32ui::encode(0.).to_le_bytes();

    // Lower tiles 0 and 1 lie entirely inside the top image. Tile 2 protrudes
    // west; tile 3 ends at the top image's edge and needs its filter gutter.
    fn fixture(top_level: MeshLevel, lower_level: MeshLevel) -> (Option<MosaicFrontier>, Plan) {
        make_fixture(top_level, lower_level, false)
    }
    fn make_fixture(
        top_level: MeshLevel,
        lower_level: MeshLevel,
        congruent: bool,
    ) -> (Option<MosaicFrontier>, Plan) {
        let (dag, plan) = make_dag(top_level, lower_level, congruent);
        (
            dag.and_then(|d| primed(d, &plan, |_| false, |_| None, 0)),
            plan,
        )
    }

    fn make_dag(
        top_level: MeshLevel,
        lower_level: MeshLevel,
        congruent: bool,
    ) -> (Option<OverlapDag>, Plan) {
        let mut rects = [
            [28., 28., 38., 38.],
            [58., 58., 68., 68.],
            [8., 28., 30., 38.],
            [20., 58., 30., 68.],
            [20., 20., 84., 84.],
        ];
        if congruent {
            rects[0] = rects[4];
        }
        let mut tiles = vec![];
        let mut plan = Plan {
            window: Rect::new(0, 0, 100, 100),
            units: vec![],
            blocks: BTreeMap::new(),
            block_to_units: BTreeMap::new(),
            kind: PlanKind::Native,
        };
        for (id, [x, y, right, top]) in rects.into_iter().enumerate() {
            let (w, h) = (right - x, top - y);
            let tile = NativeTileSpec {
                tile_id: id as u32,
                primary_ifd: 0,
                tx: 0,
                ty: 0,
                valid_rect: Rect::new(0, 0, w as u32, h as u32),
            };
            let vertex = |p: [f64; 2], px: [f64; 2]| MeshVertex {
                off_hi: p.map(|v| v as f32),
                off_lo: [0.; 2],
                px: px.map(|v| v as f32),
            };
            tiles.push(TileMesh::from_parts(
                tile,
                if id == 4 { top_level } else { lower_level },
                [0.; 2],
                vec![
                    vertex([x, y], [0., 0.]),
                    vertex([right, y], [w, 0.]),
                    vertex([right, top], [w, h]),
                    vertex([x, top], [0., h]),
                ],
                vec![0, 1, 2, 0, 2, 3],
            ));
            let rows = if id == 4 {
                32
            } else {
                tile.valid_rect.height()
            };
            for row in (0..tile.valid_rect.height()).step_by(rows as usize) {
                let i = plan.units.len();
                plan.units.push(PlannedUnit {
                    id: UnitId(i as u32),
                    order_idx: i,
                    output_rect: Rect::new(0, row, w as u32, row + rows),
                    deps: vec![],
                    kind: UnitKind::Native {
                        tile,
                        output: NativeOutput::Display,
                    },
                });
            }
        }
        let dag = OverlapDag::build(
            &tiles,
            &[0, 0, 0, 0, 1],
            Camera3857 {
                bounds: [0., 0., 100., 100.],
                width: 100,
                height: 100,
            },
        );
        (dag, plan)
    }

    fn finish_top(f: &mut MosaicFrontier, plan: &Plan, pinhole: bool) -> Vec<Range<usize>> {
        let mut skipped = vec![];
        let mut table = UnitTable::for_plan(plan, false, 0);
        for (i, unit) in plan.units[4..].iter().enumerate() {
            table.force(4 + i, crate::query::UnitState::Done);
            let mut data = VALID.repeat(64 * 32);
            if i == 0 && pinhole {
                let pixel = (12 * 64 + 12) * 4;
                data[pixel..pixel + 4].fill(0);
            }
            skipped.extend(f.observe(4, unit.output_rect, &data, plan, &table));

            if i == 0 {
                assert!(!f.ready_set().contains(&0) && !f.ready_set().contains(&1));
            }
        }
        skipped
    }

    #[test]
    fn interleaved_tile_units_select_the_standard_scheduler() {
        let (frontier, mut plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        // Move the first upper strip before tile 3, retaining valid unit indices.
        plan.units.swap(3, 4);
        for (idx, u) in plan.units.iter_mut().enumerate() {
            u.order_idx = idx;
            u.id = UnitId(idx as u32);
        }
        assert!(
            primed(
                frontier.unwrap().dag().clone(),
                &plan,
                |_| false,
                |_| None,
                0
            )
            .is_none()
        );
    }

    #[test]
    fn one_dag_serves_independent_frontiers() {
        let (dag, plan) = make_dag(MeshLevel::Fine, MeshLevel::Fine, false);
        let dag = Arc::new(dag.unwrap());
        let in_degrees: Vec<_> = (0..5).map(|t| dag.in_degree(t)).collect();
        let successors = dag.successors(4).to_vec();
        // Pinning releases tile 1 in the first query only.
        let new = |pinned: Option<usize>| {
            primed(dag.clone(), &plan, |t| Some(t) == pinned, |_| None, 0).unwrap()
        };
        let mut pinned = new(Some(1));
        let mut first = new(None);
        assert!(pinned.ready_set().contains(&1));
        assert_eq!(finish_top(&mut first, &plan, false), vec![0..1, 1..2]);
        let mut table = UnitTable::for_plan(&plan, false, 0);
        let skipped: Vec<_> = plan.units[4..]
            .iter()
            .enumerate()
            .flat_map(|(i, u)| {
                table.force(4 + i, crate::query::UnitState::Done);
                let data = VALID.repeat(u.output_rect.area() as usize);
                pinned.observe(4, u.output_rect, &data, &plan, &table)
            })
            .collect();
        assert_eq!(skipped, [0..1]);
        // Neither finished query consumed the shared graph.
        let mut second = new(None);
        assert_eq!(second.ready_set(), BTreeSet::from([2, 3, 4, 5]));
        assert_eq!(finish_top(&mut second, &plan, false), vec![0..1, 1..2]);
        assert_eq!(
            (0..5).map(|t| dag.in_degree(t)).collect::<Vec<_>>(),
            in_degrees
        );
        assert_eq!(dag.successors(4), successors);
    }

    #[test]
    fn one_invalid_texel_preserves_its_lower_tile() {
        let (frontier, plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let mut f = frontier.unwrap();
        assert_eq!(finish_top(&mut f, &plan, true), vec![1..2]);
        assert!(f.ready_set().contains(&0));
    }

    #[test]
    fn protrusion_and_gutter_stream_immediately_and_order_is_repeatable() {
        for _ in 0..3 {
            let (frontier, plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
            let mut f = frontier.unwrap();
            assert_eq!(f.ready_set(), BTreeSet::from([2, 3, 4, 5]));
            assert_eq!(finish_top(&mut f, &plan, false), vec![0..1, 1..2]);
        }
    }

    #[test]
    fn coarse_tiles_certify_only_coarse_tiles() {
        // No coarse tile waits on a fine one, and no coarse data hides a fine tile.
        let (coarse, fine) = (MeshLevel::Underlay, MeshLevel::Fine);
        for (top, lower, congruent) in [
            (coarse, fine, false),
            (fine, coarse, false),
            (coarse, fine, true),
            (fine, coarse, true),
        ] {
            assert!(make_fixture(top, lower, congruent).0.is_none());
        }
        // Coarse over coarse cancels exactly like fine over fine when the host
        // acknowledged its drops (and dropped nothing).
        for _ in 0..2 {
            let (frontier, plan) = fixture(coarse, coarse);
            let mut f = frontier.unwrap();
            assert_eq!(f.ready_set(), BTreeSet::from([2, 3, 4, 5]));
            assert_eq!(finish_top(&mut f, &plan, false), vec![0..1, 1..2]);
        }
        let (frontier, plan) = fixture(coarse, coarse);
        let mut f = frontier.unwrap();
        assert_eq!(finish_top(&mut f, &plan, true), vec![1..2]);
        assert!(f.ready_set().contains(&0));
    }

    #[test]
    fn a_coarse_screen_grid_cancellation_needs_the_floor_and_spares_a_certified_preview() {
        let coarse = MeshLevel::Underlay;
        let frontier = |congruent, coarse_preview| {
            let (Some(dag), plan) = make_dag(coarse, coarse, congruent) else {
                panic!("overlapping coarse tiles build a DAG");
            };
            let host = Host {
                coarse_preview,
                ..Host::default()
            };
            primed_resumed(dag, &plan, |_| false, |_| None, |_| false, host, 0)
        };
        // Without a certified coarse preview, coarse tiles 1-3 may be
        // cancelled through the padded screen grid: the host holds the floor.
        let f = frontier(false, false).unwrap();
        assert!((1..4).any(|t| f.dag().screen_edge(t) && f.streams(t)));
        assert!(f.needs_draw_floor());
        // A certified preview is drawn below that floor, so its coarse tiles
        // never take the screen path: nothing waits on streamed coverage.
        assert!(frontier(false, true).is_none());
        // Exact coarse witnesses hold at any drawable size and keep the
        // preview: the congruent tile still waits, the others stream.
        let mut f = frontier(true, true).unwrap();
        assert!(!f.dag().exact(0).is_empty() && f.remaining()[0] > 0);
        assert!(!f.needs_draw_floor());
        assert_eq!(f.ready_set(), BTreeSet::from([1, 2, 3, 4, 5]));
        let (_, plan) = make_dag(coarse, coarse, true);
        let mut table = UnitTable::for_plan(&plan, false, 0);
        let mut skipped = vec![];
        for (i, u) in plan.units[4..].iter().enumerate() {
            table.force(4 + i, crate::query::UnitState::Done);
            skipped.extend(f.observe(4, u.output_rect, &VALID.repeat(64 * 32), &plan, &table));
        }
        assert_eq!(skipped, vec![0..1]);
    }

    /// One tile per painter scene with a 32-texel texture, each streamed as
    /// one unit in painter order: every tile `[20, 84]²` (bit-identical
    /// meshes: exact witnesses), or, `nested`, scene k's tile `50 ± (8 + 8k)`
    /// (each covers the lower ones only through the padded screen grid).
    fn congruent_stack(level: MeshLevel, scenes: usize) -> (OverlapDag, Plan) {
        stack(level, scenes, false)
    }

    fn stack(level: MeshLevel, scenes: usize, nested: bool) -> (OverlapDag, Plan) {
        let rects: Vec<_> = (0..scenes)
            .map(|id| {
                if nested {
                    let half = 8. + 8. * id as f32;
                    [50. - half, 50. - half, 50. + half, 50. + half]
                } else {
                    [20., 20., 84., 84.]
                }
            })
            .collect();
        stack_rects(level, &rects)
    }

    /// Scene k's tile spans `rects[k]` (`[x0, y0, x1, y1]`).
    fn stack_rects(level: MeshLevel, rects: &[[f32; 4]]) -> (OverlapDag, Plan) {
        let mut tiles = vec![];
        let mut plan = Plan {
            window: Rect::new(0, 0, 100, 100),
            units: vec![],
            blocks: BTreeMap::new(),
            block_to_units: BTreeMap::new(),
            kind: PlanKind::Native,
        };
        let vertex = |p: [f32; 2], px: [f32; 2]| MeshVertex {
            off_hi: p,
            off_lo: [0.; 2],
            px,
        };
        for (id, &[x0, y0, x1, y1]) in rects.iter().enumerate() {
            let tile = NativeTileSpec {
                tile_id: id as u32,
                primary_ifd: 1,
                tx: 0,
                ty: 0,
                valid_rect: Rect::new(0, 0, 32, 32),
            };
            tiles.push(TileMesh::from_parts(
                tile,
                level,
                [0.; 2],
                vec![
                    vertex([x0, y0], [0., 0.]),
                    vertex([x1, y0], [32., 0.]),
                    vertex([x1, y1], [32., 32.]),
                    vertex([x0, y1], [0., 32.]),
                ],
                vec![0, 1, 2, 0, 2, 3],
            ));
            plan.units.push(PlannedUnit {
                id: UnitId(id as u32),
                order_idx: id,
                output_rect: Rect::new(0, 0, 32, 32),
                deps: vec![],
                kind: UnitKind::Native {
                    tile,
                    output: NativeOutput::Display,
                },
            });
        }
        let scenes: Vec<_> = (0..rects.len()).collect();
        let camera = Camera3857 {
            bounds: [0., 0., 100., 100.],
            width: 100,
            height: 100,
        };
        (OverlapDag::build(&tiles, &scenes, camera).unwrap(), plan)
    }

    fn stack_frontier(scenes: usize, dropped: &[u32]) -> (Option<MosaicFrontier>, Plan) {
        let (dag, plan) = congruent_stack(MeshLevel::Underlay, scenes);
        let host = Host {
            dropped,
            coarse_preview: true,
            drops_unreported: false,
        };
        let f = primed_resumed(dag, &plan, |_| false, |_| None, |_| false, host, 0);
        (f, plan)
    }

    /// Execute stack unit `t` (one whole tile) and observe it.
    fn stream(
        f: &mut MosaicFrontier,
        table: &mut UnitTable,
        t: usize,
        plan: &Plan,
    ) -> Vec<Range<usize>> {
        table.force(t, crate::query::UnitState::Done);
        let mut skipped = f.observe(
            t,
            Rect::new(0, 0, 32, 32),
            &VALID.repeat(32 * 32),
            plan,
            table,
        );
        skipped.sort_by_key(|r| r.start);
        skipped
    }

    #[test]
    fn a_silent_host_gets_no_coarse_witnesses() {
        // A host that never acknowledged its drops may have skipped the top
        // tile: no coarse tile waits on, or is cancelled by, another.
        let (dag, plan) = congruent_stack(MeshLevel::Underlay, 3);
        let host = Host {
            coarse_preview: true,
            drops_unreported: true,
            ..Host::default()
        };
        let f = primed_resumed(dag, &plan, |_| false, |_| None, |_| false, host, 0);
        assert!(f.is_none(), "nothing waits: the standard scheduler runs");
        // Acknowledged (even with no drops), the same stack defers.
        let mut f = stack_frontier(3, &[]).0.unwrap();
        assert_ne!(f.ready_set(), BTreeSet::from([0, 1, 2]));
    }

    #[test]
    fn a_coarse_tile_dropped_before_the_dag_never_witnesses() {
        // No drop: the top coarse tile cancels both lower coarse tiles.
        let (f, plan) = stack_frontier(3, &[]);
        let mut f = f.unwrap();
        let mut table = UnitTable::for_plan(&plan, false, 0);
        assert_eq!(f.ready_set(), BTreeSet::from([2]));
        assert_eq!(stream(&mut f, &mut table, 2, &plan), vec![0..1, 1..2]);
        // Two scenes, top dropped: the lower tile waits on nothing.
        assert!(stack_frontier(2, &[1]).0.is_none());
        // Three scenes, top dropped: the middle tile's only witness is gone,
        // so it streams at once; the bottom one waits on the middle, which is
        // drawn, and never on the dropped top tile.
        let (f, plan) = stack_frontier(3, &[2, 2, 99]);
        let mut f = f.unwrap();
        let mut table = UnitTable::for_plan(&plan, false, 0);
        assert_eq!(f.ready_set(), BTreeSet::from([1, 2]));
        assert!(stream(&mut f, &mut table, 2, &plan).is_empty());
        assert!(
            !f.ready_set().contains(&0),
            "the dropped tile neither cancels nor releases"
        );
        assert_eq!(stream(&mut f, &mut table, 1, &plan), vec![0..1]);
        // Its validity is still the data's own.
        assert_eq!(f.completed(2, &table).map(|c| c.2), Some(None));
    }

    #[test]
    fn a_coarse_tile_dropped_after_the_dag_releases_its_waiting_tiles() {
        let (f, plan) = stack_frontier(2, &[]);
        let mut f = f.unwrap();
        let mut table = UnitTable::for_plan(&plan, false, 0);
        assert!(!f.ready_set().contains(&0));
        assert!(f.drop_tiles(&[1], &plan, &table).is_empty());
        assert!(f.ready_set().contains(&0), "released for fetching");
        // Repeated and unknown reports change nothing; the dropped tile's
        // own data cancels nothing.
        assert!(f.drop_tiles(&[1, 7], &plan, &table).is_empty());
        assert!(stream(&mut f, &mut table, 1, &plan).is_empty());
        assert!(f.cancelled_tiles().is_empty());

        // Screen-grid edges (coarse preview not certified): a host that
        // reports late, after the top tile's first strip already cancelled
        // tile 0. That cancellation is final; the valid cells are revoked, so
        // tile 1 (under the second strip) is released exactly once instead.
        let (frontier, plan) = make_fixture(MeshLevel::Underlay, MeshLevel::Underlay, false);
        let mut f = frontier.unwrap();
        let mut table = UnitTable::for_plan(&plan, false, 0);
        let strip = |i: usize| (plan.units[4 + i].output_rect, VALID.repeat(64 * 32));
        let (r, data) = strip(0);
        table.force(4, crate::query::UnitState::Done);
        assert_eq!(f.observe(4, r, &data, &plan, &table), vec![0..1]);
        assert!(!f.ready_set().contains(&1));
        assert!(f.drop_tiles(&[4], &plan, &table).is_empty());
        assert!(f.ready_set().contains(&1));
        assert!(f.remaining().iter().all(|&n| n == 0));
        let (r, data) = strip(1);
        table.force(5, crate::query::UnitState::Done);
        assert!(
            f.observe(4, r, &data, &plan, &table).is_empty(),
            "no cancellation by a dropped tile"
        );
        assert_eq!(f.cancelled_tiles(), BTreeSet::from([0]));
        assert!(!f.needs_draw_floor());
    }

    #[test]
    fn a_dropped_tile_cancelled_later_resolves_its_lower_tiles_once() {
        // Screen-grid edges only (preview not certified): every edge counts.
        let (dag, plan) = stack(MeshLevel::Underlay, 4, true);
        assert!((0..3).all(|t| dag.screen_edge(t)));
        let mut f = primed_resumed(
            dag,
            &plan,
            |_| false,
            |_| None,
            |_| false,
            Host::default(),
            0,
        )
        .unwrap();
        let mut table = UnitTable::for_plan(&plan, false, 0);
        assert_eq!(f.remaining(), [3, 2, 1, 0]);
        // Tile 2 is dropped before it streams: its lower tiles' counts drop
        // once now, and it still waits on tile 3 as a target. Tile 3 then
        // cancels tiles 0, 1 and 2; tile 2's cancellation must not resolve
        // tiles 0 and 1 a second time.
        assert!(f.drop_tiles(&[2], &plan, &table).is_empty());
        assert_eq!(f.remaining(), [2, 1, 1, 0]);
        assert!(!f.ready_set().contains(&2));
        assert_eq!(stream(&mut f, &mut table, 3, &plan), vec![0..1, 1..2, 2..3]);
        assert!(f.remaining().iter().all(|&n| n == 0));

        // L (scene 0) is covered by M (1) and X (2) together; T (3) covers
        // all of M but only part of L. M is dropped, then T cancels it: L
        // must keep waiting for X rather than be released by a second count.
        let rects = [
            [30., 30., 50., 50.],
            [20., 20., 42., 60.],
            [38., 20., 70., 60.],
            [14., 14., 46., 66.],
        ];
        for at_creation in [false, true] {
            let (dag, plan) = stack_rects(MeshLevel::Underlay, &rects);
            assert_eq!(dag.in_degree(0), 3);
            let host = Host {
                dropped: if at_creation { &[1] } else { &[] },
                ..Host::default()
            };
            let mut f =
                primed_resumed(dag, &plan, |_| false, |_| None, |_| false, host, 0).unwrap();
            let mut table = UnitTable::for_plan(&plan, false, 0);
            if !at_creation {
                assert!(f.drop_tiles(&[1], &plan, &table).is_empty());
            }
            assert_eq!(f.remaining()[0], 2);
            assert_eq!(stream(&mut f, &mut table, 3, &plan), vec![1..2]);
            assert_eq!(f.remaining()[0], 1, "M's cancellation resolved L twice");
            assert!(!f.ready_set().contains(&0));
            assert_eq!(stream(&mut f, &mut table, 2, &plan), vec![0..1]);
        }
    }

    #[test]
    fn an_upper_overview_hole_releases_a_waiting_tile_before_fine_data() {
        let camera = Camera3857 {
            bounds: [0., 0., 100., 100.],
            width: 100,
            height: 100,
        };
        // (level, scene, world rect, texture size) in painter order.
        let tiles = [
            (MeshLevel::Fine, 0, [28., 28., 38., 38.], 10.),
            (MeshLevel::Underlay, 1, [20., 20., 84., 84.], 32.),
            (MeshLevel::Fine, 1, [20., 20., 84., 84.], 64.),
        ];
        // Execution order: the coarse stage (the overview) first.
        let order = [1, 0, 2];
        let run = |hole: bool| {
            let mut meshes = vec![];
            let mut plan = Plan {
                window: Rect::new(0, 0, 100, 100),
                units: vec![],
                blocks: BTreeMap::new(),
                block_to_units: BTreeMap::new(),
                kind: PlanKind::Native,
            };
            for (id, (level, _, [x, y, r, t], n)) in tiles.into_iter().enumerate() {
                let tile = NativeTileSpec {
                    tile_id: id as u32,
                    primary_ifd: u16::from(level == MeshLevel::Underlay),
                    tx: 0,
                    ty: 0,
                    valid_rect: Rect::new(0, 0, n as u32, n as u32),
                };
                let vertex = |p: [f64; 2], px: [f64; 2]| MeshVertex {
                    off_hi: p.map(|v| v as f32),
                    off_lo: [0.; 2],
                    px: px.map(|v| v as f32),
                };
                meshes.push(TileMesh::from_parts(
                    tile,
                    level,
                    [0.; 2],
                    vec![
                        vertex([x, y], [0., 0.]),
                        vertex([r, y], [n, 0.]),
                        vertex([r, t], [n, n]),
                        vertex([x, t], [0., n]),
                    ],
                    vec![0, 1, 2, 0, 2, 3],
                ));
            }
            for (idx, &t) in order.iter().enumerate() {
                let tile = meshes[t].tile;
                plan.units.push(PlannedUnit {
                    id: UnitId(idx as u32),
                    order_idx: idx,
                    output_rect: Rect::new(0, 0, tile.valid_rect.width(), tile.valid_rect.height()),
                    deps: vec![],
                    kind: UnitKind::Native {
                        tile,
                        output: NativeOutput::Display,
                    },
                });
            }
            let scenes = tiles.map(|t| t.1);
            let dag = OverlapDag::build(&meshes, &scenes, camera).unwrap();
            let mut f = primed(dag, &plan, |_| false, |_| None, 1).unwrap();
            assert!(!f.ready_set().contains(&1));
            let mut data = VALID.repeat(32 * 32);
            if hole {
                // Overview texels 3..6 cover world 26..40, around the lower tile.
                for y in 3..6 {
                    for x in 3..6 {
                        data[(y * 32 + x) * 4..][..4].fill(0);
                    }
                }
            }
            let mut table = UnitTable::for_plan(&plan, false, 0);
            table.force(0, crate::query::UnitState::Done);
            assert!(
                f.observe(1, Rect::new(0, 0, 32, 32), &data, &plan, &table)
                    .is_empty()
            );
            f.ready_set().contains(&1)
        };
        assert!(run(true));
        assert!(!run(false));
    }

    #[test]
    fn congruent_border_pinhole_releases_the_lower_before_response_end() {
        for (x, y) in [(0, 0), (63, 0), (0, 63), (63, 63)] {
            let (frontier, plan) = make_fixture(MeshLevel::Fine, MeshLevel::Fine, true);
            let mut f = frontier.unwrap();
            assert!(!f.dag().exact(0).is_empty() && !f.ready_set().contains(&0));
            let mut table = UnitTable::for_plan(&plan, false, 0);
            for (i, unit) in plan.units[4..].iter().enumerate() {
                table.force(4 + i, crate::query::UnitState::Done);
                let r = unit.output_rect;
                let mut data = VALID.repeat(r.area() as usize);
                if (r.y0..r.y1).contains(&y) {
                    let i = ((y - r.y0) * r.width() + x) as usize * 4;
                    data[i..i + 4].fill(0);
                }
                let skipped = f.observe(4, r, &data, &plan, &table);
                assert!(!skipped.iter().any(|s| s.contains(&0)));
                assert_eq!(f.ready_set().contains(&0), y < r.y1);
            }
        }
    }

    #[test]
    fn resumed_prefix_tile_never_cancels_lower_or_publishes_validity() {
        // Upper tile 4 has a retained host prefix (unobserved in this query)
        // and streams only its suffix. Even if every suffix pixel is valid the
        // prefix may hold nodata, so tile 4 must never cancel lower tiles 0/1
        // and must never publish a completed validity certificate.
        for exact in [false, true] {
            let (Some(dag), plan) = make_dag(MeshLevel::Fine, MeshLevel::Fine, exact) else {
                panic!("expected dag");
            };
            let unprimed = UnprimedFrontier::new_with_resumed(
                dag,
                &plan,
                |_| false,
                |_| None,
                |t| t == 4,
                Host::default(),
                0,
            )
            .expect("frontier");
            let mut table = UnitTable::for_plan(&plan, false, 0);
            let (mut f, released) = unprimed.preload(&plan, &table);
            assert!(released.is_empty());
            for (i, unit) in plan.units[4..].iter().enumerate() {
                table.force(4 + i, crate::query::UnitState::Done);
                let r = unit.output_rect;
                let data = VALID.repeat(r.area() as usize);
                let skipped = f.observe(4, r, &data, &plan, &table);
                assert!(
                    skipped.is_empty(),
                    "resumed upper tile must not cancel lower tiles (exact={exact})"
                );
            }
            assert!(
                f.completed(4, &table).is_none(),
                "resumed upper tile must not publish a validity certificate (exact={exact})"
            );
            let ready = f.ready_set();
            for lower in [0, 1] {
                assert!(
                    ready.contains(&lower),
                    "lower tile {lower} must be released after the resumed upper (exact={exact})"
                );
            }
        }
    }

    #[test]
    fn partial_shared_edge_at_t_junction_is_not_a_witness() {
        let (frontier, _) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let mut f = frontier.unwrap();
        // Tile 3 meets the middle of the upper west edge, with different endpoints.
        assert!(f.dag().exact(3).is_empty());
        assert!(f.ready_set().contains(&3));
        assert!(!f.dag().successors(4).contains(&3));
    }

    fn make_histogram_only(units: &mut [PlannedUnit]) {
        for unit in units {
            let UnitKind::Native { output, .. } = &mut unit.kind else {
                panic!("fixture units are native");
            };
            *output = NativeOutput::HistogramOnly;
        }
    }

    #[test]
    fn pinned_analytics_tiles_and_histogram_only_units_never_wait() {
        let fine = MeshLevel::Fine;
        let (dag, mut plan) = make_dag(fine, fine, false);
        // Tile 1 still counts for analytics. It must run immediately.
        let mut f = primed(dag.unwrap(), &plan, |t| t == 1, |_| None, 0).unwrap();
        assert!(f.ready_set().contains(&1) && !f.ready_set().contains(&0));
        // A resident upper texture streams no validity: tiles under it wait on nothing.
        make_histogram_only(&mut plan.units[4..]);
        let (dag, _) = make_dag(fine, fine, false);
        assert!(primed(dag.unwrap(), &plan, |_| false, |_| None, 0).is_none());
    }

    #[test]
    fn recorded_validity_of_a_resident_upper_cancels_before_any_fetch() {
        let fine = MeshLevel::Fine;
        let (_, mut plan) = make_dag(fine, fine, false);
        // The top texture is resident: it only feeds analytics in this query.
        make_histogram_only(&mut plan.units[4..]);
        let (dag, _) = make_dag(fine, fine, false);
        let known = |t| (t == 4).then_some(None);
        let unprimed = UnprimedFrontier::new(dag.unwrap(), &plan, |_| false, known, 0).unwrap();
        let (mut f, released) = unprimed.preload(&plan, &UnitTable::for_plan(&plan, false, 0));
        assert!(!f.ready_set().contains(&0) && !f.ready_set().contains(&1));
        assert_eq!(released, vec![1..2, 0..1]);
        assert_eq!(f.completed(4, &UnitTable::for_plan(&plan, false, 0)), None);
        // A pinhole recorded in the resident texture keeps its lower tile.
        let (dag, _) = make_dag(fine, fine, false);
        let known = |t| (t == 4).then_some(Some(Rect::new(12, 12, 13, 13)));
        let unprimed = UnprimedFrontier::new(dag.unwrap(), &plan, |_| false, known, 0).unwrap();
        let (mut f, released) = unprimed.preload(&plan, &UnitTable::for_plan(&plan, false, 0));
        assert_eq!(released, vec![1..2]);
        assert!(f.ready_set().contains(&0));
    }

    fn at(tx: u32, ty: u32) -> TileCoord {
        TileCoord { ifd: 0, tx, ty }
    }

    #[test]
    fn validity_is_recorded_per_binding_group_and_expression() {
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let other = rg_expr::Program::compile(&rg_expr::Expr::band(1)).unwrap();
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        let mut cache = ValidityCache::default();
        cache.insert(&inputs, &program, at(1, 2), Some(Rect::new(0, 0, 1, 1)));
        assert_eq!(
            cache.get(&inputs, &program, at(1, 2)),
            Some(Some(Rect::new(0, 0, 1, 1)))
        );
        assert_eq!(cache.get(&inputs, &other, at(1, 2)), None);
        assert_eq!(cache.get(&inputs, &program, at(2, 2)), None);
        cache.invalidate(SourceId(1));
        assert_eq!(cache.get(&inputs, &program, at(1, 2)), None);
    }

    #[test]
    fn validity_evicts_the_least_recently_used_tile_not_the_smallest_key() {
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        let key = |i: usize| at(0, i as u32);
        let mut cache = ValidityCache::default();
        for i in 0..VALIDITY_TILES {
            cache.insert(&inputs, &program, key(i), None);
        }
        // A read and a rewrite both refresh the two smallest keys.
        assert!(cache.get(&inputs, &program, key(0)).is_some());
        cache.insert(&inputs, &program, key(1), None);
        for i in VALIDITY_TILES..VALIDITY_TILES + 2 {
            cache.insert(&inputs, &program, key(i), None);
        }
        for (i, kept) in [(0, true), (1, true), (2, false), (3, false), (4, true)] {
            assert_eq!(cache.get(&inputs, &program, key(i)).is_some(), kept, "{i}");
        }
        assert_eq!(cache.0.tiles.len(), VALIDITY_TILES);
        assert_eq!(cache.0.lru.len(), VALIDITY_TILES);
    }

    #[test]
    fn validity_lookup_keeps_an_old_layer_alive() {
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let inputs = |id: usize| [InputBinding::auto(SourceId(id as u32), 0)];
        let mut cache = ValidityCache::default();
        for id in 0..VALIDITY_LAYERS {
            cache.insert(&inputs(id), &program, at(0, 0), None);
        }
        assert!(cache.get(&inputs(0), &program, at(0, 0)).is_some());
        cache.insert(&inputs(VALIDITY_LAYERS), &program, at(0, 0), None);
        assert!(cache.get(&inputs(0), &program, at(0, 0)).is_some());
        assert!(cache.get(&inputs(1), &program, at(0, 0)).is_none());
    }

    #[test]
    fn a_coarse_prefix_tile_never_waits_on_a_later_stage() {
        let fine = MeshLevel::Fine;
        // Tiles 0..4 occupy the first four units, the upper tile the rest.
        let (dag, plan) = make_dag(fine, fine, false);
        assert!(primed(dag.unwrap(), &plan, |_| false, |_| None, 4).is_none());
        let (dag, plan) = make_dag(fine, fine, false);
        assert!(primed(dag.unwrap(), &plan, |_| false, |_| None, 0).is_some());
    }

    fn planned_block(key: BlockKey, use_positions: Vec<usize>) -> rg_plan::PlannedBlock {
        use cogzilla_codec::{Compression, PlanarConfig, Predictor};
        use rg_core::ByteOrder;
        rg_plan::PlannedBlock {
            key,
            offset: u64::from(key.block_idx) * 10,
            compressed_len: 10,
            spec: rg_format::BlockSpec {
                width: 1,
                height: 1,
                sample_type: cogzilla_raster::SampleType::Uint8,
                samples_per_pixel: 1,
                planar_config: PlanarConfig::Chunky,
                compression: Compression::None,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: 1,
                nodata: None,
            },
            total_uses: use_positions.len() as u32,
            needed_rows: 1,
            use_positions,
        }
    }

    #[test]
    fn a_block_that_fed_an_executed_unit_is_not_cancelled() {
        use crate::{CoalescedBlock, Config, Engine};
        use rg_core::FetchId;
        use rg_transport::{DrainPolicy, Fetch, FetchOwner};
        let (frontier, mut plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let key = BlockKey {
            source: SourceId(1),
            ifd: 0,
            block_idx: 0,
        };
        for pos in [0, 4] {
            plan.units[pos].deps.push(rg_plan::BlockDep {
                input_idx: 0,
                block: key,
                tile_x_off: 0,
                row_start: 0,
                row_end: 1,
                band_offset: 0,
                block_origin_x: 0,
                block_origin_y: 0,
            });
        }
        plan.blocks.insert(key, planned_block(key, vec![0, 4]));
        let mut engine = Engine::new(Config::default());
        engine.set_draining_enabled(false);
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let camera = Camera3857 {
            bounds: [0., 0., 100., 100.],
            width: 100,
            height: 100,
        };
        engine.submit_native_mosaic(vec![], camera, program, BTreeMap::new());
        let q = engine.query.as_mut().unwrap();
        let f = frontier.unwrap();
        q.install_plan(plan, Some(f));
        // The upper unit already executed with every row it needed.
        q.phase
            .run_mut()
            .unwrap()
            .units
            .force(4, crate::query::UnitState::Done);
        let id = FetchId(7);
        engine.fetches.insert(id, {
            let mut f = Fetch::blocks(
                key.source,
                0..10,
                vec![CoalescedBlock {
                    key,
                    offset: 0,
                    len: 10,
                }],
                FetchOwner::Foreground,
                DrainPolicy::default(),
            );
            f.cursor = 5;
            f
        });
        engine.skip_units(vec![0..1]);
        // The truncation check still applies to this GET.
        assert!(!engine.fetches[&id].is_background());
        assert!(engine.pending_actions.is_empty());
    }

    #[test]
    fn a_skipped_unit_sharing_a_block_with_a_live_unit_is_never_resident() {
        use crate::blocks::{BlockState, CachedBlock};
        use crate::{Config, Engine};
        let (frontier, mut plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let key = BlockKey {
            source: SourceId(1),
            ifd: 0,
            block_idx: 0,
        };
        for pos in [0, 4] {
            plan.units[pos].deps.push(rg_plan::BlockDep {
                input_idx: 0,
                block: key,
                tile_x_off: 0,
                row_start: 0,
                row_end: 1,
                band_offset: 0,
                block_origin_x: 0,
                block_origin_y: 0,
            });
        }
        let pb = planned_block(key, vec![0, 4]);
        let spec = pb.spec;
        plan.blocks.insert(key, pb);
        let mut engine = Engine::new(Config::default());
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let camera = Camera3857 {
            bounds: [0., 0., 100., 100.],
            width: 100,
            height: 100,
        };
        engine.submit_native_mosaic(vec![], camera, program, BTreeMap::new());
        let q = engine.query.as_mut().unwrap();
        let f = frontier.unwrap();
        q.install_plan(plan, Some(f));
        engine.skip_units(vec![0..1]);
        engine.blocks.insert(
            key,
            CachedBlock {
                bytes_seen: 0,
                last_ingest: 0,
                state: BlockState::Complete {
                    block: rg_format::DecodedBlock {
                        spec,
                        buf: vec![0],
                        stride: 1,
                        height: 1,
                        rows: 1,
                    },
                    allocated_bytes: 1,
                },
                pins: 0,
                last_touch: 0,
            },
        );
        engine.notify_watermark_advanced(key);
        let q = engine.query.as_ref().unwrap();
        assert!(
            q.is_resident(4),
            "the live unit becomes a resident candidate"
        );
        assert!(!q.is_resident(0), "a skipped unit must never be admitted");
    }

    #[test]
    fn dead_ranges_are_released_only_when_every_unfinished_block_is_dead() {
        use crate::{Action, CoalescedBlock, Config, Engine};
        use rg_core::FetchId;
        use rg_transport::{DrainPolicy, Fetch, FetchOwner};
        let (frontier, mut plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let mut engine = Engine::new(Config::default());
        // Deterministically cancel instead of draining a short warm-cache tail.
        engine.set_draining_enabled(false);
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        engine.submit_native_mosaic(
            vec![],
            Camera3857 {
                bounds: [0., 0., 100., 100.],
                width: 100,
                height: 100,
            },
            program,
            BTreeMap::new(),
        );
        let q = engine.query.as_mut().unwrap();
        let f = frontier.unwrap();
        let keys = [0, 1, 2, 3].map(|block_idx| BlockKey {
            source: SourceId(1),
            ifd: 0,
            block_idx,
        });
        for (key, uses) in [
            (keys[0], vec![2]),
            (keys[1], vec![0]),
            (keys[2], vec![1]),
            (keys[3], vec![1]),
        ] {
            plan.blocks.insert(key, planned_block(key, uses));
        }
        for (pos, key) in [(0, keys[1]), (1, keys[2]), (1, keys[3])] {
            plan.units[pos].deps.push(rg_plan::BlockDep {
                input_idx: 0,
                block: key,
                tile_x_off: 0,
                row_start: 0,
                row_end: 1,
                band_offset: 0,
                block_origin_x: 0,
                block_origin_y: 0,
            });
        }
        // A finished block can still have a live consumer. Only unfinished
        // blocks determine whether more bytes are needed from this response.
        q.install_plan(plan, Some(f));
        let coalesced = |start, cursor, end, blocks: &[BlockKey], finished: Vec<bool>| {
            let mut f = Fetch::blocks(
                keys[0].source,
                start..end,
                blocks
                    .iter()
                    .map(|&key| CoalescedBlock {
                        key,
                        offset: u64::from(key.block_idx) * 10,
                        len: 10,
                    })
                    .collect(),
                FetchOwner::Foreground,
                DrainPolicy::default(),
            );
            f.cursor = cursor;
            if let rg_transport::FetchBody::Blocks { shares, .. } = &mut f.body {
                for (share, done) in shares.iter_mut().zip(finished) {
                    share.done = done;
                }
            }
            f
        };
        let id = FetchId(99);
        engine.fetches.insert(
            id,
            coalesced(0, 15, 30, &keys[..3], vec![true, false, false]),
        );
        let queued = FetchId(100);
        engine
            .fetches
            .insert(queued, coalesced(30, 30, 40, &keys[3..], vec![false]));
        engine.pending_actions.push_back(Action::Fetch {
            id: queued,
            source: keys[3].source,
            offset: 30,
            len: 10,
        });
        engine.skip_units(vec![0..1]);
        assert!(!engine.fetches[&id].is_background());
        assert!(
            matches!(engine.pending_actions.front(), Some(Action::Fetch { id, .. }) if *id == queued)
        );
        engine.ingest_bytes(id, &[0; 5]).unwrap();
        engine.skip_units(vec![1..2]);
        assert!(!engine.fetches.contains_key(&id));
        assert!(!engine.fetches.contains_key(&queued));
        // The queued GET never reached the host: no Cancel for it.
        assert!(matches!(
            engine.pending_actions.pop_front(),
            Some(Action::Cancel { id: cancelled }) if cancelled == id
        ));
        assert!(engine.pending_actions.is_empty());
        engine.ingest_bytes(id, &[0; 10]).unwrap();
        engine.fetch_end(id, Err("transport delivered a late abort".into()));
        let q = engine.query.as_ref().unwrap();
        assert!(!q.is_failed());
        assert_eq!(q.stats.bytes_ingested_blocks, 5);
        assert!(engine.pending_actions.is_empty());
    }

    #[test]
    fn out_of_order_strips_never_complete_a_half_drawn_tile() {
        use crate::query::UnitState;
        use crate::{Config, Engine};
        let (_, plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let strips = 4..plan.units.len();
        assert!(strips.len() > 1);
        let mut engine = Engine::new(Config::default());
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let camera = Camera3857 {
            bounds: [0., 0., 100., 100.],
            width: 100,
            height: 100,
        };
        engine.submit_native_mosaic(vec![], camera, program, BTreeMap::new());
        engine.query.as_mut().unwrap().install_plan(plan, None);
        // The bottom strip lands first, then every other strip but one.
        let order: Vec<_> = strips.clone().rev().collect();
        for &pos in &order[..order.len() - 1] {
            engine
                .query
                .as_mut()
                .unwrap()
                .phase
                .run_mut()
                .unwrap()
                .units
                .force(pos, UnitState::Done);
            assert!(!engine.completed_native_tiles().any(|t| t == 4));
        }
        let q = engine.query.as_mut().unwrap();
        assert_eq!(q.phase.run().unwrap().units.strips_left(4), 1);
        q.phase
            .run_mut()
            .unwrap()
            .units
            .force(*order.last().unwrap(), UnitState::Done);
        assert_eq!(q.phase.run().unwrap().units.strips_left(4), 0);
        assert!(engine.completed_native_tiles().any(|t| t == 4));
    }
}
