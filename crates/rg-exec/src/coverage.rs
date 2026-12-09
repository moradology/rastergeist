//! Per-query mosaic frontier and validity from the emitted R32UI strips.
use crate::query::UnitTable;
use crate::cache::{Budget, Limits, TileCache};
use rg_core::{BlockKey, Rect, SourceId, TileCoord, r32ui};
use rg_expr::Program;
use rg_plan::InputBinding;
use rg_plan::{MeshLevel, OverlapDag, Plan, ScreenMask};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

/// The counter includes every tile whose expanded packed footprint reaches
/// the cell. Only a fully arrived, valid contributor can remove its count.
struct CoverageLayer {
    valid: ScreenMask,
    waiting: Box<[u32]>,
}

impl CoverageLayer {
    fn new() -> Self {
        Self {
            valid: ScreenMask::default(),
            waiting: vec![0; ScreenMask::SIDE * ScreenMask::SIDE].into_boxed_slice(),
        }
    }

    fn expect(&mut self, tile: &ScreenMask) {
        for (x, y) in tile.cells() {
            self.waiting[y * ScreenMask::SIDE + x] += 1;
        }
    }

    /// `interior` is the graph's mask for this layer's scene and level.
    fn arrive(&mut self, interior: &ScreenMask, tile: &ScreenMask, bad: &ScreenMask) {
        for (x, y) in tile.cells() {
            let bit = 1 << x;
            if bad.0[y] & bit != 0 {
                continue;
            }
            let count = &mut self.waiting[y * ScreenMask::SIDE + x];
            *count -= 1;
            if *count == 0 {
                self.valid.0[y] |= interior.0[y] & bit;
            }
        }
    }
}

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

/// One query's progress through a shared [`OverlapDag`].
struct FrontierCounts {
    /// Unresolved predecessors per tile. At zero the tile waits on nothing,
    /// and its incoming edges and exact regions are no longer consulted.
    remaining: Vec<u32>,
}

impl FrontierCounts {
    fn new(dag: &OverlapDag) -> Self {
        Self {
            remaining: (0..dag.tiles().len()).map(|t| dag.in_degree(t)).collect(),
        }
    }

    fn waiting(&self, t: usize) -> bool {
        self.remaining[t] > 0
    }

    /// Stop tile `t` waiting, whatever is still outstanding.
    fn release(&mut self, t: usize) {
        self.remaining[t] = 0;
    }

    /// One predecessor of tile `t` is done.
    fn resolve_one(&mut self, t: usize) {
        self.remaining[t] = self.remaining[t].saturating_sub(1);
    }
}

pub(super) struct MosaicFrontier {
    dag: Arc<OverlapDag>,
    counts: FrontierCounts,
    units: Vec<Range<usize>>,
    invalid: Vec<Option<Rect>>,
    layers: BTreeMap<(usize, MeshLevel), CoverageLayer>,
    /// Plan positions released for admission and not yet drained by [`Self::take_released`].
    released: Vec<usize>,
    #[cfg(test)]
    released_log: BTreeSet<usize>,
    // Each offset bucket counts aliases separately so one release cannot un-fence another block.
    blocked: BTreeMap<(SourceId, u64), BTreeMap<BlockKey, u64>>,
    max_block_len: u64,
    /// Recorded validity of resident textures that stream nothing.
    known: Vec<Option<Option<Rect>>>,
}

impl MosaicFrontier {
    /// `pinned(tile)` marks lower tiles that must execute regardless of
    /// coverage, e.g. because footprint-precedence analytics still count them.
    /// `known(tile)` returns the invalid-texel bounds recorded for a resident
    /// texture, if any. Call [`Self::preload`] once before admission.
    pub fn new(
        dag: impl Into<Arc<OverlapDag>>,
        plan: &Plan,
        pinned: impl Fn(usize) -> bool,
        known: impl Fn(usize) -> Option<Option<Rect>>,
        coarse_units: usize,
    ) -> Option<Self> {
        let dag = dag.into();
        let n = dag.tiles().len();
        let mut units = vec![0..0; n];
        // Histogram-only units of resident textures supply no strip and hence
        // no validity evidence. They are always runnable and never skipped.
        let mut ready = BTreeSet::new();
        for (idx, unit) in plan.units.iter().enumerate() {
            let tile = unit.native_tile()?.tile_id as usize;
            if idx != unit.order_idx || tile >= n {
                return None;
            }
            if unit.histogram_only() {
                ready.insert(idx);
                continue;
            }
            let range = &mut units[tile];
            if range.start != range.end && range.end != idx {
                return None;
            }
            if range.start == range.end {
                range.start = idx;
            }
            range.end = idx + 1;
        }
        // Admission finishes the coarse prefix before it enters later units.
        // A tile inside the prefix must not wait on one outside it (a scene
        // without an overview puts its fine tiles in the coarse stage).
        let outside = |u: usize| units[u].start >= coarse_units && !units[u].is_empty();
        let waits_outside: Vec<bool> = (0..n)
            .map(|l| {
                !units[l].is_empty()
                    && units[l].start < coarse_units
                    && ((0..n).any(|u| outside(u) && dag.successors(u).contains(&l))
                        || dag
                            .exact(l)
                            .iter()
                            .any(|region| region.candidates.iter().any(|&u| outside(u))))
            })
            .collect();
        let mut counts = FrontierCounts::new(&dag);
        for l in (0..n).filter(|&l| pinned(l) || waits_outside[l]) {
            counts.release(l);
        }
        let mut layers = BTreeMap::new();
        for (t, tile) in dag.tiles().iter().enumerate() {
            if dag
                .successors(t)
                .iter()
                .any(|&l| counts.waiting(l) && dag.exact(l).is_empty())
            {
                let key = (tile.scene, tile.level);
                if let std::collections::btree_map::Entry::Vacant(slot) = layers.entry(key) {
                    // `arrive` relies on the graph having this interior.
                    dag.interior(tile.scene, tile.level)?;
                    slot.insert(CoverageLayer::new());
                }
            }
        }
        let known: Vec<_> = (0..n)
            .map(|t| units[t].is_empty().then(|| known(t)).flatten())
            .collect();
        for (t, range) in units.iter().enumerate() {
            if range.is_empty() && known[t].is_none() {
                for &l in dag.successors(t) {
                    counts.resolve_one(l);
                }
            }
        }
        for (tile, range) in dag.tiles().iter().zip(&units) {
            if let Some(layer) = layers.get_mut(&(tile.scene, tile.level)) {
                if range.is_empty() {
                    // A resident texture streams nothing in this query. Keep
                    // its entire filter support outstanding until preload
                    // supplies its recorded validity, if any.
                    let r = tile.spec.valid_rect;
                    layer.expect(&tile.invalid_cells(Rect::new(0, 0, r.width(), r.height())));
                }
                for idx in range.clone() {
                    layer.expect(&tile.invalid_cells(plan.units[idx].output_rect));
                }
            }
        }
        for (t, r) in units.iter().enumerate() {
            if !counts.waiting(t) {
                ready.extend(r.clone());
            }
        }
        if (0..n).all(|t| !counts.waiting(t) || units[t].is_empty())
            && known.iter().all(Option::is_none)
        {
            // Nothing waits on streamed coverage. Use the standard scheduler.
            return None;
        }
        let mut blocked = BTreeMap::<_, BTreeMap<_, _>>::new();
        let mut max_block_len = 0;
        for (&key, p) in &plan.blocks {
            if p.use_positions.iter().all(|i| !ready.contains(i)) {
                let len = u64::from(p.compressed_len);
                max_block_len = max_block_len.max(len);
                blocked
                    .entry((key.source, p.offset))
                    .or_default()
                    .insert(key, p.offset.saturating_add(len));
            }
        }
        Some(Self {
            blocked,
            max_block_len,
            layers,
            invalid: vec![None; n],
            dag,
            counts,
            units,
            released: ready.into_iter().collect(),
            #[cfg(test)]
            released_log: BTreeSet::new(),
            known,
        })
    }

    /// Positions released for admission since the last call, in release order.
    pub fn take_released(&mut self) -> Vec<usize> {
        let out = std::mem::take(&mut self.released);
        #[cfg(test)]
        self.released_log.extend(out.iter().copied());
        out
    }

    /// Every position released so far (tests).
    #[cfg(test)]
    fn ready_set(&mut self) -> BTreeSet<usize> {
        self.take_released();
        self.released_log.clone()
    }

    /// Apply the recorded validity of resident textures. Returns the unit
    /// ranges this already proves hidden.
    pub fn preload(&mut self, plan: &Plan, table: &UnitTable) -> Vec<Range<usize>> {
        let mut events = Vec::new();
        for t in 0..self.known.len() {
            let Some(invalid) = self.known[t] else {
                continue;
            };
            let tile = &self.dag.tiles()[t];
            let r = tile.spec.valid_rect;
            self.invalid[t] = invalid;
            if let Some(layer) = self.layers.get_mut(&(tile.scene, tile.level)) {
                let bad = invalid
                    .map(|rect| tile.invalid_cells(rect))
                    .unwrap_or_default();
                layer.arrive(
                    self.dag.interior(tile.scene, tile.level).unwrap(),
                    &tile.invalid_cells(Rect::new(0, 0, r.width(), r.height())),
                    &bad,
                );
            }
            events.push((t, true, true));
        }
        self.propagate(events, plan, table)
    }

    /// Strips of frontier tile `t` not yet executed. Tiles that stream
    /// nothing in this query have none.
    fn strips_left(&self, t: usize, table: &UnitTable) -> u32 {
        if self.units[t].is_empty() {
            0
        } else {
            table.strips_left(t as u32)
        }
    }

    /// Tile `t` with its scene, spec and invalid bounds once every strip has
    /// executed. A tile with a skipped strip never completes.
    pub fn completed(
        &self,
        t: usize,
        table: &UnitTable,
    ) -> Option<(usize, rg_plan::NativeTileSpec, Option<Rect>)> {
        let tile = &self.dag.tiles()[t];
        (!self.units[t].is_empty() && self.strips_left(t, table) == 0)
            .then_some((tile.scene, tile.spec, self.invalid[t]))
    }

    fn covered(&self, lower: usize) -> bool {
        let target = &self.dag.tiles()[lower];
        let mut needed = target.needed_cells.clone();
        for (&(scene, level), layer) in self.layers.iter().rev() {
            if scene <= target.scene || !level.may_cover(target.level) {
                continue;
            }
            needed.subtract(&layer.valid);
            if needed.empty() {
                return true;
            }
        }
        false
    }

    /// Some(true) certifies a complete scene witness, Some(false) releases
    /// the tile once every candidate has failed, and None waits for more data.
    fn exact_coverage(&self, lower: usize, table: &UnitTable) -> Option<bool> {
        let mut pending = false;
        for region in self.dag.exact(lower) {
            let mut viable = region
                .candidates
                .iter()
                .copied()
                .filter(|&u| {
                    (!self.units[u].is_empty() || self.known[u].is_some())
                        && self.invalid[u].is_none_or(|r| r.intersect(region.band).is_none())
                })
                .peekable();
            if viable.peek().is_none() {
                return Some(false);
            }
            pending |= !viable.any(|u| self.strips_left(u, table) == 0);
        }
        (!pending).then_some(true)
    }

    /// Return the unit ranges whose last predecessor just resolved and whose
    /// entire expanded footprint now has a strictly higher coverage witness.
    ///
    /// The unit table has already counted this strip as done.
    pub fn observe(
        &mut self,
        t: usize,
        r: Rect,
        data: &[u8],
        plan: &Plan,
        table: &UnitTable,
    ) -> Vec<Range<usize>> {
        let tile = &self.dag.tiles()[t];
        let complete = self.strips_left(t, table) == 0;
        let layer = self.layers.get_mut(&(tile.scene, tile.level));
        let mut invalid: Option<Rect> = None;
        // Search both ends of each row, including the last pixel of the last strip.
        // A bounding box of invalid texels may keep extra work alive.
        let width = r.width() as usize;
        for (dy, row) in data.chunks_exact(width * 4).enumerate() {
            let mut bad = row
                .chunks_exact(4)
                .enumerate()
                .filter(|(_, p)| **p == r32ui::NODATA.to_le_bytes());
            if let Some((first, _)) = bad.next() {
                let last = bad.next_back().map_or(first, |(x, _)| x);
                let y = r.y0 + dy as u32;
                let (x0, x1) = (r.x0 + first as u32, r.x0 + last as u32 + 1);
                let box_ = invalid.get_or_insert(Rect::new(x0, y, x1, y + 1));
                box_.x0 = box_.x0.min(x0);
                box_.x1 = box_.x1.max(x1);
                box_.y0 = box_.y0.min(y);
                box_.y1 = box_.y1.max(y + 1);
            }
        }
        if let Some(r) = invalid {
            let bounds = self.invalid[t].get_or_insert(r);
            *bounds = Rect::new(
                bounds.x0.min(r.x0),
                bounds.y0.min(r.y0),
                bounds.x1.max(r.x1),
                bounds.y1.max(r.y1),
            );
        }
        if let Some(layer) = layer {
            let bad = invalid
                .map(|rect| tile.invalid_cells(rect))
                .unwrap_or_default();
            let interior = self.dag.interior(tile.scene, tile.level).unwrap();
            layer.arrive(interior, &tile.invalid_cells(r), &bad);
        }
        self.propagate(vec![(t, invalid.is_some() || complete, complete)], plan, table)
    }

    /// Resolve successors after `(tile, exact evidence changed, complete)` events.
    fn propagate(
        &mut self,
        mut events: Vec<(usize, bool, bool)>,
        plan: &Plan,
        table: &UnitTable,
    ) -> Vec<Range<usize>> {
        let mut skipped = Vec::new();
        while let Some((upper, exact_changed, complete)) = events.pop() {
            for &l in self.dag.successors(upper) {
                if !self.counts.waiting(l) || self.units[l].is_empty() {
                    continue;
                }
                let covered = if !self.dag.exact(l).is_empty() {
                    if !exact_changed {
                        continue;
                    }
                    let Some(covered) = self.exact_coverage(l, table) else {
                        continue;
                    };
                    self.counts.release(l);
                    covered
                } else {
                    if complete {
                        self.counts.resolve_one(l);
                    }
                    self.covered(l)
                };
                if covered {
                    self.counts.release(l);
                    skipped.push(self.units[l].clone());
                    // A skipped tile never supplies its own validity evidence.
                    let r = self.dag.tiles()[l].spec.valid_rect;
                    self.invalid[l] = Some(Rect::new(0, 0, r.width(), r.height()));
                    events.push((l, true, true));
                } else if !self.counts.waiting(l) {
                    for pos in self.units[l].clone() {
                        self.released.push(pos);
                        for dep in &plan.units[pos].deps {
                            let key = dep.block;
                            let start = (key.source, plan.blocks[&key].offset);
                            if let Some(aliases) = self.blocked.get_mut(&start) {
                                aliases.remove(&key);
                                if aliases.is_empty() {
                                    self.blocked.remove(&start);
                                }
                            }
                        }
                    }
                }
            }
        }
        skipped
    }

    pub fn allows_gap(&self, source: SourceId, start: u64, end: u64) -> bool {
        if start >= end {
            return true;
        }
        let earliest = start.saturating_sub(self.max_block_len);
        !self
            .blocked
            .range((source, earliest)..(source, end))
            .any(|(_, ends)| ends.values().any(|&e| e > start))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::UnitId;
    use rg_plan::{
        Camera3857, MeshLevel, MeshVertex, NativeOutput, NativeTileSpec, PlanKind,
        PlannedUnit, TileMesh, UnitKind,
    };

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
            dag.and_then(|d| MosaicFrontier::new(d, &plan, |_| false, |_| None, 0)),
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
            MosaicFrontier::new(frontier.unwrap().dag, &plan, |_| false, |_| None, 0).is_none()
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
            MosaicFrontier::new(dag.clone(), &plan, |t| Some(t) == pinned, |_| None, 0).unwrap()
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
    fn underlay_only_certifies_lower_underlays() {
        let coarse = MeshLevel::Underlay;
        assert!(fixture(coarse, MeshLevel::Fine).0.is_none());
        assert!(fixture(MeshLevel::Fine, coarse).0.is_none());
        let (frontier, plan) = fixture(coarse, coarse);
        assert_eq!(
            finish_top(&mut frontier.unwrap(), &plan, false),
            vec![0..1, 1..2]
        );
        assert!(make_fixture(coarse, MeshLevel::Fine, true).0.is_none());
        assert!(make_fixture(MeshLevel::Fine, coarse, true).0.is_none());
    }

    #[test]
    fn congruent_border_pinhole_releases_the_lower_before_response_end() {
        for (x, y) in [(0, 0), (63, 0), (0, 63), (63, 63)] {
            let (frontier, plan) = make_fixture(MeshLevel::Fine, MeshLevel::Fine, true);
            let mut f = frontier.unwrap();
            assert!(!f.dag.exact(0).is_empty() && !f.ready_set().contains(&0));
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
    fn partial_shared_edge_at_t_junction_is_not_a_witness() {
        let (frontier, _) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let mut f = frontier.unwrap();
        // Tile 3 meets the middle of the upper west edge, with different endpoints.
        assert!(f.dag.exact(3).is_empty());
        assert!(f.ready_set().contains(&3));
        assert!(!f.dag.successors(4).contains(&3));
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
        let mut f = MosaicFrontier::new(dag.unwrap(), &plan, |t| t == 1, |_| None, 0).unwrap();
        assert!(f.ready_set().contains(&1) && !f.ready_set().contains(&0));
        // A resident upper texture streams no validity: tiles under it wait on nothing.
        make_histogram_only(&mut plan.units[4..]);
        let (dag, _) = make_dag(fine, fine, false);
        assert!(MosaicFrontier::new(dag.unwrap(), &plan, |_| false, |_| None, 0).is_none());
    }

    #[test]
    fn recorded_validity_of_a_resident_upper_cancels_before_any_fetch() {
        let fine = MeshLevel::Fine;
        let (_, mut plan) = make_dag(fine, fine, false);
        // The top texture is resident: it only feeds analytics in this query.
        make_histogram_only(&mut plan.units[4..]);
        let (dag, _) = make_dag(fine, fine, false);
        let known = |t| (t == 4).then_some(None);
        let mut f = MosaicFrontier::new(dag.unwrap(), &plan, |_| false, known, 0).unwrap();
        assert!(!f.ready_set().contains(&0) && !f.ready_set().contains(&1));
        assert_eq!(f.preload(&plan, &UnitTable::for_plan(&plan, false, 0)), vec![1..2, 0..1]);
        assert_eq!(f.completed(4, &UnitTable::for_plan(&plan, false, 0)), None);
        // A pinhole recorded in the resident texture keeps its lower tile.
        let (dag, _) = make_dag(fine, fine, false);
        let known = |t| (t == 4).then_some(Some(Rect::new(12, 12, 13, 13)));
        let mut f = MosaicFrontier::new(dag.unwrap(), &plan, |_| false, known, 0).unwrap();
        assert_eq!(f.preload(&plan, &UnitTable::for_plan(&plan, false, 0)), vec![1..2]);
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
        assert!(MosaicFrontier::new(dag.unwrap(), &plan, |_| false, |_| None, 4).is_none());
        let (dag, plan) = make_dag(fine, fine, false);
        assert!(MosaicFrontier::new(dag.unwrap(), &plan, |_| false, |_| None, 0).is_some());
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
            use_positions,
        }
    }

    #[test]
    fn a_block_that_fed_an_executed_unit_is_not_cancelled() {
        use crate::{CoalescedBlock, Config, Engine};
        use rg_transport::{DrainPolicy, Fetch, FetchOwner};
        use rg_core::FetchId;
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
        q.phase.run_mut().unwrap().units.force(4, crate::query::UnitState::Done);
        let id = FetchId(7);
        engine.fetches.insert(
            id,
            {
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
            },
        );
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
                    },
                    allocated_bytes: 1,
                },
                pins: 0,
                last_touch: 0,
            },
        );
        engine.notify_watermark_advanced(key);
        let q = engine.query.as_ref().unwrap();
        assert!(q.is_resident(4), "the live unit becomes a resident candidate");
        assert!(!q.is_resident(0), "a skipped unit must never be admitted");
    }

    #[test]
    fn dead_ranges_are_released_only_when_every_unfinished_block_is_dead() {
        use crate::{Action, CoalescedBlock, Config, Engine};
        use rg_transport::{DrainPolicy, Fetch, FetchOwner};
        use rg_core::FetchId;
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
            engine.query.as_mut().unwrap().phase.run_mut().unwrap().units.force(pos, UnitState::Done);
            assert!(!engine.completed_native_tiles().any(|t| t == 4));
        }
        let q = engine.query.as_mut().unwrap();
        assert_eq!(q.phase.run().unwrap().units.strips_left(4), 1);
        q.phase.run_mut().unwrap().units.force(*order.last().unwrap(), UnitState::Done);
        assert_eq!(q.phase.run().unwrap().units.strips_left(4), 0);
        assert!(engine.completed_native_tiles().any(|t| t == 4));
    }
}
