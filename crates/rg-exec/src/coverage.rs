//! Per-query mosaic frontier and validity from the emitted R32UI strips.
use rg_core::{BlockKey, Rect, SourceId, r32ui};
use rg_expr::Program;
use rg_geo::{OverlapDag, ScreenMask};
use rg_plan::{InputBinding, MeshLevel, Plan};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;

/// The counter includes every tile whose expanded packed footprint reaches
/// the cell. Only a fully arrived, valid contributor can remove its count.
struct CoverageLayer {
    interior: ScreenMask,
    valid: ScreenMask,
    waiting: Box<[u32]>,
}

impl CoverageLayer {
    fn new(interior: ScreenMask) -> Self {
        Self {
            interior,
            valid: ScreenMask::default(),
            waiting: vec![0; ScreenMask::SIDE * ScreenMask::SIDE].into_boxed_slice(),
        }
    }

    fn expect(&mut self, tile: &ScreenMask) {
        for (x, y) in tile.cells() {
            self.waiting[y * ScreenMask::SIDE + x] += 1;
        }
    }

    /// A contributor that will never be drawn: its cells stay outstanding,
    /// including any it already made valid.
    fn revoke(&mut self, tile: &ScreenMask) {
        for (x, y) in tile.cells() {
            self.waiting[y * ScreenMask::SIDE + x] += 1;
            self.valid.0[y] &= !(1 << x);
        }
    }

    fn arrive(&mut self, tile: &ScreenMask, bad: &ScreenMask) {
        for (x, y) in tile.cells() {
            let bit = 1 << x;
            if bad.0[y] & bit != 0 {
                continue;
            }
            let count = &mut self.waiting[y * ScreenMask::SIDE + x];
            *count -= 1;
            if *count == 0 {
                self.valid.0[y] |= self.interior.0[y] & bit;
            }
        }
    }
}

/// Invalid-texel bounds of fully streamed mosaic textures, per binding group
/// and expression. A later query reads them for textures the host still has
/// resident, so warm upper scenes keep certifying the tiles they hide.
#[derive(Default)]
pub(super) struct ValidityCache {
    /// Most recently used first.
    layers: VecDeque<(Vec<InputBinding>, Program, BTreeMap<TileKey, Option<Rect>>)>,
}

type TileKey = (u16, u32, u32);
const VALIDITY_LAYERS: usize = 16;
const VALIDITY_TILES: usize = 1 << 14;

impl ValidityCache {
    fn layer(&self, inputs: &[InputBinding], program: &Program) -> Option<usize> {
        self.layers
            .iter()
            .position(|(i, p, _)| i == inputs && p.same_bytecode(program))
    }

    pub fn get(
        &self,
        inputs: &[InputBinding],
        program: &Program,
        key: TileKey,
    ) -> Option<Option<Rect>> {
        let layer = self.layer(inputs, program)?;
        self.layers[layer].2.get(&key).copied()
    }

    pub fn insert(
        &mut self,
        inputs: &[InputBinding],
        program: &Program,
        key: TileKey,
        invalid: Option<Rect>,
    ) {
        let entry = match self.layer(inputs, program) {
            Some(i) => self.layers.remove(i).unwrap(),
            None => (inputs.to_vec(), program.clone(), BTreeMap::new()),
        };
        self.layers.push_front(entry);
        self.layers.truncate(VALIDITY_LAYERS);
        let tiles = &mut self.layers[0].2;
        if tiles.len() >= VALIDITY_TILES && !tiles.contains_key(&key) {
            tiles.pop_first();
        }
        tiles.insert(key, invalid);
    }

    pub fn invalidate(&mut self, source: SourceId) {
        self.layers
            .retain(|(inputs, _, _)| !inputs.iter().any(|i| i.source == source));
    }
}

/// What the host and the static planner tell a new [`MosaicFrontier`].
#[derive(Default)]
pub(super) struct Host<'a> {
    /// Manifest tile IDs the host reported dropped before the DAG was built
    /// ([`MosaicFrontier::drop_tiles`] handles later reports).
    pub dropped: &'a [u32],
    /// The manifest's coarse level may preview it below the draw floor
    /// (`rg_geo::MosaicLayout::coarse_preview`). That preview is drawn
    /// smaller than the floor the padded screen grid assumes, so while it
    /// holds a coarse tile is cancelled only by exact coarse witnesses.
    pub coarse_preview: bool,
    /// The host never acknowledged its coarse drops for this manifest (an
    /// older host without `rg_mosaic_drop_coarse_tiles`): silence cannot be
    /// told from "none dropped", so no coarse tile may witness another and
    /// every coarse tile streams (the PR #34 behavior).
    pub drops_unreported: bool,
}

pub(super) struct MosaicFrontier {
    dag: OverlapDag,
    units: Vec<Range<usize>>,
    strips_left: Vec<usize>,
    invalid: Vec<Option<Rect>>,
    layers: BTreeMap<(usize, MeshLevel), CoverageLayer>,
    pub ready: BTreeSet<usize>,
    /// Plan positions of tiles that waited on coverage evidence when this
    /// frontier was built. A deferred coarse unit never holds back the fine
    /// stage: its witnesses are coarse units that do, and once released it is
    /// still admitted ahead of every fine unit (lowest positions first).
    pub deferred: BTreeSet<usize>,
    // Each offset bucket counts aliases separately so one release cannot un-fence another block.
    blocked: BTreeMap<(SourceId, u64), BTreeMap<BlockKey, u64>>,
    max_block_len: u64,
    pub uses: BTreeMap<BlockKey, u32>,
    /// Plan positions of units that will never execute.
    pub skipped: BTreeSet<usize>,
    /// Recorded validity of resident textures that stream nothing.
    known: Vec<Option<Option<Rect>>>,
    /// Tiles whose prefix rows were retained on the GPU and skipped from this
    /// plan; their unobserved prefix prevents them from acting as opaque witnesses.
    resumed: Vec<bool>,
    /// Tiles the host dropped from its manifest (coarse tiles over its texture
    /// size or GPU budget). They are never drawn, so never witnesses. Each
    /// dropped tile has already resolved its screen-grid successors' count
    /// once; later strips or a cancellation of its own never resolve it again.
    dropped: Vec<bool>,
    /// Every painter scene in the view.
    scenes: BTreeSet<usize>,
    /// Streamed coarse evidence of scenes whose every coarse tile streams.
    overviews: BTreeMap<usize, Overview>,
}

#[derive(Default)]
struct Overview {
    left: usize,
    footprint: ScreenMask,
    nodata: ScreenMask,
}

impl MosaicFrontier {
    /// `pinned(tile)` marks lower tiles that must execute regardless of
    /// coverage, e.g. because footprint-precedence analytics still count them.
    /// `known(tile)` returns the invalid-texel bounds recorded for a resident
    /// texture, if any. Call [`Self::preload`] once before admission.
    #[cfg(test)]
    pub fn new(
        dag: OverlapDag,
        plan: &Plan,
        pinned: impl Fn(usize) -> bool,
        known: impl Fn(usize) -> Option<Option<Rect>>,
        coarse_units: usize,
    ) -> Option<Self> {
        Self::new_with_resumed(
            dag,
            plan,
            pinned,
            known,
            |_| false,
            Host::default(),
            coarse_units,
        )
    }

    /// As [`Self::new`], with `is_resumed(tile)` identifying tiles that stream
    /// only a suffix because their prefix rows are already on the GPU, and
    /// the host's drops and preview certificate (`host`).
    pub fn new_with_resumed(
        mut dag: OverlapDag,
        plan: &Plan,
        pinned: impl Fn(usize) -> bool,
        known: impl Fn(usize) -> Option<Option<Rect>>,
        is_resumed: impl Fn(usize) -> bool,
        host: Host<'_>,
        coarse_units: usize,
    ) -> Option<Self> {
        let n = dag.tiles.len();
        let mut units = vec![0..0; n];
        // Histogram-only units of resident textures supply no strip and hence
        // no validity evidence. They are always runnable and never skipped.
        let mut ready = BTreeSet::new();
        for (idx, unit) in plan.units.iter().enumerate() {
            let tile = unit.native_tile?.tile_id as usize;
            if idx != unit.order_idx || tile >= n {
                return None;
            }
            if unit.histogram_only {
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
                    && ((0..n).any(|u| outside(u) && dag.successors[u].contains(&l))
                        || dag.exact[l]
                            .iter()
                            .any(|region| region.candidates.iter().any(|&u| outside(u))))
            })
            .collect();
        // A certified coarse preview is drawn below the floor that screen-grid
        // proofs assume: keep its coarse tiles off the screen path.
        let coarse_screen: Vec<bool> = (0..n)
            .map(|l| {
                host.coarse_preview
                    && dag.tiles[l].level == MeshLevel::Underlay
                    && dag.screen_edge(l)
            })
            .collect();
        // Witnesses share their target's level, so dropping the edges into
        // coarse tiles disables every coarse witness of a silent host.
        let unacked: Vec<bool> = (0..n)
            .map(|l| host.drops_unreported && dag.tiles[l].level == MeshLevel::Underlay)
            .collect();
        for l in (0..n).filter(|&l| pinned(l) || waits_outside[l] || coarse_screen[l] || unacked[l])
        {
            if dag.predecessors[l] == 0 && dag.exact[l].is_empty() {
                continue;
            }
            for successors in &mut dag.successors {
                successors.retain(|&x| x != l);
            }
            dag.predecessors[l] = 0;
            dag.exact[l].clear();
        }
        let mut layers = BTreeMap::new();
        for (t, tile) in dag.tiles.iter().enumerate() {
            if dag.successors[t].iter().any(|&l| dag.exact[l].is_empty()) {
                let key = (tile.scene, tile.level);
                if let std::collections::btree_map::Entry::Vacant(slot) = layers.entry(key) {
                    slot.insert(CoverageLayer::new(dag.interiors.remove(&key)?));
                }
            }
        }
        let mut dropped = vec![false; n];
        for &t in host.dropped {
            if let Some(d) = dropped.get_mut(t as usize) {
                *d = true;
            }
        }
        // A dropped resident texture is no longer drawn: no recorded validity.
        let known: Vec<_> = (0..n)
            .map(|t| {
                (units[t].is_empty() && !dropped[t])
                    .then(|| known(t))
                    .flatten()
            })
            .collect();
        let resumed: Vec<bool> = (0..n)
            .map(|t| !units[t].is_empty() && is_resumed(t))
            .collect();
        // Tiles that will never supply evidence resolve their screen-grid
        // successors now: a dropped tile exactly once, here.
        for (t, range) in units.iter().enumerate() {
            if dropped[t] || (range.is_empty() && known[t].is_none()) {
                for &l in &dag.successors[t] {
                    dag.predecessors[l] = dag.predecessors[l].saturating_sub(1);
                }
            }
        }
        for (t, (tile, range)) in dag.tiles.iter().zip(&units).enumerate() {
            if let Some(layer) = layers.get_mut(&(tile.scene, tile.level)) {
                if range.is_empty() || resumed[t] || dropped[t] {
                    // A resident texture streams nothing in this query, a
                    // resumed tile omits its prefix rows, and a dropped tile is
                    // never drawn. Keep its entire filter support outstanding
                    // so it never falsely certifies coverage.
                    let r = tile.spec.valid_rect;
                    layer.expect(&tile.invalid_cells(Rect::new(0, 0, r.width(), r.height())));
                }
                if !resumed[t] {
                    for idx in range.clone() {
                        layer.expect(&tile.invalid_cells(plan.units[idx].output_rect));
                    }
                }
            }
        }
        // An exact target with a region no candidate can ever certify (all
        // dropped, resumed, or resident without recorded validity) fails now:
        // release it at once instead of on its next witness event.
        let viable =
            |u: usize| !resumed[u] && !dropped[u] && (!units[u].is_empty() || known[u].is_some());
        for l in 0..n {
            if dag.predecessors[l] > 0
                && dag.exact[l]
                    .iter()
                    .any(|region| !region.candidates.iter().any(|&u| viable(u)))
            {
                dag.predecessors[l] = 0;
            }
        }
        let uses: BTreeMap<_, _> = plan
            .blocks
            .iter()
            .map(|(&k, p)| (k, p.total_uses))
            .collect();
        let mut deferred = BTreeSet::new();
        for (t, r) in units.iter().enumerate() {
            if dag.predecessors[t] == 0 {
                ready.extend(r.clone());
            } else {
                deferred.extend(r.clone());
            }
        }
        if (0..n).all(|t| dag.predecessors[t] == 0 || units[t].is_empty())
            && known.iter().all(Option::is_none)
        {
            // Nothing waits on streamed coverage. Use the standard scheduler.
            return None;
        }
        let scenes: BTreeSet<_> = dag.tiles.iter().map(|t| t.scene).collect();
        let mut overviews = BTreeMap::<usize, Overview>::new();
        let mut partial = BTreeSet::new();
        for (t, (tile, range)) in dag.tiles.iter().zip(&units).enumerate() {
            if tile.level != MeshLevel::Underlay {
                continue;
            }
            // A resumed coarse tile never observes its prefix rows, so its
            // scene's overview would never be complete evidence.
            if range.is_empty() || resumed[t] {
                partial.insert(tile.scene);
            }
            let o = overviews.entry(tile.scene).or_default();
            o.left += 1;
            for (row, mask) in o.footprint.0.iter_mut().zip(&tile.cells.0) {
                *row |= mask;
            }
        }
        overviews.retain(|scene, _| !partial.contains(scene));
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
        let invalid = (0..n)
            .map(|t| {
                resumed[t].then(|| {
                    let r = dag.tiles[t].spec.valid_rect;
                    Rect::new(0, 0, r.width(), r.height())
                })
            })
            .collect();
        Some(Self {
            blocked,
            max_block_len,
            strips_left: units.iter().map(Range::len).collect(),
            layers,
            invalid,
            dag,
            units,
            ready,
            deferred,
            skipped: BTreeSet::new(),
            uses,
            known,
            resumed,
            dropped,
            scenes,
            overviews,
        })
    }

    /// Whether tile `t` has already resolved its screen-grid successors'
    /// predecessor count: it streams nothing, completed, or was cancelled.
    fn resolved(&self, t: usize) -> bool {
        let units = &self.units[t];
        units.is_empty() || self.strips_left[t] == 0 || self.skipped.contains(&units.start)
    }

    /// The host dropped these manifest tiles after this frontier was built.
    /// They stop counting as witnesses: cells they made valid are revoked, and
    /// their waiting successors resolve now (released unless other witnesses
    /// still cover them). Unknown and repeated IDs are ignored, and a tile
    /// resolves its successors' counts at most once whatever its state (never
    /// fetched, streaming, complete, or itself cancelled). Returns the unit
    /// ranges this proves hidden, as [`Self::observe`] does.
    ///
    /// A witness may already have cancelled a tile before its drop was
    /// reported; that cancellation is final. Hosts therefore report drops
    /// before installing any tile of the manifest (before the engine can
    /// finish planning it).
    pub fn drop_tiles(&mut self, tiles: &[u32], plan: &Plan) -> Vec<Range<usize>> {
        let mut events = Vec::new();
        for &t in tiles {
            let t = t as usize;
            if self.dropped.get(t) != Some(&false) {
                continue;
            }
            self.dropped[t] = true;
            self.known[t] = None;
            let tile = &self.dag.tiles[t];
            if let Some(layer) = self.layers.get_mut(&(tile.scene, tile.level)) {
                let r = tile.spec.valid_rect;
                layer.revoke(&tile.invalid_cells(Rect::new(0, 0, r.width(), r.height())));
            }
            events.push((t, true, !self.resolved(t)));
        }
        self.propagate(events, plan)
    }

    /// Whether any streamed tile may still be cancelled through the padded
    /// screen grid (no exact witness), so the host must hold the drawable
    /// floor (`rg_geo::MOSAIC_MIN_DRAW_FRACTION`). Pinned tiles, tiles that
    /// stream nothing, and exact-witness edges never need it.
    pub fn needs_draw_floor(&self) -> bool {
        (0..self.dag.tiles.len()).any(|t| {
            self.dag.predecessors[t] > 0
                && self.dag.exact[t].is_empty()
                && !self.units[t].is_empty()
        })
    }

    /// Apply the recorded validity of resident textures. Returns the unit
    /// ranges this already proves hidden.
    pub fn preload(&mut self, plan: &Plan) -> Vec<Range<usize>> {
        let mut events = Vec::new();
        for t in 0..self.known.len() {
            if self.resumed[t] {
                events.push((t, true, false));
                continue;
            }
            let Some(invalid) = self.known[t] else {
                continue;
            };
            let tile = &self.dag.tiles[t];
            let r = tile.spec.valid_rect;
            self.invalid[t] = invalid;
            if let Some(layer) = self.layers.get_mut(&(tile.scene, tile.level)) {
                let bad = invalid
                    .map(|rect| tile.invalid_cells(rect))
                    .unwrap_or_default();
                layer.arrive(
                    &tile.invalid_cells(Rect::new(0, 0, r.width(), r.height())),
                    &bad,
                );
            }
            events.push((t, true, true));
        }
        self.propagate(events, plan)
    }

    /// Invalid-texel bounds of a tile whose every strip was observed in this
    /// query, for reuse once its texture is resident.
    /// Every consumer of the block was cancelled. A block that fed an executed
    /// unit stays live until its GET is validated, even at zero remaining uses.
    pub fn cancelled(&self, plan: &Plan, key: &BlockKey) -> bool {
        plan.blocks
            .get(key)
            .is_some_and(|b| b.use_positions.iter().all(|p| self.skipped.contains(p)))
    }

    pub fn completed(&self, t: usize) -> Option<(usize, rg_plan::NativeTileSpec, Option<Rect>)> {
        let tile = &self.dag.tiles[t];
        (!self.resumed[t]
            && !self.units[t].is_empty()
            && self.strips_left[t] == 0
            && !self.skipped.contains(&self.units[t].start))
        .then_some((tile.scene, tile.spec, self.invalid[t]))
    }

    fn covered(&self, lower: usize) -> bool {
        let target = &self.dag.tiles[lower];
        let mut needed = target.cells.clone();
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
    fn exact_coverage(&self, lower: usize) -> Option<bool> {
        let mut pending = false;
        for region in &self.dag.exact[lower] {
            let mut viable = region
                .candidates
                .iter()
                .copied()
                .filter(|&u| {
                    !self.resumed[u]
                        && !self.dropped[u]
                        && (!self.units[u].is_empty() || self.known[u].is_some())
                        && self.invalid[u].is_none_or(|r| r.intersect(region.band).is_none())
                })
                .peekable();
            if viable.peek().is_none() {
                return Some(false);
            }
            pending |= !viable.any(|u| self.strips_left[u] == 0);
        }
        (!pending).then_some(true)
    }

    /// Return the unit ranges whose last predecessor just resolved and whose
    /// entire expanded footprint now has a strictly higher coverage witness.
    pub fn observe(&mut self, t: usize, r: Rect, data: &[u8], plan: &Plan) -> Vec<Range<usize>> {
        // A dropped tile already resolved its successors (`dropped`).
        let resolves = !self.dropped[t];
        if self.resumed[t] {
            // Prefix rows were never observed in this query, so this tile can
            // never certify coverage or contribute valid cells to its layer.
            self.strips_left[t] -= 1;
            let complete = self.strips_left[t] == 0;
            return self.propagate(vec![(t, true, complete && resolves)], plan);
        }
        let tile = &self.dag.tiles[t];
        // A dropped tile's strips still describe its data (validity, overview
        // evidence), but it is never drawn: no valid cells in its layer.
        let layer = self
            .layers
            .get_mut(&(tile.scene, tile.level))
            .filter(|_| resolves);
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
        self.strips_left[t] -= 1;
        let complete = self.strips_left[t] == 0;

        if let Some(layer) = layer {
            let bad = invalid
                .map(|rect| tile.invalid_cells(rect))
                .unwrap_or_default();
            layer.arrive(&tile.invalid_cells(r), &bad);
        }
        let tile = &self.dag.tiles[t];
        let mut overview_done = false;
        if let Some(o) = self
            .overviews
            .get_mut(&tile.scene)
            .filter(|_| tile.level == MeshLevel::Underlay)
        {
            if let Some(rect) = invalid {
                for (row, mask) in o.nodata.0.iter_mut().zip(tile.invalid_cells(rect).0) {
                    *row |= mask;
                }
            }
            if complete {
                o.left -= 1;
                overview_done = o.left == 0;
            }
        }
        if overview_done {
            self.release_predicted_failures(plan);
        }
        self.propagate(
            vec![(t, invalid.is_some() || complete, complete && resolves)],
            plan,
        )
    }

    /// Resolve successors after `(tile, exact evidence changed, complete)` events.
    fn propagate(
        &mut self,
        mut events: Vec<(usize, bool, bool)>,
        plan: &Plan,
    ) -> Vec<Range<usize>> {
        let mut skipped = Vec::new();
        let mut overview_done = false;
        while let Some((upper, exact_changed, complete)) = events.pop() {
            for l in self.dag.successors[upper].clone() {
                if self.dag.predecessors[l] == 0 || self.units[l].is_empty() {
                    continue;
                }
                let covered = if !self.dag.exact[l].is_empty() {
                    if !exact_changed {
                        continue;
                    }
                    let Some(covered) = self.exact_coverage(l) else {
                        continue;
                    };
                    self.dag.predecessors[l] = 0;
                    covered
                } else {
                    if complete {
                        // Each upper resolves its successors once.
                        debug_assert!(self.dag.predecessors[l] > 0);
                        self.dag.predecessors[l] -= 1;
                    }
                    self.covered(l)
                };
                if covered {
                    self.dag.predecessors[l] = 0;
                    self.skipped.extend(self.units[l].clone());
                    skipped.push(self.units[l].clone());
                    // A skipped tile never supplies its own validity evidence.
                    let r = self.dag.tiles[l].spec.valid_rect;
                    self.invalid[l] = Some(Rect::new(0, 0, r.width(), r.height()));
                    // A dropped tile resolved its successors when dropped.
                    events.push((l, true, !self.dropped[l]));
                    // Higher coarse data hides a cancelled coarse tile, so it
                    // adds no nodata to its scene's overview.
                    let tile = &self.dag.tiles[l];
                    if let Some(o) = self
                        .overviews
                        .get_mut(&tile.scene)
                        .filter(|_| tile.level == MeshLevel::Underlay)
                    {
                        o.left -= 1;
                        overview_done |= o.left == 0;
                    }
                } else if self.dag.predecessors[l] == 0 {
                    self.release(l, plan);
                }
            }
        }
        if overview_done {
            self.release_predicted_failures(plan);
        }
        skipped
    }

    /// Admit every unit of a tile that no longer waits on coverage evidence.
    fn release(&mut self, l: usize, plan: &Plan) {
        self.dag.predecessors[l] = 0;
        for pos in self.units[l].clone() {
            self.ready.insert(pos);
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

    /// Coarse tiles stream before any fine tile. Once every scene above a
    /// waiting fine tile has its overview, release the tile if, at some cell it
    /// needs, every overview there is nodata. Its fine witness will then
    /// almost surely fail, and waiting would only add a round trip. Releasing
    /// is always sound; a misprediction costs only bytes.
    fn release_predicted_failures(&mut self, plan: &Plan) {
        for l in 0..self.dag.tiles.len() {
            let lower = &self.dag.tiles[l];
            if self.dag.predecessors[l] == 0
                || self.units[l].is_empty()
                || lower.level != MeshLevel::Fine
            {
                continue;
            }
            let mut any = ScreenMask::default();
            let mut good = ScreenMask::default();
            let mut known = true;
            for &scene in self.scenes.range(lower.scene + 1..) {
                match self.overviews.get(&scene) {
                    Some(o) if o.left == 0 => {
                        for y in 0..ScreenMask::SIDE {
                            any.0[y] |= o.footprint.0[y];
                            good.0[y] |= o.footprint.0[y] & !o.nodata.0[y];
                        }
                    }
                    _ => known = false,
                }
            }
            let fails =
                (0..ScreenMask::SIDE).any(|y| lower.cells.0[y] & any.0[y] & !good.0[y] != 0);
            if known && fails {
                self.release(l, plan);
            }
        }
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
    use rg_geo::Camera3857;
    use rg_plan::{MeshLevel, MeshVertex, NativeTileSpec, NativeView, PlannedUnit, TileMesh};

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
        let mut view = NativeView {
            tiles: vec![],
            mesh_cells: 1,
            max_err_micro_px: 0,
            row_streaming: true,
            resolved_ifd: 0,
            proj_points: 0,
        };
        let mut plan = Plan {
            window: Rect::new(0, 0, 100, 100),
            units: vec![],
            blocks: BTreeMap::new(),
            block_to_units: BTreeMap::new(),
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
            view.tiles.push(TileMesh::from_parts(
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
                    native_tile: Some(tile),
                    histogram_only: false,
                    warps: None,
                });
            }
        }
        let dag = OverlapDag::build(
            &view,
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
        for (i, unit) in plan.units[4..].iter().enumerate() {
            let mut data = VALID.repeat(64 * 32);
            if i == 0 && pinhole {
                let pixel = (12 * 64 + 12) * 4;
                data[pixel..pixel + 4].fill(0);
            }
            skipped.extend(f.observe(4, unit.output_rect, &data, plan));

            if i == 0 {
                assert!(!f.ready.contains(&0) && !f.ready.contains(&1));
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
    fn one_invalid_texel_preserves_its_lower_tile() {
        let (frontier, plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let mut f = frontier.unwrap();
        assert_eq!(finish_top(&mut f, &plan, true), vec![1..2]);
        assert!(f.ready.contains(&0));
    }

    #[test]
    fn protrusion_and_gutter_stream_immediately_and_order_is_repeatable() {
        for _ in 0..3 {
            let (frontier, plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
            let mut f = frontier.unwrap();
            assert_eq!(f.ready, BTreeSet::from([2, 3, 4, 5]));
            assert_eq!(finish_top(&mut f, &plan, false), vec![0..1, 1..2]);
        }
    }

    #[test]
    fn only_streamed_screen_grid_cancellations_need_the_draw_floor() {
        // Tile 0 is congruent with the upper tile (an exact witness); tiles 1-3
        // can be cancelled only through the padded screen grid.
        let (Some(dag), plan) = make_dag(MeshLevel::Fine, MeshLevel::Fine, true) else {
            panic!("overlapping fine tiles build a DAG");
        };
        assert!(dag.needs_draw_floor());
        let screen = |t: usize| dag.exact[t].is_empty() && dag.predecessors[t] > 0;
        assert!(!screen(0) && (1..4).any(screen));
        let pinned: Vec<bool> = (0..dag.tiles.len()).map(screen).collect();
        let f = MosaicFrontier::new(dag, &plan, |_| false, |_| None, 0).unwrap();
        assert!(f.needs_draw_floor());
        // Pinning every screen-path tile (e.g. analytics still count it) leaves
        // only the exact edge: valid at any drawable size.
        let (Some(dag), plan) = make_dag(MeshLevel::Fine, MeshLevel::Fine, true) else {
            unreachable!()
        };
        let f = MosaicFrontier::new(dag, &plan, |t| pinned[t], |_| None, 0).unwrap();
        assert!(!f.dag.exact[0].is_empty() && f.dag.predecessors[0] > 0);
        assert!(!f.needs_draw_floor());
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
        // drops nothing (or predates drop reports).
        for _ in 0..2 {
            let (frontier, plan) = fixture(coarse, coarse);
            let mut f = frontier.unwrap();
            assert_eq!(f.ready, BTreeSet::from([2, 3, 4, 5]));
            assert_eq!(finish_top(&mut f, &plan, false), vec![0..1, 1..2]);
        }
        let (frontier, plan) = fixture(coarse, coarse);
        let mut f = frontier.unwrap();
        assert_eq!(finish_top(&mut f, &plan, true), vec![1..2]);
        assert!(f.ready.contains(&0));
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
            MosaicFrontier::new_with_resumed(dag, &plan, |_| false, |_| None, |_| false, host, 0)
        };
        // Without a certified coarse preview, coarse tiles 1-3 may be
        // cancelled through the padded screen grid: the host holds the floor.
        let f = frontier(false, false).unwrap();
        assert!((1..4).any(|t| f.dag.screen_edge(t) && !f.units[t].is_empty()));
        assert!(f.needs_draw_floor());
        // A certified preview is drawn below that floor, so its coarse tiles
        // never take the screen path: nothing waits on streamed coverage.
        assert!(frontier(false, true).is_none());
        // Exact coarse witnesses hold at any drawable size and keep the
        // preview: the congruent tile still waits, the others stream.
        let mut f = frontier(true, true).unwrap();
        assert!(!f.dag.exact[0].is_empty() && f.dag.predecessors[0] > 0);
        assert!(!f.needs_draw_floor());
        assert_eq!(f.ready, BTreeSet::from([1, 2, 3, 4, 5]));
        let (_, plan) = make_dag(coarse, coarse, true);
        let skipped: Vec<_> = plan.units[4..]
            .iter()
            .flat_map(|u| f.observe(4, u.output_rect, &VALID.repeat(64 * 32), &plan))
            .collect();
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
        let mut view = NativeView {
            tiles: vec![],
            mesh_cells: 1,
            max_err_micro_px: 0,
            row_streaming: true,
            resolved_ifd: 0,
            proj_points: 0,
        };
        let mut plan = Plan {
            window: Rect::new(0, 0, 100, 100),
            units: vec![],
            blocks: BTreeMap::new(),
            block_to_units: BTreeMap::new(),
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
            view.tiles.push(TileMesh::from_parts(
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
                native_tile: Some(tile),
                histogram_only: false,
                warps: None,
            });
        }
        let scenes: Vec<_> = (0..rects.len()).collect();
        let camera = Camera3857 {
            bounds: [0., 0., 100., 100.],
            width: 100,
            height: 100,
        };
        (OverlapDag::build(&view, &scenes, camera).unwrap(), plan)
    }

    fn stack_frontier(scenes: usize, dropped: &[u32]) -> (Option<MosaicFrontier>, Plan) {
        let (dag, plan) = congruent_stack(MeshLevel::Underlay, scenes);
        let host = Host {
            dropped,
            coarse_preview: true,
            drops_unreported: false,
        };
        let f =
            MosaicFrontier::new_with_resumed(dag, &plan, |_| false, |_| None, |_| false, host, 0);
        (f, plan)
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
        let f =
            MosaicFrontier::new_with_resumed(dag, &plan, |_| false, |_| None, |_| false, host, 0);
        assert!(f.is_none(), "nothing waits: the standard scheduler runs");
        // Acknowledged (even with no drops), the same stack defers.
        assert!(!stack_frontier(3, &[]).0.unwrap().deferred.is_empty());
    }

    fn valid_tile() -> Vec<u8> {
        VALID.repeat(32 * 32)
    }

    #[test]
    fn a_coarse_tile_dropped_before_the_dag_never_witnesses() {
        let whole = Rect::new(0, 0, 32, 32);
        // No drop: the top coarse tile cancels both lower coarse tiles.
        let (f, plan) = stack_frontier(3, &[]);
        let mut f = f.unwrap();
        assert_eq!(f.ready, BTreeSet::from([2]));
        let mut skipped = f.observe(2, whole, &valid_tile(), &plan);
        skipped.sort_by_key(|r| r.start);
        assert_eq!(skipped, vec![0..1, 1..2]);
        // Two scenes, top dropped: the lower tile waits on nothing.
        assert!(stack_frontier(2, &[1]).0.is_none());
        // Three scenes, top dropped: the middle tile's only witness is gone,
        // so it streams at once; the bottom one waits on the middle, which is
        // drawn, and never on the dropped top tile.
        let (f, plan) = stack_frontier(3, &[2, 2, 99]);
        let mut f = f.unwrap();
        assert_eq!(f.ready, BTreeSet::from([1, 2]));
        assert!(f.observe(2, whole, &valid_tile(), &plan).is_empty());
        assert!(
            !f.ready.contains(&0),
            "the dropped tile neither cancels nor releases"
        );
        assert_eq!(f.observe(1, whole, &valid_tile(), &plan), vec![0..1]);
        // Its validity is still the data's own.
        assert_eq!(f.completed(2).map(|c| c.2), Some(None));
    }

    #[test]
    fn a_coarse_tile_dropped_after_the_dag_releases_its_waiting_tiles() {
        let whole = Rect::new(0, 0, 32, 32);
        let (f, plan) = stack_frontier(2, &[]);
        let mut f = f.unwrap();
        assert!(!f.ready.contains(&0));
        assert!(f.drop_tiles(&[1], &plan).is_empty());
        assert!(f.ready.contains(&0), "released for fetching");
        // Repeated and unknown reports change nothing; the dropped tile's
        // own data cancels nothing.
        assert!(f.drop_tiles(&[1, 7], &plan).is_empty());
        assert!(f.observe(1, whole, &valid_tile(), &plan).is_empty());
        assert!(f.skipped.is_empty());

        // Screen-grid edges (coarse preview not certified): a host that
        // reports late, after the top tile's first strip already cancelled
        // tile 0. That cancellation is final; the valid cells are revoked, so
        // tile 1 (under the second strip) is released exactly once instead.
        let (frontier, plan) = make_fixture(MeshLevel::Underlay, MeshLevel::Underlay, false);
        let mut f = frontier.unwrap();
        let strip = |i: usize| (plan.units[4 + i].output_rect, VALID.repeat(64 * 32));
        let (r, data) = strip(0);
        assert_eq!(f.observe(4, r, &data, &plan), vec![0..1]);
        assert!(!f.ready.contains(&1));
        assert!(f.drop_tiles(&[4], &plan).is_empty());
        assert!(f.ready.contains(&1));
        assert!(f.dag.predecessors.iter().all(|&n| n == 0));
        let (r, data) = strip(1);
        assert!(
            f.observe(4, r, &data, &plan).is_empty(),
            "no cancellation by a dropped tile"
        );
        assert_eq!(f.skipped, BTreeSet::from([0]));
        assert!(!f.needs_draw_floor());
    }

    #[test]
    fn a_dropped_tile_cancelled_later_resolves_its_lower_tiles_once() {
        let whole = Rect::new(0, 0, 32, 32);
        // Screen-grid edges only (preview not certified): every edge counts.
        let (dag, plan) = stack(MeshLevel::Underlay, 4, true);
        assert!((0..3).all(|t| dag.screen_edge(t)));
        let mut f = MosaicFrontier::new_with_resumed(
            dag,
            &plan,
            |_| false,
            |_| None,
            |_| false,
            Host::default(),
            0,
        )
        .unwrap();
        assert_eq!(f.dag.predecessors, [3, 2, 1, 0]);
        // Tile 2 is dropped before it streams: its lower tiles' counts drop
        // once now, and it still waits on tile 3 as a target. Tile 3 then
        // cancels tiles 0, 1 and 2; tile 2's cancellation must not resolve
        // tiles 0 and 1 a second time (a debug assertion guards underflow).
        assert!(f.drop_tiles(&[2], &plan).is_empty());
        assert_eq!(f.dag.predecessors, [2, 1, 1, 0]);
        assert!(!f.ready.contains(&2));
        let mut skipped = f.observe(3, whole, &valid_tile(), &plan);
        skipped.sort_by_key(|r| r.start);
        assert_eq!(skipped, vec![0..1, 1..2, 2..3]);
        assert!(f.dag.predecessors.iter().all(|&n| n == 0));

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
            assert_eq!(dag.predecessors[0], 3);
            let host = Host {
                dropped: if at_creation { &[1] } else { &[] },
                ..Host::default()
            };
            let mut f = MosaicFrontier::new_with_resumed(
                dag,
                &plan,
                |_| false,
                |_| None,
                |_| false,
                host,
                0,
            )
            .unwrap();
            if !at_creation {
                assert!(f.drop_tiles(&[1], &plan).is_empty());
            }
            assert_eq!(f.dag.predecessors[0], 2);
            assert_eq!(f.observe(3, whole, &valid_tile(), &plan), vec![1..2]);
            assert_eq!(
                f.dag.predecessors[0], 1,
                "M's cancellation resolved L twice"
            );
            assert!(!f.ready.contains(&0));
            assert_eq!(f.observe(2, whole, &valid_tile(), &plan), vec![0..1]);
        }
    }

    #[test]
    fn congruent_border_pinhole_releases_the_lower_before_response_end() {
        for (x, y) in [(0, 0), (63, 0), (0, 63), (63, 63)] {
            let (frontier, plan) = make_fixture(MeshLevel::Fine, MeshLevel::Fine, true);
            let mut f = frontier.unwrap();
            assert!(!f.dag.exact[0].is_empty() && !f.ready.contains(&0));
            for unit in &plan.units[4..] {
                let r = unit.output_rect;
                let mut data = VALID.repeat(r.area() as usize);
                if (r.y0..r.y1).contains(&y) {
                    let i = ((y - r.y0) * r.width() + x) as usize * 4;
                    data[i..i + 4].fill(0);
                }
                let skipped = f.observe(4, r, &data, &plan);
                assert!(!skipped.iter().any(|s| s.contains(&0)));
                assert_eq!(f.ready.contains(&0), y < r.y1);
            }
        }
    }

    #[test]
    fn partial_shared_edge_at_t_junction_is_not_a_witness() {
        let (frontier, _) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let f = frontier.unwrap();
        // Tile 3 meets the middle of the upper west edge, with different endpoints.
        assert!(f.dag.exact[3].is_empty());
        assert!(f.ready.contains(&3));
        assert!(!f.dag.successors[4].contains(&3));
    }

    #[test]
    fn pinned_analytics_tiles_and_histogram_only_units_never_wait() {
        let fine = MeshLevel::Fine;
        let (dag, mut plan) = make_dag(fine, fine, false);
        // Tile 1 still counts for analytics. It must run immediately.
        let f = MosaicFrontier::new(dag.unwrap(), &plan, |t| t == 1, |_| None, 0).unwrap();
        assert!(f.ready.contains(&1) && !f.ready.contains(&0));
        // A resident upper texture streams no validity: tiles under it wait on nothing.
        for u in &mut plan.units[4..] {
            u.histogram_only = true;
        }
        let (dag, _) = make_dag(fine, fine, false);
        assert!(MosaicFrontier::new(dag.unwrap(), &plan, |_| false, |_| None, 0).is_none());
    }

    #[test]
    fn recorded_validity_of_a_resident_upper_cancels_before_any_fetch() {
        let fine = MeshLevel::Fine;
        let (_, mut plan) = make_dag(fine, fine, false);
        // The top texture is resident: it only feeds analytics in this query.
        for u in &mut plan.units[4..] {
            u.histogram_only = true;
        }
        let (dag, _) = make_dag(fine, fine, false);
        let known = |t| (t == 4).then_some(None);
        let mut f = MosaicFrontier::new(dag.unwrap(), &plan, |_| false, known, 0).unwrap();
        assert!(!f.ready.contains(&0) && !f.ready.contains(&1));
        assert_eq!(f.preload(&plan), vec![1..2, 0..1]);
        assert_eq!(f.completed(4), None);
        // A pinhole recorded in the resident texture keeps its lower tile.
        let (dag, _) = make_dag(fine, fine, false);
        let known = |t| (t == 4).then_some(Some(Rect::new(12, 12, 13, 13)));
        let mut f = MosaicFrontier::new(dag.unwrap(), &plan, |_| false, known, 0).unwrap();
        assert_eq!(f.preload(&plan), vec![1..2]);
        assert!(f.ready.contains(&0));
    }

    #[test]
    fn validity_is_recorded_per_binding_group_and_expression() {
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let other = rg_expr::Program::compile(&rg_expr::Expr::band(1)).unwrap();
        let inputs = [InputBinding::auto(SourceId(1), 0)];
        let mut cache = ValidityCache::default();
        cache.insert(&inputs, &program, (0, 1, 2), Some(Rect::new(0, 0, 1, 1)));
        assert_eq!(
            cache.get(&inputs, &program, (0, 1, 2)),
            Some(Some(Rect::new(0, 0, 1, 1)))
        );
        assert_eq!(cache.get(&inputs, &other, (0, 1, 2)), None);
        assert_eq!(cache.get(&inputs, &program, (0, 2, 2)), None);
        cache.invalidate(SourceId(1));
        assert_eq!(cache.get(&inputs, &program, (0, 1, 2)), None);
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
        use cogzilla_codec::{ByteOrder, Compression, PlanarConfig, Predictor};
        rg_plan::PlannedBlock {
            key,
            offset: key.chunk * 10,
            compressed_len: 10,
            spec: rg_format::BlockSpec {
                width: 1,
                height: 1,
            depth: 1,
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
            needed_rows: 1,
        }
    }

    #[test]
    fn a_block_that_fed_an_executed_unit_is_not_cancelled() {
        use crate::retention::{DrainPolicy, RangeUse};
        use crate::{Config, Engine, FetchKind};
        use rg_core::FetchId;
        use rg_plan::CoalescedBlock;
        let (frontier, mut plan) = fixture(MeshLevel::Fine, MeshLevel::Fine);
        let key = BlockKey::tiff(SourceId(1), 0, 0);
        for pos in [0, 4] {
            plan.units[pos].deps.push(rg_plan::BlockDep {
                input_idx: 0,
                block: key,
                slice: 0,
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
        let mut f = frontier.unwrap();
        // The upper unit already executed with every row it needed.
        f.uses = [(key, 1)].into();
        f.skipped.insert(0);
        q.frontier = Some(f);
        q.plan = Some(plan);
        let id = FetchId(7);
        engine.fetches.insert(
            id,
            FetchKind::CoalescedBlocks {
                source: key.source,
                start: 0,
                cursor: 5,
                expected_end: 10,
                blocks: vec![CoalescedBlock {
                    key,
                    object: rg_core::ObjectId(key.source.0),
                    offset: 0,
                    len: 10,
                }],
                finished: vec![false],
                usage: RangeUse::Foreground,
                drain_policy: DrainPolicy::default(),
            },
        );
        engine.skip_units(vec![0..1]);
        // The truncation check still applies to this GET.
        assert!(!engine.fetches[&id].is_background());
        assert!(engine.pending_actions.is_empty());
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
            let mut view = NativeView {
                tiles: vec![],
                mesh_cells: 1,
                max_err_micro_px: 0,
                row_streaming: true,
                resolved_ifd: 0,
                proj_points: 0,
            };
            let mut plan = Plan {
                window: Rect::new(0, 0, 100, 100),
                units: vec![],
                blocks: BTreeMap::new(),
                block_to_units: BTreeMap::new(),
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
                view.tiles.push(TileMesh::from_parts(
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
                let tile = view.tiles[t].tile;
                plan.units.push(PlannedUnit {
                    id: UnitId(idx as u32),
                    order_idx: idx,
                    output_rect: Rect::new(0, 0, tile.valid_rect.width(), tile.valid_rect.height()),
                    deps: vec![],
                    native_tile: Some(tile),
                    histogram_only: false,
                    warps: None,
                });
            }
            let scenes = tiles.map(|t| t.1);
            let dag = OverlapDag::build(&view, &scenes, camera).unwrap();
            let mut f = MosaicFrontier::new(dag, &plan, |_| false, |_| None, 1).unwrap();
            assert!(!f.ready.contains(&1));
            let mut data = VALID.repeat(32 * 32);
            if hole {
                // Overview texels 3..6 cover world 26..40, around the lower tile.
                for y in 3..6 {
                    for x in 3..6 {
                        data[(y * 32 + x) * 4..][..4].fill(0);
                    }
                }
            }
            assert!(
                f.observe(1, Rect::new(0, 0, 32, 32), &data, &plan)
                    .is_empty()
            );
            f.ready.contains(&1)
        };
        assert!(run(true));
        assert!(!run(false));
    }

    #[test]
    fn dead_ranges_are_released_only_when_every_unfinished_block_is_dead() {
        use crate::retention::{DrainPolicy, RangeUse};
        use crate::{Action, Config, Engine, FetchKind};
        use rg_core::FetchId;
        use rg_plan::CoalescedBlock;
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
        let mut f = frontier.unwrap();
        let keys = [0, 1, 2, 3].map(|block_idx| BlockKey::tiff(SourceId(1), 0, block_idx));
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
                slice: 0,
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
        f.uses = keys.map(|key| (key, 1)).into();
        q.frontier = Some(f);
        q.plan = Some(plan);
        let coalesced = |start, cursor, end, blocks: &[BlockKey], finished: Vec<bool>| {
            FetchKind::CoalescedBlocks {
                source: keys[0].source,
                start,
                cursor,
                expected_end: end,
                blocks: blocks
                    .iter()
                    .map(|&key| CoalescedBlock {
                        key,
                        object: rg_core::ObjectId(key.source.0),
                        offset: key.chunk * 10,
                        len: 10,
                    })
                    .collect(),
                finished,
                usage: RangeUse::Foreground,
                drain_policy: DrainPolicy::default(),
            }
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
        assert!(q.failed.is_none());
        assert_eq!(q.stats.bytes_ingested_blocks, 5);
        assert!(engine.pending_actions.is_empty());
    }

    #[test]
    fn resumed_prefix_tile_never_cancels_lower_or_publishes_validity() {
        // Upper tile 4 has a retained GPU prefix (rows 0..1 unobserved) and
        // streams only its suffix (rows 1..4). Even if every suffix pixel is
        // valid, row 0 may have nodata, so tile 4 must never cancel lower
        // tiles 0/1 and must never publish a completed validity certificate.
        for exact in [false, true] {
            let (Some(dag), plan) = make_dag(MeshLevel::Fine, MeshLevel::Fine, exact) else {
                panic!("expected dag");
            };
            let mut f = MosaicFrontier::new_with_resumed(
                dag,
                &plan,
                |_| false,
                |_| None,
                |t| t == 4,
                Host::default(),
                0,
            )
            .expect("frontier");
            let preloaded = f.preload(&plan);
            assert!(preloaded.is_empty());
            // Observe all scheduled strips of upper tile 4 as 100% VALID.
            for pos in f.units[4].clone() {
                let r = plan.units[pos].output_rect;
                let data: Vec<u8> = VALID
                    .into_iter()
                    .cycle()
                    .take((r.width() * r.height() * 4) as usize)
                    .collect();
                let skipped = f.observe(4, r, &data, &plan);
                assert!(
                    skipped.is_empty(),
                    "resumed upper tile must not cancel lower tiles (exact={exact})"
                );
            }
            assert!(
                f.completed(4).is_none(),
                "resumed upper tile must not publish a validity certificate (exact={exact})"
            );
            // Lower tiles 0 and 1 must be released and runnable.
            for lower in [0, 1] {
                for pos in f.units[lower].clone() {
                    assert!(
                        f.ready.contains(&pos),
                        "lower tile {lower} must be released after resumed upper completes (exact={exact})"
                    );
                }
            }
        }
    }
}
