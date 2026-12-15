//! Per-query mosaic frontier: which lower tiles may skip or start, from the
//! strips an execution engine reports back.
use crate::{OverlapDag, ScreenMask};
use rg_core::{BlockKey, Rect, SourceId, r32ui};
use rg_mesh::MeshLevel;
use rg_plan::{NativeTileSpec, Plan};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

/// Executed-strip progress of the native tiles of a plan.
pub trait StripProgress {
    /// Strips of native tile `tile_id` that have not executed.
    fn strips_left(&self, tile_id: u32) -> u32;
}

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

/// What the host and the static planner tell a new [`MosaicFrontier`].
#[derive(Default)]
pub struct Host {
    /// The manifest's coarse level may preview it below the draw floor
    /// ([`crate::MosaicLayout::coarse_preview`]). That preview is drawn
    /// smaller than the floor the padded screen grid assumes, so while it
    /// holds a coarse tile is cancelled only by exact coarse witnesses.
    pub coarse_preview: bool,
}

/// Streamed coarse evidence of a scene whose every coarse tile streams.
#[derive(Default)]
struct Overview {
    left: usize,
    footprint: ScreenMask,
    nodata: ScreenMask,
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

pub struct MosaicFrontier {
    dag: Arc<OverlapDag>,
    counts: FrontierCounts,
    units: Vec<Range<usize>>,
    invalid: Vec<Option<Rect>>,
    layers: BTreeMap<(usize, MeshLevel), CoverageLayer>,
    /// Plan positions released for admission and not yet drained by [`Self::take_released`].
    released: Vec<usize>,
    #[cfg(any(test, feature = "test-util"))]
    released_log: BTreeSet<usize>,
    // Each offset bucket counts aliases separately so one release cannot un-fence another block.
    blocked: BTreeMap<(SourceId, rg_core::ObjectId, u64), BTreeMap<BlockKey, u64>>,
    max_block_len: u64,
    /// Recorded validity of resident textures that stream nothing.
    known: Vec<Option<Option<Rect>>>,
    /// Tiles whose prefix rows the host retained from an earlier view and this
    /// plan skips. Their unobserved prefix may hold nodata, so they never
    /// witness coverage or publish validity.
    resumed: Vec<bool>,
    /// Tiles this frontier cancelled.
    cancelled: Vec<bool>,
    /// Committed streamed witnesses. Their strips still execute for display.
    witnessed: BTreeSet<usize>,
    /// Every painter scene in the view.
    scenes: BTreeSet<usize>,
    /// Streamed coarse evidence of scenes whose every coarse tile streams.
    overviews: BTreeMap<usize, Overview>,
}

/// Alias for the unit ranges a preload proves hidden before admission starts.
pub type InitialReleases = Vec<Range<usize>>;

/// A frontier whose resident-texture validity has not been applied yet. It can
/// only be turned into a usable [`MosaicFrontier`] by [`Self::preload`], which
/// consumes it, so preloading cannot be skipped or replayed.
pub struct UnprimedFrontier(MosaicFrontier);

impl UnprimedFrontier {
    /// `pinned(tile)` marks lower tiles that must execute regardless of
    /// coverage, e.g. because footprint-precedence analytics still count them.
    /// `known(tile)` returns the invalid-texel bounds recorded for a resident
    /// texture, if any. Call [`Self::preload`] before admission.
    ///
    /// Without a [`Host`] the host acknowledged that it dropped nothing.
    pub fn new(
        dag: impl Into<Arc<OverlapDag>>,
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
    /// only a suffix because the host already holds their prefix rows, and
    /// the host's drops and preview certificate (`host`).
    pub fn new_with_resumed(
        dag: impl Into<Arc<OverlapDag>>,
        plan: &Plan,
        pinned: impl Fn(usize) -> bool,
        known: impl Fn(usize) -> Option<Option<Rect>>,
        is_resumed: impl Fn(usize) -> bool,
        host: Host,
        coarse_units: usize,
    ) -> Option<Self> {
        MosaicFrontier::build(dag, plan, pinned, known, is_resumed, host, coarse_units).map(Self)
    }

    /// Only an unconditionally scheduled, non-resumed upper tile may be a
    /// witness. In particular a tile that may itself be skipped cannot donate.
    pub fn seed_all_valid(&mut self, confirmed: &BTreeSet<u32>) {
        let f = &mut self.0;
        for &id in confirmed {
            let t = id as usize;
            if t < f.units.len() && !f.units[t].is_empty() && !f.resumed[t] && !f.counts.waiting(t)
            {
                f.witnessed.insert(t);
            }
        }
    }

    /// See [`MosaicFrontier::needs_draw_floor`].
    pub fn needs_draw_floor(&self) -> bool {
        self.0.needs_draw_floor()
    }

    /// The shared overlap graph (tests).
    #[cfg(any(test, feature = "test-util"))]
    pub fn dag(&self) -> &Arc<OverlapDag> {
        &self.0.dag
    }

    /// Apply the recorded validity of resident textures, exactly once.
    /// Returns the primed frontier and the unit ranges this already proves hidden.
    pub fn preload(
        mut self,
        plan: &Plan,
        table: &impl StripProgress,
    ) -> (MosaicFrontier, InitialReleases) {
        let skipped = self.0.apply_preload(plan, table);
        (self.0, skipped)
    }
}

impl MosaicFrontier {
    fn build(
        dag: impl Into<Arc<OverlapDag>>,
        plan: &Plan,
        pinned: impl Fn(usize) -> bool,
        known: impl Fn(usize) -> Option<Option<Rect>>,
        is_resumed: impl Fn(usize) -> bool,
        host: Host,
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
        let coarse = |l: usize| dag.tiles()[l].level == MeshLevel::Underlay;
        // A certified coarse preview is drawn below the floor that screen-grid
        // proofs assume: keep its coarse tiles off the screen path.
        let coarse_screen = |l: usize| host.coarse_preview && coarse(l) && dag.screen_edge(l);
        let mut counts = FrontierCounts::new(&dag);
        for l in (0..n).filter(|&l| pinned(l) || waits_outside[l] || coarse_screen(l)) {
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
        let resumed: Vec<bool> = (0..n)
            .map(|t| !units[t].is_empty() && is_resumed(t))
            .collect();
        // Tiles that will never supply evidence resolve their screen-grid
        // successors now: a dropped tile exactly once, here.
        for (t, range) in units.iter().enumerate() {
            if range.is_empty() && known[t].is_none() {
                for &l in dag.successors(t) {
                    counts.resolve_one(l);
                }
            }
        }
        for (t, (tile, range)) in dag.tiles().iter().zip(&units).enumerate() {
            if let Some(layer) = layers.get_mut(&(tile.scene, tile.level)) {
                if range.is_empty() || resumed[t] {
                    // A resident texture streams nothing in this query, a
                    // resumed tile omits its prefix rows, and a dropped tile is
                    // never drawn. Keep its entire filter support outstanding
                    // so it never falsely certifies coverage (preload may still
                    // supply recorded validity).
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
        let viable = |u: usize| !resumed[u] && (!units[u].is_empty() || known[u].is_some());
        for l in 0..n {
            if counts.waiting(l)
                && dag
                    .exact(l)
                    .iter()
                    .any(|region| !region.candidates.iter().any(|&u| viable(u)))
            {
                counts.release(l);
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
        let scenes: BTreeSet<_> = dag.tiles().iter().map(|t| t.scene).collect();
        let mut overviews = BTreeMap::<usize, Overview>::new();
        let mut partial = BTreeSet::new();
        for (t, (tile, range)) in dag.tiles().iter().zip(&units).enumerate() {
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
            for (row, mask) in o.footprint.0.iter_mut().zip(&tile.needed_cells.0) {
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
                    .entry((key.source, p.object, p.offset))
                    .or_default()
                    .insert(key, p.offset.saturating_add(len));
            }
        }
        let invalid = (0..n)
            .map(|t| {
                resumed[t].then(|| {
                    let r = dag.tiles()[t].spec.valid_rect;
                    Rect::new(0, 0, r.width(), r.height())
                })
            })
            .collect();
        Some(Self {
            blocked,
            max_block_len,
            layers,
            invalid,
            dag,
            counts,
            units,
            released: ready.into_iter().collect(),
            #[cfg(any(test, feature = "test-util"))]
            released_log: BTreeSet::new(),
            known,
            resumed,
            cancelled: vec![false; n],
            witnessed: BTreeSet::new(),
            scenes,
            overviews,
        })
    }

    /// The shared overlap graph (tests).
    #[cfg(any(test, feature = "test-util"))]
    pub fn dag(&self) -> &Arc<OverlapDag> {
        &self.dag
    }

    /// Positions released for admission since the last call, in release order.
    pub fn take_released(&mut self) -> Vec<usize> {
        let out = std::mem::take(&mut self.released);
        #[cfg(any(test, feature = "test-util"))]
        self.released_log.extend(out.iter().copied());
        out
    }

    /// Every position released so far (tests).
    #[cfg(any(test, feature = "test-util"))]
    pub fn ready_set(&mut self) -> BTreeSet<usize> {
        self.take_released();
        self.released_log.clone()
    }

    /// Unresolved predecessors of every tile (tests).
    #[cfg(any(test, feature = "test-util"))]
    pub fn remaining(&self) -> Vec<u32> {
        self.counts.remaining.clone()
    }

    /// Tiles this frontier cancelled (tests).
    #[cfg(any(test, feature = "test-util"))]
    pub fn cancelled_tiles(&self) -> BTreeSet<usize> {
        (0..self.cancelled.len())
            .filter(|&t| self.cancelled[t])
            .collect()
    }

    /// Whether tile `t` streams units in this query (tests).
    #[cfg(any(test, feature = "test-util"))]
    pub fn streams(&self, t: usize) -> bool {
        !self.units[t].is_empty()
    }

    /// Whether any streamed tile may still be cancelled through the padded
    /// screen grid (no exact witness), so the host must hold the drawable
    /// floor ([`crate::MOSAIC_MIN_DRAW_FRACTION`]). Pinned tiles, tiles that
    /// stream nothing, and exact-witness edges never need it.
    pub fn needs_draw_floor(&self) -> bool {
        (0..self.dag.tiles().len()).any(|t| {
            self.counts.waiting(t) && self.dag.exact(t).is_empty() && !self.units[t].is_empty()
        })
    }

    /// Whether tile `t` has already resolved its screen-grid successors'
    /// predecessor count: it streams nothing, completed, or was cancelled.
    /// Apply the recorded validity of resident textures (once, via
    /// [`UnprimedFrontier::preload`]).
    fn apply_preload(&mut self, plan: &Plan, table: &impl StripProgress) -> Vec<Range<usize>> {
        let mut events = Vec::new();
        for t in 0..self.known.len() {
            if self.resumed[t] {
                events.push((t, true, false));
                continue;
            }
            if self.witnessed.contains(&t) {
                let tile = &self.dag.tiles()[t];
                if let Some(layer) = self.layers.get_mut(&(tile.scene, tile.level)) {
                    let interior = self.dag.interior(tile.scene, tile.level).unwrap();
                    for i in self.units[t].clone() {
                        layer.arrive(
                            interior,
                            &tile.invalid_cells(plan.units[i].output_rect),
                            &ScreenMask::default(),
                        );
                    }
                }
                events.push((t, true, true));
                continue;
            }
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
    fn strips_left(&self, t: usize, table: &impl StripProgress) -> u32 {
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
        table: &impl StripProgress,
    ) -> Option<(usize, NativeTileSpec, Option<Rect>)> {
        let tile = &self.dag.tiles()[t];
        (!self.resumed[t]
            && !self.cancelled[t]
            && !self.units[t].is_empty()
            && self.strips_left(t, table) == 0)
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
    fn exact_coverage(&self, lower: usize, table: &impl StripProgress) -> Option<bool> {
        let mut pending = false;
        for region in self.dag.exact(lower) {
            let mut viable = region
                .candidates
                .iter()
                .copied()
                .filter(|&u| {
                    !self.resumed[u]
                        && (!self.units[u].is_empty() || self.known[u].is_some())
                        && self.invalid[u].is_none_or(|r| r.intersect(region.footprint).is_none())
                })
                .peekable();
            if viable.peek().is_none() {
                return Some(false);
            }
            pending |=
                !viable.any(|u| self.witnessed.contains(&u) || self.strips_left(u, table) == 0);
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
        table: &impl StripProgress,
    ) -> Vec<Range<usize>> {
        let complete = self.strips_left(t, table) == 0;
        if self.witnessed.contains(&t) {
            if complete && self.finish_overview_tile(t) {
                self.release_predicted_failures(plan);
            }
            return Vec::new();
        }
        if self.resumed[t] {
            // The prefix was never observed in this query: this tile can
            // neither certify coverage nor contribute valid cells to its layer.
            return self.propagate(vec![(t, true, complete)], plan, table);
        }
        let tile = &self.dag.tiles()[t];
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
        if let Some(rect) = invalid
            && tile.level == MeshLevel::Underlay
            && let Some(o) = self.overviews.get_mut(&tile.scene)
        {
            for (row, mask) in o.nodata.0.iter_mut().zip(tile.invalid_cells(rect).0) {
                *row |= mask;
            }
        }
        if complete && self.finish_overview_tile(t) {
            self.release_predicted_failures(plan);
        }
        self.propagate(
            vec![(t, invalid.is_some() || complete, complete)],
            plan,
            table,
        )
    }

    /// Resolve successors after `(tile, exact evidence changed, complete)` events.
    fn propagate(
        &mut self,
        mut events: Vec<(usize, bool, bool)>,
        plan: &Plan,
        table: &impl StripProgress,
    ) -> Vec<Range<usize>> {
        let mut skipped = Vec::new();
        let mut overview_done = false;
        let dag = Arc::clone(&self.dag);
        while let Some((upper, exact_changed, complete)) = events.pop() {
            for &l in dag.successors(upper) {
                if !self.counts.waiting(l) || self.units[l].is_empty() {
                    continue;
                }
                let covered = if !dag.exact(l).is_empty() {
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
                    self.cancelled[l] = true;
                    skipped.push(self.units[l].clone());
                    // A skipped tile never supplies its own validity evidence.
                    let r = dag.tiles()[l].spec.valid_rect;
                    self.invalid[l] = Some(Rect::new(0, 0, r.width(), r.height()));
                    events.push((l, true, true));
                    // Higher coarse data hides a cancelled coarse tile, so it
                    // adds no nodata to its scene's overview.
                    overview_done |= self.finish_overview_tile(l);
                } else if !self.counts.waiting(l) {
                    self.release(l, plan);
                }
            }
        }
        if overview_done {
            self.release_predicted_failures(plan);
        }
        skipped
    }

    /// Record that coarse tile `t` has finished (observed, witnessed, or
    /// cancelled) in its scene's overview, returning `true` when that scene's
    /// overview has no remaining coarse tiles.
    fn finish_overview_tile(&mut self, t: usize) -> bool {
        let tile = &self.dag.tiles()[t];
        if tile.level != MeshLevel::Underlay {
            return false;
        }
        let Some(o) = self.overviews.get_mut(&tile.scene) else {
            return false;
        };
        o.left = o
            .left
            .checked_sub(1)
            .expect("overview tile finished with zero remaining tiles");
        o.left == 0
    }

    /// Admit every unit of a tile that no longer waits on coverage evidence.
    fn release(&mut self, l: usize, plan: &Plan) {
        self.counts.release(l);
        for pos in self.units[l].clone() {
            self.released.push(pos);
            for dep in &plan.units[pos].deps {
                let key = dep.block;
                let start = (
                    key.source,
                    plan.blocks[&key].object,
                    plan.blocks[&key].offset,
                );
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
        for l in 0..self.dag.tiles().len() {
            let lower = &self.dag.tiles()[l];
            if !self.counts.waiting(l) || self.units[l].is_empty() || lower.level != MeshLevel::Fine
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
                (0..ScreenMask::SIDE).any(|y| lower.needed_cells.0[y] & any.0[y] & !good.0[y] != 0);
            if known && fails {
                self.release(l, plan);
            }
        }
    }

    pub fn allows_gap(
        &self,
        source: SourceId,
        object: rg_core::ObjectId,
        start: u64,
        end: u64,
    ) -> bool {
        if start >= end {
            return true;
        }
        let earliest = start.saturating_sub(self.max_block_len);
        !self
            .blocked
            .range((source, object, earliest)..(source, object, end))
            .any(|(_, ends)| ends.values().any(|&e| e > start))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::UnitId;
    use rg_plan::{
        Camera3857, MeshVertex, NativeOutput, PlanKind, PlannedUnit, TileMesh, UnitKind,
    };

    const VALID: [u8; 4] = r32ui::encode(0.0).to_le_bytes();

    struct StubProgress(Vec<u32>);

    impl StubProgress {
        fn complete_strip(&mut self, tile_id: usize) {
            self.0[tile_id] = self.0[tile_id].checked_sub(1).expect("strip underflow");
        }
    }

    impl StripProgress for StubProgress {
        fn strips_left(&self, tile_id: u32) -> u32 {
            self.0[tile_id as usize]
        }
    }

    struct TileDef {
        level: MeshLevel,
        scene: usize,
        world: [f64; 4],
        size: u32,
        strips: u32,
    }

    fn build_plan(tiles: &[TileDef], order: &[usize]) -> (OverlapDag, Plan, StubProgress) {
        let camera = Camera3857 {
            bounds: [0.0, 0.0, 100.0, 100.0],
            width: 100,
            height: 100,
        };
        let mut meshes = Vec::with_capacity(tiles.len());
        let mut strips_left = Vec::with_capacity(tiles.len());
        for (id, def) in tiles.iter().enumerate() {
            let [x, y, r, t] = def.world;
            let n = def.size as f64;
            let spec = NativeTileSpec {
                tile_id: id as u32,
                primary_ifd: u16::from(def.level == MeshLevel::Underlay),
                tx: 0,
                ty: 0,
                valid_rect: Rect::new(0, 0, def.size, def.size),
            };
            let vertex = |p: [f64; 2], px: [f64; 2]| MeshVertex {
                off_hi: p.map(|v| v as f32),
                off_lo: [0.0; 2],
                px: px.map(|v| v as f32),
            };
            meshes.push(TileMesh::from_parts(
                spec,
                def.level,
                [0.0; 2],
                vec![
                    vertex([x, y], [0.0, 0.0]),
                    vertex([r, y], [n, 0.0]),
                    vertex([r, t], [n, n]),
                    vertex([x, t], [0.0, n]),
                ],
                vec![0, 1, 2, 0, 2, 3],
            ));
            strips_left.push(def.strips);
        }

        let mut plan = Plan {
            order: Default::default(),
            accumulators: vec![],
            window: Rect::new(0, 0, 100, 100),
            units: vec![],
            blocks: BTreeMap::new(),
            block_to_units: BTreeMap::new(),
            kind: PlanKind::Native,
        };
        for &tile_id in order {
            let def = &tiles[tile_id];
            let spec = meshes[tile_id].tile;
            assert_eq!(def.size % def.strips, 0);
            let strip_h = def.size / def.strips;
            for s in 0..def.strips {
                let idx = plan.units.len();
                let y0 = s * strip_h;
                plan.units.push(PlannedUnit {
                    scene: Default::default(),
                    id: UnitId(idx as u32),
                    order_idx: idx,
                    output_rect: Rect::new(0, y0, def.size, y0 + strip_h),
                    deps: vec![],
                    kind: UnitKind::Native {
                        tile: spec,
                        output: NativeOutput::Display,
                    },
                });
            }
        }
        let scenes: Vec<usize> = tiles.iter().map(|t| t.scene).collect();
        let dag = OverlapDag::build(&meshes, &scenes, camera).expect("expected overlap dag");
        (dag, plan, StubProgress(strips_left))
    }

    fn strip_data_with_hole(rect: Rect, hole: Option<Rect>) -> Vec<u8> {
        let mut data = VALID.repeat(rect.area() as usize);
        if let Some(h) = hole.and_then(|h| h.intersect(rect)) {
            let w = rect.width() as usize;
            for y in h.y0..h.y1 {
                for x in h.x0..h.x1 {
                    let i = ((y - rect.y0) as usize * w + (x - rect.x0) as usize) * 4;
                    data[i..i + 4].fill(0);
                }
            }
        }
        data
    }

    #[test]
    fn resumed_overview_completion_excludes_scene_and_skips_prediction() {
        let tiles = [
            // 0: lower fine tile waiting on scene 1 fine
            TileDef {
                level: MeshLevel::Fine,
                scene: 0,
                world: [28.0, 28.0, 38.0, 38.0],
                size: 10,
                strips: 1,
            },
            // 1: resumed scene 1 underlay (2 strips)
            TileDef {
                level: MeshLevel::Underlay,
                scene: 1,
                world: [20.0, 20.0, 52.0, 84.0],
                size: 32,
                strips: 2,
            },
            // 2: non-resumed scene 1 underlay
            TileDef {
                level: MeshLevel::Underlay,
                scene: 1,
                world: [52.0, 20.0, 84.0, 84.0],
                size: 32,
                strips: 1,
            },
            // 3: scene 1 fine tile covering tile 0
            TileDef {
                level: MeshLevel::Fine,
                scene: 1,
                world: [20.0, 20.0, 84.0, 84.0],
                size: 64,
                strips: 1,
            },
        ];
        // Coarse prefix: tile 1 (2 units), tile 2 (1 unit); then fine tiles 0, 3.
        let (dag, plan, mut progress) = build_plan(&tiles, &[1, 2, 0, 3]);
        let (mut f, initial_skips) = UnprimedFrontier::new_with_resumed(
            dag,
            &plan,
            |_| false,
            |_| None,
            |t| t == 1,
            Host::default(),
            3,
        )
        .expect("frontier")
        .preload(&plan, &progress);
        assert!(initial_skips.is_empty());
        // Scene 1 has a resumed coarse tile, so its overview is partial and excluded.
        assert!(!f.overviews.contains_key(&1));
        let lower_unit = f.units[0].start;
        assert!(!f.ready_set().contains(&lower_unit));

        // Complete both strips of the resumed coarse tile and the sibling coarse tile.
        for unit_idx in f.units[1].clone() {
            progress.complete_strip(1);
            let rect = plan.units[unit_idx].output_rect;
            let data = strip_data_with_hole(rect, Some(Rect::new(0, 0, 32, 32)));
            assert!(f.observe(1, rect, &data, &plan, &progress).is_empty());
        }
        progress.complete_strip(2);
        let rect = plan.units[f.units[2].start].output_rect;
        let data = strip_data_with_hole(rect, Some(Rect::new(0, 0, 32, 32)));
        assert!(f.observe(2, rect, &data, &plan, &progress).is_empty());

        // Without a complete overview for scene 1, tile 0 stays waiting for fine evidence.
        assert!(!f.ready_set().contains(&lower_unit));
    }

    #[test]
    fn witnessed_overview_completion_decrements_once_on_final_strip_and_releases() {
        let tiles = [
            // 0: lower fine tile waiting on scene 1 fine
            TileDef {
                level: MeshLevel::Fine,
                scene: 0,
                world: [28.0, 28.0, 38.0, 38.0],
                size: 10,
                strips: 1,
            },
            // 1: scene 1 underlay covering tile 0 (will have nodata hole)
            TileDef {
                level: MeshLevel::Underlay,
                scene: 1,
                world: [20.0, 20.0, 84.0, 84.0],
                size: 32,
                strips: 1,
            },
            // 2: scene 1 fine covering tile 0
            TileDef {
                level: MeshLevel::Fine,
                scene: 1,
                world: [20.0, 20.0, 84.0, 84.0],
                size: 64,
                strips: 1,
            },
            // 3: scene 2 witnessed underlay disjoint from tile 0 (2 strips)
            TileDef {
                level: MeshLevel::Underlay,
                scene: 2,
                world: [56.0, 56.0, 92.0, 92.0],
                size: 32,
                strips: 2,
            },
        ];
        // Coarse prefix: tile 1 (1 unit), tile 3 (2 units); then fine tiles 0, 2.
        let (dag, plan, mut progress) = build_plan(&tiles, &[1, 3, 0, 2]);
        let mut unprimed =
            UnprimedFrontier::new(dag, &plan, |_| false, |_| None, 3).expect("frontier");
        unprimed.seed_all_valid(&BTreeSet::from([3]));
        let (mut f, initial_skips) = unprimed.preload(&plan, &progress);
        assert!(initial_skips.is_empty());
        assert_eq!(f.overviews[&1].left, 1);
        assert_eq!(f.overviews[&2].left, 1);

        let lower_unit = f.units[0].start;
        assert!(!f.ready_set().contains(&lower_unit));

        // Finish scene 1's underlay with a nodata hole over tile 0 (world 26..40 -> texels 3..10).
        progress.complete_strip(1);
        let r1 = plan.units[f.units[1].start].output_rect;
        let data1 = strip_data_with_hole(r1, Some(Rect::new(3, 3, 10, 10)));
        assert!(f.observe(1, r1, &data1, &plan, &progress).is_empty());
        assert_eq!(f.overviews[&1].left, 0);
        // Scene 2's witnessed overview is still unfinished, so tile 0 cannot release yet.
        assert_eq!(f.overviews[&2].left, 1);
        assert!(!f.ready_set().contains(&lower_unit));

        // First strip of witnessed tile 3 must not decrement `left` or release tile 0.
        let u3_first = f.units[3].start;
        let u3_second = u3_first + 1;
        progress.complete_strip(3);
        let r3_0 = plan.units[u3_first].output_rect;
        let data3_0 = strip_data_with_hole(r3_0, None);
        assert!(f.observe(3, r3_0, &data3_0, &plan, &progress).is_empty());
        assert_eq!(f.overviews[&2].left, 1);
        assert!(!f.ready_set().contains(&lower_unit));

        // Final strip of witnessed tile 3 finishes scene 2's overview and releases tile 0.
        progress.complete_strip(3);
        let r3_1 = plan.units[u3_second].output_rect;
        let data3_1 = strip_data_with_hole(r3_1, None);
        assert!(f.observe(3, r3_1, &data3_1, &plan, &progress).is_empty());
        assert_eq!(f.overviews[&2].left, 0);
        assert!(f.ready_set().contains(&lower_unit));
    }

    #[test]
    fn cancelled_overview_completion_finishes_scene_and_releases_predicted_failures() {
        let tiles = [
            // 0: lower fine tile waiting on scene 1 fine
            TileDef {
                level: MeshLevel::Fine,
                scene: 0,
                world: [28.0, 28.0, 38.0, 38.0],
                size: 10,
                strips: 1,
            },
            // 1: scene 1 underlay covering tile 0 (will have nodata hole)
            TileDef {
                level: MeshLevel::Underlay,
                scene: 1,
                world: [20.0, 20.0, 52.0, 84.0],
                size: 32,
                strips: 1,
            },
            // 2: scene 1 underlay inside scene 2 underlay (will be cancelled)
            TileDef {
                level: MeshLevel::Underlay,
                scene: 1,
                world: [62.0, 62.0, 74.0, 74.0],
                size: 16,
                strips: 1,
            },
            // 3: scene 1 fine covering tile 0
            TileDef {
                level: MeshLevel::Fine,
                scene: 1,
                world: [20.0, 20.0, 84.0, 84.0],
                size: 64,
                strips: 1,
            },
            // 4: scene 2 underlay covering tile 2, disjoint from tile 0
            TileDef {
                level: MeshLevel::Underlay,
                scene: 2,
                world: [52.0, 52.0, 88.0, 88.0],
                size: 32,
                strips: 1,
            },
        ];
        // Coarse prefix: tiles 4, 1, 2 (3 units); then fine tiles 0, 3.
        let (dag, plan, mut progress) = build_plan(&tiles, &[4, 1, 2, 0, 3]);
        let (mut f, initial_skips) = UnprimedFrontier::new(dag, &plan, |_| false, |_| None, 3)
            .expect("frontier")
            .preload(&plan, &progress);
        assert!(initial_skips.is_empty());
        assert_eq!(f.overviews[&1].left, 2);
        assert_eq!(f.overviews[&2].left, 1);

        let lower_unit = f.units[0].start;
        assert!(!f.ready_set().contains(&lower_unit));

        // Tile 1 finishes with nodata over tile 0; scene 1 still waits on tile 2.
        progress.complete_strip(1);
        let r1 = plan.units[f.units[1].start].output_rect;
        let data1 = strip_data_with_hole(r1, Some(Rect::new(0, 0, 32, 32)));
        assert!(f.observe(1, r1, &data1, &plan, &progress).is_empty());
        assert_eq!(f.overviews[&1].left, 1);
        assert!(!f.ready_set().contains(&lower_unit));

        // Tile 4 finishes all-valid: scene 2 overview completes, and propagation cancels
        // tile 2, which finishes scene 1 overview and releases tile 0.
        progress.complete_strip(4);
        let r4 = plan.units[f.units[4].start].output_rect;
        let data4 = strip_data_with_hole(r4, None);
        let skipped = f.observe(4, r4, &data4, &plan, &progress);
        assert_eq!(skipped, vec![f.units[2].clone()]);
        assert!(f.cancelled_tiles().contains(&2));
        assert_eq!(f.overviews[&1].left, 0);
        assert_eq!(f.overviews[&2].left, 0);
        assert!(f.ready_set().contains(&lower_unit));
    }

    #[test]
    fn propagate_preserves_release_ordering_and_cancellations_when_overview_finishes() {
        let tiles = [
            // 0: scene 0 fine tile waiting on scene 1 fine; released by predicted failure
            TileDef {
                level: MeshLevel::Fine,
                scene: 0,
                world: [28.0, 28.0, 38.0, 38.0],
                size: 10,
                strips: 1,
            },
            // 1: scene 0 underlay inside scene 2's valid region; must be cancelled, not released
            TileDef {
                level: MeshLevel::Underlay,
                scene: 0,
                world: [64.0, 64.0, 72.0, 72.0],
                size: 8,
                strips: 1,
            },
            // 2: scene 0 underlay under scene 2's nodata corner; released by DAG propagation
            TileDef {
                level: MeshLevel::Underlay,
                scene: 0,
                world: [78.0, 78.0, 84.0, 84.0],
                size: 8,
                strips: 1,
            },
            // 3: scene 1 underlay covering tile 0 (will have nodata hole)
            TileDef {
                level: MeshLevel::Underlay,
                scene: 1,
                world: [20.0, 20.0, 52.0, 84.0],
                size: 32,
                strips: 1,
            },
            // 4: scene 1 underlay inside scene 2's valid region (cancelled by tile 6)
            TileDef {
                level: MeshLevel::Underlay,
                scene: 1,
                world: [62.0, 62.0, 74.0, 74.0],
                size: 16,
                strips: 1,
            },
            // 5: scene 1 fine covering tile 0
            TileDef {
                level: MeshLevel::Fine,
                scene: 1,
                world: [20.0, 20.0, 84.0, 84.0],
                size: 64,
                strips: 1,
            },
            // 6: scene 2 underlay covering tiles 1, 2, 4 (with nodata in top-right corner over tile 2)
            TileDef {
                level: MeshLevel::Underlay,
                scene: 2,
                world: [52.0, 52.0, 88.0, 88.0],
                size: 36,
                strips: 1,
            },
        ];
        // Coarse prefix: tiles 6, 3, 4, 1, 2 (5 units); then fine tiles 0, 5.
        let (dag, plan, mut progress) = build_plan(&tiles, &[6, 3, 4, 1, 2, 0, 5]);
        let (mut f, initial_skips) = UnprimedFrontier::new(dag, &plan, |_| false, |_| None, 5)
            .expect("frontier")
            .preload(&plan, &progress);
        assert!(initial_skips.is_empty());
        // Drain initial ready units so we observe exact release order for tile 6's wave.
        let _ = f.take_released();

        // Finish tile 3 with nodata over tile 0.
        progress.complete_strip(3);
        let r3 = plan.units[f.units[3].start].output_rect;
        let data3 = strip_data_with_hole(r3, Some(Rect::new(0, 0, 32, 32)));
        assert!(f.observe(3, r3, &data3, &plan, &progress).is_empty());
        assert!(f.take_released().is_empty());

        // Finish tile 6 with nodata only in texels 26..36 x 26..36 (world 78..88, over tile 2).
        // Tiles 1 and 4 lie in world 62..74 (texels 10..22), which remain valid.
        progress.complete_strip(6);
        let r6 = plan.units[f.units[6].start].output_rect;
        let data6 = strip_data_with_hole(r6, Some(Rect::new(26, 26, 36, 36)));
        let skipped = f.observe(6, r6, &data6, &plan, &progress);

        // Both tile 4 (scene 1 underlay) and tile 1 (scene 0 underlay) are cancelled.
        let cancelled = f.cancelled_tiles();
        assert!(cancelled.contains(&4));
        assert!(cancelled.contains(&1));
        assert!(!cancelled.contains(&2));
        assert!(!cancelled.contains(&0));
        assert_eq!(skipped.len(), 2);

        // Exact release order: DAG-released tile 2 first, then overview-predicted tile 0.
        assert_eq!(f.take_released(), vec![f.units[2].start, f.units[0].start]);
        assert_eq!(f.overviews[&1].left, 0);
        assert_eq!(f.overviews[&2].left, 0);
    }

    #[test]
    #[should_panic(expected = "overview tile finished with zero remaining tiles")]
    fn finish_overview_tile_panics_on_double_decrement() {
        let tiles = [
            TileDef {
                level: MeshLevel::Fine,
                scene: 0,
                world: [28.0, 28.0, 38.0, 38.0],
                size: 10,
                strips: 1,
            },
            TileDef {
                level: MeshLevel::Underlay,
                scene: 1,
                world: [20.0, 20.0, 84.0, 84.0],
                size: 32,
                strips: 1,
            },
            TileDef {
                level: MeshLevel::Fine,
                scene: 1,
                world: [20.0, 20.0, 84.0, 84.0],
                size: 64,
                strips: 1,
            },
        ];
        let (dag, plan, progress) = build_plan(&tiles, &[1, 0, 2]);
        let (mut f, _) = UnprimedFrontier::new(dag, &plan, |_| false, |_| None, 1)
            .expect("frontier")
            .preload(&plan, &progress);
        assert!(f.finish_overview_tile(1));
        let _ = f.finish_overview_tile(1);
    }
}
