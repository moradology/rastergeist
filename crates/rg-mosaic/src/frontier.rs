//! Per-query mosaic frontier: which lower tiles may skip or start, from the
//! strips an execution engine reports back.
use rg_core::{BlockKey, Rect, SourceId, r32ui};
use rg_mesh::MeshLevel;
use rg_plan::{NativeTileSpec, Plan};
use crate::{OverlapDag, ScreenMask};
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

    /// A contributor that will never be drawn: its cells stay outstanding,
    /// including any it already made valid.
    fn revoke(&mut self, tile: &ScreenMask) {
        for (x, y) in tile.cells() {
            self.waiting[y * ScreenMask::SIDE + x] += 1;
            self.valid.0[y] &= !(1 << x);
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
pub struct Host<'a> {
    /// Manifest tile IDs the host reported dropped before the frontier was
    /// built ([`MosaicFrontier::drop_tiles`] handles later reports).
    pub dropped: &'a [u32],
    /// The manifest's coarse level may preview it below the draw floor
    /// ([`crate::MosaicLayout::coarse_preview`]). That preview is drawn
    /// smaller than the floor the padded screen grid assumes, so while it
    /// holds a coarse tile is cancelled only by exact coarse witnesses.
    pub coarse_preview: bool,
    /// The host never acknowledged its coarse drops for this manifest
    /// (`Cmd::DropMosaicTiles`): silence cannot be told from "none dropped",
    /// so no coarse tile may witness another and every coarse tile streams.
    pub drops_unreported: bool,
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
    blocked: BTreeMap<(SourceId, u64), BTreeMap<BlockKey, u64>>,
    max_block_len: u64,
    /// Recorded validity of resident textures that stream nothing.
    known: Vec<Option<Option<Rect>>>,
    /// Tiles whose prefix rows the host retained from an earlier view and this
    /// plan skips. Their unobserved prefix may hold nodata, so they never
    /// witness coverage or publish validity.
    resumed: Vec<bool>,
    /// Tiles the host dropped from its manifest (coarse tiles over its texture
    /// size or GPU budget). They are never drawn, so never witnesses. Each
    /// dropped tile has already resolved its screen-grid successors' count
    /// once; later strips or a cancellation of its own never resolve it again.
    dropped: Vec<bool>,
    /// Tiles this frontier cancelled.
    cancelled: Vec<bool>,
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
        host: Host<'_>,
        coarse_units: usize,
    ) -> Option<Self> {
        MosaicFrontier::build(dag, plan, pinned, known, is_resumed, host, coarse_units).map(Self)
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
        host: Host<'_>,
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
        // Witnesses share their target's level, so releasing every coarse
        // target disables every coarse witness of a silent host.
        let unacked = |l: usize| host.drops_unreported && coarse(l);
        let mut counts = FrontierCounts::new(&dag);
        for l in (0..n).filter(|&l| pinned(l) || waits_outside[l] || coarse_screen(l) || unacked(l))
        {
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
                for &l in dag.successors(t) {
                    counts.resolve_one(l);
                }
            }
        }
        for (t, (tile, range)) in dag.tiles().iter().zip(&units).enumerate() {
            if let Some(layer) = layers.get_mut(&(tile.scene, tile.level)) {
                if range.is_empty() || resumed[t] || dropped[t] {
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
        let viable =
            |u: usize| !resumed[u] && !dropped[u] && (!units[u].is_empty() || known[u].is_some());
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
                    .entry((key.source, p.offset))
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
            dropped,
            cancelled: vec![false; n],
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
    fn resolved(&self, t: usize, table: &impl StripProgress) -> bool {
        self.units[t].is_empty() || self.strips_left(t, table) == 0 || self.cancelled[t]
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
    pub fn drop_tiles(
        &mut self,
        tiles: &[u32],
        plan: &Plan,
        table: &impl StripProgress,
    ) -> Vec<Range<usize>> {
        let mut events = Vec::new();
        for &t in tiles {
            let t = t as usize;
            if self.dropped.get(t) != Some(&false) {
                continue;
            }
            self.dropped[t] = true;
            self.known[t] = None;
            let tile = &self.dag.tiles()[t];
            if let Some(layer) = self.layers.get_mut(&(tile.scene, tile.level)) {
                let r = tile.spec.valid_rect;
                layer.revoke(&tile.invalid_cells(Rect::new(0, 0, r.width(), r.height())));
            }
            events.push((t, true, !self.resolved(t, table)));
        }
        self.propagate(events, plan, table)
    }

    /// Apply the recorded validity of resident textures (once, via
    /// [`UnprimedFrontier::preload`]).
    fn apply_preload(&mut self, plan: &Plan, table: &impl StripProgress) -> Vec<Range<usize>> {
        let mut events = Vec::new();
        for t in 0..self.known.len() {
            if self.resumed[t] {
                events.push((t, true, false));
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
                        && !self.dropped[u]
                        && (!self.units[u].is_empty() || self.known[u].is_some())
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
        table: &impl StripProgress,
    ) -> Vec<Range<usize>> {
        let complete = self.strips_left(t, table) == 0;
        // A dropped tile already resolved its successors (`dropped`).
        let resolves = !self.dropped[t];
        if self.resumed[t] {
            // The prefix was never observed in this query: this tile can
            // neither certify coverage nor contribute valid cells to its layer.
            return self.propagate(vec![(t, true, complete && resolves)], plan, table);
        }
        let tile = &self.dag.tiles()[t];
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
        if let Some(layer) = layer {
            let bad = invalid
                .map(|rect| tile.invalid_cells(rect))
                .unwrap_or_default();
            let interior = self.dag.interior(tile.scene, tile.level).unwrap();
            layer.arrive(interior, &tile.invalid_cells(r), &bad);
        }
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
                    // A dropped tile resolved its successors when dropped.
                    events.push((l, true, !self.dropped[l]));
                    // Higher coarse data hides a cancelled coarse tile, so it
                    // adds no nodata to its scene's overview.
                    let tile = &dag.tiles()[l];
                    if let Some(o) = self
                        .overviews
                        .get_mut(&tile.scene)
                        .filter(|_| tile.level == MeshLevel::Underlay)
                    {
                        o.left -= 1;
                        overview_done |= o.left == 0;
                    }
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

    /// Admit every unit of a tile that no longer waits on coverage evidence.
    fn release(&mut self, l: usize, plan: &Plan) {
        self.counts.release(l);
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
