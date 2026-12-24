//! Transactional GPU page residency, device limits and layer identity.
use crate::manifest_v4::{self, PageCmd};
use crate::page_residency::{LevelGeometry, PageState, PagedLimits, PagedTile, PagedView};
use crate::pending::{Pending, Snapshot};
use rg_core::{Rect, SourceId, TileCoord};
use rg_expr::Program;
use rg_kernel::RgbStretch;
use rg_plan::{InputBinding, SceneMesh};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// `VERTEX_BYTES` in `gl_native.js`: vec2 offset high, vec2 offset low, vec2 pixel.
pub(crate) const VERTEX_BYTES: u64 = 24;
/// Most vertices 16-bit indices address: WebGL2 always restarts primitives at
/// the all-ones index.
const MAX_SHORT_VERTICES: u64 = 0xffff;

/// `sceneGeometryBytes(vertices, indices)`: the merged vertex and index
/// buffers of one scene's tiles.
pub(crate) fn scene_geometry_bytes(vertices: u64, indices: u64) -> u64 {
    let index_bytes = if vertices <= MAX_SHORT_VERTICES { 2 } else { 4 };
    vertices * VERTEX_BYTES + indices * index_bytes
}

/// Owner binding group (one scene's inputs, or the whole input list of a single view).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct GroupId(u32);

impl GroupId {
    pub(crate) const ZERO: Self = Self(0);

    pub(crate) fn raw(self) -> u32 {
        self.0
    }
}

// Group IDs are dense within a layer. Keep both directions together across
// layer resets and derived-view rollback, sharing the same binding allocation.
#[derive(Default)]
struct BindingGroups {
    ids: BTreeMap<(Arc<[InputBinding]>, Option<usize>), GroupId>,
    bindings: Vec<Arc<[InputBinding]>>,
}

pub(crate) type TileKey = (GroupId, TileCoord);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Overflow {
    pub needed: u64,
    pub cap: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Derived,
    Single,
    Mosaic,
}

/// Bumped whenever evidence a planner may have borrowed from the ledger (the
/// resident, complete and opaque sets) stops being true: a fit that started
/// under an older generation restarts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResidencyGeneration(u64);

/// The part of the ledger a view changes: what an undelivered manifest undoes.
/// Never holds `cap`, `fixed_bytes`, layer identity or `seq`.
#[derive(Default)]
struct ViewState {
    view_query: Option<rg_core::QueryId>,
    /// The page pool, slot allocator, page table and row frontiers (Manifest v4).
    pages: PageState,
    bands: crate::band_pool::BandPools,
}

/// What a manifest changed: its rollback snapshot ([`Pending`]).
struct Undo {
    /// The view state before the manifest, to restore if it is dropped or fails.
    view: ViewState,
    /// Host-event commands the manifest carried; they return to the outboxes.
    page_outbox: Vec<PageCmd>,
}

/// A paged view the ledger planned ([`ResidencyLedger::plan_paged_view`]).
pub(crate) struct PagedPlan {
    /// The Manifest v4 blob.
    pub manifest: Vec<u8>,
    /// Tiles to stream besides the view's own, with manifest tile ids after
    /// theirs: each shares an incomplete page with a visible tile.
    pub extra: Vec<PagedTile>,
}

#[derive(Default)]
pub(crate) struct ResidencyLedger {
    mode: Option<Mode>,
    pub(super) priority: Option<crate::cache::TilePriority>,
    /// Identity of the layer the resident textures were generated for.
    programs: Vec<Program>,
    #[cfg(feature = "stencils")]
    spatial_program: Option<Arc<rg_expr::SpatialProgram>>,
    stretch: Option<[u32; 7]>,
    rgba: bool,
    groups: BindingGroups,
    /// The query whose manifest is installed (for settling).
    view_query: Option<rg_core::QueryId>,
    fixed_bytes: u64,
    /// Real host budget; `None` plans against the caller's planning budget.
    cap: Option<u64>,
    /// Largest texture dimension the host can allocate (`MAX_TEXTURE_SIZE`); `None` is unbounded.
    max_texture_size: Option<u32>,
    /// Sequence number of the last manifest emitted (for all views). Never repeats.
    seq: u32,
    /// The latest manifest: queued until `poll()` delivers it, then kept as
    /// a rollback snapshot for `failed(seq)` until superseded or strips land.
    pending: Pending<Undo>,
    /// Single views use the page pool and Manifest v4 (`Config::paged_native`).
    paged: bool,
    /// Forced page size of the pool (0: chosen from the layer and the cap).
    page_size: u32,
    /// Layers a `TEXTURE_2D_ARRAY` may have (`MAX_ARRAY_TEXTURE_LAYERS`); `None` is the WebGL2 minimum.
    max_array_layers: Option<u32>,
    /// The host's page pool: residency of paged single views.
    pages: PageState,
    bands: crate::band_pool::BandPools,
    /// Host-event page evictions (`invalidate`) awaiting the next Manifest v4.
    page_outbox: Vec<PageCmd>,
    /// Counts host events; a queued view is always based on the current epoch.
    epoch: u64,
    generation: ResidencyGeneration,
    /// True when the active LUT has any entry with `alpha < 255` (disables opacity-witness skipping).
    lut_transparent: bool,
    pub overflows: u64,
}

/// `MAX_ARRAY_TEXTURE_LAYERS` every WebGL2 context guarantees.
const MIN_ARRAY_LAYERS: u32 = 256;
/// `MAX_TEXTURE_SIZE` every WebGL2 context guarantees.
const MIN_TEXTURE_SIZE: u32 = 2048;

/// O(1) move-based rollback state for composite derived-layer planning.
pub(crate) struct DerivedRollback {
    mode: Option<Mode>,
    programs: Vec<Program>,
    stretch: Option<[u32; 7]>,
    rgba: bool,
    groups: BindingGroups,
    view_query: Option<rg_core::QueryId>,
    seq: u32,
    pending: Pending<Undo>,
    pages: PageState,
    bands: crate::band_pool::BandPools,
    page_outbox: Vec<PageCmd>,
    epoch: u64,
    generation: ResidencyGeneration,
}

impl ResidencyLedger {
    /// Reset into a derived layer while moving previous owned state out in O(1)
    /// so rollback on planning failure/bailout requires no deep ledger clone.
    pub(super) fn begin_derived_reset(&mut self, value: &[Program]) -> DerivedRollback {
        let host_pages = self
            .pending
            .queued_state()
            .map_or(&self.pages, |u| &u.view.pages)
            .cleared_layer();
        let next_bands = self
            .pending
            .queued_state()
            .map_or(&self.bands, |u| &u.view.bands)
            .clone();
        let holds_layer = host_pages.holds_layer();
        let prev = DerivedRollback {
            mode: self.mode,
            programs: std::mem::replace(&mut self.programs, value.to_vec()),
            stretch: self.stretch.take(),
            rgba: std::mem::replace(&mut self.rgba, false),
            groups: std::mem::take(&mut self.groups),
            view_query: self.view_query.take(),
            seq: self.seq,
            pending: std::mem::take(&mut self.pending),
            pages: std::mem::replace(&mut self.pages, host_pages),
            bands: std::mem::replace(&mut self.bands, next_bands),
            page_outbox: std::mem::take(&mut self.page_outbox),
            epoch: self.epoch,
            generation: self.generation,
        };
        self.epoch += 1;
        self.generation.0 += 1;
        if holds_layer {
            self.page_outbox.push(PageCmd::ClearLayer);
        }
        self.mode = Some(Mode::Derived);
        prev
    }

    pub(crate) fn restore_derived(&mut self, prev: DerivedRollback) {
        self.mode = prev.mode;
        self.programs = prev.programs;
        self.stretch = prev.stretch;
        self.rgba = prev.rgba;
        self.groups = prev.groups;
        self.view_query = prev.view_query;
        self.seq = prev.seq;
        self.pending = prev.pending;
        self.pages = prev.pages;
        self.bands = prev.bands;
        self.page_outbox = prev.page_outbox;
        self.epoch = prev.epoch;
        self.generation = prev.generation;
    }

    fn restore_pending(&mut self, undo: Undo) {
        self.restore_view(undo.view);
        let later = std::mem::replace(&mut self.page_outbox, undo.page_outbox);
        self.page_outbox.extend(later);
    }

    /// Config changes (`set_fixed_bytes`, `set_cap`, `set_max_texture_size`)
    /// drop an undelivered manifest because it was budgeted under the old
    /// limits, but leave an already-delivered manifest committed (and keep its
    /// rollback snapshot, since `ViewState` never holds config fields).
    fn config_event(&mut self) -> bool {
        self.epoch += 1;
        if self.pending.is_queued() {
            self.rollback();
            self.generation.0 += 1;
            true
        } else {
            false
        }
    }

    /// Tile/layer host events (`clear`, `invalidate`, `select_layer`) drop an
    /// undelivered manifest first so the event applies to what the host holds.
    /// If the latest manifest was already delivered, the event applies on top
    /// of it and discards its now-stale rollback snapshot.
    fn tile_event(&mut self) -> bool {
        self.epoch += 1;
        match self.pending.supersede() {
            Some(undone) => {
                self.restore_pending(undone.state);
                self.generation.0 += 1;
                true
            }
            None => false,
        }
    }

    pub fn generation(&self) -> ResidencyGeneration {
        self.generation
    }

    #[cfg(test)]
    pub fn has_pending(&self) -> bool {
        self.pending.is_queued()
    }

    /// Returns true if an undelivered manifest was dropped.
    pub fn set_fixed_bytes(&mut self, bytes: u64) -> bool {
        if self.fixed_bytes == bytes {
            return false;
        }
        let dropped = self.config_event();
        self.fixed_bytes = bytes;
        dropped
    }

    /// The host's real GPU budget (`byteCap`), distinct from the planning budget.
    /// Returns true if an undelivered manifest was dropped.
    pub fn set_cap(&mut self, bytes: u64) -> bool {
        let cap = (bytes > 0).then_some(bytes);
        if self.cap == cap {
            return false;
        }
        let dropped = self.config_event();
        self.cap = cap;
        dropped
    }

    /// The host's `MAX_TEXTURE_SIZE`; 0 means unbounded. An underlay record whose
    /// padded size exceeds it is skipped by the ledger, never recorded.
    /// Returns true if an undelivered manifest was dropped.
    pub fn set_max_texture_size(&mut self, size: u32) -> bool {
        let size = (size > 0).then_some(size);
        if self.max_texture_size == size {
            return false;
        }
        let dropped = self.config_event();
        self.max_texture_size = size;
        dropped
    }

    /// The host's device limits: `MAX_TEXTURE_SIZE` and
    /// `MAX_ARRAY_TEXTURE_LAYERS` (0: unknown). The page pool's geometry
    /// follows them. Returns true if an undelivered manifest was dropped.
    pub fn set_gpu_limits(&mut self, max_texture_size: u32, max_array_layers: u32) -> bool {
        let size = (max_texture_size > 0).then_some(max_texture_size);
        let layers = (max_array_layers > 0).then_some(max_array_layers);
        if (self.max_texture_size, self.max_array_layers) == (size, layers) {
            return false;
        }
        let dropped = self.config_event();
        self.max_texture_size = size;
        self.max_array_layers = layers;
        dropped
    }

    /// Route single views through the page pool and Manifest v4, with pages
    /// of `page_size` texels (0: chosen by the ledger). A change drops what
    /// the host holds, like [`Self::clear`]. Returns true if an undelivered
    /// manifest was dropped.
    pub fn set_paged(&mut self, on: bool, page_size: u32) -> bool {
        if (self.paged, self.page_size) == (on, page_size) {
            return false;
        }
        let dropped = self.clear();
        self.paged = on;
        self.page_size = page_size;
        dropped
    }

    /// Whether the selected layer is a single view on the page pool.
    pub fn is_paged(&self) -> bool {
        self.paged && self.mode.is_some()
    }

    pub fn cap_or(&self, planning: u64) -> u64 {
        self.cap.unwrap_or(planning)
    }

    pub fn set_lut_opaque(&mut self, opaque: bool) {
        self.lut_transparent = !opaque;
    }

    pub(crate) fn paged_limits(&self, cap: u64) -> PagedLimits {
        PagedLimits {
            ephemeral: false,
            band: false,
            mosaic: self.mode == Some(Mode::Mosaic),
            deferred_scenes: None,
            cap,
            fixed: self.fixed_bytes,
            max_texture: self.max_texture_size.unwrap_or(MIN_TEXTURE_SIZE),
            max_layers: self.max_array_layers.unwrap_or(MIN_ARRAY_LAYERS),
            page_size: self.page_size,
            lut_opaque: !self.lut_transparent,
        }
    }

    /// Bytes of pages the pool of `layer` can hold under `cap`: the planning
    /// budget of a paged view. `None` when the pool holds the whole layer.
    #[cfg_attr(feature = "pixel-grid", inline(never))]
    pub fn paged_capacity(&self, cap: u64, layer: &[LevelGeometry], rgba: bool) -> Option<u64> {
        self.pages.capacity(self.paged_limits(cap), layer, rgba)
    }

    fn take_view(&self) -> ViewState {
        ViewState {
            view_query: self.view_query,
            pages: self.pages.clone(),
            bands: self.bands.clone(),
        }
    }

    fn restore_view(&mut self, v: ViewState) {
        self.view_query = v.view_query;
        self.pages = v.pages;
        self.bands = v.bands;
    }

    /// Plan a single view on the page pool and emit it as Manifest v4. The view stays *pending* until delivered, and a
    /// view the pool cannot hold is an [`Overflow`] that changes nothing.
    #[cfg_attr(feature = "pixel-grid", inline(never))]
    #[allow(clippy::too_many_arguments)]
    pub fn plan_paged_view(
        &mut self,
        query: rg_core::QueryId,
        cap: u64,
        group: GroupId,
        tiles: &[PagedTile],
        mesh: Option<&SceneMesh>,
        display: Option<(rg_plan::PageCamera, u64)>,
        layer: &[LevelGeometry],
        row_streaming: bool,
    ) -> Result<PagedPlan, Overflow> {
        // Undo only a *queued* manifest: a planning overflow must not retire a
        // delivered manifest's rollback snapshot. `pending.queue()` replaces it
        // once a new manifest is actually emitted.
        if let Some(undone) = self.pending.take_queued() {
            self.restore_pending(undone.state);
        }
        let limits = self.paged_limits(cap);
        let footprint = match display.zip(mesh) {
            Some(((camera, budget), mesh)) => {
                let log2 = limits.page_log2(layer);
                let table = crate::page_table::PageTableGeometry::choose(log2, limits.max_texture);
                match self
                    .pages
                    .fit_camera_pages(mesh, camera, group, log2, table.side(), budget)
                {
                    Ok(pages) => Some(pages),
                    Err(err) => {
                        self.overflows += 1;
                        return Err(err);
                    }
                }
            }
            None => None,
        };
        // A source can touch the ground bounding box while missing the
        // rotated frustum. An empty first view has neither a mesh nor a pool.
        let mesh = mesh.filter(|_| footprint.as_ref().is_none_or(|p| !p.is_empty()));
        let view = PagedView {
            group,
            tiles,
            mesh,
            filter_reach: None,
            footprint: footprint.as_ref(),
        };
        self.plan_paged_scenes(query, limits, layer, &[(0, view)], row_streaming, false)
    }

    pub(crate) fn plan_paged_scenes(
        &mut self,
        query: rg_core::QueryId,
        limits: PagedLimits,
        layer: &[LevelGeometry],
        indexed: &[(usize, PagedView)],
        row_streaming: bool,
        mosaic: bool,
    ) -> Result<PagedPlan, Overflow> {
        // As in `plan_paged_view`: a delivered snapshot survives a bailout.
        if let Some(undone) = self.pending.take_queued() {
            self.restore_pending(undone.state);
        }
        let before = self.take_view();
        let views: Vec<_> = indexed.iter().map(|(_, v)| *v).collect();
        let rank = self.priority.as_ref().map(|priority| {
            let bindings = &self.groups.bindings;
            move |group: GroupId, coord: TileCoord| {
                bindings
                    .get(group.0 as usize)
                    .and_then(|inputs| inputs.first())
                    .map_or(i8::MIN, |input| priority(input.source, coord))
            }
        });
        let (decisions, extra) = match self.pages.begin_views(
            &views,
            limits,
            layer,
            self.rgba,
            rank.as_ref().map(|f| f as _),
        ) {
            Ok(planned) => planned,
            Err(overflow) => {
                self.restore_view(before);
                self.overflows += 1;
                return Err(overflow);
            }
        };
        self.view_query = Some(query);
        self.seq += 1;
        let carried_pages = std::mem::take(&mut self.page_outbox);
        // Layer commands head the stream: they are host events older than the
        // view. A fresh pool holds nothing the carried commands could name.
        let mut commands: Vec<PageCmd> = carried_pages
            .iter()
            .copied()
            .filter(|c| matches!(c, PageCmd::ClearLayer | PageCmd::DropPages))
            .collect();
        let commits = self.pages.take_commits();
        if matches!(decisions.first(), Some(PageCmd::Pool(..))) {
            commands.push(decisions[0]);
            commands.extend_from_slice(&decisions[1..]);
        } else {
            commands.extend(commits.into_iter().map(PageCmd::Commit));
            commands.extend(
                carried_pages
                    .iter()
                    .filter(|c| matches!(c, PageCmd::Evict(_))),
            );
            commands.extend_from_slice(&decisions);
        }
        // EVICTs the outbox carried precede the view's; the stream stays ordered.
        commands.sort_by_key(PageCmd::rank);
        self.pending.queue(Snapshot {
            seq: self.seq,
            base_epoch: self.epoch,
            state: Undo {
                view: before,
                page_outbox: carried_pages,
            },
        });
        let mut flags = 0;
        if self.rgba {
            flags |= manifest_v4::FLAG_RGBA;
        }
        if row_streaming {
            flags |= manifest_v4::FLAG_ROW_STREAMING;
        }
        if mosaic {
            flags |= manifest_v4::FLAG_MOSAIC;
        }
        let scenes: Vec<_> = indexed
            .iter()
            .filter_map(|(index, view)| {
                view.mesh.map(|mesh| manifest_v4::Scene {
                    index: *index as u32,
                    group: view.group,
                    mesh,
                    windows: self.pages.windows(view.group, mesh),
                })
            })
            .collect();
        let mut releases = self.bands.free_all();
        let manifest = if releases.is_empty() {
            manifest_v4::encode(self.seq, flags, &commands, &scenes)
        } else {
            releases.extend(commands.iter().map(PageCmd::words));
            manifest_v4::encode_view(self.seq, flags, &releases, &scenes, &[])
        };
        Ok(PagedPlan { manifest, extra })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn plan_bands(
        &mut self,
        query: rg_core::QueryId,
        views: Vec<crate::band_pool::BandScene>,
        mosaic: bool,
        limits: PagedLimits,
        display: rg_plan::PageCamera,
        budget: u64,
        row_streaming: bool,
    ) -> Result<crate::band_pool::BandPlan, Overflow> {
        // As in `plan_paged_view`: a delivered snapshot survives a bailout.
        if let Some(s) = self.pending.take_queued() {
            self.restore_pending(s.state);
        }
        let before = self.take_view();
        let mut commands = Vec::new();
        if self.pages.holds_layer() {
            commands.push(crate::band_pool::free_pool(0));
            self.pages.clear();
        }
        let seq = self.seq + 1;
        match self.bands.plan(
            seq,
            query,
            views,
            mosaic,
            limits,
            display,
            budget,
            row_streaming,
            commands,
            self.priority.as_ref(),
        ) {
            Ok(plan) => {
                self.seq = seq;
                self.view_query = Some(query);
                self.pending.queue(Snapshot {
                    seq,
                    base_epoch: self.epoch,
                    state: Undo {
                        view: before,
                        page_outbox: std::mem::take(&mut self.page_outbox),
                    },
                });
                Ok(plan)
            }
            Err(e) => {
                self.restore_view(before);
                self.overflows += 1;
                Err(e)
            }
        }
    }
    /// Cursor reads and host telemetry follow delivery, even if the next view is held.
    pub fn host_pools(&self) -> (&PageState, &crate::band_pool::BandPools) {
        match self.pending.queued_state() {
            Some(before) => (&before.view.pages, &before.view.bands),
            None => (&self.pages, &self.bands),
        }
    }

    pub fn band_stats(&self) -> impl Iterator<Item = crate::PagePoolStats> + '_ {
        self.host_pools().1.stats()
    }
    pub fn eval_lane(&self, query: rg_core::QueryId, samples: &[u32]) -> Option<Vec<u32>> {
        self.host_pools().1.lane(query, samples)
    }
    pub fn bands(&self) -> &crate::band_pool::BandPools {
        &self.bands
    }
    pub fn observe_band(
        &mut self,
        query: rg_core::QueryId,
        pool: u32,
        tile: u32,
        y0: u32,
        y1: u32,
        data: &[u8],
    ) {
        if self.view_query == Some(query) {
            self.pending.retire_delivered();
            self.bands.observe(pool, tile, y0, y1, data);
        }
    }

    /// The page pool half of the ledger (tests and invariant checks).
    pub fn pages(&self) -> &PageState {
        &self.pages
    }

    /// The host could not install manifest `seq`: roll back exactly its delta
    /// (view, commands and the evictions it carried). The generation moves,
    /// since planners may have borrowed evidence from the view. False if `seq`
    /// is not the latest manifest's rollback snapshot (nothing to undo).
    pub fn failed(&mut self, seq: u32) -> bool {
        let Some(undone) = self.pending.take_failed(seq) else {
            return false;
        };
        self.restore_pending(undone.state);
        self.generation.0 += 1;
        true
    }

    pub fn queued_view(&self, query: rg_core::QueryId) -> bool {
        self.view_query == Some(query) && self.pending.is_queued()
    }

    /// The host received the latest manifest: commit it optimistically while
    /// keeping its rollback snapshot for [`Self::failed`].
    pub fn delivered(&mut self) {
        if let Some((seq, base_epoch)) = self.pending.deliver() {
            debug_assert_eq!(base_epoch, self.epoch, "host event kept a stale view");
            debug_assert_eq!(seq, self.seq);
        }
    }

    /// The latest manifest was dropped before delivery (superseded or
    /// cancelled): undo its view and return the evictions it carried to the
    /// outbox. Its sequence number is not reused. Already-delivered manifests
    /// are unaffected.
    pub fn rollback(&mut self) {
        if let Some(undone) = self.pending.take_queued() {
            self.restore_pending(undone.state);
        }
    }

    pub fn group(&mut self, inputs: &[InputBinding]) -> GroupId {
        self.binding_group(inputs, None)
    }

    /// Evaluated pages of scenes with different programs cannot share a group,
    /// even when the physical bindings are identical. Raw bands remain shared.
    pub fn evaluated_group(&mut self, inputs: &[InputBinding], scene: usize) -> GroupId {
        let shared = if self.rgba { 3 } else { 1 };
        let slot = (self.programs.len() > shared).then_some(scene);
        self.binding_group(inputs, slot)
    }

    fn binding_group(&mut self, inputs: &[InputBinding], slot: Option<usize>) -> GroupId {
        let groups = &mut self.groups;
        *groups
            .ids
            .entry((Arc::from(inputs), slot))
            .or_insert_with_key(|(bindings, _)| {
                let id = GroupId(groups.bindings.len() as u32);
                groups.bindings.push(bindings.clone());
                id
            })
    }

    /// Await source metadata before selecting the evaluated or band port.
    /// Preserve the installed pool until the replacement transaction is built.
    pub fn prepare_band_camera(&mut self) {
        self.select_mode(Mode::Single);
    }

    fn select_mode(&mut self, mode: Mode) {
        self.tile_event();
        // The host drops its own tiles on the commands the ledger emits, not
        // before: a submit the engine rejects leaves host and ledger untouched.
        if self.mode.is_some_and(|m| m != mode) {
            self.clear_layer();
        }
        self.mode = Some(mode);
    }

    /// `layer()` + `setScenes()`: bring the ledger to the submitted layer.
    /// A mode switch or (single view) a changed source set clears everything; a
    /// changed expression, stretch or pixel format only drops textures.
    pub fn select_layer(
        &mut self,
        mosaic: bool,
        inputs: &[InputBinding],
        programs: &[Program],
        stretch: Option<&RgbStretch>,
        rgba: bool,
    ) {
        let mode = if mosaic { Mode::Mosaic } else { Mode::Single };
        self.select_mode(mode);
        if !mosaic {
            let keep = self.groups.ids.len() == 1
                && self
                    .groups
                    .ids
                    .keys()
                    .any(|(key, slot)| slot.is_none() && key.as_ref() == inputs);
            if !keep && self.pages.holds_layer() {
                self.clear_layer();
            }
            if !keep {
                self.groups = BindingGroups::default();
            }
        }
        let bits = stretch.map(|s| {
            let [a, b, c] = s.min;
            let [d, e, f] = s.max;
            [a, b, c, d, e, f, s.gamma].map(f32::to_bits)
        });
        let same = self.programs.len() == programs.len()
            && self
                .programs
                .iter()
                .zip(programs)
                .all(|(a, b)| a.same_bytecode(b))
            && {
                #[cfg(feature = "stencils")]
                {
                    self.spatial_program.is_none()
                }
                #[cfg(not(feature = "stencils"))]
                {
                    true
                }
            }
            && self.stretch == bits
            && self.rgba == rgba;
        if !same {
            self.generation.0 += 1;
            let any = self.pages.has_pages();
            self.pages.drop_pages();
            if any
                && !self
                    .page_outbox
                    .iter()
                    .any(|c| matches!(c, PageCmd::ClearLayer))
            {
                self.page_outbox.clear();
                self.page_outbox.push(PageCmd::DropPages);
            }
        }
        self.programs = programs.to_vec();
        #[cfg(feature = "stencils")]
        {
            self.spatial_program = None;
        }
        self.stretch = bits;
        self.rgba = rgba;
    }

    /// Select layer identity for a spatial stencil program, invalidating derived pages
    /// whenever the source bindings, spatial program, parameters, calibration, or output format change.
    #[cfg(feature = "stencils")]
    pub(crate) fn select_spatial_layer(
        &mut self,
        inputs: &[InputBinding],
        program: &Arc<rg_expr::SpatialProgram>,
        rgba: bool,
    ) {
        self.select_mode(Mode::Single);
        let keep = self.groups.ids.len() == 1
            && self
                .groups
                .ids
                .keys()
                .any(|(key, slot)| slot.is_none() && key.as_ref() == inputs);
        if !keep && self.pages.holds_layer() {
            self.clear_layer();
        }
        if !keep {
            self.groups = BindingGroups::default();
        }
        let same = self.spatial_program.as_deref() == Some(program.as_ref())
            && self.programs.is_empty()
            && self.stretch.is_none()
            && self.rgba == rgba;
        if !same {
            self.generation.0 += 1;
            let any = self.pages.has_pages();
            self.pages.drop_pages();
            if any
                && !self
                    .page_outbox
                    .iter()
                    .any(|c| matches!(c, PageCmd::ClearLayer))
            {
                self.page_outbox.clear();
                self.page_outbox.push(PageCmd::DropPages);
            }
        }
        self.programs.clear();
        self.spatial_program = Some(Arc::clone(program));
        self.stretch = None;
        self.rgba = rgba;
    }

    /// The host dropped every tile (context loss, hidden page, forced replay).
    /// Applies to what the host holds: an undelivered manifest is dropped
    /// first. Returns true if one was. Bumps the generation.
    pub fn clear(&mut self) -> bool {
        let dropped = self.tile_event();
        self.generation.0 += 1;
        self.view_query = None;
        // The host's pool is gone with everything else: no command names it,
        // and the next paged view starts with POOL.
        self.pages.clear();
        self.bands = Default::default();
        self.page_outbox.clear();
        dropped
    }

    /// A warm stack may borrow only evaluated pages produced by this value expression.
    /// Trial planning is transactional: a changed pool shape or an unmapped tile rolls
    /// back before the ordinary CPU-derived layer is planned.
    pub(super) fn stack_manifest(
        &mut self,
        query: rg_core::QueryId,
        stack: &[Vec<InputBinding>],
        levels: &[Vec<InputBinding>],
        mesh: &SceneMesh,
        tiles: &[rg_plan::NativeTileSpec],
        value: &Program,
        cap: u64,
        op: u32,
        q: f32,
    ) -> Option<Vec<u8>> {
        if self.mode != Some(Mode::Mosaic)
            || self.rgba
            || self.programs.len() != 1
            || !self.programs[0].same_bytecode(value)
            || tiles.is_empty()
        {
            return None;
        }
        let groups: Vec<_> = stack
            .iter()
            .map(|s| {
                self.groups
                    .ids
                    .get(&(Arc::from(s.as_slice()), None))
                    .copied()
            })
            .collect::<Option<_>>()?;
        let reference = mesh.levels[usize::from(mesh.ref_level)];
        let mut meshes = Vec::new();
        let mut pages = Vec::new();
        for (i, (&group, resolved)) in groups.iter().zip(levels).enumerate() {
            let ifd = resolved[0].resolved().ok()?.ifd;
            let complete: BTreeSet<_> = self.have_single(group).into_iter().collect();
            let mut scene_pages = Vec::with_capacity(tiles.len());
            for (j, t) in tiles.iter().enumerate() {
                let coord = TileCoord { ifd, ..t.coord() };
                if !complete.contains(&coord) {
                    return None;
                }
                scene_pages.push(PagedTile {
                    id: (i * tiles.len() + j).try_into().ok()?,
                    coord,
                    rect: t.valid_rect,
                    root: false,
                });
            }
            let mut m = mesh.clone();
            m.levels = vec![rg_plan::SceneLevel { ifd, ..reference }];
            m.ref_level = 0;
            meshes.push(m);
            pages.push(scene_pages);
        }
        let geometry = LevelGeometry {
            dims: reference.dims,
            tile: reference.tile,
        };
        let views: Vec<_> = groups
            .iter()
            .enumerate()
            .map(|(i, &group)| {
                (
                    i,
                    PagedView {
                        group,
                        mesh: Some(&meshes[i]),
                        tiles: &pages[i],
                        footprint: None,
                        filter_reach: None,
                    },
                )
            })
            .collect();
        let limits = self.paged_limits(cap);
        let mut plan = self
            .plan_paged_scenes(
                query,
                limits,
                &vec![geometry; groups.len()],
                &views,
                false,
                true,
            )
            .ok()?;
        if !plan.extra.is_empty()
            || self.pages.readable_tiles().count() != tiles.len() * stack.len()
        {
            self.rollback();
            return None;
        }
        let m = &mut plan.manifest;
        m[8] |= manifest_v4::FLAG_STACK as u8 | manifest_v4::FLAG_COMPOSITE as u8;
        let cmds = u32::from_le_bytes(m[12..16].try_into().unwrap()) as usize;
        let offset = manifest_v4::HEADER_BYTES + cmds * manifest_v4::COMMAND_WORDS * 4;
        m.splice(
            offset..offset,
            op.to_le_bytes().into_iter().chain(q.to_le_bytes()),
        );
        Some(plan.manifest)
    }

    #[cfg(test)]
    pub(super) fn reset_derived_layer(&mut self, _inputs: &[InputBinding], value: &[Program]) {
        let _ = self.begin_derived_reset(value);
    }
    fn clear_layer(&mut self) {
        self.generation.0 += 1;
        self.view_query = None;
        if self.pages.holds_layer() {
            self.pages.clear_layer();
            self.page_outbox.clear();
            self.page_outbox.push(PageCmd::ClearLayer);
        }
    }

    /// Include hidden pages and both sides of a reversible manifest. Historical
    /// group IDs alone are not residency evidence.
    pub(super) fn pin_sources(&self, pins: &mut BTreeSet<SourceId>) {
        let pin_pages = |pages: &PageState, pins: &mut BTreeSet<SourceId>| {
            // PageKey sorts by group first, so each group needs one lookup.
            let mut previous = None;
            for group in pages.resident_groups() {
                if previous == Some(group) {
                    continue;
                }
                previous = Some(group);
                if let Some(bindings) = self.groups.bindings.get(group.0 as usize) {
                    pins.extend(bindings.iter().map(|b| b.source));
                }
            }
        };
        pin_pages(&self.pages, pins);
        self.bands.pin_sources(pins);
        if let Some(undo) = self.pending.rollback_state() {
            pin_pages(&undo.view.pages, pins);
            undo.view.bands.pin_sources(pins);
        }
    }

    /// Source replacement: every tile of a binding group reading `source` goes.
    /// The evictions wait in the outbox for the next manifest. Returns true if
    /// an undelivered manifest was dropped.
    pub fn invalidate(&mut self, source: SourceId) -> bool {
        let dropped = self.tile_event();
        let dead: BTreeSet<GroupId> = self
            .groups
            .ids
            .iter()
            .filter(|((inputs, _), _)| inputs.iter().any(|i| i.source == source))
            .map(|(_, &g)| g)
            .collect();
        let slots = self.pages.invalidate(&dead);
        if self.bands.invalidate(source) || !slots.is_empty() {
            self.generation.0 += 1;
        }
        self.page_outbox
            .extend(slots.into_iter().map(PageCmd::Evict));
        dropped
    }

    /// Total bytes the model says the host holds: fixed, textures and each
    /// scene's merged geometry.
    pub fn gpu_bytes(&self) -> u64 {
        let (pages, bands) = self.host_pools();
        self.fixed_bytes + pages.bytes() + bands.bytes()
    }

    pub fn view_query(&self) -> Option<rg_core::QueryId> {
        self.view_query
    }

    /// Resident complete tiles of one single-view binding group.
    pub fn have_single(&self, group: GroupId) -> Vec<TileCoord> {
        self.pages.complete_tiles(group)
    }

    /// A strip of rows `[y0, y1)` of manifest tile `id` reached the host for
    /// the installed view of `query`; `invalid` bounds its nodata words. Only a
    /// strip starting at the prefix extends it; others wait for the gap to fill.
    pub fn observe_strip(
        &mut self,
        query: rg_core::QueryId,
        id: u32,
        y0: u32,
        y1: u32,
        invalid: Option<Rect>,
    ) {
        if self.view_query != Some(query) {
            return;
        }
        self.pending.retire_delivered();
        self.pages.observe_values(id, y0, y1, invalid);
    }

    /// Partial prefixes the installed view resumes, as `(tile id, rows)`.
    pub fn resumed(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.pages.resumed()
    }

    /// Tiles of the installed paged view that need no display strip
    /// ([`PageState::settled_tiles`]).
    pub fn settled_tiles(&self) -> impl Iterator<Item = TileCoord> + '_ {
        self.pages.settled_tiles()
    }

    /// Resident complete tiles per binding group of the *current* scenes (the
    /// renderer draws only tiles whose scene is in the painter set).
    pub fn have_mosaic(
        &mut self,
        scenes: &BTreeSet<Vec<InputBinding>>,
    ) -> BTreeMap<Vec<InputBinding>, BTreeSet<TileCoord>> {
        scenes
            .iter()
            .filter_map(|inputs| {
                let group = self.group(inputs);
                let tiles = self.pages.complete_tiles(group);
                (!tiles.is_empty()).then(|| (inputs.clone(), tiles.into_iter().collect()))
            })
            .collect()
    }

    /// The view's query left the engine: its view is final. A delivered
    /// manifest's rollback snapshot is retired with it, so a late
    /// `manifest_failed` (e.g. for a COMMIT-only warm view that completed
    /// without strips) cannot undo the ledger under, and cancel, an unrelated
    /// subsequent query.
    pub fn commit(&mut self) {
        self.view_query = None;
        self.pending.retire_delivered();
    }
}

#[cfg(test)]
mod transactions;
