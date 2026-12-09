//! Native residency ledger (work item 3.9).
//!
//! The single source of truth for the tiles the host's `NativeRenderer` holds:
//! the resident set, each tile's row frontier and completion, the exact WebGL
//! byte accounting, and every budget-driven eviction decision. It decides; the
//! host only executes the Manifest v3 `evict`/`alloc`/`commit` commands the
//! ledger emits, and never reports what it holds. The engine plans each
//! camera/mosaic submit against [`ResidencyLedger::have_single`] /
//! [`ResidencyLedger::have_mosaic`].
//!
//! # Byte model
//! Exactly the quantities `gl_native.js` adds to its `GpuLedger`:
//! * texture: `(w + 2) * (h + 2) * 4` — R32UI and RGBA8 are both four bytes per
//!   texel, including the one-texel gutter (`textureBytes`);
//! * scene geometry: the host merges the meshes of each scene (binding group)
//!   into one vertex and one index buffer that always fit its tiles exactly.
//!   A scene of `V` vertices and `I` indices holds `V * 24` (`VERTEX_BYTES`)
//!   plus `I * 2`, or `I * 4` once `V` exceeds what 16-bit indices address
//!   (`sceneGeometryBytes` in `gl/scene_geometry.js`).
//!
//! No safety factor is applied. Bytes the renderer holds outside tiles (ramp
//! LUT, world-copy origins, owned drawable) are host state; supply them with
//! [`ResidencyLedger::set_fixed_bytes`].
//!
//! # Order
//! Tiles are kept in LRU order. Installing a manifest touches its tiles in
//! manifest order, the analogue of JS's delete-and-reinsert into its `Map`, so
//! offscreen tiles are evicted oldest-first.
use rg_core::{Rect, SourceId, TileCoord};
use rg_expr::Program;
use rg_kernel::RgbStretch;
use rg_plan::{InputBinding, MeshLevel, TileMesh};
use std::collections::{BTreeMap, BTreeSet};

/// `VERTEX_BYTES` in `gl_native.js`: vec2 offset high, vec2 offset low, vec2 pixel.
pub(crate) const VERTEX_BYTES: u64 = 24;
/// Most vertices 16-bit indices address: WebGL2 always restarts primitives at
/// the all-ones index.
const MAX_SHORT_VERTICES: u64 = 0xffff;

/// `textureBytes(w, h)`.
pub(crate) fn texture_bytes(w: u32, h: u32) -> u64 {
    (u64::from(w) + 2) * (u64::from(h) + 2) * 4
}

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
    pub(crate) fn raw(self) -> u32 {
        self.0
    }
}

pub(crate) type TileKey = (GroupId, TileCoord);

/// One record of an installed manifest, as `_installManifest` reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewEntry {
    /// Manifest tile id (index in `visible`).
    pub id: u32,
    pub key: TileKey,
    pub w: u32,
    pub h: u32,
    pub vertices: u32,
    pub indices: u32,
    /// Topology word (grid cells or a content key): the identity of the mesh.
    pub cells: u32,
    pub underlay: bool,
}

impl ViewEntry {
    pub fn from_mesh(group: GroupId, m: &TileMesh) -> Self {
        let t = m.tile;
        Self {
            id: t.tile_id,
            key: (group, t.coord()),
            w: t.valid_rect.width(),
            h: t.valid_rect.height(),
            vertices: m.vertices.len() as u32,
            indices: m.indices.len() as u32,
            cells: m.topology.to_wire(),
            underlay: m.level == MeshLevel::Underlay,
        }
    }

    fn mesh(&self) -> Mesh {
        Mesh {
            vertices: u64::from(self.vertices),
            indices: u64::from(self.indices),
        }
    }
}

/// Vertex and index counts: one tile's mesh, or the sum over a scene's tiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Mesh {
    vertices: u64,
    indices: u64,
}

impl Mesh {
    /// Bytes of a scene holding exactly these counts.
    fn bytes(self) -> u64 {
        scene_geometry_bytes(self.vertices, self.indices)
    }
}

/// What the ledger decided; the content of a future Manifest v3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    /// A tile gets a texture (and geometry if new).
    Alloc(TileKey),
    /// A tile's texture and geometry are released.
    Evict(TileKey),
    /// An underlay record dropped to fit the budget.
    Skip(u32),
    /// A tile finished streaming and joins `have`.
    Commit(TileKey),
    /// Manifest tile `id` keeps the first `rows` display rows the host
    /// already holds from an earlier view; streaming resumes after them.
    Resume(u32, u32),
    /// The layer identity changed (mode switch or different single-view
    /// sources): the host drops every tile before anything else.
    ClearLayer,
    /// The expression, stretch or pixel format changed: the host drops every
    /// texture (geometry stays) before anything else.
    DropTextures,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Overflow {
    pub needed: u64,
    pub cap: u64,
}

/// What the host holds of a tile's texture. Only a contiguous prefix counts
/// as drawn rows: an out-of-order strip waits in `ahead` until the gap fills.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Texture {
    /// No texture allocated.
    Absent,
    /// Streaming: rows `[0, prefix)` are held. `ahead` are disjoint, sorted
    /// intervals received beyond a gap; they never count toward `prefix`.
    Partial {
        prefix: u32,
        ahead: Vec<(u32, u32)>,
        /// Bounding box of the nodata words in every strip received so far.
        invalid: Option<Rect>,
    },
    /// Fully streamed and committed.
    Complete { invalid: Option<Rect> },
}

fn union(a: Option<Rect>, b: Option<Rect>) -> Option<Rect> {
    match (a, b) {
        (Some(a), Some(b)) => Some(Rect::new(
            a.x0.min(b.x0),
            a.y0.min(b.y0),
            a.x1.max(b.x1),
            a.y1.max(b.y1),
        )),
        (a, b) => a.or(b),
    }
}

impl Texture {
    fn fresh() -> Self {
        Self::Partial {
            prefix: 0,
            ahead: Vec::new(),
            invalid: None,
        }
    }

    fn is_complete(&self) -> bool {
        matches!(self, Self::Complete { .. })
    }

    /// Complete and without a single nodata texel: it hides anything beneath it.
    fn is_opaque(&self) -> bool {
        matches!(self, Self::Complete { invalid: None })
    }

    /// Record rows `[y0, y1)` of a tile `h` rows tall.
    fn observe(&mut self, h: u32, y0: u32, y1: u32, bad: Option<Rect>) {
        let Self::Partial {
            prefix,
            ahead,
            invalid,
        } = self
        else {
            return;
        };
        *invalid = union(*invalid, bad);
        let (y0, y1) = (y0.min(h), y1.min(h));
        if y1 <= y0 {
            return;
        }
        if y0 <= *prefix {
            *prefix = (*prefix).max(y1);
        } else {
            ahead.push((y0, y1));
            ahead.sort_unstable();
        }
        // Merge every interval the prefix has now reached.
        while let Some(&(a, b)) = ahead.first() {
            if a > *prefix {
                break;
            }
            *prefix = (*prefix).max(b);
            ahead.remove(0);
        }
    }
}

#[derive(Clone)]
struct Tile {
    w: u32,
    h: u32,
    /// Topology word of the live geometry; `None` once dropped.
    cells: Option<u32>,
    /// The live geometry's share of its scene's buffers; zero once dropped.
    mesh: Mesh,
    texture: Texture,
    /// Rows generated for the current view (`genRows`); `h` means fully streamed.
    rows: u32,
    tick: u64,
}

impl Tile {
    fn texture_bytes(&self) -> u64 {
        if self.texture == Texture::Absent {
            0
        } else {
            texture_bytes(self.w, self.h)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Single,
    Mosaic,
}

/// Running byte total of a candidate resident set. Textures add up tile by
/// tile; geometry is priced per scene, whose index width follows its size.
struct Charge {
    total: u64,
    scenes: BTreeMap<GroupId, Mesh>,
}

impl Charge {
    fn add(&mut self, group: GroupId, texture: u64, mesh: Mesh) {
        let scene = self.scenes.entry(group).or_default();
        self.total -= scene.bytes();
        scene.vertices += mesh.vertices;
        scene.indices += mesh.indices;
        self.total += scene.bytes() + texture;
    }

    fn remove(&mut self, group: GroupId, texture: u64, mesh: Mesh) {
        let scene = self.scenes.entry(group).or_default();
        self.total -= scene.bytes() + texture;
        scene.vertices -= mesh.vertices;
        scene.indices -= mesh.indices;
        self.total += scene.bytes();
    }
}

/// Bumped whenever evidence a planner may have borrowed from the ledger (the
/// resident, complete and opaque sets) stops being true: a fit that started
/// under an older generation restarts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResidencyGeneration(u64);

/// The part of the ledger a v3 view changes: what an undelivered manifest undoes.
/// Never holds `cap`, `fixed_bytes`, layer identity or `seq`.
#[derive(Default)]
struct ViewState {
    tiles: BTreeMap<TileKey, Tile>,
    lru: BTreeMap<u64, TileKey>,
    clock: u64,
    visible: Vec<Option<TileKey>>,
    view_query: Option<rg_core::QueryId>,
    decisions: Vec<Decision>,
    commits: Vec<TileKey>,
}

/// A v3 manifest's rollback snapshot.
struct PendingView {
    seq: u32,
    base_epoch: u64,
    /// The view state before the manifest, to restore if it is dropped or fails.
    delta: ViewState,
    /// Host-event evictions the manifest carried; they return to the outbox.
    outbox: Vec<Decision>,
}

/// Lifecycle of the latest Manifest v3 view emitted by [`ResidencyLedger::plan_view`].
enum PendingManifest {
    /// Queued in `Engine::pending_actions`, not yet returned by `poll()`.
    /// Any host event or cancel rolls it back cleanly.
    Queued(PendingView),
    /// Returned by `poll()`: optimistically committed, keeping a rollback
    /// snapshot in case the host reports [`ResidencyLedger::failed`].
    Delivered(PendingView),
}

#[derive(Default)]
pub(crate) struct ResidencyLedger {
    mode: Option<Mode>,
    /// Identity of the layer the resident textures were generated for.
    programs: Vec<Program>,
    stretch: Option<[u32; 7]>,
    rgba: bool,
    groups: BTreeMap<Vec<InputBinding>, GroupId>,
    tiles: BTreeMap<TileKey, Tile>,
    /// Tile keys by last-touch tick (oldest first).
    lru: BTreeMap<u64, TileKey>,
    clock: u64,
    /// Entries of the installed manifest by tile id.
    visible: Vec<Option<TileKey>>,
    /// The query whose manifest is installed (for settling).
    view_query: Option<rg_core::QueryId>,
    fixed_bytes: u64,
    decisions: Vec<Decision>,
    /// Real host budget; `None` plans against the caller's planning budget.
    cap: Option<u64>,
    /// Largest texture dimension the host can allocate (`MAX_TEXTURE_SIZE`); `None` is unbounded.
    max_texture_size: Option<u32>,
    /// Tiles committed since the last view, emitted ahead of the next view's commands.
    commits: Vec<TileKey>,
    /// Host-event evictions (`invalidate`, `clear`) awaiting the next manifest.
    /// Only `plan_view` drains it; `begin_view` never touches it.
    outbox: Vec<Decision>,
    /// Sequence number of the last v3 manifest emitted. Never repeats.
    seq: u32,
    /// The latest v3 manifest: queued until `poll()` delivers it, then kept as
    /// a rollback snapshot for `failed(seq)` until superseded or strips land.
    pending: Option<PendingManifest>,
    /// Counts host events; a queued view is always based on the current epoch.
    epoch: u64,
    generation: ResidencyGeneration,
    pub overflows: u64,
}

impl ResidencyLedger {
    fn restore_pending(&mut self, p: PendingView) {
        self.restore_view(p.delta);
        let later = std::mem::replace(&mut self.outbox, p.outbox);
        self.outbox.extend(later);
    }

    /// Config changes (`set_fixed_bytes`, `set_cap`, `set_max_texture_size`)
    /// drop an undelivered manifest because it was budgeted under the old
    /// limits, but leave an already-delivered manifest committed (and keep its
    /// rollback snapshot, since `ViewState` never holds config fields).
    fn config_event(&mut self) -> bool {
        self.epoch += 1;
        if matches!(self.pending, Some(PendingManifest::Queued(_))) {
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
        match self.pending.take() {
            Some(PendingManifest::Queued(p)) => {
                self.restore_pending(p);
                self.generation.0 += 1;
                true
            }
            Some(PendingManifest::Delivered(_)) | None => false,
        }
    }

    pub fn generation(&self) -> ResidencyGeneration {
        self.generation
    }

    #[cfg(test)]
    pub fn has_pending(&self) -> bool {
        matches!(self.pending, Some(PendingManifest::Queued(_)))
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

    pub fn cap_or(&self, planning: u64) -> u64 {
        self.cap.unwrap_or(planning)
    }

    fn take_view(&self) -> ViewState {
        ViewState {
            tiles: self.tiles.clone(),
            lru: self.lru.clone(),
            clock: self.clock,
            visible: self.visible.clone(),
            view_query: self.view_query,
            decisions: self.decisions.clone(),
            commits: self.commits.clone(),
        }
    }

    fn restore_view(&mut self, v: ViewState) {
        self.tiles = v.tiles;
        self.lru = v.lru;
        self.clock = v.clock;
        self.visible = v.visible;
        self.view_query = v.view_query;
        self.decisions = v.decisions;
        self.commits = v.commits;
    }

    /// Plan a view and, for Manifest v3, wrap `blob` with the ordered commands.
    /// A v3 view that cannot fit under `cap` is an [`Overflow`] (the ledger is
    /// unchanged; the caller fails the query). Without `v3` (engines driven
    /// without a host renderer) the ledger still tracks the view, an overflow
    /// returns `blob` as is, and nothing is emitted. A v3 view stays
    /// *pending* (see [`Self::rollback`]) until [`Self::delivered`].
    pub fn plan_view(
        &mut self,
        query: rg_core::QueryId,
        cap: u64,
        entries: &[ViewEntry],
        v3: bool,
        blob: Vec<u8>,
    ) -> Result<Vec<u8>, Overflow> {
        // A queued manifest the host never received is superseded by this one;
        // an already-delivered manifest's rollback snapshot is retired.
        match self.pending.take() {
            Some(PendingManifest::Queued(p)) => self.restore_pending(p),
            Some(PendingManifest::Delivered(_)) | None => {}
        }
        let before = v3.then(|| self.take_view());
        if let Err(overflow) = self.begin_view(query, cap, entries) {
            return if v3 { Err(overflow) } else { Ok(blob) };
        }
        let Some(delta) = before else {
            self.commits.clear();
            self.outbox.clear();
            return Ok(blob);
        };
        self.seq += 1;
        let carried = std::mem::take(&mut self.outbox);
        let is_layer = |d: &&Decision| matches!(d, Decision::ClearLayer | Decision::DropTextures);
        let mut commands: Vec<Decision> = carried.iter().filter(is_layer).copied().collect();
        commands.extend(self.commits.drain(..).map(Decision::Commit));
        commands.extend(carried.iter().filter(|d| !is_layer(d)));
        commands.extend_from_slice(&self.decisions);
        let ids: BTreeMap<TileKey, u32> = entries.iter().map(|e| (e.key, e.id)).collect();
        self.pending = Some(PendingManifest::Queued(PendingView {
            seq: self.seq,
            base_epoch: self.epoch,
            delta,
            outbox: carried,
        }));
        Ok(crate::manifest_v3::wrap(
            self.seq,
            &commands,
            |k| ids[k],
            &blob,
        ))
    }

    /// The host could not install manifest `seq`: roll back exactly its delta
    /// (view, commands and the evictions it carried). The generation moves,
    /// since planners may have borrowed evidence from the view. False if `seq`
    /// is not the latest manifest's rollback snapshot (nothing to undo).
    pub fn failed(&mut self, seq: u32) -> bool {
        let matches = match &self.pending {
            Some(PendingManifest::Queued(p) | PendingManifest::Delivered(p)) => p.seq == seq,
            None => false,
        };
        if !matches {
            return false;
        }
        let Some(PendingManifest::Queued(p) | PendingManifest::Delivered(p)) = self.pending.take()
        else {
            unreachable!()
        };
        self.restore_pending(p);
        self.generation.0 += 1;
        true
    }

    /// The host received the latest manifest: commit it optimistically while
    /// keeping its rollback snapshot for [`Self::failed`].
    pub fn delivered(&mut self) {
        if matches!(self.pending, Some(PendingManifest::Queued(_))) {
            let Some(PendingManifest::Queued(p)) = self.pending.take() else {
                unreachable!()
            };
            debug_assert_eq!(p.base_epoch, self.epoch, "host event kept a stale view");
            debug_assert_eq!(p.seq, self.seq);
            self.pending = Some(PendingManifest::Delivered(p));
        }
    }

    /// The latest v3 manifest was dropped before delivery (superseded or
    /// cancelled): undo its view and return the evictions it carried to the
    /// outbox. Its sequence number is not reused. Already-delivered manifests
    /// are unaffected.
    pub fn rollback(&mut self) {
        if matches!(self.pending, Some(PendingManifest::Queued(_))) {
            let Some(PendingManifest::Queued(p)) = self.pending.take() else {
                unreachable!()
            };
            self.restore_pending(p);
        }
    }

    pub fn group(&mut self, inputs: &[InputBinding]) -> GroupId {
        let next = GroupId(self.groups.len() as u32);
        *self.groups.entry(inputs.to_vec()).or_insert(next)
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
        self.tile_event();
        // The host drops its own tiles on the commands the ledger emits, not
        // before: a submit the engine rejects leaves host and ledger untouched.
        if self.mode.is_some_and(|m| m != mode) {
            self.clear_layer();
        }
        self.mode = Some(mode);
        if !mosaic {
            let keep = self.groups.contains_key(inputs) && self.groups.len() == 1;
            if !keep && !self.tiles.is_empty() {
                self.clear_layer();
            }
            if !keep {
                self.groups.clear();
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
            && self.stretch == bits
            && self.rgba == rgba;
        if !same {
            self.generation.0 += 1;
            self.visible.clear();
            let keys: Vec<_> = self.tiles.keys().copied().collect();
            let any = !keys.is_empty();
            for key in keys {
                self.drop_texture(key);
            }
            if any && !self.outbox.contains(&Decision::ClearLayer) {
                self.outbox.push(Decision::DropTextures);
            }
        }
        self.programs = programs.to_vec();
        self.stretch = bits;
        self.rgba = rgba;
    }

    /// The host dropped every tile (context loss, hidden page, forced replay).
    /// Applies to what the host holds: an undelivered manifest is dropped
    /// first. Returns true if one was. Bumps the generation.
    pub fn clear(&mut self) -> bool {
        let dropped = self.tile_event();
        self.clear_tiles(true);
        dropped
    }

    /// Every tile goes and the host is told with one `ClearLayer` command, which
    /// subsumes the evictions and texture drops still waiting in the outbox.
    fn clear_layer(&mut self) {
        let had = !self.tiles.is_empty();
        self.clear_tiles(false);
        if had {
            self.outbox.clear();
            self.outbox.push(Decision::ClearLayer);
        }
    }

    fn clear_tiles(&mut self, emit: bool) {
        self.generation.0 += 1;
        let keys: Vec<_> = self.tiles.keys().copied().collect();
        for key in keys {
            if self.evict(key) && emit {
                self.outbox.push(Decision::Evict(key));
            }
        }
        self.visible.clear();
        self.view_query = None;
    }

    /// Source replacement: every tile of a binding group reading `source` goes.
    /// The evictions wait in the outbox for the next manifest. Returns true if
    /// an undelivered manifest was dropped.
    pub fn invalidate(&mut self, source: SourceId) -> bool {
        let dropped = self.tile_event();
        let dead: BTreeSet<GroupId> = self
            .groups
            .iter()
            .filter(|(inputs, _)| inputs.iter().any(|i| i.source == source))
            .map(|(_, &g)| g)
            .collect();
        let keys: Vec<_> = self
            .tiles
            .keys()
            .filter(|k| dead.contains(&k.0))
            .copied()
            .collect();
        if !keys.is_empty() {
            self.generation.0 += 1;
        }
        for key in keys {
            if self.evict(key) {
                self.outbox.push(Decision::Evict(key));
            }
        }
        self.visible
            .retain(|k| k.is_none_or(|k| !dead.contains(&k.0)));
        if self.visible.iter().all(Option::is_none) {
            self.visible.clear();
        }
        dropped
    }

    /// Total bytes the model says the host holds: fixed, textures and each
    /// scene's merged geometry.
    pub fn gpu_bytes(&self) -> u64 {
        let mut charge = Charge {
            total: self.fixed_bytes,
            scenes: BTreeMap::new(),
        };
        for (key, t) in &self.tiles {
            charge.add(key.0, t.texture_bytes(), t.mesh);
        }
        charge.total
    }

    #[cfg(test)]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    #[cfg(test)]
    pub fn contains(&self, key: &TileKey) -> bool {
        self.tiles.contains_key(key)
    }

    /// Tiles whose textures are complete, in key order (what planning treats as resident).
    pub fn complete(&self) -> BTreeSet<TileKey> {
        self.tiles
            .iter()
            .filter(|(_, t)| t.texture.is_complete())
            .map(|(&k, _)| k)
            .collect()
    }

    #[cfg(test)]
    pub fn decisions(&self) -> &[Decision] {
        &self.decisions
    }

    pub fn view_query(&self) -> Option<rg_core::QueryId> {
        self.view_query
    }

    /// Resident complete tiles of one single-view binding group.
    pub fn have_single(&self, group: GroupId) -> Vec<TileCoord> {
        self.complete()
            .into_iter()
            .filter(|k| k.0 == group)
            .map(|k| k.1)
            .collect()
    }

    /// Complete tiles of the current scenes without a single nodata texel:
    /// they hide anything beneath them (`rg_mosaic::ResidentPixels::opaque`).
    pub fn opaque_mosaic(
        &mut self,
        scenes: &BTreeSet<Vec<InputBinding>>,
    ) -> BTreeMap<Vec<InputBinding>, BTreeSet<TileCoord>> {
        let live: BTreeMap<GroupId, &Vec<InputBinding>> =
            scenes.iter().map(|s| (self.group(s), s)).collect();
        let mut opaque: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
        for (key, t) in &self.tiles {
            if t.texture.is_opaque()
                && let Some(inputs) = live.get(&key.0)
            {
                opaque.entry((*inputs).clone()).or_default().insert(key.1);
            }
        }
        opaque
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
        if matches!(self.pending, Some(PendingManifest::Delivered(_))) {
            self.pending = None;
        }
        if let Some(Some(key)) = self.visible.get(id as usize)
            && let Some(t) = self.tiles.get_mut(key)
        {
            let h = t.h;
            t.texture.observe(h, y0, y1, invalid);
        }
    }

    /// Partial prefixes the installed view resumes, as `(tile id, rows)`.
    pub fn resumed(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.decisions.iter().filter_map(|d| match *d {
            Decision::Resume(id, rows) => Some((id, rows)),
            _ => None,
        })
    }

    /// Manifest tile ids of the installed view whose textures are complete.
    pub fn complete_visible(&self) -> impl Iterator<Item = u32> + '_ {
        self.visible.iter().enumerate().filter_map(|(id, key)| {
            let t = self.tiles.get(key.as_ref()?)?;
            t.texture.is_complete().then_some(id as u32)
        })
    }

    /// Resident complete tiles per binding group of the *current* scenes (the
    /// renderer draws only tiles whose scene is in the painter set).
    pub fn have_mosaic(
        &mut self,
        scenes: &BTreeSet<Vec<InputBinding>>,
    ) -> BTreeMap<Vec<InputBinding>, BTreeSet<TileCoord>> {
        let live: BTreeMap<GroupId, &Vec<InputBinding>> =
            scenes.iter().map(|s| (self.group(s), s)).collect();
        let mut have: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
        for (g, c) in self.complete() {
            if let Some(inputs) = live.get(&g) {
                have.entry((*inputs).clone()).or_default().insert(c);
            }
        }
        have
    }

    /// `_installManifest`: reserve the view's bytes, evict offscreen tiles
    /// oldest-first, then drop underlay records, until `cap` holds. On
    /// [`Overflow`] nothing changes (the renderer throws before mutating).
    pub fn begin_view(
        &mut self,
        query: rg_core::QueryId,
        cap: u64,
        entries: &[ViewEntry],
    ) -> Result<(), Overflow> {
        let wanted: BTreeSet<TileKey> = entries.iter().map(|e| e.key).collect();
        // An underlay the host cannot allocate is skipped here, never recorded.
        let oversized = |e: &ViewEntry| {
            e.underlay
                && self
                    .max_texture_size
                    .is_some_and(|max| e.w.max(e.h).saturating_add(2) > max)
        };
        let mut charge = Charge {
            total: self.fixed_bytes,
            scenes: BTreeMap::new(),
        };
        let mut skipped: BTreeSet<u32> = entries
            .iter()
            .filter(|e| oversized(e))
            .map(|e| e.id)
            .collect();
        for e in entries.iter().filter(|e| !skipped.contains(&e.id)) {
            charge.add(e.key.0, texture_bytes(e.w, e.h), e.mesh());
        }
        let mut offscreen = Vec::new();
        for key in self.lru.values() {
            if wanted.contains(key) {
                continue;
            }
            let t = &self.tiles[key];
            charge.add(key.0, t.texture_bytes(), t.mesh);
            offscreen.push((*key, t.texture_bytes(), t.mesh));
        }
        let mut evictions = Vec::new();
        for e in entries.iter().filter(|e| skipped.contains(&e.id)) {
            if self.tiles.contains_key(&e.key) {
                evictions.push(e.key);
            }
        }
        for &(key, texture, mesh) in &offscreen {
            if charge.total <= cap {
                break;
            }
            evictions.push(key);
            charge.remove(key.0, texture, mesh);
        }
        for e in entries {
            if charge.total <= cap {
                break;
            }
            if !e.underlay || skipped.contains(&e.id) {
                continue;
            }
            skipped.insert(e.id);
            if self.tiles.contains_key(&e.key) {
                evictions.push(e.key);
            }
            charge.remove(e.key.0, texture_bytes(e.w, e.h), e.mesh());
        }
        if charge.total > cap {
            self.overflows += 1;
            return Err(Overflow {
                needed: charge.total,
                cap,
            });
        }
        self.decisions.clear();
        for key in evictions {
            if self.evict(key) {
                self.decisions.push(Decision::Evict(key));
            }
        }
        // Obsolete meshes go before replacements are created.
        for e in entries.iter().filter(|e| !skipped.contains(&e.id)) {
            match self.tiles.get(&e.key) {
                Some(t) if (t.w, t.h) != (e.w, e.h) => {
                    if self.evict(e.key) {
                        self.decisions.push(Decision::Evict(e.key));
                    }
                }
                Some(t) if t.cells != Some(e.cells) => self.drop_geometry(e.key),
                _ => {}
            }
        }
        self.visible.clear();
        self.view_query = Some(query);
        for e in entries {
            if skipped.contains(&e.id) {
                self.decisions.push(Decision::Skip(e.id));
                continue;
            }
            let t = self.tiles.entry(e.key).or_insert(Tile {
                w: e.w,
                h: e.h,
                cells: None,
                mesh: Mesh::default(),
                texture: Texture::Absent,
                rows: 0,
                tick: 0,
            });
            if t.cells.is_none() {
                t.cells = Some(e.cells);
                t.mesh = e.mesh();
            }
            match &mut t.texture {
                Texture::Absent => {
                    t.texture = Texture::fresh();
                    self.decisions.push(Decision::Alloc(e.key));
                }
                Texture::Partial { prefix, ahead, .. } => {
                    // The host keeps an incomplete texture's contiguous rows.
                    // Resume after a prefix of at least one row (a one-row
                    // tile simply restarts). Strips beyond a gap are streamed
                    // again, so their intervals are forgotten (their nodata
                    // evidence stays: it can only make the tile less opaque).
                    if *prefix > 0 && t.h > 1 {
                        ahead.clear();
                        self.decisions.push(Decision::Resume(e.id, *prefix));
                    } else {
                        t.texture = Texture::fresh();
                    }
                }
                Texture::Complete { .. } => {}
            }
            t.rows = 0;
            self.lru.remove(&t.tick);
            self.clock += 1;
            t.tick = self.clock;
            self.lru.insert(t.tick, e.key);
            let slot = e.id as usize;
            if self.visible.len() <= slot {
                self.visible.resize(slot + 1, None);
            }
            self.visible[slot] = Some(e.key);
        }
        Ok(())
    }

    /// Row frontier: tile `id` has `rows` rows generated (monotone).
    pub fn advance_rows(&mut self, id: u32, rows: u32) {
        if let Some(Some(key)) = self.visible.get(id as usize)
            && let Some(t) = self.tiles.get_mut(key)
        {
            t.rows = t.rows.max(rows.min(t.h));
        }
    }

    /// `commit()`: every visible tile whose rows reached its height completes.
    pub fn commit(&mut self) {
        for key in self.visible.iter().flatten() {
            if let Some(t) = self.tiles.get_mut(key)
                && t.rows == t.h
                && let Texture::Partial { invalid, .. } = t.texture
            {
                t.texture = Texture::Complete { invalid };
                self.decisions.push(Decision::Commit(*key));
                self.commits.push(*key);
                if matches!(self.pending, Some(PendingManifest::Delivered(_))) {
                    self.pending = None;
                }
            }
        }
        self.view_query = None;
    }

    fn drop_texture(&mut self, key: TileKey) {
        self.commits.retain(|k| *k != key);
        if let Some(t) = self.tiles.get_mut(&key) {
            t.texture = Texture::Absent;
            t.rows = 0;
        }
    }

    fn drop_geometry(&mut self, key: TileKey) {
        if let Some(t) = self.tiles.get_mut(&key) {
            t.cells = None;
            t.mesh = Mesh::default();
        }
    }

    /// Drop a tile entirely; false if it was not resident. Callers record the
    /// `Evict` decision where it belongs (this view's, or the outbox).
    fn evict(&mut self, key: TileKey) -> bool {
        if !self.tiles.contains_key(&key) {
            return false;
        }
        self.commits.retain(|k| *k != key);
        self.drop_geometry(key);
        let t = self.tiles.remove(&key).expect("checked");
        self.lru.remove(&t.tick);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::QueryId;

    const G: GroupId = GroupId(0);
    const Q: QueryId = QueryId(1);

    fn coord(tx: u32) -> TileCoord {
        TileCoord { ifd: 0, tx, ty: 0 }
    }

    /// 512² tile on an 8-cell grid: 81 vertices, 384 indices.
    fn grid_entry(id: u32, tx: u32) -> ViewEntry {
        ViewEntry {
            id,
            key: (G, coord(tx)),
            w: 512,
            h: 512,
            vertices: 81,
            indices: 384,
            cells: 8,
            underlay: false,
        }
    }

    /// A grid tile's share of its scene's buffers (16-bit indices).
    const MESH: u64 = 81 * 24 + 384 * 2;
    const TILE: u64 = 514 * 514 * 4 + MESH;

    fn ledger() -> ResidencyLedger {
        let mut l = ResidencyLedger::default();
        l.group(&[]);
        l
    }

    #[test]
    fn byte_model_matches_gl_native_exactly() {
        // R32UI and RGBA8 are both four bytes per texel, gutter included.
        assert_eq!(texture_bytes(512, 512), 514 * 514 * 4);
        assert_eq!(texture_bytes(1, 1), 36);
        // A scene's merged buffers: 24 B vertices and 16-bit indices, 32-bit once
        // its vertices outnumber the indices below WebGL2's restart index 65535.
        assert_eq!(scene_geometry_bytes(81, 384), 81 * 24 + 384 * 2);
        assert_eq!(scene_geometry_bytes(65_535, 384), 65_535 * 24 + 384 * 2);
        assert_eq!(scene_geometry_bytes(65_536, 384), 65_536 * 24 + 384 * 4);
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0), grid_entry(1, 1)])
            .unwrap();
        // Two tiles of one scene: each adds its vertices and its own indices.
        assert_eq!(l.gpu_bytes(), 2 * TILE);
        // A content-keyed mesh is priced the same way.
        let explicit = ViewEntry {
            cells: 0x8000_0007,
            indices: 30,
            ..grid_entry(0, 9)
        };
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[explicit]).unwrap();
        assert_eq!(l.gpu_bytes(), 514 * 514 * 4 + 81 * 24 + 60);
        // Fixed host bytes (LUT, world-copy origins, drawable) ride along.
        l.set_fixed_bytes(1000);
        assert_eq!(l.gpu_bytes(), 514 * 514 * 4 + 81 * 24 + 60 + 1000);
    }

    #[test]
    fn index_width_is_priced_per_scene_and_follows_its_vertex_count() {
        // 1x1 textures (36 B) keep the arithmetic about geometry.
        let big = |id: u32, group: u32, tx: u32, vertices: u32| ViewEntry {
            id,
            key: (GroupId(group), coord(tx)),
            w: 1,
            h: 1,
            vertices,
            indices: 300,
            cells: 0x8000_0000 | id,
            underlay: false,
        };
        let mut l = ledger();
        // Two scenes of 40000 vertices each: neither outgrows 16-bit indices,
        // though together they hold 80000 vertices.
        l.begin_view(Q, u64::MAX, &[big(0, 0, 0, 40_000), big(1, 1, 0, 40_000)])
            .unwrap();
        assert_eq!(l.gpu_bytes(), 2 * (36 + 40_000 * 24 + 300 * 2));
        // A second tile takes scene 0 to 65536 vertices: every index of that
        // scene, the resident tile's included, becomes 32-bit. Scene 1 is unchanged.
        let q2 = QueryId(2);
        l.begin_view(
            q2,
            u64::MAX,
            &[
                big(0, 0, 0, 40_000),
                big(1, 1, 0, 40_000),
                big(2, 0, 1, 25_536),
            ],
        )
        .unwrap();
        let wide = 2 * 36 + 65_536 * 24 + 600 * 4;
        assert_eq!(l.gpu_bytes(), wide + 36 + 40_000 * 24 + 300 * 2);
        // The budget sees the same step: a cap that fits the 16-bit price of the
        // offscreen tile but not the scene's 32-bit one evicts it.
        let q3 = QueryId(3);
        let cap = wide + 36 + 40_000 * 24 + 300 * 2 - 1;
        l.begin_view(q3, cap, &[big(0, 0, 0, 40_000), big(2, 0, 1, 25_536)])
            .unwrap();
        assert_eq!(l.decisions(), [Decision::Evict((GroupId(1), coord(0)))]);
        assert_eq!(l.gpu_bytes(), wide);
        // Evicting a tile takes the scene back under the limit, and to 16-bit indices.
        l.begin_view(QueryId(4), u64::MAX, &[big(0, 0, 0, 40_000)])
            .unwrap();
        l.begin_view(
            QueryId(5),
            36 + 40_000 * 24 + 300 * 2,
            &[big(0, 0, 0, 40_000)],
        )
        .unwrap();
        assert_eq!(l.decisions(), [Decision::Evict((GroupId(0), coord(1)))]);
        assert_eq!(l.gpu_bytes(), 36 + 40_000 * 24 + 300 * 2);
    }

    #[test]
    fn a_partial_prefix_resumes_and_only_hole_free_textures_are_opaque() {
        use rg_core::QueryId;
        let mut l = ledger();
        let a = grid_entry(0, 0);
        let b = grid_entry(1, 1);
        l.begin_view(Q, u64::MAX, &[a, b]).unwrap();
        // Strips of another query never move the frontier.
        l.observe_strip(QueryId(9), 0, 0, 128, None);
        l.observe_strip(Q, 0, 0, 128, None);
        l.observe_strip(Q, 1, 0, 512, Some(Rect::new(3, 4, 5, 6)));
        l.advance_rows(1, 512);
        l.commit();
        // Tile 0 kept its 128-row prefix; the next view resumes it in place
        // (manifest id 1 now), and allocates nothing for either tile.
        let q2 = QueryId(2);
        l.begin_view(q2, u64::MAX, &[grid_entry(0, 1), grid_entry(1, 0)])
            .unwrap();
        assert_eq!(l.decisions(), [Decision::Resume(1, 128)]);
        assert_eq!(l.resumed().collect::<Vec<_>>(), [(1, 128)]);
        assert_eq!(l.complete_visible().collect::<Vec<_>>(), [0]);
        // Tile 1 is complete but held a nodata word: never opaque.
        let scenes = BTreeSet::from([Vec::new()]);
        assert!(l.opaque_mosaic(&scenes).is_empty());
        l.observe_strip(q2, 1, 0, 512, None);
        l.advance_rows(1, 512);
        l.commit();
        assert_eq!(
            l.opaque_mosaic(&scenes)[&Vec::new()],
            BTreeSet::from([coord(0)])
        );
        // A dropped texture restarts from row 0.
        l.select_layer(true, &[], &[], None, true);
        l.begin_view(QueryId(3), u64::MAX, &[grid_entry(0, 0)])
            .unwrap();
        assert!(l.resumed().next().is_none());
    }

    #[test]
    fn budget_evicts_offscreen_tiles_oldest_first() {
        let mut l = ledger();
        let cap = 3 * TILE;
        l.begin_view(
            Q,
            cap,
            &[grid_entry(0, 0), grid_entry(1, 1), grid_entry(2, 2)],
        )
        .unwrap();
        // Touch tile 0 again: LRU order is now 1, 2, 0.
        l.begin_view(Q, cap, &[grid_entry(0, 0)]).unwrap();
        assert_eq!(l.tile_count(), 3);
        // A new tile forces exactly one eviction: the oldest offscreen, tile 1.
        l.begin_view(Q, cap, &[grid_entry(0, 3)]).unwrap();
        assert_eq!(
            l.decisions(),
            [
                Decision::Evict((G, coord(1))),
                Decision::Alloc((G, coord(3)))
            ]
        );
        assert!(l.contains(&(G, coord(2))) && l.contains(&(G, coord(0))));
        // The next one takes tile 2.
        l.begin_view(Q, cap, &[grid_entry(0, 4)]).unwrap();
        assert_eq!(l.decisions()[0], Decision::Evict((G, coord(2))));
        assert!(l.gpu_bytes() <= cap);
    }

    #[test]
    fn wanted_tiles_are_never_evicted_and_underlays_yield_before_overflow() {
        let mut l = ledger();
        let under = ViewEntry {
            underlay: true,
            ..grid_entry(0, 0)
        };
        let fine = grid_entry(1, 1);
        // Both fit only if the underlay is dropped.
        let cap = TILE;
        l.begin_view(Q, cap, &[under, fine]).unwrap();
        assert_eq!(
            l.decisions(),
            [Decision::Skip(0), Decision::Alloc((G, coord(1)))]
        );
        assert!(!l.contains(&(G, coord(0))));
        // Two fine tiles cannot fit: overflow leaves the ledger untouched.
        let before = l.gpu_bytes();
        let err = l
            .begin_view(Q, cap, &[grid_entry(0, 5), grid_entry(1, 6)])
            .unwrap_err();
        assert!(err.needed > cap);
        assert_eq!((l.gpu_bytes(), l.overflows), (before, 1));
        assert!(l.contains(&(G, coord(1))));
    }

    #[test]
    fn row_frontier_commits_only_complete_visible_tiles() {
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0), grid_entry(1, 1)])
            .unwrap();
        assert!(l.complete().is_empty());
        l.advance_rows(0, 256);
        l.advance_rows(1, 512);
        l.commit();
        // Only the fully generated tile joins `have`.
        assert_eq!(l.complete(), BTreeSet::from([(G, coord(1))]));
        assert_eq!(l.decisions().last(), Some(&Decision::Commit((G, coord(1)))));
        // Rows are monotone and clamped.
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0)]).unwrap();
        l.advance_rows(0, 9999);
        l.advance_rows(0, 3);
        l.commit();
        // Tile 1 stays complete while offscreen, as in the renderer.
        assert_eq!(l.complete().len(), 2);
    }

    #[test]
    fn resized_tile_is_reallocated_and_forgets_completion() {
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0)]).unwrap();
        l.advance_rows(0, 512);
        l.commit();
        let smaller = ViewEntry {
            w: 100,
            h: 100,
            ..grid_entry(0, 0)
        };
        l.begin_view(Q, u64::MAX, &[smaller]).unwrap();
        assert!(l.complete().is_empty());
        assert_eq!(
            l.decisions(),
            [
                Decision::Evict((G, coord(0))),
                Decision::Alloc((G, coord(0)))
            ]
        );
        assert_eq!(l.gpu_bytes(), 102 * 102 * 4 + MESH);
    }

    #[test]
    fn a_scene_shrinks_with_each_evicted_tile_and_is_released_with_its_last() {
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0), grid_entry(1, 1)])
            .unwrap();
        l.evict((G, coord(0)));
        assert_eq!(l.gpu_bytes(), TILE);
        l.evict((G, coord(1)));
        assert_eq!(l.gpu_bytes(), 0);
    }

    #[test]
    fn source_replacement_and_layer_changes_invalidate() {
        let b = |s| InputBinding::fixed(SourceId(s), 0, 0);
        let (a, other) = ([b(1)], [b(2)]);
        let prog = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let mut l = ResidencyLedger::default();
        l.select_layer(false, &a, std::slice::from_ref(&prog), None, false);
        let g = l.group(&a);
        let e = ViewEntry {
            key: (g, coord(0)),
            ..grid_entry(0, 0)
        };
        l.begin_view(Q, u64::MAX, &[e]).unwrap();
        l.advance_rows(0, 512);
        l.commit();
        assert_eq!(l.complete().len(), 1);
        // Same layer again: residency survives.
        l.select_layer(false, &a, std::slice::from_ref(&prog), None, false);
        assert_eq!(l.complete().len(), 1);
        // A pixel-format change drops the texture but keeps geometry.
        l.select_layer(false, &a, std::slice::from_ref(&prog), None, true);
        assert!(l.complete().is_empty());
        assert_eq!(l.gpu_bytes(), MESH);
        // Another source set clears the single view entirely.
        l.select_layer(false, &other, std::slice::from_ref(&prog), None, true);
        assert_eq!((l.tile_count(), l.gpu_bytes()), (0, 0));
        // SourceReplaced drops every tile of groups reading the source.
        let g = l.group(&other);
        l.begin_view(
            Q,
            u64::MAX,
            &[ViewEntry {
                key: (g, coord(0)),
                ..grid_entry(0, 0)
            }],
        )
        .unwrap();
        l.invalidate(SourceId(1));
        assert_eq!(l.tile_count(), 1);
        l.invalidate(SourceId(2));
        assert_eq!((l.tile_count(), l.gpu_bytes()), (0, 0));
    }

    #[test]
    fn have_reports_only_complete_tiles_of_live_groups() {
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0), grid_entry(1, 1)])
            .unwrap();
        assert!(l.have_single(G).is_empty());
        l.advance_rows(0, 512);
        l.commit();
        assert_eq!(l.have_single(G), [coord(0)]);
        l.advance_rows(1, 512);
        l.commit();
        assert_eq!(l.have_single(G), [coord(0), coord(1)]);
    }

    #[test]
    fn v3_view_orders_commands_and_rolls_back_when_undelivered() {
        use crate::manifest_v3::*;
        let mut l = ledger();
        let cap = 2 * TILE;
        let blob = vec![7u8; 8];
        let out = l
            .plan_view(
                Q,
                cap,
                &[grid_entry(0, 0), grid_entry(1, 1)],
                true,
                blob.clone(),
            )
            .unwrap();
        let d = decode(&out).unwrap();
        assert_eq!((d.seq, d.geometry), (1, &blob[..]));
        assert_eq!(d.commands, [[OP_ALLOC, 0, 0, 0, 0], [OP_ALLOC, 1, 0, 0, 0]]);
        l.delivered();
        l.advance_rows(0, 512);
        l.advance_rows(1, 512);
        l.commit();
        // Next view: tile 0 stays, tile 1 is evicted for tile 2; commits lead (an evicted tile's is dropped).
        let out = l
            .plan_view(
                Q,
                cap,
                &[grid_entry(0, 0), grid_entry(1, 2)],
                true,
                blob.clone(),
            )
            .unwrap();
        let d = decode(&out).unwrap();
        assert_eq!(d.seq, 2);
        assert_eq!(
            d.commands,
            [
                [OP_COMMIT, 0, 0, 0, 0],
                [OP_EVICT, 0, 0, 1, 0],
                [OP_ALLOC, 1, 0, 0, 0],
            ]
        );
        // Dropped before the host saw it: tile 1 is resident again; seq 2 is spent.
        l.rollback();
        assert!(l.contains(&(G, coord(1))) && !l.contains(&(G, coord(2))));
        assert_eq!(l.complete().len(), 2);
        let out = l
            .plan_view(
                Q,
                cap,
                &[grid_entry(0, 0), grid_entry(1, 1)],
                true,
                blob.clone(),
            )
            .unwrap();
        assert_eq!(decode(&out).unwrap().seq, 3);
        // An overflow is an error and consumes no sequence number; without v3 it hands the blob back.
        let tiny = TILE;
        assert!(
            l.plan_view(
                Q,
                tiny,
                &[grid_entry(0, 5), grid_entry(1, 6)],
                true,
                blob.clone()
            )
            .is_err()
        );
        assert_eq!(
            l.plan_view(Q, cap, &[grid_entry(0, 0)], false, blob.clone())
                .unwrap(),
            blob
        );
    }

    fn evicts(d: &crate::manifest_v3::Decoded<'_>) -> Vec<[u32; 5]> {
        d.commands
            .iter()
            .copied()
            .filter(|c| c[0] == crate::manifest_v3::OP_EVICT)
            .collect()
    }

    /// A ledger over source 1 with tile 0 committed and delivered.
    fn warm() -> (ResidencyLedger, GroupId, u64) {
        let mut l = ResidencyLedger::default();
        let g = l.group(&[InputBinding::fixed(SourceId(1), 0, 0)]);
        let cap = 4 * TILE;
        let e = |id, tx| ViewEntry {
            key: (g, coord(tx)),
            ..grid_entry(id, tx)
        };
        l.plan_view(Q, cap, &[e(0, 0)], true, vec![]).unwrap();
        l.delivered();
        l.observe_strip(Q, 0, 0, 512, None);
        l.advance_rows(0, 512);
        l.commit();
        (l, g, cap)
    }

    #[test]
    fn source_replacement_in_the_undelivered_window_is_not_rolled_back() {
        let (mut l, g, cap) = warm();
        let e = |id, tx| ViewEntry {
            key: (g, coord(tx)),
            ..grid_entry(id, tx)
        };
        // A second manifest is built but the host never receives it...
        l.plan_view(QueryId(2), cap, &[e(0, 0), e(1, 1)], true, vec![])
            .unwrap();
        assert!(l.has_pending());
        // ...and the source is replaced meanwhile.
        assert!(l.invalidate(SourceId(1)));
        assert!(!l.has_pending());
        assert_eq!(l.tile_count(), 0);
        // Dropping the manifest again must not resurrect the replaced tiles.
        l.rollback();
        assert_eq!((l.tile_count(), l.complete().len()), (0, 0));
        // The host still holds tile 0: the next manifest evicts it, once.
        let out = l
            .plan_view(QueryId(3), cap, &[e(0, 5)], true, vec![])
            .unwrap();
        let d = crate::manifest_v3::decode(&out).unwrap();
        assert_eq!(evicts(&d), [[crate::manifest_v3::OP_EVICT, 0, 0, 0, 0]]);
        assert_eq!(
            d.seq, 3,
            "a dropped manifest's sequence number is not reused"
        );
    }

    #[test]
    fn clear_in_the_undelivered_window_does_not_resurrect_textures() {
        let (mut l, g, cap) = warm();
        l.set_cap(cap);
        let generation = l.generation();
        let e = ViewEntry {
            key: (g, coord(0)),
            ..grid_entry(0, 0)
        };
        l.plan_view(QueryId(2), cap, &[e], true, vec![]).unwrap();
        assert!(l.clear(), "an undelivered manifest was dropped");
        assert_ne!(l.generation(), generation, "an in-flight fit must restart");
        l.rollback();
        assert!(l.complete().is_empty() && l.tile_count() == 0);
        assert!(
            l.opaque_mosaic(&BTreeSet::from([vec![InputBinding::fixed(
                SourceId(1),
                0,
                0
            )]]))
            .is_empty()
        );
        // Budget and fixed bytes are not snapshotted by a view either.
        l.plan_view(QueryId(3), cap, &[e], true, vec![]).unwrap();
        l.set_fixed_bytes(77);
        l.set_cap(cap + 1);
        l.rollback();
        assert_eq!((l.cap_or(0), l.gpu_bytes()), (cap + 1, 77));
    }

    #[test]
    fn between_view_invalidations_survive_into_the_next_manifest() {
        let (mut l, g, cap) = warm();
        l.invalidate(SourceId(1));
        // `begin_view` clears the view's own decisions, never the outbox.
        let e = ViewEntry {
            key: (g, coord(9)),
            ..grid_entry(0, 9)
        };
        let out = l.plan_view(QueryId(2), cap, &[e], true, vec![]).unwrap();
        let d = crate::manifest_v3::decode(&out).unwrap();
        assert_eq!(evicts(&d), [[crate::manifest_v3::OP_EVICT, 0, 0, 0, 0]]);
        // Delivered: not emitted twice.
        l.delivered();
        let out = l.plan_view(QueryId(3), cap, &[e], true, vec![]).unwrap();
        assert!(evicts(&crate::manifest_v3::decode(&out).unwrap()).is_empty());
        // An undelivered manifest returns what it carried.
        l.invalidate(SourceId(1));
        l.plan_view(QueryId(4), cap, &[e], true, vec![]).unwrap();
        l.rollback();
        let out = l.plan_view(QueryId(5), cap, &[e], true, vec![]).unwrap();
        assert_eq!(evicts(&crate::manifest_v3::decode(&out).unwrap()).len(), 1);
    }

    #[test]
    fn an_out_of_order_strip_is_not_a_drawn_prefix() {
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0)]).unwrap();
        // Rows [256, 512) arrive first (a supersede follows): no prefix yet.
        l.observe_strip(Q, 0, 256, 512, None);
        l.begin_view(QueryId(2), u64::MAX, &[grid_entry(0, 0)])
            .unwrap();
        assert!(l.resumed().next().is_none(), "{:?}", l.decisions());
        // Out of order again, then the gap fills: the prefix merges to 512.
        l.observe_strip(QueryId(2), 0, 256, 512, None);
        l.observe_strip(QueryId(2), 0, 0, 256, None);
        l.begin_view(QueryId(3), u64::MAX, &[grid_entry(0, 0)])
            .unwrap();
        assert_eq!(l.resumed().collect::<Vec<_>>(), [(0, 512)]);
    }

    #[test]
    fn invalid_bounds_accumulate_per_strip_and_gate_opacity() {
        let scenes = BTreeSet::from([Vec::new()]);
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0)]).unwrap();
        l.observe_strip(Q, 0, 0, 256, None);
        l.observe_strip(Q, 0, 256, 512, Some(Rect::new(1, 300, 9, 301)));
        l.advance_rows(0, 512);
        l.commit();
        assert_eq!(l.complete().len(), 1);
        assert!(l.opaque_mosaic(&scenes).is_empty());
    }

    /// One ledger layer over source 1 (single view) with tile 0 committed and delivered.
    fn layered() -> (ResidencyLedger, Vec<InputBinding>) {
        let a = vec![InputBinding::fixed(SourceId(1), 0, 0)];
        let prog = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let mut l = ResidencyLedger::default();
        l.set_cap(u64::MAX / 2);
        l.select_layer(false, &a, std::slice::from_ref(&prog), None, false);
        let g = l.group(&a);
        let e = ViewEntry {
            key: (g, coord(0)),
            ..grid_entry(0, 0)
        };
        l.plan_view(Q, u64::MAX / 2, &[e], true, vec![]).unwrap();
        l.delivered();
        l.advance_rows(0, 512);
        l.commit();
        (l, a)
    }

    #[test]
    fn layer_changes_emit_clear_layer_and_drop_textures_in_the_next_manifest() {
        use crate::manifest_v3::*;
        let (mut l, a) = layered();
        let prog = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        // Same layer: nothing for the host to do.
        l.select_layer(false, &a, std::slice::from_ref(&prog), None, false);
        // A new pixel format drops textures only.
        l.select_layer(false, &a, std::slice::from_ref(&prog), None, true);
        let g = l.group(&a);
        let e = ViewEntry {
            key: (g, coord(0)),
            ..grid_entry(0, 0)
        };
        let out = l.plan_view(Q, u64::MAX / 2, &[e], true, vec![]).unwrap();
        let d = decode(&out).unwrap();
        assert_eq!(
            d.commands,
            [[OP_DROP_TEXTURES, 0, 0, 0, 0], [OP_ALLOC, 0, 0, 0, 0]]
        );
        l.delivered();
        // Different sources clear the layer; the clear subsumes the texture drop.
        let other = vec![InputBinding::fixed(SourceId(2), 0, 0)];
        l.select_layer(false, &a, std::slice::from_ref(&prog), None, false);
        l.select_layer(false, &other, std::slice::from_ref(&prog), None, false);
        let g = l.group(&other);
        let e = ViewEntry {
            key: (g, coord(0)),
            ..grid_entry(0, 0)
        };
        let out = l.plan_view(Q, u64::MAX / 2, &[e], true, vec![]).unwrap();
        let d = decode(&out).unwrap();
        assert_eq!(d.commands[0], [OP_CLEAR_LAYER, 0, 0, 0, 0]);
        assert_eq!(
            d.commands
                .iter()
                .filter(|c| c[0] == OP_DROP_TEXTURES)
                .count(),
            0
        );
    }

    #[test]
    fn a_rejected_submit_leaves_the_ledger_so_the_first_layer_resubmits_without_blanks() {
        // S1 is resident. A submit S2 the engine rejects never reaches `select_layer`,
        // and the host evicts nothing on its own: resubmitting S1 finds the tile
        // resident, emits no ClearLayer and no ALLOC.
        use crate::manifest_v3::*;
        let (mut l, a) = layered();
        let before = (l.gpu_bytes(), l.complete());
        let prog = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        l.select_layer(false, &a, std::slice::from_ref(&prog), None, false);
        let g = l.group(&a);
        assert_eq!(l.have_single(g), [coord(0)]);
        let e = ViewEntry {
            key: (g, coord(0)),
            ..grid_entry(0, 0)
        };
        let out = l.plan_view(Q, u64::MAX / 2, &[e], true, vec![]).unwrap();
        // Only the pending commit of the resident tile: no layer command, no ALLOC.
        assert_eq!(
            decode(&out).unwrap().commands,
            [[OP_COMMIT, g.raw(), 0, 0, 0]]
        );
        assert_eq!(before, (l.gpu_bytes(), l.complete()));
        // If S2 *was* planned but its manifest was never installed, the host
        // keeps S1, the ledger returns to S1, and the carried ClearLayer is retried.
        let other = vec![InputBinding::fixed(SourceId(2), 0, 0)];
        l.select_layer(false, &other, std::slice::from_ref(&prog), None, false);
        let g2 = l.group(&other);
        let e2 = ViewEntry {
            key: (g2, coord(0)),
            ..grid_entry(0, 0)
        };
        let out = l.plan_view(Q, u64::MAX / 2, &[e2], true, vec![]).unwrap();
        let seq = decode(&out).unwrap().seq;
        assert!(l.failed(seq));
        let out = l.plan_view(Q, u64::MAX / 2, &[e2], true, vec![]).unwrap();
        assert_eq!(
            decode(&out).unwrap().commands[0],
            [OP_CLEAR_LAYER, 0, 0, 0, 0]
        );
    }

    #[test]
    fn optimistic_delivery_keeps_config_updates_and_rolls_back_on_manifest_failed() {
        let mut l = ledger();
        l.set_cap(u64::MAX / 2);
        l.plan_view(Q, u64::MAX / 2, &[grid_entry(0, 0)], true, vec![])
            .unwrap();
        assert!(l.has_pending());
        // Delivery commits optimistically: no happy-path ack needed, and a config
        // update (fixed bytes / cap / max_texture_size) does not roll back the view.
        l.delivered();
        assert!(!l.has_pending());
        assert!(!l.set_fixed_bytes(5));
        assert!(l.contains(&(G, coord(0))));
        // Unknown sequence number changes nothing.
        assert!(!l.failed(9));
        assert!(l.contains(&(G, coord(0))));
        // Failure undoes the second view only, preserving config updates made after delivery.
        let gen_before = l.generation();
        l.plan_view(Q, u64::MAX / 2, &[grid_entry(0, 1)], true, vec![])
            .unwrap();
        l.delivered();
        assert!(!l.set_fixed_bytes(11));
        assert!(l.contains(&(G, coord(1))));
        assert!(l.failed(2));
        assert!(!l.contains(&(G, coord(1))) && l.contains(&(G, coord(0))));
        assert_ne!(l.generation(), gen_before);
        assert_eq!(l.gpu_bytes(), TILE + 11);
        // Once a strip lands on a delivered view, its rollback snapshot is retired.
        l.plan_view(QueryId(3), u64::MAX / 2, &[grid_entry(0, 2)], true, vec![])
            .unwrap();
        l.delivered();
        l.observe_strip(QueryId(3), 0, 0, 64, None);
        assert!(!l.failed(3));
        assert!(l.contains(&(G, coord(2))));
        // A tile-mutating host event (`clear`) also retires the rollback snapshot.
        l.plan_view(QueryId(4), u64::MAX / 2, &[grid_entry(0, 3)], true, vec![])
            .unwrap();
        l.delivered();
        assert!(!l.clear());
        assert!(!l.failed(4));
        assert_eq!(l.tile_count(), 0);
    }

    #[test]
    fn oversized_underlays_are_skipped_by_the_ledger_and_never_recorded() {
        let mut l = ledger();
        l.set_max_texture_size(512);
        let under = ViewEntry {
            underlay: true,
            ..grid_entry(0, 0)
        };
        let fine = ViewEntry {
            w: 510,
            h: 510,
            ..grid_entry(1, 1)
        };
        l.begin_view(Q, u64::MAX, &[under, fine]).unwrap();
        assert_eq!(
            l.decisions(),
            [Decision::Skip(0), Decision::Alloc((G, coord(1)))]
        );
        assert!(!l.contains(&(G, coord(0))));
        assert_eq!(l.gpu_bytes(), texture_bytes(510, 510) + MESH);
        // Unbounded again: the same underlay is recorded.
        l.set_max_texture_size(0);
        l.begin_view(Q, u64::MAX, &[under, fine]).unwrap();
        assert!(l.contains(&(G, coord(0))));
    }
}
