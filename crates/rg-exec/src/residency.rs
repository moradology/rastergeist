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
//! * vertex buffer: `vertices * 24` (`VERTEX_BYTES`);
//! * explicit (content-keyed) index buffer: `indices * 2`;
//! * shared regular-grid index buffer, once per distinct `cells` while any tile
//!   uses it: `6 * cells^2` indices of one byte when `(cells + 1)^2 <= 255`,
//!   else two (`gridWords`).
//!
//! No safety factor is applied. Bytes the renderer holds outside tiles (ramp
//! LUT, owned drawable) are host state; supply them with
//! [`ResidencyLedger::set_fixed_bytes`].
//!
//! # Order
//! Tiles are kept in LRU order. Installing a manifest touches its tiles in
//! manifest order, the analogue of JS's delete-and-reinsert into its `Map`, so
//! offscreen tiles are evicted oldest-first.
use rg_core::{SourceId, TileCoord};
use rg_expr::Program;
use rg_kernel::RgbStretch;
use rg_plan::{InputBinding, MeshLevel, TileMesh};
use std::collections::{BTreeMap, BTreeSet};

/// `VERTEX_BYTES` in `gl_native.js`: vec2 offset high, vec2 offset low, vec2 pixel.
pub(crate) const VERTEX_BYTES: u64 = 24;
/// High bit of a manifest record's topology word: content-keyed explicit indices.
const EXPLICIT: u32 = 0x8000_0000;

/// `textureBytes(w, h)`.
pub(crate) fn texture_bytes(w: u32, h: u32) -> u64 {
    (u64::from(w) + 2) * (u64::from(h) + 2) * 4
}

/// Bytes of the shared index buffer for an `n`-cell regular grid.
pub(crate) fn grid_bytes(cells: u32) -> u64 {
    let n = u64::from(cells);
    let width = if (n + 1) * (n + 1) <= 255 { 1 } else { 2 };
    6 * n * n * width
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
    /// Topology word: grid cells, or a content key with the high bit set.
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

    fn explicit(&self) -> bool {
        self.cells & EXPLICIT != 0
    }

    /// Texture, vertex buffer and (for explicit geometry) index buffer.
    fn bytes(&self) -> u64 {
        texture_bytes(self.w, self.h) + geometry_bytes(self.vertices, self.indices, self.cells)
    }
}

fn geometry_bytes(vertices: u32, indices: u32, cells: u32) -> u64 {
    u64::from(vertices) * VERTEX_BYTES
        + if cells & EXPLICIT != 0 {
            u64::from(indices) * 2
        } else {
            0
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Overflow {
    pub needed: u64,
    pub cap: u64,
}

#[derive(Clone)]
struct Tile {
    w: u32,
    h: u32,
    /// Topology word of the live geometry; `None` once dropped.
    cells: Option<u32>,
    geometry_bytes: u64,
    textured: bool,
    /// Rows generated for the current view (`genRows`); `h` means fully streamed.
    rows: u32,
    complete: bool,
    /// Display rows of an incomplete texture the host holds: the prefix of
    /// every strip emitted since its texture was allocated or last restarted.
    emitted: u32,
    /// Some emitted strip held a nodata word: the texture is not opaque.
    holes: bool,
    tick: u64,
}

impl Tile {
    fn bytes(&self) -> u64 {
        self.geometry_bytes
            + if self.textured {
                texture_bytes(self.w, self.h)
            } else {
                0
            }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Single,
    Mosaic,
}

/// Running total with `_installManifest`'s `charge` semantics for shared grids.
struct Charge {
    total: u64,
    grids: BTreeMap<u32, i64>,
}

impl Charge {
    fn add(&mut self, bytes: u64, cells: Option<u32>, sign: i64) {
        self.total = self.total.wrapping_add_signed(sign * bytes as i64);
        let Some(cells) = cells.filter(|c| c & EXPLICIT == 0) else {
            return;
        };
        let refs = self.grids.get(&cells).copied().unwrap_or(0) + sign;
        if refs == 0 || (refs == 1 && sign == 1) {
            self.total = self
                .total
                .wrapping_add_signed(sign * grid_bytes(cells) as i64);
        }
        self.grids.insert(cells, refs);
    }
}

#[derive(Default, Clone)]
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
    /// Users of each shared grid, by `cells`.
    grids: BTreeMap<u32, u32>,
    /// Entries of the installed manifest by tile id.
    visible: Vec<Option<TileKey>>,
    /// The query whose manifest is installed (for settling).
    view_query: Option<rg_core::QueryId>,
    fixed_bytes: u64,
    decisions: Vec<Decision>,
    /// Real host budget; `None` plans against the caller's planning budget.
    cap: Option<u64>,
    /// Tiles committed since the last view, emitted ahead of the next view's commands.
    commits: Vec<TileKey>,
    /// Sequence number of the last v3 manifest emitted.
    seq: u32,
    /// State before the latest v3 view, until the host has been handed its manifest.
    undelivered: Option<Box<ResidencyLedger>>,
    pub overflows: u64,
}

impl ResidencyLedger {
    pub fn set_fixed_bytes(&mut self, bytes: u64) {
        self.fixed_bytes = bytes;
    }

    /// The host's real GPU budget (`byteCap`), distinct from the planning budget.
    pub fn set_cap(&mut self, bytes: u64) {
        self.cap = (bytes > 0).then_some(bytes);
    }

    pub fn cap_or(&self, planning: u64) -> u64 {
        self.cap.unwrap_or(planning)
    }

    /// Plan a view and, for Manifest v3, wrap `blob` with the ordered commands.
    /// A v3 view that cannot fit under `cap` is an [`Overflow`] (the ledger is
    /// unchanged; the caller fails the query). Without `v3` (engines driven
    /// without a host renderer) the ledger still tracks the view, an overflow
    /// returns `blob` as is, and nothing is emitted. A v3 view stays
    /// *undelivered* (see [`Self::rollback`]) until [`Self::delivered`].
    pub fn plan_view(
        &mut self,
        query: rg_core::QueryId,
        cap: u64,
        entries: &[ViewEntry],
        v3: bool,
        blob: Vec<u8>,
    ) -> Result<Vec<u8>, Overflow> {
        let snapshot = v3.then(|| Box::new(self.clone()));
        if let Err(overflow) = self.begin_view(query, cap, entries) {
            return if v3 { Err(overflow) } else { Ok(blob) };
        }
        if !v3 {
            self.commits.clear();
            return Ok(blob);
        }
        self.seq += 1;
        let mut commands: Vec<Decision> = self.commits.drain(..).map(Decision::Commit).collect();
        commands.extend_from_slice(&self.decisions);
        let ids: BTreeMap<TileKey, u32> = entries.iter().map(|e| (e.key, e.id)).collect();
        self.undelivered = snapshot;
        Ok(crate::manifest_v3::wrap(
            self.seq,
            &commands,
            |k| ids[k],
            &blob,
        ))
    }

    /// The host received the latest manifest.
    pub fn delivered(&mut self) {
        self.undelivered = None;
    }

    /// The latest v3 manifest was dropped before delivery (superseded or
    /// cancelled): forget its decisions so the ledger keeps matching the host.
    pub fn rollback(&mut self) {
        if let Some(mut before) = self.undelivered.take() {
            before.overflows = self.overflows;
            *self = *before;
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
        if self.mode.is_some_and(|m| m != mode) {
            self.clear();
        }
        self.mode = Some(mode);
        if !mosaic {
            let keep = self.groups.contains_key(inputs) && self.groups.len() == 1;
            if !keep && !self.tiles.is_empty() {
                self.clear();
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
            self.visible.clear();
            let keys: Vec<_> = self.tiles.keys().copied().collect();
            for key in keys {
                self.drop_texture(key);
            }
        }
        self.programs = programs.to_vec();
        self.stretch = bits;
        self.rgba = rgba;
    }

    pub fn clear(&mut self) {
        let keys: Vec<_> = self.tiles.keys().copied().collect();
        for key in keys {
            self.evict(key);
        }
        self.visible.clear();
        self.view_query = None;
    }

    /// Source replacement: every tile of a binding group reading `source` goes.
    pub fn invalidate(&mut self, source: SourceId) {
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
        for key in keys {
            self.evict(key);
        }
        self.visible
            .retain(|k| k.is_none_or(|k| !dead.contains(&k.0)));
        if self.visible.iter().all(Option::is_none) {
            self.visible.clear();
        }
    }

    /// Total bytes the model says the host holds: tiles, shared grids, fixed.
    pub fn gpu_bytes(&self) -> u64 {
        self.fixed_bytes
            + self.tiles.values().map(Tile::bytes).sum::<u64>()
            + self.grids.keys().map(|&c| grid_bytes(c)).sum::<u64>()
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
            .filter(|(_, t)| t.complete && t.textured)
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
            if t.complete
                && t.textured
                && !t.holes
                && let Some(inputs) = live.get(&key.0)
            {
                opaque.entry((*inputs).clone()).or_default().insert(key.1);
            }
        }
        opaque
    }

    /// A strip of manifest tile `id` ending at row `end` reached the host for
    /// the installed view of `query`; `holes` if it held a nodata word.
    pub fn observe_strip(&mut self, query: rg_core::QueryId, id: u32, end: u32, holes: bool) {
        if self.view_query != Some(query) {
            return;
        }
        if let Some(Some(key)) = self.visible.get(id as usize)
            && let Some(t) = self.tiles.get_mut(key)
            && t.textured
        {
            t.emitted = t.emitted.max(end.min(t.h));
            t.holes |= holes;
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
            (t.complete && t.textured).then_some(id as u32)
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
        let mut charge = Charge {
            total: self.fixed_bytes,
            grids: BTreeMap::new(),
        };
        for e in entries {
            charge.add(e.bytes(), Some(e.cells), 1);
        }
        let mut offscreen = Vec::new();
        for key in self.lru.values() {
            if wanted.contains(key) {
                continue;
            }
            let t = &self.tiles[key];
            charge.add(t.bytes(), t.cells, 1);
            offscreen.push((*key, t.bytes(), t.cells));
        }
        let mut evictions = Vec::new();
        let mut skipped = BTreeSet::new();
        for &(key, bytes, cells) in &offscreen {
            if charge.total <= cap {
                break;
            }
            evictions.push(key);
            charge.add(bytes, cells, -1);
        }
        for e in entries {
            if charge.total <= cap {
                break;
            }
            if !e.underlay {
                continue;
            }
            skipped.insert(e.id);
            if self.tiles.contains_key(&e.key) {
                evictions.push(e.key);
            }
            charge.add(e.bytes(), Some(e.cells), -1);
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
            self.evict(key);
        }
        // Obsolete meshes go before replacements are created.
        for e in entries.iter().filter(|e| !skipped.contains(&e.id)) {
            match self.tiles.get(&e.key) {
                Some(t) if (t.w, t.h) != (e.w, e.h) => self.evict(e.key),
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
                geometry_bytes: 0,
                textured: false,
                rows: 0,
                complete: false,
                emitted: 0,
                holes: false,
                tick: 0,
            });
            if t.cells.is_none() {
                t.cells = Some(e.cells);
                t.geometry_bytes = geometry_bytes(e.vertices, e.indices, e.cells);
                if !e.explicit() {
                    *self.grids.entry(e.cells).or_default() += 1;
                }
            }
            if !t.textured {
                t.textured = true;
                t.emitted = 0;
                t.holes = false;
                self.decisions.push(Decision::Alloc(e.key));
            } else if !t.complete {
                // The host keeps an incomplete texture's rows. Resume after a
                // prefix of at least one row (a one-row tile simply restarts).
                if t.emitted > 0 && t.h > 1 {
                    self.decisions.push(Decision::Resume(e.id, t.emitted));
                } else {
                    t.emitted = 0;
                    t.holes = false;
                }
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
                && t.textured
                && t.rows == t.h
                && !t.complete
            {
                t.complete = true;
                self.decisions.push(Decision::Commit(*key));
                self.commits.push(*key);
            }
        }
        self.view_query = None;
    }

    fn drop_texture(&mut self, key: TileKey) {
        self.commits.retain(|k| *k != key);
        if let Some(t) = self.tiles.get_mut(&key) {
            t.textured = false;
            t.complete = false;
            t.rows = 0;
            t.emitted = 0;
            t.holes = false;
        }
    }

    fn drop_geometry(&mut self, key: TileKey) {
        let Some(t) = self.tiles.get_mut(&key) else {
            return;
        };
        if let Some(cells) = t.cells.take()
            && cells & EXPLICIT == 0
            && let Some(users) = self.grids.get_mut(&cells)
        {
            *users -= 1;
            if *users == 0 {
                self.grids.remove(&cells);
            }
        }
        t.geometry_bytes = 0;
    }

    fn evict(&mut self, key: TileKey) {
        if !self.tiles.contains_key(&key) {
            return;
        }
        self.commits.retain(|k| *k != key);
        self.drop_geometry(key);
        let t = self.tiles.remove(&key).expect("checked");
        self.lru.remove(&t.tick);
        self.decisions.push(Decision::Evict(key));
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

    /// 512² tile on an 8-cell grid: 81 vertices.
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

    const TILE: u64 = 514 * 514 * 4 + 81 * 24;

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
        // Shared grids: 8 cells -> 81 vertices <= 255 -> bytes; 16 cells -> 289 -> shorts.
        assert_eq!(grid_bytes(8), 6 * 64);
        assert_eq!(grid_bytes(14), 6 * 196); // 225 <= 255
        assert_eq!(grid_bytes(15), 6 * 225 * 2); // 256 > 255
        assert_eq!(grid_bytes(16), 6 * 256 * 2);
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0), grid_entry(1, 1)])
            .unwrap();
        // Two tiles share one grid buffer.
        assert_eq!(l.gpu_bytes(), 2 * TILE + 6 * 64);
        // An explicit tile pays its own index buffer and no shared grid.
        let explicit = ViewEntry {
            cells: EXPLICIT | 7,
            indices: 30,
            ..grid_entry(0, 9)
        };
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[explicit]).unwrap();
        assert_eq!(l.gpu_bytes(), 514 * 514 * 4 + 81 * 24 + 60);
        // Fixed host bytes (LUT, drawable) ride along.
        l.set_fixed_bytes(1000);
        assert_eq!(l.gpu_bytes(), 514 * 514 * 4 + 81 * 24 + 60 + 1000);
    }

    #[test]
    fn a_partial_prefix_resumes_and_only_hole_free_textures_are_opaque() {
        use rg_core::QueryId;
        let mut l = ledger();
        let a = grid_entry(0, 0);
        let b = grid_entry(1, 1);
        l.begin_view(Q, u64::MAX, &[a, b]).unwrap();
        // Strips of another query never move the frontier.
        l.observe_strip(QueryId(9), 0, 128, false);
        l.observe_strip(Q, 0, 128, false);
        l.observe_strip(Q, 1, 512, true);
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
        l.observe_strip(q2, 1, 512, false);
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
        let cap = 3 * TILE + 6 * 64;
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
        let cap = TILE + 6 * 64;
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
        assert_eq!(l.gpu_bytes(), 102 * 102 * 4 + 81 * 24 + 6 * 64);
    }

    #[test]
    fn shared_grid_is_released_with_its_last_user() {
        let mut l = ledger();
        l.begin_view(Q, u64::MAX, &[grid_entry(0, 0), grid_entry(1, 1)])
            .unwrap();
        l.evict((G, coord(0)));
        assert_eq!(l.gpu_bytes(), TILE + 6 * 64);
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
        assert_eq!(l.gpu_bytes(), 81 * 24 + 6 * 64);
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
        let cap = 2 * TILE + 6 * 64;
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
        // Dropped before the host saw it: tile 1 is resident again, seq 2 is reusable.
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
        assert_eq!(decode(&out).unwrap().seq, 2);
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
}
