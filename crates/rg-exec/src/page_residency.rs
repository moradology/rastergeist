//! Page residency (Manifest v4): what the host's page pool holds.
//!
//! [`PageState`] is the part of the residency ledger a
//! paged view changes, so it is also exactly what an undelivered or failed
//! manifest rolls back: the pool, the slot allocator, the pages with their row
//! frontiers, the LRU order and the page table.
//!
//! # Byte model
//! ```text
//! gpu = fixed (host reported: LUT, world-copy origins, drawable, pan ring)
//!     + pool        layers * (2^a * P)^2 * 4
//!     + page table  width * height * 4
//!     + scene mesh  24 * V + (V <= 65535 ? 2 : 4) * I
//! ```
//! The pool and the page table are fixed from `POOL` to the next `POOL`, so
//! the budget question of a view is a count (do the wanted pages fit the free
//! slots) and nothing can run out of memory between two manifests.
//!
//! # Pages and TIFF tiles
//! I/O stays per TIFF tile; residency, eviction and the page table are per
//! page. A page holds the rows of every tile that overlaps it (one tile when
//! the page size divides the tile size, several for tiles smaller than a page).
//! Its `ready` rows are the contiguous prefix all of those tiles have filled:
//!
//! ```text
//! ready(p) = max r in [0, rows(p)] such that for every tile t overlapping p:
//!            prefix(t) >= clamp(y_p + r - y_t, 0, h_t)
//! ```
//!
//! Tile prefixes only grow while a view streams, so `ready` is monotone for as
//! long as a page keeps its slot. The host computes the same function from the
//! same strips ([`PageState::observe_values`] is `PagePool.upload` in
//! `js/host/gl/page_pool.js`), and what a tile still has to stream is derived
//! back from the pages ([`PageState::tile_rows`]): no per-tile state outlives
//! a view.
use crate::manifest_v4::PageCmd;
use crate::page_pool::{PageKey, PoolFormat, PoolGeometry, Slot, SlotAllocator};
use crate::page_table::{PageBox, PageTable, PageTableGeometry};
use crate::residency::{GroupId, Overflow, TileKey, scene_geometry_bytes};
use rg_core::{Rect, TileCoord};
use rg_plan::SceneMesh;
use std::collections::{BTreeMap, BTreeSet};

/// Default page size: `P = 256`.
const PAGE_LOG2: u8 = 8;
/// `P = 128`: forced by tiles smaller than a default page, or by a low cap.
const SMALL_PAGE_LOG2: u8 = 7;
/// The `mobile-low` tier: finer residency is worth the extra page-table traffic.
const LOW_CAP_BYTES: u64 = 32 << 20;
/// Smallest and largest page a host may force (tests, diagnostics): the
/// page-table entry holds 9 bits of ready rows.
const FORCED_PAGE_LOG2: std::ops::RangeInclusive<u8> = 3..=8;
/// Bytes kept free of the pool for the scene mesh of any view.
const MESH_RESERVE: u64 = 1 << 20;
/// A pool that fills the budget leaves 1/16 of it as slack, so a larger
/// drawable or pan ring does not force a `POOL` re-init.
const POOL_SLACK_SHIFT: u32 = 4;

/// Raster and TIFF tile size of one level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelGeometry {
    pub dims: [u32; 2],
    pub tile: [u32; 2],
}

impl LevelGeometry {
    /// Pages per axis.
    fn pages(&self, page_log2: u8) -> [u32; 2] {
        self.dims.map(|d| d.div_ceil(1 << page_log2))
    }

    /// Rows of page row `py` inside the raster.
    fn page_rows(&self, py: u32, page_log2: u8) -> u16 {
        let top = u64::from(py) << page_log2;
        (u64::from(self.dims[1]).saturating_sub(top)).min(1 << page_log2) as u16
    }

    fn tile_coords(self, key: PageKey, page_log2: u8) -> impl Iterator<Item = TileCoord> {
        let [tw, th] = self.tile.map(|t| t.max(1));
        let size = 1 << page_log2;
        let (x, y) = (key.px << page_log2, key.py << page_log2);
        let right = x.saturating_add(size).min(self.dims[0]);
        let bottom = y.saturating_add(size).min(self.dims[1]);
        (y / th..=(bottom - 1) / th).flat_map(move |ty| {
            (x / tw..=(right - 1) / tw).map(move |tx| TileCoord {
                ifd: key.ifd,
                tx,
                ty,
            })
        })
    }

    /// Pixel extent of tile `(tx, ty)`, clipped to the raster.
    fn tile_rect(&self, tx: u32, ty: u32) -> Rect {
        let [tw, th] = self.tile.map(|t| t.max(1));
        let (x, y) = (tx.saturating_mul(tw), ty.saturating_mul(th));
        Rect::new(
            x,
            y,
            x.saturating_add(tw).min(self.dims[0]),
            y.saturating_add(th).min(self.dims[1]),
        )
    }
}

/// Inclusive page range `[x0, y0, x1, y1]` a non-empty texel rectangle overlaps.
fn page_box(rect: Rect, page_log2: u8) -> PageBox {
    [
        rect.x0 >> page_log2,
        rect.y0 >> page_log2,
        (rect.x1 - 1) >> page_log2,
        (rect.y1 - 1) >> page_log2,
    ]
}

/// One tile of a paged view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PagedTile {
    /// Manifest tile id: the `id` of the tile's strips.
    pub id: u32,
    pub coord: TileCoord,
    pub rect: Rect,
    /// A tile of the root (coarse fallback) level.
    pub root: bool,
}

/// What a single view asks of the page pool.
#[derive(Clone, Copy)]
pub(crate) struct PagedView<'a> {
    pub group: GroupId,
    /// Visible tiles in priority order within each level.
    pub tiles: &'a [PagedTile],
    /// The scene the view draws; `None` when nothing of the layer is visible.
    pub mesh: Option<&'a SceneMesh>,
    pub filter_reach: Option<&'a [f64]>,
    pub footprint: Option<&'a BTreeMap<rg_plan::WantedPage, f64>>,
}

/// Host limits a paged view is planned under.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PagedLimits {
    pub ephemeral: bool,
    pub band: bool,
    pub mosaic: bool,
    pub deferred_scenes: Option<usize>,
    pub cap: u64,
    pub fixed: u64,
    /// `MAX_TEXTURE_SIZE`.
    pub max_texture: u32,
    /// `MAX_ARRAY_TEXTURE_LAYERS`.
    pub max_layers: u32,
    /// Forced page size (0: chosen from the layer and the cap).
    pub page_size: u32,
    /// Whether every LUT entry has `alpha == 255` (required for opacity-witness fetch skipping).
    pub lut_opaque: bool,
}

impl PagedLimits {
    pub(crate) fn page_log2(&self, layer: &[LevelGeometry]) -> u8 {
        if self.page_size.is_power_of_two() {
            let forced = self.page_size.ilog2() as u8;
            if FORCED_PAGE_LOG2.contains(&forced) {
                return forced;
            }
        }
        let small_tiles = layer
            .iter()
            .any(|l| l.tile.iter().any(|&t| t < 1 << PAGE_LOG2));
        if small_tiles || self.cap <= LOW_CAP_BYTES {
            SMALL_PAGE_LOG2
        } else {
            PAGE_LOG2
        }
    }

    pub fn table_geometry(&self, layer: &[LevelGeometry]) -> PageTableGeometry {
        let log2 = self.page_log2(layer);
        let mut table = PageTableGeometry::for_levels(log2, self.max_texture, layer.len());
        if self.band {
            // A band owns exactly one pyramid. A table covering more pages than
            // its largest IFD or more windows than levels would be wasted VRAM.
            let span = layer
                .iter()
                .flat_map(|l| l.pages(log2))
                .max()
                .unwrap_or(1)
                .max(1);
            table.side_log2 = table
                .side_log2
                .min((u32::BITS - (span - 1).leading_zeros()) as u8);
            let n = layer.len().clamp(1, u16::MAX as usize) as u32;
            let across = (self.max_texture >> table.side_log2).max(1);
            table.cols_log2 = across.min(n).ilog2() as u8;
            table.rows = n.div_ceil(1 << table.cols_log2).min(across) as u16;
        }
        table
    }

    /// The pool and page table a fresh `POOL` would create for `layer`.
    pub(crate) fn geometry(
        &self,
        layer: &[LevelGeometry],
        format: impl Into<PoolFormat> + Copy,
    ) -> (Option<PoolGeometry>, PageTableGeometry) {
        let page_log2 = self.page_log2(layer);
        let table = self.table_geometry(layer);
        let demand: u64 = layer
            .iter()
            .map(|l| {
                let [x, y] = l.pages(page_log2);
                u64::from(x) * u64::from(y)
            })
            .sum();
        // Keep a one-page perimeter for overlapping scenes entering the view.
        // Discovering their filter donors should not discard the witnesses
        // that made the overlapping pages unnecessary in the first place.
        let demand = if self.mosaic {
            demand.saturating_add(
                layer
                    .iter()
                    .map(|level| {
                        let [x, y] = level.pages(page_log2);
                        u64::from(x) + u64::from(y)
                    })
                    .sum::<u64>(),
            )
        } else {
            demand
        };
        // Reserve at least one page plus its two perimeter slots per
        // deferred scene. Unknown pyramids can still require a larger pool.
        let demand = demand.saturating_add(3 * self.deferred_scenes.unwrap_or(0) as u64);
        let free = self
            .cap
            .saturating_sub(self.fixed + table.bytes() + if self.band { 0 } else { MESH_RESERVE });
        let pool = PoolGeometry::choose(
            free - (free >> POOL_SLACK_SHIFT),
            demand,
            page_log2,
            self.max_texture,
            self.max_layers,
            format,
        );
        (pool, table)
    }
}

/// What the page pool holds (host telemetry and `rg-sim`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagePoolStats {
    pub pool: Option<PoolGeometry>,
    pub table: Option<PageTableGeometry>,
    /// Resident pages, mapped or parked.
    pub resident: u32,
    /// Pages addressable through their level's window.
    pub mapped: u32,
    /// Pages whose every row arrived.
    pub complete: u32,
    /// Wanted pages the installed view left unmapped (no slot, or outside the window).
    pub truncated: u32,
    /// Tiles of the installed view still streaming into a mapped page.
    pub streaming: u32,
}

/// One resident page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Page {
    slot: Slot,
    /// Monotone row frontier: the contiguous prefix every overlapping tile filled.
    ready: u16,
    /// Rows of the page inside the raster; `ready == rows` is complete.
    rows: u16,
    /// Addressable through its level's window (false: parked).
    mapped: bool,
    /// A root page of the installed view: never evicted while it is.
    pinned: bool,
    has_nodata: bool,
    tick: u64,
}

impl Page {
    fn complete(&self) -> bool {
        self.ready == self.rows
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PageCoverage {
    Exposed,
    Pending,
    Opaque,
}

/// All upper windows that must cover a lower page, including the filter footprint.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PageWitness {
    group: GroupId,
    levels: Vec<(u16, PageBox)>,
}

impl PageWitness {
    fn covers(&self, mut admits: impl FnMut(PageKey) -> bool) -> bool {
        self.levels.iter().all(|&(ifd, [x0, y0, x1, y1])| {
            (y0..=y1).all(|py| {
                (x0..=x1).all(|px| {
                    admits(PageKey {
                        group: self.group,
                        ifd,
                        px,
                        py,
                    })
                })
            })
        })
    }
}

/// The page-pool half of the ledger: everything a paged view changes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PageState {
    pool: Option<PoolGeometry>,
    slots: SlotAllocator,
    pages: BTreeMap<PageKey, Page>,
    /// Page keys by last-touch tick (oldest first).
    lru: BTreeMap<u64, PageKey>,
    clock: u64,
    table: PageTable,
    /// Geometry of every level a view has shown.
    levels: BTreeMap<(GroupId, u16), LevelGeometry>,
    /// Tiles of the installed view by manifest tile id (strip routing).
    view: Vec<Option<(TileKey, Rect)>>,
    /// Row prefix of each tile that streamed a strip into the installed view.
    streaming: BTreeMap<TileKey, u32>,
    /// Pages completed since the last view, for its `COMMIT`s.
    commits: Vec<Slot>,
    /// Vertices and indices of the scene mesh the host holds.
    mesh_bytes: u64,
    /// Wanted pages the installed view left unmapped (no slot, or outside the window).
    truncated: u32,
    hidden_tiles: usize,
    pub evidence_revision: u64,
    pending_witnesses: BTreeMap<PageKey, PageWitness>,
}

// Keep funding order intact, including roots interleaved across groups.
fn candidates_by_group(wanted: &[(PageKey, bool)]) -> BTreeMap<GroupId, Vec<PageKey>> {
    let mut groups = BTreeMap::new();
    for &(key, _) in wanted {
        groups.entry(key.group).or_insert_with(Vec::new).push(key);
    }
    groups
}

impl PageState {
    /// Whether the host holds paged state (a pool) at all.
    pub fn holds_layer(&self) -> bool {
        self.pool.is_some()
    }

    fn holds_complete(&self, key: PageKey) -> bool {
        self.pages.get(&key).is_some_and(Page::complete)
    }

    pub fn has_pages(&self) -> bool {
        !self.pages.is_empty()
    }

    /// Pool, page table and scene mesh bytes.
    pub fn bytes(&self) -> u64 {
        let table = self.table.geometry.map_or(0, |g| g.bytes());
        self.pool.map_or(0, |p| p.bytes()) + table + self.mesh_bytes
    }

    pub fn band_tile(&self, id: u32) -> Option<rg_plan::NativeTileSpec> {
        let ((_, c), rect) = self.view.get(id as usize)?.as_ref()?;
        Some(rg_plan::NativeTileSpec {
            tile_id: id,
            primary_ifd: c.ifd,
            tx: c.tx,
            ty: c.ty,
            valid_rect: *rect,
        })
    }

    pub fn band_slot(&self, ifd: u16, x: u32, y: u32) -> Option<(Slot, bool)> {
        let log = self.page_log2();
        self.pages
            .get(&PageKey {
                group: GroupId::default(),
                ifd,
                px: x >> log,
                py: y >> log,
            })
            .map(|p| (p.slot, p.mapped))
    }
    /// Resolve a cursor texel only within the mapped, uploaded row prefix.
    pub fn ready_band_texel(&self, ifd: u16, x: u32, y: u32) -> Option<(Slot, usize)> {
        let group = GroupId::ZERO;
        let [width, height] = self.levels.get(&(group, ifd))?.dims;
        if x >= width || y >= height {
            return None;
        }
        let size = 1 << self.page_log2();
        let page = self.pages.get(&PageKey {
            group,
            ifd,
            px: x / size,
            py: y / size,
        })?;
        (page.mapped && y % size < u32::from(page.ready))
            .then_some((page.slot, ((y % size) * size + x % size) as usize))
    }

    pub fn page_log2(&self) -> u8 {
        self.pool.map_or(PAGE_LOG2, |p| p.page_log2)
    }

    /// Every page and window goes; the pool keeps its geometry.
    fn drop_all_pages(&mut self) {
        if let Some(pool) = self.pool {
            self.slots.reset(pool.slots());
        }
        self.pages.clear();
        self.lru.clear();
        self.table.reset(self.table.geometry);
        self.view.clear();
        self.streaming.clear();
        self.commits.clear();
        self.pending_witnesses.clear();
        self.truncated = 0;
    }

    /// `DROP_PAGES`: the pixels changed (expression, stretch, format).
    pub fn drop_pages(&mut self) {
        self.drop_all_pages();
    }

    /// Queueing `CLEAR_LAYER` invalidates page evidence immediately. Keep
    /// charging the installed mesh until begin_views replaces it on delivery.
    pub fn clear_layer(&mut self) {
        self.drop_all_pages();
        self.levels.clear();
    }

    /// Build a fresh `PageState` representing `self` after `clear_layer()`,
    /// without cloning resident pages, LRU maps, or level geometry.
    pub(crate) fn cleared_layer(&self) -> Self {
        let mut slots = SlotAllocator::default();
        if let Some(pool) = self.pool {
            slots.reset(pool.slots());
        }
        let mut table = PageTable::default();
        table.reset(self.table.geometry);
        Self {
            pool: self.pool,
            slots,
            pages: BTreeMap::new(),
            lru: BTreeMap::new(),
            clock: self.clock,
            table,
            levels: BTreeMap::new(),
            view: Vec::new(),
            streaming: BTreeMap::new(),
            commits: Vec::new(),
            mesh_bytes: self.mesh_bytes,
            truncated: 0,
            hidden_tiles: self.hidden_tiles,
            evidence_revision: self.evidence_revision,
            pending_witnesses: BTreeMap::new(),
        }
    }

    /// The host holds no pool any more (it dropped everything, or the layer
    /// left the paged path): the next paged view starts with `POOL`.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub(super) fn resident_groups(&self) -> impl Iterator<Item = GroupId> + '_ {
        self.pages.keys().map(|key| key.group)
    }

    /// Evict every page of `groups`; the slots released, for `EVICT` commands.
    pub fn invalidate(&mut self, groups: &BTreeSet<GroupId>) -> Vec<Slot> {
        let keys: Vec<_> = self
            .pages
            .keys()
            .filter(|k| groups.contains(&k.group))
            .copied()
            .collect();
        let slots = keys.iter().map(|&k| self.evict(k)).collect();
        for entry in &mut self.view {
            if entry.is_some_and(|(key, _)| groups.contains(&key.0)) {
                *entry = None;
            }
        }
        self.streaming.retain(|k, _| !groups.contains(&k.0));
        slots
    }

    fn evict(&mut self, key: PageKey) -> Slot {
        let page = self.pages.remove(&key).expect("evicting a resident page");
        self.lru.remove(&page.tick);
        self.slots.release(page.slot);
        self.commits.retain(|s| *s != page.slot);
        page.slot
    }

    fn touch(&mut self, key: PageKey) {
        self.clock += 1;
        let page = self.pages.get_mut(&key).expect("touching a resident page");
        self.lru.remove(&page.tick);
        page.tick = self.clock;
        self.lru.insert(page.tick, key);
    }

    fn ready(&self, group: GroupId, ifd: u16, px: u32, py: u32) -> u32 {
        let key = PageKey { group, ifd, px, py };
        self.pages.get(&key).map_or(0, |p| u32::from(p.ready))
    }

    /// Rows of a tile the pool holds, derived from its pages: the contiguous
    /// prefix `[0, rows)` covered by the ready rows of every page the tile
    /// overlaps. Conservative for a tile that shares pages with others.
    pub fn tile_rows(&self, group: GroupId, ifd: u16, rect: Rect) -> u32 {
        if rect.is_empty() {
            return 0;
        }
        let log2 = self.page_log2();
        let [x0, y0, x1, y1] = page_box(rect, log2);
        let mut rows = 0;
        for py in y0..=y1 {
            let top = py << log2;
            let band_end = ((u64::from(py) + 1) << log2).min(u64::from(rect.y1)) as u32;
            let have = (x0..=x1)
                .map(|px| top + self.ready(group, ifd, px, py))
                .min()
                .expect("a tile overlaps a page")
                .min(band_end);
            if have <= rect.y0 + rows {
                break;
            }
            rows = have - rect.y0;
            if have < band_end {
                break;
            }
        }
        rows
    }

    /// The row prefix of a tile while the installed view streams: what its
    /// strips reached, or what the pages already held of it.
    fn prefix(&self, key: TileKey, rect: Rect) -> u32 {
        match self.streaming.get(&key) {
            Some(&rows) => rows,
            None => self.tile_rows(key.0, key.1.ifd, rect),
        }
    }

    /// `ready(p)` as the module documentation defines it, from the current
    /// tile prefixes.
    fn page_ready(&self, key: PageKey, level: LevelGeometry) -> u16 {
        let log2 = self.page_log2();
        let rows = u32::from(level.page_rows(key.py, log2));
        let top = key.py << log2;
        let left = key.px << log2;
        let right = (u64::from(left) + (1 << log2)).min(u64::from(level.dims[0])) as u32;
        let [tw, th] = level.tile.map(|t| t.max(1));
        let (tx0, tx1) = (left / tw, (right - 1) / tw);
        let mut ready = 0;
        let mut ty = top / th;
        while ready < rows {
            let band_end = level.tile_rect(tx0, ty).y1.min(top + rows);
            let have = (tx0..=tx1)
                .map(|tx| {
                    let rect = level.tile_rect(tx, ty);
                    let coord = TileCoord {
                        ifd: key.ifd,
                        tx,
                        ty,
                    };
                    rect.y0 + self.prefix((key.group, coord), rect)
                })
                .min()
                .expect("a page overlaps a tile")
                .min(band_end);
            if have <= top + ready {
                break;
            }
            ready = have - top;
            if have < band_end {
                break;
            }
            ty += 1;
        }
        ready as u16
    }

    /// A strip of rows `[y0, y1)` of manifest tile `id` reached the host:
    /// advance the row frontier of every mapped page it lands on, exactly as
    /// the host does. A strip beyond the tile's prefix is ignored (the host
    /// rejects it as out of sequence).
    #[cfg(test)]
    pub fn observe_strip(&mut self, id: u32, y0: u32, y1: u32) {
        self.observe_values(id, y0, y1, None)
    }

    pub fn observe_values(&mut self, id: u32, y0: u32, y1: u32, invalid: Option<Rect>) {
        let Some(&Some((key, rect))) = self.view.get(id as usize) else {
            return;
        };
        let Some(&level) = self.levels.get(&(key.0, key.1.ifd)) else {
            return;
        };
        let prefix = self.prefix(key, rect);
        let y1 = y1.min(rect.height());
        if y0 > prefix || y1 <= prefix {
            return;
        }
        self.streaming.insert(key, y1);
        let [x0, top, x1, bottom] = page_box(rect, self.page_log2());
        for py in top..=bottom {
            for px in x0..=x1 {
                let page_key = PageKey {
                    group: key.0,
                    ifd: key.1.ifd,
                    px,
                    py,
                };
                let Some(page) = self.pages.get(&page_key).copied() else {
                    continue;
                };
                if !page.mapped || page.complete() {
                    continue;
                }
                let ready = self.page_ready(page_key, level).max(page.ready);
                let page = self.pages.get_mut(&page_key).expect("looked up above");
                let was_invalid = page.has_nodata;
                if let Some(r) = invalid {
                    let size = 1u64 << self.pool.expect("mapped pool").page_log2;
                    let (x, y) = (u64::from(px) * size, u64::from(py) * size);
                    page.has_nodata |= u64::from(rect.x0) + u64::from(r.x0) < x + size
                        && u64::from(rect.x0) + u64::from(r.x1) > x
                        && u64::from(rect.y0) + u64::from(r.y0) < y + size
                        && u64::from(rect.y0) + u64::from(r.y1) > y;
                }
                page.ready = ready;
                if was_invalid != page.has_nodata || page.complete() {
                    self.evidence_revision += 1;
                }
                if page.complete() {
                    self.commits.push(page.slot);
                }
            }
        }
    }

    /// Tiles of `group` whose every page is resident and complete.
    pub fn complete_tiles(&self, group: GroupId) -> Vec<TileCoord> {
        let log2 = self.page_log2();
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for (key, page) in &self.pages {
            if key.group != group || !page.complete() {
                continue;
            }
            let Some(level) = self.levels.get(&(group, key.ifd)) else {
                continue;
            };
            let [tw, th] = level.tile.map(|t| t.max(1));
            let (left, top) = (key.px << log2, key.py << log2);
            let right = (u64::from(left) + (1 << log2)).min(u64::from(level.dims[0])) as u32;
            let bottom = top + u32::from(page.rows);
            for ty in top / th..=(bottom - 1) / th {
                for tx in left / tw..=(right - 1) / tw {
                    let coord = TileCoord {
                        ifd: key.ifd,
                        tx,
                        ty,
                    };
                    if !seen.insert(coord) {
                        continue;
                    }
                    let rect = level.tile_rect(tx, ty);
                    if self.tile_rows(group, key.ifd, rect) == rect.height() {
                        out.push(coord);
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Partial prefixes the installed view resumes, as `(tile id, rows)`.
    pub fn resumed(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.view_tiles().filter_map(|(id, key, rect)| {
            let rows = self.tile_rows(key.0, key.1.ifd, rect);
            (rows > 0 && rows < rect.height()).then_some((id, rows))
        })
    }

    /// Complete, addressable tiles. Parked pages cannot be read through a view's window.
    pub fn readable_tiles(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.view_tiles().filter_map(|(id, (group, coord), rect)| {
            let [x0, y0, x1, y1] = page_box(rect, self.page_log2());
            let mapped = (y0..=y1).all(|py| {
                (x0..=x1).all(|px| {
                    self.pages
                        .get(&PageKey {
                            group,
                            ifd: coord.ifd,
                            px,
                            py,
                        })
                        .is_some_and(|p| p.mapped && p.complete())
                })
            });
            mapped.then_some((id, rect.height()))
        })
    }

    #[cfg(test)]
    /// Manifest tile ids of the installed view the pool holds completely.
    pub fn complete_visible(&self) -> impl Iterator<Item = u32> + '_ {
        self.view_tiles().filter_map(|(id, key, rect)| {
            (self.tile_rows(key.0, key.1.ifd, rect) == rect.height()).then_some(id)
        })
    }

    /// Tiles of the installed view that need no display strip: none of their
    /// pages is both mapped and incomplete. Besides complete tiles these are
    /// the tiles whose pages the view left unmapped, whose strips the host
    /// would only skip.
    pub fn settled_tiles(&self) -> impl Iterator<Item = TileCoord> + '_ {
        self.settled_ids()
            .map(|id| self.view[id as usize].unwrap().0.1)
    }

    pub fn settled_ids(&self) -> impl Iterator<Item = u32> + '_ {
        let log2 = self.page_log2();
        self.view_tiles().filter_map(move |(id, key, rect)| {
            let [x0, y0, x1, y1] = page_box(rect, log2);
            let streams = (y0..=y1).any(|py| {
                (x0..=x1).any(|px| {
                    let page = PageKey {
                        group: key.0,
                        ifd: key.1.ifd,
                        px,
                        py,
                    };
                    self.pages
                        .get(&page)
                        .is_some_and(|p| p.mapped && !p.complete())
                })
            });
            (!streams).then_some(id)
        })
    }

    fn view_tiles(&self) -> impl Iterator<Item = (u32, TileKey, Rect)> + '_ {
        self.view
            .iter()
            .enumerate()
            .filter_map(|(id, t)| t.map(|(key, rect)| (id as u32, key, rect)))
    }

    /// The planning budget of a layer: bytes of pages its pool can hold, or
    /// `None` when the pool holds every page of every level (no view of the
    /// layer can be too large, so the pool does not bound the planner; a pool
    /// capped by a small layer's demand says nothing about the budget).
    pub fn capacity(
        &self,
        limits: PagedLimits,
        layer: &[LevelGeometry],
        format: impl Into<PoolFormat> + Copy,
    ) -> Option<u64> {
        let pool = match self.pool {
            // Size the request to the capacity available to a large view.
            // Fitting to the old pool after a cap increase would prevent the
            // request from ever becoming large enough to trigger regrowth.
            Some(pool) if self.keeps(pool, limits, layer, format, usize::MAX, 0) => Some(pool),
            _ => limits.geometry(layer, format).0,
        };
        let Some(pool) = pool else {
            return Some(0);
        };
        let demand: u64 = layer
            .iter()
            .map(|l| {
                let [x, y] = l.pages(pool.page_log2);
                u64::from(x) * u64::from(y)
            })
            .sum();
        (u64::from(pool.slots()) < demand)
            .then(|| u64::from(pool.slots()) * pool.format.slot_bytes(pool.page_log2))
    }

    /// Fit orthographic views at a coherent resolution before allocating any
    /// slots. Pitched views need local levels: their root and foreground
    /// priorities are applied together after window placement.
    pub fn fit_camera_pages(
        &self,
        mesh: &SceneMesh,
        camera: rg_plan::PageCamera,
        group: GroupId,
        page_log2: u8,
        window_side: u32,
        budget: u64,
    ) -> Result<BTreeMap<rg_plan::WantedPage, f64>, Overflow> {
        let desired = rg_plan::wanted_pages(mesh, camera, 1 << page_log2, window_side, 0);
        self.fit_desired_pages(mesh, camera, group, page_log2, window_side, budget, desired)
    }

    /// Band pools also use the unconstrained footprint to size their arrays.
    pub(crate) fn fit_desired_pages(
        &self,
        mesh: &SceneMesh,
        camera: rg_plan::PageCamera,
        group: GroupId,
        page_log2: u8,
        window_side: u32,
        budget: u64,
        desired: BTreeMap<rg_plan::WantedPage, f64>,
    ) -> Result<BTreeMap<rg_plan::WantedPage, f64>, Overflow> {
        let bytes = PoolGeometry::page_bytes(page_log2);
        let limit = budget / bytes;
        if camera.is_pitched() || desired.len() as u64 <= limit {
            return Ok(desired);
        }
        let mut needed = desired.len() as u64;
        for finest in 1..mesh.levels.len() {
            let mut fitted =
                rg_plan::wanted_pages(mesh, camera, 1 << page_log2, window_side, finest);
            needed = fitted.len() as u64;
            if needed > limit {
                continue;
            }
            // Keep already-resident finer detail in spare slots. Page
            // evidence also accounts for partly resident TIFF tiles.
            for (&address, &w) in &desired {
                if fitted.len() as u64 >= limit {
                    break;
                }
                let (index, py, px) = address;
                let key = PageKey {
                    group,
                    ifd: mesh.levels[index].ifd,
                    px,
                    py,
                };
                if index < finest && self.holds_complete(key) {
                    fitted.insert(address, w);
                }
            }
            return Ok(fitted);
        }
        Err(Overflow {
            needed: needed * bytes,
            cap: budget,
        })
    }

    /// Lower-scene pages covered at every wanted upper level, including the filter footprint.
    fn hidden_pages(
        &self,
        views: &[PagedView],
        wanted: &[(PageKey, bool)],
        slots: usize,
        page_log2: u8,
        lut_opaque: bool,
        mut pending: Option<&mut BTreeMap<PageKey, PageWitness>>,
    ) -> BTreeSet<PageKey> {
        let has_evidence =
            pending.is_some() || self.pages.values().any(|p| p.complete() && !p.has_nodata);
        if views.len() < 2
            || !crate::occlusion::decide_occlusion(crate::occlusion::OcclusionContext {
                first_valid: true,
                dynamic_coverage: true,
                lut_opaque,
                nearest_sampling: true,
                geometry_confirmed: true,
                analytics_needs_tile: false,
                evidence: has_evidence.then_some(crate::occlusion::OpacityEvidence::RenderedPixels),
            })
            .should_prune()
        {
            return BTreeSet::new();
        }
        let funded: BTreeSet<_> = wanted.iter().take(slots).map(|(key, _)| *key).collect();
        let candidates = candidates_by_group(wanted);
        let mut hidden = BTreeSet::new();
        for (i, lower) in views.iter().enumerate().skip(1) {
            // A group shares its physical pages across every occurrence in the stack.
            // Only witnesses above its frontmost occurrence can release those pages.
            if views[..i].iter().any(|v| v.group == lower.group) {
                continue;
            }
            let Some(mesh) = lower.mesh else {
                continue;
            };
            if !crate::occlusion::decide_occlusion(crate::occlusion::OcclusionContext {
                first_valid: true,
                dynamic_coverage: lower.filter_reach.is_some(),
                lut_opaque,
                nearest_sampling: true,
                geometry_confirmed: true,
                analytics_needs_tile: false,
                evidence: Some(crate::occlusion::OpacityEvidence::RenderedPixels),
            })
            .should_prune()
            {
                continue;
            }
            let Some(keys) = candidates.get(&lower.group) else {
                continue;
            };
            let reach = lower.filter_reach.expect("checked by decide_occlusion");
            for upper in &views[..i] {
                // The triangles must rasterize identically. A hash alone cannot prove this.
                let Some(top) = upper.mesh else { continue };
                let Some(shift) = rg_mosaic::registered_offset(mesh, top) else {
                    continue;
                };
                for &key in keys {
                    let level = mesh
                        .levels
                        .iter()
                        .position(|l| l.ifd == key.ifd)
                        .expect("wanted level");
                    if hidden.contains(&key) {
                        continue;
                    }
                    let levels: Option<Vec<_>> = top
                        .levels
                        .iter()
                        .map(|l| {
                            let bounds = rg_mosaic::witness_box(
                                mesh,
                                level,
                                top,
                                l,
                                shift,
                                [key.px, key.py],
                                1 << page_log2,
                                reach[level],
                            )?;
                            let [x0, y0, x1, y1] = bounds;
                            ((u64::from(x1 - x0) + 1) * (u64::from(y1 - y0) + 1)
                                <= funded.len() as u64)
                                .then_some((l.ifd, bounds))
                        })
                        .collect();
                    let Some(levels) = levels else { continue };
                    let witness = PageWitness {
                        group: upper.group,
                        levels,
                    };
                    if !witness.covers(|p| funded.contains(&p) && !hidden.contains(&p)) {
                        continue;
                    }
                    if witness.covers(|p| {
                        self.pages
                            .get(&p)
                            .is_some_and(|p| p.complete() && !p.has_nodata)
                    }) {
                        hidden.insert(key);
                        if let Some(table) = pending.as_deref_mut() {
                            table.remove(&key);
                        }
                    } else if let Some(table) = pending.as_deref_mut() {
                        table.entry(key).or_insert(witness);
                    }
                }
            }
        }
        hidden
    }

    /// At admission, pages streamed earlier in this query can now certify an
    /// unfetched lower tile. Only mapped, complete upper pages are evidence.
    pub fn coverage(&self, id: u32) -> PageCoverage {
        if self.pending_witnesses.is_empty() {
            return PageCoverage::Exposed;
        }
        let Some(Some(((group, coord), rect))) = self.view.get(id as usize) else {
            return PageCoverage::Exposed;
        };
        let [x0, y0, x1, y1] = page_box(*rect, self.page_log2());
        let mut complete = true;
        for py in y0..=y1 {
            for px in x0..=x1 {
                let key = PageKey {
                    group: *group,
                    ifd: coord.ifd,
                    px,
                    py,
                };
                let Some(witness) = self.pending_witnesses.get(&key) else {
                    return PageCoverage::Exposed;
                };
                if !witness.covers(|p| {
                    self.pages.get(&p).is_some_and(|p| {
                        complete &= p.complete();
                        p.mapped && !p.has_nodata
                    })
                }) {
                    return PageCoverage::Exposed;
                }
            }
        }
        if complete {
            PageCoverage::Opaque
        } else {
            PageCoverage::Pending
        }
    }

    /// Resolve already funded page witnesses from confirmed full-tile output.
    /// This only cancels reads after the manifest has been installed. A page
    /// that itself has a pending witness cannot donate evidence.
    pub fn predecode_hidden(&self, confirmed: &BTreeSet<u32>) -> BTreeSet<u32> {
        if confirmed.is_empty() || self.pending_witnesses.is_empty() {
            return BTreeSet::new();
        }
        let donors: BTreeSet<_> = confirmed
            .iter()
            .filter_map(|&id| self.view.get(id as usize)?.as_ref().map(|(key, _)| *key))
            .collect();
        let log = self.page_log2();
        let certain: BTreeSet<_> = self
            .pending_witnesses
            .iter()
            .filter(|(_, witness)| {
                witness.covers(|key| {
                    self.pages.get(&key).is_some_and(|page| {
                        page.mapped
                            && !page.has_nodata
                            && (page.complete()
                                || (!self.pending_witnesses.contains_key(&key)
                                    && self.levels[&(key.group, key.ifd)]
                                        .tile_coords(key, log)
                                        .all(|coord| donors.contains(&(key.group, coord)))))
                    })
                })
            })
            .map(|(k, _)| *k)
            .collect();
        self.view
            .iter()
            .enumerate()
            .filter_map(|(id, tile)| {
                let ((group, coord), rect) = tile.as_ref()?;
                let [x0, y0, x1, y1] = page_box(*rect, log);
                (y0..=y1)
                    .all(|py| {
                        (x0..=x1).all(|px| {
                            certain.contains(&PageKey {
                                group: *group,
                                ifd: coord.ifd,
                                px,
                                py,
                            })
                        })
                    })
                    .then_some(id as u32)
            })
            .collect()
    }

    pub fn hidden_tiles(&self) -> usize {
        self.hidden_tiles
    }

    fn compatible_table(
        &self,
        limits: PagedLimits,
        wanted: PageTableGeometry,
    ) -> Option<PageTableGeometry> {
        let existing = self.table.geometry?;
        let [w, h] = existing.size();
        let ok = w <= limits.max_texture
            && h <= limits.max_texture
            && if limits.band {
                existing.side_log2 >= wanted.side_log2 && existing.windows() >= wanted.windows()
            } else {
                existing == wanted
            };
        ok.then_some(existing)
    }

    /// Current `(pool + page-table bytes, slot count)` if the existing pool matches
    /// the format, page size, table geometry and device limits (ignoring cap / regrow).
    pub(crate) fn compatible_pool_info(
        &self,
        limits: PagedLimits,
        layer: &[LevelGeometry],
        format: impl Into<PoolFormat> + Copy,
    ) -> Option<(u64, u64)> {
        let pool = self.pool?;
        let table = self.compatible_table(limits, limits.table_geometry(layer))?;
        (pool.page_log2 == limits.page_log2(layer)
            && pool.format == format.into()
            && pool.side() <= limits.max_texture
            && u32::from(pool.layers) <= limits.max_layers)
            .then(|| (pool.bytes() + table.bytes(), u64::from(pool.slots())))
    }

    fn keeps(
        &self,
        pool: PoolGeometry,
        limits: PagedLimits,
        layer: &[LevelGeometry],
        format: impl Into<PoolFormat> + Copy,
        wanted: usize,
        roots: usize,
    ) -> bool {
        let (ideal, wanted_table) = limits.geometry(layer, format);
        let Some(table) = self.compatible_table(limits, wanted_table) else {
            return false;
        };
        let fits = limits.fixed + pool.bytes() + table.bytes() + self.mesh_bytes <= limits.cap;
        let needs_roots =
            roots > pool.slots() as usize && ideal.is_some_and(|i| i.slots() as usize >= roots);
        // A full second wave must never lose coverage to hysteresis when a
        // fresh allocation can map more of the viewport than the Wave 1 pool.
        let fits_view = limits.deferred_scenes == Some(0)
            && wanted > pool.slots() as usize
            && ideal.is_some_and(|i| i.slots() > pool.slots());
        let regrow = needs_roots
            || fits_view
            || (wanted > pool.slots() as usize
                && ideal.is_some_and(|i| u64::from(i.slots()) * 2 >= u64::from(pool.slots()) * 3));
        pool.page_log2 == limits.page_log2(layer)
            && pool.format == format.into()
            && pool.side() <= limits.max_texture
            && u32::from(pool.layers) <= limits.max_layers
            && fits
            && !regrow
    }

    /// Plan a view: size the pool, place each level's window, fit the wanted
    /// pages into the slots (evicting the oldest unwanted pages, then leaving
    /// the lowest-priority fine pages unmapped) and map them. Returns the
    /// commands, in wire order, and the tiles to stream besides the view's
    /// own: every tile sharing an incomplete mapped page with them.
    ///
    /// A view whose root pages do not fit, or whose mesh does not fit the cap,
    /// is an [`Overflow`]; the caller restores the state from before.
    pub fn analytics_address(&self, id: u32) -> Option<[u32; 4]> {
        let ((group, coord), rect) = self.view.get(id as usize)?.as_ref()?;
        Some([group.raw(), u32::from(coord.ifd), rect.x0, rect.y0])
    }

    pub fn strip_group(&self, id: u32) -> Option<GroupId> {
        self.view.get(id as usize)?.as_ref().map(|(key, _)| key.0)
    }

    pub fn begin_views(
        &mut self,
        views: &[PagedView],
        limits: PagedLimits,
        layer: &[LevelGeometry],
        format: impl Into<PoolFormat> + Copy,
        priority: Option<&dyn Fn(GroupId, TileCoord) -> i8>,
    ) -> Result<(Vec<PageCmd>, Vec<PagedTile>), Overflow> {
        let page_log2 = limits.page_log2(layer);
        let mut wanted = Vec::new();
        let mut mesh_bytes = 0;
        for view in views {
            if let Some(m) = view.mesh.filter(|_| !limits.band) {
                mesh_bytes += scene_geometry_bytes(m.vertices.len() as u64, m.indices.len() as u64);
            }
            let group = view.group;
            let levels = view.mesh.map_or(&[][..], |m| &m.levels);
            let geometry = |ifd: u16| {
                levels.iter().find(|l| l.ifd == ifd).map(|l| LevelGeometry {
                    dims: l.dims,
                    tile: l.tile,
                })
            };

            // Wanted pages: the root level first, then tiles in view priority.

            if let (Some(footprint), Some(mesh)) = (view.footprint, view.mesh) {
                let root = mesh.levels.len() - 1;
                let page_key = |(level, py, px): rg_plan::WantedPage| PageKey {
                    group,
                    ifd: mesh.levels[level].ifd,
                    px,
                    py,
                };
                let mut ranked: Vec<_> = footprint.iter().collect();
                // Pin the root, then fund the closest ground first at every
                // bearing. Existing complete pages win equal-depth ties.
                ranked.sort_by(|&(&a, wa), &(&b, wb)| {
                    (a.0 != root)
                        .cmp(&(b.0 != root))
                        .then_with(|| wa.total_cmp(wb))
                        .then_with(|| {
                            self.holds_complete(page_key(b))
                                .cmp(&self.holds_complete(page_key(a)))
                        })
                        .then_with(|| b.0.cmp(&a.0))
                        .then_with(|| a.cmp(&b))
                });
                wanted.extend(
                    ranked
                        .into_iter()
                        .map(|(&address, _)| (page_key(address), root > 0 && address.0 == root)),
                );
            } else {
                let mut seen = BTreeSet::new();
                for root in [true, false] {
                    for t in view.tiles.iter().filter(|t| t.root == root) {
                        if t.rect.is_empty() || geometry(t.coord.ifd).is_none() {
                            continue;
                        }
                        let [x0, y0, x1, y1] = page_box(t.rect, page_log2);
                        for py in y0..=y1 {
                            for px in x0..=x1 {
                                let key = PageKey {
                                    group,
                                    ifd: t.coord.ifd,
                                    px,
                                    py,
                                };
                                if seen.insert(key) {
                                    wanted.push((key, root));
                                }
                            }
                        }
                    }
                }
            }
            for l in levels {
                self.levels.insert(
                    (group, l.ifd),
                    LevelGeometry {
                        dims: l.dims,
                        tile: l.tile,
                    },
                );
            }
        }
        // All scenes' fallback levels take precedence over any detail page.
        if views.len() > 1 {
            wanted.sort_by_key(|(_, root)| !root);
            let mut seen = BTreeSet::new();
            wanted.retain(|(key, _)| seen.insert(*key));
        }
        // The pool: created with the first page a view wants, and again
        // whenever the layer, the device limits or the cap no longer admit
        // the one the host holds.
        let mut pool_cmd = None;
        let keeps = match self.pool {
            Some(pool) => {
                let slots = pool.slots() as usize;
                // Recheck witnesses after the final window placement; this first
                // pass merely avoids reallocating a pool that still fits.
                let omitted = if wanted.len() > slots && pool.page_log2 == page_log2 {
                    self.hidden_pages(views, &wanted, slots, page_log2, limits.lut_opaque, None)
                        .len()
                } else {
                    0
                };
                let roots = wanted.iter().filter(|(_, root)| *root).count();
                self.keeps(pool, limits, layer, format, wanted.len() - omitted, roots)
            }
            None => wanted.is_empty(),
        };
        if !keeps {
            let (pool, table) = if limits.ephemeral {
                let table = limits.table_geometry(layer);
                let free = limits
                    .cap
                    .saturating_sub(limits.fixed + table.bytes() + mesh_bytes);
                let pool = PoolGeometry::choose(
                    free,
                    wanted.len().max(1) as u64,
                    page_log2,
                    limits.max_texture,
                    limits.max_layers,
                    format.into(),
                );
                (pool, table)
            } else {
                limits.geometry(layer, format)
            };
            let Some(pool) = pool else {
                return Err(Overflow {
                    needed: limits.fixed
                        + table.bytes()
                        + if limits.band { 0 } else { MESH_RESERVE }
                        + format.into().slot_bytes(page_log2),
                    cap: limits.cap,
                });
            };
            self.pool = Some(pool);
            self.drop_all_pages();
            self.table.reset(Some(table));
            pool_cmd = Some(PageCmd::Pool(pool, table));
        }
        let needed = limits.fixed
            + self.pool.map_or(0, |p| p.bytes())
            + self.table.geometry.map_or(0, |g| g.bytes());
        if needed + mesh_bytes > limits.cap {
            return Err(Overflow {
                needed: needed + mesh_bytes,
                cap: limits.cap,
            });
        }
        // Windows: each level's follows its wanted pages. Pages the window
        // leaves behind are parked; wanted pages it cannot hold are not wanted
        // at this level (the shader falls back coarser there).
        let mut boxes: BTreeMap<(GroupId, u16), PageBox> = BTreeMap::new();
        for (key, _) in &wanted {
            let b = boxes
                .entry((key.group, key.ifd))
                .or_insert([key.px, key.py, key.px, key.py]);
            *b = [
                b[0].min(key.px),
                b[1].min(key.py),
                b[2].max(key.px),
                b[3].max(key.py),
            ];
        }
        let mut unmaps: Vec<(PageKey, u16)> = Vec::new();
        let (mut win_frees, mut wins) = (Vec::new(), Vec::new());
        for (&(group, ifd), &wanted_box) in &boxes {
            let pages = self.levels[&(group, ifd)].pages(page_log2);
            let placed = match self.table.place(group, ifd, wanted_box, pages) {
                Some(placed) => placed,
                None => {
                    // Every window is taken: release one of a level this view
                    // does not show. Its pages stay resident, parked.
                    let Some(((g, i), win)) = self
                        .table
                        .levels()
                        .find(|(key, _)| !boxes.contains_key(key))
                    else {
                        continue;
                    };
                    self.table.free(g, i);
                    for (key, page) in &mut self.pages {
                        if (key.group, key.ifd) == (g, i) {
                            page.mapped = false;
                        }
                    }
                    win_frees.push(PageCmd::WinFree(win));
                    self.table
                        .place(group, ifd, wanted_box, pages)
                        .expect("a window was just released")
                }
            };
            if !placed.changed {
                continue;
            }
            let side = self.table.side();
            for (key, page) in &mut self.pages {
                if (key.group, key.ifd) == (group, ifd)
                    && page.mapped
                    && !placed.window.contains(side, key.px, key.py)
                {
                    page.mapped = false;
                    unmaps.push((*key, placed.win));
                }
            }
            wins.push(PageCmd::Win {
                win: placed.win,
                group,
                ifd,
                origin: placed.window.origin,
            });
        }
        let before = wanted.len();
        wanted.retain(|(key, _)| self.table.addresses(key.group, key.ifd, key.px, key.py));
        let mut truncated = before - wanted.len();

        // Choose the funded set before LRU eviction. A resident low-priority
        // page cannot steal the slot of a missing foreground page.
        let slots = self.pool.map_or(0, |p| p.slots() as usize);
        let mut pending = BTreeMap::new();
        let hidden = self.hidden_pages(
            views,
            &wanted,
            slots,
            page_log2,
            limits.lut_opaque,
            Some(&mut pending),
        );
        self.pending_witnesses = pending;
        let hidden_tiles: BTreeSet<_> = hidden
            .iter()
            .flat_map(|&key| {
                self.levels[&(key.group, key.ifd)]
                    .tile_coords(key, page_log2)
                    .map(move |coord| (key.group, coord))
            })
            .collect();
        self.hidden_tiles = hidden_tiles
            .into_iter()
            .filter(|&(group, coord)| {
                let r = self.levels[&(group, coord.ifd)].tile_rect(coord.tx, coord.ty);
                let [x0, y0, x1, y1] = page_box(r, page_log2);
                (y0..=y1).all(|py| {
                    (x0..=x1).all(|px| {
                        hidden.contains(&PageKey {
                            group,
                            ifd: coord.ifd,
                            px,
                            py,
                        })
                    })
                })
            })
            .count();
        wanted.retain(|(key, _)| !hidden.contains(key));
        let roots = wanted.iter().take_while(|(_, root)| *root).count();
        if limits.ephemeral && (truncated > 0 || wanted.len() > slots) {
            return Err(Overflow {
                needed: needed
                    + mesh_bytes
                    + (truncated + wanted.len().saturating_sub(slots)) as u64
                        * format.into().slot_bytes(page_log2),
                cap: limits.cap,
            });
        }
        if roots > slots {
            return Err(Overflow {
                needed: needed
                    + mesh_bytes
                    + (roots - slots) as u64 * format.into().slot_bytes(page_log2),
                cap: limits.cap,
            });
        }
        truncated += wanted.len().saturating_sub(slots);
        wanted.truncate(slots);
        let keep: BTreeSet<PageKey> = wanted.iter().map(|(key, _)| *key).collect();
        // A partially filled page can share a TIFF tile with a newly wanted
        // page. Park it when it leaves the footprint: otherwise that tile
        // still targets the old page without its other contributing tiles.
        // A later MAP resumes the retained slot and row prefix.
        for (&key, page) in &mut self.pages {
            if page.mapped && !page.complete() && !keep.contains(&key) {
                let (win, _) = self
                    .table
                    .window_of(key.group, key.ifd)
                    .expect("mapped window");
                unmaps.push((key, win));
                page.mapped = false;
            }
        }
        let need = keep
            .iter()
            .filter(|key| !self.pages.contains_key(key))
            .count();
        let mut evicts = Vec::new();
        let shortfall = need.saturating_sub(self.slots.free());
        if shortfall > 0 {
            let mut oldest: Vec<_> = self
                .lru
                .values()
                .copied()
                .filter(|k| !keep.contains(k))
                .collect();
            if let Some(score) = priority {
                oldest.sort_by_cached_key(|&key| {
                    let bucket = self.levels[&(key.group, key.ifd)]
                        .tile_coords(key, page_log2)
                        .map(|coord| score(key.group, coord))
                        .max()
                        .unwrap_or(i8::MIN);
                    (bucket, self.pages[&key].tick, key)
                });
            }
            for key in oldest.into_iter().take(shortfall) {
                unmaps.retain(|(k, _)| *k != key);
                evicts.push(PageCmd::Evict(self.evict(key)));
            }
        }
        debug_assert!(need <= self.slots.free());

        // Map: a parked page returns to its window with the rows it kept; a
        // new page takes a free slot.
        for page in self.pages.values_mut() {
            page.pinned = false;
        }
        let mut maps = Vec::new();
        for &(key, root) in &wanted {
            let (win, _) = self
                .table
                .window_of(key.group, key.ifd)
                .expect("placed above");
            let map = |slot, ready| PageCmd::Map {
                win,
                px: key.px,
                py: key.py,
                slot,
                ready,
            };
            match self.pages.get_mut(&key) {
                Some(page) => {
                    page.pinned = root;
                    if !page.mapped {
                        page.mapped = true;
                        maps.push(map(page.slot, page.ready));
                    }
                }
                None => {
                    let slot = self.slots.alloc(key).expect("the wanted pages fit");
                    let rows = self.levels[&(key.group, key.ifd)].page_rows(key.py, page_log2);
                    self.pages.insert(
                        key,
                        Page {
                            slot,
                            ready: 0,
                            rows,
                            mapped: true,
                            pinned: root,
                            has_nodata: false,
                            tick: 0,
                        },
                    );
                    maps.push(map(slot, 0));
                }
            }
            self.touch(key);
        }

        // The installed view: its own tiles, then every other tile that
        // overlaps one of its incomplete mapped pages. Such a page becomes
        // ready only once all of its tiles have streamed.
        self.view.clear();
        self.streaming.clear();
        let install = |group, view: &mut Vec<Option<(TileKey, Rect)>>, t: &PagedTile| {
            let slot = t.id as usize;
            if view.len() <= slot {
                view.resize(slot + 1, None);
            }
            view[slot] = Some(((group, t.coord), t.rect));
        };
        let mut listed: BTreeSet<TileKey> = BTreeSet::new();
        let mut next_id = 0;
        for view in views {
            for t in view.tiles {
                install(view.group, &mut self.view, t);
                listed.insert((view.group, t.coord));
                next_id = next_id.max(t.id + 1);
            }
        }
        let mut extra = Vec::new();
        for &(key, root) in &wanted {
            if views.len() == 1 && self.pages[&key].complete() {
                continue;
            }
            let level = self.levels[&(key.group, key.ifd)];
            for coord in level.tile_coords(key, page_log2) {
                if !listed.insert((key.group, coord)) {
                    continue;
                }
                let tile = PagedTile {
                    id: next_id,
                    coord,
                    rect: level.tile_rect(coord.tx, coord.ty),
                    root,
                };
                next_id += 1;
                install(key.group, &mut self.view, &tile);
                extra.push(tile);
            }
        }
        self.mesh_bytes = mesh_bytes;
        self.truncated = truncated as u32;

        let mut commands: Vec<PageCmd> = pool_cmd.into_iter().collect();
        commands.extend(evicts);
        commands.extend(unmaps.into_iter().map(|(key, win)| PageCmd::Unmap {
            win,
            px: key.px,
            py: key.py,
        }));
        commands.extend(win_frees);
        commands.extend(wins);
        commands.extend(maps);
        Ok((commands, extra))
    }

    /// Pages completed since the last view; their `COMMIT`s go out with the next one.
    pub fn take_commits(&mut self) -> Vec<Slot> {
        std::mem::take(&mut self.commits)
    }

    /// The window of each level of `mesh`, for its scene record.
    pub fn windows(&self, group: GroupId, mesh: &SceneMesh) -> Vec<Option<u16>> {
        mesh.levels
            .iter()
            .map(|l| self.table.window_of(group, l.ifd).map(|(win, _)| win))
            .collect()
    }

    #[cfg(test)]
    pub fn pool(&self) -> Option<PoolGeometry> {
        self.pool
    }

    #[cfg(test)]
    pub fn truncated(&self) -> u32 {
        self.truncated
    }

    pub fn stats(&self) -> PagePoolStats {
        PagePoolStats {
            pool: self.pool,
            table: self.table.geometry,
            resident: self.pages.len() as u32,
            mapped: self.pages.values().filter(|p| p.mapped).count() as u32,
            complete: self.pages.values().filter(|p| p.complete()).count() as u32,
            truncated: self.truncated,
            streaming: (self.view_tiles().count() - self.settled_tiles().count()) as u32,
        }
    }

    /// The page-table entry of every mapped page, by `(window, px, py)`: what
    /// the host's page-table mirror must hold, entry for entry.
    pub fn projection(&self) -> BTreeMap<(u16, u32, u32), u32> {
        self.pages
            .iter()
            .filter(|(_, page)| page.mapped)
            .map(|(key, page)| {
                let (win, _) = self
                    .table
                    .window_of(key.group, key.ifd)
                    .expect("a mapped page has a window");
                (
                    (win, key.px, key.py),
                    crate::page_table::entry(page.slot, page.ready),
                )
            })
            .collect()
    }

    /// Structural invariants (tests and debug builds): slots are unique and
    /// `free + owned` is the whole pool, the LRU lists exactly the resident
    /// pages, mapped pages lie inside their windows, and no frontier exceeds
    /// its page.
    pub fn check(&self) -> Result<(), String> {
        let slots = self.pool.map_or(0, |p| p.slots() as usize);
        let mut owned = BTreeSet::new();
        for (key, page) in &self.pages {
            if !owned.insert(page.slot) {
                return Err(format!("slot {:?} holds two pages", page.slot));
            }
            if self.slots.owner(page.slot) != Some(*key) {
                return Err(format!("{key:?} does not own {:?}", page.slot));
            }
            if self.lru.get(&page.tick) != Some(key) {
                return Err(format!("{key:?} is missing from the LRU"));
            }
            if page.ready > page.rows || u32::from(page.rows) > 1 << self.page_log2() {
                return Err(format!("{key:?} frontier {} of {}", page.ready, page.rows));
            }
            if page.mapped && !self.table.addresses(key.group, key.ifd, key.px, key.py) {
                return Err(format!("{key:?} is mapped outside its window"));
            }
            if page.pinned && !page.mapped {
                return Err(format!("{key:?} is pinned but parked"));
            }
        }
        if self.lru.len() != self.pages.len() {
            return Err("the LRU lists a page that is not resident".into());
        }
        if owned.len() + self.slots.free() != slots {
            return Err(format!(
                "{} owned + {} free slots of {slots}",
                owned.len(),
                self.slots.free()
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest_v4::PageCmd::{Evict, Map, Pool, Unmap, Win};
    use rg_plan::{MeshVertex, SceneLevel};

    #[test]
    fn indexed_candidates_match_full_scan_in_priority_order() {
        let mut ledger = crate::residency::ResidencyLedger::default();
        let groups = [1, 2, 3, 4]
            .map(|id| ledger.group(&[rg_plan::InputBinding::fixed(rg_core::SourceId(id), 0, 0)]));
        // Repeated group, interleaved roots/detail, and an empty scene.
        let wanted: Vec<_> = [2, 0, 1, 0, 2, 1, 0, 2]
            .into_iter()
            .enumerate()
            .map(|(i, g)| {
                let root = i < 3;
                (
                    PageKey {
                        group: groups[g],
                        ifd: u16::from(root),
                        px: 8 - i as u32,
                        py: 0,
                    },
                    root,
                )
            })
            .collect();
        let indexed = candidates_by_group(&wanted);
        for group in groups {
            let scan: Vec<_> = wanted
                .iter()
                .filter(|(key, _)| key.group == group)
                .map(|&(key, _)| key)
                .collect();
            assert_eq!(indexed.get(&group).map_or(&[][..], Vec::as_slice), scan);
        }
    }

    const G: GroupId = GroupId::ZERO;
    const MIB: u64 = 1 << 20;

    fn level(ifd: u16, dims: [u32; 2], tile: u32) -> SceneLevel {
        SceneLevel {
            ifd,
            dims,
            tile: [tile, tile],
            anchor: [0, 0],
            phase: [0., 0.],
            scale: [1., 1.],
            octave: 0.,
        }
    }

    fn mesh(levels: &[SceneLevel]) -> SceneMesh {
        let vertex = |x: f32, y: f32| MeshVertex {
            off_hi: [x, -y],
            off_lo: [0., 0.],
            px: [x, y],
        };
        SceneMesh::from_parts(
            [0., 0.],
            Rect::new(0, 0, 64, 64),
            levels.to_vec(),
            vec![
                vertex(0., 0.),
                vertex(64., 0.),
                vertex(64., 64.),
                vertex(0., 64.),
            ],
            vec![0, 1, 2, 0, 2, 3],
        )
    }
    /// Bytes of that two-triangle mesh.
    const MESH: u64 = 4 * 24 + 6 * 2;

    fn layer(levels: &[SceneLevel]) -> Vec<LevelGeometry> {
        levels
            .iter()
            .map(|l| LevelGeometry {
                dims: l.dims,
                tile: l.tile,
            })
            .collect()
    }

    /// Tiles `[x0, x1) x [y0, y1)` of `level`, numbered from `first`.
    fn tiles(
        level: &SceneLevel,
        [x0, y0, x1, y1]: [u32; 4],
        root: bool,
        first: u32,
    ) -> Vec<PagedTile> {
        let geometry = LevelGeometry {
            dims: level.dims,
            tile: level.tile,
        };
        let mut out = Vec::new();
        for ty in y0..y1 {
            for tx in x0..x1 {
                out.push(PagedTile {
                    id: first + out.len() as u32,
                    coord: TileCoord {
                        ifd: level.ifd,
                        tx,
                        ty,
                    },
                    rect: geometry.tile_rect(tx, ty),
                    root,
                });
            }
        }
        out
    }

    fn limits(cap: u64, page_size: u32) -> PagedLimits {
        PagedLimits {
            ephemeral: false,
            band: false,
            mosaic: false,
            deferred_scenes: None,
            cap,
            fixed: 0,
            max_texture: 4096,
            max_layers: 2048,
            page_size,
            lut_opaque: true,
        }
    }

    /// The smallest cap whose pool holds exactly `slots` pages of `layer`.
    fn cap_for(slots: u32, layer: &[LevelGeometry], page_size: u32) -> u64 {
        (0..)
            .map(|kib| kib * 1024)
            .find(|&cap| {
                limits(cap, page_size)
                    .geometry(layer, false)
                    .0
                    .is_some_and(|p| p.slots() == slots)
            })
            .unwrap()
    }

    struct Fixture {
        state: PageState,
        mesh: SceneMesh,
        layer: Vec<LevelGeometry>,
        limits: PagedLimits,
    }

    impl Fixture {
        fn new(levels: Vec<SceneLevel>, limits: PagedLimits) -> Self {
            Self {
                state: PageState::default(),
                mesh: mesh(&levels),
                layer: layer(&levels),
                limits,
            }
        }

        fn view(
            &mut self,
            tiles: &[PagedTile],
        ) -> Result<(Vec<PageCmd>, Vec<PagedTile>), Overflow> {
            let before = self.state.clone();
            let view = PagedView {
                filter_reach: None,
                footprint: None,
                group: G,
                tiles,
                mesh: Some(&self.mesh),
            };
            let planned = self
                .state
                .begin_views(&[view], self.limits, &self.layer, false, None);
            match &planned {
                Ok((commands, _)) => {
                    assert!(
                        commands.windows(2).all(|c| c[0].rank() <= c[1].rank()),
                        "commands out of wire order: {commands:?}"
                    );
                    self.state.check().unwrap();
                }
                // The ledger restores the snapshot it took.
                Err(_) => self.state = before,
            }
            planned
        }

        /// Stream every row of every tile of the installed view, in 16-row strips.
        fn stream(&mut self) {
            let view: Vec<_> = self.state.view_tiles().collect();
            for (id, _, rect) in view {
                for y in (0..rect.height()).step_by(16) {
                    self.state.observe_strip(id, y, (y + 16).min(rect.height()));
                }
            }
            self.state.check().unwrap();
        }
    }

    fn maps(commands: &[PageCmd]) -> Vec<(u32, u32, u16, u16)> {
        commands
            .iter()
            .filter_map(|c| match *c {
                Map {
                    px,
                    py,
                    slot,
                    ready,
                    ..
                } => Some((px, py, slot.0, ready)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_first_view_creates_the_pool_places_windows_and_maps_root_pages_first() {
        let levels = vec![level(0, [1024, 1024], 256), level(1, [512, 512], 256)];
        let mut f = Fixture::new(levels.clone(), limits(64 * MIB, 0));
        let mut view = tiles(&levels[1], [0, 0, 2, 2], true, 0);
        view.extend(tiles(&levels[0], [1, 1, 3, 3], false, 4));
        let (commands, extra) = f.view(&view).unwrap();
        assert!(extra.is_empty(), "256 tiles own their 256 pages");
        // The pool holds the layer's 16 + 4 pages: a plain array, far inside the cap.
        let pool = f.state.pool().unwrap();
        assert_eq!((pool.page(), pool.atlas_log2, pool.layers), (256, 0, 20));
        let table = PageTableGeometry::choose(8, 4096);
        assert_eq!(commands[0], Pool(pool, table));
        let origin = [0, 0];
        assert_eq!(
            commands[1..3],
            [
                Win {
                    win: 0,
                    group: G,
                    ifd: 0,
                    origin
                },
                Win {
                    win: 1,
                    group: G,
                    ifd: 1,
                    origin
                }
            ]
        );
        // Root pages take the first slots; fine pages follow in view order.
        assert_eq!(
            maps(&commands),
            [
                (0, 0, 0, 0),
                (1, 0, 1, 0),
                (0, 1, 2, 0),
                (1, 1, 3, 0),
                (1, 1, 4, 0),
                (2, 1, 5, 0),
                (1, 2, 6, 0),
                (2, 2, 7, 0)
            ]
        );
        assert_eq!(commands.len(), 3 + 8);
        assert_eq!(
            f.state.bytes(),
            20 * 256 * 256 * 4 + table.bytes() + MESH,
            "pool + page table + scene mesh"
        );
        assert_eq!((f.state.truncated(), f.state.projection().len()), (0, 8));
        // The same view again changes nothing on the host.
        let (again, _) = f.view(&view).unwrap();
        assert_eq!(again, []);
    }

    #[test]
    fn strips_advance_a_monotone_frontier_and_tiles_resume_from_their_pages() {
        let levels = vec![level(0, [600, 300], 512)];
        let mut f = Fixture::new(levels.clone(), limits(64 * MIB, 0));
        // One 512 x 300 tile over pages (0,0) (1,0) (0,1) (1,1); the bottom row is 44 rows tall.
        let view = tiles(&levels[0], [0, 0, 1, 1], false, 0);
        f.view(&view).unwrap();
        let ready = |f: &Fixture| -> Vec<u32> {
            [(0, 0), (1, 0), (0, 1), (1, 1)]
                .map(|(px, py)| f.state.ready(G, 0, px, py))
                .to_vec()
        };
        let rect = view[0].rect;
        f.state.observe_strip(0, 0, 16);
        assert_eq!(ready(&f), [16, 16, 0, 0]);
        // A strip beyond the prefix is out of sequence; a replayed one changes nothing.
        f.state.observe_strip(0, 32, 48);
        f.state.observe_strip(0, 0, 16);
        assert_eq!(ready(&f), [16, 16, 0, 0]);
        assert_eq!(f.state.tile_rows(G, 0, rect), 16);
        assert_eq!(f.state.resumed().collect::<Vec<_>>(), [(0, 16)]);
        f.state.observe_strip(0, 16, 270);
        assert_eq!(ready(&f), [256, 256, 14, 14]);
        assert_eq!(f.state.take_commits().len(), 2, "the top pages completed");
        assert!(f.state.complete_tiles(G).is_empty());
        // A new view of the same tile keeps the rows: nothing to map, 270 rows to resume from.
        let (commands, _) = f.view(&view).unwrap();
        assert_eq!(commands, []);
        assert_eq!(f.state.resumed().collect::<Vec<_>>(), [(0, 270)]);
        assert_eq!(f.state.settled_tiles().count(), 0);
        f.state.observe_strip(0, 269, 300);
        assert_eq!(ready(&f), [256, 256, 44, 44]);
        assert_eq!(f.state.complete_visible().collect::<Vec<_>>(), [0]);
        assert_eq!(f.state.complete_tiles(G), [view[0].coord]);
        assert_eq!(f.state.settled_tiles().collect::<Vec<_>>(), [view[0].coord]);
        f.state.check().unwrap();
    }

    #[test]
    fn a_page_shared_by_small_tiles_is_ready_only_where_all_of_them_arrived() {
        // 96 x 96 raster of 32-texel tiles on 64-texel pages: page (0,0) holds four tiles.
        let levels = vec![level(0, [96, 96], 32)];
        let mut f = Fixture::new(levels.clone(), limits(64 * MIB, 64));
        let view = tiles(&levels[0], [0, 0, 1, 1], false, 0);
        let (commands, extra) = f.view(&view).unwrap();
        assert_eq!(maps(&commands), [(0, 0, 0, 0)]);
        // The three other tiles of the page stream too, numbered after the view's.
        let coords: Vec<_> = extra
            .iter()
            .map(|t| (t.id, t.coord.tx, t.coord.ty))
            .collect();
        assert_eq!(coords, [(1, 1, 0), (2, 0, 1), (3, 1, 1)]);
        let ready = |f: &Fixture| f.state.ready(G, 0, 0, 0);
        f.state.observe_strip(0, 0, 32);
        assert_eq!(ready(&f), 0, "the right half of the rows has not arrived");
        f.state.observe_strip(1, 0, 16);
        assert_eq!(ready(&f), 16);
        // The lower tiles arrive before the upper right one finishes.
        f.state.observe_strip(2, 0, 32);
        f.state.observe_strip(3, 0, 8);
        assert_eq!(ready(&f), 16);
        f.state.observe_strip(1, 16, 32);
        assert_eq!(ready(&f), 40, "rows 32..40 were waiting for the row above");
        // What a tile resumes from is what its pages prove of it: the lower left
        // tile arrived whole, but the page vouches for its first 8 rows only.
        assert_eq!(f.state.resumed().collect::<Vec<_>>(), [(2, 8), (3, 8)]);
        assert_eq!(f.state.complete_visible().collect::<Vec<_>>(), [0, 1]);
        f.state.observe_strip(3, 8, 32);
        assert_eq!(ready(&f), 64);
        assert_eq!(f.state.complete_tiles(G).len(), 4);
        assert_eq!(f.state.take_commits(), [Slot(0)]);
        // The next view of the neighbouring page streams only that page's other tiles.
        let view = tiles(&levels[0], [2, 0, 3, 1], false, 0);
        let (commands, extra) = f.view(&view).unwrap();
        assert_eq!(maps(&commands), [(1, 0, 1, 0)]);
        let coords: Vec<_> = extra.iter().map(|t| (t.coord.tx, t.coord.ty)).collect();
        assert_eq!(coords, [(2, 1)]);
    }

    #[test]
    fn a_moving_window_parks_pages_and_maps_them_back_warm() {
        let levels = vec![level(0, [25600, 25600], 256)];
        let mut f = Fixture::new(levels.clone(), limits(64 * MIB, 0));
        let home = tiles(&levels[0], [10, 10, 12, 12], false, 0);
        let (commands, _) = f.view(&home).unwrap();
        assert!(matches!(commands[1], Win { origin: [0, 0], .. }));
        f.stream();
        let slots: Vec<_> = maps(&commands).iter().map(|m| m.2).collect();
        // A far view moves the window: the four pages leave it but stay resident.
        let away = tiles(&levels[0], [60, 60, 61, 61], false, 0);
        let (commands, _) = f.view(&away).unwrap();
        let unmapped = commands
            .iter()
            .filter(|c| matches!(c, Unmap { win: 0, .. }))
            .count();
        assert_eq!(unmapped, 4);
        assert!(matches!(
            commands[4],
            Win {
                origin: [45, 45],
                ..
            }
        ));
        assert_eq!(f.state.projection().len(), 1);
        assert_eq!(
            f.state.complete_tiles(G).len(),
            4,
            "parked pages still hold their tiles"
        );
        // Back home: the window returns and the parked pages map into their old slots, complete.
        let (commands, _) = f.view(&home).unwrap();
        assert_eq!(
            maps(&commands),
            [
                (10, 10, slots[0], 256),
                (11, 10, slots[1], 256),
                (10, 11, slots[2], 256),
                (11, 11, slots[3], 256)
            ]
        );
        assert_eq!(f.state.settled_tiles().count(), 4, "nothing to stream");
    }

    #[test]
    fn pitched_pressure_funds_the_root_and_evicts_a_warm_far_page_for_the_foreground() {
        let levels = vec![level(0, [512; 2], 256), level(1, [256; 2], 256)];
        let mut f = Fixture::new(
            levels.clone(),
            limits(cap_for(2, &layer(&levels), 256), 256),
        );
        let mut cold = tiles(&levels[1], [0, 0, 1, 1], true, 0);
        cold.extend(tiles(&levels[0], [0, 0, 1, 1], false, 1));
        f.view(&cold).unwrap();
        f.stream();

        // Reverse the camera bearing. The location that was far is now
        // closest; both requests must evict the previously complete page.
        for near_y in [1, 0] {
            let footprint = BTreeMap::from([
                ((1, 0, 0), 10.),
                ((0, near_y, 0), 1.),
                ((0, 1 - near_y, 0), 5.),
            ]);
            let view = PagedView {
                group: G,
                tiles: &[],
                mesh: Some(&f.mesh),
                filter_reach: None,
                footprint: Some(&footprint),
            };
            let (commands, _) = f
                .state
                .begin_views(&[view], f.limits, &f.layer, false, None)
                .unwrap();
            assert_eq!(commands.iter().filter(|c| matches!(c, Evict(_))).count(), 1);
            assert_eq!(
                maps(&commands)
                    .iter()
                    .map(|m| (m.0, m.1))
                    .collect::<Vec<_>>(),
                [(0, near_y)]
            );
            assert_eq!(f.state.truncated(), 1);
            f.stream();
        }
    }

    #[test]
    fn top_down_budget_preserves_complete_detail_beside_a_coherent_overview() {
        let fine = level(0, [64; 2], 16);
        let levels = vec![
            fine,
            SceneLevel {
                scale: [0.5; 2],
                octave: 1.,
                ..level(1, [32; 2], 16)
            },
            SceneLevel {
                scale: [0.25; 2],
                octave: 2.,
                ..level(2, [16; 2], 16)
            },
        ];
        let mut f = Fixture::new(levels, limits(64 * MIB, 16));
        let camera = rg_plan::Camera3857 {
            bounds: [0., -64., 64., 0.],
            width: 64,
            height: 64,
        }
        .into();
        let fit = |f: &Fixture, budget: u64| {
            f.state
                .fit_camera_pages(&f.mesh, camera, G, 4, 64, budget * 1024)
        };
        let cold = fit(&f, 6).unwrap();
        assert_eq!(
            cold.keys().copied().collect::<Vec<_>>(),
            [(1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1), (2, 0, 0)]
        );
        f.view(&tiles(&fine, [0, 2, 1, 3], false, 0)).unwrap();
        f.stream();
        let warm = fit(&f, 6).unwrap();
        assert!(warm.contains_key(&(0, 2, 0)));
        assert_eq!(warm.len(), 6);
        let root = fit(&f, 1).unwrap();
        assert_eq!(root.keys().copied().collect::<Vec<_>>(), [(2, 0, 0)]);
        assert!(fit(&f, 0).is_err());
    }

    #[test]
    fn a_full_pool_evicts_the_oldest_unwanted_pages_then_leaves_fine_pages_unmapped() {
        let levels = vec![level(0, [4096, 4096], 256), level(1, [512, 512], 256)];
        let cap = cap_for(6, &layer(&levels), 256);
        let mut f = Fixture::new(levels.clone(), limits(cap, 256));
        let root = tiles(&levels[1], [0, 0, 2, 1], true, 0);
        let fine = |x: u32, n: u32| tiles(&levels[0], [x, 0, x + n, 1], false, 2);
        let with = |fine: Vec<PagedTile>| [root.clone(), fine].concat();
        f.view(&with(fine(0, 3))).unwrap();
        assert_eq!(f.state.pool().unwrap().slots(), 6);
        f.stream();
        assert!(f.state.bytes() <= cap);
        // Three more fine pages: one free slot, so the two oldest fine pages go.
        let (commands, _) = f.view(&with(fine(4, 3))).unwrap();
        let evicted: Vec<_> = commands
            .iter()
            .filter_map(|c| match c {
                Evict(slot) => Some(slot.0),
                _ => None,
            })
            .collect();
        assert_eq!(evicted, [2, 3], "oldest first; the root pages are wanted");
        assert_eq!(f.state.truncated(), 0);
        // Six fine pages cannot fit beside the root: the last two stay unmapped.
        let (commands, _) = f.view(&with(fine(8, 6))).unwrap();
        assert_eq!(f.state.truncated(), 2);
        let mapped: Vec<_> = maps(&commands).iter().map(|m| m.0).collect();
        assert_eq!(mapped, [8, 9, 10, 11]);
        // Their tiles have nothing to stream into.
        let settled: Vec<_> = f.state.settled_tiles().map(|t| (t.ifd, t.tx)).collect();
        assert_eq!(settled, [(1, 0), (1, 1), (0, 12), (0, 13)]);
        // A root level that does not fit fails the view and changes nothing.
        let before = f.state.clone();
        let wide = tiles(&level(1, [4096, 4096], 256), [0, 0, 7, 1], true, 0);
        let levels = vec![level(0, [4096, 4096], 256), level(1, [4096, 4096], 256)];
        f.mesh = mesh(&levels);
        assert!(f.view(&wide).is_err());
        assert_eq!(f.state, before);
    }

    #[test]
    fn full_second_wave_regrows_even_below_the_usual_threshold() {
        let levels = vec![level(0, [1024, 512], 128)];
        let mut f = Fixture::new(levels.clone(), limits(64 * MIB, 128));
        f.limits.cap = cap_for(24, &f.layer, 128);
        f.view(&tiles(&levels[0], [0, 0, 6, 4], false, 0)).unwrap();
        assert_eq!(f.state.pool().unwrap().slots(), 24);
        f.limits.cap = cap_for(32, &f.layer, 128);
        f.limits.deferred_scenes = Some(0);
        let (commands, _) = f.view(&tiles(&levels[0], [0, 0, 8, 4], false, 0)).unwrap();
        assert!(matches!(commands[0], Pool(..)));
        assert_eq!(f.state.pool().unwrap().slots(), 32);
        assert_eq!(f.state.truncated(), 0);
    }

    #[test]
    fn the_pool_follows_the_cap_the_format_and_the_device_limits() {
        let levels = vec![level(0, [8192, 8192], 256)];
        let view = tiles(&levels[0], [0, 0, 2, 2], false, 0);
        let mut f = Fixture::new(levels.clone(), limits(64 * MIB, 256));
        f.view(&view).unwrap();
        let first = f.state.pool().unwrap();
        assert!(f.state.bytes() <= 64 * MIB && first.bytes() > 48 * MIB);
        // A lower cap that cannot hold the pool rebuilds it: every page maps again.
        f.limits.cap = 16 * MIB;
        let (commands, _) = f.view(&view).unwrap();
        assert!(matches!(commands[0], Pool(..)));
        assert_eq!(maps(&commands).len(), 4);
        assert!(f.state.bytes() <= 16 * MIB);
        // More fixed bytes inside the pool's slack keep it.
        f.limits.fixed = 256 * 1024;
        assert_eq!(f.view(&view).unwrap().0, []);
        // A device with four layers packs the same pages into atlases.
        f.limits.max_layers = 4;
        let (commands, _) = f.view(&view).unwrap();
        let Pool(pool, _) = commands[0] else {
            panic!("expected POOL, got {commands:?}")
        };
        assert!(pool.atlas_log2 > 0 && pool.layers <= 4);
        // A raised cap regrows the pool only for a view the pool cannot hold.
        f.limits.cap = 64 * MIB;
        assert_eq!(f.view(&view).unwrap().0, []);
        let slots = f.state.pool().unwrap().slots();
        assert!(
            f.state.capacity(f.limits, &f.layer, false).unwrap()
                > u64::from(slots) * PoolGeometry::page_bytes(8)
        );
        let big = tiles(&levels[0], [0, 0, 32, slots / 32 + 1], false, 0);
        let (commands, _) = f.view(&big).unwrap();
        assert!(matches!(commands[0], Pool(..)));
        assert!(f.state.pool().unwrap().slots() >= big.len() as u32);
        // A low cap, or tiles smaller than a page, choose 128-texel pages.
        assert_eq!(limits(32 * MIB, 0).page_log2(&layer(&levels)), 7);
        assert_eq!(
            limits(64 * MIB, 0).page_log2(&layer(&[level(0, [64, 64], 32)])),
            7
        );
        assert_eq!(limits(64 * MIB, 16).page_log2(&layer(&levels)), 4);
        assert_eq!(
            limits(64 * MIB, 48).page_log2(&layer(&levels)),
            8,
            "not a power of two"
        );
    }

    #[test]
    fn an_invisible_layer_needs_no_pool() {
        let levels = vec![level(0, [1024, 1024], 256)];
        let mut state = PageState::default();
        let view = PagedView {
            filter_reach: None,
            footprint: None,
            group: G,
            tiles: &[],
            mesh: None,
        };
        let (commands, extra) = state
            .begin_views(&[view], limits(64 * MIB, 0), &layer(&levels), false, None)
            .unwrap();
        assert!(commands.is_empty() && extra.is_empty());
        assert_eq!((state.bytes(), state.holds_layer()), (0, false));
        // Not even one page fits a cap below the page table and the mesh reserve.
        let mesh = mesh(&levels);
        let wanted = tiles(&levels[0], [0, 0, 1, 1], false, 0);
        let view = PagedView {
            filter_reach: None,
            footprint: None,
            tiles: &wanted,
            mesh: Some(&mesh),
            ..view
        };
        assert!(
            state
                .begin_views(&[view], limits(MIB, 0), &layer(&levels), false, None)
                .is_err()
        );
    }

    // ---- The ledger: sequence numbers, layer commands and rollback ----

    use crate::manifest_v4::{
        OP_COMMIT, OP_DROP_PAGES, OP_EVICT, OP_MAP, OP_POOL, OP_UNMAP, OP_WIN, decode,
    };
    use crate::residency::ResidencyLedger;
    use rg_core::QueryId;
    use rg_expr::{Expr, Program};

    struct Ledger {
        ledger: ResidencyLedger,
        levels: Vec<SceneLevel>,
        mesh: SceneMesh,
        layer: Vec<LevelGeometry>,
        cap: u64,
        query: u32,
    }

    impl Ledger {
        fn new(levels: Vec<SceneLevel>, cap: u64) -> Self {
            let mut ledger = ResidencyLedger::default();
            ledger.set_paged(true, 256);
            ledger.select_layer(false, &[], &[], None, false);
            Self {
                ledger,
                mesh: mesh(&levels),
                layer: layer(&levels),
                levels,
                cap,
                query: 0,
            }
        }

        /// Plan a view of `tiles`; the ops of its manifest, in order.
        fn plan(&mut self, tiles: &[PagedTile]) -> Vec<u32> {
            self.query += 1;
            let group = self.ledger.group(&[]);
            let plan = self
                .ledger
                .plan_paged_view(
                    QueryId(self.query),
                    self.cap,
                    group,
                    tiles,
                    Some(&self.mesh),
                    None,
                    &self.layer,
                    true,
                )
                .expect("the view fits");
            let manifest = decode(&plan.manifest).expect("a Manifest v4");
            self.ledger.pages().check().unwrap();
            manifest.commands.iter().map(|c| c[0]).collect()
        }

        fn stream(&mut self) {
            let view: Vec<_> = self.ledger.pages().view_tiles().collect();
            for (id, _, rect) in view {
                self.ledger
                    .observe_strip(QueryId(self.query), id, 0, rect.height(), None);
            }
        }

        fn fine(&self, x: u32, n: u32) -> Vec<PagedTile> {
            tiles(&self.levels[0], [x, 0, x + n, 1], false, 0)
        }
    }

    #[test]
    fn an_undelivered_or_failed_manifest_restores_the_pool_bit_for_bit() {
        let levels = vec![level(0, [25600, 512], 256)];
        let cap = cap_for(4, &layer(&levels), 256);
        let mut l = Ledger::new(levels, cap);
        assert_eq!(
            l.plan(&l.fine(0, 3)),
            [OP_POOL, OP_WIN, OP_MAP, OP_MAP, OP_MAP]
        );
        l.ledger.delivered();
        l.stream();
        l.ledger.commit();
        let (before, bytes) = (l.ledger.pages().clone(), l.ledger.gpu_bytes());
        // The next view evicts two pages, commits the one it keeps (parked: it left the
        // moved window) and maps three.
        let far = l.fine(60, 3);
        let ops = l.plan(&far);
        let count = |ops: &[u32], op| ops.iter().filter(|o| **o == op).count();
        assert_eq!(
            [OP_COMMIT, OP_EVICT, OP_UNMAP, OP_WIN, OP_MAP].map(|op| count(&ops, op)),
            [1, 2, 1, 1, 3]
        );
        assert_ne!(*l.ledger.pages(), before);
        // Superseded before the host received it: exactly the old pool, slot for slot.
        assert!(l.ledger.has_pending());
        l.ledger.rollback();
        assert_eq!((l.ledger.pages(), l.ledger.gpu_bytes()), (&before, bytes));
        // Planned again, the same decisions come out: freed slots returned to their owners.
        assert_eq!(l.plan(&far), ops);
        let seq = decode(&{
            let group = l.ledger.group(&[]);
            l.query += 1;
            l.ledger.rollback();
            l.ledger
                .plan_paged_view(
                    QueryId(l.query),
                    cap,
                    group,
                    &far,
                    Some(&l.mesh),
                    None,
                    &l.layer,
                    true,
                )
                .unwrap()
                .manifest
        })
        .unwrap()
        .seq;
        assert_eq!(seq, 4, "sequence numbers are never reused");
        // Delivered, then the host reports the install failed: the same exact restore.
        l.ledger.delivered();
        let generation = l.ledger.generation();
        assert!(!l.ledger.failed(seq - 1) && l.ledger.failed(seq));
        assert_eq!((l.ledger.pages(), l.ledger.gpu_bytes()), (&before, bytes));
        assert_ne!(l.ledger.generation(), generation);
        assert!(!l.ledger.failed(seq), "nothing left to undo");
        // Once a strip of the delivered view lands, the host has proved the install.
        l.plan(&far);
        l.ledger.delivered();
        l.stream();
        assert!(!l.ledger.failed(seq + 1));
        assert_ne!(*l.ledger.pages(), before);
        // An overflowing view changes nothing at all.
        let after = l.ledger.pages().clone();
        let group = l.ledger.group(&[]);
        let roots = tiles(&l.levels[0], [0, 0, 5, 1], true, 0);
        assert!(
            l.ledger
                .plan_paged_view(
                    QueryId(99),
                    cap,
                    group,
                    &roots,
                    Some(&l.mesh),
                    None,
                    &l.layer,
                    true
                )
                .is_err()
        );
        assert_eq!((l.ledger.pages(), l.ledger.overflows), (&after, 1));
    }

    #[test]
    fn layer_changes_and_host_events_reach_the_host_as_layer_commands_and_a_new_pool() {
        let levels = vec![level(0, [2048, 512], 256)];
        let mut l = Ledger::new(levels, 64 * MIB);
        let view = l.fine(0, 2);
        assert_eq!(l.plan(&view), [OP_POOL, OP_WIN, OP_MAP, OP_MAP]);
        l.ledger.delivered();
        l.stream();
        let pooled = l.ledger.gpu_bytes();
        assert_eq!(pooled, l.ledger.pages().bytes());
        // A new expression drops the pages, not the pool: DROP_PAGES heads the stream.
        let program = Program::compile(&Expr::band(0)).unwrap();
        l.ledger
            .select_layer(false, &[], std::slice::from_ref(&program), None, false);
        let group = l.ledger.group(&[]);
        assert!(l.ledger.have_single(group).is_empty());
        assert_eq!(l.ledger.gpu_bytes(), pooled);
        assert_eq!(l.plan(&view), [OP_DROP_PAGES, OP_WIN, OP_MAP, OP_MAP]);
        l.ledger.delivered();
        l.stream();
        assert_eq!(l.ledger.have_single(group).len(), 2);
        // A pixel format change needs a pool of the other format.
        l.ledger
            .select_layer(false, &[], std::slice::from_ref(&program), None, true);
        assert_eq!(
            l.plan(&view),
            [OP_DROP_PAGES, OP_POOL, OP_WIN, OP_MAP, OP_MAP]
        );
        l.ledger.delivered();
        // The host dropped everything (context loss): no command names the old pool.
        l.ledger.clear();
        assert_eq!(l.ledger.gpu_bytes(), 0);
        assert_eq!(l.plan(&view), [OP_POOL, OP_WIN, OP_MAP, OP_MAP]);
        l.ledger.delivered();
        l.stream();
        // The pool allocation survives the mode switch. Old groups' entries are cleared.
        l.ledger
            .select_layer(true, &[], std::slice::from_ref(&program), None, true);
        assert_eq!(l.ledger.pages().stats().resident, 0);
        assert!(l.ledger.pages().holds_layer());
        assert_eq!(
            l.plan(&view),
            [crate::manifest_v4::OP_CLEAR_LAYER, OP_WIN, OP_MAP, OP_MAP]
        );
        l.ledger.delivered();
        l.ledger
            .select_layer(false, &[], std::slice::from_ref(&program), None, true);
        assert_eq!(
            l.plan(&view),
            [crate::manifest_v4::OP_CLEAR_LAYER, OP_WIN, OP_MAP, OP_MAP]
        );
        // A source replacement evicts the group's pages by slot.
        l.ledger.delivered();
        l.stream();
        l.ledger.invalidate(rg_core::SourceId(7));
        assert_eq!(
            l.ledger.pages().stats().resident,
            2,
            "another source's pages stay"
        );
        assert_eq!(l.plan(&[]), [OP_COMMIT, OP_COMMIT]);
    }
}
