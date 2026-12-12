//! The page table (Manifest v4): one `R32UI` texture mapping
//! `(level, page_x, page_y) -> (slot, ready rows)`.
//!
//! A dense table over every level is impossible (a global DEM has millions of
//! level-0 pages), so each level with mapped pages gets a *window* of
//! `W x W` pages at an origin page. Page `(px, py)` is addressable while
//! `origin <= (px, py) < origin + W`, and its entry lives at
//! `(px mod W, py mod W)` inside the window's block of the texture (toroidal:
//! a page keeps its texel when the window moves). Moving a window unmaps
//! exactly the pages that left; they stay resident (*parked*) and can be
//! mapped again without any upload.
//!
//! # Entry (zero = unmapped)
//! ```text
//! bits  0..14  slot
//! bits 15..23  ready rows (0..=P, the page's contiguous arrived prefix)
//! bit  24      VALID
//! ```
use crate::page_pool::Slot;
use crate::residency::GroupId;
use std::collections::BTreeMap;

/// Texels a window spans per axis at its level, page size permitting.
pub(crate) const WINDOW_TEXELS_LOG2: u8 = 13;
/// A window is at most `64 x 64` pages (small test page sizes).
const MAX_SIDE_LOG2: u8 = 6;
/// Windows of a single view: one per level that has mapped pages.
pub(crate) const SINGLE_VIEW_WINDOWS: u32 = 64;

pub const ENTRY_VALID: u32 = 1 << 24;
pub const ENTRY_READY_SHIFT: u32 = 15;

/// A page-table entry.
pub fn entry(slot: Slot, ready: u16) -> u32 {
    u32::from(slot.0) | u32::from(ready) << ENTRY_READY_SHIFT | ENTRY_VALID
}

/// The shape of the page-table texture: `rows` rows of `2^cols_log2` windows,
/// each `2^side_log2` pages square.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageTableGeometry {
    pub side_log2: u8,
    pub cols_log2: u8,
    pub rows: u16,
}

impl PageTableGeometry {
    /// A table of [`SINGLE_VIEW_WINDOWS`] windows for pages of `2^page_log2`
    /// texels, no wider than `max_texture`.
    pub fn choose(page_log2: u8, max_texture: u32) -> Self {
        Self::for_levels(page_log2, max_texture, SINGLE_VIEW_WINDOWS as usize)
    }

    pub(crate) fn for_levels(page_log2: u8, max_texture: u32, levels: usize) -> Self {
        let mut side_log2 = WINDOW_TEXELS_LOG2
            .saturating_sub(page_log2)
            .clamp(1, MAX_SIDE_LOG2);
        let windows = levels.clamp(SINGLE_VIEW_WINDOWS as usize, u16::MAX as usize) as u32;
        loop {
            let across = (max_texture >> side_log2).max(1);
            let cols_log2 = across.min(windows).ilog2() as u8;
            let rows = windows.div_ceil(1 << cols_log2);
            if rows <= across || side_log2 == 0 {
                return Self {
                    side_log2,
                    cols_log2,
                    rows: rows.min(across) as u16,
                };
            }
            side_log2 -= 1;
        }
    }

    /// Pages along one side of a window.
    pub fn side(&self) -> u32 {
        1 << self.side_log2
    }

    pub fn windows(&self) -> u32 {
        u32::from(self.rows) << self.cols_log2
    }

    /// Texture size in texels.
    pub fn size(&self) -> [u32; 2] {
        [
            self.side() << self.cols_log2,
            self.side() * u32::from(self.rows),
        ]
    }

    pub fn bytes(&self) -> u64 {
        let [w, h] = self.size();
        u64::from(w) * u64::from(h) * 4
    }

    /// The texel holding page `(px, py)` of window `win`.
    pub fn texel(&self, win: u16, px: u32, py: u32) -> [u32; 2] {
        let mask = self.side() - 1;
        let col = u32::from(win) & ((1 << self.cols_log2) - 1);
        let row = u32::from(win) >> self.cols_log2;
        [
            (col << self.side_log2) + (px & mask),
            (row << self.side_log2) + (py & mask),
        ]
    }
}

/// The window of one level: which pages its block of the table addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    pub group: GroupId,
    pub ifd: u16,
    /// First addressable page.
    pub origin: [i32; 2],
}

impl Window {
    pub fn contains(&self, side: u32, px: u32, py: u32) -> bool {
        let inside = |p: u32, o: i32| {
            i64::from(p) >= i64::from(o) && i64::from(p) < i64::from(o) + i64::from(side)
        };
        inside(px, self.origin[0]) && inside(py, self.origin[1])
    }
}

/// Inclusive page bounding box `[x0, y0, x1, y1]`.
pub(crate) type PageBox = [u32; 4];

/// Where [`PageTable::place`] put a level's window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    pub win: u16,
    pub window: Window,
    /// The window is new or its origin moved: the host must hear of it.
    pub changed: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PageTable {
    pub geometry: Option<PageTableGeometry>,
    windows: Vec<Option<Window>>,
    by_level: BTreeMap<(GroupId, u16), u16>,
}

impl PageTable {
    /// An empty table of `geometry`.
    pub fn reset(&mut self, geometry: Option<PageTableGeometry>) {
        self.geometry = geometry;
        self.windows = vec![None; geometry.map_or(0, |g| g.windows() as usize)];
        self.by_level.clear();
    }

    pub fn side(&self) -> u32 {
        self.geometry.map_or(0, |g| g.side())
    }

    pub fn window_of(&self, group: GroupId, ifd: u16) -> Option<(u16, Window)> {
        let win = *self.by_level.get(&(group, ifd))?;
        Some((win, self.windows[usize::from(win)]?))
    }

    /// Levels that hold a window, with its index.
    pub fn levels(&self) -> impl Iterator<Item = ((GroupId, u16), u16)> + '_ {
        self.by_level.iter().map(|(&level, &win)| (level, win))
    }

    /// Whether page `(px, py)` of the level is addressable.
    pub fn addresses(&self, group: GroupId, ifd: u16, px: u32, py: u32) -> bool {
        self.window_of(group, ifd)
            .is_some_and(|(_, w)| w.contains(self.side(), px, py))
    }

    /// Give `(group, ifd)` a window addressing as much of the wanted page box
    /// as it can hold. A window that already holds the box stays where it is
    /// (pans inside it cost nothing); otherwise it is centred on the box, and
    /// clamped to the level's `pages` so slack is never spent outside the
    /// raster. `None` if every window is taken by another level.
    pub fn place(
        &mut self,
        group: GroupId,
        ifd: u16,
        wanted: PageBox,
        pages: [u32; 2],
    ) -> Option<Placement> {
        let side = self.side();
        let current = self.window_of(group, ifd);
        if let Some((win, window)) = current
            && window.contains(side, wanted[0], wanted[1])
            && window.contains(side, wanted[2], wanted[3])
        {
            return Some(Placement {
                win,
                window,
                changed: false,
            });
        }
        let centre = |lo: u32, hi: u32, n: u32| -> i32 {
            let extent = i64::from(hi) - i64::from(lo) + 1;
            let origin = i64::from(lo) - (i64::from(side) - extent).div_euclid(2);
            let last = (i64::from(n) - i64::from(side)).max(0);
            origin.clamp(0, last) as i32
        };
        let window = Window {
            group,
            ifd,
            origin: [
                centre(wanted[0], wanted[2], pages[0]),
                centre(wanted[1], wanted[3], pages[1]),
            ],
        };
        let win = match current {
            Some((win, _)) => win,
            None => self.windows.iter().position(Option::is_none)? as u16,
        };
        self.windows[usize::from(win)] = Some(window);
        self.by_level.insert((group, ifd), win);
        Some(Placement {
            win,
            window,
            changed: true,
        })
    }

    /// Release the window of `(group, ifd)`; its index, if it had one.
    pub fn free(&mut self, group: GroupId, ifd: u16) -> Option<u16> {
        let win = self.by_level.remove(&(group, ifd))?;
        self.windows[usize::from(win)] = None;
        Some(win)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: GroupId = GroupId::ZERO;

    #[test]
    fn geometry_follows_the_page_size_and_the_texture_limit() {
        // P = 256: 32-page windows, 64 across, 256 KiB.
        let g = PageTableGeometry::choose(8, 16384);
        assert_eq!((g.side(), g.cols_log2, g.rows), (32, 6, 1));
        assert_eq!((g.size(), g.bytes()), ([2048, 32], 256 * 1024));
        // P = 128 on a 2048 device: 64-page windows, 32 across in two rows.
        let g = PageTableGeometry::choose(7, 2048);
        assert_eq!((g.side(), g.cols_log2, g.rows, g.windows()), (64, 5, 2, 64));
        assert_eq!(g.size(), [2048, 128]);
        // Small test pages keep the window side at 64.
        assert_eq!(PageTableGeometry::choose(4, 4096).side(), 64);
        // Window 33 of the two-row table starts at block (1, 1).
        assert_eq!(g.texel(33, 70, 130), [64 + 6, 64 + 2]);
    }

    #[test]
    fn mosaic_windows_fit_the_device_and_address_every_admitted_level() {
        for (levels, limit) in [(73, 4096), (320, 1024), (3000, 255), (1000, 7)] {
            let geometry = PageTableGeometry::for_levels(7, limit, levels);
            assert!(geometry.size().into_iter().all(|n| n <= limit));
            if levels <= (limit / 2 * limit) as usize {
                assert!(geometry.windows() as usize >= levels);
            }
            let mut table = PageTable::default();
            table.reset(Some(geometry));
            for idx in 0..levels.min(geometry.windows() as usize) {
                let win = table.place(G, idx as u16, [0; 4], [1; 2]).unwrap().win;
                let [x, y] = geometry.texel(win, 0, 0);
                assert!(x < geometry.size()[0] && y < geometry.size()[1]);
            }
        }
    }

    #[test]
    fn entries_pack_slot_ready_rows_and_validity() {
        let e = entry(Slot(0x7fff), 256);
        assert_eq!(e & 0x7fff, 0x7fff);
        assert_eq!((e >> ENTRY_READY_SHIFT) & 0x1ff, 256);
        assert_ne!(e & ENTRY_VALID, 0);
        assert_eq!(e >> 25, 0);
        assert_ne!(
            entry(Slot(0), 0),
            0,
            "a mapped page never reads as unmapped"
        );
    }

    #[test]
    fn a_window_stays_put_while_it_holds_the_wanted_pages_and_recentres_otherwise() {
        let mut t = PageTable::default();
        t.reset(Some(PageTableGeometry::choose(8, 16384)));
        let pages = [1000, 1000];
        let a = t.place(G, 0, [100, 200, 107, 205], pages).unwrap();
        assert!(a.changed);
        // Centred: (32 - 8) / 2 = 12 pages of slack on each side.
        assert_eq!(a.window.origin, [88, 187]);
        // A pan inside the window moves nothing.
        let b = t.place(G, 0, [95, 190, 102, 195], pages).unwrap();
        assert_eq!((b.win, b.window, b.changed), (a.win, a.window, false));
        // A pan out of it recentres the same window.
        let c = t.place(G, 0, [130, 200, 137, 205], pages).unwrap();
        assert_eq!(
            (c.win, c.changed, c.window.origin),
            (a.win, true, [118, 187])
        );
        assert!(t.addresses(G, 0, 130, 200) && !t.addresses(G, 0, 100, 200));
        // Another level takes the next window; the raster edge clamps its origin.
        let d = t.place(G, 3, [0, 0, 1, 1], [2, 2]).unwrap();
        assert_eq!((d.win, d.window.origin), (1, [0, 0]));
        let e = t.place(G, 4, [990, 990, 999, 999], pages).unwrap();
        assert_eq!(e.window.origin, [968, 968]);
        assert_eq!(t.free(G, 3), Some(1));
        assert_eq!(t.window_of(G, 3), None);
        assert_eq!(t.place(G, 5, [0, 0, 0, 0], pages).unwrap().win, 1);
    }

    #[test]
    fn a_box_wider_than_the_window_is_centred_and_a_full_table_refuses_new_levels() {
        let mut t = PageTable::default();
        t.reset(Some(PageTableGeometry::choose(8, 16384)));
        let p = t.place(G, 0, [0, 0, 99, 9], [100, 10]).unwrap();
        assert_eq!(p.window.origin, [34, 0]);
        assert!(!t.addresses(G, 0, 0, 0) && t.addresses(G, 0, 34, 9) && t.addresses(G, 0, 65, 0));
        for ifd in 1..64 {
            assert!(t.place(G, ifd, [0, 0, 0, 0], [1, 1]).is_some());
        }
        assert_eq!(t.place(G, 64, [0, 0, 0, 0], [1, 1]), None);
        assert_eq!(t.levels().count(), 64);
    }
}
