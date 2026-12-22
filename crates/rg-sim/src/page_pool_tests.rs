//! The GPU virtual page pool (issue #68 PR 2): a host that only executes
//! Manifest v4 commands and routes strips into pages stays in lockstep with
//! the engine's ledger over randomized pans, zooms, aborts, budget and device
//! limit changes, context losses and failed installs.
//!
//! [`Host`] is the model of `js/host/gl/page_pool.js`: a pool of slots, a
//! page-table texture with its windows, and each page's row frontier, advanced
//! from the strips it receives. It never searches, budgets or reports what it
//! holds. After every manifest and every strip the test checks the invariants
//! of RFC #68 section 5.2:
//!
//! 1. **slot uniqueness** — no two pages share a slot, `free + owned` is the pool;
//! 2. **lockstep** — the host's page table equals the ledger's projection, entry for entry;
//! 3. **monotone frontier** — `ready` never decreases while a page keeps its slot;
//! 4. **root coverage** — a finished view leaves every mapped page complete;
//! 5. **bytes** — `ledger.gpu_bytes() == host GpuLedger.bytes`, and a `POOL`
//!    re-init peaks at `max(old, new)`;
//! 6. **windows** — every `MAP` lies inside its window, a moved window keeps no entry outside;
//! 7. **routing** — no strip segment lands in an unmapped slot or another page's slot;
//! 8. **rollback** — a failed install restores the pool bit for bit.
use super::*;
use rg_testkit::geotiff::*;
use rg_format::parse_cog;
use rg_exec::manifest_v4::{self, *};
use rg_exec::{
    Config, ENTRY_READY_SHIFT, ENTRY_VALID, PagePoolStats, PageTableGeometry, PoolGeometry,
};
use rg_expr::{Expr, Program};
use rg_testkit::Compression;
use rg_plan::{Camera3857, InputBinding};
use std::collections::BTreeSet;

/// Bytes the model host holds outside the pool (its LUT and origin buffer).
const FIXED: u64 = 1024 + 4096;
const MIB: u64 = 1 << 20;

/// A square EPSG:3857 raster of `dim` texels with overviews, one metre per texel.
fn cog(dim: u32, tile: u32) -> Vec<u8> {
    make_cog(dim, tile, true, |x, y| ((x * 7 + y * 13) % 4000 + 1) as u16)
}

fn make_cog(dim: u32, tile: u32, overviews: bool, value: impl Fn(u32, u32) -> u16) -> Vec<u8> {
    let bbox = [0., 0., f64::from(dim), f64::from(dim)];
    make_cog_at(dim, tile, overviews, bbox, 3857, value)
}

fn make_cog_at(
    dim: u32,
    tile: u32,
    overviews: bool,
    bbox: [f64; 4],
    epsg: u16,
    value: impl Fn(u32, u32) -> u16,
) -> Vec<u8> {
    let spec = GeoTiffSpec {
        width: dim,
        height: dim,
        bands: 1,
        sample: GeoTiffSample::U16,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: Some("65535"),
        bbox,
        epsg,
    };
    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(tile),
        overviews,
        ..Default::default()
    };
    write_geotiff_with_options(&spec, options, |buf| {
        for y in 0..dim {
            for x in 0..dim {
                buf.extend_from_slice(&value(x, y).to_le_bytes());
            }
        }
    })
    .to_vec()
}

fn camera(x: f64, y: f64, size: u32, res: f64) -> Camera3857 {
    let half = f64::from(size) * res / 2.;
    Camera3857 {
        bounds: [x - half, y - half, x + half, y + half],
        width: size,
        height: size,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PageId {
    group: u32,
    ifd: u16,
    px: u32,
    py: u32,
}

#[derive(Clone, Copy, Debug)]
struct HostPage {
    id: PageId,
    ready: u32,
    /// Rows of the page inside the raster.
    rows: u32,
    /// The window addressing the page; `None` while it is parked.
    win: Option<u16>,
}

#[derive(Clone, Copy, Debug)]
struct HostLevel {
    dims: [u32; 2],
    tile: [u32; 2],
}

#[derive(Clone, Copy, Debug)]
struct HostWindow {
    group: u32,
    ifd: u16,
    origin: [i32; 2],
}

/// The command-only host.
#[derive(Default)]
struct Host {
    seq: u32,
    pool: Option<(PoolGeometry, PageTableGeometry)>,
    slots: Vec<Option<HostPage>>,
    by_page: BTreeMap<PageId, u16>,
    windows: Vec<Option<HostWindow>>,
    /// The page-table texture's CPU mirror.
    table: Vec<u32>,
    /// Levels of the installed scene, by IFD, and its group.
    levels: BTreeMap<(u32, u16), HostLevel>,
    group: u32,
    /// Row prefix of each tile that streamed into the installed view.
    prefix: BTreeMap<(u32, u16, u32, u32), u32>,
    /// Vertices and indices of the scene mesh.
    mesh_bytes: u64,
    /// The model `GpuLedger`.
    bytes: u64,
    peak: u64,
    divergences: usize,
    manifests: usize,
    pools: usize,
    warm_maps: usize,
    cold_maps: usize,
    evicts: usize,
    unmaps: usize,
    window_moves: usize,
    segments: usize,
    segments_skipped: usize,
    /// Slots the installed manifest mapped.
    mapped_now: Vec<u16>,
}

fn scene_bytes((vertices, indices): (u64, u64)) -> u64 {
    vertices * 24 + indices * if vertices <= 0xffff { 2 } else { 4 }
}

impl Host {
    fn new() -> Self {
        Self {
            bytes: FIXED,
            peak: FIXED,
            ..Self::default()
        }
    }

    fn account(&mut self, delta: i64) {
        self.bytes = self
            .bytes
            .checked_add_signed(delta)
            .expect("negative bytes");
        self.peak = self.peak.max(self.bytes);
    }

    /// The host dropped everything it holds (context loss, forced replay).
    fn clear(&mut self) {
        self.drop_pool();
        let mesh = std::mem::take(&mut self.mesh_bytes);
        self.account(-(mesh as i64));
        self.levels.clear();
        self.prefix.clear();
    }

    fn drop_pool(&mut self) {
        if let Some((pool, table)) = self.pool.take() {
            self.account(-((pool.bytes() + table.bytes()) as i64));
        }
        self.slots.clear();
        self.by_page.clear();
        self.windows.clear();
        self.table.clear();
    }

    fn geometry(&self) -> (PoolGeometry, PageTableGeometry) {
        self.pool.expect("a command needs the pool")
    }

    fn texel(&self, win: u16, px: u32, py: u32) -> usize {
        let table = self.geometry().1;
        let [x, y] = table.texel(win, px, py);
        (y * table.size()[0] + x) as usize
    }

    fn inside(&self, win: u16, px: u32, py: u32) -> bool {
        let side = i64::from(self.geometry().1.side());
        let Some(Some(w)) = self.windows.get(usize::from(win)) else {
            return false;
        };
        let within = |p: u32, o: i32| (i64::from(o)..i64::from(o) + side).contains(&i64::from(p));
        within(px, w.origin[0]) && within(py, w.origin[1])
    }

    /// Every page stays in its slot but leaves the table.
    fn free_pages(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = None);
        self.by_page.clear();
        self.windows.iter_mut().for_each(|w| *w = None);
        self.table.iter_mut().for_each(|e| *e = 0);
    }

    fn unmap(&mut self, slot: u16) {
        let page = self.slots[usize::from(slot)]
            .as_mut()
            .expect("an owned slot");
        if let Some(win) = page.win.take() {
            let id = page.id;
            let at = self.texel(win, id.px, id.py);
            self.table[at] = 0;
        }
    }

    /// Execute one Manifest v4, asserting everything a host may assume of it.
    fn execute(&mut self, blob: &[u8]) -> u32 {
        let d = manifest_v4::decode(blob).expect("a well-formed Manifest v4");
        assert!(d.seq > self.seq, "sequence must be strictly increasing");
        self.seq = d.seq;
        self.manifests += 1;
        self.prefix.clear();
        self.mapped_now.clear();
        let mut rank = 0;
        for [op, a, b, c, e] in d.commands {
            let at = match op {
                OP_CLEAR_LAYER | OP_DROP_PAGES => 0,
                OP_POOL => 1,
                OP_COMMIT => 2,
                OP_EVICT => 3,
                OP_UNMAP => 4,
                OP_WIN_FREE => 5,
                OP_WIN => 6,
                OP_MAP => 7,
                _ => panic!("unknown op {op}"),
            };
            assert!(at >= rank, "commands out of order");
            rank = at;
            match op {
                OP_CLEAR_LAYER | OP_DROP_PAGES => {
                    self.free_pages();
                    if op == OP_CLEAR_LAYER {
                        let mesh = std::mem::take(&mut self.mesh_bytes);
                        self.account(-(mesh as i64));
                        self.levels.clear();
                    }
                }
                OP_POOL => {
                    let pool = PoolGeometry {
                        page_log2: a as u8,
                        atlas_log2: (a >> 8) as u8,
                        layers: b as u16,
                        format: (a >> 16 & 1 != 0).into(),
                    };
                    let table = PageTableGeometry {
                        side_log2: c as u8,
                        cols_log2: (c >> 16) as u8,
                        rows: e as u16,
                    };
                    // Delete, then allocate: the peak is max(old, new).
                    self.drop_pool();
                    self.account((pool.bytes() + table.bytes()) as i64);
                    self.pool = Some((pool, table));
                    self.slots = vec![None; pool.slots() as usize];
                    self.windows = vec![None; table.windows() as usize];
                    let [w, h] = table.size();
                    self.table = vec![0; (w * h) as usize];
                    self.pools += 1;
                }
                OP_COMMIT => match self.slots.get(a as usize) {
                    Some(Some(page)) if page.ready == page.rows => {}
                    _ => self.divergences += 1,
                },
                OP_EVICT => {
                    if !matches!(self.slots.get(a as usize), Some(Some(_))) {
                        self.divergences += 1;
                        continue;
                    }
                    self.unmap(a as u16);
                    let page = self.slots[a as usize].take().expect("checked");
                    self.by_page.remove(&page.id);
                    self.evicts += 1;
                }
                OP_UNMAP => {
                    let id = self.window_page(a as u16, b, c);
                    match self.by_page.get(&id).copied() {
                        Some(slot)
                            if self.slots[usize::from(slot)].unwrap().win == Some(a as u16) =>
                        {
                            self.unmap(slot);
                            self.unmaps += 1;
                        }
                        _ => self.divergences += 1,
                    }
                }
                OP_WIN_FREE => {
                    let slots: Vec<u16> = (0..self.slots.len() as u16)
                        .filter(|&s| {
                            self.slots[usize::from(s)].is_some_and(|p| p.win == Some(a as u16))
                        })
                        .collect();
                    for slot in slots {
                        self.unmap(slot);
                    }
                    self.windows[a as usize] = None;
                }
                OP_WIN => {
                    let win = (a & 0xffff) as u16;
                    if self.windows[usize::from(win)].is_some() {
                        self.window_moves += 1;
                    }
                    self.windows[usize::from(win)] = Some(HostWindow {
                        group: b,
                        ifd: (a >> 16) as u16,
                        origin: [c as i32, e as i32],
                    });
                    // Invariant 6: a moved window keeps no entry outside its range.
                    for page in self.slots.iter().flatten() {
                        if page.win == Some(win) {
                            assert!(
                                self.inside(win, page.id.px, page.id.py),
                                "{:?} was left mapped outside window {win}",
                                page.id
                            );
                        }
                    }
                }
                OP_MAP => {
                    let (win, slot, ready) = (a as u16, (e & 0xffff) as u16, e >> 16);
                    let id = self.window_page(win, b, c);
                    // Invariant 6: every MAP lies inside its window.
                    assert!(self.inside(win, b, c), "{id:?} mapped outside window {win}");
                    let at = self.texel(win, b, c);
                    assert_eq!(self.table[at], 0, "two pages share a page-table texel");
                    let level = self.levels_of(&d.scenes, id.group, id.ifd);
                    let page_size = self.geometry().0.page();
                    let rows = (level.dims[1] - c * page_size).min(page_size);
                    match self.slots[usize::from(slot)] {
                        // A warm map: the parked page returns with the rows it kept.
                        Some(page) if page.id == id && page.win.is_none() => {
                            assert_eq!(
                                page.ready, ready,
                                "a warm map names the rows the host holds"
                            );
                            self.warm_maps += 1;
                        }
                        None if !self.by_page.contains_key(&id) => {
                            assert_eq!(ready, 0, "a cold map starts empty");
                            self.cold_maps += 1;
                            self.by_page.insert(id, slot);
                            self.slots[usize::from(slot)] = Some(HostPage {
                                id,
                                ready: 0,
                                rows,
                                win: None,
                            });
                        }
                        _ => {
                            self.divergences += 1;
                            continue;
                        }
                    }
                    self.slots[usize::from(slot)].as_mut().unwrap().win = Some(win);
                    self.mapped_now.push(slot);
                    self.table[at] = u32::from(slot) | ready << ENTRY_READY_SHIFT | ENTRY_VALID;
                }
                _ => unreachable!(),
            }
        }
        // The scene: its mesh replaces the old one, its levels route the strips.
        let bytes = d
            .scenes
            .iter()
            .map(|s| scene_bytes((s.vertices.len() as u64, s.indices.len() as u64)))
            .sum::<u64>();
        self.account(bytes as i64 - self.mesh_bytes as i64);
        self.mesh_bytes = bytes;
        self.levels.clear();
        for scene in &d.scenes {
            self.group = scene.group;
            for l in &scene.levels {
                self.levels.insert(
                    (scene.group, l.ifd),
                    HostLevel {
                        dims: l.dims,
                        tile: l.tile,
                    },
                );
            }
            // Each level names the window the commands gave it.
            for level in &scene.levels {
                let held = (0..self.windows.len() as u16).find(|&w| {
                    self.windows[usize::from(w)]
                        .is_some_and(|x| (x.group, x.ifd) == (scene.group, level.ifd))
                });
                assert_eq!(
                    level.window, held,
                    "level {} names the wrong window",
                    level.ifd
                );
            }
        }
        d.seq
    }

    fn window_page(&self, win: u16, px: u32, py: u32) -> PageId {
        let w = self.windows[usize::from(win)].expect("a command names a live window");
        PageId {
            group: w.group,
            ifd: w.ifd,
            px,
            py,
        }
    }

    fn levels_of(&self, scenes: &[DecodedScene], group: u32, ifd: u16) -> HostLevel {
        scenes
            .iter()
            .filter(|s| s.group == group)
            .flat_map(|s| &s.levels)
            .find(|l| l.ifd == ifd)
            .map(|l| HostLevel {
                dims: l.dims,
                tile: l.tile,
            })
            .or_else(|| self.levels.get(&(group, ifd)).copied())
            .expect("a mapped level is a level of the scene")
    }

    fn ready(&self, ifd: u16, px: u32, py: u32) -> u32 {
        let id = PageId {
            group: self.group,
            ifd,
            px,
            py,
        };
        self.by_page
            .get(&id)
            .map_or(0, |&slot| self.slots[usize::from(slot)].unwrap().ready)
    }

    /// Rows of a tile the pool holds, from the pages it overlaps.
    fn tile_rows(&self, ifd: u16, [x0, y0, x1, y1]: [u32; 4]) -> u32 {
        let log2 = self.geometry().0.page_log2;
        let mut rows = 0;
        for py in y0 >> log2..=(y1 - 1) >> log2 {
            let top = py << log2;
            let band_end = ((py + 1) << log2).min(y1);
            let have = (x0 >> log2..=(x1 - 1) >> log2)
                .map(|px| top + self.ready(ifd, px, py))
                .min()
                .unwrap()
                .min(band_end);
            if have <= y0 + rows {
                break;
            }
            rows = have - y0;
            if have < band_end {
                break;
            }
        }
        rows
    }

    fn tile_rect(level: HostLevel, tx: u32, ty: u32) -> [u32; 4] {
        let [tw, th] = level.tile;
        [
            tx * tw,
            ty * th,
            ((tx + 1) * tw).min(level.dims[0]),
            ((ty + 1) * th).min(level.dims[1]),
        ]
    }

    fn tile_prefix(&self, level: HostLevel, ifd: u16, tx: u32, ty: u32) -> u32 {
        match self.prefix.get(&(self.group, ifd, tx, ty)) {
            Some(&rows) => rows,
            None => self.tile_rows(ifd, Self::tile_rect(level, tx, ty)),
        }
    }

    /// The contiguous rows of a page every tile overlapping it has filled.
    fn page_ready(&self, level: HostLevel, page: HostPage) -> u32 {
        let log2 = self.geometry().0.page_log2;
        let (top, left) = (page.id.py << log2, page.id.px << log2);
        let right = (left + (1 << log2)).min(level.dims[0]);
        let [tw, th] = level.tile;
        let (mut ready, mut ty) = (0, top / th);
        while ready < page.rows {
            let band_end = Self::tile_rect(level, 0, ty)[3].min(top + page.rows);
            let have = (left / tw..=(right - 1) / tw)
                .map(|tx| ty * th + self.tile_prefix(level, page.id.ifd, tx, ty))
                .min()
                .unwrap()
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
        ready
    }

    /// `upload()`: cut the strip at page boundaries, write each segment into the
    /// slot its page is mapped to, and advance that page's row frontier.
    #[allow(clippy::too_many_arguments)]
    fn upload(&mut self, ifd: u16, tx: u32, ty: u32, start: u32, count: u32, w: u32, h: u32) {
        let level = *self
            .levels
            .get(&(self.group, ifd))
            .expect("a strip of a level of the scene");
        let rect = Self::tile_rect(level, tx, ty);
        assert_eq!(
            (rect[2] - rect[0], rect[3] - rect[1]),
            (w, h),
            "strip differs from the level"
        );
        let prefix = self.tile_prefix(level, ifd, tx, ty);
        assert!(
            start <= prefix,
            "strip at row {start} skips rows after {prefix}"
        );
        let end = start + count;
        if end <= prefix {
            return;
        }
        self.prefix.insert((self.group, ifd, tx, ty), end);
        let log2 = self.geometry().0.page_log2;
        for py in rect[1] >> log2..=(rect[3] - 1) >> log2 {
            for px in rect[0] >> log2..=(rect[2] - 1) >> log2 {
                let id = PageId {
                    group: self.group,
                    ifd,
                    px,
                    py,
                };
                self.segments += 1;
                let Some(&slot) = self.by_page.get(&id) else {
                    self.segments_skipped += 1;
                    continue;
                };
                let page = self.slots[usize::from(slot)].expect("an owned slot");
                // Invariant 7: a segment lands only in the slot its page is mapped to.
                assert_eq!(page.id, id, "a segment was routed to another page's slot");
                let Some(win) = page.win.filter(|_| page.ready < page.rows) else {
                    self.segments_skipped += 1;
                    continue;
                };
                let ready = self.page_ready(level, page).max(page.ready);
                // Invariant 3: the frontier is monotone while the page keeps its slot.
                assert!(ready >= page.ready && ready <= page.rows);
                self.slots[usize::from(slot)].as_mut().unwrap().ready = ready;
                let at = self.texel(win, px, py);
                self.table[at] = u32::from(slot) | ready << ENTRY_READY_SHIFT | ENTRY_VALID;
            }
        }
    }

    /// Every mapped page's entry, as the texture holds it.
    fn projection(&self) -> BTreeMap<(u16, u32, u32), u32> {
        let mut out = BTreeMap::new();
        for (slot, page) in self.slots.iter().enumerate() {
            let Some(page) = page else { continue };
            let Some(win) = page.win else { continue };
            let entry = self.table[self.texel(win, page.id.px, page.id.py)];
            assert_eq!(entry & 0x7fff, slot as u32, "the texel names another slot");
            out.insert((win, page.id.px, page.id.py), entry);
        }
        // Nothing else is mapped: every other texel is zero.
        assert_eq!(
            self.table.iter().filter(|e| **e != 0).count(),
            out.len(),
            "the page table holds an entry no page owns"
        );
        out
    }

    /// Invariants 1, 2 and 5 against the engine's ledger.
    fn check(&self, engine: &Engine, what: &str) {
        engine
            .check_page_pool()
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let stats = engine.page_pool_stats();
        assert_eq!(
            stats.pool.zip(stats.table),
            self.pool,
            "{what}: pool geometry"
        );
        if self.pool.is_some() {
            assert_eq!(
                engine.page_table_projection(),
                self.projection(),
                "{what}: lockstep"
            );
        }
        let owned = self.slots.iter().flatten().count();
        assert_eq!(
            (stats.resident as usize, self.by_page.len()),
            (owned, owned),
            "{what}: slots"
        );
        assert_eq!(
            engine.residency_gpu_bytes(),
            self.bytes,
            "{what}: byte accounting"
        );
        assert_eq!(self.divergences, 0, "{what}: divergences");
    }
}

/// How a step ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    Finish,
    /// Supersede the query after this many strips.
    Abort(usize),
    /// The host cannot install the manifest.
    FailInstall,
}

struct Sim {
    engine: Engine,
    net: SimNet,
    host: Host,
    inputs: Vec<InputBinding>,
    program: Program,
    strips: usize,
    failed_installs: usize,
}

impl Sim {
    fn new(seed: u64, file: Vec<u8>, page_size: u32) -> Self {
        let mut engine = Engine::new(Config {
            paged_native: true,
            page_size,
            ..Config::default()
        });
        engine.set_ledger_residency(true);
        engine.register_source_index(SourceId(1), parse_cog(&file).unwrap());
        engine.set_native_fixed_gpu_bytes(FIXED);
        let mut net = SimNet::new(seed, 64, 4096);
        net.add_source(SourceId(1), file, "paged");
        Self {
            engine,
            net,
            host: Host::new(),
            inputs: vec![InputBinding::auto(SourceId(1), 0)],
            program: Program::compile(&Expr::band(0)).unwrap(),
            strips: 0,
            failed_installs: 0,
        }
    }

    /// Submit a camera and drive it to `end`. True if the query finished.
    fn step(&mut self, camera: impl Into<rg_plan::PageCamera>, end: End) -> bool {
        let before = self.engine.page_pool_fingerprint();
        self.engine
            .submit_native_camera(self.inputs.clone(), camera, self.program.clone(), vec![]);
        let (host, strips, failed) = (&mut self.host, &mut self.strips, &mut self.failed_installs);
        let mut streamed = 0;
        let result = self.net.drive(&mut self.engine, |e, action| {
            match action {
                Action::NativeView(blob) => {
                    if end == End::FailInstall {
                        // The host mutates nothing and reports the failure.
                        let seq = manifest_v4::decode(&blob).expect("a Manifest v4").seq;
                        assert!(seq > host.seq);
                        host.seq = seq;
                        assert!(e.manifest_failed(seq), "the latest manifest rolls back");
                        // Invariant 8: exactly the pool from before the view.
                        assert_eq!(e.page_pool_fingerprint(), before, "rollback is bit for bit");
                        *failed += 1;
                        host.check(e, "failed install");
                        return Err("stop".into());
                    }
                    host.execute(&blob);
                    host.check(e, "manifest");
                }
                Action::NativeStrip {
                    token,
                    ifd,
                    tx,
                    ty,
                    row_start,
                    row_count,
                    tile_w,
                    tile_h,
                    ..
                } => {
                    host.upload(ifd, tx, ty, row_start, row_count, tile_w, tile_h);
                    e.release(token);
                    host.check(e, "strip");
                    *strips += 1;
                    streamed += 1;
                    if end == End::Abort(streamed) {
                        return Err("stop".into());
                    }
                }
                a => panic!("{a:?}"),
            }
            Ok(())
        });
        match result {
            Ok(_) => {
                // Invariant 4: a finished view left no tile waiting on a mapped page,
                // and every page its manifest mapped is complete on the host.
                assert_eq!(self.engine.page_pool_stats().streaming, 0);
                let host = &self.host;
                let incomplete = host.mapped_now.iter().filter(|&&slot| {
                    host.slots[usize::from(slot)]
                        .is_some_and(|p| p.win.is_some() && p.ready < p.rows)
                });
                assert_eq!(
                    incomplete.count(),
                    0,
                    "a finished view left a page it mapped incomplete"
                );
                true
            }
            Err(e) if e == "stop" => false,
            Err(e) => panic!("query failed: {e}"),
        }
    }

    /// Both sides drop everything (context loss, hidden page, forced replay).
    fn lose_context(&mut self) {
        self.host.clear();
        self.engine.clear_native_residency();
        self.host.check(&self.engine, "context loss");
    }
}

/// A random walk of cameras over a raster of `dim` texels.
fn random_walk(seed: u64, dim: u32, tile: u32, page_size: u32, cap: u64, steps: usize) -> Sim {
    let mut sim = Sim::new(seed, cog(dim, tile), page_size);
    let mut rng = Rng::new(seed ^ 0x9e37_79b9_7f4a_7c15);
    sim.engine.set_native_residency_cap(cap);
    sim.engine.set_gpu_limits(4096, 256);
    let extent = f64::from(dim);
    let (mut x, mut y, mut res) = (extent / 2., extent / 2., 1.);
    for step in 0..steps {
        match rng.range(0, 10) {
            // Pan by up to a third of the raster.
            0..=5 => {
                let reach = extent / 3.;
                x = (x + (rng.range(0, 2001) as f64 / 1000. - 1.) * reach).clamp(0., extent);
                y = (y + (rng.range(0, 2001) as f64 / 1000. - 1.) * reach).clamp(0., extent);
            }
            // Zoom through the overview levels.
            6 | 7 => res = [0.5, 1., 2., 4., 8.][rng.range(0, 5)],
            // The budget or the device changes under the pool.
            8 => match rng.range(0, 4) {
                0 => sim.engine.set_native_residency_cap(cap / 2),
                1 => sim.engine.set_native_residency_cap(cap),
                2 => sim.engine.set_gpu_limits(2048, 4),
                _ => sim.engine.set_gpu_limits(4096, 256),
            },
            _ => {
                if rng.range(0, 3) == 0 {
                    sim.lose_context();
                }
            }
        }
        let end = match rng.range(0, 8) {
            0 => End::FailInstall,
            1 | 2 => End::Abort(rng.range(1, 6)),
            _ => End::Finish,
        };
        sim.step(camera(x, y, 96 + 32 * rng.range(0, 5) as u32, res), end);
        assert_eq!(sim.engine.residency_overflows(), 0, "step {step}");
        assert_eq!(sim.engine.page_pool_stats().truncated, 0, "step {step}");
        assert!(sim.host.bytes <= cap.max(sim.host.peak), "step {step}");
    }
    sim
}

#[test]
fn a_command_only_host_stays_in_lockstep_over_a_random_walk() {
    // 256-texel tiles under a low cap: 128-texel pages, and a pool far smaller than the layer.
    // Whole-view overview fitting reduces churn; keep testing at least 100 evictions.
    let sim = random_walk(11, 2048, 256, 0, 8 * MIB, 360);
    let h = &sim.host;
    assert!(
        h.manifests > 150 && sim.strips > 1500,
        "{} manifests, {} strips",
        h.manifests,
        sim.strips
    );
    assert_eq!(sim.engine.page_pool_stats().pool.unwrap().page(), 128);
    assert!(h.pools > 3, "the cap and the limits rebuilt the pool");
    assert!(
        h.evicts > 100 && h.segments_skipped > 0,
        "{} evictions",
        h.evicts
    );
    assert!(sim.failed_installs > 5);
    assert!(
        h.peak <= 8 * MIB,
        "a POOL re-init peaks at max(old, new): {}",
        h.peak
    );
}

#[test]
fn moving_windows_park_pages_and_map_them_back_in_lockstep() {
    // 16-texel pages: a window spans 1024 of the raster's 2048 texels, so pans move it.
    let sim = random_walk(5, 2048, 64, 16, 8 * MIB, 220);
    let h = &sim.host;
    assert!(
        h.manifests > 150 && sim.strips > 1500,
        "{} manifests, {} strips",
        h.manifests,
        sim.strips
    );
    assert!(
        h.window_moves > 10 && h.unmaps > 100 && h.warm_maps > 10,
        "{} moves, {} unmaps, {} warm maps",
        h.window_moves,
        h.unmaps,
        h.warm_maps
    );
}

#[test]
fn pages_shared_by_several_small_tiles_stay_in_lockstep() {
    // 32-texel tiles on forced 64-texel pages: every page aggregates four tiles.
    let sim = random_walk(23, 512, 32, 64, 6 * MIB, 260);
    let h = &sim.host;
    assert!(
        h.manifests > 180 && sim.strips > 2000,
        "{} manifests, {} strips",
        h.manifests,
        sim.strips
    );
    assert!(h.evicts > 0 && h.cold_maps > 100);
    assert!(h.segments > h.segments_skipped);
}

#[test]
fn tiles_that_no_page_size_divides_stay_in_lockstep() {
    // 48-texel tiles on forced 32-texel pages: tiles straddle pages on both axes.
    let sim = random_walk(37, 432, 48, 32, 6 * MIB, 220);
    let h = &sim.host;
    assert!(
        h.manifests > 150 && sim.strips > 1500,
        "{} manifests, {} strips",
        h.manifests,
        sim.strips
    );
    assert!(h.cold_maps > 1000 && h.pools > 3);
}

#[test]
fn pitched_camera_streams_local_mip_bands_and_a_coarse_fallback() {
    // Ground-plane pinhole projection. At y=512 the pixel footprint is
    // 1x1 texel; near y=2048 its minor axis spans more than three texels.
    let width = 1024.;
    let world = rg_core::mercator::WORLD;
    let mut m = [0.; 16];
    m[0] = 2. * world / width;
    m[5] = -2. * world / width;
    m[12] = -m[0] * 0.5 - 2. * 1024. / width;
    m[13] = -m[5] * 0.5 - 2. * 512. / width;
    m[7] = -world * 0.0015;
    m[15] = 1. - m[7] * 0.5 - 512. * 0.0015;

    let display = rg_plan::PageCamera {
        camera: Camera3857 {
            bounds: [0., 0., 2048., 2048.],
            width: 1024,
            height: 1024,
        },
        projection: Some(rg_plan::GroundProjection {
            matrix: m,
            viewport: [1024; 2],
        }),
        nearest: false,
    };
    let mut sim = Sim::new(5, cog(2048, 256), 128);
    assert!(sim.step(display, End::Finish));
    let has = |ifd, px, py| {
        sim.host
            .by_page
            .keys()
            .any(|p| (p.ifd, p.px, p.py) == (ifd, px, py))
    };
    // Compare the same two world positions at each physical resolution.
    assert!(has(0, 8, 13), "fine foreground");
    assert!(!has(0, 8, 1), "no fine I/O at the horizon");
    assert!(has(1, 4, 0), "coarser horizon");
    assert!(!has(1, 4, 6), "no intermediate I/O in the foreground");
    assert!(
        has(3, 1, 0),
        "root is always available for streaming fallback"
    );
}

#[test]
fn a_warm_view_streams_nothing_and_a_pan_streams_only_new_pages() {
    let mut sim = Sim::new(5, cog(2048, 256), 0);
    sim.engine.set_native_residency_cap(64 * MIB);
    let view = camera(1024., 1024., 300, 1.);
    assert!(sim.step(view, End::Finish));
    let cold = sim.strips;
    assert!(cold > 0 && sim.host.pools == 1);
    // The same camera again: no command touches a page, no strip streams.
    assert!(sim.step(view, End::Finish));
    assert_eq!(
        (sim.strips, sim.host.cold_maps),
        (cold, sim.host.by_page.len())
    );
    // A one-tile pan maps and streams only the new column.
    let before = sim.host.cold_maps;
    assert!(sim.step(camera(1024. + 256., 1024., 300, 1.), End::Finish));
    let mapped = sim.host.cold_maps - before;
    assert!(
        mapped > 0 && mapped < before,
        "{mapped} new pages after {before}"
    );
    assert!(sim.strips - cold < cold);
    // An aborted view resumes: its pages keep their rows, and nothing is uploaded twice.
    let far = camera(300., 300., 300, 1.);
    assert!(!sim.step(far, End::Abort(3)));
    let partial = sim.strips;
    assert!(sim.step(far, End::Finish));
    let resumed = sim.strips - partial;
    let mut fresh = Sim::new(5, cog(2048, 256), 0);
    fresh.engine.set_native_residency_cap(64 * MIB);
    assert!(fresh.step(far, End::Finish));
    assert!(
        resumed < fresh.strips,
        "{resumed} strips resumed vs {} cold",
        fresh.strips
    );
    // The whole session ran in one pool: 64 pages for the layer's 64 + 16 + 4 + 1.
    assert_eq!(sim.host.pools, 1);
    assert_eq!(sim.engine.page_pool_stats().pool.unwrap().slots(), 85);
}

#[test]
fn a_pool_sized_to_its_layer_maps_every_wanted_page() {
    // A 64-texel raster in 16-texel pages: 16 fine pages and 4 root pages. The pool is capped
    // by that demand (20 slots with one page per layer), far below any limit or budget.
    for layers in [2048, 4] {
        let mut sim = Sim::new(3, cog(64, 32), 16);
        sim.engine.set_native_residency_cap(64 * MIB);
        sim.engine.set_gpu_limits(8192, layers);
        assert!(sim.step(camera(32., 32., 80, 1.), End::Finish));
        let stats = sim.engine.page_pool_stats();
        assert!(stats.pool.unwrap().slots() >= 20, "{layers} layers");
        assert_eq!(stats.truncated, 0, "every wanted page has a slot");
        // The pool is as small as the layer, yet it does not shrink the planner's
        // budget: the view keeps its fine level and its root.
        assert_eq!(
            (stats.mapped, stats.complete),
            (20, 20),
            "16 fine pages over 4 root pages"
        );
        assert_eq!(sim.host.cold_maps, 20);
    }
}

/// Invariant 9. Warm a randomized upper scene, then insert a new lower
/// scene. Render from the words actually streamed to mapped slots.
#[test]
fn invariant_9_frontier_matches_all_fetch_and_preserves_bytes() {
    const DIM: u32 = 96;
    for seed in 1..=8 {
        let mut rng = Rng::new(seed);
        let hole = [rng.range(10, 80) as u32, rng.range(10, 80) as u32];
        let file = |upper| {
            make_cog(DIM, 16, false, |x, y| {
                if upper && x.abs_diff(hole[0]) <= 3 && y.abs_diff(hole[1]) <= 3 {
                    u16::MAX
                } else {
                    (if upper { 1000 } else { 2000 }) + ((x + 3 * y + seed as u32) % 511) as u16
                }
            })
        };
        let render = |skip| {
            let mut net = SimNet::new(seed, 64, 8192);
            let mut engine = Engine::new(Config {
                dynamic_coverage: skip,
                page_size: 16,
                ..Default::default()
            });
            engine.set_ledger_residency(true);
            engine.set_gpu_limits(4096, 256);
            engine.set_native_residency_cap(32 * MIB);
            let mut host = Host::new();
            let ring = u64::from(DIM * DIM * 8);
            engine.set_native_fixed_gpu_bytes(FIXED + ring);
            host.account(ring as i64);
            let scenes: Vec<_> = [false, false, true]
                .into_iter()
                .enumerate()
                .map(|(i, upper)| {
                    let id = SourceId(i as u32 + 1);
                    let bytes = file(upper);
                    engine.register_source_index(id, parse_cog(&bytes).unwrap());
                    net.add_source(id, bytes, "mosaic");
                    rg_exec::MosaicScene {
                        inputs: vec![InputBinding::auto(id, 0)],
                        bounds: None,
                    }
                })
                .collect();
            let program = Program::compile(&Expr::band(0)).unwrap();
            let mut frames = Vec::new();
            let mut samples = 0;
            let mut cold_samples = 0;
            let mut fetched_blocks = 0;
            for restore in 0..2 {
                if restore > 0 {
                    engine.clear_native_residency();
                    host.clear();
                    host.check(&engine, "context restore");
                }
                let mut words = BTreeMap::new();
                for full in [false, true] {
                    let camera = camera(48., 48., DIM, 1.);
                    engine.submit_native_mosaic(
                        vec![
                            scenes[2].clone(),
                            scenes[usize::from(full)].clone(),
                            scenes[2].clone(),
                        ],
                        camera,
                        program.clone(),
                        Default::default(),
                    );
                    let mut groups = Vec::new();
                    let stats = net
                        .drive(&mut engine, |e, action| {
                            match action {
                                Action::NativeView(blob) => {
                                    let manifest = decode(&blob).unwrap();
                                    if !full {
                                        assert_eq!(manifest.commands[0][0], OP_POOL);
                                    }
                                    groups = manifest.scenes.iter().map(|s| s.group).collect();
                                    host.execute(&blob);
                                }
                                Action::NativeStrip {
                                    query,
                                    tile_id,
                                    ifd,
                                    tx,
                                    ty,
                                    row_start,
                                    row_count,
                                    tile_w,
                                    tile_h,
                                    token,
                                    data,
                                    ..
                                } => {
                                    let group = e.strip_group(query, tile_id);
                                    host.group = group;
                                    host.upload(ifd, tx, ty, row_start, row_count, tile_w, tile_h);
                                    for (i, w) in data.chunks_exact(4).enumerate() {
                                        let x = tx * 16 + i as u32 % tile_w;
                                        let y = ty * 16 + row_start + i as u32 / tile_w;
                                        let id = PageId {
                                            group,
                                            ifd,
                                            px: x / 16,
                                            py: y / 16,
                                        };
                                        if host.by_page.get(&id).is_some_and(|s| {
                                            host.slots[*s as usize].unwrap().win.is_some()
                                        }) {
                                            words.insert(
                                                (group, x, y),
                                                u32::from_le_bytes(w.try_into().unwrap()),
                                            );
                                        }
                                    }
                                    samples += data.len() / 4;
                                    if !full {
                                        cold_samples += data.len() / 4;
                                    }
                                    e.release(token);
                                }
                                a => panic!("{a:?}"),
                            }
                            host.check(e, "mosaic command or strip");
                            Ok(())
                        })
                        .unwrap();
                    fetched_blocks += stats.blocks_fetched;
                    if full {
                        let mut frame = vec![0; (DIM * DIM) as usize];
                        assert_eq!(
                            groups.len(),
                            2,
                            "the planner coalesces the repeated binding"
                        );
                        for y in 0..DIM {
                            for x in 0..DIM {
                                frame[(y * DIM + x) as usize] = groups
                                    .iter()
                                    .find_map(|g| {
                                        let id = PageId {
                                            group: *g,
                                            ifd: 0,
                                            px: x / 16,
                                            py: y / 16,
                                        };
                                        let slot = *host.by_page.get(&id)?;
                                        let page = host.slots[slot as usize]?;
                                        page.win?;
                                        if y % 16 >= page.ready {
                                            return None;
                                        }
                                        words.get(&(*g, x, y)).copied().filter(|&w| w != 0)
                                    })
                                    .unwrap_or(0);
                            }
                        }
                        frames.push(frame);
                    }
                }
            }
            assert_eq!(frames[0], frames[1], "restoring changed the visible mosaic");
            (frames.pop().unwrap(), samples, cold_samples, fetched_blocks)
        };
        let (all, reference_count, cold_reference, all_blocks) = render(false);
        let (skipped, count, cold_count, blocks) = render(true);
        assert!(
            cold_count < cold_reference,
            "cold admission must skip witnessed pages"
        );
        assert!(
            blocks < all_blocks,
            "the frontier must save physical block fetches"
        );
        eprintln!(
            "seed {seed}: {blocks}/{all_blocks} blocks, {cold_count}/{cold_reference} cold samples"
        );
        assert_eq!(skipped, all, "seed {seed}");
        assert!(all.iter().all(|&w| w != 0));
        assert!(
            count < reference_count,
            "the witness must skip real lower-scene samples"
        );
    }
}

#[test]
fn native_band_strips_cursor_and_analytics_match_cpu() {
    use rg_core::{ByteOrder, SampleType};
    use rg_kernel::{Frame, RowView};
    for (sample, ty, nd) in [
        (GeoTiffSample::U8, SampleType::Uint8, 255.0),
        (GeoTiffSample::U16, SampleType::Uint16, 65535.5),
        (GeoTiffSample::I16, SampleType::Int16, -32768.0),
        (GeoTiffSample::F32, SampleType::Float32, 0.0),
        (GeoTiffSample::U32, SampleType::Uint32, 16777217.0),
    ] {
        let width = 37;
        let height = 31;
        let nd_string = nd.to_string();
        let spec = GeoTiffSpec {
            width,
            height,
            bands: 1,
            sample,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: Some(&nd_string),
            bbox: [0., 0., 37., 31.],
            epsg: 3857,
        };
        let mut raw = Vec::new();
        let bpp = sample.byte_width();
        for i in 0..(width * height) {
            let bits = match sample {
                GeoTiffSample::F32 => [
                    -0f32,
                    0.,
                    f32::from_bits(1),
                    f32::NAN,
                    f32::INFINITY,
                    -30.25,
                    i as f32,
                ][i as usize % 7]
                    .to_bits(),
                GeoTiffSample::U32 => [1 << 24, (1 << 24) + 1, u32::MAX, i][i as usize % 4],
                _ => [0, 255, 65535, 32768, i][i as usize % 5],
            };
            raw.extend_from_slice(&bits.to_le_bytes()[..bpp]);
        }
        let bytes = write_geotiff_with_options(
            &spec,
            GeoTiffWriteOptions {
                tile_size: Some(16),
                overviews: false,
                ..Default::default()
            },
            |buf| buf.extend_from_slice(&raw),
        )
        .to_vec();
        let mut engine = Engine::new(Config {
            gpu_expr: true,
            page_size: 16,
            ..Default::default()
        });
        engine.set_ledger_residency(true);
        engine.register_source_index(SourceId(1), parse_cog(&bytes).unwrap());
        let mut net = SimNet::new(91, 64, 4096);
        net.add_source(SourceId(1), bytes, "band");
        let program = Program::compile(&Expr::band_scaled(0, 0.5, -2.0)).unwrap();
        let camera = Camera3857 {
            bounds: spec.bbox,
            width,
            height,
        };
        let render = |e: &mut Engine| {
            e.submit_native_camera_with_histogram(
                vec![InputBinding::auto(SourceId(1), 0)],
                camera,
                program.clone(),
                vec![],
                Some((-100., 100., 64)),
            )
        };
        let q = render(&mut engine);
        let mut seen = vec![false; (width * height) as usize];
        let mut frame = Frame::default();
        let stats = net
            .drive(&mut engine, |e, a| {
                match a {
                    Action::GpuLayer(_) => {}
                    Action::NativeBandStrip {
                        tile,
                        row_start,
                        row_count,
                        data,
                        token,
                        ..
                    } => {
                        assert_eq!(data.as_ptr() as usize % 4, 0);
                        let w = tile.valid_rect.width() as usize;
                        assert_eq!(data.len(), row_count as usize * w * bpp);
                        for (dy, row) in data.chunks_exact(w * bpp).enumerate() {
                            let at = ((tile.valid_rect.y0 + row_start + dy as u32) * width
                                + tile.valid_rect.x0) as usize;
                            let reference = &raw[at * bpp..(at + w) * bpp];
                            assert_eq!(row, reference);
                            let reg = frame
                                .eval_chunk(
                                    &program,
                                    &[RowView::Raw {
                                        bytes: reference,
                                        sample_type: ty,
                                        byte_order: ByteOrder::Little,
                                        samples_per_pixel: 1,
                                        band_offset: 0,
                                        nodata: Some(nd),
                                    }],
                                    0,
                                    w,
                                )
                                .unwrap();
                            let mut packed = vec![0; 4 * w];
                            frame.pack_r32ui(reg, w, &mut packed);
                            for (x, px) in row.chunks_exact(bpp).enumerate() {
                                let mut word = [0; 4];
                                word[..bpp].copy_from_slice(px);
                                let actual = e.eval_lane(q, &[u32::from_le_bytes(word)]).unwrap();
                                assert_eq!(
                                    actual[0].to_le_bytes(),
                                    packed[x * 4..x * 4 + 4],
                                    "{sample:?} at {}",
                                    at + x
                                );
                                assert!(!std::mem::replace(&mut seen[at + x], true));
                            }
                        }
                        e.release(token);
                    }
                    a => panic!("{a:?}"),
                }
                Ok(())
            })
            .unwrap();
        assert!(seen.iter().all(|v| *v));
        for (i, px) in raw.chunks_exact(bpp).enumerate() {
            let mut word = [0; 4];
            word[..bpp].copy_from_slice(px);
            let expected = engine.eval_lane(q, &[u32::from_le_bytes(word)]).unwrap();
            assert_eq!(
                engine.resident_lane(q, 0, 0, i as u32 % width, i as u32 / width),
                Some(expected),
                "{sample:?} at {i}"
            );
        }
        assert_eq!(engine.resident_lane(q, 0, 0, width, 0), None);
        engine.set_gpu_expr(false);
        render(&mut engine);
        let cpu = net
            .drive(&mut engine, |e, a| {
                match a {
                    Action::NativeView(_) => {}
                    Action::NativeStrip { token, .. } => e.release(token),
                    a => panic!("{a:?}"),
                };
                Ok(())
            })
            .unwrap();
        let (h, c) = (stats.histogram.unwrap(), cpu.histogram.unwrap());
        assert_eq!(h.bins, c.bins);
        assert_eq!(h.sum.to_bits(), c.sum.to_bits());
        assert_eq!(stats.sketch, cpu.sketch);
    }
}

#[test]
fn native_band_pool_byte_ratios_on_one_view() {
    fn bytes(sample: GeoTiffSample, bands: u8, raw: bool) -> (u64, u64) {
        let dim = 256;
        let spec = GeoTiffSpec {
            width: dim,
            height: dim,
            bands: u16::from(bands),
            sample,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: None,
            bbox: [0., 0., 256., 256.],
            epsg: 3857,
        };
        let file = write_geotiff_with_options(
            &spec,
            GeoTiffWriteOptions {
                tile_size: Some(128),
                overviews: false,
                ..Default::default()
            },
            |buf| {
                buf.resize(
                    (dim * dim * u32::from(bands)) as usize * sample.byte_width(),
                    17,
                )
            },
        )
        .to_vec();
        let mut e = Engine::new(Config {
            gpu_expr: raw,
            page_size: 128,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        let id = SourceId(1);
        e.register_source_index(id, parse_cog(&file).unwrap());
        let mut net = SimNet::new(5, 64, 4096);
        net.add_source(id, file, "ratio");
        let expr = if bands == 1 {
            Expr::band(0)
        } else {
            Expr::norm_diff(Expr::band(0), Expr::band(1))
        };
        e.submit_native_camera(
            (0..bands)
                .map(|b| InputBinding::auto(id, b.into()))
                .collect(),
            camera(128., 128., dim, 1.),
            Program::compile(&expr).unwrap(),
            vec![],
        );
        net.drive(&mut e, |e, a| {
            match a {
                Action::NativeBandStrip { token, .. } | Action::NativeStrip { token, .. } => {
                    e.release(token)
                }
                Action::GpuLayer(_) | Action::NativeView(_) => {}
                a => panic!("{a:?}"),
            };
            Ok(())
        })
        .unwrap();
        let pool = if raw {
            e.band_pool_stats().map(|p| p.pool.unwrap().bytes()).sum()
        } else {
            e.page_pool_stats().pool.unwrap().bytes()
        };
        (pool, e.residency_gpu_bytes())
    }
    let (base, total) = bytes(GeoTiffSample::U16, 1, false);
    for (sample, bands, limit) in [
        (GeoTiffSample::U8, 1, 0.26),
        (GeoTiffSample::U16, 1, 0.51),
        (GeoTiffSample::U16, 2, 1.0),
    ] {
        let (native, all) = bytes(sample, bands, true);
        eprintln!("{bands}x{sample:?}: pool {native}/{base}, total {all}/{total}");
        assert_eq!(
            native * 4,
            base * sample.byte_width() as u64 * u64::from(bands)
        );
        assert!(all as f64 / total as f64 <= limit);
    }
}

#[test]
fn resident_lane_tracks_recycled_slots_and_context_loss() {
    let mut e = Engine::new(Config {
        gpu_expr: true,
        page_size: 128,
        retain_warm: false,
        ..Default::default()
    });
    e.set_ledger_residency(true);
    e.set_native_residency_cap(400_000);
    let file = cog(1024, 128);
    e.register_source_index(SourceId(1), parse_cog(&file).unwrap());
    let mut net = SimNet::new(91, 64, 8192);
    net.add_source(SourceId(1), file, "cursor");
    let mut previous = None;
    let mut recycled = false;
    for x in [192, 832, 192] {
        let y = 192;
        let q = e.submit_native_camera(
            vec![InputBinding::auto(SourceId(1), 0)],
            camera(x as f64, 1024. - y as f64, 192, 1.),
            Program::compile(&Expr::band_scaled(0, 2., 3.)).unwrap(),
            vec![],
        );
        net.drive(&mut e, |e, a| {
            match a {
                Action::GpuLayer(blob) => {
                    let view = manifest_v4::decode(&blob).unwrap();
                    let mut freed = BTreeSet::new();
                    for w in view.commands {
                        match w[0] & 255 {
                            OP_EVICT => {
                                freed.insert(w[1]);
                            }
                            OP_MAP => recycled |= freed.contains(&(w[4] & 0xffff)),
                            _ => {}
                        }
                    }
                    if let Some(old) = previous {
                        assert_eq!(e.resident_lane(old, 0, 0, x, y), None);
                    }
                    assert_eq!(e.resident_lane(q, 0, 0, x, y), None);
                }
                Action::NativeBandStrip { token, .. } => e.release(token),
                a => panic!("{a:?}"),
            }
            Ok(())
        })
        .unwrap();
        let raw = (x * 7 + y * 13) % 4000 + 1;
        let hit = e.resident_lane(q, 0, 0, x, y).unwrap();
        assert_eq!(hit, e.eval_lane(q, &[raw]).unwrap());
        previous = Some(q);
    }
    assert!(recycled);
    e.clear_native_residency();
    assert_eq!(e.resident_lane(previous.unwrap(), 0, 0, 192, 192), None);
}

#[test]
fn failed_band_replacement_restores_warm_pages_mirrors_and_lru() {
    let mut e = Engine::new(Config {
        gpu_expr: true,
        page_size: 128,
        retain_warm: false,
        ..Default::default()
    });
    e.set_ledger_residency(true);
    let mut net = SimNet::new(101, 64, 8192);
    for id in 1..=3 {
        let file = make_cog(256, 128, false, |x, y| (x + 2 * y + id * 10) as u16);
        e.register_source_index(SourceId(id), parse_cog(&file).unwrap());
        net.add_source(SourceId(id), file, "raw");
    }
    // Two whole u16 arrays plus both tables and the scene fit, three cannot.
    e.set_native_residency_cap(290000);
    let submit = |e: &mut Engine, ids: [u32; 2], bias: f32| {
        let p = Program::compile(&Expr::norm_diff(
            Expr::band_scaled(0, 1., bias),
            Expr::band(1),
        ))
        .unwrap();
        e.submit_native_camera_with_histogram(
            ids.map(|id| InputBinding::auto(SourceId(id), 0)).to_vec(),
            camera(128., 128., 256, 1.),
            p,
            vec![],
            Some((-1., 1., 16)),
        )
    };
    let first = submit(&mut e, [1, 2], 0.);
    net.drive(&mut e, |e, a| {
        match a {
            Action::GpuLayer(_) => {}
            Action::NativeBandStrip { token, .. } => e.release(token),
            a => panic!("{a:?}"),
        };
        Ok(())
    })
    .unwrap();
    let bytes = e.residency_gpu_bytes();
    let before = e.page_pool_fingerprint();
    let lane = e.eval_lane(first, &[177, 23]);
    submit(&mut e, [3, 1], 0.);
    let seq = loop {
        match e.poll(WorkBudget::UNLIMITED) {
            Action::GpuLayer(blob) => {
                let view = manifest_v4::decode(&blob).unwrap();
                let freed: Vec<_> = view
                    .commands
                    .iter()
                    .filter(|w| w[0] & 255 == OP_FREE_POOL)
                    .map(|w| w[0] >> 8)
                    .collect();
                assert_eq!(freed, [2], "only the unreferenced band is evicted");
                assert!(view.commands.iter().any(|w| w[0] & 255 == OP_MAP));
                break view.seq;
            }
            Action::Yield => {}
            a => panic!("{a:?}"),
        }
    };
    assert!(e.manifest_failed(seq));
    assert_eq!(e.page_pool_fingerprint(), before);
    assert_eq!(e.residency_gpu_bytes(), bytes);
    assert_eq!(e.eval_lane(first, &[177, 23]), lane);
    assert!(!e.manifest_failed(seq));
    submit(&mut e, [1, 2], 0.5);
    let mut layers = 0;
    let stats = net
        .drive(&mut e, |_, a| {
            match a {
                Action::GpuLayer(_) => layers += 1,
                a => panic!("resident inputs require no strips: {a:?}"),
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(
        (layers, stats.http_block_fetches, stats.blocks_fetched),
        (1, 0, 0)
    );
    assert_eq!(stats.histogram.unwrap().valid_count, 256 * 256);
    // The raw VM reads B08's mirror while B03 streams from a cold block cache.
    submit(&mut e, [3, 1], 0.);
    let mut strip_pools = BTreeSet::new();
    let stats = net
        .drive(&mut e, |e, a| {
            match a {
                Action::NativeBandStrip { pool, token, .. } => {
                    strip_pools.insert(pool);
                    e.release(token);
                }
                Action::GpuLayer(_) => {}
                a => panic!("{a:?}"),
            };
            Ok(())
        })
        .unwrap();
    assert_eq!(strip_pools, BTreeSet::from([3]));
    assert_eq!(stats.blocks_fetched, 4);
    assert_eq!(stats.histogram.unwrap().valid_count, 256 * 256);
}

#[test]
fn scalar_mosaic_gpu_expr_with_analytics_and_warm_formula_switch() {
    let make_band = |bbox: [f64; 4], value: fn(u32, u32) -> u16| {
        let spec = GeoTiffSpec {
            width: 256,
            height: 256,
            bands: 1,
            sample: GeoTiffSample::U16,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: None,
            bbox,
            epsg: 3857,
        };
        write_geotiff_with_options(
            &spec,
            GeoTiffWriteOptions {
                tile_size: Some(128),
                overviews: false,
                ..Default::default()
            },
            |buf| {
                for y in 0..256 {
                    for x in 0..256 {
                        buf.extend_from_slice(&value(x, y).to_le_bytes());
                    }
                }
            },
        )
        .to_vec()
    };
    let files = [
        (
            SourceId(1),
            make_band([0., 0., 256., 256.], |x, y| (x + y + 10) as u16),
        ),
        (
            SourceId(2),
            make_band([0., 0., 256., 256.], |x, _y| (2 * x + 30) as u16),
        ),
        (
            SourceId(3),
            make_band([128., 0., 384., 256.], |_x, y| (3 * y + 50) as u16),
        ),
        (
            SourceId(4),
            make_band([128., 0., 384., 256.], |x, y| (x + 2 * y + 70) as u16),
        ),
    ];
    let scenes = || {
        vec![
            rg_exec::MosaicScene {
                inputs: vec![
                    InputBinding::auto(SourceId(1), 0),
                    InputBinding::auto(SourceId(2), 0),
                ],
                bounds: Some([0., 0., 256., 256.]),
            },
            rg_exec::MosaicScene {
                inputs: vec![
                    InputBinding::auto(SourceId(3), 0),
                    InputBinding::auto(SourceId(4), 0),
                ],
                bounds: Some([128., 0., 384., 256.]),
            },
        ]
    };
    let cam = camera(192., 128., 384, 1.);
    let p1 = Program::compile(&Expr::norm_diff(Expr::band(0), Expr::band(1))).unwrap();
    let p2 = Program::compile(&Expr::norm_diff(
        Expr::band_scaled(0, 1., 50.),
        Expr::band(1),
    ))
    .unwrap();
    let hist_spec = Some((-1., 1., 16));

    let run =
        |gpu_expr: bool, page_size| {
            let mut e = Engine::new(Config {
                gpu_expr,
                page_size,
                retain_warm: false,
                ..Default::default()
            });
            e.set_ledger_residency(true);
            let mut net = SimNet::new(77, 64, 8192);
            for (id, file) in &files {
                e.register_source_index(*id, parse_cog(file).unwrap());
                net.add_source(*id, file.clone(), "mosaic");
            }
            e.submit_native_mosaic_with_sketch(
                scenes(),
                cam,
                p1.clone(),
                Default::default(),
                true,
                hist_spec,
            );
            let mut gpu_layers_1 = 0;
            let stats1 = net
                .drive(&mut e, |e, a| {
                    match a {
                        Action::GpuLayer(_) => gpu_layers_1 += 1,
                        Action::NativeView(_) => {
                            assert!(!gpu_expr, "expected GpuLayer, not NativeView")
                        }
                        Action::NativeBandStrip { token, .. }
                        | Action::NativeStrip { token, .. } => e.release(token),
                        a => panic!("{a:?}"),
                    }
                    Ok(())
                })
                .unwrap();

            // Warm formula switch on the same scenes and camera.
            e.submit_native_mosaic_with_sketch(
                scenes(),
                cam,
                p2.clone(),
                Default::default(),
                true,
                hist_spec,
            );
            let mut gpu_layers_2 = 0;
            let stats2 = net
                .drive(&mut e, |e, a| {
                    match a {
                        Action::GpuLayer(_) => gpu_layers_2 += 1,
                        Action::NativeView(_) => {
                            assert!(!gpu_expr, "expected GpuLayer, not NativeView")
                        }
                        Action::NativeBandStrip { .. } if gpu_expr => {
                            panic!("warm formula switch should not emit band strips")
                        }
                        Action::NativeBandStrip { token, .. }
                        | Action::NativeStrip { token, .. } => e.release(token),
                        a => panic!("{a:?}"),
                    }
                    Ok(())
                })
                .unwrap();
            (gpu_layers_1, stats1, gpu_layers_2, stats2)
        };

    let (_, ref1, _, ref2) = run(false, 128);
    // A warm 128-wide tile borrows one page or joins four runs per row.
    for page_size in [128, 32] {
        let (layers1, raw1, layers2, raw2) = run(true, page_size);
        assert_eq!((layers1, layers2), (1, 1));
        assert_eq!(raw1.histogram, ref1.histogram);
        assert_eq!(raw2.histogram, ref2.histogram);
        assert_eq!(
            raw2.histogram.as_ref().unwrap().sum.to_bits(),
            ref2.histogram.as_ref().unwrap().sum.to_bits()
        );
        assert!(raw2.sketch.is_some());
        assert_eq!(raw2.sketch, ref2.sketch);
        assert_eq!((raw2.http_block_fetches, raw2.blocks_fetched), (0, 0));
    }
}

#[test]
fn aliased_uint8_band_gpu_expr_warm_switch_histogram_parity() {
    let spec = GeoTiffSpec {
        width: 256,
        height: 256,
        bands: 1,
        sample: GeoTiffSample::U8,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        sample_format_tag: true,
        nodata: None,
        bbox: [0., 0., 256., 256.],
        epsg: 3857,
    };
    let file = write_geotiff_with_options(
        &spec,
        GeoTiffWriteOptions {
            tile_size: Some(128),
            overviews: false,
            ..Default::default()
        },
        |buf| {
            for y in 0..256 {
                for x in 0..256 {
                    buf.extend_from_slice(&[((x * 3 + y * 5) % 120 + 1) as u8]);
                }
            }
        },
    )
    .to_vec();
    let scenes = || {
        vec![rg_exec::MosaicScene {
            inputs: vec![
                InputBinding::auto(SourceId(1), 0),
                InputBinding::auto(SourceId(1), 0),
            ],
            bounds: Some([0., 0., 256., 256.]),
        }]
    };
    let cam = camera(128., 128., 256, 1.);
    let p_add = Program::compile(&Expr::add(Expr::band(0), Expr::band(1))).unwrap();
    let p_sub = Program::compile(&Expr::sub(Expr::band(0), Expr::band(1))).unwrap();
    let hist_spec = Some((-256., 512., 32));

    let run = |gpu_expr: bool| {
        let mut e = Engine::new(Config {
            gpu_expr,
            page_size: 128,
            retain_warm: false,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        let mut net = SimNet::new(91, 64, 8192);
        e.register_source_index(SourceId(1), parse_cog(&file).unwrap());
        net.add_source(SourceId(1), file.clone(), "aliased");

        e.submit_native_mosaic_with_sketch(
            scenes(),
            cam,
            p_add.clone(),
            Default::default(),
            true,
            hist_spec,
        );
        let stats1 = net
            .drive(&mut e, |e, a| {
                match a {
                    Action::GpuLayer(_) | Action::NativeView(_) => {}
                    Action::NativeBandStrip { token, .. } | Action::NativeStrip { token, .. } => {
                        e.release(token)
                    }
                    a => panic!("{a:?}"),
                }
                Ok(())
            })
            .unwrap();

        e.submit_native_mosaic_with_sketch(
            scenes(),
            cam,
            p_sub.clone(),
            Default::default(),
            true,
            hist_spec,
        );
        let stats2 = net
            .drive(&mut e, |e, a| {
                match a {
                    Action::GpuLayer(_) | Action::NativeView(_) => {}
                    Action::NativeBandStrip { .. } if gpu_expr => {
                        panic!("warm formula switch should not emit band strips")
                    }
                    Action::NativeBandStrip { token, .. } | Action::NativeStrip { token, .. } => {
                        e.release(token)
                    }
                    a => panic!("{a:?}"),
                }
                Ok(())
            })
            .unwrap();
        (stats1, stats2)
    };

    let (ref1, ref2) = run(false);
    let (raw1, raw2) = run(true);
    assert_eq!(raw1.histogram, ref1.histogram);
    assert_eq!(raw2.histogram, ref2.histogram);
    assert_eq!((raw2.http_block_fetches, raw2.blocks_fetched), (0, 0));
}

#[test]
fn warm_count_composite_with_duplicate_stack_entries_preserves_multiplicity() {
    let file = make_cog(256, 128, false, |x, y| ((x + y) % 100 + 1) as u16);
    let cam = camera(128., 128., 256, 1.);
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let scene = rg_exec::MosaicScene {
        inputs: vec![InputBinding::auto(SourceId(1), 0)],
        bounds: Some([0., 0., 256., 256.]),
    };

    let mut e = Engine::new(Config {
        gpu_expr: false,
        page_size: 128,
        ..Default::default()
    });
    e.set_ledger_residency(true);
    e.set_stack_limit(16);
    let mut net = SimNet::new(93, 64, 8192);
    e.register_source_index(SourceId(1), parse_cog(&file).unwrap());
    net.add_source(SourceId(1), file.clone(), "dup");

    // Warm the mosaic residency ledger with a single scene.
    e.submit_native_mosaic_with_sketch(
        vec![scene.clone()],
        cam,
        prog.clone(),
        Default::default(),
        true,
        None,
    );
    net.drive(&mut e, |e, a| {
        if let Action::NativeStrip { token, .. } = a {
            e.release(token);
        }
        Ok(())
    })
    .unwrap();

    // Submit a Count composite with two identical (source, band) stack entries.
    e.submit_composite(
        vec![scene.clone(), scene.clone()],
        cam,
        prog.clone(),
        rg_exec::CompositeOp::Count,
        false,
        false,
        None,
    );
    let mut manifests = 0;
    net.drive(&mut e, |e, a| {
        match a {
            Action::NativeView(blob) => {
                manifests += 1;
                let view = manifest_v4::decode(&blob).expect("well-formed Manifest v4");
                assert!(view.stack.is_some());
                assert_eq!(view.scenes.len(), 2);
            }
            Action::NativeStrip { token, .. } | Action::Emit { token, .. } => e.release(token),
            Action::PlannedGeometry(_) | Action::ProvisionalStretch { .. } => {}
            a => panic!("{a:?}"),
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(manifests, 1);
    let readout = e
        .inspect_point_3857(64.5, 64.5)
        .expect("two-entry duplicate Count readout");
    assert!(readout.valid);
    assert_eq!(readout.value, 2.0);

    // The worker drops the previous view on the first viewport patch.
    e.submit_composite(
        vec![scene.clone(), scene.clone()],
        cam,
        prog.clone(),
        rg_exec::CompositeOp::Count,
        true,
        false,
        None,
    );
    let mut cleared = false;
    net.drive(&mut e, |e, a| {
        if let Action::Emit { token, .. } = a {
            if !cleared {
                e.clear_native_residency();
                assert_eq!(e.take_residency_cancellation(), None);
                cleared = true;
            }
            e.release(token);
        }
        Ok(())
    })
    .unwrap();
    assert!(cleared);
}

#[test]
fn duplicate_scene_slot_formula_switch_matches_evaluated_histogram() {
    let file = make_cog(128, 64, false, |x, y| ((x + y) % 50 + 1) as u16);
    let cam = camera(64., 64., 128, 1.);
    let p_b0 = Program::compile(&Expr::band(0)).unwrap();
    let p_add = Program::compile(&Expr::add(Expr::band(0), Expr::band(1))).unwrap();
    let p_inc = Program::compile(&Expr::add(Expr::band(0), Expr::constant(1.0))).unwrap();
    let hist_spec = Some((0.0, 200.0, 32));
    let scenes = || {
        vec![rg_exec::MosaicScene {
            inputs: vec![
                InputBinding::auto(SourceId(1), 0),
                InputBinding::auto(SourceId(1), 0),
            ],
            bounds: Some([0., 0., 128., 128.]),
        }]
    };

    let run = |gpu_expr| {
        let mut e = Engine::new(Config {
            gpu_expr,
            page_size: 64,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        let mut net = SimNet::new(94, 64, 8192);
        e.register_source_index(SourceId(1), parse_cog(&file).unwrap());
        net.add_source(SourceId(1), file.clone(), "dup-slot");

        let mut drive = |e: &mut Engine, prog: Program| {
            e.submit_native_mosaic_with_sketch(
                scenes(),
                cam,
                prog,
                Default::default(),
                true,
                hist_spec,
            );
            net.drive(e, |e, a| {
                match a {
                    Action::GpuLayer(_) | Action::NativeView(_) => {}
                    Action::NativeBandStrip { token, .. } | Action::NativeStrip { token, .. } => {
                        e.release(token)
                    }
                    a => panic!("{a:?}"),
                }
                Ok(())
            })
            .unwrap()
        };

        let s1 = drive(&mut e, p_b0.clone());
        let s2 = drive(&mut e, p_add.clone());
        let s3 = drive(&mut e, p_inc.clone());
        (s1.histogram, s2.histogram, s3.histogram)
    };

    let (ref1, ref2, ref3) = run(false);
    let (raw1, raw2, raw3) = run(true);
    assert_eq!(raw1, ref1);
    assert_eq!(raw2, ref2);
    assert_eq!(raw3, ref3);
}

#[test]
fn replacing_retained_source_preserves_active_mirrors() {
    let mut e = Engine::new(Config {
        gpu_expr: true,
        page_size: 64,
        ..Default::default()
    });
    e.set_ledger_residency(true);
    let mut net = SimNet::new(98, 64, 8192);
    let file = make_cog(128, 64, false, |_, _| 7);
    let cam = camera(64., 64., 128, 1.);
    for id in [SourceId(1), SourceId(2)] {
        e.register_source_index(id, parse_cog(&file).unwrap());
        net.add_source(id, file.clone(), "warm");
        e.submit_native_camera(
            vec![InputBinding::auto(id, 0)],
            cam,
            Program::compile(&Expr::band(0)).unwrap(),
            vec![],
        );
        net.drive(&mut e, |e, a| {
            if let Action::NativeBandStrip { token, .. } = a {
                e.release(token);
            }
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(e.band_pool_stats().count(), 2);
    let q = e.submit_native_camera_with_sketch(
        vec![InputBinding::auto(SourceId(2), 0)],
        cam,
        Program::compile(&Expr::band_scaled(0, 1., 1.)).unwrap(),
        vec![],
        Some((0., 16., 16)),
    );
    let mut replaced = false;
    let stats = net
        .drive(&mut e, |e, a| {
            assert!(matches!(a, Action::GpuLayer(_)));
            let before = e.resident_lane(q, 0, 0, 0, 0).unwrap();
            e.register_source_index(SourceId(1), parse_cog(&file).unwrap());
            assert_eq!(e.resident_lane(q, 0, 0, 0, 0), Some(before));
            replaced = true;
            Ok(())
        })
        .unwrap();
    assert!(replaced);
    assert_eq!(stats.histogram.unwrap().valid_count, 128 * 128);
}

#[test]
fn raw_mosaic_prunes_only_with_dynamic_coverage() {
    let render = |dynamic_coverage| {
        let mut e = Engine::new(Config {
            gpu_expr: true,
            dynamic_coverage,
            page_size: 16,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        e.set_lut_opaque(true);
        let mut net = SimNet::new(97, 64, 8192);
        let scenes: Vec<_> = (1..=2)
            .map(|i| {
                let id = SourceId(i);
                let file = make_cog(96, 16, false, |x, y| (100 * i + x + y) as u16);
                e.register_source_index(id, parse_cog(&file).unwrap());
                net.add_source(id, file, "raw");
                rg_exec::MosaicScene {
                    inputs: vec![InputBinding::auto(id, 0)],
                    bounds: None,
                }
            })
            .collect();
        let cam = camera(48., 48., 96, 1.);
        let program = Program::compile(&Expr::band(0)).unwrap();
        // Warm just the opaque upper scene, then introduce a cold lower one.
        e.submit_native_mosaic(
            vec![scenes[1].clone()],
            cam,
            program.clone(),
            Default::default(),
        );
        let mut drive = |e: &mut Engine| {
            let mut strips = 0;
            let stats = net
                .drive(e, |e, action| {
                    match action {
                        Action::GpuLayer(_) => {}
                        Action::NativeBandStrip { token, .. } => {
                            strips += 1;
                            e.release(token);
                        }
                        other => panic!("{other:?}"),
                    }
                    Ok(())
                })
                .unwrap();
            (strips, stats)
        };
        assert!(drive(&mut e).0 > 0);
        let q = e.submit_native_mosaic_with_pixels(
            scenes,
            cam,
            program,
            Default::default(),
            rg_exec::ResidentPixels {
                bilinear: false,
                ..Default::default()
            },
            true,
            Some((0., 400., 40)),
        );
        let (strips, stats) = drive(&mut e);
        let pixels: Vec<_> = (0..96 * 96)
            .map(|i| e.resident_lane(q, 1, 0, i % 96, i / 96).unwrap())
            .collect();
        let hist = stats.histogram.unwrap();
        assert_eq!(hist.valid_count, 96 * 96);
        (strips, pixels, hist)
    };
    let (all, pixels, hist) = render(false);
    let (pruned, visible, actual) = render(true);
    assert_eq!((all, pruned), (36, 0), "six by six cold lower tiles");
    assert_eq!(visible, pixels);
    assert_eq!(actual, hist);
}

#[test]
fn clear_native_residency_after_gpu_layer_does_not_poison_histogram_cache() {
    let file = make_cog(128, 64, false, |x, y| ((x + y) % 50 + 1) as u16);
    let cam = camera(64., 64., 128, 1.);
    let p_b0 = Program::compile(&Expr::band(0)).unwrap();
    let p_inc = Program::compile(&Expr::add(Expr::band(0), Expr::constant(1.0))).unwrap();
    let hist_spec = Some((0.0, 200.0, 32));
    let inputs = vec![InputBinding::auto(SourceId(1), 0)];

    // Reference healthy histogram for b0 + 1.
    let expected = {
        let mut e = Engine::new(Config {
            gpu_expr: false,
            page_size: 64,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        let mut net = SimNet::new(95, 64, 8192);
        e.register_source_index(SourceId(1), parse_cog(&file).unwrap());
        net.add_source(SourceId(1), file.clone(), "clear-ref");
        e.submit_native_camera_with_sketch(
            inputs.clone(),
            cam,
            p_inc.clone(),
            Vec::new(),
            hist_spec,
        );
        net.drive(&mut e, |e, a| {
            if let Action::NativeStrip { token, .. } = a {
                e.release(token);
            }
            Ok(())
        })
        .unwrap()
        .histogram
        .unwrap()
    };
    assert_eq!(expected.valid_count, 128 * 128);

    // 1. Warm b0 in raw GPU band pool.
    let mut e = Engine::new(Config {
        gpu_expr: true,
        page_size: 64,
        ..Default::default()
    });
    e.set_ledger_residency(true);
    let mut net = SimNet::new(96, 64, 8192);
    e.register_source_index(SourceId(1), parse_cog(&file).unwrap());
    net.add_source(SourceId(1), file.clone(), "clear-gpu");
    e.submit_native_camera_with_sketch(
        inputs.clone(),
        cam,
        p_b0,
        Vec::new(),
        hist_spec,
    );
    net.drive(&mut e, |e, a| {
        if let Action::NativeBandStrip { token, .. } | Action::NativeStrip { token, .. } = a {
            e.release(token);
        }
        Ok(())
    })
    .unwrap();

    // 2. Only a destructive change after GpuLayer delivery cancels the owner.
    for change_paging in [false, true] {
        let q = e.submit_native_camera_with_sketch(
            inputs.clone(),
            cam,
            p_inc.clone(),
            Vec::new(),
            hist_spec,
        );
        loop {
            match e.poll(WorkBudget::UNLIMITED) {
                Action::GpuLayer(_) => break,
                Action::Yield => {}
                other => panic!("{other:?}"),
            }
        }
        e.set_paged_native(true, 64);
        assert_eq!(e.take_residency_cancellation(), None);
        if change_paging {
            e.set_paged_native(true, 32);
        } else {
            e.clear_native_residency();
        }
        assert_eq!(e.take_residency_cancellation(), Some(q));
        assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Idle));
    }

    // 3. Submit the exact same b0 + 1 again: must NOT return a cached 0-count histogram!
    e.submit_native_camera_with_sketch(inputs, cam, p_inc, Vec::new(), hist_spec);
    let stats3 = net
        .drive(&mut e, |e, a| {
            if let Action::NativeBandStrip { token, .. } | Action::NativeStrip { token, .. } = a {
                e.release(token);
            }
            Ok(())
        })
        .unwrap();
    let hist3 = stats3.histogram.unwrap();
    assert_eq!(hist3.valid_count, expected.valid_count);
    assert_eq!(hist3, expected);
}

#[test]
fn shrinking_arena_budget_below_block_size_fails_instead_of_idling() {
    let file = make_cog(128, 64, false, |x, y| ((x + y) % 50 + 1) as u16);
    let cam = camera(64., 64., 128, 1.);
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let mut e = Engine::new(Config {
        arena_bytes: 8 << 20,
        gpu_expr: false,
        page_size: 64,
        ..Default::default()
    });
    e.set_ledger_residency(true);
    e.register_source_index(SourceId(1), parse_cog(&file).unwrap());
    e.submit_native_camera(
        vec![InputBinding::auto(SourceId(1), 0)],
        cam,
        prog,
        Vec::new(),
    );

    // Advance until the NativeView manifest is delivered.
    let mut got_manifest = false;
    for _ in 0..256 {
        match e.poll(WorkBudget::UNLIMITED) {
            Action::NativeView(_) => {
                got_manifest = true;
                break;
            }
            Action::Yield => {}
            other => panic!("unexpected action before manifest: {other:?}"),
        }
    }
    assert!(got_manifest, "expected NativeView manifest");

    // Shrink arena budget below a single block's storage size.
    assert!(e.try_set_budget(512, 16).is_ok());

    // Subsequent poll must fail with BudgetInfeasible instead of returning Idle forever.
    let mut failed = None;
    for _ in 0..64 {
        match e.poll(WorkBudget::UNLIMITED) {
            Action::Failed { err, .. } => {
                failed = Some(err);
                break;
            }
            Action::Yield => {}
            Action::Idle => panic!("engine returned Idle instead of Action::Failed"),
            other => panic!("unexpected action after budget shrink: {other:?}"),
        }
    }
    assert!(
        matches!(
            failed,
            Some(rg_exec::ExecError::Plan(rg_plan::PlanError::BudgetInfeasible { .. }))
        ),
        "expected BudgetInfeasible failure, got {failed:?}"
    );
}

#[test]
fn band_pools_preserve_residency_across_scene_count_whipsaw_and_warm_toggle() {
    let make_band = |bbox: [f64; 4], seed: u16| {
        let spec = GeoTiffSpec {
            width: 512,
            height: 512,
            bands: 1,
            sample: GeoTiffSample::U16,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: None,
            bbox,
            epsg: 3857,
        };
        write_geotiff_with_options(
            &spec,
            GeoTiffWriteOptions {
                tile_size: Some(256),
                overviews: true,
                ..Default::default()
            },
            |buf| {
                for i in 0..(512 * 512) {
                    let v = ((i as u16).wrapping_add(seed) % 500) + 1;
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            },
        )
        .to_vec()
    };

    let mut e = Engine::new(Config {
        gpu_expr: true,
        page_size: 256,
        retain_warm: true,
        ..Default::default()
    });
    e.set_ledger_residency(true);
    // Tight cap: holds ~18 two-band pools (~5-6 slots each + tables) with 20% warm headroom,
    // but would overflow if zooming 8->2 regrew active pools 4x.
    let cap: u64 = 16 * MIB;
    e.set_native_residency_cap(cap);
    let mut net = SimNet::new(125, 64, 8192);
    let mut scenes = Vec::new();
    for s in 0..9u32 {
        let x0 = f64::from(s) * 64.0;
        let bbox = [x0, 0.0, x0 + 512.0, 512.0];
        let red = SourceId(1 + s * 2);
        let nir = SourceId(2 + s * 2);
        for (id, seed) in [(red, (s * 17) as u16), (nir, (s * 31 + 5) as u16)] {
            let file = make_band(bbox, seed);
            e.register_source_index(id, parse_cog(&file).unwrap());
            net.add_source(id, file, "s2");
        }
        scenes.push(rg_exec::MosaicScene {
            inputs: vec![InputBinding::auto(red, 0), InputBinding::auto(nir, 0)],
            bounds: Some(bbox),
        });
    }
    let prog = Program::compile(&Expr::norm_diff(Expr::band(1), Expr::band(0))).unwrap();
    let run = |e: &mut Engine, net: &mut SimNet, indices: &[usize], cam: rg_exec::Camera3857| {
        let pick: Vec<_> = indices.iter().map(|&i| scenes[i].clone()).collect();
        e.submit_native_mosaic_with_sketch(pick, cam, prog.clone(), Default::default(), false, None);
        let (mut pools, mut frees, mut strips) = (0usize, 0usize, 0usize);
        let stats = net
            .drive(e, |e, a| {
                match a {
                    Action::GpuLayer(blob) => {
                        let d = manifest_v4::decode(&blob).unwrap();
                        pools += d.commands.iter().filter(|w| w[0] & 255 == OP_POOL).count();
                        frees += d
                            .commands
                            .iter()
                            .filter(|w| w[0] & 255 == OP_FREE_POOL)
                            .count();
                    }
                    Action::NativeBandStrip { token, .. } => {
                        strips += 1;
                        e.release(token);
                    }
                    a => panic!("unexpected action: {a:?}"),
                }
                Ok(())
            })
            .unwrap();
        assert!(
            e.residency_gpu_bytes() <= cap,
            "residency {} exceeded cap {cap}",
            e.residency_gpu_bytes()
        );
        (pools, frees, strips, stats.http_block_fetches)
    };

    let wide = camera(512.0, 256.0, 512, 2.0);
    let zoomed = camera(256.0, 256.0, 256, 1.0);

    // 1. Cold 8-scene load: allocates 16 band pools.
    let (pools, frees, strips, _) = run(&mut e, &mut net, &[0, 1, 2, 3, 4, 5, 6, 7], wide);
    assert_eq!((pools, frees), (16, 0));
    assert!(strips > 0);

    // 2. Zoom in 8 -> 2 scenes: 0 OP_POOL wipes, 0 OP_FREE_POOL evictions.
    let (pools, frees, _, _) = run(&mut e, &mut net, &[0, 1], zoomed);
    assert_eq!((pools, frees), (0, 0), "8->2 must not regrow/wipe or evict warm pools");

    // 3. Zoom back out 2 -> 8 scenes: 0 OP_POOL wipes, 0 OP_FREE_POOL, 0 strips, 0 HTTP fetches.
    let (pools, frees, strips, gets) = run(&mut e, &mut net, &[0, 1, 2, 3, 4, 5, 6, 7], wide);
    assert_eq!(
        (pools, frees, strips, gets),
        (0, 0, 0, 0),
        "2->8 must reuse all resident scenes without re-streaming"
    );

    // 4. Alternating 9th scene enters (scene 7 leaves, scene 8 enters): only 2 new pools, 0 evictions.
    let (pools, frees, _, _) = run(&mut e, &mut net, &[0, 1, 2, 3, 4, 5, 6, 8], wide);
    assert_eq!(
        (pools, frees),
        (2, 0),
        "warm headroom must hold the 8th scene while the 9th scene allocates"
    );

    // 5. Toggle back to original 8 scenes: 0 OP_POOL, 0 OP_FREE_POOL, 0 strips, 0 HTTP fetches.
    let (pools, frees, strips, gets) = run(&mut e, &mut net, &[0, 1, 2, 3, 4, 5, 6, 7], wide);
    assert_eq!(
        (pools, frees, strips, gets),
        (0, 0, 0, 0),
        "toggling back must hit warm scene without ping-pong"
    );

    // 6. Cold 2 -> 8 under tight cap: gracefully shrinks oversized pools instead of overflowing.
    let mut tight = Engine::new(Config {
        gpu_expr: true,
        page_size: 256,
        retain_warm: true,
        ..Default::default()
    });
    tight.set_ledger_residency(true);
    let tight_cap: u64 = 5 * MIB;
    tight.set_native_residency_cap(tight_cap);
    for s in 0..8u32 {
        let x0 = f64::from(s) * 64.0;
        let bbox = [x0, 0.0, x0 + 512.0, 512.0];
        for (id, seed) in [(SourceId(1 + s * 2), (s * 17) as u16), (SourceId(2 + s * 2), (s * 31 + 5) as u16)] {
            let file = make_band(bbox, seed);
            tight.register_source_index(id, parse_cog(&file).unwrap());
        }
    }
    let pick2: Vec<_> = [0, 1].iter().map(|&i| scenes[i].clone()).collect();
    tight.submit_native_mosaic_with_sketch(pick2, zoomed, prog.clone(), Default::default(), false, None);
    net.drive(&mut tight, |e, a| {
        if let Action::NativeBandStrip { token, .. } = a {
            e.release(token);
        }
        Ok(())
    })
    .unwrap();
    assert!(tight.residency_gpu_bytes() <= tight_cap);
    let pick8: Vec<_> = (0..8).map(|i| scenes[i].clone()).collect();
    tight.submit_native_mosaic_with_sketch(pick8, wide, prog, Default::default(), false, None);
    net.drive(&mut tight, |e, a| {
        if let Action::NativeBandStrip { token, .. } = a {
            e.release(token);
        }
        Ok(())
    })
    .unwrap();
    assert!(tight.residency_gpu_bytes() <= tight_cap);
}

#[test]
fn band_pool_single_scene_regrows_when_cap_rises() {
    let file = make_cog(512, 128, true, |x, y| ((x + y) % 400 + 1) as u16);
    let mut e = Engine::new(Config {
        gpu_expr: true,
        page_size: 128,
        ..Default::default()
    });
    e.set_ledger_residency(true);
    let mut net = SimNet::new(126, 64, 8192);
    e.register_source_index(SourceId(1), parse_cog(&file).unwrap());
    net.add_source(SourceId(1), file, "single");
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let cam = camera(256.0, 256.0, 512, 1.0);

    // Start under a tight cap that fits only a few pages (< 16 pages of the 512x512 level).
    e.set_native_residency_cap(200 * 1024);
    e.submit_native_camera(vec![InputBinding::auto(SourceId(1), 0)], cam, prog.clone(), vec![]);
    net.drive(&mut e, |e, a| {
        if let Action::NativeBandStrip { token, .. } = a {
            e.release(token);
        }
        Ok(())
    })
    .unwrap();
    let small_bytes = e.residency_gpu_bytes();

    // Raise the cap: a non-mosaic single-scene band pool must be allowed to regrow.
    e.set_native_residency_cap(4 * MIB);
    e.submit_native_camera(vec![InputBinding::auto(SourceId(1), 0)], cam, prog, vec![]);
    let mut regrew = false;
    net.drive(&mut e, |e, a| {
        match a {
            Action::GpuLayer(blob) => {
                let d = manifest_v4::decode(&blob).unwrap();
                regrew |= d.commands.iter().any(|w| w[0] & 255 == OP_POOL);
            }
            Action::NativeBandStrip { token, .. } => e.release(token),
            _ => {}
        }
        Ok(())
    })
    .unwrap();
    assert!(regrew, "single-scene band pool should regrow when cap rises");
    assert!(
        e.residency_gpu_bytes() > small_bytes,
        "regrown pool ({}) must exceed small pool ({small_bytes})",
        e.residency_gpu_bytes()
    );
}

#[test]
fn mosaic_band_headroom_and_zoom_recovery() {
    // An 8x8 base level plus overviews. Scale the page size down so the
    // 64-scene case can exercise the same slot pressure with small fixtures.
    let file = cog(512, 64);
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let wide = camera(256., 256., 64, 8.);
    let near = camera(256., 256., 192, 1.);
    let exercise = |count: u32, narrow: u32, cap: u64, initial: u32| {
        let mut e = Engine::new(Config {
            gpu_expr: true,
            page_size: 64,
            retain_warm: true,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        e.set_native_residency_cap(cap);
        let mut net = SimNet::new(125, 64, 8192);
        let scenes: Vec<_> = (1..=count)
            .map(|i| {
                let id = SourceId(i);
                e.register_source_index(id, parse_cog(&file).unwrap());
                net.add_source(id, file.clone(), "zoom");
                rg_exec::MosaicScene {
                    inputs: vec![InputBinding::auto(id, 0)],
                    bounds: Some([0., 0., 512., 512.]),
                }
            })
            .collect();
        let mut run = |e: &mut Engine, n: u32, cam| {
            e.submit_native_mosaic_with_sketch(
                scenes[..n as usize].to_vec(),
                cam,
                prog.clone(),
                Default::default(),
                false,
                None,
            );
            let mut pools = 0;
            net.drive(e, |e, a| {
                match a {
                    Action::GpuLayer(blob) => {
                        for w in manifest_v4::decode(&blob).unwrap().commands {
                            match w[0] & 255 {
                                OP_POOL => pools += 1,
                                OP_FREE_POOL => panic!("lost a warm pool"),
                                _ => {}
                            }
                        }
                    }
                    Action::NativeBandStrip { token, .. } => e.release(token),
                    other => panic!("unexpected action {other:?}"),
                }
                Ok(())
            })
            .unwrap();
            assert!(e.residency_gpu_bytes() <= cap);
            let mut stats: Vec<_> = e
                .band_pool_stats()
                .map(|s| (s.pool.unwrap().slots(), s.mapped))
                .collect();
            stats.sort_unstable();
            (pools, stats)
        };
        let (cold, stats) = run(&mut e, count, wide);
        assert_eq!(cold, count);
        assert_eq!(stats.len(), count as usize);
        assert!(stats.iter().all(|s| s.0 == initial), "{stats:?}");
        let (growth, detail) = run(&mut e, narrow, near);
        assert_eq!(growth, if initial < 32 { narrow } else { 0 });
        let fine = &detail[(count - narrow) as usize..];
        // The 4x4 fine pages plus the root must all be mapped.
        assert!(
            fine.iter()
                .all(|&(slots, mapped)| slots == 32 && mapped == 17),
            "{fine:?}"
        );
        assert_eq!(run(&mut e, count, wide).0, 0);
        assert_eq!(run(&mut e, narrow, near), (0, detail));

        // A cold full-resolution view needs more than the zoom reserve.
        e.clear_native_residency();
        let (fresh, full) = run(&mut e, narrow, camera(256., 256., 512, 1.));
        assert_eq!(fresh, narrow);
        // 64 fine pages, one root and four spare slots.
        assert_eq!(full, vec![(69, 65); narrow as usize]);
    };
    exercise(12, 2, 512 * MIB, 32);
    exercise(64, 4, 4 * MIB, 6);
}

#[test]
fn mosaic_zoom_in_regrowth_preserves_warm_pools_under_tight_cap() {
    // Regression test for #125 under a tight cap: when 8->9 scenes already
    // occupy nearly the full budget with healthy (>8 slot) pools, zooming into
    // 2 scenes must NOT unpin/regrow them at the expense of evicting warm
    // off-screen pools.
    let file = cog(512, 64);
    let prog = Program::compile(&Expr::band(0)).unwrap();
    let mid = camera(256., 256., 128, 2.);
    let full = camera(256., 256., 512, 1.); // wants 65 pages > existing 16-24 slots
    // 9 scenes x ~10-12 slots x 8 KiB + fixed/tables ≈ 850 KiB cap
    let cap = 1024 * 1024;
    let mut e = Engine::new(Config {
        gpu_expr: true,
        page_size: 64,
        retain_warm: true,
        ..Default::default()
    });
    e.set_ledger_residency(true);
    e.set_native_residency_cap(cap);
    let mut net = SimNet::new(125, 64, 8192);
    let scenes: Vec<_> = (1..=9)
        .map(|i| {
            let id = SourceId(i);
            e.register_source_index(id, parse_cog(&file).unwrap());
            net.add_source(id, file.clone(), "tight");
            rg_exec::MosaicScene {
                inputs: vec![InputBinding::auto(id, 0)],
                bounds: Some([0., 0., 512., 512.]),
            }
        })
        .collect();
    let mut run = |e: &mut Engine, n: usize, cam| {
        e.submit_native_mosaic_with_sketch(
            scenes[..n].to_vec(),
            cam,
            prog.clone(),
            Default::default(),
            false,
            None,
        );
        let (mut pools, mut freed) = (0u32, 0u32);
        net.drive(e, |e, a| {
            match a {
                Action::GpuLayer(blob) => {
                    for w in manifest_v4::decode(&blob).unwrap().commands {
                        match w[0] & 255 {
                            OP_POOL => pools += 1,
                            OP_FREE_POOL => freed += 1,
                            _ => {}
                        }
                    }
                }
                Action::NativeBandStrip { token, .. } => e.release(token),
                other => panic!("unexpected action {other:?}"),
            }
            Ok(())
        })
        .unwrap();
        assert!(e.residency_gpu_bytes() <= cap);
        (pools, freed)
    };
    let (p0, f0) = run(&mut e, 8, mid);
    assert_eq!((p0, f0), (8, 0));
    let (p1, f1) = run(&mut e, 9, mid);
    assert_eq!((p1, f1), (1, 0));
    // Zooming into 2 scenes with high demand must not evict warm pools.
    let (_p2, f2) = run(&mut e, 2, full);
    assert_eq!(f2, 0, "zoom-in regrowth must not evict warm pools");
    // Zooming back out to 9 scenes and cycling again must emit zero pool wipes.
    assert_eq!(run(&mut e, 9, mid), (0, 0));
    assert_eq!(run(&mut e, 2, full), (0, 0));
    assert_eq!(run(&mut e, 9, mid), (0, 0));
}

/// GPU storage a host holds for a view: band pools by id, and the mesh of each scene by
/// `(group, index, key)`.
#[derive(Clone, Default)]
struct Held {
    pools: BTreeMap<u32, u64>,
    meshes: BTreeMap<(u32, u32, u32), u64>,
}

impl Held {
    fn bytes(&self) -> u64 {
        self.pools.values().chain(self.meshes.values()).sum()
    }

    /// Replay a manifest in wire order, as `_installV4` does. Returns the running peak and
    /// how many pools it already held were rebuilt.
    fn replay(&mut self, blob: &[u8]) -> (u64, usize) {
        let d = manifest_v4::decode(blob).unwrap();
        let next: BTreeMap<_, _> = d
            .scenes
            .iter()
            .map(|s| {
                let size = (s.vertices.len() as u64, s.indices.len() as u64);
                ((s.group, s.index, s.key), scene_bytes(size))
            })
            .collect();
        let before = self.pools.clone();
        let mut peak = self.bytes();
        let mut rebuilt = 0;
        for [op, a, b, c, d] in d.commands {
            let id = op >> 8;
            match op & 255 {
                OP_FREE_POOL => {
                    assert!(self.pools.remove(&id).is_some(), "free of absent pool {id}");
                }
                OP_POOL => {
                    assert_eq!(a >> 16, 3, "R16UI");
                    let side = 1u64 << ((a & 255) + (a >> 8 & 255));
                    let table = PageTableGeometry {
                        side_log2: c as u8,
                        cols_log2: (c >> 16) as u8,
                        rows: d as u16,
                    };
                    // The first POOL frees every mesh the scenes do not reuse, and each
                    // deletes only its own old storage.
                    self.meshes.retain(|key, _| next.contains_key(key));
                    let bytes = u64::from(b) * side * side * 2 + table.bytes();
                    self.pools.insert(id, bytes);
                    rebuilt += usize::from(before.contains_key(&id));
                    peak = peak.max(self.bytes());
                }
                _ => assert!(self.pools.contains_key(&id), "command for absent pool {id}"),
            }
        }
        self.meshes = next;
        (peak.max(self.bytes()), rebuilt)
    }
}

#[test]
fn band_pool_rebuilds_never_exceed_the_cap_mid_manifest() {
    let plain = cog(512, 64);
    let engine = |file: &[u8], page_size: u32, cap: u64, sources: u32| {
        let mut e = Engine::new(Config {
            gpu_expr: true,
            page_size,
            retain_warm: true,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        e.set_native_residency_cap(cap);
        let mut net = SimNet::new(131, 64, 8192);
        for id in (1..=sources).map(SourceId) {
            e.register_source_index(id, parse_cog(file).unwrap());
            net.add_source(id, file.to_vec(), "peak");
        }
        (e, net)
    };
    // Drive the submitted view. The peak includes the fixed bytes.
    let drive = |e: &mut Engine, net: &mut SimNet, held: &mut Held| {
        let mut seen = (0, 0);
        net.drive(e, |e, a| {
            match a {
                Action::GpuLayer(blob) => {
                    let (peak, rebuilt) = held.replay(&blob);
                    let fixed = e.residency_gpu_bytes() - held.bytes();
                    seen = (seen.0.max(peak + fixed), seen.1 + rebuilt);
                }
                Action::NativeBandStrip { token, .. } => e.release(token),
                other => panic!("unexpected action {other:?}"),
            }
            Ok(())
        })
        .unwrap();
        seen
    };
    let full = camera(256., 256., 512, 1.);
    let band = |id| InputBinding::auto(SourceId(id), 0);
    let one = Program::compile(&Expr::band(0)).unwrap();

    // Source 1 alone takes the whole cap, then shares it with source 2.
    let cap = 512 * 1024;
    let two = Program::compile(&Expr::norm_diff(Expr::band(0), Expr::band(1))).unwrap();
    for order in [[1, 2], [2, 1]] {
        let (mut e, mut net) = engine(&plain, 64, cap, 2);
        let mut held = Held::default();
        e.submit_native_camera(vec![band(1)], full, one.clone(), vec![]);
        assert_eq!(drive(&mut e, &mut net, &mut held).1, 0);
        e.submit_native_camera(order.map(band).to_vec(), full, two.clone(), vec![]);
        let (peak, rebuilt) = drive(&mut e, &mut net, &mut held);
        assert_eq!((held.pools.len(), rebuilt), (2, 1), "{order:?}");
        assert!(peak <= cap, "{order:?}: peak {peak} over cap {cap}");
    }

    // The leaving mesh is larger than the entering one and the slack the new pools leave.
    let geographic = make_cog_at(128, 64, false, [0., 38., 32., 70.], 4326, |x, _| x as u16 + 1);
    let view = |size, bounds| Camera3857 {
        bounds,
        width: size,
        height: size,
    };
    let (fixed, cap) = (42_752, 98_752);
    for order in [[1, 2], [2, 1]] {
        let (mut e, mut net) = engine(&geographic, 32, cap, 2);
        e.set_native_fixed_gpu_bytes(fixed);
        let mut held = Held::default();
        let wide = view(64, [500_000., 7_000_000., 2_900_000., 10_500_000.]);
        e.submit_native_camera(vec![band(1)], wide, one.clone(), vec![]);
        drive(&mut e, &mut net, &mut held);
        let old = held.meshes.values().sum::<u64>();
        let near = view(16, [100_000., 5_100_000., 1_100_000., 6_100_000.]);
        e.submit_native_camera(order.map(band).to_vec(), near, two.clone(), vec![]);
        let (peak, rebuilt) = drive(&mut e, &mut net, &mut held);
        assert_eq!((held.pools.len(), rebuilt), (2, 1), "{order:?}");
        assert!(held.meshes.values().sum::<u64>() < old);
        assert!(peak <= cap, "mesh {order:?}: peak {peak} over cap {cap}");
    }

    // A mosaic pins its pools until the entering scenes need their bytes.
    let cap = 1024 * 1024;
    let (mut e, mut net) = engine(&plain, 64, cap, 12);
    let mut held = Held::default();
    let mut mosaic = |ids: &[u32]| {
        let scenes = ids
            .iter()
            .map(|&id| rg_exec::MosaicScene {
                inputs: vec![band(id)],
                bounds: Some([0., 0., 512., 512.]),
            })
            .collect();
        e.submit_native_mosaic_with_sketch(
            scenes,
            full,
            one.clone(),
            Default::default(),
            false,
            None,
        );
        drive(&mut e, &mut net, &mut held)
    };
    assert_eq!(mosaic(&[1, 2]).1, 0);
    // The planner takes the last scene first, so the old pools come last.
    let (peak, rebuilt) = mosaic(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    assert!(rebuilt > 0, "no pinned pool was dropped");
    assert!(peak <= cap, "mosaic: peak {peak} over cap {cap}");
}

/// A view evaluated in the core, on each path that plans the shared page pool.
#[derive(Clone, Copy, Debug)]
enum Evaluated {
    Camera,
    Pitched,
    Mosaic,
    Composite,
}

/// Drive `view` under `cap`: `None` when it fails with the budget error.
fn evaluated_view(
    e: &mut Engine,
    net: &mut SimNet,
    path: Evaluated,
    view: Camera3857,
    cap: u64,
) -> Option<PagePoolStats> {
    e.set_native_residency_cap(cap);
    let program = Program::compile(&Expr::band(0)).unwrap();
    let input = |id| vec![InputBinding::auto(SourceId(id), 0)];
    let scenes = || {
        let scene = |id| rg_exec::MosaicScene {
            inputs: input(id),
            bounds: None,
        };
        vec![scene(1), scene(2)]
    };
    match path {
        Evaluated::Camera => e.submit_native_camera(input(1), view, program, vec![]),
        Evaluated::Pitched => {
            // The scale falls from the bottom of the view to its top.
            let world = rg_core::mercator::WORLD;
            let [left, bottom, right, top] = view.bounds;
            let (x, y) = ((left + right) / 2., (bottom + top) / 2.);
            let mut m = [0.; 16];
            m[0] = 2. * world / (right - left);
            m[5] = -2. * world / (top - bottom);
            m[7] = -world * 0.0001;
            m[12] = -m[0] * (0.5 + x / world);
            m[13] = -m[5] * (0.5 - y / world);
            m[15] = 1. - m[7] * (0.5 - y / world);
            let pitched = rg_plan::PageCamera {
                camera: view,
                projection: Some(rg_plan::GroundProjection {
                    matrix: m,
                    viewport: [view.width, view.height],
                }),
                nearest: false,
            };
            e.submit_native_camera(input(1), pitched, program, vec![])
        }
        Evaluated::Mosaic => e.submit_native_mosaic(scenes(), view, program, Default::default()),
        Evaluated::Composite => e.submit_composite(
            scenes(),
            view,
            program,
            rg_exec::CompositeOp::Min,
            false,
            false,
            None,
        ),
    };
    let result = net.drive(e, |e, action| {
        match action {
            Action::NativeView(_) => {}
            Action::NativeStrip { token, .. } => e.release(token),
            a => panic!("{a:?}"),
        }
        Ok(())
    });
    match result {
        Ok(_) => {
            assert!(e.residency_gpu_bytes() <= cap);
            Some(e.page_pool_stats())
        }
        Err(e) => {
            assert!(e.contains("budget") || e.contains("Overflow"), "{e}");
            None
        }
    }
}

fn evaluated_engine(files: Vec<Vec<u8>>) -> (Engine, SimNet) {
    let mut e = Engine::new(Config {
        paged_native: true,
        page_size: 128,
        ..Config::default()
    });
    e.set_ledger_residency(true);
    e.set_native_fixed_gpu_bytes(FIXED);
    let mut net = SimNet::new(3, 64, 4096);
    for (id, file) in (1..).map(SourceId).zip(files) {
        e.register_source_index(id, parse_cog(&file).unwrap());
        net.add_source(id, file, "evaluated");
    }
    (e, net)
}

#[test]
fn a_view_returning_under_a_lower_cap_is_complete_or_fails() {
    const WARM: u64 = 11 * MIB;
    for path in [
        Evaluated::Camera,
        Evaluated::Pitched,
        Evaluated::Mosaic,
        Evaluated::Composite,
    ] {
        // No overview can stand in for a missing page. The mosaic's scenes are
        // neighbours, the composite's are registered.
        let left = if matches!(path, Evaluated::Mosaic) { 1024. } else { 0. };
        let files = [0., left].map(|x| {
            let bbox = [x, 0., x + 1024., 1024.];
            make_cog_at(1024, 512, false, bbox, 3857, |x, _| x as u16 + 1)
        });
        let view = |x: f64| Camera3857 {
            bounds: [x, 0., x + 1024. + left, 1024.],
            width: 1024 + left as u32,
            height: 1024,
        };
        let warm = || {
            let (mut e, mut net) = evaluated_engine(files.to_vec());
            let stats = evaluated_view(&mut e, &mut net, path, view(0.), WARM).unwrap();
            let full = e.residency_gpu_bytes();
            // Nothing is drawn offscreen, so the kept pool is held without a mesh.
            evaluated_view(&mut e, &mut net, Evaluated::Camera, view(1e6), WARM).unwrap();
            let bare = e.residency_gpu_bytes();
            assert!(bare < full && e.page_pool_stats().pool == stats.pool);
            (e, net, stats, bare, full)
        };
        let (_, _, before, bare, full) = warm();
        let pages = 64 * (1 + left as u32 / 1024);
        assert_eq!((before.complete, before.truncated), (pages, 0), "{path:?}");
        for cap in [bare, full - 1, full] {
            let (mut e, mut net, ..) = warm();
            if let Some(stats) = evaluated_view(&mut e, &mut net, path, view(0.), cap) {
                assert_eq!(stats.truncated, 0, "{path:?} dropped pages at cap {cap}");
                assert_eq!((stats.pool, stats.complete), (before.pool, pages));
                assert_eq!(cap, full, "{path:?}");
            } else {
                assert!(cap < full, "{path:?} fits to the byte");
            }
        }
    }
}

#[test]
fn a_view_whose_mesh_does_not_fit_leaves_the_pool_to_the_next_view() {
    let file = make_cog_at(1024, 512, false, [0., 38., 32., 70.], 4326, |x, _| x as u16 + 1);
    let (mut e, mut net) = evaluated_engine(vec![file]);
    let mut view = |size, bounds, cap| {
        let camera = Camera3857 {
            bounds,
            width: size,
            height: size,
        };
        let seen = evaluated_view(&mut e, &mut net, Evaluated::Camera, camera, cap);
        (seen, e.residency_gpu_bytes())
    };
    // The small view wants every page. The large one wants fewer, on a finer mesh.
    let all = [0., 4_500_000., 3_600_000., 11_100_000.];
    let part = [0., 4_500_000., 3_600_000., 6_500_000.];
    let (warm, cap) = view(32, all, 8 * MIB);
    let warm = warm.unwrap();
    assert_eq!((warm.complete, warm.truncated), (64, 0));
    view(256, part, cap);
    let (back, bytes) = view(32, all, cap);
    let back = back.expect("the pool this view fits in is still held");
    assert_eq!((back.pool, back.complete, back.truncated), (warm.pool, 64, 0));
    assert_eq!(bytes, cap);
}

#[test]
fn evaluated_mosaic_keeps_lower_pages_for_unconfirmed_geometry() {
    let render = |packed| {
        let mut e = Engine::new(Config {
            gpu_expr: false,
            dynamic_coverage: true,
            page_size: 16,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        e.set_lut_opaque(true);
        let mut net = SimNet::new(97, 64, 8192);
        let scenes: Vec<_> = (1..=2)
            .map(|i| {
                let id = SourceId(i);
                let file = make_cog(96, 16, false, |_, _| i as u16);
                if packed && i == 1 {
                    let (_, chunks) = rg_index::snapshot(&mut &file[..]).unwrap();
                    assert_eq!(
                        e.install_pack_snapshot(
                            id,
                            chunks,
                            None,
                            file.len() as u64,
                            rg_exec::IndexOrigin::Pack { pack_rev: [7; 16] },
                            None,
                            rg_exec::PackTrust::Unverified
                        ),
                        rg_exec::InstallStatus::Installed
                    );
                } else {
                    e.register_source_index(id, parse_cog(&file).unwrap());
                }
                net.add_source(id, file, "mosaic");
                rg_exec::MosaicScene {
                    inputs: vec![InputBinding::auto(id, 0)],
                    bounds: None,
                }
            })
            .collect();
        let mut count_pixels = |scenes, value| {
            e.submit_native_mosaic(
                scenes,
                camera(48., 48., 96, 1.),
                Program::compile(&Expr::band(0)).unwrap(),
                Default::default(),
            );
            let mut pixels = 0;
            net.drive(&mut e, |e, action| {
                match action {
                    Action::NativeView(_) => {}
                    Action::NativeStrip { data, token, .. } => {
                        let expected = rg_core::r32ui::encode(value).to_le_bytes();
                        pixels += data
                            .chunks_exact(4)
                            .filter(|word| *word == expected)
                            .count();
                        e.release(token);
                    }
                    other => panic!("{other:?}"),
                }
                Ok(())
            })
            .unwrap();
            pixels
        };
        // Warm the opaque upper scene, then count only the lower scene’s pixels.
        assert_eq!(count_pixels(vec![scenes[1].clone()], 2.), 96 * 96);
        count_pixels(scenes, 1.)
    };
    assert_eq!(render(false), 0);
    assert_eq!(render(true), 96 * 96);
}

#[test]
fn derived_to_evaluated_camera_clears_layer_and_matches_cold_pixels() {
    let render = |derived| {
        let mut e = Engine::new(Config {
            gpu_expr: true,
            page_size: 16,
            ..Default::default()
        });
        e.set_ledger_residency(true);
        let mut net = SimNet::new(93, 64, 8192);
        let id = SourceId(1);
        let file = make_cog(16, 16, false, |x, y| (100 + x + y) as u16);
        e.register_source_index(id, parse_cog(&file).unwrap());
        net.add_source(id, file, "derived");
        // Eight bindings exceed the GPU expression port's seven-input limit.
        let inputs = vec![InputBinding::auto(id, 0); 8];
        let cam = camera(8., 8., 16, 1.);
        let program = Program::compile(&Expr::band(0)).unwrap();
        if derived {
            e.submit_composite(
                vec![rg_exec::MosaicScene {
                    inputs: inputs.clone(),
                    bounds: None,
                }],
                cam,
                program.clone(),
                rg_exec::CompositeOp::Count,
                false,
                false,
                None,
            );
            let mut bytes = 0;
            net.drive(&mut e, |e, a| {
                if let Action::NativeStrip { token, data, .. } = a {
                    bytes += data.len();
                    e.release(token);
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(bytes, 16 * 16 * 4);
        }
        e.submit_native_camera(inputs, cam, program, vec![]);
        let mut clear = false;
        let mut pixels = Vec::new();
        net.drive(&mut e, |e, a| {
            match a {
                Action::NativeView(blob) => {
                    clear |= decode(&blob)
                        .unwrap()
                        .commands
                        .iter()
                        .any(|cmd| cmd[0] == OP_CLEAR_LAYER);
                }
                Action::NativeStrip { token, data, .. } => {
                    pixels.extend_from_slice(&data);
                    e.release(token);
                }
                other => panic!("{other:?}"),
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(clear, derived);
        pixels
    };
    let cold = render(false);
    assert_eq!(cold.len(), 16 * 16 * 4);
    assert_eq!(render(true), cold);
}
