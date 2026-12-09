use rg_core::{PixelFormat, SourceId};
use rg_expr::Program;
use rg_kernel::{DdSketch, Histogram, RgbStretch};
use rg_geo::ClipMask;
use rg_plan::{InputBinding, NativeTileSpec};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
};

/// Explicit tile request. Resident keys are scoped to the caller's expression and sources.
#[derive(Clone, Debug)]
pub struct NativeQuerySpec {
    pub tiles: Vec<NativeTileSpec>,
    pub inputs: Vec<InputBinding>,
    pub program: Program,
    pub output_format: PixelFormat,
    pub have: Vec<(u16, u32, u32)>,
    pub band_rows: u32,
}

/// Explicit 3-channel True-Color RGB native tile request (`PixelFormat::Rgba8`).
#[derive(Clone, Debug)]
pub struct NativeRgbQuerySpec {
    pub tiles: Vec<NativeTileSpec>,
    pub inputs: Vec<InputBinding>,
    pub programs: [Program; 3],
    pub stretch: RgbStretch,
    pub have: Vec<(u16, u32, u32)>,
    pub band_rows: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NativeStats {
    /// Adaptive coordinate grids actually evaluated during raster execution (one per input patch).
    pub warp_calls: u64,
    /// Destination pixels in those grids, summed across input bindings.
    pub warp_px: u64,
    pub proj_points: u64,
    pub tiles_visible: u64,
    pub tiles_scheduled: u64,
    pub strips: u64,
    pub rows: u64,
    pub mesh_verts: u64,
    pub mesh_tris: u64,
    pub max_err_micro_px: u64,
    /// At the first strip, bytes received for its most recently fed physical dependency.
    pub first_strip_bytes_seen: u64,
    pub first_strip_block_len: u64,
    /// Display tiles satisfied by exact resident keys or opaque higher textures.
    pub resident_tiles_skipped: u64,
    /// Lower display tiles culled by higher resident pixels, excluding exact-key hits.
    pub resident_hidden_tiles: u64,
    pub filter_donors_omitted: bool,
    /// The published mosaic manifest needs the drawable floor
    /// (`rg_geo::MOSAIC_MIN_DRAW_FRACTION`): a tile is omitted, or may be
    /// cancelled, only by a proof padded in planned camera pixels. While its
    /// overlap DAG is still being built this is conservatively true; it only
    /// ever drops to false afterwards, never rises, for the same manifest.
    pub mosaic_needs_draw_floor: bool,
    /// Painting only the published mosaic's coarse tiles leaves no hole where
    /// a coarse tile was omitted on fine evidence (`MosaicLayout::coarse_preview`).
    pub mosaic_coarse_preview: bool,
}

/// Owns four-byte-aligned strip bytes. WASM exposes R32UI strips directly as Uint32Array.
#[derive(Debug)]
pub struct StripData(Box<[u32]>);

impl StripData {
    pub(crate) fn new(byte_len: usize) -> Self {
        debug_assert_eq!(byte_len % 4, 0);
        Self(vec![0; byte_len / 4].into_boxed_slice())
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        // u32 permits every bit pattern. The mutable byte view has exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len() * 4) }
    }
}

impl std::ops::Deref for StripData {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // All words are initialized and the slice borrows the backing allocation.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 4) }
    }
}

/// Canonical reduction order (IFD, tile row, tile column).
type TileKey = (u16, u32, u32);
/// Mosaics reduce scene by scene in painter order. A single layer is group 0.
type GroupKey = (usize, TileKey);

fn tile_key(t: NativeTileSpec) -> TileKey {
    (t.primary_ifd, t.ty, t.tx)
}

#[derive(Clone, Default)]
pub(super) struct TileAnalytics {
    pub histogram: Option<Histogram>,
    pub sketch: DdSketch,
}

impl TileAnalytics {
    fn merge(&mut self, other: &Self) {
        if let (Some(dst), Some(src)) = (&mut self.histogram, &other.histogram) {
            dst.merge(src);
        }
        self.sketch.merge(&other.sketch);
    }
}

// Source IDs scope immutable source revisions, as for the decoded block cache.
// Include strip height because it sets the grouping of floating-point additions.
struct HistogramLayer {
    inputs: Vec<InputBinding>,
    program: Program,
    bins: Option<(u32, u32, usize)>,
    band_rows: u32,
}

type CacheKey = (u64, TileKey);
const HISTOGRAM_CACHE_BYTES: usize = 4 << 20;

#[derive(Default)]
pub(super) struct HistogramCache {
    // A layer ID is the clock tick at which its query signature was first seen.
    layers: BTreeMap<u64, HistogramLayer>,
    tiles: BTreeMap<CacheKey, (Arc<TileAnalytics>, u64)>,
    lru: BTreeMap<u64, CacheKey>,
    clock: u64,
    bytes: usize,
}

impl HistogramLayer {
    fn bytes(&self) -> usize {
        size_of::<Self>()
            + 96
            + self.inputs.capacity() * size_of::<InputBinding>()
            + self.program.insns.capacity() * size_of::<rg_expr::Insn>()
    }
}

impl HistogramCache {
    pub(super) fn select(
        &mut self,
        inputs: &[InputBinding],
        program: &Program,
        bins: Option<(f32, f32, usize)>,
        band_rows: u32,
    ) -> u64 {
        let bins = bins.map(|(min, max, n)| (min.to_bits(), max.to_bits(), n));
        if let Some((&id, _)) = self.layers.iter().find(|(_, l)| {
            l.bins == bins
                && l.band_rows == band_rows
                && l.inputs == inputs
                && l.program.same_bytecode(program)
        }) {
            return id;
        }
        // Drop signatures left empty by a cancelled or wholly clipped query.
        self.layers.retain(|id, layer| {
            let keep = self
                .tiles
                .range((*id, (0, 0, 0))..)
                .next()
                .is_some_and(|(k, _)| k.0 == *id);
            if !keep {
                self.bytes -= layer.bytes();
            }
            keep
        });
        self.clock += 1;
        let id = self.clock;
        let layer = HistogramLayer {
            inputs: inputs.to_vec(),
            program: program.clone(),
            bins,
            band_rows,
        };
        if layer.bytes() < HISTOGRAM_CACHE_BYTES {
            self.bytes += layer.bytes();
            self.layers.insert(id, layer);
            self.trim();
        }
        id
    }

    fn cost(h: &TileAnalytics) -> usize {
        // Include both tree entries and reference-counted allocation overhead.
        size_of::<TileAnalytics>()
            + 192
            + h.sketch.heap_bytes()
            + h.histogram
                .as_ref()
                .map_or(0, |hist| hist.bins.capacity() * size_of::<u64>())
    }

    fn lookup(&mut self, key: CacheKey) -> Option<Arc<TileAnalytics>> {
        let (hist, age) = self.tiles.get_mut(&key)?;
        self.lru.remove(age);
        self.clock += 1;
        *age = self.clock;
        self.lru.insert(*age, key);
        Some(Arc::clone(hist))
    }

    fn insert(&mut self, key: CacheKey, hist: Arc<TileAnalytics>) {
        if !self.layers.contains_key(&key.0) || Self::cost(&hist) > HISTOGRAM_CACHE_BYTES {
            return;
        }
        self.clock += 1;
        self.bytes += Self::cost(&hist);
        if let Some((old, age)) = self.tiles.insert(key, (hist, self.clock)) {
            self.bytes -= Self::cost(&old);
            self.lru.remove(&age);
        }
        self.lru.insert(self.clock, key);
        self.trim();
    }

    fn trim(&mut self) {
        while self.bytes > HISTOGRAM_CACHE_BYTES {
            let (_, key) = self.lru.pop_first().unwrap();
            let (old, _) = self.tiles.remove(&key).unwrap();
            self.bytes -= Self::cost(&old);
            if self
                .tiles
                .range((key.0, (0, 0, 0))..)
                .next()
                .is_none_or(|(k, _)| k.0 != key.0)
            {
                self.bytes -= self.layers.remove(&key.0).unwrap().bytes();
            }
        }
    }

    pub(super) fn invalidate(&mut self, source: SourceId) {
        self.layers.retain(|id, layer| {
            if !layer.inputs.iter().any(|i| i.source == source) {
                return true;
            }
            self.tiles.retain(|(l, _), (h, age)| {
                if l != id {
                    return true;
                }
                self.bytes -= Self::cost(h);
                self.lru.remove(age);
                false
            });
            self.bytes -= layer.bytes();
            false
        });
    }
}

#[derive(Default)]
struct TileReduction {
    hist: Option<Arc<TileAnalytics>>,
    next_y: u32,
    pending: BTreeMap<u32, (u32, TileAnalytics)>,
    cache_full: bool,
}

impl TileReduction {
    fn append(&mut self, end: u32, strip: TileAnalytics) {
        if let Some(total) = &mut self.hist {
            Arc::make_mut(total).merge(&strip);
        } else {
            self.hist = Some(Arc::new(strip));
        }
        self.next_y = end;
    }
}

pub(super) struct NativeHistogram {
    pub masks: Vec<ClipMask>,
    /// Display textures whose host-owned R32UI words satisfy a clipped reduction.
    shadows: VecDeque<NativeTileSpec>,
    shadow_row: u32,
    shadow_partial: Option<TileAnalytics>,
    sums: BTreeMap<GroupKey, TileReduction>,
    /// Group (mosaic painter index) of each manifest tile ID.
    groups: Vec<usize>,
    /// Cache layer of each group.
    layers: BTreeMap<usize, u64>,
}

impl NativeHistogram {
    pub(super) fn new(
        masks: Vec<ClipMask>,
        tiles: &[NativeTileSpec],
        cache: &mut HistogramCache,
        layer: Option<u64>,
    ) -> Self {
        let groups = vec![0; masks.len()];
        let layers = layer.map(|id| (0, id)).into_iter().collect();
        Self::grouped(masks, tiles, groups, layers, cache)
    }

    /// `groups[tile_id]` selects the cache layer for each tile's reduction.
    pub(super) fn grouped(
        mut masks: Vec<ClipMask>,
        tiles: &[NativeTileSpec],
        groups: Vec<usize>,
        layers: BTreeMap<usize, u64>,
        cache: &mut HistogramCache,
    ) -> Self {
        let mut sums = BTreeMap::new();
        for &tile in tiles {
            let group = groups[tile.tile_id as usize];
            let key = tile_key(tile);
            let mask = &mut masks[tile.tile_id as usize];
            if matches!(mask, ClipMask::Full)
                && let Some(hit) = layers.get(&group).and_then(|&id| cache.lookup((id, key)))
            {
                sums.insert(
                    (group, key),
                    TileReduction {
                        hist: Some(hit),
                        ..Default::default()
                    },
                );
                *mask = ClipMask::Empty;
            }
        }
        Self {
            masks,
            shadows: VecDeque::new(),
            shadow_row: 0,
            shadow_partial: None,
            sums,
            groups,
            layers,
        }
    }

    pub(super) fn queue_shadows(
        &mut self,
        tiles: &[NativeTileSpec],
        is_resident: impl Fn(&NativeTileSpec) -> bool,
    ) {
        self.shadows.extend(tiles.iter().copied().filter(|t| {
            !matches!(self.masks[t.tile_id as usize], ClipMask::Empty) && is_resident(t)
        }));
    }

    /// [tile, first row, number of rows, width]. Bound one host copy to 64 KiB
    /// (or one row for very wide TIFFs). Preserve the original band reductions.
    pub(super) fn shadow_request(&self, band: u32) -> Option<[u32; 4]> {
        let t = self.shadows.front()?;
        let w = t.valid_rect.width();
        let y = self.shadow_row;
        let rows = (band - y % band)
            .min(t.valid_rect.height() - y)
            .min((16384 / w.max(1)).max(1));
        Some([t.tile_id, y, rows, w])
    }

    pub(super) fn supply_shadow(
        &mut self,
        band: u32,
        bins: Option<(f32, f32, usize)>,
        id: u32,
        y: u32,
        words: &[u32],
    ) -> bool {
        let Some([tile, first, rows, width]) = self.shadow_request(band) else {
            return false;
        };
        if id != tile || y != first || words.len() != (rows as usize * width as usize) {
            return false;
        }
        let t = self.shadows[0];
        let partial = self.shadow_partial.get_or_insert_with(|| TileAnalytics {
            histogram: bins.map(|(lo, hi, n)| Histogram::new(lo, hi, n)),
            ..Default::default()
        });
        {
            let mut strip = rg_kernel::HistogramStrip::with_sketch(
                &mut partial.sketch,
                partial.histogram.as_mut(),
            );
            for (i, row) in words.chunks_exact(width as usize).enumerate() {
                match &self.masks[id as usize] {
                    ClipMask::Full => strip.accumulate_r32ui(row),
                    ClipMask::Rows(mask) => {
                        for span in mask.row(y as usize + i) {
                            strip.accumulate_r32ui(&row[span.start as usize..span.end as usize]);
                        }
                    }
                    ClipMask::Empty => unreachable!("empty masks need no host reduction"),
                }
            }
        }
        self.shadow_row += rows;
        let end = self.shadow_row;
        if end % band == 0 || end == t.valid_rect.height() {
            let partial = self.shadow_partial.take().unwrap();
            self.add_strip(t, y - y % band, end, partial);
        }
        if end == t.valid_rect.height() {
            self.shadows.pop_front();
            self.shadow_row = 0;
        }
        true
    }

    pub(super) fn add_strip(
        &mut self,
        tile: NativeTileSpec,
        y0: u32,
        y1: u32,
        partial: TileAnalytics,
    ) {
        let group = self.groups[tile.tile_id as usize];
        let sum = self
            .sums
            .entry((group, tile_key(tile)))
            .or_insert_with(|| TileReduction {
                cache_full: matches!(self.masks[tile.tile_id as usize], ClipMask::Full),
                ..Default::default()
            });
        if y0 != sum.next_y {
            sum.pending.insert(y0, (y1, partial));
            return;
        }
        sum.append(y1, partial);
        while let Some((end, strip)) = sum.pending.remove(&sum.next_y) {
            sum.append(end, strip);
        }
    }

    pub(super) fn finish(self, cache: &mut HistogramCache, merged: &mut TileAnalytics) {
        for ((group, key), tile) in self.sums {
            debug_assert!(tile.pending.is_empty());
            let hist = tile.hist.expect("tile has a complete row sequence");
            merged.merge(&hist);
            if tile.cache_full
                && let Some(&id) = self.layers.get(&group)
            {
                cache.insert((id, key), hist);
            }
        }
    }
}

impl NativeStats {
    pub(super) fn observe_view(&mut self, view: &rg_plan::NativeView) {
        self.tiles_visible = view.tiles.len() as u64;
        self.mesh_verts = view.tiles.iter().map(|t| t.vertices.len() as u64).sum();
        self.mesh_tris = view
            .tiles
            .iter()
            .map(|t| (t.indices.len() / 3) as u64)
            .sum();
        self.max_err_micro_px = view.max_err_micro_px.into();
        self.proj_points = view.proj_points;
    }
}

/// Nested visible catalog extents share the initial discovery budget. They
/// often describe alternative observations of the same area. Each file still
/// gets its own TIFF parse and any additional ranges its index requires.
fn probe_shares(
    scenes: &[rg_geo::MosaicScene],
    camera: rg_geo::Camera3857,
) -> BTreeMap<SourceId, usize> {
    let extents: Vec<_> = scenes
        .iter()
        .filter(|s| s.intersects(camera).unwrap_or(true))
        .map(|s| {
            let clipped = s.bounds.map(|b| {
                [
                    b[0].max(camera.bounds[0]),
                    b[1].max(camera.bounds[1]),
                    b[2].min(camera.bounds[2]),
                    b[3].min(camera.bounds[3]),
                ]
            });
            (s, clipped)
        })
        .collect();
    let contains =
        |a: [f64; 4], b: [f64; 4]| a[0] <= b[0] && a[1] <= b[1] && a[2] >= b[2] && a[3] >= b[3];
    let mut shares = BTreeMap::new();
    for (scene, bounds) in &extents {
        let mut sources = std::collections::BTreeSet::new();
        if let Some(b) = bounds {
            for (other, a) in &extents {
                if a.is_some_and(|a| contains(a, *b) || contains(*b, a)) {
                    sources.extend(other.inputs.iter().map(|i| i.source));
                }
            }
        }
        for input in &scene.inputs {
            let count = sources.len().max(1);
            let share = shares.entry(input.source).or_insert(count);
            *share = count.min(*share);
        }
    }
    shares
}

/// Max-min fair HTTP slots across mosaic scenes. A GET belongs to the first
/// painter scene binding its source; the engine's range table is
/// authoritative for live requests, and a cursor breaks ties round-robin.
pub(super) struct SceneSlots {
    probe_shares: BTreeMap<SourceId, usize>,
    source_scene: BTreeMap<SourceId, usize>,
    next_scene: usize,
}

impl SceneSlots {
    pub fn new<'a>(scenes: impl Iterator<Item = &'a rg_geo::MosaicScene>) -> Self {
        let mut source_scene = BTreeMap::new();
        for (scene, spec) in scenes.enumerate() {
            for input in &spec.inputs {
                // A shared physical source consumes just one slot per GET.
                source_scene.entry(input.source).or_insert(scene);
            }
        }
        Self {
            probe_shares: BTreeMap::new(),
            source_scene,
            next_scene: 0,
        }
    }

    pub fn with_probe_shares(
        mut self,
        scenes: &[rg_geo::MosaicScene],
        camera: rg_geo::Camera3857,
    ) -> Self {
        self.probe_shares = probe_shares(scenes, camera);
        self
    }

    pub fn probe_bytes(&self, source: SourceId, budget: u64) -> u64 {
        let share = self.probe_shares.get(&source).copied().unwrap_or(1);
        // Clamp at 16 KiB (matching set_coalescing's floor) so large stacks avoid extra RTTs.
        (budget / share as u64).max(16 * 1024).min(budget)
    }

    pub fn owner(&self, source: SourceId) -> usize {
        self.source_scene
            .get(&source)
            .copied()
            .unwrap_or(usize::MAX)
    }

    /// Pick among dispatchable candidates `(position, scene)`: the scene with
    /// the fewest live requests, then the next scene after the cursor. Order
    /// within a scene is preserved.
    pub fn choose(
        &mut self,
        candidates: impl Iterator<Item = (usize, usize)>,
        live: impl Iterator<Item = usize>,
    ) -> Option<usize> {
        let mut active = BTreeMap::<usize, usize>::new();
        for scene in live {
            *active.entry(scene).or_default() += 1;
        }
        let mut waiting = BTreeMap::new();
        for (pos, scene) in candidates {
            waiting.entry(scene).or_insert(pos);
        }
        let (&scene, &pos) = waiting.iter().min_by_key(|&(&scene, _)| {
            (
                active.get(&scene).copied().unwrap_or(0),
                scene < self.next_scene,
                scene,
            )
        })?;
        self.next_scene = scene.wrapping_add(1);
        Some(pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::Rect;
    use rg_expr::Expr;

    #[test]
    fn nested_catalog_sources_share_the_probe_and_disjoint_sources_keep_their_budget() {
        let camera = rg_geo::Camera3857 {
            bounds: [0., 0., 10., 10.],
            width: 100,
            height: 100,
        };
        let scenes = [
            (1, [0., 0., 5., 5.]),
            (2, [1., 1., 3., 3.]),
            (3, [6., 6., 9., 9.]),
        ]
        .map(|(s, b)| rg_geo::MosaicScene {
            inputs: vec![InputBinding::auto(SourceId(s), 0)],
            bounds: Some(b),
        });
        let slots = SceneSlots::new(scenes.iter()).with_probe_shares(&scenes, camera);
        assert_eq!(slots.probe_bytes(SourceId(1), 128 * 1024), 64 * 1024);
        assert_eq!(slots.probe_bytes(SourceId(2), 128 * 1024), 64 * 1024);
        assert_eq!(slots.probe_bytes(SourceId(3), 128 * 1024), 128 * 1024);
        assert_eq!(slots.probe_bytes(SourceId(1), 20 * 1024), 16 * 1024);
        assert_eq!(slots.probe_bytes(SourceId(1), 8 * 1024), 8 * 1024);
    }

    #[test]
    fn fair_slots_prefer_the_least_served_scene_then_rotate() {
        let scenes = [[1, 2], [3, 3]].map(|ids| rg_geo::MosaicScene {
            inputs: ids.map(|id| InputBinding::auto(SourceId(id), 0)).to_vec(),
            bounds: None,
        });
        let mut slots = SceneSlots::new(scenes.iter());
        assert_eq!((slots.owner(SourceId(2)), slots.owner(SourceId(3))), (0, 1));
        // Scene 0 has two live GETs and scene 1 none: scene 1 wins.
        assert_eq!(
            slots.choose([(0, 0), (4, 1)].into_iter(), [0, 0].into_iter()),
            Some(4)
        );
        // Equal service: the cursor moves past scene 1, so scene 0 is next.
        assert_eq!(
            slots.choose([(0, 0), (4, 1)].into_iter(), [].into_iter()),
            Some(0)
        );
        assert_eq!(
            slots.choose([(0, 0), (4, 1)].into_iter(), [].into_iter()),
            Some(4)
        );
        assert_eq!(slots.choose([].into_iter(), [].into_iter()), None);
    }

    #[test]
    fn strips_merge_in_row_order_even_if_the_last_arrives_first() {
        let t = NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 1, 4),
        };
        let mut cache = HistogramCache::default();
        let mut native = NativeHistogram::new(vec![ClipMask::Full], &[t], &mut cache, None);
        for (y, v) in [(3, 1.), (2, -1e25), (0, 1e25), (1, 1.)] {
            let mut h = Histogram::new(0., 1., 1);
            h.sum = v;
            native.add_strip(
                t,
                y,
                y + 1,
                TileAnalytics {
                    histogram: Some(h),
                    ..Default::default()
                },
            );
        }
        let mut h = TileAnalytics {
            histogram: Some(Histogram::new(0., 1., 1)),
            ..Default::default()
        };
        native.finish(&mut cache, &mut h);
        assert_eq!(h.histogram.unwrap().sum.to_bits(), 1f64.to_bits());
    }

    #[test]
    fn budget_evicts_least_recent_hit_and_replacement_preserves_other_sources() {
        let mut cache = HistogramCache::default();
        let program = Program::compile(&Expr::band(0)).unwrap();
        let n = 180_000; // two fit, three exceed 4 MiB
        let layer = |cache: &mut HistogramCache, id| {
            cache.select(
                &[InputBinding::auto(SourceId(id), 0)],
                &program,
                Some((0., 1., n)),
                16,
            )
        };
        let a = layer(&mut cache, 1);
        let h = Arc::new(TileAnalytics {
            histogram: Some(Histogram::new(0., 1., n)),
            ..Default::default()
        });
        let k1 = (a, (0, 0, 0));
        let k2 = (a, (0, 0, 1));
        cache.insert(k1, h.clone());
        cache.insert(k2, h.clone());
        assert!(cache.lookup(k1).is_some());
        let b = layer(&mut cache, 2);
        let k3 = (b, (0, 0, 0));
        cache.insert(k3, h);
        assert!(cache.bytes <= HISTOGRAM_CACHE_BYTES);
        assert!(cache.lookup(k2).is_none());
        assert!(cache.lookup(k1).is_some());
        cache.invalidate(SourceId(1));
        assert!(cache.lookup(k1).is_none());
        assert!(cache.lookup(k3).is_some());
        cache.invalidate(SourceId(2));
        assert_eq!(cache.bytes, 0);
    }
}
