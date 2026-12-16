use crate::cache::{Budget, Layer, LayerId, Limits, TileCache};
use rg_core::{PixelFormat, SourceId, TileCoord};
use rg_expr::Program;
use rg_kernel::{DdSketch, Histogram, RgbStretch};
use rg_plan::{ClipMask, InputBinding, NativeTileSpec};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, VecDeque},
    ops::{Deref, DerefMut},
    sync::Arc,
};

/// Explicit tile request. Resident keys are scoped to the caller's expression and sources.
#[derive(Clone, Debug)]
pub struct NativeQuerySpec {
    pub tiles: Vec<NativeTileSpec>,
    pub inputs: Vec<InputBinding>,
    pub program: Program,
    pub output_format: PixelFormat,
    pub have: Vec<TileCoord>,
    pub band_rows: u32,
}

/// Explicit 3-channel True-Color RGB native tile request (`PixelFormat::Rgba8`).
#[derive(Clone, Debug)]
pub struct NativeRgbQuerySpec {
    pub tiles: Vec<NativeTileSpec>,
    pub inputs: Vec<InputBinding>,
    pub programs: [Program; 3],
    pub stretch: RgbStretch,
    pub have: Vec<TileCoord>,
    pub band_rows: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NativeStats {
    /// Dynamic or resident evidence invoked the painter scheduler's cancellation path.
    pub skip_units_calls: u64,
    /// Footprint exclusions applied while computing the mosaic's viewport masks.
    pub exclude_occluded_calls: u64,
    pub frontier_installed: bool,
    pub missing_shards: u64,
    pub units_pruned: u64,
    pub bytes_pruned: u64,
    /// Expression output lanes evaluated by the VM or fused scalar writer.
    pub evaluated_lanes: u64,
    /// Adaptive coordinate grids actually evaluated during raster execution (one per input patch).
    pub warp_calls: u64,
    /// Destination pixels in those grids, summed across evaluated grids. Inputs
    /// with bit-identical grids and window origins share one grid.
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
    /// Display tiles satisfied by exact resident keys or by valid resident
    /// pixels of higher painter layers (incremental pan).
    pub resident_tiles_skipped: u64,
    /// Lower display tiles culled by higher resident pixels, excluding exact-key hits.
    pub resident_hidden_tiles: u64,
    /// A culled lower tile is a gutter donor a bilinear restyle would need:
    /// the host should replan before switching to bilinear sampling.
    pub filter_donors_omitted: bool,
    /// Partial rows of the manifest's tiles the host retained from an earlier
    /// view and this plan does not stream again.
    pub retained_rows: u64,
    /// The published mosaic manifest needs the drawable floor
    /// (`rg_mosaic::MOSAIC_MIN_DRAW_FRACTION`): a tile is omitted, or may be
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
pub struct StripData(Vec<u32>, usize);

impl StripData {
    pub(crate) fn new(byte_len: usize) -> Self {
        Self(vec![0; byte_len.div_ceil(4)], byte_len)
    }

    pub(crate) fn from_words(words: Vec<u32>, byte_len: usize) -> Self {
        debug_assert!(words.len() >= byte_len.div_ceil(4));
        Self(words, byte_len)
    }

    #[cfg(any(feature = "zonal-stats", feature = "contours"))]
    pub(crate) fn f32_values(&mut self) -> &[f32] {
        debug_assert_eq!(self.1 % 4, 0);
        #[cfg(target_endian = "big")]
        for word in &mut self.0 {
            *word = u32::from_le(*word);
        }
        // Aligned u32 storage, initialized by pack_f32. Every bit pattern
        // is a valid f32 and the slice cannot outlive this exclusive borrow.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.1 / 4) }
    }
    pub(crate) fn into_words(self) -> Vec<u32> {
        self.0
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        // u32 permits every bit pattern. The mutable byte view has exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.1) }
    }
}

impl std::ops::Deref for StripData {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // All words are initialized and the slice borrows the backing allocation.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.1) }
    }
}

/// Canonical reduction order (IFD, tile row, tile column). Floating-point sums
/// depend on it, and it differs from `TileCoord`'s own order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowMajor(TileCoord);

impl Ord for RowMajor {
    fn cmp(&self, other: &Self) -> Ordering {
        let key = |t: TileCoord| (t.ifd, t.ty, t.tx);
        key(self.0).cmp(&key(other.0))
    }
}

impl PartialOrd for RowMajor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Mosaics reduce scene by scene in painter order. A single layer is group 0.
type GroupKey = (usize, RowMajor);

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
#[derive(PartialEq)]
pub(super) struct HistogramParams {
    bins: Option<(u32, u32, usize)>,
    /// Strip height sets the grouping of floating-point additions.
    band_rows: u32,
}

const HISTOGRAM_CACHE_BYTES: usize = 4 << 20;

/// Full tiles use an empty key. For clips, store a sequence of
/// (exclusive end row, span count, start/end pairs). Runs include empty
/// rows, so equality compares every span and its exact row without a hash.
#[derive(PartialEq, Eq, Default)]
struct ClipKey(Box<[u32]>);

impl ClipKey {
    fn from_mask(mask: &ClipMask) -> Option<Self> {
        match mask {
            ClipMask::Empty => None,
            ClipMask::Full => Some(Self::default()),
            ClipMask::Rows(rows) => {
                let mut words = Vec::new();
                let mut y = 0;
                while y < rows.height() {
                    let spans = rows.row(y);
                    y += 1;
                    while y < rows.height() && rows.row(y) == spans {
                        y += 1;
                    }
                    if words.len() + 2 + 2 * spans.len() > HISTOGRAM_CACHE_BYTES / 4 {
                        return None;
                    }
                    words.extend([u32::try_from(y).ok()?, spans.len() as u32]);
                    for span in spans {
                        words.extend([span.start, span.end]);
                    }
                }
                (!words.is_empty()).then(|| Self(words.into_boxed_slice()))
            }
        }
    }
}

pub(super) struct CachedReduction {
    clip: ClipKey,
    histogram: Option<Histogram>,
    sketch: rg_kernel::sketch::PackedSketch,
}

impl CachedReduction {
    fn new(clip: ClipKey, tile: TileAnalytics) -> Self {
        Self {
            clip,
            histogram: tile.histogram,
            sketch: rg_kernel::sketch::PackedSketch::new(tile.sketch),
        }
    }

    fn bytes(&self) -> usize {
        size_of::<Self>()
            + 32
            + size_of_val(self.clip.0.as_ref())
            + self.sketch.heap_bytes()
            + self
                .histogram
                .as_ref()
                .map_or(0, |hist| hist.bins.capacity() * size_of::<u64>())
    }

    fn merge_into(&self, merged: &mut TileAnalytics) {
        if let (Some(dst), Some(src)) = (&mut merged.histogram, &self.histogram) {
            dst.merge(src);
        }
        self.sketch.merge_into(&mut merged.sketch);
    }
}

type Variants = Arc<[Arc<CachedReduction>]>;

// Both tree entries, the variant array and all referenced allocations.
fn variants_weight(variants: &[Arc<CachedReduction>]) -> usize {
    224 + size_of_val(variants) + variants.iter().map(|r| r.bytes()).sum::<usize>()
}

pub(super) struct HistogramCache(TileCache<Variants, HistogramParams>);

impl Default for HistogramCache {
    fn default() -> Self {
        Self(TileCache::new(Limits {
            budget: Budget::Total(HISTOGRAM_CACHE_BYTES),
            max_layers: usize::MAX,
            tile_weight: |h: &Variants| variants_weight(h),
            layer_weight: |l| {
                size_of::<Layer<HistogramParams>>()
                    + 96
                    + l.inputs.capacity() * size_of::<InputBinding>()
                    + l.program.heap_bytes()
            },
        }))
    }
}

impl Deref for HistogramCache {
    type Target = TileCache<Variants, HistogramParams>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for HistogramCache {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl HistogramCache {
    fn hit(&mut self, key: (LayerId, TileCoord), clip: &ClipKey) -> Option<Arc<CachedReduction>> {
        let variants = &self.tiles.get(&key)?.0;
        let hit = variants.iter().find(|v| v.clip == *clip)?.clone();
        self.lookup(key); // only exact hits refresh the shared tile LRU
        Some(hit)
    }

    fn remember(&mut self, key: (LayerId, TileCoord), clip: ClipKey, tile: TileAnalytics) {
        // Keep a full reduction across edge pans and two distinct clips for
        // a return trip. All variants share the physical tile's eviction.
        let mut variants = Vec::with_capacity(3);
        variants.push(Arc::new(CachedReduction::new(clip, tile)));
        if !self.fits_with_leases(variants_weight(&variants), HISTOGRAM_CACHE_BYTES) {
            return;
        }
        if let Some((old, _)) = self.tiles.get(&key) {
            // Give the old full tile first choice, then clips newest first.
            let full = old.iter().filter(|v| v.clip.0.is_empty());
            let clips = old.iter().filter(|v| !v.clip.0.is_empty());
            let mut clip_count = usize::from(!variants[0].clip.0.is_empty());
            for v in full.chain(clips) {
                let is_clip = !v.clip.0.is_empty();
                if v.clip == variants[0].clip || (is_clip && clip_count == 2) {
                    continue;
                }
                variants.push(v.clone());
                if self.fits_with_leases(variants_weight(&variants), HISTOGRAM_CACHE_BYTES) {
                    clip_count += usize::from(is_clip);
                } else {
                    variants.pop();
                }
            }
        }
        self.insert(key, variants.into());
    }

    /// Find or create the layer for a query signature and lease it.
    pub(super) fn select(
        &mut self,
        inputs: &[InputBinding],
        program: &Program,
        bins: Option<(f32, f32, usize)>,
        band_rows: u32,
    ) -> LayerId {
        let bins = bins.map(|(min, max, n)| (min.to_bits(), max.to_bits(), n));
        let id = self.intern(inputs, program, HistogramParams { bins, band_rows });
        self.lease(id);
        id
    }
}

#[derive(Default)]
struct TileReduction {
    hist: Option<TileAnalytics>,
    cached: Option<Arc<CachedReduction>>,
    /// Strips by first row, held until the tile's `strips_left` reaches zero
    /// and then merged in row order so the reduction is order-independent.
    pending: BTreeMap<u32, TileAnalytics>,
    /// Only cacheable misses publish into the shared layer.
    tile_id: Option<u32>,
}

impl TileReduction {
    fn fold_pending(&mut self) {
        for strip in std::mem::take(&mut self.pending).into_values() {
            if let Some(total) = &mut self.hist {
                total.merge(&strip);
            } else {
                self.hist = Some(strip);
            }
        }
    }
}

/// Resident tiles awaiting host words, in request order, and the strip in progress.
#[derive(Default)]
struct Shadows {
    stack: Option<(rg_core::CompositeKind, u16)>,
    queue: VecDeque<NativeTileSpec>,
    row: u32,
    partial: Option<TileAnalytics>,
}

pub(super) struct NativeHistogram {
    pub masks: Vec<ClipMask>,
    /// Complete resident textures whose host-held R32UI words supply their
    /// clipped reduction (no decode).
    shadows: Box<Shadows>,
    sums: BTreeMap<GroupKey, TileReduction>,
    /// Group (mosaic painter index) of each manifest tile ID.
    groups: Vec<usize>,
    /// Cache layer of each group.
    layers: BTreeMap<usize, LayerId>,
    /// Set when host band mirrors disappeared after planning; disables caching.
    stale: bool,
}

impl NativeHistogram {
    pub(super) fn invalidate(&mut self) {
        self.stale = true;
        self.layers.clear();
    }
    pub(super) fn group(&self, tile_id: u32) -> usize {
        self.groups[tile_id as usize]
    }

    pub(super) fn new(
        masks: Vec<ClipMask>,
        tiles: &[NativeTileSpec],
        cache: &mut HistogramCache,
        layer: Option<LayerId>,
    ) -> Self {
        let groups = vec![0; masks.len()];
        let layers = layer.map(|id| (0, id)).into_iter().collect();
        Self::grouped(masks, tiles, groups, layers, cache, |_, _| true)
    }

    /// Resume starts the suffix on a new strip boundary. An off-grid split
    /// changes the addition tree of the fixed-bin sum, even for identical
    /// masks. Sketch-only merges use integer partials and need no such guard.
    #[cfg_attr(feature = "pixel-grid", inline(never))]
    pub(super) fn canonical_bands(
        tile: &NativeTileSpec,
        retained: &BTreeMap<u32, u32>,
        band: u32,
        bins: bool,
        complete: impl FnOnce() -> bool,
    ) -> bool {
        !bins
            || retained.get(&tile.tile_id).is_none_or(|&rows| {
                // An incomplete texture must still validate its last row.
                rows.min(tile.valid_rect.height().saturating_sub(1))
                    .is_multiple_of(band.max(1))
                    || complete()
            })
    }

    /// `groups[tile_id]` selects the cache layer for each tile's reduction.
    #[cfg(not(feature = "pixel-grid"))]
    pub(super) fn grouped(
        mut masks: Vec<ClipMask>,
        tiles: &[NativeTileSpec],
        groups: Vec<usize>,
        layers: BTreeMap<usize, LayerId>,
        cache: &mut HistogramCache,
        canonical: impl Fn(usize, &NativeTileSpec) -> bool,
    ) -> Self {
        let mut sums = BTreeMap::new();
        for &tile in tiles {
            let group = groups[tile.tile_id as usize];
            let key = tile.coord();
            let mask = &mut masks[tile.tile_id as usize];
            // Off-grid resumes may reuse a canonical full tile, but must
            // neither read clipped variants nor publish any misses.
            let canonical = matches!(mask, ClipMask::Empty) || canonical(group, &tile);
            if (canonical || matches!(mask, ClipMask::Full))
                && let Some(&id) = layers.get(&group)
                && cache.tiles.contains_key(&(id, key))
                && let Some(clip) = ClipKey::from_mask(mask)
                && let Some(hit) = cache.hit((id, key), &clip)
            {
                sums.insert(
                    (group, RowMajor(key)),
                    TileReduction {
                        cached: Some(hit),
                        ..Default::default()
                    },
                );
                *mask = ClipMask::Empty;
            } else if !canonical {
                // add_strip assigns a publication ID only to new entries.
                sums.insert((group, RowMajor(key)), TileReduction::default());
            }
        }
        Self {
            masks,
            shadows: Box::default(),
            sums,
            groups,
            layers,
            stale: false,
        }
    }

    #[cfg(feature = "pixel-grid")]
    pub(super) fn grouped(
        masks: Vec<ClipMask>,
        tiles: &[NativeTileSpec],
        groups: Vec<usize>,
        layers: BTreeMap<usize, LayerId>,
        cache: &mut HistogramCache,
        canonical: impl Fn(usize, &NativeTileSpec) -> bool,
    ) -> Self {
        Self::grouped_dyn(masks, tiles, groups, layers, cache, &canonical)
    }

    #[cfg(feature = "pixel-grid")]
    #[inline(never)]
    fn grouped_dyn(
        mut masks: Vec<ClipMask>,
        tiles: &[NativeTileSpec],
        groups: Vec<usize>,
        layers: BTreeMap<usize, LayerId>,
        cache: &mut HistogramCache,
        canonical: &dyn Fn(usize, &NativeTileSpec) -> bool,
    ) -> Self {
        let mut sums = BTreeMap::new();
        for &tile in tiles {
            let group = groups[tile.tile_id as usize];
            let key = tile.coord();
            let mask = &mut masks[tile.tile_id as usize];
            let canonical = matches!(mask, ClipMask::Empty) || canonical(group, &tile);
            if (canonical || matches!(mask, ClipMask::Full))
                && let Some(&id) = layers.get(&group)
                && cache.tiles.contains_key(&(id, key))
                && let Some(clip) = ClipKey::from_mask(mask)
                && let Some(hit) = cache.hit((id, key), &clip)
            {
                sums.insert(
                    (group, RowMajor(key)),
                    TileReduction {
                        cached: Some(hit),
                        ..Default::default()
                    },
                );
                *mask = ClipMask::Empty;
            } else if !canonical {
                sums.insert((group, RowMajor(key)), TileReduction::default());
            }
        }
        Self {
            masks,
            shadows: Box::default(),
            sums,
            groups,
            layers,
            stale: false,
        }
    }

    pub(super) fn queue_stack(
        &mut self,
        tiles: &[NativeTileSpec],
        kind: rg_core::CompositeKind,
        scenes: u16,
    ) {
        self.shadows.stack = Some((kind, scenes));
        self.queue_shadows(tiles, |_| true);
    }

    /// Queue the resident tiles whose reduction the host will supply from its
    /// texture mirror (tiles with an empty or cached mask need none).
    #[cfg(not(feature = "pixel-grid"))]
    pub(super) fn queue_shadows(
        &mut self,
        tiles: &[NativeTileSpec],
        is_resident: impl Fn(&NativeTileSpec) -> bool,
    ) {
        self.shadows.queue.extend(tiles.iter().copied().filter(|t| {
            !matches!(self.masks[t.tile_id as usize], ClipMask::Empty) && is_resident(t)
        }));
    }

    #[cfg(feature = "pixel-grid")]
    pub(super) fn queue_shadows(
        &mut self,
        tiles: &[NativeTileSpec],
        is_resident: impl Fn(&NativeTileSpec) -> bool,
    ) {
        self.queue_shadows_dyn(tiles, &is_resident);
    }

    #[cfg(feature = "pixel-grid")]
    #[inline(never)]
    fn queue_shadows_dyn(
        &mut self,
        tiles: &[NativeTileSpec],
        is_resident: &dyn Fn(&NativeTileSpec) -> bool,
    ) {
        for &t in tiles {
            if !matches!(self.masks[t.tile_id as usize], ClipMask::Empty) && is_resident(&t) {
                self.shadows.queue.push_back(t);
            }
        }
    }

    /// `[tile, first row, rows, width]` of the next host strip. One copy is
    /// bounded to 64 KiB (or one row of a very wide tile) and never crosses a
    /// streaming band, so the reduction groups rows exactly as decoding would.
    pub(super) fn shadow_request(&self, band: u32) -> Option<[u32; 4]> {
        let t = self.shadows.queue.front()?;
        let w = t.valid_rect.width();
        let y = self.shadows.row;
        let rows = (band - y % band)
            .min(t.valid_rect.height() - y)
            .min((16384 / w.max(1) / self.shadows.stack.map_or(1, |(_, n)| u32::from(n))).max(1));
        Some([t.tile_id, y, rows, w])
    }

    /// Reduce one requested host strip. False for anything but the request.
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
        let pixels = rows as usize * width as usize;
        if id != tile
            || y != first
            || words.len() != pixels * self.shadows.stack.map_or(1, |(_, n)| usize::from(n))
        {
            return false;
        }
        // Fold source-page words with the same kernel used by the CPU sink. Chunking
        // keeps temporary reduction state below 16 KiB even for a full-width input row.
        let mut reduced = Vec::new();
        let words = if let Some((kind, scenes)) = self.shadows.stack {
            for offset in (0..pixels).step_by(128) {
                let count = (pixels - offset).min(128);
                let mut state =
                    rg_kernel::composite::Reduction::with_scenes(kind, count, scenes).unwrap();
                for (t, plane) in words.chunks_exact(pixels).enumerate() {
                    for (i, &word) in plane[offset..offset + count].iter().enumerate() {
                        if let Some(v) = rg_core::r32ui::decode(word) {
                            state.fold(i, rg_core::SceneIndex(t as u16), v, 0.);
                        }
                    }
                }
                let mut out = [0; 4 * 128];
                state.write_words(&mut out[..count * 4]);
                reduced.extend(
                    out[..count * 4]
                        .chunks_exact(4)
                        .map(|w| u32::from_le_bytes(w.try_into().unwrap())),
                );
            }
            reduced.as_slice()
        } else {
            words
        };
        let t = self.shadows.queue[0];
        let partial = self.shadows.partial.get_or_insert_with(|| TileAnalytics {
            histogram: bins.map(|(lo, hi, n)| Histogram::new(lo, hi, n)),
            ..Default::default()
        });
        let mut strip =
            rg_kernel::HistogramStrip::with_sketch(&mut partial.sketch, partial.histogram.as_mut());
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
        strip.finish();
        self.shadows.row += rows;
        let end = self.shadows.row;
        let height = t.valid_rect.height();
        if end.is_multiple_of(band) || end == height {
            let partial = self.shadows.partial.take().expect("started above");
            self.add_strip(t, y - y % band, partial, u32::from(end != height));
        }
        if end == height {
            self.shadows.queue.pop_front();
            self.shadows.row = 0;
        }
        true
    }

    /// `strips_left` is the tile's count of strips still unexecuted, from
    /// the unit table, after this one.
    pub(super) fn add_strip(
        &mut self,
        tile: NativeTileSpec,
        y0: u32,
        partial: TileAnalytics,
        strips_left: u32,
    ) {
        let group = self.groups[tile.tile_id as usize];
        let sum = self
            .sums
            .entry((group, RowMajor(tile.coord())))
            .or_insert_with(|| TileReduction {
                tile_id: Some(tile.tile_id),
                ..Default::default()
            });
        sum.pending.insert(y0, partial);
        if strips_left == 0 {
            sum.fold_pending();
        }
    }

    pub(super) fn finish(self, cache: Option<&mut HistogramCache>, merged: &mut TileAnalytics) {
        self.finish_tiles(cache, Some(merged));
    }

    pub(super) fn cache_tiles(self, cache: &mut HistogramCache) {
        self.finish_tiles(Some(cache), None);
    }

    fn finish_tiles(
        self,
        mut cache: Option<&mut HistogramCache>,
        mut merged: Option<&mut TileAnalytics>,
    ) {
        for ((group, RowMajor(key)), tile) in self.sums {
            let mut tile = tile;
            if !self.stale {
                debug_assert!(tile.pending.is_empty());
            }
            if let Some(hit) = tile.cached {
                if let Some(dst) = merged.as_deref_mut() {
                    hit.merge_into(dst);
                }
                continue;
            }
            tile.fold_pending();
            let Some(hist) = tile.hist else {
                continue;
            };
            if let Some(dst) = merged.as_deref_mut() {
                dst.merge(&hist);
            }
            if !self.stale
                && let Some(cache) = cache.as_deref_mut()
                && let Some(&id) = self.layers.get(&group)
                && let Some(tile_id) = tile.tile_id
                && let Some(clip) = ClipKey::from_mask(&self.masks[tile_id as usize])
            {
                cache.remember((id, key), clip, hist);
            }
        }
    }
}

impl NativeStats {
    pub(super) fn observe_camera_view(&mut self, view: &rg_plan::NativeView) {
        self.tiles_visible = view.tiles.len() as u64;
        self.mesh_verts = view.tiles.iter().map(|t| t.vertices.len() as u64).sum();
        self.mesh_tris = view
            .tiles
            .iter()
            .map(|t| (t.indices.len() / 3) as u64)
            .sum();
        self.max_err_micro_px = view.max_err_micro_px.into();
    }

    /// A paged view draws one mesh per scene instead of one per tile.
    pub(super) fn observe_scene_mesh(&mut self, mesh: Option<&rg_plan::SceneMesh>) {
        self.mesh_verts = mesh.map_or(0, |m| m.vertices.len() as u64);
        self.mesh_tris = mesh.map_or(0, |m| (m.indices.len() / 3) as u64);
        if let Some(m) = mesh {
            self.max_err_micro_px = self.max_err_micro_px.max((m.error * 1e6).ceil() as u64);
        }
    }

    pub(super) fn observe_view(&mut self, view: &rg_mosaic::MosaicView) {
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
    scenes: &[rg_mosaic::MosaicScene],
    camera: rg_plan::Camera3857,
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
        let mut sources = BTreeSet::new();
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

/// Build `(highest_scene_idx, declared_band_idx)` for each source so Phase 1
/// header discovery finishes top-most scenes first in declared band order, even
/// when sources are shared across scenes or have non-monotonic `SourceId`s.
fn header_priority<'a>(
    scenes: impl IntoIterator<Item = &'a rg_mosaic::MosaicScene>,
) -> BTreeMap<SourceId, (usize, usize)> {
    let mut map = BTreeMap::new();
    for (scene_idx, scene) in scenes.into_iter().enumerate() {
        for (band_idx, input) in scene.inputs.iter().enumerate() {
            map.entry(input.source)
                .and_modify(|(best_scene, best_band)| {
                    if scene_idx > *best_scene {
                        *best_scene = scene_idx;
                        *best_band = band_idx;
                    }
                })
                .or_insert((scene_idx, band_idx));
        }
    }
    map
}

/// Fair HTTP slots across the visible mosaic scenes plus their discovery-probe shares.
pub(super) struct MosaicSlots {
    slots: rg_transport::SceneSlots,
    probe_shares: BTreeMap<SourceId, usize>,
    header_priority: BTreeMap<SourceId, (usize, usize)>,
}

impl MosaicSlots {
    pub fn series(scenes: &[rg_mosaic::MosaicScene]) -> Self {
        let sources: BTreeSet<_> = scenes
            .iter()
            .flat_map(|s| s.inputs.iter().map(|b| b.source))
            .collect();
        let count = sources.len();
        Self {
            slots: rg_transport::SceneSlots::new(
                scenes
                    .iter()
                    .map(|scene| scene.inputs.iter().map(|b| b.source)),
            ),
            probe_shares: sources.into_iter().map(|id| (id, count)).collect(),
            header_priority: header_priority(scenes.iter()),
        }
    }
    pub fn new(scenes: &[rg_mosaic::MosaicScene], camera: rg_plan::Camera3857) -> Self {
        let visible: Vec<_> = scenes
            .iter()
            .filter(|scene| scene.intersects(camera).unwrap_or(true))
            .collect();
        Self {
            slots: rg_transport::SceneSlots::new(
                visible
                    .iter()
                    .map(|scene| scene.inputs.iter().map(|i| i.source)),
            ),
            probe_shares: probe_shares(scenes, camera),
            header_priority: header_priority(visible),
        }
    }

    /// `(highest_scene_idx, declared_band_idx)` for top-first header dispatch.
    pub fn header_rank(&self, source: SourceId) -> Option<(usize, usize)> {
        self.header_priority.get(&source).copied()
    }

    pub fn probe_bytes(&self, source: SourceId, budget: u64) -> u64 {
        let share = self.probe_shares.get(&source).copied().unwrap_or(1);
        // Clamp at 16 KiB (matching set_coalescing's floor) so large stacks avoid extra RTTs.
        (budget / share as u64).max(16 * 1024).min(budget)
    }
}

impl std::ops::Deref for MosaicSlots {
    type Target = rg_transport::SceneSlots;
    fn deref(&self) -> &Self::Target {
        &self.slots
    }
}

impl std::ops::DerefMut for MosaicSlots {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::Rect;
    use rg_expr::Expr;

    fn tile(tx: u32) -> TileCoord {
        TileCoord { ifd: 0, tx, ty: 0 }
    }

    #[test]
    fn reduction_order_is_row_major_unlike_the_coordinate_order() {
        let at = |ifd, tx, ty| TileCoord { ifd, tx, ty };
        let mut coords = [at(1, 0, 0), at(0, 0, 1), at(0, 1, 0)];
        coords.sort();
        assert_eq!(coords, [at(0, 0, 1), at(0, 1, 0), at(1, 0, 0)]);
        coords.sort_by_key(|&c| RowMajor(c));
        assert_eq!(coords, [at(0, 1, 0), at(0, 0, 1), at(1, 0, 0)]);
    }

    #[test]
    fn nested_catalog_sources_share_the_probe_and_disjoint_sources_keep_their_budget() {
        let camera = rg_plan::Camera3857 {
            bounds: [0., 0., 10., 10.],
            width: 100,
            height: 100,
        };
        let scenes = [
            (1, [0., 0., 5., 5.]),
            (2, [1., 1., 3., 3.]),
            (3, [6., 6., 9., 9.]),
        ]
        .map(|(s, b)| rg_mosaic::MosaicScene {
            inputs: vec![InputBinding::auto(SourceId(s), 0)],
            bounds: Some(b),
        });
        let slots = MosaicSlots::new(&scenes, camera);
        assert_eq!(slots.probe_bytes(SourceId(1), 128 * 1024), 64 * 1024);
        assert_eq!(slots.probe_bytes(SourceId(2), 128 * 1024), 64 * 1024);
        assert_eq!(slots.probe_bytes(SourceId(3), 128 * 1024), 128 * 1024);
        assert_eq!(slots.probe_bytes(SourceId(1), 20 * 1024), 16 * 1024);
        assert_eq!(slots.probe_bytes(SourceId(1), 8 * 1024), 8 * 1024);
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
        for (i, (y, v)) in [(3, 1.), (2, -1e25), (0, 1e25), (1, 1.)]
            .into_iter()
            .enumerate()
        {
            let mut h = Histogram::new(0., 1., 1);
            h.sum = v;
            native.add_strip(
                t,
                y,
                TileAnalytics {
                    histogram: Some(h),
                    ..Default::default()
                },
                3 - i as u32,
            );
        }
        let mut h = TileAnalytics {
            histogram: Some(Histogram::new(0., 1., 1)),
            ..Default::default()
        };
        native.finish(Some(&mut cache), &mut h);
        assert_eq!(h.histogram.unwrap().sum.to_bits(), 1f64.to_bits());
    }

    #[test]
    fn exact_rows_survive_a_pan_and_miss_after_invalidation() {
        let spec = NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 4, 2),
        };
        let mesh =
            rg_plan::TileMesh::from_parts(spec, rg_plan::MeshLevel::Fine, [0.; 2], vec![], vec![]);
        let mut cache = HistogramCache::default();
        let program = Program::compile(&Expr::band(0)).unwrap();
        let bins = Some((-4., 4., 8));
        let run = |cache: &mut HistogramCache, row, hit: bool| {
            let mut rows = rg_plan::ClipRowsBuilder::new(2);
            for y in 0..2 {
                if row == y {
                    rows.push_spans([0..1, 2..4]);
                }
                rows.end_row();
            }
            let layer = cache.select(&[InputBinding::auto(SourceId(1), 0)], &program, bins, 2);
            let mut native =
                NativeHistogram::new(vec![rows.finish(&mesh)], &[spec], cache, Some(layer));
            native.queue_shadows(&[spec], |_| true);
            assert_eq!(native.shadow_request(2).is_none(), hit);
            if !hit {
                let words = [-2., 99., f32::NAN, 1., 2., 99., 3., 4.].map(rg_core::r32ui::encode);
                assert!(native.supply_shadow(2, bins, 0, 0, &words));
            }
            let mut total = TileAnalytics {
                histogram: Some(Histogram::new(-4., 4., 8)),
                ..Default::default()
            };
            native.finish(Some(cache), &mut total);
            cache.release_leases();
            assert!(cache.bytes <= HISTOGRAM_CACHE_BYTES);
            total
        };
        let first = run(&mut cache, 0, false);
        assert_eq!(first.sketch.invalid_count(), 1);
        assert_eq!(
            first.histogram.as_ref().unwrap().sum.to_bits(),
            (-1f64).to_bits()
        );
        assert_eq!(run(&mut cache, 1, false).sketch.valid_count(), 3);
        let again = run(&mut cache, 0, true);
        assert_eq!(again.histogram, first.histogram);
        assert_eq!(again.sketch, first.sketch);
        cache.invalidate(SourceId(1));
        assert_eq!(cache.bytes, 0);
        assert_eq!(run(&mut cache, 0, false).sketch, first.sketch);
    }

    #[test]
    fn off_grid_resume_only_reuses_canonical_full_tiles() {
        let tile = NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 2, 4),
        };
        let mesh =
            rg_plan::TileMesh::from_parts(tile, rg_plan::MeshLevel::Fine, [0.; 2], vec![], vec![]);
        let program = Program::compile(&Expr::band(0)).unwrap();
        let mut cache = HistogramCache::default();
        let run = |cache: &mut HistogramCache, rows: u32, complete: bool, hit: bool, full: bool| {
            let mut mask = rg_plan::ClipRowsBuilder::new(4);
            for _ in 0..4 {
                mask.push_span(0..1);
                mask.end_row();
            }
            let retained = BTreeMap::from([(0, rows)]);
            let layer = cache.select(
                &[InputBinding::auto(SourceId(1), 0)],
                &program,
                Some((0., 1., 1)),
                2,
            );
            let mut native = NativeHistogram::grouped(
                vec![if full {
                    ClipMask::Full
                } else {
                    mask.finish(&mesh)
                }],
                &[tile],
                vec![0],
                BTreeMap::from([(0, layer)]),
                cache,
                |_, t| NativeHistogram::canonical_bands(t, &retained, 2, true, || complete),
            );
            assert_eq!(matches!(native.masks[0], ClipMask::Empty), hit);
            let blank = || TileAnalytics {
                histogram: Some(Histogram::new(0., 1., 1)),
                ..Default::default()
            };
            if !hit {
                // Two bands yield (large+1) + (-large+1) == 0. Breaking
                // after row 1 or 3 instead leaves the final 1 intact.
                let values = [1e25, 1., -1e25, 1.];
                let split = rows.min(3) as usize;
                let mut y = 0;
                while y < 4 {
                    let end = (y + 2).min(if y < split { split } else { 4 });
                    let mut strip = blank();
                    strip.histogram.as_mut().unwrap().sum = values[y..end].iter().sum();
                    native.add_strip(tile, y as u32, strip, u32::from(end != 4));
                    y = end;
                }
            }
            let mut total = blank();
            native.finish(Some(cache), &mut total);
            cache.release_leases();
            total.histogram.unwrap().sum.to_bits()
        };
        assert_eq!(run(&mut cache, 1, false, false, false), 1f64.to_bits());
        assert_eq!(cache.bytes, 0);
        assert_eq!(run(&mut cache, 0, false, false, false), 0f64.to_bits());
        assert_eq!(run(&mut cache, 4, false, false, false), 1f64.to_bits());
        assert_eq!(run(&mut cache, 2, false, true, false), 0f64.to_bits());
        assert_eq!(run(&mut cache, 4, true, true, false), 0f64.to_bits());
        // A cold off-grid full tile must leave the canonical query a miss.
        assert_eq!(run(&mut cache, 1, false, false, true), 1f64.to_bits());
        assert_eq!(run(&mut cache, 0, false, false, true), 0f64.to_bits());
        assert_eq!(run(&mut cache, 1, false, true, true), 0f64.to_bits());
        assert!(NativeHistogram::canonical_bands(
            &tile,
            &BTreeMap::from([(0, 1)]),
            2,
            false,
            || false
        ));
    }

    #[test]
    fn incoming_full_tile_displaces_a_clip_when_only_one_fits() {
        let mut cache = HistogramCache::default();
        let program = Program::compile(&Expr::band(0)).unwrap();
        let n = HISTOGRAM_CACHE_BYTES / 2 / size_of::<u64>();
        let layer = cache.select(
            &[InputBinding::auto(SourceId(1), 0)],
            &program,
            Some((0., 1., n)),
            16,
        );
        let key = (layer, tile(0));
        let reduction = || TileAnalytics {
            histogram: Some(Histogram::new(0., 1., n)),
            ..Default::default()
        };
        let clip = || ClipKey(Box::new([1, 1, 0, 1]));
        cache.remember(key, clip(), reduction());
        assert!(cache.hit(key, &clip()).is_some());
        cache.remember(key, ClipKey::default(), reduction());
        cache.release_leases();
        assert!(cache.hit(key, &ClipKey::default()).is_some());
        assert!(cache.hit(key, &clip()).is_none());
        assert!(cache.bytes <= HISTOGRAM_CACHE_BYTES);
    }

    #[test]
    fn leased_signatures_alone_cannot_exceed_the_histogram_budget() {
        let mut cache = HistogramCache::default();
        let program = Program::compile(&Expr::band(0)).unwrap();
        let n = HISTOGRAM_CACHE_BYTES / 2 / size_of::<InputBinding>();
        let inputs = vec![InputBinding::auto(SourceId(1), 0); n];
        let a = cache.select(&inputs, &program, None, 16);
        let b = cache.select(&inputs, &program, None, 32);
        assert!(cache.layers.contains_key(&a));
        assert!(!cache.layers.contains_key(&b));
        assert!(cache.bytes <= HISTOGRAM_CACHE_BYTES);
        cache.release_leases();
        assert_eq!(cache.bytes, 0);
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
        let h = TileAnalytics {
            histogram: Some(Histogram::new(0., 1., n)),
            ..Default::default()
        };
        let k1 = (a, tile(0));
        let k2 = (a, tile(1));
        cache.remember(k1, ClipKey::default(), h.clone());
        cache.remember(k2, ClipKey::default(), h.clone());
        assert!(cache.lookup(k1).is_some());
        let b = layer(&mut cache, 2);
        let k3 = (b, tile(0));
        cache.remember(k3, ClipKey::default(), h);
        assert!(cache.bytes <= HISTOGRAM_CACHE_BYTES);
        assert!(cache.lookup(k2).is_none());
        assert!(cache.lookup(k1).is_some());
        cache.invalidate(SourceId(1));
        assert!(cache.lookup(k1).is_none());
        assert!(cache.lookup(k3).is_some());
        cache.invalidate(SourceId(2));
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn trim_never_evicts_a_layer_referenced_by_a_live_native_histogram() {
        let mut cache = HistogramCache::default();
        let program = Program::compile(&Expr::band(0)).unwrap();
        let n = 300_000; // one fits, two exceed 4 MiB
        let layer = |cache: &mut HistogramCache, id| {
            cache.select(
                &[InputBinding::auto(SourceId(id), 0)],
                &program,
                Some((0., 1., n)),
                16,
            )
        };
        let spec = NativeTileSpec {
            tile_id: 0,
            primary_ifd: 0,
            tx: 0,
            ty: 0,
            valid_rect: Rect::new(0, 0, 1, 1),
        };
        let analytics = || TileAnalytics {
            histogram: Some(Histogram::new(0., 1., n)),
            ..Default::default()
        };
        let a = layer(&mut cache, 1);
        cache.remember((a, tile(0)), ClipKey::default(), analytics());
        // One cached tile and one still to be computed.
        let fresh = NativeTileSpec {
            tile_id: 1,
            tx: 1,
            ..spec
        };
        let mut native = NativeHistogram::new(
            vec![ClipMask::Full, ClipMask::Full],
            &[spec, fresh],
            &mut cache,
            Some(a),
        );
        // Another layer's tile evicts every tile of `a`, but not `a` itself.
        let b = layer(&mut cache, 2);
        cache.remember((b, tile(0)), ClipKey::default(), analytics());
        assert!(cache.lookup((a, tile(0))).is_none());
        assert!(cache.layers.contains_key(&a));
        // So the live reduction can still publish into it.
        native.add_strip(fresh, 0, analytics(), 0);
        native.finish(Some(&mut cache), &mut analytics());
        assert!(cache.lookup((a, tile(1))).is_some());
        assert!(cache.bytes <= HISTOGRAM_CACHE_BYTES);
        // Released, an emptied layer is dropped like any other.
        cache.remember((b, tile(0)), ClipKey::default(), analytics());
        assert!(cache.layers.contains_key(&a));
        cache.release_leases();
        assert!(!cache.layers.contains_key(&a));
        assert!(cache.layers.contains_key(&b));
    }

    #[test]
    fn selecting_a_layer_keeps_earlier_empty_leases_until_release() {
        let mut cache = HistogramCache::default();
        let program = Program::compile(&Expr::band(0)).unwrap();
        let ids = [1, 2, 3]
            .map(|id| cache.select(&[InputBinding::auto(SourceId(id), 0)], &program, None, 16));
        assert!(ids.iter().all(|id| cache.layers.contains_key(id)));
        cache.release_leases();
        assert!(cache.layers.is_empty() && cache.leased.is_empty());
        assert_eq!(cache.bytes, 0);
    }
}
