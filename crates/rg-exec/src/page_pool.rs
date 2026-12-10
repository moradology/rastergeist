//! The GPU page pool (Manifest v4): one immutable `TEXTURE_2D_ARRAY` of
//! fixed-size pages, and the allocator that hands its slots to pages.
//!
//! A *page* is a `P x P` block of one IFD's texels, aligned to that IFD's texel
//! lattice (independent of TIFF tiles): page `(px, py)` holds texels
//! `[px * P, (px + 1) * P) x [py * P, (py + 1) * P)`. A *slot* is where a
//! resident page lives in the pool: layer `slot >> 2a`, atlas cell
//! `slot & (4^a - 1)` of that layer, texel origin
//! `((cell & (2^a - 1)) * P, (cell >> a) * P)`. Every sample is a manual
//! `texelFetch`, so atlas cells need no padding.
use crate::residency::GroupId;

/// POOL format tag. Values 0 and 1 are the original v4 encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PoolFormat {
    R32ui,
    Rgba8,
    R8ui,
    R16ui,
    R16i,
    R32f,
}

impl PoolFormat {
    pub fn bytes_per_texel(self) -> u64 {
        match self {
            Self::R8ui => 1,
            Self::R16ui | Self::R16i => 2,
            _ => 4,
        }
    }
    pub fn slot_bytes(self, page_log2: u8) -> u64 {
        self.bytes_per_texel() << (2 * page_log2)
    }
}

impl From<bool> for PoolFormat {
    fn from(rgba: bool) -> Self {
        if rgba { Self::Rgba8 } else { Self::R32ui }
    }
}
/// Largest atlas side per layer, whatever the device allows.
const MAX_ATLAS_SIDE: u32 = 4096;
/// A page-table entry addresses its slot in 15 bits.
pub(crate) const MAX_SLOTS: u32 = 1 << 15;

/// The shape of the pool texture: `(2^a * P) x (2^a * P) x layers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolGeometry {
    /// `log2 P`.
    pub page_log2: u8,
    /// `a`: each layer is an atlas of `2^a x 2^a` pages.
    pub atlas_log2: u8,
    pub layers: u16,
    pub format: PoolFormat,
}

impl PoolGeometry {
    pub fn page(&self) -> u32 {
        1 << self.page_log2
    }

    pub fn slots(&self) -> u32 {
        u32::from(self.layers) << (2 * self.atlas_log2)
    }

    /// Texels along one side of a layer.
    pub fn side(&self) -> u32 {
        self.page() << self.atlas_log2
    }

    /// `texStorage3D` bytes: no gutter, one mip level.
    pub fn bytes(&self) -> u64 {
        let side = u64::from(self.side());
        u64::from(self.layers) * side * side * self.format.bytes_per_texel()
    }

    /// Bytes of one page.
    pub fn page_bytes(page_log2: u8) -> u64 {
        PoolFormat::R32ui.slot_bytes(page_log2)
    }

    /// The pool for a layer that can use at most `demand` pages, inside
    /// `bytes` and the device limits: the smallest atlas whose layer count
    /// fits `max_layers`. `None` if not even one page fits.
    ///
    /// A pool bounded by the budget rounds its layers down, so it never
    /// exceeds `bytes`; one bounded by `demand` rounds up to hold every page.
    pub fn choose(
        bytes: u64,
        demand: u64,
        page_log2: u8,
        max_texture: u32,
        max_layers: u32,
        format: impl Into<PoolFormat>,
    ) -> Option<Self> {
        let format = format.into();
        let affordable = bytes / format.slot_bytes(page_log2);
        let pages = affordable.min(demand).min(u64::from(MAX_SLOTS));
        let side_limit = max_texture.min(MAX_ATLAS_SIDE);
        let max_layers = u64::from(max_layers.clamp(1, u32::from(u16::MAX)));
        if pages == 0 || (1u32 << page_log2) > side_limit {
            return None;
        }
        let mut best = None;
        for atlas_log2 in 0u8.. {
            if (1u64 << (page_log2 + atlas_log2)) > u64::from(side_limit) {
                break;
            }
            let shift = 2 * u32::from(atlas_log2);
            // Whole layers the budget affords, and whole layers the slot index addresses.
            let ceiling = (affordable >> shift).min(u64::from(MAX_SLOTS) >> shift);
            if ceiling == 0 {
                break;
            }
            let needed = pages.div_ceil(1 << shift);
            best = Some(Self {
                page_log2,
                atlas_log2,
                layers: needed.min(ceiling).min(max_layers) as u16,
                format,
            });
            if needed <= max_layers {
                break;
            }
        }
        best
    }
}

/// A pool slot index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Slot(pub u16);

/// A page of one level of one binding group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PageKey {
    pub(crate) group: GroupId,
    pub ifd: u16,
    pub px: u32,
    pub py: u32,
}

/// Slot ownership: a LIFO free list, and each slot's owner. The owner table
/// doubles as the divergence oracle (`MAP` requires a free slot).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotAllocator {
    free: Vec<Slot>,
    owner: Vec<Option<PageKey>>,
}

impl SlotAllocator {
    /// Every slot of a pool of `slots` slots is free; the lowest is handed out first.
    pub fn reset(&mut self, slots: u32) {
        self.owner = vec![None; slots as usize];
        self.free = (0..slots).rev().map(|s| Slot(s as u16)).collect();
    }

    pub fn alloc(&mut self, key: PageKey) -> Option<Slot> {
        let slot = self.free.pop()?;
        self.owner[usize::from(slot.0)] = Some(key);
        Some(slot)
    }

    pub fn release(&mut self, slot: Slot) {
        let had = self.owner[usize::from(slot.0)].take();
        debug_assert!(had.is_some(), "double free of {slot:?}");
        self.free.push(slot);
    }

    pub fn free(&self) -> usize {
        self.free.len()
    }

    pub fn owner(&self, slot: Slot) -> Option<PageKey> {
        self.owner.get(usize::from(slot.0)).copied().flatten()
    }

    #[cfg(test)]
    pub fn slots(&self) -> usize {
        self.owner.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn choose(bytes: u64, page_log2: u8, max_layers: u32) -> (u32, u8, u16) {
        let g = PoolGeometry::choose(bytes, u64::MAX, page_log2, 16384, max_layers, false).unwrap();
        assert!(g.bytes() <= bytes, "{g:?} exceeds {bytes}");
        (g.side(), g.atlas_log2, g.layers)
    }

    /// The pool geometry table of RFC #68 section 2.1.
    #[test]
    fn pool_geometry_follows_the_budget_and_the_layer_limit() {
        assert_eq!(choose(24 * MIB, 8, 256), (256, 0, 96));
        assert_eq!(choose(48 * MIB, 8, 256), (256, 0, 192));
        assert_eq!(choose(48 * MIB, 7, 256), (256, 1, 192));
        assert_eq!(choose(48 * MIB, 7, 2048), (128, 0, 768));
        assert_eq!(choose(96 * MIB, 8, 256), (512, 1, 96));
        assert_eq!(choose(96 * MIB, 8, 2048), (256, 0, 384));
        assert_eq!(choose(168 * MIB, 8, 256), (512, 1, 168));
        assert_eq!(choose(168 * MIB, 8, 2048), (256, 0, 672));
    }

    #[test]
    fn a_small_layer_gets_a_pool_of_its_own_size_within_the_device_limits() {
        // 20 pages on a device with 4 layers: two 4x4 atlases hold them all.
        let g = PoolGeometry::choose(64 * MIB, 20, 4, 2048, 4, false).unwrap();
        assert_eq!((g.atlas_log2, g.layers, g.slots()), (2, 2, 32));
        // The same layer with layers to spare is a plain array.
        let g = PoolGeometry::choose(64 * MIB, 20, 4, 2048, 2048, true).unwrap();
        assert_eq!(
            (g.atlas_log2, g.layers, g.format),
            (0, 20, PoolFormat::Rgba8)
        );
        // The budget still bounds a demand it cannot hold.
        let g = PoolGeometry::choose(5 * 1024, 20, 4, 2048, 2048, false).unwrap();
        assert_eq!((g.atlas_log2, g.layers), (0, 5));
        assert!(g.bytes() <= 5 * 1024);
    }

    #[test]
    fn no_pool_fits_without_a_page_and_limits_bound_the_rest() {
        assert_eq!(PoolGeometry::choose(1023, 20, 4, 2048, 4, false), None);
        assert_eq!(PoolGeometry::choose(MIB, 0, 4, 2048, 4, false), None);
        assert_eq!(PoolGeometry::choose(MIB, 20, 8, 128, 4, false), None);
        // More pages than the device can address: the largest atlas, every layer.
        let g = PoolGeometry::choose(u64::MAX, u64::MAX, 8, 2048, 2, false).unwrap();
        assert_eq!((g.side(), g.layers, g.slots()), (2048, 2, 128));
        // Never more slots than a page-table entry addresses.
        let g = PoolGeometry::choose(u64::MAX, u64::MAX, 4, 16384, 2048, false).unwrap();
        assert!(g.slots() <= MAX_SLOTS, "{g:?}");
    }

    #[test]
    fn slots_are_unique_and_reused_lifo() {
        let key = |px| PageKey {
            group: GroupId::default(),
            ifd: 0,
            px,
            py: 0,
        };
        let mut slots = SlotAllocator::default();
        slots.reset(3);
        let a = slots.alloc(key(0)).unwrap();
        let b = slots.alloc(key(1)).unwrap();
        let c = slots.alloc(key(2)).unwrap();
        assert_eq!([a, b, c], [Slot(0), Slot(1), Slot(2)]);
        assert_eq!(slots.alloc(key(3)), None);
        assert_eq!(slots.owner(b), Some(key(1)));
        slots.release(b);
        assert_eq!((slots.free(), slots.owner(b)), (1, None));
        assert_eq!(slots.alloc(key(4)), Some(b));
        assert_eq!(slots.slots(), 3);
    }
}

#[cfg(test)]
mod native_format_tests {
    use super::*;
    #[test]
    fn typed_slots_exactly_exhaust_the_budget() {
        for (format, bytes) in [
            (PoolFormat::R8ui, 1),
            (PoolFormat::R16ui, 2),
            (PoolFormat::R16i, 2),
            (PoolFormat::R32f, 4),
            (PoolFormat::R32ui, 4),
        ] {
            for log2 in 3..=8 {
                let per_slot = (1u64 << (2 * log2)) * bytes;
                assert!(PoolGeometry::choose(per_slot - 1, 1, log2, 4096, 256, format).is_none());
                let pool = PoolGeometry::choose(per_slot * 12, 12, log2, 4096, 3, format).unwrap();
                assert_eq!(pool.slots(), 12);
                assert_eq!(pool.bytes(), per_slot * 12);
            }
        }
    }
}
