use super::{BlockAddress, LocatedBlock, ObjectId};
use crate::{BandLayout, BlockSpec, CogIndex, TileLocation, tile_block_index};
pub(super) fn opaque(cog: &CogIndex) -> bool {
    use cogzilla_raster::SampleType::*;
    cog.nodata.is_none()
        && cog.nodata_f64.is_none()
        && cog.nodata_i64.is_none()
        && cog.nodata_u64.is_none()
        && cog.nodata_raw.is_none()
        && cog.ifds.iter().all(|i| {
            matches!(
                i.sample_type,
                Bool | Uint1
                    | Uint4
                    | Uint8
                    | Int8
                    | Uint12
                    | Uint16
                    | Int16
                    | Uint32
                    | Int32
                    | Uint64
                    | Int64
            ) && i.extra_samples.is_empty()
                && i.mask_ifd.is_none()
                && !i.tile_byte_counts.contains(&0)
                && !i.tile_offsets.contains(&0)
        })
}

pub fn physical_level_boundaries(cog: &CogIndex) -> Vec<u64> {
    if cog.ifds.len() < 2 {
        return Vec::new();
    }
    // Most COGs store each level in a disjoint region. For those, keep only
    // one boundary per level and avoid allocating a second full tile index.
    let mut extents: Vec<_> = cog
        .ifds
        .iter()
        .filter_map(|meta| {
            if let Some(summary) = meta.tile_summary {
                return summary.min_data_offset.zip(summary.max_data_offset);
            }
            let mut offsets = meta
                .tile_offsets
                .iter()
                .zip(&meta.tile_byte_counts)
                .filter(|(_, len)| **len > 0)
                .map(|(&offset, _)| offset);
            let first = offsets.next()?;
            Some(offsets.fold((first, first), |(lo, hi), off| (lo.min(off), hi.max(off))))
        })
        .collect();
    extents.sort_unstable();
    if extents.windows(2).all(|pair| pair[0].1 < pair[1].0) {
        return extents.into_iter().skip(1).map(|(lo, _)| lo).collect();
    }

    let mut offsets: Vec<_> = cog
        .ifds
        .iter()
        .enumerate()
        .flat_map(|(ifd, meta)| {
            meta.tile_offsets
                .iter()
                .zip(&meta.tile_byte_counts)
                .filter(|(_, len)| **len > 0)
                .map(move |(&offset, _)| (offset, ifd))
        })
        .collect();
    offsets.sort_unstable();
    offsets
        .windows(2)
        .filter(|pair| pair[0].1 != pair[1].1)
        .map(|pair| pair[1].0)
        .collect()
}

// Live objects answer incorrect offsets with 416. Check recorded indices before
// planner range arithmetic, including indices completed by live top-up reads.
pub fn index_fits(index: &CogIndex, size: u64) -> bool {
    index.ifds.iter().all(|level| {
        if let Some(summary) = level.tile_summary {
            return summary.max_data_end <= size;
        }
        level
            .tile_offsets
            .iter()
            .zip(&level.tile_byte_counts)
            .all(|(&offset, &len)| {
                len == 0
                    || offset
                        .checked_add(u64::from(len))
                        .is_some_and(|end| end <= size)
            })
    })
}

impl CogIndex {
    /// Data ranges whose first byte lies inside an already fetched header.
    pub fn prefix_ranges(&self, end: u64) -> impl Iterator<Item = (u16, u32, u64, u32)> + '_ {
        self.ifds.iter().enumerate().flat_map(move |(level, d)| {
            d.tile_offsets
                .iter()
                .zip(&d.tile_byte_counts)
                .enumerate()
                .filter_map(move |(idx, (&offset, &len))| {
                    (len != 0 && offset != 0 && offset < end).then_some((
                        level as u16,
                        idx as u32,
                        offset,
                        len,
                    ))
                })
        })
    }

    #[inline]
    pub fn locate(&self, level: u16, x: u32, y: u32, band: u16) -> Option<LocatedBlock> {
        let d = self.ifds.get(level as usize)?;
        if band >= d.samples_per_pixel {
            return None;
        }
        let (block_idx, location) = tile_block_index(d, x, y, band)?;
        if block_idx >= 1 << 31 {
            return None;
        }
        let address = match location {
            TileLocation::Data { offset, len } => BlockAddress::Range {
                object: ObjectId::ROOT,
                offset,
                len,
            },
            TileLocation::Sparse => BlockAddress::Sparse,
        };
        Some(LocatedBlock {
            block_idx,
            band_offset: if d.band_layout() == BandLayout::Together {
                band
            } else {
                0
            },
            spec: BlockSpec::from_ifd(
                d,
                block_idx,
                self.nodata_f64.or_else(|| self.nodata.map(f64::from)),
            ),
            address,
        })
    }
}
