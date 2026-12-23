//! Format-independent access to logical levels and physical object ranges.
use crate::{BandLayout, BlockSpec, GcpPoly, GeoKeys, MaskIfdMeta, TiffIfdMeta, TiffIndex};
pub use rg_core::ObjectId;
use rg_core::{Affine2D, SampleType};

#[derive(Debug, Clone, PartialEq)]
pub enum BlockLocation {
    Data {
        object: ObjectId,
        offset: u64,
        len: u32,
    },
    Fill {
        value: Option<f64>,
    },
    Unresolved {
        shard_key: String,
        object: ObjectId,
    },
}

/// Indices of the non-spatial axes in their metadata order (zero-based).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlaneSel(pub Vec<u32>);

mod indexed;
pub mod tiff;
pub use indexed::*;

/// Pixel-edge geometry and logical sample shape. Embedded directly in a TIFF
/// directory or stored once per array, independent of physical chunk count.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelIndex {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_across: u32,
    pub tiles_down: u32,
    pub sample_type: SampleType,
    pub samples_per_pixel: u16,
    pub pixel_to_crs: Affine2D,
    pub crs_to_pixel: Affine2D,
    pub gcp_poly: Option<GcpPoly>,
}

/// Directory node identity is independent of the object containing its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PageId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PayloadId(pub u32);
/// Sparse cells are invalid. Fill cells carry a sample subject to normal nodata rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlockAddress {
    Whole {
        object: ObjectId,
        max_bytes: u32,
    },
    Inline {
        payload: PayloadId,
    },
    Range {
        object: ObjectId,
        offset: u64,
        len: u32,
    },
    Pending {
        page: PageId,
    },
    Fill {
        value: f64,
    },
    Sparse,
}
#[derive(Clone, Copy, Debug)]
pub struct LocatedBlock {
    pub block_idx: u32,
    pub band_offset: u16,
    pub spec: BlockSpec,
    pub address: BlockAddress,
}
#[derive(Debug, Clone, Copy)]
pub enum GridRegistration<'a> {
    Geographic {
        crs: &'a GeoKeys,
        reference_level: u16,
        affine: Affine2D,
    },
    Pixel {
        scale: [f64; 2],
        y_up: bool,
    },
    Unsupported,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeBlocks {
    Padded,
    ClippedRows,
}

#[derive(Debug, Clone)]
pub enum SourceIndex {
    Tiff(TiffIndex),
    #[cfg(feature = "zarr")]
    Zarr(crate::ZarrIndex),
    Indexed(Box<IndexedRaster>),
}
/// Common contract for backend conformance checks. Production planners own
/// concrete SourceIndex values and never dispatch through a trait object.
pub trait RasterSourceIndex {
    fn level_count(&self) -> usize;
    fn level(&self, level: u16) -> Option<&LevelIndex>;
    fn locate(&self, level: u16, x: u32, y: u32, band: u16) -> Option<LocatedBlock>;
    fn retained_meta_bytes(&self) -> u64;
}
impl RasterSourceIndex for TiffIndex {
    fn level_count(&self) -> usize {
        self.ifds.len()
    }
    fn level(&self, l: u16) -> Option<&LevelIndex> {
        Some(&self.ifds.get(l as usize)?.level)
    }
    fn locate(&self, l: u16, x: u32, y: u32, band: u16) -> Option<LocatedBlock> {
        self.locate(l, x, y, band)
    }
    fn retained_meta_bytes(&self) -> u64 {
        self.retained_meta_bytes()
    }
}
#[cfg(feature = "zarr")]
impl RasterSourceIndex for crate::ZarrIndex {
    fn level_count(&self) -> usize {
        self.levels.len()
    }
    fn level(&self, l: u16) -> Option<&LevelIndex> {
        self.levels.get(l as usize)
    }
    fn locate(&self, l: u16, x: u32, y: u32, band: u16) -> Option<LocatedBlock> {
        self.locate(l, x, y, band)
    }
    fn retained_meta_bytes(&self) -> u64 {
        self.retained_meta_bytes()
    }
}
impl RasterSourceIndex for IndexedRaster {
    fn level_count(&self) -> usize {
        1
    }
    fn level(&self, l: u16) -> Option<&LevelIndex> {
        (l == 0).then_some(&self.level)
    }
    fn locate(&self, l: u16, x: u32, y: u32, band: u16) -> Option<LocatedBlock> {
        self.locate(l, x, y, band)
    }
    fn retained_meta_bytes(&self) -> u64 {
        self.retained_meta_bytes()
    }
}
impl From<TiffIndex> for SourceIndex {
    fn from(index: TiffIndex) -> Self {
        Self::Tiff(index)
    }
}
#[cfg(feature = "zarr")]
impl From<crate::ZarrIndex> for SourceIndex {
    fn from(index: crate::ZarrIndex) -> Self {
        Self::Zarr(index)
    }
}
impl SourceIndex {
    #[inline]
    pub fn levels(&self) -> usize {
        match self {
            Self::Tiff(i) => i.level_count(),
            #[cfg(feature = "zarr")]
            Self::Zarr(i) => i.level_count(),
            Self::Indexed(i) => i.level_count(),
        }
    }
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &LevelIndex> + ExactSizeIterator {
        (0..self.levels()).map(|idx| self.level_at(idx).unwrap())
    }
    #[inline]
    pub fn level_at(&self, idx: usize) -> Option<&LevelIndex> {
        self.level(idx.try_into().ok()?)
    }
    #[inline]
    pub fn level(&self, level: u16) -> Option<&LevelIndex> {
        match self {
            Self::Tiff(i) => i.level(level),
            #[cfg(feature = "zarr")]
            Self::Zarr(i) => i.level(level),
            Self::Indexed(i) => i.level(level),
        }
    }
    pub fn geo_keys(&self) -> &GeoKeys {
        match self {
            Self::Tiff(i) => &i.geo_keys,
            #[cfg(feature = "zarr")]
            Self::Zarr(i) => &i.geo_keys,
            Self::Indexed(i) => &i.keys,
        }
    }
    pub fn epsg(&self) -> Option<u16> {
        match self {
            Self::Tiff(i) => i.epsg(),
            #[cfg(feature = "zarr")]
            Self::Zarr(i) => i.epsg(),
            Self::Indexed(i) => i.keys.projected_cs_type.or(i.keys.geographic_type),
        }
    }
    pub fn has_geo_transform(&self) -> bool {
        match self {
            Self::Tiff(i) => i.has_geo_transform(),
            #[cfg(feature = "zarr")]
            Self::Zarr(i) => i.georef == crate::Georef::Affine,
            Self::Indexed(i) => i.geographic,
        }
    }
    pub fn is_pixel_grid(&self) -> bool {
        matches!(self,Self::Indexed(i) if !i.geographic)
    }
    pub fn reference_level(&self, level: u16) -> Option<u16> {
        let l = self.level(level)?;
        let b = self.level(0)?;
        Some(
            if l.width <= b.width
                && l.height <= b.height
                && (l.width < b.width || l.height < b.height)
            {
                0
            } else {
                level
            },
        )
    }
    pub fn registration(&self, level: u16) -> GridRegistration<'_> {
        let Some(reference_level) = self.reference_level(level) else {
            return GridRegistration::Unsupported;
        };
        if let Self::Indexed(i) = self
            && !i.geographic
        {
            return GridRegistration::Pixel {
                scale: [1., 1.],
                y_up: false,
            };
        }
        if !self.has_geo_transform() {
            return GridRegistration::Unsupported;
        }
        GridRegistration::Geographic {
            reference_level,
            crs: self.geo_keys(),
            affine: self.level(reference_level).unwrap().pixel_to_crs,
        }
    }
    pub fn edge(&self, l: u16) -> EdgeBlocks {
        if self.tiff_level(l).is_some_and(|d| d.is_stripped)
            || matches!(self,Self::Indexed(i) if i.clip_rows)
        {
            EdgeBlocks::ClippedRows
        } else {
            EdgeBlocks::Padded
        }
    }
    pub fn geotransform(&self, l: u16) -> Option<Affine2D> {
        self.has_geo_transform()
            .then(|| self.level(l).map(|d| d.pixel_to_crs))?
    }
    /// Resolve the physical key and plane without allocating a URL or directory page.
    #[inline]
    pub fn locate(&self, l: u16, x: u32, y: u32, band: u16) -> Option<LocatedBlock> {
        match self {
            Self::Tiff(i) => i.locate(l, x, y, band),
            #[cfg(feature = "zarr")]
            Self::Zarr(i) => i.locate(l, x, y, band),
            Self::Indexed(i) => i.locate(l, x, y, band),
        }
    }
    pub fn block_spec(&self, l: u16, idx: u32, nodata: Option<f64>) -> Option<BlockSpec> {
        match self {
            Self::Tiff(i) => {
                let d = i.ifds.get(l as usize)?;
                d.tile_byte_counts.get(idx as usize)?;
                Some(BlockSpec::from_ifd(d, idx, nodata))
            }
            #[cfg(feature = "zarr")]
            Self::Zarr(i) => i.block_spec(l, idx, nodata),
            Self::Indexed(i) => i.spec(l, idx),
        }
    }
    pub fn spec(&self, l: u16, idx: u32) -> Option<BlockSpec> {
        let nd = match self {
            Self::Tiff(i) => i.nodata_f64.or_else(|| i.nodata.map(f64::from)),
            _ => None,
        };
        self.block_spec(l, idx, nd)
    }
    #[inline]
    pub fn band_offset(&self, l: u16, band: u16) -> Option<u16> {
        match self {
            Self::Tiff(i) => {
                let d = i.ifds.get(l as usize)?;
                (band < d.samples_per_pixel).then_some(if d.band_layout() == BandLayout::Together {
                    band
                } else {
                    0
                })
            }
            #[cfg(feature = "zarr")]
            Self::Zarr(i) => i.plane_for(l, band),
            Self::Indexed(i) => (l == 0 && band < i.level.samples_per_pixel).then_some(band),
        }
    }
    pub fn retained_meta_bytes(&self) -> u64 {
        match self {
            Self::Tiff(i) => i.retained_meta_bytes(),
            #[cfg(feature = "zarr")]
            Self::Zarr(i) => i.retained_meta_bytes(),
            Self::Indexed(i) => i.retained_meta_bytes(),
        }
    }
    /// Sidecar records are currently defined only for TIFF data directories.
    pub fn stats_block_count(&self, l: u16) -> Option<usize> {
        Some(self.tiff_level(l)?.tile_offsets.len())
    }
    pub fn compressed_cost(&self, l: u16, idx: u32) -> Option<(u32, usize)> {
        let d = self.tiff_level(l)?;
        Some((
            *d.tile_byte_counts.get(idx as usize)?,
            d.encoding().cost_class(),
        ))
    }
    pub fn eligible_mask(&self, l: u16) -> Option<&MaskIfdMeta> {
        let level = self.level(l)?;
        let mask = self.mask(l)?;
        ((mask.width, mask.height) == (level.width, level.height)
            && mask.decodable()
            && self.stats_block_count(l)? <= 1 << 31)
            .then_some(mask)
    }
    #[inline]
    pub fn tiff_level(&self, l: u16) -> Option<&TiffIfdMeta> {
        if let Self::Tiff(i) = self {
            i.ifds.get(l as usize)
        } else {
            None
        }
    }
    #[inline]
    pub fn mask(&self, l: u16) -> Option<&MaskIfdMeta> {
        self.tiff_level(l)?.mask_ifd.as_deref()
    }
    #[inline]
    pub fn extras(&self, l: u16) -> &[u16] {
        self.tiff_level(l).map_or(&[], |d| &d.extra_samples)
    }
    /// First alpha sample paired with `band`, and whether it premultiplies `band`. Alpha
    /// samples have no pair. Unspecified (0) extra samples do: a grayscale-tagged stack
    /// declares every band after its first that way. TIFF defines associated alpha for color
    /// only, so those keep their stored values.
    pub fn alpha(&self, l: u16, band: u16) -> Option<(u16, bool)> {
        let ifd = self.tiff_level(l)?;
        let first = usize::from(ifd.samples_per_pixel).checked_sub(ifd.extra_samples.len())?;
        let extra = usize::from(band).checked_sub(first);
        if extra.is_some_and(|i| matches!(ifd.extra_samples.get(i), None | Some(1 | 2))) {
            return None;
        }
        ifd.extra_samples.iter().enumerate().find_map(|(i, &kind)| {
            matches!(kind, 1 | 2).then_some(((first + i) as u16, kind == 1 && extra.is_none()))
        })
    }
    pub fn jpeg_tables(&self, l: u16) -> Option<&[u8]> {
        self.tiff_level(l)?.jpeg_tables.as_deref()
    }
    pub fn opaque(&self) -> bool {
        matches!(self,Self::Tiff(i) if tiff::opaque(i))
    }
    pub fn complete_directory(&self, l: u16) -> bool {
        let Some(d) = self.tiff_level(l) else {
            return false;
        };
        let planes = if d.band_layout() == BandLayout::Separate {
            d.samples_per_pixel
        } else {
            1
        };
        let expected = u128::from(d.tiles_across) * u128::from(d.tiles_down) * u128::from(planes);
        d.tile_offsets.len() as u128 == expected && d.tile_byte_counts.len() as u128 == expected
    }
    pub fn dense(&self, l: u16) -> bool {
        let Some(d) = self.tiff_level(l) else {
            return false;
        };
        d.tile_summary.map_or_else(
            || !d.tile_byte_counts.contains(&0) && !d.tile_offsets.contains(&0),
            |s| s.all_present && s.min_data_offset != Some(0),
        )
    }
    pub fn level_boundaries(&self, object: ObjectId) -> Vec<u64> {
        if let Self::Tiff(i) = self
            && object == ObjectId::ROOT
        {
            return tiff::physical_level_boundaries(i);
        }
        Vec::new()
    }
    pub fn block(&self, l: u16, x: u32, y: u32, plane: &PlaneSel) -> Option<(u32, BlockLocation)> {
        #[cfg(feature = "zarr")]
        if let Self::Zarr(i) = self {
            return i.block(l, x, y, i.band(l, &plane.0)?);
        }
        let b = match plane.0.as_slice() {
            [] => 0,
            [b] => u16::try_from(*b).ok()?,
            _ => return None,
        };
        let loc = self.locate(l, x, y, b)?;
        Some((
            loc.block_idx,
            match loc.address {
                BlockAddress::Range {
                    object,
                    offset,
                    len,
                } => BlockLocation::Data {
                    object,
                    offset,
                    len,
                },
                BlockAddress::Sparse => BlockLocation::Fill { value: None },
                BlockAddress::Fill { value } => BlockLocation::Fill { value: Some(value) },
                BlockAddress::Whole { .. }
                | BlockAddress::Inline { .. }
                | BlockAddress::Pending { .. } => return None,
            },
        ))
    }
}

/// Check representability before a missing block can publish samples.
pub(crate) fn typed_fill(n: f64, dtype: SampleType) -> Option<f64> {
    let valid = match dtype {
        SampleType::Int8 => f64::from(n as i8) == n,
        SampleType::Uint8 => f64::from(n as u8) == n,
        SampleType::Int16 => f64::from(n as i16) == n,
        SampleType::Uint16 => f64::from(n as u16) == n,
        SampleType::Int32 => f64::from(n as i32) == n,
        SampleType::Uint32 => f64::from(n as u32) == n,
        SampleType::Float32 => !n.is_finite() || (n as f32).is_finite(),
        SampleType::Float64 => true,
        _ => false,
    };
    valid.then(|| {
        if dtype == SampleType::Float32 {
            f64::from(n as f32)
        } else {
            n
        }
    })
}
