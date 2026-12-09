//! Container-agnostic block/chunk location and metadata indexing.
//!
//! Each container format (COG, OME-TIFF, Zarr v2, Zarr v3) implements its own
//! variant on [`Locator`], exposing a normalized 5D [`ImageMeta`] (`[T, C, Z, Y, X]`)
//! and resolving `(level, chunk)` to a [`BlockLoc`].

pub use crate::tiff::OmeLocator;
use cogzilla_tiff::CogIndex;
use rg_core::{AxesDesc, BlockLoc, ImageMeta, LevelMeta, ObjectFetchMode, ObjectId};

/// Eager COG locator backed by a parsed [`CogIndex`] inside one HTTP object.
#[derive(Debug, Clone)]
pub struct CogLocator {
    object: ObjectId,
    index: CogIndex,
    meta: ImageMeta,
}

impl CogLocator {
    pub fn new(object: ObjectId, index: CogIndex) -> Self {
        let meta = cog_to_image_meta(&index);
        Self {
            object,
            index,
            meta,
        }
    }

    #[inline]
    pub fn object(&self) -> ObjectId {
        self.object
    }

    #[inline]
    pub fn index(&self) -> &CogIndex {
        &self.index
    }

    #[inline]
    pub fn meta(&self) -> &ImageMeta {
        &self.meta
    }

    /// Resolve a COG `(level, chunk)` (where `level` is the IFD index and `chunk` is the
    /// linear TIFF block index) to a [`BlockLoc`].
    pub fn locate(&self, level: u16, chunk: u64) -> BlockLoc {
        let Some(ifd) = self.index.ifds.get(usize::from(level)) else {
            return BlockLoc::Absent;
        };
        let Ok(block_idx) = usize::try_from(chunk) else {
            return BlockLoc::Absent;
        };
        let Some(&offset) = ifd.tile_offsets.get(block_idx) else {
            return BlockLoc::Absent;
        };
        let Some(&len) = ifd.tile_byte_counts.get(block_idx) else {
            return BlockLoc::Absent;
        };
        if offset == 0 || len == 0 {
            return BlockLoc::Absent;
        }
        BlockLoc::Fetch {
            object: self.object,
            mode: ObjectFetchMode::Range {
                offset,
                len: u64::from(len),
            },
        }
    }
}

/// Convert a parsed [`CogIndex`] into a container-agnostic 5D [`ImageMeta`].
pub fn cog_to_image_meta(cog: &CogIndex) -> ImageMeta {
    let levels = cog
        .ifds
        .iter()
        .map(|ifd| {
            let a = ifd.pixel_to_crs;
            let sx = a.a.hypot(a.d);
            let sy = a.b.hypot(a.e);
            LevelMeta {
                shape: [1, 1, 1, ifd.height, ifd.width],
                chunk_shape: [1, 1, 1, ifd.tile_height.max(1), ifd.tile_width.max(1)],
                samples_per_pixel: ifd.samples_per_pixel,
                sample_type: ifd.sample_type,
                scale_xyz: [
                    if sx > 0.0 { sx } else { 1.0 },
                    if sy > 0.0 { sy } else { 1.0 },
                    1.0,
                ],
                translation_xyz: [a.c, a.f, 0.0],
            }
        })
        .collect();
    ImageMeta {
        levels,
        axes: AxesDesc::SINGLE,
    }
}

/// Monomorphic container locator enum shared by the planner and executor.
///
/// New container formats (`ZarrV2`, `ZarrV3`) plug in as additional
/// variants without introducing dynamic dispatch.
#[derive(Debug, Clone)]
pub enum Locator {
    Cog(CogLocator),
    OmeTiff(OmeLocator),
}

impl Locator {
    #[inline]
    pub fn meta(&self) -> &ImageMeta {
        match self {
            Self::Cog(c) => c.meta(),
            Self::OmeTiff(o) => o.meta(),
        }
    }

    #[inline]
    pub fn locate(&self, level: u16, chunk: u64) -> BlockLoc {
        match self {
            Self::Cog(c) => c.locate(level, chunk),
            Self::OmeTiff(o) => o.locate(level, chunk),
        }
    }

    #[inline]
    pub fn as_cog(&self) -> Option<&CogIndex> {
        match self {
            Self::Cog(c) => Some(c.index()),
            Self::OmeTiff(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
        write_geotiff_with_options,
    };

    #[test]
    fn cog_locator_builds_5d_meta_and_resolves_blocks() {
        let spec = GeoTiffSpec {
            width: 64,
            height: 64,
            sample: GeoTiffSample::U16,
            bands: 1,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            sample_format_tag: true,
            nodata: None,
            bbox: [100.0, 200.0, 740.0, 840.0],
            epsg: 3857,
        };
        let options = GeoTiffWriteOptions {
            tile_size: Some(32),
            ..Default::default()
        };
        let tiff = write_geotiff_with_options(&spec, options, |buf| {
            for _ in 0..(64 * 64) {
                buf.extend_from_slice(&42u16.to_le_bytes());
            }
        })
        .to_vec();
        let cog = cogzilla_tiff::parse_cog(&tiff).unwrap();
        let loc = Locator::Cog(CogLocator::new(ObjectId(5), cog));

        let meta = loc.meta();
        assert_eq!(meta.levels.len(), 1);
        assert_eq!(meta.levels[0].shape, [1, 1, 1, 64, 64]);
        assert_eq!(meta.levels[0].chunk_shape, [1, 1, 1, 32, 32]);
        assert_eq!(meta.levels[0].scale_xyz, [10.0, 10.0, 1.0]);
        assert_eq!(meta.levels[0].translation_xyz, [100.0, 840.0, 0.0]);

        assert!(matches!(
            loc.locate(0, 0),
            BlockLoc::Fetch {
                object: ObjectId(5),
                mode: ObjectFetchMode::Range { len, .. }
            } if len > 0
        ));
        assert_eq!(loc.locate(0, 999), BlockLoc::Absent);
        assert_eq!(loc.locate(9, 0), BlockLoc::Absent);
    }
}
