//! Synthetic in-memory [`CogIndex`] / [`IfdMeta`] builders for unit tests.
use std::sync::Arc;

use cogzilla_codec::{BlockLayout, Compression, PlanarConfig, Predictor};
use cogzilla_raster::{Affine2D, SampleType, is_geographic_epsg};

use crate::{CogIndex, GeoKeys, Georef, IfdMeta, TiffByteOrder};

#[derive(Debug, Clone)]
pub struct IfdMetaBuilder {
    width: u32,
    height: u32,
    tile_width: u32,
    tile_height: u32,
    sample_type: SampleType,
    samples_per_pixel: u16,
    planar_config: PlanarConfig,
    compression: Compression,
    predictor: Predictor,
    photometric: u16,
    extra_samples: Vec<u16>,
    pixel_to_crs: Option<Affine2D>,
    tile_offsets: Option<Vec<u64>>,
    tile_byte_counts: Option<Vec<u32>>,
}

impl IfdMetaBuilder {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            tile_width: width.max(1),
            tile_height: height.max(1),
            sample_type: SampleType::Uint8,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: Vec::new(),
            pixel_to_crs: None,
            tile_offsets: None,
            tile_byte_counts: None,
        }
    }

    pub fn tile_size(mut self, tile_width: u32, tile_height: u32) -> Self {
        self.tile_width = tile_width;
        self.tile_height = tile_height;
        self
    }

    pub fn sample_type(mut self, sample_type: SampleType) -> Self {
        self.sample_type = sample_type;
        self
    }

    pub fn bands(mut self, samples_per_pixel: u16) -> Self {
        self.samples_per_pixel = samples_per_pixel;
        self
    }

    pub fn planar(mut self, planar_config: PlanarConfig) -> Self {
        self.planar_config = planar_config;
        self
    }

    pub fn compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    pub fn extra_samples(mut self, extra_samples: Vec<u16>) -> Self {
        self.extra_samples = extra_samples;
        self
    }

    pub fn pixel_to_crs(mut self, affine: Affine2D) -> Self {
        self.pixel_to_crs = Some(affine);
        self
    }

    pub fn bbox(mut self, bounds: [f64; 4]) -> Self {
        let [min_x, min_y, max_x, max_y] = bounds;
        let a = (max_x - min_x) / f64::from(self.width.max(1));
        let e = -(max_y - min_y) / f64::from(self.height.max(1));
        self.pixel_to_crs = Some(Affine2D {
            a,
            b: 0.0,
            c: min_x,
            d: 0.0,
            e,
            f: max_y,
        });
        self
    }

    pub fn offsets_and_counts(mut self, offsets: Vec<u64>, byte_counts: Vec<u32>) -> Self {
        self.tile_offsets = Some(offsets);
        self.tile_byte_counts = Some(byte_counts);
        self
    }

    pub fn build(self) -> IfdMeta {
        let tiles_across = self.width.div_ceil(self.tile_width.max(1));
        let tiles_down = self.height.div_ceil(self.tile_height.max(1));
        let planes = match self.planar_config {
            PlanarConfig::Chunky => 1usize,
            PlanarConfig::Planar => usize::from(self.samples_per_pixel),
        };
        let n_tiles = tiles_across as usize * tiles_down as usize * planes;
        let bands_per_tile = match self.planar_config {
            PlanarConfig::Chunky => usize::from(self.samples_per_pixel),
            PlanarConfig::Planar => 1,
        };
        let default_tile_bytes = (self.tile_width as usize
            * self.tile_height as usize
            * bands_per_tile
            * self.sample_type.bytes_per_sample())
            .max(1) as u32;

        let (tile_offsets, tile_byte_counts) = match (self.tile_offsets, self.tile_byte_counts) {
            (Some(offsets), Some(counts)) => (offsets, counts),
            _ => {
                let offsets = (0..n_tiles)
                    .map(|i| 4096u64 + i as u64 * u64::from(default_tile_bytes))
                    .collect();
                let counts = vec![default_tile_bytes; n_tiles];
                (offsets, counts)
            }
        };

        let pixel_to_crs = self.pixel_to_crs.unwrap_or(Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        });
        let crs_to_pixel = pixel_to_crs.invert().unwrap_or(Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        });

        let layout = BlockLayout {
            tile_width: self.tile_width,
            tile_height: self.tile_height,
            sample_type: self.sample_type,
            samples_per_pixel: self.samples_per_pixel,
            planar_config: self.planar_config,
            compression: self.compression,
            predictor: self.predictor,
            byte_order: TiffByteOrder::Little,
            photometric: self.photometric,
            extra_samples: self.extra_samples.clone(),
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: None,
        };

        IfdMeta {
            level: crate::LevelIndex {
                width: self.width,
                height: self.height,
                tile_width: self.tile_width,
                tile_height: self.tile_height,
                tiles_across,
                tiles_down,
                sample_type: self.sample_type,
                samples_per_pixel: self.samples_per_pixel,
                pixel_to_crs,
                crs_to_pixel,
                gcp_poly: None,
            },
            planar_config: self.planar_config,
            compression: self.compression,
            predictor: self.predictor,
            photometric: self.photometric,
            extra_samples: self.extra_samples,
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout,
            tile_summary: None,
            tile_offsets: tile_offsets.into_boxed_slice(),
            tile_byte_counts: tile_byte_counts.into_boxed_slice(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CogIndexBuilder {
    ifds: Vec<IfdMeta>,
    epsg: Option<u16>,
    nodata: Option<f64>,
}

impl CogIndexBuilder {
    pub fn from_ifd(ifd: IfdMeta) -> Self {
        Self {
            ifds: vec![ifd],
            epsg: None,
            nodata: None,
        }
    }

    pub fn from_ifds(ifds: Vec<IfdMeta>) -> Self {
        Self {
            ifds,
            epsg: None,
            nodata: None,
        }
    }

    pub fn epsg(mut self, epsg: u16) -> Self {
        self.epsg = Some(epsg);
        self
    }

    pub fn nodata(mut self, nodata: f64) -> Self {
        self.nodata = Some(nodata);
        self
    }

    pub fn build(self) -> CogIndex {
        let mut geo_keys = GeoKeys::default();
        geo_keys.raster_type = Some(1);
        if let Some(epsg) = self.epsg {
            if is_geographic_epsg(epsg) {
                geo_keys.geographic_type = Some(epsg);
                geo_keys.model_type = Some(2);
            } else {
                geo_keys.projected_cs_type = Some(epsg);
                geo_keys.model_type = Some(1);
            }
        }
        let nodata_i64 = self.nodata.and_then(|v| {
            if v.is_finite() && v.fract() == 0.0 && v >= i64::MIN as f64 && v <= i64::MAX as f64 {
                Some(v as i64)
            } else {
                None
            }
        });
        let nodata_u64 = self.nodata.and_then(|v| {
            if v.is_finite() && v.fract() == 0.0 && v >= 0.0 && v <= u64::MAX as f64 {
                Some(v as u64)
            } else {
                None
            }
        });
        CogIndex {
            byte_order: TiffByteOrder::Little,
            is_bigtiff: false,
            georef: Georef::Affine,
            rpc: None,
            main_ifd_offset: 8,
            ifd_offsets: vec![8; self.ifds.len()],
            nodata: self.nodata.map(|v| v as f32),
            nodata_f64: self.nodata,
            nodata_i64,
            nodata_u64,
            nodata_raw: self.nodata.map(|v| v.to_string()),
            scales: Vec::new(),
            offsets: Vec::new(),
            scales_f64: Vec::new(),
            offsets_f64: Vec::new(),
            band_metadata: Vec::new(),
            band_descriptions: Vec::new(),
            color_map: None,
            geo_keys,
            ifds: Arc::from(self.ifds),
        }
    }
}
