//! GeoTIFF fixture writer.
//!
//! Covers the subset of cogzilla-tiff 0.15's `geotiff` writer (MIT) that rastergeist's tests
//! use, with the same tags, edge-tile padding, predictors, zlib stream and overview averaging.
//! Output is always Classic little-endian TIFF with IFDs ahead of block data and the smallest
//! overview's blocks first.

use std::io::Write as _;

use cog_header::test_util::GeoTiffBuilder;
use rg_core::is_geographic_epsg;

use crate::overview::{OverviewNodata, downsample_2x};
use crate::{Compression, Predictor};

/// Sample type of every band (`BitsPerSample` + `SampleFormat`). Samples are little-endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoTiffSample {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}

impl GeoTiffSample {
    /// `BitsPerSample` (tag 258).
    pub const fn bits(self) -> u16 {
        match self {
            Self::U8 | Self::I8 => 8,
            Self::U16 | Self::I16 => 16,
            Self::U32 | Self::I32 | Self::F32 => 32,
            Self::U64 | Self::I64 | Self::F64 => 64,
        }
    }

    /// Bytes per single band sample.
    pub const fn byte_width(self) -> usize {
        (self.bits() as usize) / 8
    }

    /// `SampleFormat` (tag 339): 1 unsigned integer, 2 signed integer, 3 IEEE float.
    pub const fn format(self) -> u16 {
        match self {
            Self::U8 | Self::U16 | Self::U32 | Self::U64 => 1,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 => 2,
            Self::F32 | Self::F64 => 3,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
}

/// How the pixel bytes handed to [`write_geotiff_with_options`] are ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoTiffLayout {
    /// Pixel-interleaved: `PlanarConfiguration = 1`.
    Chunky,
    /// Band-major: `PlanarConfiguration = 2`. A single band is written as chunky.
    Planar,
}

/// `PhotometricInterpretation` (tag 262).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoTiffPhotometric {
    /// First band is gray; `extra_samples` describes every further band.
    MinIsBlack = 1,
    /// First three bands are red, green, blue; `extra_samples` describes every further band.
    Rgb = 2,
}

/// Compression, predictor, tiling and overview options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeoTiffWriteOptions {
    /// [`Compression::None`] or [`Compression::Deflate`]. [`Compression::Zstd`] is written as
    /// Deflate, as cogzilla-tiff did without its C codecs.
    pub compression: Compression,
    /// `None` picks `HorizontalInt` for integers and `FloatingPoint` for floats when compressed.
    /// No predictor is written for uncompressed output.
    pub predictor: Option<Predictor>,
    /// `Some(n)` writes `n × n` tiles (a positive multiple of 16); `None` writes one strip,
    /// or one strip per band when planar.
    pub tile_size: Option<u32>,
    /// Add `2×` downsampled overview IFDs until a level fits in one tile (tiled output only).
    pub overviews: bool,
}

impl Default for GeoTiffWriteOptions {
    fn default() -> Self {
        Self {
            compression: Compression::None,
            predictor: None,
            tile_size: None,
            overviews: false,
        }
    }
}

impl GeoTiffWriteOptions {
    /// TIFF `Predictor` tag value, or `None` when uncompressed.
    const fn resolved_predictor(self, sample: GeoTiffSample) -> Option<u16> {
        if matches!(self.compression, Compression::None) {
            return None;
        }
        Some(match self.predictor {
            Some(Predictor::None) => 1,
            Some(Predictor::FloatingPoint) | None if sample.is_float() => 3,
            Some(Predictor::HorizontalInt | Predictor::FloatingPoint) | None => 2,
        })
    }
}

/// Everything about a GeoTIFF except its pixel bytes.
#[derive(Clone, Copy, Debug)]
pub struct GeoTiffSpec<'a> {
    /// `ImageWidth`, at least 1.
    pub width: u32,
    /// `ImageLength`, at least 1.
    pub height: u32,
    /// `SamplesPerPixel`, including any alpha band.
    pub bands: u16,
    pub sample: GeoTiffSample,
    /// Write `SampleFormat` (tag 339). Readers assume unsigned integers without it.
    pub sample_format_tag: bool,
    pub layout: GeoTiffLayout,
    pub photometric: GeoTiffPhotometric,
    /// `ExtraSamples` (tag 338): `0` unspecified, `1` associated alpha, `2` unassociated alpha.
    pub extra_samples: &'a [u16],
    /// `GDAL_NODATA` (tag 42113) text, e.g. `"nan"`.
    pub nodata: Option<&'a str>,
    /// `[min_x, min_y, max_x, max_y]` in `epsg` units. A geographic bbox with `max_x < min_x`
    /// crosses the antimeridian.
    pub bbox: [f64; 4],
    /// Written as `GeographicTypeGeoKey` when geographic, `ProjectedCSTypeGeoKey` otherwise.
    pub epsg: u16,
}

impl GeoTiffSpec<'_> {
    fn pixel_bytes(&self) -> usize {
        (self.width as usize)
            * (self.height as usize)
            * (self.bands as usize)
            * self.sample.byte_width()
    }

    fn planar(&self) -> bool {
        self.layout == GeoTiffLayout::Planar && self.bands > 1
    }

    fn pixel_size_and_corner(&self) -> ([f64; 2], [f64; 2]) {
        let bbox = self.bbox;
        let span_x = if is_geographic_epsg(self.epsg) && bbox[2] < bbox[0] {
            (bbox[2] + 360.0) - bbox[0]
        } else {
            (bbox[2] - bbox[0]).abs()
        };
        let dx = (span_x / f64::from(self.width.max(1))).max(1e-12);
        let dy = ((bbox[3] - bbox[1]).abs() / f64::from(self.height.max(1))).max(1e-12);
        ([dx, dy], [bbox[0], bbox[3]])
    }

    /// Band index of the first alpha (`ExtraSamples` 1 or 2) band.
    fn alpha_band(&self) -> Option<usize> {
        let photo_bands = match self.photometric {
            GeoTiffPhotometric::MinIsBlack => 1,
            GeoTiffPhotometric::Rgb => 3,
        };
        self.extra_samples.iter().enumerate().find_map(|(i, &es)| {
            let band = photo_bands + i;
            (matches!(es, 1 | 2) && band < self.bands as usize).then_some(band)
        })
    }

    /// One sample's bytes used to pad partial edge tiles: the nodata value, else zero.
    fn pad_sample(&self) -> Vec<u8> {
        let bw = self.sample.byte_width();
        let zero = vec![0; bw];
        let Some(nodata) = self.nodata.map(str::trim) else {
            return zero;
        };
        if nodata.eq_ignore_ascii_case("nan") {
            return match self.sample {
                GeoTiffSample::F32 => f32::NAN.to_le_bytes().to_vec(),
                GeoTiffSample::F64 => f64::NAN.to_le_bytes().to_vec(),
                _ => zero,
            };
        }
        fn le<T: std::str::FromStr, const N: usize>(
            s: &str,
            f: fn(T) -> [u8; N],
        ) -> Option<Vec<u8>> {
            s.parse().ok().map(|v| f(v).to_vec())
        }
        match self.sample {
            GeoTiffSample::U8 => le(nodata, u8::to_le_bytes),
            GeoTiffSample::I8 => le(nodata, i8::to_le_bytes),
            GeoTiffSample::U16 => le(nodata, u16::to_le_bytes),
            GeoTiffSample::I16 => le(nodata, i16::to_le_bytes),
            GeoTiffSample::U32 => le(nodata, u32::to_le_bytes),
            GeoTiffSample::I32 => le(nodata, i32::to_le_bytes),
            GeoTiffSample::U64 => le(nodata, u64::to_le_bytes),
            GeoTiffSample::I64 => le(nodata, i64::to_le_bytes),
            GeoTiffSample::F32 => le(nodata, f32::to_le_bytes),
            GeoTiffSample::F64 => le(nodata, f64::to_le_bytes),
        }
        .unwrap_or(zero)
    }
}

/// Write a GeoTIFF from `spec`; `write_pixels` must append exactly
/// `width * height * bands * byte_width` little-endian bytes in `spec.layout` order.
///
/// # Panics
/// On a wrong pixel byte count, an unsupported compression, or a tile size that is not a
/// positive multiple of 16.
pub fn write_geotiff_with_options(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    write_pixels: impl FnOnce(&mut Vec<u8>),
) -> Vec<u8> {
    let compression = match options.compression {
        Compression::None | Compression::Deflate => options.compression,
        Compression::Zstd => Compression::Deflate,
        other => panic!("GeoTIFF fixture writer does not support {other:?} compression"),
    };
    let mut pixels = Vec::with_capacity(spec.pixel_bytes());
    write_pixels(&mut pixels);
    assert_eq!(
        pixels.len(),
        spec.pixel_bytes(),
        "GeoTIFF fixture pixel byte count"
    );
    encode(
        spec,
        GeoTiffWriteOptions {
            compression,
            ..options
        },
        pixels,
    )
}

fn encode(spec: &GeoTiffSpec<'_>, options: GeoTiffWriteOptions, pixels: Vec<u8>) -> Vec<u8> {
    let bands = spec.bands as usize;
    let planar = spec.planar();
    let (planes, bands_in_block) = if planar { (bands, 1) } else { (1, bands) };
    let bw = spec.sample.byte_width();

    let Some(ts) = options.tile_size else {
        let strip_bytes = pixels.len() / planes;
        let strips = pixels
            .chunks_exact(strip_bytes)
            .map(|strip| {
                let block = Block {
                    width: spec.width,
                    height: spec.height,
                    bands: bands_in_block,
                };
                encode_block(strip.to_vec(), block, spec.sample, options)
            })
            .collect();
        return raster_ifd(spec, options, spec.width, spec.height, None)
            .tiles_bytes(strips)
            .build();
    };
    assert!(
        ts > 0 && ts.is_multiple_of(16),
        "tile_size {ts} must be a positive multiple of 16"
    );

    let mut levels = vec![(spec.width, spec.height, pixels)];
    if options.overviews && (spec.width > ts || spec.height > ts) {
        let nodata = OverviewNodata::parse(spec.sample, spec.nodata);
        loop {
            let (w, h, src) = levels.last().expect("full-resolution level");
            let (w, h) = (*w, *h);
            if w <= ts && h <= ts {
                break;
            }
            let next = downsample_2x(
                src,
                w as usize,
                h as usize,
                bands,
                spec.sample,
                planar,
                spec.alpha_band(),
                nodata,
            );
            levels.push((w.div_ceil(2).max(1), h.div_ceil(2).max(1), next));
        }
    }

    let pad = spec.pad_sample();
    let ts_us = ts as usize;
    let sample_bytes = bands_in_block * bw;
    let mut root: Option<GeoTiffBuilder> = None;
    for (level, (lw, lh, src)) in levels.iter().enumerate() {
        let (lw_us, lh_us) = (*lw as usize, *lh as usize);
        let (across, down) = (lw.div_ceil(ts), lh.div_ceil(ts));
        let mut tiles = Vec::with_capacity((across * down) as usize * planes);
        for plane in 0..planes {
            let plane_off = plane * lw_us * lh_us * bw;
            for ty in 0..down as usize {
                for tx in 0..across as usize {
                    let (x0, y0) = (tx * ts_us, ty * ts_us);
                    let valid_w = (lw_us - x0).min(ts_us);
                    let valid_h = (lh_us - y0).min(ts_us);
                    let mut tile = vec![0; ts_us * ts_us * sample_bytes];
                    if valid_w < ts_us || valid_h < ts_us {
                        for sample in tile.chunks_exact_mut(bw) {
                            sample.copy_from_slice(&pad);
                        }
                    }
                    for row in 0..valid_h {
                        let from = plane_off + ((y0 + row) * lw_us + x0) * sample_bytes;
                        let to = row * ts_us * sample_bytes;
                        let n = valid_w * sample_bytes;
                        tile[to..to + n].copy_from_slice(&src[from..from + n]);
                    }
                    let block = Block {
                        width: ts,
                        height: ts,
                        bands: bands_in_block,
                    };
                    tiles.push(encode_block(tile, block, spec.sample, options));
                }
            }
        }
        let ifd = raster_ifd(spec, options, *lw, *lh, Some((ts, level > 0))).tiles_bytes(tiles);
        root = Some(match root {
            None => ifd,
            Some(root) => root.overview(ifd),
        });
    }
    root.expect("full-resolution level").build()
}

/// Tags for one raster IFD. `tile` is `(tile_size, is_overview)`; overviews carry no
/// georeferencing or nodata, as in cogzilla-tiff.
fn raster_ifd(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    width: u32,
    height: u32,
    tile: Option<(u32, bool)>,
) -> GeoTiffBuilder {
    let mut b = GeoTiffBuilder::new(width, height)
        .bands(spec.bands)
        .bps(spec.sample.bits())
        .photometric(spec.photometric as u16)
        .compression(options.compression.tiff_code())
        .planar(if spec.planar() { 2 } else { 1 });
    if let Some((ts, _)) = tile {
        b = b.tiled(ts, ts);
    }
    if let Some(predictor) = options.resolved_predictor(spec.sample) {
        b = b.predictor(predictor);
    }
    for &extra in spec.extra_samples {
        b = b.extra_samples(extra);
    }
    if spec.sample_format_tag {
        b = b.sample_format(spec.sample.format());
    }
    if matches!(tile, Some((_, true))) {
        return b;
    }
    let ([dx, dy], [x0, y0]) = spec.pixel_size_and_corner();
    let (model, key) = if is_geographic_epsg(spec.epsg) {
        (2, 2048)
    } else {
        (1, 3072)
    };
    b = b
        .geo_keys(&[(1024, model), (1025, 1), (key, spec.epsg)])
        .scale_tiepoint([dx, dy, 0.0], vec![0.0, 0.0, 0.0, x0, y0, 0.0]);
    if let Some(nodata) = spec.nodata {
        b = b.nodata(nodata);
    }
    b
}

#[derive(Clone, Copy)]
struct Block {
    width: u32,
    height: u32,
    bands: usize,
}

/// Apply the forward predictor in place, then compress.
fn encode_block(
    mut buf: Vec<u8>,
    block: Block,
    sample: GeoTiffSample,
    options: GeoTiffWriteOptions,
) -> Vec<u8> {
    let bw = sample.byte_width();
    let row_bytes = block.width as usize * block.bands * bw;
    assert_eq!(buf.len(), row_bytes * block.height as usize);
    match options.resolved_predictor(sample) {
        Some(2) => {
            for row in buf.chunks_exact_mut(row_bytes) {
                horizontal_difference(row, block.bands, bw);
            }
        }
        Some(3) => {
            let samples = block.width as usize * block.bands;
            let mut shuffled = vec![0; row_bytes];
            for row in buf.chunks_exact_mut(row_bytes) {
                // MSB-first byte planes, then byte differences with a stride of one pixel.
                for i in 0..samples {
                    for k in 0..bw {
                        shuffled[k * samples + i] = row[i * bw + (bw - 1 - k)];
                    }
                }
                row[..block.bands].copy_from_slice(&shuffled[..block.bands]);
                for j in block.bands..row_bytes {
                    row[j] = shuffled[j].wrapping_sub(shuffled[j - block.bands]);
                }
            }
        }
        _ => {}
    }
    match options.compression {
        Compression::None => buf,
        Compression::Deflate => {
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
            encoder.write_all(&buf).expect("zlib compress");
            encoder.finish().expect("zlib finish")
        }
        other => unreachable!("{other:?}"),
    }
}

/// TIFF Predictor 2 on one row of little-endian samples, `stride` samples per pixel.
fn horizontal_difference(row: &mut [u8], stride: usize, bw: usize) {
    macro_rules! diff {
        ($t:ty) => {{
            let n = row.len() / bw;
            for i in (stride..n).rev() {
                let at =
                    |i: usize| <$t>::from_le_bytes(row[i * bw..(i + 1) * bw].try_into().unwrap());
                let v = at(i).wrapping_sub(at(i - stride));
                row[i * bw..(i + 1) * bw].copy_from_slice(&v.to_le_bytes());
            }
        }};
    }
    match bw {
        1 => diff!(u8),
        2 => diff!(u16),
        4 => diff!(u32),
        8 => diff!(u64),
        _ => unreachable!("sample width {bw}"),
    }
}

/// Grid placement and options for [`encode_geotiff_f32_with_alpha_mask_options`].
#[derive(Clone, Copy, Debug)]
pub struct GeoTiffGridSpec {
    pub width: u32,
    pub height: u32,
    pub bbox: [f64; 4],
    pub epsg: u16,
    /// Append an `ExtraSamples = 2` alpha band: 255 where any data band is finite, else 0.
    pub return_mask: bool,
    pub options: GeoTiffWriteOptions,
}

/// Encode band-major (`CHW`) little-endian `f32` data as a chunky float GeoTIFF with
/// `nodata = "nan"`. Missing samples are written as NaN.
pub fn encode_geotiff_f32_with_options(
    width: u32,
    height: u32,
    raw_f32_chw: &[u8],
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
    options: GeoTiffWriteOptions,
) -> Vec<u8> {
    let grid = GeoTiffGridSpec {
        width,
        height,
        bbox,
        epsg,
        return_mask,
        options,
    };
    encode_geotiff_f32_with_alpha_mask_options(raw_f32_chw, None, grid)
}

/// Like [`encode_geotiff_f32_with_options`]; with `return_mask`, `alpha_mask` (values in
/// `0.0..=255.0`) supplies continuous alpha for pixels that have a finite data sample.
pub fn encode_geotiff_f32_with_alpha_mask_options(
    raw_f32_chw: &[u8],
    alpha_mask: Option<&[f32]>,
    grid: GeoTiffGridSpec,
) -> Vec<u8> {
    let GeoTiffGridSpec {
        width,
        height,
        bbox,
        epsg,
        return_mask,
        options,
    } = grid;
    let (width, height) = (width.max(1), height.max(1));
    let n_px = (width as usize) * (height as usize);
    let data_spp = if raw_f32_chw.len() >= n_px * 4 {
        (raw_f32_chw.len() / (n_px * 4)).clamp(1, 15)
    } else {
        1
    };
    let spp = data_spp + usize::from(return_mask);
    let extra_samples: Vec<u16> = (1..spp)
        .map(|b| if return_mask && b + 1 == spp { 2 } else { 0 })
        .collect();
    let spec = GeoTiffSpec {
        width,
        height,
        bands: spp as u16,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &extra_samples,
        nodata: Some("nan"),
        bbox,
        epsg,
    };
    let alpha_plane = alpha_mask.filter(|a| a.len() >= n_px);
    write_geotiff_with_options(&spec, options, |buf| {
        let sample = |off: usize| raw_f32_chw.get(off..off + 4);
        for px in 0..n_px {
            let mut any_valid = false;
            for band in 0..data_spp {
                let bytes = sample((band * n_px + px) * 4)
                    .map_or(f32::NAN.to_le_bytes(), |s| s.try_into().unwrap());
                any_valid |= f32::from_le_bytes(bytes).is_finite();
                buf.extend_from_slice(&bytes);
            }
            if return_mask {
                let alpha = match alpha_plane {
                    Some(alpha) if any_valid && alpha[px].is_finite() && alpha[px] > 0.0 => {
                        alpha[px].clamp(0.0, 255.0)
                    }
                    Some(_) => 0.0,
                    None if any_valid => 255.0,
                    None => 0.0,
                };
                buf.extend_from_slice(&alpha.to_le_bytes());
            }
        }
    })
}
