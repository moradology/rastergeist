use std::future::Future;
use std::ops::Range;
use std::sync::Arc;

use crate::tiff_layout::{
    BlockLayout, Compression, MaskBlockLayout, PlanarConfig, Predictor, YCbCrParams,
};
use cog_header::{ByteRange, Chunking, GeorefSource, HeaderBuffer, Parse, TiffVariant};
pub use cog_header::{GcpPoly, GeoKeys, ParseLimits, PolyOrder, Rpc, TiffError};
use rg_core::{Affine2D, ByteOrder, SampleType};

use crate::{
    BandLayout, BlockEncoding, BlockSpec, FormatError, SampleEncoding, SampleInterpretation,
    SampleLayout, TiffByteOrder,
};

// `cog-header` caps decoded metadata at 64 MiB (default `ParseLimits`) and
// defaults `max_rounds = 64`. These retention caps leave room for the initial
// probe and bound a source that keeps supplying extra ranges.
const MAX_RETAINED_BYTES: usize = 192 << 20;
const MAX_RETAINED_CHUNKS: usize = 4096;

/// Source of georeferencing for a parsed COG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Georef {
    /// Affine geotransform (`ModelPixelScale`+`ModelTiepoint` or `ModelTransformation`).
    Affine,
    /// Ground control points (`ModelTiepoint` with >= 3 points).
    Gcp,
    /// RPC00B camera model.
    Rpc,
    /// No georeferencing present.
    #[default]
    None,
}

/// Location of a tile/strip block inside a TIFF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileLocation {
    /// Stored compressed bytes at `(offset, len)`.
    Data { offset: u64, len: u32 },
    /// Sparse block (`byte_count == 0`, all nodata).
    Sparse,
}

/// Internal transparency mask IFD metadata (`NewSubfileType & 4 != 0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskIfdMeta {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_across: u32,
    pub tiles_down: u32,
    pub bits_per_sample: u16,
    pub compression: Compression,
    pub predictor: Predictor,
    pub is_stripped: bool,
    pub layout: MaskBlockLayout,
    pub tile_offsets: Box<[u64]>,
    pub tile_byte_counts: Box<[u32]>,
}

impl MaskIfdMeta {
    /// Rows stored in block `block_idx` (shorter for the final strip of stripped masks).
    pub fn block_height(&self, block_idx: usize) -> u32 {
        if !self.is_stripped || self.tiles_down == 0 {
            return self.tile_height;
        }
        let start = (block_idx as u64).saturating_mul(u64::from(self.tile_height));
        u64::from(self.height)
            .saturating_sub(start)
            .min(u64::from(self.tile_height)) as u32
    }

    /// Byte range `(offset, len)` for mask block `block_idx`, or `None` if sparse or out of range.
    pub fn tile_byte_range(&self, block_idx: usize) -> Option<(u64, u32)> {
        let offset = *self.tile_offsets.get(block_idx)?;
        let len = *self.tile_byte_counts.get(block_idx)?;
        if len == 0 { None } else { Some((offset, len)) }
    }
}

/// Metadata for one image IFD (full-resolution or overview).
#[derive(Debug, Clone, PartialEq)]
pub struct IfdMeta {
    pub level: crate::LevelIndex,
    pub planar_config: PlanarConfig,
    pub compression: Compression,
    pub predictor: Predictor,
    pub photometric: u16,
    pub extra_samples: Vec<u16>,
    pub jpeg_tables: Option<Box<[u8]>>,
    pub mask_ifd: Option<Box<MaskIfdMeta>>,
    pub is_stripped: bool,
    pub layout: BlockLayout,
    /// Bounds validated by the TIFF parser. Clear when replacing or editing
    /// either array. Synthetic levels have no precomputed summary.
    pub tile_summary: Option<cog_header::TileTableSummary>,
    pub tile_offsets: Box<[u64]>,
    pub tile_byte_counts: Box<[u32]>,
}

impl std::ops::Deref for IfdMeta {
    type Target = crate::LevelIndex;
    fn deref(&self) -> &Self::Target {
        &self.level
    }
}
impl std::ops::DerefMut for IfdMeta {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.level
    }
}

impl IfdMeta {
    /// Rows stored in block `block_idx` (shorter for the final strip of stripped IFDs).
    pub fn block_height(&self, block_idx: u32) -> u32 {
        if !self.is_stripped || self.tiles_down == 0 {
            return self.tile_height;
        }
        let row = match self.planar_config {
            PlanarConfig::Chunky => block_idx,
            PlanarConfig::Planar => block_idx % self.tiles_down,
        };
        let start = row.saturating_mul(self.tile_height);
        self.height.saturating_sub(start).min(self.tile_height)
    }

    /// Linear index into `tile_offsets` / `tile_byte_counts` for `(tx, ty, band)`.
    pub fn tile_index(&self, tx: u32, ty: u32, band: u16) -> usize {
        let xy = ty as usize * self.tiles_across as usize + tx as usize;
        match self.planar_config {
            PlanarConfig::Chunky => xy,
            PlanarConfig::Planar => {
                band as usize * (self.tiles_across as usize * self.tiles_down as usize) + xy
            }
        }
    }

    /// Heap bytes retained by this IFD's tile offset, byte-count, and layout tables.
    pub fn retained_meta_bytes(&self) -> u64 {
        use std::mem::size_of_val;
        [
            size_of_val(&*self.tile_offsets),
            size_of_val(&*self.tile_byte_counts),
            size_of_val(self.extra_samples.as_slice()),
            self.jpeg_tables.as_ref().map_or(0, |b| b.len()),
            self.layout.extra_samples.len() * size_of::<u16>(),
            self.layout.jpeg_tables.as_ref().map_or(0, |b| b.len()),
        ]
        .into_iter()
        .fold(0u64, |bytes, n| bytes.saturating_add(n as u64))
    }

    /// Locate tile `(tx, ty)` for 0-based `band`.
    pub fn tile(&self, tx: u32, ty: u32, band: u16) -> Result<TileLocation, FormatError> {
        if tx >= self.tiles_across || ty >= self.tiles_down || band >= self.samples_per_pixel {
            return Err(FormatError::TileOutOfRange { tx, ty, band });
        }
        let idx = self.tile_index(tx, ty, band);
        let len = *self
            .tile_byte_counts
            .get(idx)
            .ok_or(FormatError::TileOutOfRange { tx, ty, band })?;
        let offset = *self
            .tile_offsets
            .get(idx)
            .ok_or(FormatError::TileOutOfRange { tx, ty, band })?;
        if len == 0 {
            Ok(TileLocation::Sparse)
        } else {
            Ok(TileLocation::Data { offset, len })
        }
    }
}

/// Complete parsed metadata index for a COG / GeoTIFF.
#[derive(Debug, Clone)]
pub struct CogIndex {
    pub byte_order: TiffByteOrder,
    pub is_bigtiff: bool,
    pub georef: Georef,
    pub rpc: Option<Box<Rpc>>,
    pub main_ifd_offset: u64,
    pub ifd_offsets: Vec<u64>,
    pub nodata: Option<f32>,
    pub nodata_f64: Option<f64>,
    pub nodata_i64: Option<i64>,
    pub nodata_u64: Option<u64>,
    pub nodata_raw: Option<String>,
    pub scales: Vec<f32>,
    pub offsets: Vec<f32>,
    pub scales_f64: Vec<f64>,
    pub offsets_f64: Vec<f64>,
    pub band_metadata: Vec<Vec<(String, String)>>,
    pub band_descriptions: Vec<String>,
    pub color_map: Option<Vec<[u8; 4]>>,
    pub geo_keys: GeoKeys,
    pub ifds: Arc<[IfdMeta]>,
}

impl CogIndex {
    /// Logical payload per index. Each source pays for its entire IFD table,
    /// even when clones share the same Arc. Totals can exceed wasm32 memory.
    pub fn retained_meta_bytes(&self) -> u64 {
        use std::mem::size_of_val;
        let mut bytes = 0u64;
        for ifd in self.ifds.iter() {
            bytes = bytes.saturating_add(ifd.retained_meta_bytes());
            if let Some(mask) = ifd.mask_ifd.as_deref() {
                bytes = bytes
                    .saturating_add(size_of_val(mask) as u64)
                    .saturating_add(size_of_val(&*mask.tile_offsets) as u64)
                    .saturating_add(size_of_val(&*mask.tile_byte_counts) as u64);
            }
        }
        let mut add = |n: usize| bytes = bytes.saturating_add(n as u64);
        add(size_of_val(self));
        add(size_of_val(&*self.ifds));
        add(self.rpc.as_deref().map_or(0, size_of_val));
        add(size_of_val(self.ifd_offsets.as_slice()));
        add(self
            .geo_keys
            .gt_citation
            .as_ref()
            .map_or(0, String::capacity));
        add(self
            .geo_keys
            .pcs_citation
            .as_ref()
            .map_or(0, String::capacity));
        add(self.nodata_raw.as_ref().map_or(0, String::capacity));
        add(size_of_val(self.scales.as_slice()));
        add(size_of_val(self.offsets.as_slice()));
        add(size_of_val(self.scales_f64.as_slice()));
        add(size_of_val(self.offsets_f64.as_slice()));
        add(self.color_map.as_deref().map_or(0, size_of_val));
        add(size_of_val(self.band_descriptions.as_slice()));
        for description in &self.band_descriptions {
            add(description.capacity());
        }
        add(size_of_val(self.band_metadata.as_slice()));
        for band in &self.band_metadata {
            add(size_of_val(band.as_slice()));
            for (key, value) in band {
                add(key.capacity());
                add(value.capacity());
            }
        }
        bytes
    }

    /// Canonical EPSG code from [`Self::geo_keys`], matching `cog_header::CogIndex::epsg`.
    pub fn epsg(&self) -> Option<u16> {
        let is_standard_epsg = |code: u16| (1024..=32766).contains(&code);
        let gk = &self.geo_keys;
        if let Some(pcs) = gk.projected_cs_type {
            return is_standard_epsg(pcs).then_some(pcs);
        }
        if gk.model_type == Some(1) {
            return None;
        }
        if gk.geographic_type == Some(4326) && gk.vertical_type == Some(4979) {
            return Some(4979);
        }
        gk.geographic_type.filter(|&gcs| is_standard_epsg(gcs))
    }

    /// True if the file carries an exact affine or GCP geotransform (excludes RPC-only
    /// tangent approximations and ungeoreferenced files).
    #[inline]
    pub fn has_geo_transform(&self) -> bool {
        matches!(self.georef, Georef::Affine | Georef::Gcp)
    }

    /// The full-resolution image IFD (`ifds[0]`).
    #[inline]
    pub fn full_res(&self) -> &IfdMeta {
        &self.ifds[0]
    }

    /// Convert a parsed [`cog_header::CogIndex`] into a [`CogIndex`] without cloning tables.
    pub fn from_header(header: cog_header::CogIndex) -> Result<Self, FormatError> {
        let parts = header.into_parts();
        let byte_order = map_byte_order(parts.byte_order);
        let is_bigtiff = matches!(parts.variant, TiffVariant::Big);
        let georef = match parts.georef {
            GeorefSource::Affine => Georef::Affine,
            GeorefSource::Gcp { .. } => Georef::Gcp,
            GeorefSource::Rpc => Georef::Rpc,
            GeorefSource::None => Georef::None,
            _ => Georef::None,
        };
        let rpc = parts.rpc.into_valid().map(Box::new);
        let main_ifd_offset = parts.full_res.offset();

        let mut ifd_offsets = Vec::with_capacity(1 + parts.overviews.len());
        let mut ifds = Vec::with_capacity(1 + parts.overviews.len());
        ifd_offsets.push(parts.full_res.offset());
        ifds.push(convert_ifd(parts.full_res)?);
        for ov in parts.overviews {
            ifd_offsets.push(ov.offset());
            ifds.push(convert_ifd(ov)?);
        }

        let (nodata, nodata_f64, nodata_i64, nodata_u64, nodata_raw) = match parts.nodata {
            Some(nd) => {
                // Samples are compared with the sentinel exactly, so a Float32 image's tag is
                // rounded to the f32 its writer stored. A tag beyond f32 stays and matches nothing.
                let f = nd.as_f64().map(|v| match ifds[0].sample_type {
                    SampleType::Float32 => {
                        crate::source::typed_fill(v, SampleType::Float32).unwrap_or(v)
                    }
                    _ => v,
                });
                let i = nd.as_i64();
                let u = nd.as_u64();
                let raw = nd.into_raw();
                (f.map(|v| v as f32), f, i, u, Some(raw))
            }
            None => (None, None, None, None, None),
        };

        let mut scales = Vec::with_capacity(parts.bands.len());
        let mut offsets = Vec::with_capacity(parts.bands.len());
        let mut scales_f64 = Vec::with_capacity(parts.bands.len());
        let mut offsets_f64 = Vec::with_capacity(parts.bands.len());
        let mut band_metadata = Vec::with_capacity(parts.bands.len());
        let mut band_descriptions = Vec::with_capacity(parts.bands.len());
        for band in parts.bands {
            scales.push(band.scale as f32);
            offsets.push(band.offset as f32);
            scales_f64.push(band.scale);
            offsets_f64.push(band.offset);
            band_metadata.push(band.metadata);
            band_descriptions.push(band.description);
        }

        let color_map = parts.color_map.map(|c| c.into_vec());

        Ok(Self {
            byte_order,
            is_bigtiff,
            georef,
            rpc,
            main_ifd_offset,
            ifd_offsets,
            nodata,
            nodata_f64,
            nodata_i64,
            nodata_u64,
            nodata_raw,
            scales,
            offsets,
            scales_f64,
            offsets_f64,
            band_metadata,
            band_descriptions,
            color_map,
            geo_keys: parts.geo_keys,
            ifds: Arc::from(ifds),
        })
    }
}

/// Outcome of polling [`SparseCogParser::poll_parse`].
#[derive(Debug)]
pub enum SparseParseResult {
    Complete(Box<CogIndex>),
    NeedsRanges(Vec<(u64, u64)>),
}

/// Parse a COG / GeoTIFF from a contiguous byte slice using `cog-header`.
pub fn parse_cog(bytes: &[u8]) -> Result<CogIndex, FormatError> {
    let header = cog_header::parse_cog(bytes)?;
    CogIndex::from_header(header)
}

/// Parse a COG / GeoTIFF from a contiguous byte slice with custom [`ParseLimits`].
pub fn parse_cog_with_limits(bytes: &[u8], limits: &ParseLimits) -> Result<CogIndex, FormatError> {
    let header = cog_header::parse_cog_with_limits(bytes, *limits)?;
    CogIndex::from_header(header)
}

/// Drive `cog-header`'s synchronous wave-closure parser (`CogIndex::open_blocking`),
/// enforcing [`ParseLimits::max_rounds`] (default 64).
pub fn open_cog_blocking<F, E>(prefix: &[u8], fetch: F) -> Result<CogIndex, E>
where
    F: FnMut(Vec<Range<u64>>) -> Result<Vec<Vec<u8>>, E>,
    E: From<FormatError> + From<TiffError>,
{
    let header = cog_header::CogIndex::open_blocking(prefix, fetch)?;
    CogIndex::from_header(header).map_err(E::from)
}

/// Drive `cog-header`'s async wave-closure parser (`CogIndex::open_with`),
/// enforcing [`ParseLimits::max_rounds`] (default 64).
pub async fn open_cog_with<F, Fut, E>(prefix: &[u8], fetch: F) -> Result<CogIndex, E>
where
    F: FnMut(Vec<Range<u64>>) -> Fut,
    Fut: Future<Output = Result<Vec<Vec<u8>>, E>>,
    E: From<FormatError> + From<TiffError>,
{
    let header = cog_header::CogIndex::open_with(prefix, fetch).await?;
    CogIndex::from_header(header).map_err(E::from)
}

/// Sans-IO state machine for parsing COG/TIFF headers and IFD chains from sparse range fetches,
/// backed by [`cog_header::HeaderBuffer`] and bounded by [`ParseLimits::max_rounds`] (default 64).
///
/// # Retention
///
/// Fetched ranges are coalesced in `HeaderBuffer` until the parser is dropped.
/// Exceeding 4096 distinct non-covered chunk inserts, 192 MiB of resident bytes,
/// or `limits.max_rounds` (64) incomplete waves fails every later `poll_parse`.
#[derive(Debug)]
pub struct SparseCogParser {
    state: ParserState,
    limits: ParseLimits,
}

impl Default for SparseCogParser {
    fn default() -> Self {
        Self::with_limits(ParseLimits::default())
    }
}

#[derive(Debug, Default)]
enum ParserState {
    /// Nothing requested or received yet.
    #[default]
    InitialProbe,
    /// The probe was requested, or bytes arrived without one.
    Parsing {
        buf: HeaderBuffer,
        inserted_chunks: usize,
        rounds: usize,
        over_limit: bool,
    },
}

impl ParserState {
    fn parsing(limits: ParseLimits) -> Self {
        Self::Parsing {
            buf: HeaderBuffer::with_limits(None, limits),
            inserted_chunks: 0,
            rounds: 0,
            over_limit: false,
        }
    }
}

impl SparseCogParser {
    /// Header bytes held while waiting for further ranges.
    pub fn retained_meta_bytes(&self) -> usize {
        match &self.state {
            ParserState::InitialProbe => 0,
            ParserState::Parsing { buf, .. } => buf.resident_len() as usize,
        }
    }

    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_limits(limits: ParseLimits) -> Self {
        Self {
            state: ParserState::InitialProbe,
            limits,
        }
    }

    /// Feed a completed byte range `(offset, bytes)`.
    pub fn push_chunk(&mut self, offset: u64, bytes: Vec<u8>) {
        if matches!(self.state, ParserState::InitialProbe) {
            self.state = ParserState::parsing(self.limits);
        }
        let ParserState::Parsing {
            buf,
            inserted_chunks,
            over_limit,
            ..
        } = &mut self.state
        else {
            return;
        };
        if bytes.is_empty() {
            return;
        }
        let max_len = usize::try_from(u64::MAX - offset).unwrap_or(usize::MAX);
        let effective_len = bytes.len().min(max_len);
        let Some(range) = ByteRange::from_offset_len(offset, effective_len as u64) else {
            return;
        };
        let new_bytes: u64 = buf.missing(range).iter().map(|r| r.len()).sum();
        if new_bytes == 0 {
            return;
        }
        if *inserted_chunks >= MAX_RETAINED_CHUNKS
            || buf.resident_len().saturating_add(new_bytes) > MAX_RETAINED_BYTES as u64
        {
            *over_limit = true;
            return;
        }
        if buf.insert(offset, bytes).is_err() {
            *over_limit = true;
            return;
        }
        *inserted_chunks += 1;
    }

    /// Borrow the contiguous file prefix starting at offset 0 without copying.
    pub fn prefix(&self) -> Option<&[u8]> {
        let ParserState::Parsing { buf, .. } = &self.state else {
            return None;
        };
        let end = buf.resident_end_from(0);
        if end == 0 {
            return None;
        }
        let range = ByteRange::from_start_end(0, end)?;
        buf.get(range)
    }

    /// Consume a finished parser, returning the contiguous file prefix starting at offset 0
    /// (which may be shorter than the requested probe at EOF).
    pub fn into_prefix(self) -> Option<Vec<u8>> {
        self.prefix().map(|slice| slice.to_vec())
    }

    /// Attempt to parse the COG index. Returns `Ok(SparseParseResult::NeedsRanges(..))`
    /// with the next byte ranges to fetch, or `Ok(SparseParseResult::Complete(index))`.
    pub fn poll_parse(
        &mut self,
        initial_probe_bytes: u64,
    ) -> Result<SparseParseResult, FormatError> {
        match &mut self.state {
            ParserState::InitialProbe => {
                self.state = ParserState::parsing(self.limits);
                Ok(SparseParseResult::NeedsRanges(vec![(
                    0,
                    initial_probe_bytes,
                )]))
            }
            ParserState::Parsing {
                over_limit: true, ..
            } => Err(FormatError::RetentionLimit),
            ParserState::Parsing { buf, rounds, .. } => match buf.parse()? {
                Parse::Complete(index) => Ok(SparseParseResult::Complete(Box::new(
                    CogIndex::from_header(index)?,
                ))),
                Parse::Incomplete(ranges) => {
                    if *rounds >= self.limits.max_rounds {
                        return Err(FormatError::MaxRoundsExceeded {
                            rounds: *rounds + 1,
                            max: self.limits.max_rounds,
                        });
                    }
                    *rounds += 1;
                    Ok(SparseParseResult::NeedsRanges(
                        ranges.into_iter().map(|r| (r.start(), r.end())).collect(),
                    ))
                }
            },
        }
    }
}

fn map_byte_order(order: cog_header::ByteOrder) -> TiffByteOrder {
    match order {
        cog_header::ByteOrder::Little => TiffByteOrder::Little,
        cog_header::ByteOrder::Big => TiffByteOrder::Big,
    }
}

fn from_tiff_byte_order(order: TiffByteOrder) -> ByteOrder {
    match order {
        TiffByteOrder::Little => ByteOrder::Little,
        TiffByteOrder::Big => ByteOrder::Big,
    }
}

fn map_sample_type(st: cog_header::SampleType) -> Result<SampleType, FormatError> {
    Ok(match st {
        cog_header::SampleType::Uint1 => SampleType::Uint1,
        cog_header::SampleType::Uint4 => SampleType::Uint4,
        cog_header::SampleType::Uint8 => SampleType::Uint8,
        cog_header::SampleType::Int8 => SampleType::Int8,
        cog_header::SampleType::Uint12 => SampleType::Uint12,
        cog_header::SampleType::Uint16 => SampleType::Uint16,
        cog_header::SampleType::Int16 => SampleType::Int16,
        cog_header::SampleType::Uint32 => SampleType::Uint32,
        cog_header::SampleType::Int32 => SampleType::Int32,
        cog_header::SampleType::Uint64 => SampleType::Uint64,
        cog_header::SampleType::Int64 => SampleType::Int64,
        cog_header::SampleType::Float16 => SampleType::Float16,
        cog_header::SampleType::Float32 => SampleType::Float32,
        cog_header::SampleType::Float64 => SampleType::Float64,
        cog_header::SampleType::CInt16 => SampleType::CInt16,
        cog_header::SampleType::CInt32 => SampleType::CInt32,
        cog_header::SampleType::CFloat32 => SampleType::CFloat32,
        cog_header::SampleType::CFloat64 => SampleType::CFloat64,
        _ => {
            return Err(FormatError::UnsupportedSampleType(
                "unknown cog-header sample type",
            ));
        }
    })
}

fn map_compression(c: cog_header::Compression) -> Result<Compression, FormatError> {
    Ok(match c {
        cog_header::Compression::None => Compression::None,
        cog_header::Compression::Lzw => Compression::Lzw,
        cog_header::Compression::Jpeg => Compression::Jpeg,
        cog_header::Compression::Deflate => Compression::Deflate,
        cog_header::Compression::PackBits => Compression::PackBits,
        cog_header::Compression::Zstd => Compression::Zstd,
        cog_header::Compression::Webp => Compression::Webp,
        cog_header::Compression::Jxl => Compression::Jxl,
        cog_header::Compression::Lerc => Compression::Lerc,
        cog_header::Compression::LercDeflate => Compression::LercDeflate,
        cog_header::Compression::LercZstd => Compression::LercZstd,
        cog_header::Compression::Other(code) => {
            return Err(FormatError::UnsupportedCompression(code));
        }
        _ => return Err(FormatError::UnsupportedCompression(c.tiff_code())),
    })
}

fn map_predictor(p: cog_header::Predictor) -> Result<Predictor, FormatError> {
    Ok(match p {
        cog_header::Predictor::None => Predictor::None,
        cog_header::Predictor::HorizontalInt => Predictor::HorizontalInt,
        cog_header::Predictor::FloatingPoint => Predictor::FloatingPoint,
        _ => return Err(FormatError::UnsupportedPredictor(p.tiff_code())),
    })
}

fn map_planar_config(p: cog_header::PlanarConfig) -> PlanarConfig {
    match p {
        cog_header::PlanarConfig::Chunky => PlanarConfig::Chunky,
        cog_header::PlanarConfig::Planar => PlanarConfig::Planar,
    }
}

const IDENTITY_AFFINE: Affine2D = Affine2D {
    a: 1.0,
    b: 0.0,
    c: 0.0,
    d: 0.0,
    e: 1.0,
    f: 0.0,
};

fn convert_mask(mask: cog_header::MaskIfd) -> Result<MaskIfdMeta, FormatError> {
    let cog_header::MaskIfdParts {
        width,
        height,
        tiles_across,
        tiles_down,
        layout: ml,
        tile_table,
        ..
    } = mask.into_full_parts();
    let (tile_width, tile_height) = ml.block_size();
    let is_stripped = matches!(ml.chunking(), Chunking::Strips { .. });
    let compression = map_compression(ml.compression())?;
    let predictor = map_predictor(ml.predictor())?;
    let bits_per_sample = ml.bits_per_sample();

    let (tile_offsets, tile_byte_counts) = tile_table.into_arrays();
    let layout = MaskBlockLayout {
        tile_width,
        tile_height,
        bits_per_sample,
        compression,
        predictor,
    };

    Ok(MaskIfdMeta {
        width,
        height,
        tile_width,
        tile_height,
        tiles_across,
        tiles_down,
        bits_per_sample,
        compression,
        predictor,
        is_stripped,
        layout,
        tile_offsets,
        tile_byte_counts,
    })
}

fn convert_ifd(ifd: cog_header::Ifd) -> Result<IfdMeta, FormatError> {
    let cog_header::IfdParts {
        width,
        height,
        tiles_across,
        tiles_down,
        layout: bl,
        tile_table,
        transform,
        mask,
        ..
    } = ifd.into_full_parts();
    let tile_summary = Some(tile_table.summary());
    let (tile_offsets, tile_byte_counts) = tile_table.into_arrays();
    let (tile_width, tile_height) = bl.block_size();
    let is_stripped = matches!(bl.chunking(), Chunking::Strips { .. });
    let sample_type = map_sample_type(bl.sample_type())?;
    let samples_per_pixel = bl.samples_per_pixel();
    let planar_config = map_planar_config(bl.planar_config());
    let compression = map_compression(bl.compression())?;
    let predictor = map_predictor(bl.predictor())?;
    let byte_order = map_byte_order(bl.byte_order());
    let photometric = bl.photometric().tiff_code();
    let ycbcr = bl.ycbcr().map(|y| YCbCrParams {
        coefficients: y.coefficients,
        reference_black_white: y.reference_black_white,
    });
    let (extra_samples_box, jpeg_tables) = bl.into_buffers();
    let extra_samples = extra_samples_box.into_vec();

    let layout = BlockLayout {
        tile_width,
        tile_height,
        sample_type,
        samples_per_pixel,
        planar_config,
        compression,
        predictor,
        byte_order,
        photometric,
        extra_samples: extra_samples.clone(),
        jpeg_tables: jpeg_tables.clone(),
        is_stripped,
        ycbcr,
    };

    let (pixel_to_crs, crs_to_pixel, gcp_poly) = match transform {
        Some(t) => (t.affine(), t.inverse(), t.gcp_poly().cloned()),
        None => (IDENTITY_AFFINE, IDENTITY_AFFINE, None),
    };

    let mask_ifd = mask.map(convert_mask).transpose()?.map(Box::new);

    Ok(IfdMeta {
        level: crate::LevelIndex {
            width,
            height,
            tile_width,
            tile_height,
            tiles_across,
            tiles_down,
            sample_type,
            samples_per_pixel,
            pixel_to_crs,
            crs_to_pixel,
            gcp_poly,
        },
        planar_config,
        compression,
        predictor,
        photometric,
        extra_samples,
        jpeg_tables,
        mask_ifd,
        is_stripped,
        layout,
        tile_summary,
        tile_offsets,
        tile_byte_counts,
    })
}

impl From<Compression> for BlockEncoding {
    fn from(c: Compression) -> Self {
        match c {
            Compression::None => Self::Raw,
            Compression::Deflate => Self::Deflate,
            Compression::Lzw => Self::Lzw,
            Compression::Zstd => Self::Zstd,
            Compression::Jpeg => Self::Jpeg,
            other => Self::Unsupported(other.tiff_code()),
        }
    }
}

impl From<Predictor> for SampleEncoding {
    fn from(p: Predictor) -> Self {
        match p {
            Predictor::None => Self::None,
            Predictor::HorizontalInt => Self::HorizontalInt,
            Predictor::FloatingPoint => Self::FloatingPoint,
        }
    }
}

impl IfdMeta {
    #[inline]
    pub fn band_layout(&self) -> BandLayout {
        match self.planar_config {
            PlanarConfig::Chunky => BandLayout::Together,
            PlanarConfig::Planar => BandLayout::Separate,
        }
    }
    #[inline]
    pub fn encoding(&self) -> BlockEncoding {
        self.compression.into()
    }
    pub fn interpretation(&self) -> SampleInterpretation {
        SampleInterpretation::from_legacy(self.photometric)
    }
}

impl MaskIfdMeta {
    pub fn decodable(&self) -> bool {
        matches!(self.bits_per_sample, 1 | 8)
            && (self.bits_per_sample != 1 || self.predictor == Predictor::None)
            && BlockEncoding::from(self.compression).streams_rows()
    }

    pub fn block_spec(&self, idx: u32, byte_order: ByteOrder) -> BlockSpec {
        BlockSpec {
            width: self.tile_width,
            height: self.block_height(idx as usize),
            sample_type: if self.bits_per_sample == 1 {
                SampleType::Uint1
            } else {
                SampleType::Uint8
            },
            layout: SampleLayout::Interleaved { spp: 1 },
            encoding: self.compression.into(),
            predictor: self.predictor.into(),
            band_layout: BandLayout::Together,
            interpretation: SampleInterpretation::Mask,
            nodata: Some(0.),
            byte_order,
        }
    }
}

impl BlockSpec {
    pub fn from_ifd(ifd: &IfdMeta, block_idx: u32, nodata: Option<f64>) -> Self {
        let samples_per_block = match ifd.planar_config {
            PlanarConfig::Chunky => ifd.samples_per_pixel,
            PlanarConfig::Planar => 1,
        };
        Self {
            width: ifd.tile_width,
            height: ifd.block_height(block_idx),
            sample_type: ifd.sample_type,
            layout: SampleLayout::Interleaved {
                spp: samples_per_block,
            },
            band_layout: ifd.band_layout(),
            encoding: ifd.encoding(),
            predictor: ifd.predictor.into(),
            byte_order: from_tiff_byte_order(ifd.layout.byte_order),
            interpretation: ifd.interpretation(),
            nodata,
        }
    }
}

/// Helper to query a block's byte range `(offset, len)` from a `CogIndex`.
pub fn block_byte_range(index: &CogIndex, ifd_idx: usize, block_idx: u32) -> Option<(u64, u32)> {
    let ifd = index.ifds.get(ifd_idx)?;
    let offset = *ifd.tile_offsets.get(block_idx as usize)?;
    let len = *ifd.tile_byte_counts.get(block_idx as usize)?;
    if len == 0 { None } else { Some((offset, len)) }
}

/// Helper matching `IfdMeta::tile` for `(tx, ty, band_0based)` -> `(block_idx, TileLocation)`.
pub fn tile_block_index(ifd: &IfdMeta, tx: u32, ty: u32, band: u16) -> Option<(u32, TileLocation)> {
    if tx >= ifd.tiles_across || ty >= ifd.tiles_down {
        return None;
    }
    let row = match ifd.planar_config {
        PlanarConfig::Chunky => ty,
        PlanarConfig::Planar => u32::from(band)
            .checked_mul(ifd.tiles_down)?
            .checked_add(ty)?,
    };
    let idx = row.checked_mul(ifd.tiles_across)?.checked_add(tx)?;
    let len = *ifd.tile_byte_counts.get(idx as usize)?;
    let offset = *ifd.tile_offsets.get(idx as usize)?;
    let loc = if len == 0 {
        TileLocation::Sparse
    } else {
        TileLocation::Data { offset, len }
    };
    Some((idx, loc))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resident_len(parser: &SparseCogParser) -> u64 {
        match &parser.state {
            ParserState::InitialProbe => panic!("not parsing"),
            ParserState::Parsing { buf, .. } => buf.resident_len(),
        }
    }

    fn inserted_chunks(parser: &SparseCogParser) -> usize {
        match &parser.state {
            ParserState::InitialProbe => panic!("not parsing"),
            ParserState::Parsing {
                inserted_chunks, ..
            } => *inserted_chunks,
        }
    }

    fn ranges(result: Result<SparseParseResult, FormatError>) -> Vec<(u64, u64)> {
        match result.unwrap() {
            SparseParseResult::NeedsRanges(ranges) => ranges,
            SparseParseResult::Complete(_) => panic!("unexpected index"),
        }
    }

    #[test]
    fn probes_once_unless_bytes_arrive_first() {
        let mut parser = SparseCogParser::new();
        assert_eq!(ranges(parser.poll_parse(1234)), [(0, 1234)]);
        // The next poll parses, even though nothing has arrived.
        assert_ne!(ranges(parser.poll_parse(1234)), [(0, 1234)]);

        let mut fed = SparseCogParser::new();
        fed.push_chunk(0, b"II*\0\x08\0\0\0".to_vec());
        assert!(ranges(fed.poll_parse(1234)).iter().all(|r| r.0 == 8));
    }

    #[test]
    fn ignores_empty_and_covered_chunks_and_coalesces() {
        let mut parser = SparseCogParser::new();
        parser.push_chunk(10, Vec::new());
        assert_eq!(resident_len(&parser), 0);
        assert_eq!(inserted_chunks(&parser), 0);
        parser.push_chunk(10, vec![0; 10]);
        parser.push_chunk(10, vec![0; 10]);
        parser.push_chunk(12, vec![0; 3]);
        assert_eq!(resident_len(&parser), 10);
        assert_eq!(inserted_chunks(&parser), 1);
        // Partial overlap coalesces and extends resident bytes.
        parser.push_chunk(15, vec![0; 10]);
        parser.push_chunk(40, vec![0; 5]);
        assert_eq!(resident_len(&parser), 20);
        parser.push_chunk(0, vec![0; 30]);
        assert_eq!(resident_len(&parser), 35);
    }

    #[test]
    fn chunk_count_and_byte_limits_fail_the_parse() {
        let mut parser = SparseCogParser::new();
        for i in 0..MAX_RETAINED_CHUNKS as u64 {
            parser.push_chunk(i * 2, vec![0]);
        }
        // Garbage bytes fail or ask for more, but not because of the limit.
        assert!(parser.poll_parse(1).err().is_none_or(|e| !is_limit(&e)));
        parser.push_chunk(u64::MAX / 2, vec![0]);
        assert_eq!(inserted_chunks(&parser), MAX_RETAINED_CHUNKS);
        for _ in 0..2 {
            assert!(parser.poll_parse(1).is_err_and(|e| is_limit(&e)));
        }

        let mut parser = SparseCogParser::new();
        parser.push_chunk(0, vec![0; 8]);
        parser.push_chunk(8, vec![0; MAX_RETAINED_BYTES - 7]);
        assert_eq!(resident_len(&parser), 8);
        assert!(parser.poll_parse(1).is_err_and(|e| is_limit(&e)));
    }

    fn is_limit(error: &FormatError) -> bool {
        error.to_string().contains("retention limit")
    }

    /// Build a valid uncompressed 8-bit Classic TIFF with `n_ifds` chained IFDs placed
    /// `stride` bytes apart (each IFD's `next_ifd` points to the next one).
    fn build_chained_ifd_tiff(dims: &[(u32, u32)], stride: usize) -> Vec<u8> {
        assert!(!dims.is_empty());
        let data_off = 8 + dims.len() * stride;
        let max_strip_bytes = dims
            .iter()
            .map(|&(w, h)| (w * h) as usize)
            .max()
            .unwrap_or(1);
        let mut buf = vec![0u8; data_off + max_strip_bytes];
        buf[0..4].copy_from_slice(b"II*\0");
        buf[4..8].copy_from_slice(&8u32.to_le_bytes());

        for (i, &(w, h)) in dims.iter().enumerate() {
            let off = 8 + i * stride;
            let next_off: u32 = if i + 1 < dims.len() {
                (8 + (i + 1) * stride) as u32
            } else {
                0
            };
            let is_overview = i > 0;
            let entries: [(u16, u16, u32, u32); 9] = [
                (254, 4, 1, if is_overview { 1 } else { 0 }), // NewSubfileType
                (256, 4, 1, w),                               // ImageWidth
                (257, 4, 1, h),                               // ImageLength
                (258, 3, 1, 8),                               // BitsPerSample
                (259, 3, 1, 1),                               // Compression: None
                (262, 3, 1, 1),                               // Photometric: MinIsBlack
                (273, 4, 1, data_off as u32),                 // StripOffsets
                (278, 4, 1, h),                               // RowsPerStrip
                (279, 4, 1, w * h),                           // StripByteCounts
            ];
            let mut p = off;
            buf[p..p + 2].copy_from_slice(&(entries.len() as u16).to_le_bytes());
            p += 2;
            for (tag, ty, count, val) in entries {
                buf[p..p + 2].copy_from_slice(&tag.to_le_bytes());
                buf[p + 2..p + 4].copy_from_slice(&ty.to_le_bytes());
                buf[p + 4..p + 8].copy_from_slice(&count.to_le_bytes());
                buf[p + 8..p + 12].copy_from_slice(&val.to_le_bytes());
                p += 12;
            }
            buf[p..p + 4].copy_from_slice(&next_off.to_le_bytes());
        }
        buf
    }

    #[test]
    fn hostile_chained_ifd_dos_rejected_by_max_rounds() {
        // 70 IFDs spaced 4096 bytes apart so each wave discovers only 1 new IFD,
        // exceeding ParseLimits::default().max_rounds (64).
        let dims: Vec<(u32, u32)> = (0..70).map(|i| (1024 - i * 4, 1024 - i * 4)).collect();
        let file = build_chained_ifd_tiff(&dims, 4096);

        // 1. SparseCogParser rejects after 64 incomplete waves.
        let mut parser = SparseCogParser::new();
        let mut waves = 0usize;
        let err = loop {
            match parser.poll_parse(16) {
                Ok(SparseParseResult::Complete(_)) => {
                    panic!("hostile 70-IFD chain must not complete")
                }
                Ok(SparseParseResult::NeedsRanges(rs)) => {
                    waves += 1;
                    for (start, end) in rs {
                        let s = start as usize;
                        let e = (end as usize).min(file.len());
                        parser.push_chunk(start, file[s..e].to_vec());
                    }
                }
                Err(e) => break e,
            }
        };
        assert!(
            matches!(err, FormatError::MaxRoundsExceeded { max: 64, .. }),
            "expected MaxRoundsExceeded(max=64), got: {err:?}"
        );
        // 1 initial probe + 64 incomplete waves before the 65th fails.
        assert_eq!(waves, 65);

        // 2. cog-header's wave-closure driver (`open_cog_blocking`) rejects with LimitExceeded("max_rounds").
        let driver_err = open_cog_blocking::<_, FormatError>(&file[..16], |rs| {
            Ok(rs
                .into_iter()
                .map(|r| {
                    let s = r.start as usize;
                    let e = (r.end as usize).min(file.len());
                    file[s..e].to_vec()
                })
                .collect())
        })
        .unwrap_err();
        assert!(
            matches!(
                driver_err,
                FormatError::Tiff(TiffError::LimitExceeded {
                    limit: "max_rounds",
                    max: 64,
                    ..
                })
            ),
            "expected LimitExceeded(max_rounds, max=64), got: {driver_err:?}"
        );

        // 3. A benign 4-IFD chain completes cleanly under both drivers.
        let small = build_chained_ifd_tiff(&[(64, 64), (32, 32), (16, 16), (8, 8)], 4096);
        let idx = open_cog_blocking::<_, FormatError>(&small[..16], |rs| {
            Ok(rs
                .into_iter()
                .map(|r| {
                    let s = r.start as usize;
                    let e = (r.end as usize).min(small.len());
                    small[s..e].to_vec()
                })
                .collect())
        })
        .unwrap();
        assert_eq!(idx.ifds.len(), 4);
    }

    #[test]
    fn header_handoff_preserves_tile_storage_and_summary() {
        let file = build_chained_ifd_tiff(&[(16, 16)], 256);
        let header = cog_header::parse_cog(&file).unwrap();
        let table = header.full_res().tile_table();
        let offsets = table.offsets().as_ptr();
        let counts = table.byte_counts().as_ptr();
        let summary = table.summary();
        let index = CogIndex::from_header(header).unwrap();
        let level = index.full_res();
        assert_eq!(level.tile_offsets.as_ptr(), offsets);
        assert_eq!(level.tile_byte_counts.as_ptr(), counts);
        assert_eq!(level.tile_summary, Some(summary));
    }

    #[test]
    fn equal_width_overviews_break_ties_by_descending_height() {
        // Issue #74 in cog-header: equal-width overviews (8x4 stored before 8x8)
        // must be ordered finest-first by descending width, then descending height.
        let file = build_chained_ifd_tiff(&[(16, 16), (8, 4), (8, 8)], 256);
        let idx = parse_cog(&file).unwrap();
        let sizes: Vec<(u32, u32)> = idx.ifds.iter().map(|d| (d.width, d.height)).collect();
        assert_eq!(sizes, [(16, 16), (8, 8), (8, 4)]);
    }

    /// One 1x1 strip holding a zero sample, tagged with `nodata`.
    fn nodata_tiff(bits: u16, format: u16, nodata: &str) -> Vec<u8> {
        let text = [nodata.as_bytes(), b"\0\0\0\0"].concat();
        let entries: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 1),
            (257, 4, 1, 1),
            (258, 3, 1, bits.into()),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 134),
            (278, 4, 1, 1),
            (279, 4, 1, u32::from(bits / 8)),
            (339, 3, 1, format.into()),
            (42113, 2, text.len() as u32, 142),
        ];
        let mut file = b"II*\0\x08\0\0\0\x0a\0".to_vec();
        for (tag, kind, count, value) in entries {
            file.extend(tag.to_le_bytes());
            file.extend(kind.to_le_bytes());
            file.extend(count.to_le_bytes());
            file.extend(value.to_le_bytes());
        }
        file.extend([0; 12]);
        file.extend(text);
        file
    }

    #[test]
    fn float32_nodata_tag_names_the_stored_f32() {
        let nodata = |bits, format, text: &str| {
            let cog = parse_cog(&nodata_tiff(bits, format, text)).unwrap();
            assert_eq!(cog.nodata_raw.as_deref(), Some(text));
            cog.nodata_f64.unwrap()
        };
        for (text, stored) in [
            ("-9999", -9999f32),
            ("-9999.9", -9999.9),
            ("-9999.8999999999996", -9999.9),
            ("0.1", 0.1),
            ("1e+20", 1e20),
            ("-3.4e+38", -3.4e38),
            ("-3.39999999999999996e+38", -3.4e38),
            // Common spellings of the lowest f32, on both sides of it.
            ("-3.4028234663852886e+38", f32::MIN),
            ("-3.40282346638529011e+38", f32::MIN),
            ("-3.4028235e+38", f32::MIN),
            ("-inf", f32::NEG_INFINITY),
            // Precision or range lost in the f32, as in GDAL and the Zarr readers.
            ("16777217", 16_777_216.),
            ("1e-300", 0.),
        ] {
            assert_eq!(nodata(32, 3, text), f64::from(stored), "{text}");
        }
        assert!(nodata(32, 3, "nan").is_nan());
        // No finite f32 is near these, and they must not start to match infinity.
        assert_eq!(nodata(32, 3, "1e+39"), 1e39);
        assert_eq!(nodata(32, 3, "-1.7976931348623157e+308"), f64::MIN);
        // Only Float32 samples were rounded by their writer.
        assert_eq!(nodata(64, 3, "-9999.9"), -9999.9);
        assert_eq!(nodata(64, 3, "-3.4028235e+38"), -3.4028235e38);
        assert_eq!(nodata(16, 1, "0.1"), 0.1);
        assert_eq!(nodata(32, 2, "16777217"), 16_777_217.);
    }

    #[test]
    fn rpc_only_georef_is_not_an_exact_geo_transform() {
        let file = build_chained_ifd_tiff(&[(16, 16)], 256);
        let header = cog_header::parse_cog(&file).unwrap();
        let mut line_num = [0.0; 20];
        let mut line_den = [0.0; 20];
        let mut samp_num = [0.0; 20];
        let mut samp_den = [0.0; 20];
        line_num[2] = 1.0; // line ~ lat
        samp_num[1] = 1.0; // samp ~ lon
        line_den[0] = 1.0;
        samp_den[0] = 1.0;
        let coeffs = cog_header::RpcCoeffs {
            err_bias: -1.0,
            err_rand: -1.0,
            line_off: 8.0,
            samp_off: 8.0,
            lat_off: 0.0,
            long_off: 0.0,
            height_off: 0.0,
            line_scale: 8.0,
            samp_scale: 8.0,
            lat_scale: 1.0,
            long_scale: 1.0,
            height_scale: 100.0,
            line_num_coeff: line_num,
            line_den_coeff: line_den,
            samp_num_coeff: samp_num,
            samp_den_coeff: samp_den,
            pixel_is_area: true,
        };
        let rpc = cog_header::Rpc::new(coeffs).unwrap();
        let with_rpc = header.with_rpc(rpc).unwrap();
        let idx = CogIndex::from_header(with_rpc).unwrap();
        assert_eq!(idx.georef, Georef::Rpc);
        assert!(idx.rpc.is_some());
        assert!(!idx.has_geo_transform());
    }
}
