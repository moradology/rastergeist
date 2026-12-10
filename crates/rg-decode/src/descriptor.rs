//! Version 1 has a 40-byte fixed header, a length-prefixed UTF-8 validator,
//! and exactly 52 bytes per block. The two otherwise unused key padding bytes
//! hold the row window (zero means full). The last record byte selects JPEG.
//! Integer fields are little endian. No native layout or enum discriminants
//! cross this boundary.

use std::collections::BTreeMap;

use cogzilla_codec::{Compression, PlanarConfig, Predictor};
use rg_core::{BlockKey, ByteOrder, FetchId, SampleType, SourceId};
use rg_format::{BlockSpec, SinkMode};
use thiserror::Error;

pub const RECORD_BYTES: usize = 52;
pub const STAGING_BYTES: usize = 64 * 1024;

/// The request, validator, FetchTable entries and slice descriptions survive
/// block settlement until network EOF. Includes a sparse first B-tree node.
pub fn fetch_overhead(nblocks: usize) -> Option<usize> {
    nblocks.checked_mul(512)?.checked_add(8 << 10)
}

/// Payload and sparse registry-node storage for a resident JPEG table entry.
pub fn table_overhead(len: usize) -> Option<usize> {
    len.checked_add(1024)
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("invalid remote decode descriptor: {0}")]
pub struct DescError(pub &'static str);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JpegPath {
    Zune,
    Native,
}

#[derive(Debug, Clone)]
pub struct FetchDescriptor {
    pub epoch: u32,
    pub fetch: FetchId,
    pub source: SourceId,
    pub start: u64,
    pub end: u64,
    pub validator: Option<String>,
    pub blocks: Vec<BlockDescriptor>,
}

#[derive(Debug, Clone, Copy)]
pub struct BlockDescriptor {
    pub key: BlockKey,
    pub generation: u32,
    pub offset: u64,
    pub len: u32,
    pub stop_row: Option<u32>,
    pub spec: BlockSpec,
    pub sink_mode: SinkMode,
    pub jpeg_path: JpegPath,
}

impl BlockDescriptor {
    /// Cap the window even on non-single-segment frames. The limit and the
    /// reservation are derived from the same (validated) descriptor.
    pub fn zstd_window(&self) -> usize {
        self.spec
            .total_decoded_bytes()
            .unwrap_or(usize::MAX)
            .clamp(1 << 10, 8 << 20)
    }

    /// Bytes reserved while a decoder holds this block, excluding the worker's
    /// single shared network staging slab, transfer slabs and table registry.
    pub fn footprint(&self) -> Option<usize> {
        let stride = self.spec.row_stride_bytes().ok()?;
        self.spec.total_decoded_bytes().ok()?;
        let rows = match self.sink_mode {
            SinkMode::Full => self.spec.height,
            SinkMode::Window { rows } => rows.min(self.spec.height),
        };
        let sink = stride.checked_mul(rows as usize)?;
        let predictor = if self.spec.predictor == Predictor::FloatingPoint {
            stride
        } else {
            0
        };
        let scratch = match self.spec.compression {
            Compression::None => 0,
            Compression::Deflate => 48 << 10,
            Compression::Lzw => 4096 * 8,
            Compression::Zstd => {
                let window = self.zstd_window();
                let block = window.min(128 << 10);
                let compressed = (self.len as usize).min((128 << 10) + 3);
                // Ring growth holds old and new allocations concurrently.
                // The literal Vec can grow to 2 blocks and the sequence Vec to
                // 8 blocks (12 bytes per sequence, at least 3 output bytes).
                // Also retain the pending compressed unit and its parser copy,
                // each with amortized Vec growth, and Huffman/FSE tables.
                (window + block + 1)
                    .checked_mul(3)?
                    .checked_add(block.checked_mul(10)?)?
                    .checked_add(compressed.checked_mul(4)?)?
                    .checked_add(64 << 10)?
            }
            Compression::Jpeg => {
                // jpeg_fits_worker enforces <= 2x2 sampling and dimensions within
                // one 16x16 MCU of the descriptor. Progressive (and multiscan baseline)
                // zune uses i16 coefficients for a whole image, in addition to the
                // optional padded u8 pixel buffer. Scanline and upsampler arrays
                // scale with padded width even on a tile only one row high.
                let row = (self.spec.width as usize)
                    .checked_next_multiple_of(16)?
                    .checked_mul(self.spec.samples_per_pixel.into())?;
                let height = (self.spec.height as usize).checked_next_multiple_of(16)?;
                row.checked_mul(height)?
                    .checked_mul(3)?
                    .checked_add(row.checked_mul(192)?)?
                    .checked_add(64 << 10)?
                    // Compressed Vec growth, interchange stream, retained APP metadata
                    // and directory entries, including fallback from external decode.
                    .checked_add((self.len as usize).checked_mul(8)?)?
            }
            _ => return None,
        };
        // The slot and decoder struct are live in addition to codec payload.
        // Shared request/node overhead is held separately through EOF.
        sink.checked_add(predictor)?
            .checked_add(scratch)?
            .checked_add(2 << 10)
    }

    fn validate(&self) -> Result<(), DescError> {
        if self.spec.zarr_codec.is_some()
            || !matches!(
                self.spec.layout,
                rg_format::SampleLayout::Interleaved { .. }
            )
        {
            return Err(DescError("local chunk codec"));
        }
        if self.len == 0
            || self.spec.width == 0
            || self.spec.height == 0
            || self.spec.samples_per_pixel == 0
        {
            return Err(DescError("empty block"));
        }
        if let SinkMode::Window { rows } = self.sink_mode
            && (rows == 0
                || rows > u16::MAX.into()
                || matches!(self.spec.compression, Compression::Jpeg | Compression::Lzw))
        {
            return Err(DescError("invalid row window"));
        }
        if self
            .stop_row
            .is_some_and(|r| r > self.spec.height || r == u32::MAX)
            || self.jpeg_path == JpegPath::Native && self.spec.compression != Compression::Jpeg
            || self.footprint().is_none()
        {
            return Err(DescError("invalid codec or horizon"));
        }
        Ok(())
    }
}

const SAMPLES: [SampleType; 19] = {
    use SampleType::*;
    [
        Bool, Uint1, Uint4, Uint8, Int8, Uint12, Uint16, Int16, Uint32, Int32, Uint64, Int64,
        Float16, Float32, Float64, CInt16, CInt32, CFloat32, CFloat64,
    ]
};

impl FetchDescriptor {
    /// Inspect framing and cardinality without allocating. Workers use the
    /// count to enforce the metadata budget before parsing the records.
    pub(crate) fn record_count(blob: &[u8]) -> Result<usize, DescError> {
        let hdr = blob
            .first_chunk::<41>()
            .ok_or(DescError("truncated descriptor"))?;
        if &hdr[..4] != b"RGFD" || u16::from_le_bytes([hdr[4], hdr[5]]) != 1 {
            return Err(DescError("magic or version"));
        }
        let count = usize::from(u16::from_le_bytes([hdr[6], hdr[7]]));
        if count == 0 || blob.len() != 41 + usize::from(hdr[40]) + count * RECORD_BYTES {
            return Err(DescError("record count"));
        }
        Ok(count)
    }

    fn validate(&self) -> Result<(), DescError> {
        if self.start >= self.end
            || self.blocks.is_empty()
            || self.blocks.len() > u16::MAX.into()
            || self
                .validator
                .as_ref()
                .is_some_and(|v| v.is_empty() || v.len() > 255)
        {
            return Err(DescError("invalid range, count or validator"));
        }
        let mut keys = BTreeMap::new();
        for b in &self.blocks {
            b.validate()?;
            if b.key.source != self.source
                || keys.insert(b.key, ()).is_some()
                || b.offset < self.start
                || b.offset
                    .checked_add(u64::from(b.len))
                    .is_none_or(|end| end > self.end)
            {
                return Err(DescError("duplicate or out-of-span block"));
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, DescError> {
        self.validate()?;
        let validator = self.validator.as_deref().unwrap_or("").as_bytes();
        let mut out = Vec::with_capacity(41 + validator.len() + RECORD_BYTES * self.blocks.len());
        out.extend_from_slice(b"RGFD");
        macro_rules! put {
            ($value:expr) => {
                out.extend_from_slice(&$value.to_le_bytes())
            };
        }
        put!(1u16);
        put!(self.blocks.len() as u16);
        put!(self.epoch);
        put!(self.fetch.0);
        put!(self.source.0);
        put!(self.start);
        put!(self.end);
        out.push(validator.len() as u8);
        out.extend_from_slice(validator);
        for b in &self.blocks {
            let s = b.spec;
            put!(b.key.source.0);
            put!(b.key.ifd);
            let rows = match b.sink_mode {
                SinkMode::Full => 0,
                SinkMode::Window { rows } => rows as u16,
            };
            put!(rows);
            put!(b.key.block_idx);
            put!(b.generation);
            put!(b.offset);
            put!(b.len);
            put!(b.stop_row.unwrap_or(u32::MAX));
            put!(s.width);
            put!(s.height);
            out.push(
                SAMPLES
                    .iter()
                    .position(|&v| v == s.sample_type)
                    .ok_or(DescError("sample type"))? as u8,
            );
            put!(s.samples_per_pixel);
            out.push(if s.planar_config == PlanarConfig::Chunky {
                1
            } else {
                2
            });
            put!(s.compression.tiff_code());
            put!(s.predictor.tiff_code());
            out.push(u8::from(s.byte_order == ByteOrder::Big));
            put!(s.photometric);
            out.push(u8::from(b.jpeg_path == JpegPath::Native));
        }
        Ok(out)
    }

    pub fn decode(mut bytes: &[u8]) -> Result<Self, DescError> {
        fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8], DescError> {
            let (head, tail) = src
                .split_at_checked(n)
                .ok_or(DescError("truncated descriptor"))?;
            *src = tail;
            Ok(head)
        }
        macro_rules! get {
            ($ty:ty) => {
                <$ty>::from_le_bytes(take(&mut bytes, size_of::<$ty>())?.try_into().unwrap())
            };
        }
        if take(&mut bytes, 4)? != b"RGFD" || get!(u16) != 1 {
            return Err(DescError("magic or version"));
        }
        let count = usize::from(get!(u16));
        let epoch = get!(u32);
        let fetch = FetchId(get!(u64));
        let source = SourceId(get!(u32));
        let start = get!(u64);
        let end = get!(u64);
        let n = get!(u8) as usize;
        let v =
            std::str::from_utf8(take(&mut bytes, n)?).map_err(|_| DescError("validator UTF-8"))?;
        let validator = (!v.is_empty()).then(|| v.to_owned());
        if bytes.len() != count * RECORD_BYTES {
            return Err(DescError("record count"));
        }
        let mut blocks = Vec::with_capacity(count);
        for _ in 0..count {
            let key_source = SourceId(get!(u32));
            let ifd = get!(u16);
            let rows = get!(u16);
            let key = BlockKey {
                source: key_source,
                ifd,
                block_idx: get!(u32),
            };
            let generation = get!(u32);
            let offset = get!(u64);
            let len = get!(u32);
            let stop = get!(u32);
            let width = get!(u32);
            let height = get!(u32);
            let sample_type = *SAMPLES
                .get(get!(u8) as usize)
                .ok_or(DescError("sample type"))?;
            let samples_per_pixel = get!(u16);
            let planar_config = match get!(u8) {
                1 => PlanarConfig::Chunky,
                2 => PlanarConfig::Planar,
                _ => return Err(DescError("planar config")),
            };
            let compression = match get!(u16) {
                1 => Compression::None,
                5 => Compression::Lzw,
                7 => Compression::Jpeg,
                8 | 32946 => Compression::Deflate,
                50000 => Compression::Zstd,
                _ => return Err(DescError("compression")),
            };
            let predictor = match get!(u16) {
                1 => Predictor::None,
                2 => Predictor::HorizontalInt,
                3 => Predictor::FloatingPoint,
                _ => return Err(DescError("predictor")),
            };
            let byte_order = match get!(u8) {
                0 => ByteOrder::Little,
                1 => ByteOrder::Big,
                _ => return Err(DescError("byte order")),
            };
            let photometric = get!(u16);
            let jpeg_path = match get!(u8) {
                0 => JpegPath::Zune,
                1 => JpegPath::Native,
                _ => return Err(DescError("JPEG path")),
            };
            let spec = BlockSpec {
                width,
                height,
                sample_type,
                layout: rg_format::SampleLayout::Interleaved {
                    spp: samples_per_pixel,
                },
                zarr_codec: None,
                samples_per_pixel,
                planar_config,
                compression,
                predictor,
                byte_order,
                photometric,
                nodata: None,
            };
            blocks.push(BlockDescriptor {
                key,
                generation,
                offset,
                len,
                stop_row: (stop != u32::MAX).then_some(stop),
                spec,
                sink_mode: if rows == 0 {
                    SinkMode::Full
                } else {
                    SinkMode::Window { rows: rows.into() }
                },
                jpeg_path,
            });
        }
        let desc = Self {
            epoch,
            fetch,
            source,
            start,
            end,
            validator,
            blocks,
        };
        desc.validate()?;
        Ok(desc)
    }
}

impl BlockDescriptor {
    /// The JPEG decoder can hold a private table copy and a spliced stream
    /// simultaneously. The registry itself is charged once per worker.
    pub fn footprint_with_tables(&self, table_len: usize) -> Option<usize> {
        let tables = if self.spec.compression == Compression::Jpeg {
            table_len.checked_mul(8)?
        } else {
            0
        };
        self.footprint()?.checked_add(tables)
    }
}
