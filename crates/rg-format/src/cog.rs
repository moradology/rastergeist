use cogzilla_codec::{Compression, PlanarConfig, Predictor};
use cogzilla_raster::SampleType;
use cogzilla_tiff::{CogIndex, IfdMeta, SparseParseResult, TileLocation, parse_cog_sparse_batch};
use rg_core::ByteOrder;

use crate::{FormatError, TiffByteOrder};

// `cogzilla-tiff` caps decoded metadata at 64 MiB, which is at most 128 MiB on the
// wire (LONG8 byte counts decode to u32), and walks at most 64 IFDs. These limits
// leave room for the probe and bound a source that keeps asking for more ranges.
const MAX_RETAINED_BYTES: usize = 192 << 20;
const MAX_RETAINED_CHUNKS: usize = 4096;

/// Sans-IO state machine for parsing COG/TIFF headers and IFD chains from sparse range fetches.
///
/// # Retention
///
/// Fetched ranges are held until the parser is dropped. No retained chunk is empty
/// or lies inside another: the TIFF parser reads each value from a single chunk, so
/// a covered chunk is never needed. Exceeding 4096 chunks or 192 MiB in total
/// discards the offending chunk and fails every later `poll_parse`.
#[derive(Debug, Default)]
pub struct SparseCogParser {
    state: ParserState,
}

#[derive(Debug, Default)]
enum ParserState {
    /// Nothing requested or received yet.
    #[default]
    InitialProbe,
    /// The probe was requested, or bytes arrived without one.
    Parsing {
        chunks: Vec<(u64, Vec<u8>)>,
        over_limit: bool,
    },
}

impl ParserState {
    fn parsing() -> Self {
        Self::Parsing {
            chunks: Vec::new(),
            over_limit: false,
        }
    }
}

fn covers(outer: &(u64, Vec<u8>), inner: &(u64, Vec<u8>)) -> bool {
    let end = |chunk: &(u64, Vec<u8>)| chunk.0.saturating_add(chunk.1.len() as u64);
    outer.0 <= inner.0 && end(inner) <= end(outer)
}

impl SparseCogParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a completed byte range `(offset, bytes)`.
    pub fn push_chunk(&mut self, offset: u64, bytes: Vec<u8>) {
        if matches!(self.state, ParserState::InitialProbe) {
            self.state = ParserState::parsing();
        }
        let ParserState::Parsing { chunks, over_limit } = &mut self.state else {
            return;
        };
        let new = (offset, bytes);
        if new.1.is_empty() || chunks.iter().any(|old| covers(old, &new)) {
            return;
        }
        chunks.retain(|old| !covers(&new, old));
        let retained: usize = chunks.iter().map(|chunk| chunk.1.len()).sum();
        if chunks.len() >= MAX_RETAINED_CHUNKS
            || new.1.len() > MAX_RETAINED_BYTES.saturating_sub(retained)
        {
            *over_limit = true;
        } else {
            chunks.push(new);
        }
    }

    /// Attempt to parse the COG index. Returns `Ok(SparseParseResult::NeedsRanges(..))`
    /// with the next byte ranges to fetch, or `Ok(SparseParseResult::Complete(index))`.
    pub fn poll_parse(
        &mut self,
        initial_probe_bytes: u64,
    ) -> Result<SparseParseResult, FormatError> {
        match &self.state {
            ParserState::InitialProbe => {
                self.state = ParserState::parsing();
                Ok(SparseParseResult::NeedsRanges(vec![(
                    0,
                    initial_probe_bytes,
                )]))
            }
            ParserState::Parsing {
                over_limit: true, ..
            } => Err(cogzilla_tiff::TiffError::Corrupt(
                "TIFF metadata ranges exceed retention limit",
            )
            .into()),
            ParserState::Parsing { chunks, .. } => Ok(parse_cog_sparse_batch(chunks)?),
        }
    }
}

fn from_tiff_byte_order(order: TiffByteOrder) -> ByteOrder {
    match order {
        TiffByteOrder::Little => ByteOrder::Little,
        TiffByteOrder::Big => ByteOrder::Big,
    }
}

/// Sample order in the decoded buffer. Zarr bytes retain their native C axis order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleLayout {
    Interleaved { spp: u16 },
    PlaneSequential { planes: u16 },
}

impl SampleLayout {
    /// Linear C-order sample index, before multiplying by bytes per sample.
    pub fn plane_offset(self, plane: u16, pixel: usize, pixels: usize) -> Option<usize> {
        if pixel >= pixels {
            return None;
        }
        match self {
            Self::Interleaved { spp } if plane < spp => {
                pixel.checked_mul(spp.into())?.checked_add(plane.into())
            }
            Self::PlaneSequential { planes } if plane < planes => {
                usize::from(plane).checked_mul(pixels)?.checked_add(pixel)
            }
            _ => None,
        }
    }
}

/// Descriptor for a TIFF tile, strip, or Zarr inner chunk.
#[derive(Debug, Clone, Copy)]
pub struct BlockSpec {
    pub width: u32,
    pub height: u32,
    pub sample_type: SampleType,
    pub layout: SampleLayout,
    pub zarr_codec: Option<crate::zarr::ChunkCodec>,
    pub samples_per_pixel: u16,
    pub planar_config: PlanarConfig,
    pub compression: Compression,
    pub predictor: Predictor,
    pub byte_order: ByteOrder,
    pub photometric: u16,
    pub nodata: Option<f64>,
}

impl BlockSpec {
    /// Packed, MSB-first TIFF internal mask. The consumer sees a normalized byte per texel.
    pub fn packed_mask(self) -> bool {
        self.photometric == 4 && self.sample_type == SampleType::Uint1
    }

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
            zarr_codec: None,
            samples_per_pixel: samples_per_block,
            planar_config: ifd.planar_config,
            compression: ifd.compression,
            predictor: ifd.predictor,
            byte_order: from_tiff_byte_order(ifd.layout.byte_order),
            photometric: ifd.photometric,
            nodata,
        }
    }

    #[inline]
    pub fn bytes_per_sample(&self) -> usize {
        self.sample_type.bytes_per_sample()
    }

    /// Byte range for the selected rows of a contiguous plane in an admitted block.
    pub(crate) fn plane_range(
        &self,
        plane: u16,
        rows: std::ops::Range<u32>,
    ) -> std::ops::Range<usize> {
        let SampleLayout::PlaneSequential { planes } = self.layout else {
            unreachable!()
        };
        assert!(plane < planes && rows.start <= rows.end && rows.end <= self.height);
        let stride = self.width as usize * self.bytes_per_sample();
        let first = usize::from(plane) * self.height as usize;
        (first + rows.start as usize) * stride..(first + rows.end as usize) * stride
    }

    /// Size of one row across all samples, checked against the target address width.
    #[inline]
    pub fn row_stride_bytes(&self) -> Result<usize, FormatError> {
        (self.width as usize)
            .checked_mul(self.samples_per_pixel as usize)
            .and_then(|n| n.checked_mul(self.bytes_per_sample()))
            .ok_or(FormatError::BlockTooLarge)
    }

    /// Size of the complete decoded block, or an error if either product overflows.
    #[inline]
    pub fn total_decoded_bytes(&self) -> Result<usize, FormatError> {
        self.row_stride_bytes()?
            .checked_mul(self.height as usize)
            .ok_or(FormatError::BlockTooLarge)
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
    let idx = match ifd.planar_config {
        PlanarConfig::Chunky => ty * ifd.tiles_across + tx,
        PlanarConfig::Planar => {
            (band as u32) * (ifd.tiles_across * ifd.tiles_down) + ty * ifd.tiles_across + tx
        }
    };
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

    fn retained(parser: &SparseCogParser) -> Vec<(u64, usize)> {
        match &parser.state {
            ParserState::InitialProbe => panic!("not parsing"),
            ParserState::Parsing { chunks, .. } => {
                chunks.iter().map(|c| (c.0, c.1.len())).collect()
            }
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
    fn retains_no_empty_or_covered_chunks() {
        let mut parser = SparseCogParser::new();
        parser.push_chunk(10, Vec::new());
        assert_eq!(retained(&parser), []);
        parser.push_chunk(10, vec![0; 10]);
        parser.push_chunk(10, vec![0; 10]);
        parser.push_chunk(12, vec![0; 3]);
        assert_eq!(retained(&parser), [(10, 10)]);
        // A partial overlap is kept: neither chunk covers the other.
        parser.push_chunk(15, vec![0; 10]);
        parser.push_chunk(40, vec![0; 5]);
        assert_eq!(retained(&parser), [(10, 10), (15, 10), (40, 5)]);
        parser.push_chunk(0, vec![0; 30]);
        assert_eq!(retained(&parser), [(40, 5), (0, 30)]);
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
        assert_eq!(retained(&parser).len(), MAX_RETAINED_CHUNKS);
        for _ in 0..2 {
            assert!(parser.poll_parse(1).is_err_and(|e| is_limit(&e)));
        }

        let mut parser = SparseCogParser::new();
        parser.push_chunk(0, vec![0; 8]);
        parser.push_chunk(8, vec![0; MAX_RETAINED_BYTES - 7]);
        assert_eq!(retained(&parser), [(0, 8)]);
        assert!(parser.poll_parse(1).is_err_and(|e| is_limit(&e)));
    }

    fn is_limit(error: &FormatError) -> bool {
        error.to_string().contains("retention limit")
    }
}
