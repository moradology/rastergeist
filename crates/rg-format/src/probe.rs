//! Opening a selected source requires no executor or network handles.
//! The transport validates status and body extents before delivering bytes.
use crate::{FormatError, SourceIndex, SparseCogParser, SparseParseResult};
use rg_core::{FetchMode, ObjectId, ReadRequest};

/// Identity observed by the transport. HEAD has no bytes but carries size.
#[derive(Default, Copy, Clone, Debug)]
pub struct ProbeResponse<'a> {
    pub size: Option<u64>,
    pub validator: Option<&'a str>,
}

pub enum ProbeStep {
    Need(Vec<ReadRequest>),
    Ready(Box<SourceIndex>),
}

/// Downstream readers may issue dependent waves of reads. A probe is cold-path
/// state only. The resulting index has concrete, allocation-free block lookup.
pub trait IndexedProbe: Send {
    fn poll(&mut self) -> Result<ProbeStep, FormatError>;
    fn push(
        &mut self,
        request: ReadRequest,
        response: ProbeResponse<'_>,
        bytes: Vec<u8>,
    ) -> Result<(), FormatError>;
    fn retained_meta_bytes(&self) -> usize;
    fn object_uri(&self, _object: ObjectId) -> Option<rg_core::ObjectUri> {
        None
    }
}

pub enum SourceProbe {
    Tiff(SparseCogParser),
    Indexed(Box<dyn IndexedProbe>),
    #[cfg(feature = "zarr")]
    Zarr(Box<crate::zarr::probe::ZarrProbe>),
}
impl Default for SourceProbe {
    fn default() -> Self {
        Self::Tiff(SparseCogParser::default())
    }
}
impl SourceProbe {
    pub fn poll(&mut self, initial: u64) -> Result<ProbeStep, FormatError> {
        match self {
            Self::Tiff(parser) => Ok(match parser.poll_parse(initial)? {
                SparseParseResult::Complete(index) => {
                    ProbeStep::Ready(Box::new(SourceIndex::Tiff(*index)))
                }
                SparseParseResult::NeedsRanges(ranges) => ProbeStep::Need(
                    ranges
                        .into_iter()
                        .filter(|(s, e)| e > s)
                        .map(|(offset, end)| ReadRequest {
                            object: ObjectId::ROOT,
                            mode: FetchMode::Range,
                            offset,
                            len: end - offset,
                        })
                        .collect(),
                ),
            }),
            Self::Indexed(reader) => reader.poll(),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => z.poll(),
        }
    }
    pub fn push(
        &mut self,
        r: ReadRequest,
        response: ProbeResponse<'_>,
        bytes: Vec<u8>,
    ) -> Result<(), FormatError> {
        if bytes.len() as u64 > r.len {
            return Err(FormatError::BlockTooLarge);
        }
        match self {
            Self::Tiff(p) if r.object == ObjectId::ROOT && r.mode == FetchMode::Range => {
                p.push_chunk(r.offset, bytes);
                Ok(())
            }
            #[cfg(feature = "zarr")]
            Self::Zarr(z) if r.mode == FetchMode::Range && r.offset == 0 => {
                z.accept(r.object, bytes)
            }
            Self::Indexed(reader) => reader.push(r, response, bytes),
            _ => Err(FormatError::FailedBlock),
        }
    }
    pub fn retained_meta_bytes(&self) -> usize {
        match self {
            Self::Tiff(p) => p.retained_meta_bytes() as usize,
            Self::Indexed(p) => p.retained_meta_bytes(),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => z.retained_meta_bytes(),
        }
    }
    pub fn object_uri(&self, object: ObjectId) -> Option<rg_core::ObjectUri> {
        match self {
            Self::Indexed(p) => p.object_uri(object),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => z.key(object).map(rg_core::ObjectUri::Store),
            _ => None,
        }
    }
    pub fn prefix(&self) -> Option<&[u8]> {
        match self {
            Self::Tiff(p) => p.prefix(),
            _ => None,
        }
    }
}
