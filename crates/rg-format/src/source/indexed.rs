//! Preselected two-dimensional raster with regular or externally supplied pages.
use super::*;
use rg_core::{ObjectUri, ReadRequest};
use std::sync::Arc;

/// Manifest-pinned validator required on a virtual chunk response.
#[cfg(feature = "format-virtual-zarr")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirtualValidator {
    /// Required strong HTTP ETag.
    Etag(Arc<str>),
    /// Required Last-Modified upper bound (seconds since Unix epoch).
    LastModified(u64),
}

/// Resumable directory resolution outcome for virtual stores that perform
/// dependent metadata I/O (e.g. Icechunk lazy manifest loading).
#[cfg(feature = "format-virtual-zarr")]
pub enum DirectoryStep {
    Need(Vec<ReadRequest>),
    Ready(Vec<BlockAddress>),
}

/// Query-owned resumable resolution job for a deferred directory page.
#[cfg(feature = "format-virtual-zarr")]
pub trait DirectoryReadJob: crate::probe::ProbeSend {
    fn poll(&mut self) -> Result<DirectoryStep, crate::FormatError>;
    fn push(
        &mut self,
        request: ReadRequest,
        response: crate::probe::ProbeResponse<'_>,
        bytes: Vec<u8>,
    ) -> Result<(), crate::FormatError>;
    fn allows_missing(&self, _request: ReadRequest) -> bool {
        false
    }
    fn push_missing(&mut self, _request: ReadRequest) -> Result<(), crate::FormatError> {
        Err(crate::FormatError::FailedBlock)
    }
    fn retained_meta_bytes(&self) -> usize;
}

/// One batch per visible directory node. A result can name a dependent node.
/// The reader owns stable object and payload IDs for the lifetime of this index.
pub trait DirectoryReader: std::fmt::Debug + Send + Sync {
    fn page(&self, block: u32) -> PageId;
    fn request(&self, page: PageId) -> Result<Option<ReadRequest>, crate::FormatError>;
    fn resolve(
        &self,
        page: PageId,
        blocks: &[u32],
        bytes: &[u8],
    ) -> Result<Vec<BlockAddress>, crate::FormatError>;
    #[cfg(feature = "format-virtual-zarr")]
    fn start_job(
        &self,
        _page: PageId,
        _blocks: Vec<u32>,
    ) -> Result<Option<Box<dyn DirectoryReadJob>>, crate::FormatError> {
        Ok(None)
    }
    #[cfg(feature = "format-virtual-zarr")]
    fn block_validator(&self, _block: u32) -> Option<VirtualValidator> {
        None
    }
    fn object_uri(&self, object: ObjectId) -> Option<ObjectUri>;
    fn payload(&self, _id: PayloadId) -> Option<Arc<[u8]>> {
        None
    }
    fn retained_meta_bytes(&self) -> usize;
}

#[derive(Debug, Clone)]
pub enum Directory {
    Deferred(Arc<dyn DirectoryReader>),
    /// Raw blocks with fixed start-to-start byte spacing.
    Regular {
        offset: u64,
        stride: u32,
    },
    /// Complete in-memory pages in spatial order. Only the last may be short.
    Pages {
        page_size: u32,
        pages: Vec<Box<[BlockAddress]>>,
    },
}
#[derive(Debug, Clone)]
pub struct IndexedRaster {
    pub(super) level: LevelIndex,
    pub(super) keys: GeoKeys,
    pub(super) geographic: bool,
    pub(super) clip_rows: bool,
    spec: BlockSpec,
    directory: Directory,
    count: u32,
}
impl IndexedRaster {
    pub fn reader(&self) -> Option<&dyn DirectoryReader> {
        match &self.directory {
            Directory::Deferred(r) => Some(r.as_ref()),
            _ => None,
        }
    }

    pub fn new(
        width: u32,
        height: u32,
        spec: BlockSpec,
        edge: EdgeBlocks,
        registration: Option<(GeoKeys, Affine2D)>,
        mut directory: Directory,
    ) -> Option<Self> {
        if width == 0
            || height == 0
            || spec.width == 0
            || spec.height == 0
            || spec.samples_per_pixel() == 0
        {
            return None;
        }
        let across = width.div_ceil(spec.width);
        let down = height.div_ceil(spec.height);
        let count = across.checked_mul(down)?;
        if count > 1 << 31 {
            return None;
        }
        let geographic = registration.is_some();
        let (keys, pixel_to_crs) = registration.unwrap_or_else(|| {
            (
                GeoKeys::default(),
                Affine2D {
                    a: 1.,
                    b: 0.,
                    c: 0.,
                    d: 0.,
                    e: 1.,
                    f: 0.,
                },
            )
        });
        let level = LevelIndex {
            width,
            height,
            tile_width: spec.width,
            tile_height: spec.height,
            tiles_across: across,
            tiles_down: down,
            sample_type: spec.sample_type,
            samples_per_pixel: spec.samples_per_pixel(),
            pixel_to_crs,
            crs_to_pixel: pixel_to_crs.invert()?,
            gcp_poly: None,
        };
        spec.total_decoded_bytes().ok()?;
        match &mut directory {
            Directory::Deferred(_) => {}
            Directory::Regular { offset, stride } => {
                if !matches!(spec.encoding, crate::BlockEncoding::Raw)
                    || spec.total_decoded_bytes().ok()? > *stride as usize
                {
                    return None;
                }
                offset.checked_add(u64::from(count) * u64::from(*stride))?;
            }
            Directory::Pages { page_size, pages } => {
                if *page_size == 0 || pages.len() != count.div_ceil(*page_size) as usize {
                    return None;
                }
                for (i, page) in pages.iter_mut().enumerate() {
                    if page.len() != (*page_size).min(count - i as u32 * *page_size) as usize {
                        return None;
                    }
                    for addr in page {
                        if let BlockAddress::Range {
                            object,
                            offset,
                            len,
                        } = addr
                        {
                            if *object != ObjectId::ROOT || *len == 0 {
                                return None;
                            }
                            offset.checked_add(u64::from(*len))?;
                        } else if let BlockAddress::Fill { value } = addr {
                            *value = typed_fill(*value, spec.sample_type)?;
                        } else if matches!(
                            addr,
                            BlockAddress::Pending { .. }
                                | BlockAddress::Inline { .. }
                                | BlockAddress::Whole { .. }
                        ) {
                            return None;
                        }
                    }
                }
            }
        }
        Some(Self {
            level,
            keys,
            geographic,
            clip_rows: edge == EdgeBlocks::ClippedRows,
            spec,
            directory,
            count,
        })
    }
    pub(super) fn spec(&self, l: u16, idx: u32) -> Option<BlockSpec> {
        if l != 0 || idx >= self.count {
            return None;
        }
        let mut spec = self.spec;
        if self.clip_rows {
            spec.height = spec
                .height
                .min(self.level.height - (idx / self.level.tiles_across) * spec.height)
        }
        Some(spec)
    }
    pub fn locate(&self, l: u16, x: u32, y: u32, band: u16) -> Option<LocatedBlock> {
        if x >= self.level.tiles_across
            || y >= self.level.tiles_down
            || band >= self.level.samples_per_pixel
        {
            return None;
        }
        let block_idx = y * self.level.tiles_across + x;
        let spec = self.spec(l, block_idx)?;
        let address = match &self.directory {
            Directory::Deferred(r) => BlockAddress::Pending {
                page: r.page(block_idx),
            },
            Directory::Regular { offset, stride } => BlockAddress::Range {
                object: ObjectId::ROOT,
                offset: offset + u64::from(block_idx) * u64::from(*stride),
                len: spec.total_decoded_bytes().ok()?.try_into().ok()?,
            },
            Directory::Pages { page_size, pages } => {
                pages[(block_idx / page_size) as usize][(block_idx % page_size) as usize]
            }
        };
        Some(LocatedBlock {
            block_idx,
            band_offset: band,
            spec,
            address,
        })
    }
    pub(super) fn retained_meta_bytes(&self) -> u64 {
        (size_of::<Self>()
            + match &self.directory {
                Directory::Deferred(r) => r.retained_meta_bytes(),
                Directory::Regular { .. } => 0,
                Directory::Pages { pages, .. } => {
                    std::mem::size_of_val(pages.as_slice())
                        + self.count as usize * size_of::<BlockAddress>()
                }
            }) as u64
    }
}
