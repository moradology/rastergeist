//! Selected 2D Kerchunk arrays. The manifest is the only opening read.
//! Backing bytes never enter the resolver; all HTTP stays in the host.
use super::virtual_store::*;
use crate::{
    BlockAddress, Directory, DirectoryReader, EdgeBlocks, FormatError, IndexedRaster, PageId,
    PayloadId, SourceIndex,
    probe::{IndexedProbe, ProbeStep},
};
use rg_core::{FetchMode, ObjectId, ObjectUri, ReadRequest};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    task::{Context, Poll, Waker},
};

const LIMIT: u64 = 4 << 20;
pub struct KerchunkProbe {
    path: String,
    manifest: Option<Vec<u8>>,
}
impl KerchunkProbe {
    pub fn new(path: String) -> Self {
        Self {
            path,
            manifest: None,
        }
    }
}
impl IndexedProbe for KerchunkProbe {
    fn retained_meta_bytes(&self) -> usize {
        self.path.capacity() + self.manifest.as_ref().map_or(0, Vec::capacity)
    }
    fn push(
        &mut self,
        r: ReadRequest,
        _response: crate::probe::ProbeResponse<'_>,
        bytes: Vec<u8>,
    ) -> Result<(), FormatError> {
        if r.object != ObjectId::ROOT || r.mode != FetchMode::Whole || bytes.len() as u64 > LIMIT {
            return Err(FormatError::FailedBlock);
        }
        self.manifest = Some(bytes);
        Ok(())
    }
    fn poll(&mut self) -> Result<ProbeStep, FormatError> {
        let Some(bytes) = self.manifest.take() else {
            return Ok(ProbeStep::Need(vec![ReadRequest {
                object: ObjectId::ROOT,
                mode: FetchMode::Whole,
                offset: 0,
                len: LIMIT,
            }]));
        };
        let store = KerchunkStore::builder(MemoryStore::new())
            .manifest_uri("manifest.json")
            .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
            .parse(&bytes)?;
        // Inline metadata on a memory store is immediately ready. Never spin or
        // block on an asynchronous store (external metadata is outside this flavor).
        let hierarchy = match std::pin::pin!(store.open_hierarchy())
            .poll(&mut Context::from_waker(Waker::noop()))
        {
            Poll::Ready(h) => h?,
            Poll::Pending => return Err(FormatError::Zarr("external metadata unsupported")),
        };
        let meta = hierarchy
            .array(&self.path)
            .ok_or(FormatError::Zarr("missing array selection"))?;
        let layout = VirtualArrayLayout::from_array_meta(&self.path, meta)?;
        if layout.shape().len() != 2 {
            return Err(FormatError::Zarr("select a 2D array"));
        }
        let (width, height, spec) = (layout.width(), layout.height(), layout.block_spec(None));
        let reader = Reader {
            store,
            hierarchy,
            layout,
            manifest_bytes: bytes.len(),
            table: Mutex::default(),
        };
        let index = IndexedRaster::new(
            width,
            height,
            spec,
            EdgeBlocks::Padded,
            None,
            Directory::Deferred(Arc::new(reader)),
        )
        .ok_or(FormatError::FailedBlock)?;
        Ok(ProbeStep::Ready(Box::new(SourceIndex::Indexed(Box::new(
            index,
        )))))
    }
}

#[derive(Debug, Default)]
struct Table {
    objects: Vec<ObjectUri>,
    inline: BTreeMap<u32, Arc<[u8]>>,
}
#[derive(Debug)]
struct Reader {
    store: KerchunkStore<MemoryStore>,
    hierarchy: ZarrHierarchy,
    layout: VirtualArrayLayout,
    manifest_bytes: usize,
    table: Mutex<Table>,
}
impl DirectoryReader for Reader {
    fn page(&self, _: u32) -> PageId {
        PageId(0)
    }
    fn request(&self, _: PageId) -> Result<Option<ReadRequest>, FormatError> {
        Ok(None)
    }
    fn object_uri(&self, id: ObjectId) -> Option<ObjectUri> {
        self.table
            .lock()
            .ok()?
            .objects
            .get(id.0.checked_sub(1)? as usize)
            .cloned()
    }
    fn payload(&self, id: PayloadId) -> Option<Arc<[u8]>> {
        self.table.lock().ok()?.inline.get(&id.0).cloned()
    }
    fn retained_meta_bytes(&self) -> usize {
        self.manifest_bytes
            + self
                .table
                .lock()
                .unwrap()
                .inline
                .values()
                .map(|v| v.len())
                .sum::<usize>()
    }
    fn resolve(
        &self,
        _: PageId,
        blocks: &[u32],
        _: &[u8],
    ) -> Result<Vec<BlockAddress>, FormatError> {
        let across = self.layout.chunk_grid()[1];
        let coords: Vec<_> = blocks
            .iter()
            .map(|&i| [u64::from(i / across), u64::from(i % across)])
            .collect();
        let refs = self
            .layout
            .kerchunk_viewport::<2>(&self.store, &self.hierarchy)?
            .resolve_chunks(&coords)?;
        let mut table = self.table.lock().unwrap();
        blocks
            .iter()
            .zip(refs)
            .map(|(&idx, r)| {
                let (uri, range) = match r {
                    VirtualChunkRef::Fill { value } => {
                        return Ok(value.map_or(BlockAddress::Sparse, |v| BlockAddress::Fill {
                            value: f64::from_bits(v),
                        }));
                    }
                    VirtualChunkRef::Inline(bytes) => {
                        table
                            .inline
                            .entry(idx)
                            .or_insert_with(|| Arc::from(bytes.as_ref()));
                        return Ok(BlockAddress::Inline {
                            payload: PayloadId(idx),
                        });
                    }
                    VirtualChunkRef::Store { key, range } => (ObjectUri::Store(key), range),
                    VirtualChunkRef::External { uri, range } => {
                        let uri = if uri.starts_with("https://") || uri.starts_with("http://") {
                            ObjectUri::Absolute(uri)
                        } else {
                            ObjectUri::FileRelative(uri)
                        };
                        (uri, range)
                    }
                };
                let i = table
                    .objects
                    .iter()
                    .position(|u| u == &uri)
                    .unwrap_or_else(|| {
                        table.objects.push(uri);
                        table.objects.len() - 1
                    });
                let object = ObjectId((i + 1) as u32);
                Ok(if let Some(r) = range {
                    BlockAddress::Range {
                        object,
                        offset: r.start,
                        len: (r.end - r.start)
                            .try_into()
                            .map_err(|_| FormatError::BlockTooLarge)?,
                    }
                } else {
                    BlockAddress::Whole {
                        object,
                        max_bytes: LIMIT as u32,
                    }
                })
            })
            .collect()
    }
}
