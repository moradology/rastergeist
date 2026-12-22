//! Shared virtual-Zarr `DirectoryReader` and query-owned resumable resolution jobs
//! for both Kerchunk v1 and Icechunk v1/v2.
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use rg_core::{ObjectId, ObjectUri, ReadRequest};
use zarr_virtual::{ChunkValidator, IcechunkStore, KerchunkStore, ZarrHierarchy};

use super::virtual_io::{ProbeStore, SharedObjectTable, StoreIo};
use super::virtual_policy::{MAX_PARSED_METADATA_BYTES, MAX_WHOLE_CHUNK_BYTES, VirtualUrlPolicy};
use super::virtual_store::{VirtualArrayLayout, VirtualChunkRef};
use crate::{
    BlockAddress, Directory, DirectoryReadJob, DirectoryReader, DirectoryStep, EdgeBlocks,
    FormatError, IndexedRaster, PageId, PayloadId, SourceIndex, VirtualValidator,
    probe::ProbeResponse,
};

#[cfg(not(target_arch = "wasm32"))]
pub type ProbeFuture<T> = Pin<Box<dyn Future<Output = Result<T, FormatError>> + Send + 'static>>;
#[cfg(target_arch = "wasm32")]
pub type ProbeFuture<T> = Pin<Box<dyn Future<Output = Result<T, FormatError>> + 'static>>;

#[derive(Debug)]
enum VirtualResolver {
    Kerchunk {
        store: KerchunkStore<ProbeStore>,
        hierarchy: ZarrHierarchy,
    },
    Icechunk {
        store: Arc<IcechunkStore<ProbeStore>>,
        io: Arc<Mutex<StoreIo>>,
    },
}

#[derive(Debug, Default)]
struct ReaderState {
    inline: BTreeMap<u32, Arc<[u8]>>,
    inline_bytes: usize,
    validators: BTreeMap<u32, VirtualValidator>,
    validator_bytes: usize,
}

impl ReaderState {
    fn retained_bytes(&self) -> usize {
        self.inline_bytes
            + self.validator_bytes
            + self.inline.len() * (size_of::<u32>() + size_of::<Arc<[u8]>>() + 32)
            + self.validators.len() * (size_of::<u32>() + size_of::<VirtualValidator>() + 32)
    }
}

fn convert_chunk_refs(
    blocks: &[u32],
    refs: Vec<VirtualChunkRef>,
    objects: &SharedObjectTable,
    policy: &VirtualUrlPolicy,
    state: &Mutex<ReaderState>,
) -> Result<Vec<BlockAddress>, FormatError> {
    if blocks.len() != refs.len() {
        return Err(FormatError::FailedBlock);
    }
    let mut objects = objects.lock().map_err(|_| FormatError::FailedBlock)?;
    let mut state = state.lock().map_err(|_| FormatError::FailedBlock)?;
    let mut out = Vec::with_capacity(blocks.len());
    for (&idx, r) in blocks.iter().zip(refs) {
        let (uri, range, validator) = match r {
            VirtualChunkRef::Fill { value } => {
                out.push(value.map_or(BlockAddress::Sparse, |v| BlockAddress::Fill {
                    value: f64::from_bits(v),
                }));
                continue;
            }
            VirtualChunkRef::Inline(bytes) => {
                if !state.inline.contains_key(&idx) {
                    let new_total = state.inline_bytes.saturating_add(bytes.len());
                    if new_total > MAX_PARSED_METADATA_BYTES {
                        return Err(FormatError::Zarr("inline payload memory budget exceeded"));
                    }
                    state.inline_bytes = new_total;
                    state.inline.insert(idx, Arc::from(bytes.as_ref()));
                }
                out.push(BlockAddress::Inline {
                    payload: PayloadId(idx),
                });
                continue;
            }
            VirtualChunkRef::Store { key, range } => {
                policy.validate_store_key(&key)?;
                (ObjectUri::Store(key), range, None)
            }
            VirtualChunkRef::External { uri, range } => {
                let approved = policy.authorize_external_uri(&uri)?;
                (ObjectUri::Absolute(approved), range, None)
            }
            VirtualChunkRef::ValidatedExternal {
                uri,
                range,
                validator,
            } => {
                let approved = policy.authorize_external_uri(&uri)?;
                let mapped = match validator {
                    ChunkValidator::Etag(tag) => VirtualValidator::Etag(tag),
                    ChunkValidator::LastModified(secs) => VirtualValidator::LastModified(secs),
                    _ => return Err(FormatError::Zarr("unsupported chunk validator")),
                };
                (ObjectUri::Absolute(approved), range, Some(mapped))
            }
        };
        let object = objects.intern(uri)?;
        if let Some(v) = validator
            && !state.validators.contains_key(&idx)
        {
            let v_bytes = match &v {
                VirtualValidator::Etag(s) => s.len() + 16,
                VirtualValidator::LastModified(_) => 8,
            };
            state.validator_bytes = state.validator_bytes.saturating_add(v_bytes);
            state.validators.insert(idx, v);
        }
        let addr = if let Some(r) = range {
            if r.end <= r.start {
                return Err(FormatError::FailedBlock);
            }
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
                max_bytes: MAX_WHOLE_CHUNK_BYTES as u32,
            }
        };
        out.push(addr);
    }
    Ok(out)
}

/// Shared deferred directory reader for Kerchunk v1 and Icechunk v1/v2.
#[derive(Debug)]
pub struct VirtualReader {
    layout: VirtualArrayLayout,
    resolver: VirtualResolver,
    objects: SharedObjectTable,
    policy: Arc<VirtualUrlPolicy>,
    state: Arc<Mutex<ReaderState>>,
}

impl VirtualReader {
    pub fn into_kerchunk_index(
        layout: VirtualArrayLayout,
        store: KerchunkStore<ProbeStore>,
        hierarchy: ZarrHierarchy,
        objects: SharedObjectTable,
        policy: Arc<VirtualUrlPolicy>,
    ) -> Result<Box<SourceIndex>, FormatError> {
        let reader = Arc::new(Self {
            layout,
            resolver: VirtualResolver::Kerchunk { store, hierarchy },
            objects,
            policy,
            state: Arc::new(Mutex::default()),
        });
        Self::build_index(reader)
    }

    pub fn into_icechunk_index(
        layout: VirtualArrayLayout,
        store: IcechunkStore<ProbeStore>,
        io: Arc<Mutex<StoreIo>>,
        objects: SharedObjectTable,
        policy: Arc<VirtualUrlPolicy>,
    ) -> Result<Box<SourceIndex>, FormatError> {
        let reader = Arc::new(Self {
            layout,
            resolver: VirtualResolver::Icechunk {
                store: Arc::new(store),
                io,
            },
            objects,
            policy,
            state: Arc::new(Mutex::default()),
        });
        Self::build_index(reader)
    }

    fn build_index(reader: Arc<Self>) -> Result<Box<SourceIndex>, FormatError> {
        let width = reader.layout.width();
        let height = reader.layout.height();
        let spec = reader.layout.block_spec(reader.layout.nodata());
        let index = IndexedRaster::new(
            width,
            height,
            spec,
            EdgeBlocks::Padded,
            None,
            Directory::Deferred(reader),
        )
        .ok_or(FormatError::FailedBlock)?;
        Ok(Box::new(SourceIndex::Indexed(Box::new(index))))
    }

    fn coords_for_blocks(&self, blocks: &[u32]) -> Vec<[u64; 2]> {
        let across = self.layout.chunk_grid()[1];
        blocks
            .iter()
            .map(|&i| [u64::from(i / across), u64::from(i % across)])
            .collect()
    }
}

struct IcechunkReadJob {
    objects: SharedObjectTable,
    policy: Arc<VirtualUrlPolicy>,
    state: Arc<Mutex<ReaderState>>,
    blocks: Vec<u32>,
    io: Arc<Mutex<StoreIo>>,
    future: Option<ProbeFuture<Vec<VirtualChunkRef>>>,
}

impl Drop for IcechunkReadJob {
    fn drop(&mut self) {
        self.future = None;
        if let Ok(mut guard) = self.io.lock() {
            guard.reset_transient();
        }
    }
}

impl DirectoryReadJob for IcechunkReadJob {
    fn poll(&mut self) -> Result<DirectoryStep, FormatError> {
        let Some(fut) = self.future.as_mut() else {
            return Err(FormatError::FailedBlock);
        };
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(res) => {
                self.future = None;
                let refs = res?;
                let addrs = convert_chunk_refs(
                    &self.blocks,
                    refs,
                    &self.objects,
                    &self.policy,
                    &self.state,
                )?;
                Ok(DirectoryStep::Ready(addrs))
            }
            Poll::Pending => {
                let mut guard = self.io.lock().map_err(|_| FormatError::FailedBlock)?;
                let reqs = guard.drain_requests()?;
                if reqs.is_empty() && !guard.has_pending() {
                    return Err(FormatError::FailedBlock);
                }
                Ok(DirectoryStep::Need(reqs))
            }
        }
    }

    fn push(
        &mut self,
        request: ReadRequest,
        response: ProbeResponse<'_>,
        bytes: Vec<u8>,
    ) -> Result<(), FormatError> {
        let mut guard = self.io.lock().map_err(|_| FormatError::FailedBlock)?;
        guard.push_response(request, response, bytes)
    }

    fn allows_missing(&self, request: ReadRequest) -> bool {
        self.io
            .lock()
            .ok()
            .is_some_and(|g| g.allows_missing(request))
    }

    fn push_missing(&mut self, request: ReadRequest) -> Result<(), FormatError> {
        let mut guard = self.io.lock().map_err(|_| FormatError::FailedBlock)?;
        guard.push_missing(request)
    }

    fn retained_meta_bytes(&self) -> usize {
        self.blocks.capacity() * size_of::<u32>()
            + self.io.lock().map_or(0, |g| g.transient_bytes())
    }
}

impl DirectoryReader for VirtualReader {
    fn page(&self, _block: u32) -> PageId {
        PageId(0)
    }

    fn request(&self, _page: PageId) -> Result<Option<ReadRequest>, FormatError> {
        Ok(None)
    }

    fn resolve(
        &self,
        _page: PageId,
        blocks: &[u32],
        _bytes: &[u8],
    ) -> Result<Vec<BlockAddress>, FormatError> {
        match &self.resolver {
            VirtualResolver::Kerchunk { store, hierarchy } => {
                let coords = self.coords_for_blocks(blocks);
                let refs = self
                    .layout
                    .kerchunk_viewport::<2>(store, hierarchy)?
                    .resolve_chunks(&coords)?;
                convert_chunk_refs(blocks, refs, &self.objects, &self.policy, &self.state)
            }
            VirtualResolver::Icechunk { .. } => {
                Err(FormatError::Zarr("icechunk requires resumable directory job"))
            }
        }
    }

    fn start_job(
        &self,
        _page: PageId,
        blocks: Vec<u32>,
    ) -> Result<Option<Box<dyn DirectoryReadJob>>, FormatError> {
        let VirtualResolver::Icechunk { store, io } = &self.resolver else {
            return Ok(None);
        };
        if let Ok(mut guard) = io.lock() {
            guard.reset_transient();
        }
        let coords = self.coords_for_blocks(&blocks);
        let store_clone = Arc::clone(store);
        let layout_clone = self.layout.clone();
        let future: ProbeFuture<Vec<VirtualChunkRef>> = Box::pin(async move {
            layout_clone
                .resolve_icechunk_chunks::<2>(&store_clone, &coords)
                .await
        });
        Ok(Some(Box::new(IcechunkReadJob {
            objects: Arc::clone(&self.objects),
            policy: Arc::clone(&self.policy),
            state: Arc::clone(&self.state),
            blocks,
            io: Arc::clone(io),
            future: Some(future),
        })))
    }

    fn block_validator(&self, block: u32) -> Option<VirtualValidator> {
        self.state.lock().ok()?.validators.get(&block).cloned()
    }

    fn object_uri(&self, id: ObjectId) -> Option<ObjectUri> {
        self.objects.lock().ok()?.get(id)
    }

    fn payload(&self, id: PayloadId) -> Option<Arc<[u8]>> {
        self.state.lock().ok()?.inline.get(&id.0).cloned()
    }

    fn retained_meta_bytes(&self) -> usize {
        let resolver_bytes = match &self.resolver {
            VirtualResolver::Kerchunk { store, hierarchy } => {
                store.retained_metadata_bytes().saturating_add(hierarchy.retained_bytes())
            }
            VirtualResolver::Icechunk { store, .. } => store.retained_metadata_bytes(),
        };
        let obj_bytes = self.objects.lock().map_or(0, |o| o.retained_bytes());
        let state_bytes = self.state.lock().map_or(0, |s| s.retained_bytes());
        resolver_bytes
            .saturating_add(obj_bytes)
            .saturating_add(state_bytes)
    }
}
