//! Selected 2D Kerchunk v1 arrays with inline, external, and consolidated hierarchy metadata.
//! Backing bytes never enter the resolver; all HTTP stays in the host.
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use rg_core::{FetchMode, ObjectId, ObjectUri, ReadRequest};
use zarr_virtual::{KerchunkStore, ZarrHierarchy};

use super::virtual_io::{ObjectTable, ProbeStore, SharedObjectTable, StoreIo};
use super::virtual_policy::{
    MAX_KERCHUNK_MANIFEST_BYTES, VirtualUrlPolicy, virtual_read_limits,
};
use super::virtual_reader::{ProbeFuture, VirtualReader};
use super::virtual_store::VirtualArrayLayout;
use crate::{
    FormatError,
    probe::{IndexedProbe, ProbeResponse, ProbeStep},
};

/// Validate a Zarr array selection path (`""` for root, or clean slash-separated segments).
pub fn validate_selection_path(path: &str) -> Result<(), FormatError> {
    if path.is_empty() {
        return Ok(());
    }
    if path.starts_with('/')
        || path.ends_with('/')
        || path.contains("//")
        || path.contains('\\')
        || path.contains(':')
        || path.contains('?')
        || path.contains('#')
        || path.bytes().any(|b| b <= 0x1f || b == 0x7f)
        || path.split('/').any(|seg| seg == "." || seg == "..")
    {
        return Err(FormatError::Zarr("invalid array selection path"));
    }
    Ok(())
}

enum KerchunkState {
    Init,
    WaitingManifest,
    HaveManifest(Vec<u8>),
    OpeningHierarchy(ProbeFuture<(KerchunkStore<ProbeStore>, ZarrHierarchy)>),
    Done,
}

/// Resumable sans-IO probe for Kerchunk v1 reference JSON manifests.
pub struct KerchunkProbe {
    manifest_url: String,
    path: String,
    policy: Option<Arc<VirtualUrlPolicy>>,
    objects: SharedObjectTable,
    io: Arc<Mutex<StoreIo>>,
    state: KerchunkState,
}

impl KerchunkProbe {
    pub fn new(manifest_url: String, path: String) -> Self {
        let objects = Arc::new(Mutex::new(ObjectTable::new()));
        let io = Arc::new(Mutex::new(StoreIo::new(Arc::clone(&objects))));
        Self {
            manifest_url,
            path,
            policy: None,
            objects,
            io,
            state: KerchunkState::Init,
        }
    }

    fn poll_hierarchy(&mut self) -> Result<ProbeStep, FormatError> {
        let KerchunkState::OpeningHierarchy(fut) = &mut self.state else {
            return Err(FormatError::FailedBlock);
        };
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(res) => {
                self.state = KerchunkState::Done;
                let (store, hierarchy) = res?;
                let meta = hierarchy
                    .array(&self.path)
                    .ok_or(FormatError::Zarr("missing array selection"))?;
                let layout = VirtualArrayLayout::from_array_meta(&self.path, meta.meta())?;
                if layout.shape().len() != 2 {
                    return Err(FormatError::Zarr("select a 2D array"));
                }
                if let Ok(mut guard) = self.io.lock() {
                    guard.reset_transient();
                }
                let policy = self.policy.clone().ok_or(FormatError::FailedBlock)?;
                let index = VirtualReader::into_kerchunk_index(
                    layout,
                    store,
                    hierarchy,
                    Arc::clone(&self.objects),
                    policy,
                )?;
                Ok(ProbeStep::Ready(index))
            }
            Poll::Pending => {
                let mut guard = self.io.lock().map_err(|_| FormatError::FailedBlock)?;
                let reqs = guard.drain_requests()?;
                if reqs.is_empty() && !guard.has_pending() {
                    return Err(FormatError::FailedBlock);
                }
                Ok(ProbeStep::Need(reqs))
            }
        }
    }
}

impl IndexedProbe for KerchunkProbe {
    fn retained_meta_bytes(&self) -> usize {
        let base = self.manifest_url.capacity()
            + self.path.capacity()
            + self.io.lock().map_or(0, |g| g.retained_bytes());
        match &self.state {
            KerchunkState::HaveManifest(b) => base + b.capacity(),
            _ => base,
        }
    }

    fn object_uri(&self, object: ObjectId) -> Option<ObjectUri> {
        self.io.lock().ok()?.object_uri(object)
    }

    fn allows_missing(&self, request: ReadRequest) -> bool {
        if request.object == ObjectId::ROOT {
            return false;
        }
        self.io
            .lock()
            .ok()
            .is_some_and(|g| g.allows_missing(request))
    }

    fn push_missing(&mut self, request: ReadRequest) -> Result<(), FormatError> {
        if request.object == ObjectId::ROOT {
            return Err(FormatError::FailedBlock);
        }
        let mut guard = self.io.lock().map_err(|_| FormatError::FailedBlock)?;
        guard.push_missing(request)
    }

    fn push(
        &mut self,
        r: ReadRequest,
        response: ProbeResponse<'_>,
        bytes: Vec<u8>,
    ) -> Result<(), FormatError> {
        match self.state {
            KerchunkState::WaitingManifest => {
                if r.object != ObjectId::ROOT
                    || r.mode != FetchMode::Whole
                    || bytes.len() > MAX_KERCHUNK_MANIFEST_BYTES
                {
                    return Err(FormatError::FailedBlock);
                }
                self.state = KerchunkState::HaveManifest(bytes);
                Ok(())
            }
            KerchunkState::OpeningHierarchy(_) => {
                let mut guard = self.io.lock().map_err(|_| FormatError::FailedBlock)?;
                guard.push_response(r, response, bytes)
            }
            _ => Err(FormatError::FailedBlock),
        }
    }

    fn poll(&mut self) -> Result<ProbeStep, FormatError> {
        match std::mem::replace(&mut self.state, KerchunkState::Done) {
            KerchunkState::Init => {
                validate_selection_path(&self.path)?;
                let policy = Arc::new(VirtualUrlPolicy::from_source_url(&self.manifest_url)?);
                self.policy = Some(policy);
                self.state = KerchunkState::WaitingManifest;
                Ok(ProbeStep::Need(vec![ReadRequest {
                    object: ObjectId::ROOT,
                    mode: FetchMode::Whole,
                    offset: 0,
                    len: MAX_KERCHUNK_MANIFEST_BYTES as u64,
                }]))
            }
            KerchunkState::WaitingManifest => {
                self.state = KerchunkState::WaitingManifest;
                Ok(ProbeStep::Need(Vec::new()))
            }
            KerchunkState::HaveManifest(bytes) => {
                let policy = self.policy.clone().ok_or(FormatError::FailedBlock)?;
                let probe_store = ProbeStore::new(Arc::clone(&self.io), Arc::clone(&policy));
                let resolver_policy = Arc::clone(&policy);
                let store = KerchunkStore::builder(probe_store)
                    .manifest_uri(policy.source_url())
                    .endpoints(policy.endpoint_policy())
                    .limits(virtual_read_limits())
                    .target_resolver(move |manifest_uri, target| {
                        resolver_policy.resolve_kerchunk_target(manifest_uri, target)
                    })
                    .parse(&bytes)?;
                drop(bytes);
                let fut: ProbeFuture<(KerchunkStore<ProbeStore>, ZarrHierarchy)> =
                    Box::pin(async move {
                        let hierarchy = store.open_hierarchy().await?;
                        Ok((store, hierarchy))
                    });
                self.state = KerchunkState::OpeningHierarchy(fut);
                self.poll_hierarchy()
            }
            KerchunkState::OpeningHierarchy(fut) => {
                self.state = KerchunkState::OpeningHierarchy(fut);
                self.poll_hierarchy()
            }
            KerchunkState::Done => Err(FormatError::FailedBlock),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn kerchunk_external_metadata_opens_in_multi_wave_and_preserves_object_ids() {
        let zarray = json!({
            "zarr_format": 2,
            "shape": [8, 8],
            "chunks": [4, 4],
            "dtype": "<u2",
            "order": "C",
            "filters": null,
            "compressor": null,
            "fill_value": 0
        })
        .to_string();
        let zattrs = r#"{"_ARRAY_DIMENSIONS":["y","x"],"_FillValue":65535}"#;
        let manifest = json!({
            "version": 1,
            "refs": {
                ".zgroup": r#"{"zarr_format":2}"#,
                "temp/.zarray": ["meta.bin", 16, zarray.len()],
                "temp/.zattrs": ["attrs.json"],
                "temp/0.0": ["chunk0.bin", 0, 32]
            }
        })
        .to_string()
        .into_bytes();

        let mut probe = KerchunkProbe::new(
            "https://data.example.com/ds/manifest.json?sig=tok".into(),
            "temp".into(),
        );
        // Wave 1: manifest.json
        let reqs = match probe.poll().unwrap() {
            ProbeStep::Need(r) => r,
            ProbeStep::Ready(_) => panic!("expected manifest request"),
        };
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].object, ObjectId::ROOT);
        probe
            .push(reqs[0], ProbeResponse::default(), manifest)
            .unwrap();

        // Wave 2+: external metadata (.zarray range + .zattrs whole)
        let mut ready = None;
        let mut meta_fetches = Vec::new();
        for _ in 0..8 {
            match probe.poll().unwrap() {
                ProbeStep::Ready(idx) => {
                    ready = Some(idx);
                    break;
                }
                ProbeStep::Need(reqs) => {
                    assert!(!reqs.is_empty());
                    for r in reqs {
                        let uri = probe.object_uri(r.object).unwrap();
                        let ObjectUri::Absolute(u) = uri else {
                            panic!("expected absolute URI, got {uri:?}");
                        };
                        meta_fetches.push((r.object, u.clone(), r.mode, r.offset, r.len));
                        if u.ends_with("/meta.bin?sig=tok") {
                            assert_eq!(r.mode, FetchMode::Range);
                            assert_eq!(r.offset, 16);
                            probe
                                .push(r, ProbeResponse::default(), zarray.as_bytes().to_vec())
                                .unwrap();
                        } else if u.ends_with("/attrs.json?sig=tok") {
                            assert_eq!(r.mode, FetchMode::Whole);
                            probe
                                .push(r, ProbeResponse::default(), zattrs.as_bytes().to_vec())
                                .unwrap();
                        } else {
                            panic!("unexpected metadata URL: {u}");
                        }
                    }
                }
            }
        }
        let idx = ready.expect("probe should reach Ready");
        assert_eq!(meta_fetches.len(), 2);
        // The declared nodata reaches the spec every reader of this source uses.
        assert_eq!(idx.spec(0, 0).unwrap().nodata, Some(65535.0));
        let crate::SourceIndex::Indexed(raster) = idx.as_ref() else {
            panic!("expected IndexedRaster");
        };
        let reader = raster.reader().unwrap();
        let addrs = reader.resolve(crate::PageId(0), &[0], &[]).unwrap();
        let crate::BlockAddress::Range { object, .. } = addrs[0] else {
            panic!("expected ranged chunk");
        };
        // Chunk object ID must NOT collide with metadata object IDs (1 and 2)!
        assert!(object.0 > 2, "chunk object ID collided: {object:?}");
        assert_eq!(
            reader.object_uri(object),
            Some(ObjectUri::Absolute(
                "https://data.example.com/ds/chunk0.bin?sig=tok".into()
            ))
        );
    }
}
