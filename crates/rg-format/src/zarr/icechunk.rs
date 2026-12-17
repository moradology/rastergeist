//! Selected 2D Icechunk v1 and v2 arrays with lazy, extent-pruned manifest resolution.
//! Opening a repository never downloads manifests or chunk payloads.
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use rg_core::{ObjectId, ObjectUri, ReadRequest};
use zarr_virtual::{IcechunkRef, IcechunkStore};

use super::kerchunk::validate_selection_path;
use super::virtual_io::{ObjectTable, ProbeStore, SharedObjectTable, StoreIo};
use super::virtual_policy::{VirtualUrlPolicy, virtual_read_limits};
use super::virtual_reader::{ProbeFuture, VirtualReader};
use super::virtual_store::VirtualArrayLayout;
use crate::{
    FormatError,
    probe::{IndexedProbe, ProbeResponse, ProbeStep},
};

/// Which pinned version of an Icechunk repository to open.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IcechunkSelector {
    Branch(String),
    Tag(String),
    Snapshot(String),
}

impl Default for IcechunkSelector {
    fn default() -> Self {
        Self::Branch("main".to_owned())
    }
}

impl IcechunkSelector {
    pub fn to_icechunk_ref(&self) -> Result<IcechunkRef, FormatError> {
        let r = match self {
            Self::Branch(name) => IcechunkRef::branch(name.as_str())?,
            Self::Tag(name) => IcechunkRef::tag(name.as_str())?,
            Self::Snapshot(id) => IcechunkRef::snapshot(id.as_str())?,
        };
        Ok(r)
    }

    pub fn kind_code(&self) -> u32 {
        match self {
            Self::Branch(_) => 0,
            Self::Tag(_) => 1,
            Self::Snapshot(_) => 2,
        }
    }

    pub fn value(&self) -> &str {
        match self {
            Self::Branch(s) | Self::Tag(s) | Self::Snapshot(s) => s.as_str(),
        }
    }
}

enum IcechunkState {
    Init,
    Opening(ProbeFuture<IcechunkStore<ProbeStore>>),
    Done,
}

/// Resumable sans-IO probe for Icechunk v1 and v2 repositories.
pub struct IcechunkProbe {
    repo_url: String,
    path: String,
    selector: IcechunkSelector,
    policy: Option<Arc<VirtualUrlPolicy>>,
    objects: SharedObjectTable,
    io: Arc<Mutex<StoreIo>>,
    state: IcechunkState,
}

impl IcechunkProbe {
    pub fn new(repo_url: String, path: String, selector: IcechunkSelector) -> Self {
        let objects = Arc::new(Mutex::new(ObjectTable::new()));
        let io = Arc::new(Mutex::new(StoreIo::new(Arc::clone(&objects))));
        Self {
            repo_url,
            path,
            selector,
            policy: None,
            objects,
            io,
            state: IcechunkState::Init,
        }
    }

    fn poll_opening(&mut self) -> Result<ProbeStep, FormatError> {
        let IcechunkState::Opening(fut) = &mut self.state else {
            return Err(FormatError::FailedBlock);
        };
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(res) => {
                self.state = IcechunkState::Done;
                let store = res?;
                let meta = store
                    .hierarchy()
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
                let index = VirtualReader::into_icechunk_index(
                    layout,
                    store,
                    Arc::clone(&self.io),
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

impl IndexedProbe for IcechunkProbe {
    fn retained_meta_bytes(&self) -> usize {
        self.repo_url.capacity()
            + self.path.capacity()
            + self.selector.value().len()
            + self.io.lock().map_or(0, |g| g.retained_bytes())
    }

    fn object_uri(&self, object: ObjectId) -> Option<ObjectUri> {
        self.io.lock().ok()?.object_uri(object)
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

    fn push(
        &mut self,
        request: ReadRequest,
        response: ProbeResponse<'_>,
        bytes: Vec<u8>,
    ) -> Result<(), FormatError> {
        if !matches!(self.state, IcechunkState::Opening(_)) {
            return Err(FormatError::FailedBlock);
        }
        let mut guard = self.io.lock().map_err(|_| FormatError::FailedBlock)?;
        guard.push_response(request, response, bytes)
    }

    fn poll(&mut self) -> Result<ProbeStep, FormatError> {
        match std::mem::replace(&mut self.state, IcechunkState::Done) {
            IcechunkState::Init => {
                validate_selection_path(&self.path)?;
                let version = self.selector.to_icechunk_ref()?;
                let policy = Arc::new(VirtualUrlPolicy::from_source_url(&self.repo_url)?);
                self.policy = Some(Arc::clone(&policy));
                let probe_store = ProbeStore::new(Arc::clone(&self.io), Arc::clone(&policy));
                let endpoints = policy.endpoint_policy();
                let fut: ProbeFuture<IcechunkStore<ProbeStore>> = Box::pin(async move {
                    let store = IcechunkStore::builder(probe_store)
                        .version(version)
                        .limits(virtual_read_limits())
                        .endpoints(endpoints)
                        .open()
                        .await?;
                    Ok(store)
                });
                self.state = IcechunkState::Opening(fut);
                self.poll_opening()
            }
            IcechunkState::Opening(fut) => {
                self.state = IcechunkState::Opening(fut);
                self.poll_opening()
            }
            IcechunkState::Done => Err(FormatError::FailedBlock),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BlockAddress, DirectoryStep, PageId, SourceIndex, VirtualValidator};
    use std::collections::BTreeMap;
    use zarr_virtual::fixture::{
        IcechunkArraySpec, IcechunkManifestExtras, IcechunkRepoV2Spec, IcechunkTestChecksum,
        IcechunkTestChunk, build_icechunk_manifest_versioned, build_icechunk_repo_v2_with,
        build_icechunk_snapshot_versioned, encode_crockford,
    };

    fn zarr_v3_u16_json() -> Vec<u8> {
        serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [8, 8],
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 201,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"]
        })
        .to_string()
        .into_bytes()
    }

    fn drive_probe(
        probe: &mut IcechunkProbe,
        objects: &BTreeMap<String, Vec<u8>>,
    ) -> Result<(Box<SourceIndex>, Vec<String>), FormatError> {
        let mut requested = Vec::new();
        for _ in 0..32 {
            match probe.poll()? {
                ProbeStep::Ready(idx) => return Ok((idx, requested)),
                ProbeStep::Need(reqs) => {
                    assert!(!reqs.is_empty());
                    for r in reqs {
                        let ObjectUri::Store(key) = probe.object_uri(r.object).unwrap() else {
                            panic!("expected store key");
                        };
                        requested.push(key.clone());
                        if let Some(bytes) = objects.get(&key) {
                            probe.push(r, ProbeResponse::default(), bytes.clone())?;
                        } else if probe.allows_missing(r) {
                            probe.push_missing(r)?;
                        } else {
                            return Err(FormatError::FailedBlock);
                        }
                    }
                }
            }
        }
        panic!("probe did not finish within 32 waves");
    }

    fn drive_job(
        reader: &dyn crate::DirectoryReader,
        blocks: Vec<u32>,
        objects: &BTreeMap<String, Vec<u8>>,
    ) -> Result<(Vec<BlockAddress>, Vec<String>), FormatError> {
        let mut job = reader.start_job(PageId(0), blocks)?.expect("icechunk job");
        let mut requested = Vec::new();
        for _ in 0..32 {
            match job.poll()? {
                DirectoryStep::Ready(addrs) => return Ok((addrs, requested)),
                DirectoryStep::Need(reqs) => {
                    assert!(!reqs.is_empty());
                    for r in reqs {
                        let ObjectUri::Store(key) = reader.object_uri(r.object).unwrap() else {
                            panic!("expected store key");
                        };
                        requested.push(key.clone());
                        if let Some(bytes) = objects.get(&key) {
                            job.push(r, ProbeResponse::default(), bytes.clone())?;
                        } else if job.allows_missing(r) {
                            job.push_missing(r)?;
                        } else {
                            return Err(FormatError::FailedBlock);
                        }
                    }
                }
            }
        }
        panic!("job did not finish within 32 waves");
    }

    #[test]
    fn icechunk_v2_opens_lazily_and_resolves_only_visible_manifest_with_validators() {
        let snap_id = [1u8; 12];
        let man_top_id = [2u8; 12];
        let man_bot_id = [3u8; 12];
        let node_id = [4u8; 8];
        let chunk_id = [5u8; 12];
        let snap_str = encode_crockford(&snap_id);
        let man_top_str = encode_crockford(&man_top_id);
        let man_bot_str = encode_crockford(&man_bot_id);

        let repo = build_icechunk_repo_v2_with(&IcechunkRepoV2Spec {
            snaps: &[snap_id],
            branches: &[("main", 0)],
            tags: &[("v1.0", 0)],
            virtual_chunk_containers: Some(&["https://data.example.com/ext/"]),
        });
        let snap = build_icechunk_snapshot_versioned(
            2,
            snap_id,
            br#"{"zarr_format":3,"node_type":"group"}"#,
            &[IcechunkArraySpec {
                node_id,
                path: "/temp".into(),
                zarr_json: zarr_v3_u16_json(),
                shape: vec![(8, 2), (8, 2)],
                dim_names: vec!["y".into(), "x".into()],
                manifests: vec![
                    (man_top_id, vec![(0, 1), (0, 2)]),
                    (man_bot_id, vec![(1, 2), (0, 2)]),
                ],
            }],
        );
        let man_top = build_icechunk_manifest_versioned(
            2,
            man_top_id,
            &[(
                node_id,
                &[
                    IcechunkTestChunk::Native(vec![0, 0], chunk_id, 0, 32),
                    IcechunkTestChunk::VirtualChecked(
                        vec![0, 1],
                        "https://data.example.com/ext/tile.bin".into(),
                        64,
                        32,
                        IcechunkTestChecksum::Etag("\"etag-v1\"".into()),
                    ),
                ],
            )],
            &IcechunkManifestExtras::default(),
        );
        let man_bot = build_icechunk_manifest_versioned(
            2,
            man_bot_id,
            &[(
                node_id,
                &[
                    IcechunkTestChunk::VirtualChecked(
                        vec![1, 0],
                        "https://data.example.com/ext/tile2.bin".into(),
                        0,
                        32,
                        IcechunkTestChecksum::LastModified(1_700_000_000),
                    ),
                    IcechunkTestChunk::Inline(vec![1, 1], vec![7; 32]),
                ],
            )],
            &IcechunkManifestExtras::default(),
        );

        let mut objects = BTreeMap::new();
        objects.insert("repo".into(), repo);
        objects.insert(format!("snapshots/{snap_str}"), snap);
        objects.insert(format!("manifests/{man_top_str}"), man_top);
        objects.insert(format!("manifests/{man_bot_str}"), man_bot);

        let mut probe = IcechunkProbe::new(
            "https://data.example.com/ocean.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Branch("main".into()),
        );
        let (idx, open_reqs) = drive_probe(&mut probe, &objects).unwrap();
        // Opening MUST only fetch `repo` and `snapshots/<id>`, NEVER manifests or legacy refs!
        assert_eq!(open_reqs, vec!["repo", &format!("snapshots/{snap_str}")]);

        let SourceIndex::Indexed(raster) = idx.as_ref() else {
            panic!("expected IndexedRaster");
        };
        let reader = raster.reader().unwrap();
        let before_bytes = reader.retained_meta_bytes();

        // Resolving only top row (blocks 0, 1) MUST only fetch `man_top`, NOT `man_bot`!
        let (addrs, job_reqs) = drive_job(reader, vec![0, 1], &objects).unwrap();
        assert_eq!(job_reqs, vec![format!("manifests/{man_top_str}")]);
        assert!(matches!(addrs[0], BlockAddress::Range { offset: 0, len: 32, .. }));
        assert!(matches!(addrs[1], BlockAddress::Range { offset: 64, len: 32, .. }));
        assert_eq!(
            reader.block_validator(1),
            Some(VirtualValidator::Etag(Arc::from("\"etag-v1\"")))
        );
        // Live retained metadata accounting reflects newly cached manifest + objects.
        assert!(reader.retained_meta_bytes() > before_bytes);

        // Resolving bottom row (blocks 2, 3) loads `man_bot` with LastModified validator + Inline.
        let (addrs2, job_reqs2) = drive_job(reader, vec![2, 3], &objects).unwrap();
        assert_eq!(job_reqs2, vec![format!("manifests/{man_bot_str}")]);
        assert_eq!(
            reader.block_validator(2),
            Some(VirtualValidator::LastModified(1_700_000_000))
        );
        assert!(matches!(addrs2[1], BlockAddress::Inline { .. }));
    }

    #[test]
    fn icechunk_v1_falls_back_on_missing_repo_and_respects_tag_and_snapshot() {
        let snap_id = [11u8; 12];
        let man_id = [12u8; 12];
        let node_id = [13u8; 8];
        let snap_str = encode_crockford(&snap_id);
        let man_str = encode_crockford(&man_id);

        let snap = build_icechunk_snapshot_versioned(
            1,
            snap_id,
            br#"{"zarr_format":3,"node_type":"group"}"#,
            &[IcechunkArraySpec {
                node_id,
                path: "/temp".into(),
                zarr_json: zarr_v3_u16_json(),
                shape: vec![(8, 2), (8, 2)],
                dim_names: vec!["y".into(), "x".into()],
                manifests: vec![(man_id, vec![(0, 2), (0, 2)])],
            }],
        );
        let man = build_icechunk_manifest_versioned(
            1,
            man_id,
            &[(node_id, &[IcechunkTestChunk::Inline(vec![0, 0], vec![1; 32])])],
            &IcechunkManifestExtras::default(),
        );
        let mut objects = BTreeMap::new();
        // No `repo` object -> 404 -> v1 fallback!
        objects.insert(
            "refs/branch.main/ref.json".into(),
            format!(r#"{{"snapshot":"{snap_str}"}}"#).into_bytes(),
        );
        objects.insert(
            "refs/tag.rel/ref.json".into(),
            format!(r#"{{"snapshot":"{snap_str}"}}"#).into_bytes(),
        );
        objects.insert(format!("snapshots/{snap_str}"), snap);
        objects.insert(format!("manifests/{man_str}"), man);

        // 1. Branch open
        let mut probe_branch = IcechunkProbe::new(
            "https://data.example.com/v1.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Branch("main".into()),
        );
        let (_idx, reqs) = drive_probe(&mut probe_branch, &objects).unwrap();
        assert!(reqs.contains(&"repo".to_owned()));
        assert!(reqs.contains(&"refs/branch.main/ref.json".to_owned()));
        assert!(!reqs.iter().any(|k| k.starts_with("manifests/")));

        // 2. Explicit snapshot open does NOT request branch or tag refs!
        let mut probe_snap = IcechunkProbe::new(
            "https://data.example.com/v1.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Snapshot(snap_str.clone()),
        );
        let (_idx2, reqs2) = drive_probe(&mut probe_snap, &objects).unwrap();
        assert!(!reqs2.iter().any(|k| k.starts_with("refs/")));

        // 3. Deleted tag fails without fetching snapshot
        objects.insert("refs/tag.rel/ref.json.deleted".into(), Vec::new());
        let mut probe_tag = IcechunkProbe::new(
            "https://data.example.com/v1.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Tag("rel".into()),
        );
        assert!(drive_probe(&mut probe_tag, &objects).is_err());

        // 4. Malformed `repo` returning 200 fails WITHOUT v1 fallback!
        objects.insert("repo".into(), b"not-a-valid-icechunk-repo".to_vec());
        let mut probe_bad = IcechunkProbe::new(
            "https://data.example.com/v1.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Branch("main".into()),
        );
        assert!(drive_probe(&mut probe_bad, &objects).is_err());
    }

    #[test]
    fn cold_icechunk_multi_chunk_read_with_repeated_and_concurrent_manifest_ids_wakes_cleanly() {
        let snap_id = [51u8; 12];
        let man_shared_id = [52u8; 12];
        let man_other_id = [53u8; 12];
        let node_id = [54u8; 8];
        let chunk_a = [55u8; 12];
        let chunk_b = [56u8; 12];
        let snap_str = encode_crockford(&snap_id);
        let man_shared_str = encode_crockford(&man_shared_id);
        let man_other_str = encode_crockford(&man_other_id);

        let repo = build_icechunk_repo_v2_with(&IcechunkRepoV2Spec {
            snaps: &[snap_id],
            branches: &[("main", 0)],
            tags: &[],
            virtual_chunk_containers: None,
        });
        // Two manifest_refs referencing the SAME manifest ID (different extents) plus a second
        // manifest ID, all hit concurrently on a completely cold cache in one resolve_coords_batch!
        let snap = build_icechunk_snapshot_versioned(
            2,
            snap_id,
            br#"{"zarr_format":3,"node_type":"group"}"#,
            &[IcechunkArraySpec {
                node_id,
                path: "/temp".into(),
                zarr_json: zarr_v3_u16_json(),
                shape: vec![(8, 2), (8, 2)],
                dim_names: vec!["y".into(), "x".into()],
                manifests: vec![
                    (man_shared_id, vec![(0, 1), (0, 1)]),
                    (man_shared_id, vec![(0, 1), (1, 2)]),
                    (man_other_id, vec![(1, 2), (0, 2)]),
                ],
            }],
        );
        let man_shared = build_icechunk_manifest_versioned(
            2,
            man_shared_id,
            &[(
                node_id,
                &[
                    IcechunkTestChunk::Native(vec![0, 0], chunk_a, 0, 32),
                    IcechunkTestChunk::Native(vec![0, 1], chunk_a, 32, 32),
                ],
            )],
            &IcechunkManifestExtras::default(),
        );
        let man_other = build_icechunk_manifest_versioned(
            2,
            man_other_id,
            &[(
                node_id,
                &[
                    IcechunkTestChunk::Native(vec![1, 0], chunk_b, 0, 32),
                    IcechunkTestChunk::Inline(vec![1, 1], vec![9; 32]),
                ],
            )],
            &IcechunkManifestExtras::default(),
        );

        let mut objects = BTreeMap::new();
        objects.insert("repo".into(), repo);
        objects.insert(format!("snapshots/{snap_str}"), snap);
        objects.insert(format!("manifests/{man_shared_str}"), man_shared);
        objects.insert(format!("manifests/{man_other_str}"), man_other);

        let mut probe = IcechunkProbe::new(
            "https://data.example.com/multi.icechunk/".into(),
            "temp".into(),
            IcechunkSelector::Branch("main".into()),
        );
        let (idx, _) = drive_probe(&mut probe, &objects).unwrap();
        let SourceIndex::Indexed(raster) = idx.as_ref() else {
            panic!("expected IndexedRaster");
        };
        let reader = raster.reader().unwrap();

        // Request ALL 4 blocks in one cold-cache job (hitting repeated `man_shared_id` + `man_other_id`
        // concurrently inside `buffer_unordered`).
        let (addrs, job_reqs) = drive_job(reader, vec![0, 1, 2, 3], &objects).unwrap();
        assert_eq!(addrs.len(), 4);
        assert!(matches!(addrs[0], BlockAddress::Range { offset: 0, len: 32, .. }));
        assert!(matches!(addrs[1], BlockAddress::Range { offset: 32, len: 32, .. }));
        assert!(matches!(addrs[2], BlockAddress::Range { offset: 0, len: 32, .. }));
        assert!(matches!(addrs[3], BlockAddress::Inline { .. }));
        // Repeated manifest ID must only be fetched ONCE!
        assert_eq!(
            job_reqs
                .iter()
                .filter(|k| *k == &format!("manifests/{man_shared_str}"))
                .count(),
            1
        );
    }
}
