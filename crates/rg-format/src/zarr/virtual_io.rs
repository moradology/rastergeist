//! Shared sans-IO `zarr_virtual::Store` bridge and stable `ObjectTable` for virtual Zarr stores.
use std::collections::{BTreeMap, BTreeSet};
use std::future::poll_fn;
use std::sync::{Arc, Mutex};
use std::task::{Poll, Waker};

use rg_core::{FetchMode, ObjectId, ObjectUri, ReadRequest};
use zarr_virtual::{
    AuthorizedUri, Bytes, Error as ZvError, ErrorKind as ZvErrorKind, GetOptions, GetRange,
    GetResult, Origin, Store,
};

use super::virtual_policy::{
    MAX_HIERARCHY_METADATA_BYTES, MAX_ICECHUNK_RAW_OBJECT_BYTES, MAX_METADATA_ROUNDS,
    VirtualUrlPolicy,
};
use crate::{FormatError, probe::ProbeResponse};

fn uri_key(uri: &ObjectUri) -> (u8, &str) {
    match uri {
        ObjectUri::Store(s) => (0, s.as_str()),
        ObjectUri::FileRelative(s) => (1, s.as_str()),
        ObjectUri::Absolute(s) => (2, s.as_str()),
    }
}

fn uri_key_owned(uri: &ObjectUri) -> (u8, String) {
    match uri {
        ObjectUri::Store(s) => (0, s.clone()),
        ObjectUri::FileRelative(s) => (1, s.clone()),
        ObjectUri::Absolute(s) => (2, s.clone()),
    }
}

fn mode_ord(mode: FetchMode) -> u8 {
    match mode {
        FetchMode::Range => 0,
        FetchMode::Head => 1,
        FetchMode::Whole => 2,
    }
}

/// Stable per-source object interner shared across probe discovery and ready directory reads.
///
/// Object 0 (`ObjectId::ROOT`) is reserved for the logical source root. All child objects
/// (Icechunk `repo`, refs, snapshots, manifests, native chunks, and external targets) receive
/// monotonic nonzero IDs that are never recycled within a source.
#[derive(Debug, Default)]
pub struct ObjectTable {
    uris: Vec<ObjectUri>,
    by_uri: BTreeMap<(u8, String), ObjectId>,
    uri_bytes: usize,
}

impl ObjectTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, uri: ObjectUri) -> Result<ObjectId, FormatError> {
        let (tag, s) = uri_key(&uri);
        if let Some(&id) = self.by_uri.get(&(tag, s.to_owned())) {
            return Ok(id);
        }
        let next = u32::try_from(self.uris.len() + 1).map_err(|_| FormatError::FailedBlock)?;
        let id = ObjectId(next);
        let key = uri_key_owned(&uri);
        self.uri_bytes = self
            .uri_bytes
            .saturating_add(key.1.len() * 2 + size_of::<ObjectUri>() + 64);
        self.by_uri.insert(key, id);
        self.uris.push(uri);
        Ok(id)
    }

    pub fn get(&self, id: ObjectId) -> Option<ObjectUri> {
        self.uris.get(id.0.checked_sub(1)? as usize).cloned()
    }

    pub fn retained_bytes(&self) -> usize {
        self.uri_bytes + self.uris.capacity() * size_of::<ObjectUri>()
    }
}

pub type SharedObjectTable = Arc<Mutex<ObjectTable>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RequestKey {
    object: u32,
    mode: u8,
    offset: u64,
    len: u64,
}

impl RequestKey {
    fn from_request(r: ReadRequest) -> Self {
        Self {
            object: r.object.0,
            mode: mode_ord(r.mode),
            offset: r.offset,
            len: r.len,
        }
    }
}

#[derive(Debug, Clone)]
struct PendingRead {
    request: ReadRequest,
    optional: bool,
    exact_len: bool,
    wakers: Vec<Waker>,
}

#[derive(Debug, Clone)]
enum ReadOutcome {
    Found(GetResult),
    Missing,
}

/// Optional Icechunk metadata keys whose 404 absence drives v2->v1 fallback or ref lookup.
fn is_optional_store_key(key: &str) -> bool {
    key == "repo" || key == "config.yaml" || key.starts_with("refs/")
}

/// Shared request broker between `zarr_virtual::Store` futures and `rg-exec`'s poll/push loop.
#[derive(Debug)]
pub struct StoreIo {
    objects: SharedObjectTable,
    pending: BTreeMap<RequestKey, PendingRead>,
    queued: Vec<ReadRequest>,
    completed: BTreeMap<RequestKey, ReadOutcome>,
    missing_cache: BTreeSet<RequestKey>,
    cumulative_bytes: usize,
    max_cumulative_bytes: usize,
    rounds: usize,
    max_rounds: usize,
    retained_response_bytes: usize,
}

impl StoreIo {
    pub fn new(objects: SharedObjectTable) -> Self {
        Self {
            objects,
            pending: BTreeMap::new(),
            queued: Vec::new(),
            completed: BTreeMap::new(),
            missing_cache: BTreeSet::new(),
            cumulative_bytes: 0,
            max_cumulative_bytes: MAX_HIERARCHY_METADATA_BYTES,
            rounds: 0,
            max_rounds: MAX_METADATA_ROUNDS,
            retained_response_bytes: 0,
        }
    }

    pub fn objects(&self) -> &SharedObjectTable {
        &self.objects
    }

    pub fn object_uri(&self, id: ObjectId) -> Option<ObjectUri> {
        self.objects.lock().ok()?.get(id)
    }

    /// Reset transient per-job queues/buffers (e.g. on job drop/cancellation) while keeping
    /// the shared `ObjectTable` intact.
    pub fn reset_transient(&mut self) {
        self.pending.clear();
        self.queued.clear();
        self.completed.clear();
        self.missing_cache.clear();
        self.cumulative_bytes = 0;
        self.rounds = 0;
        self.retained_response_bytes = 0;
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Drain newly registered reads for the engine to dispatch.
    pub fn drain_requests(&mut self) -> Result<Vec<ReadRequest>, FormatError> {
        if self.queued.is_empty() {
            return Ok(Vec::new());
        }
        self.rounds += 1;
        if self.rounds > self.max_rounds {
            return Err(FormatError::MaxRoundsExceeded {
                rounds: self.rounds,
                max: self.max_rounds,
            });
        }
        Ok(std::mem::take(&mut self.queued))
    }

    pub fn allows_missing(&self, request: ReadRequest) -> bool {
        let key = RequestKey::from_request(request);
        self.pending.get(&key).is_some_and(|p| p.optional)
    }

    pub fn push_response(
        &mut self,
        request: ReadRequest,
        response: ProbeResponse<'_>,
        bytes: Vec<u8>,
    ) -> Result<(), FormatError> {
        let key = RequestKey::from_request(request);
        let Some(mut pending) = self.pending.remove(&key) else {
            return Err(FormatError::FailedBlock);
        };
        if pending.exact_len && bytes.len() as u64 != pending.request.len {
            return Err(FormatError::FailedBlock);
        }
        if bytes.len() as u64 > pending.request.len && pending.request.mode != FetchMode::Head {
            return Err(FormatError::BlockTooLarge);
        }
        self.cumulative_bytes = self.cumulative_bytes.saturating_add(bytes.len());
        if self.cumulative_bytes > self.max_cumulative_bytes {
            return Err(FormatError::Zarr("virtual metadata read budget exceeded"));
        }
        let byte_len = bytes.len();
        let mut res = GetResult::new(Bytes::from(bytes));
        if let Some(size) = response.size {
            res = res.with_total_size(size);
        }
        if let Some(validator) = response.validator {
            res = res.with_validator(validator.to_owned());
        }
        self.retained_response_bytes = self.retained_response_bytes.saturating_add(byte_len);
        self.completed.insert(key, ReadOutcome::Found(res));
        for waker in pending.wakers.drain(..) {
            waker.wake();
        }
        Ok(())
    }

    pub fn push_missing(&mut self, request: ReadRequest) -> Result<(), FormatError> {
        let key = RequestKey::from_request(request);
        let Some(mut pending) = self.pending.remove(&key) else {
            return Err(FormatError::FailedBlock);
        };
        if !pending.optional {
            return Err(FormatError::FailedBlock);
        }
        self.missing_cache.insert(key);
        self.completed.insert(key, ReadOutcome::Missing);
        for waker in pending.wakers.drain(..) {
            waker.wake();
        }
        Ok(())
    }

    /// Transient per-job broker bytes excluding the shared `ObjectTable` (avoids double-counting
    /// when a ready `VirtualReader` already charges `ObjectTable`).
    pub fn transient_bytes(&self) -> usize {
        self.retained_response_bytes
            + self.pending.len() * (size_of::<RequestKey>() + size_of::<PendingRead>())
            + self.queued.capacity() * size_of::<ReadRequest>()
    }

    pub fn retained_bytes(&self) -> usize {
        self.transient_bytes() + self.objects.lock().map_or(0, |o| o.retained_bytes())
    }

    fn poll_request(
        &mut self,
        request: ReadRequest,
        optional: bool,
        exact_len: bool,
        waker: &Waker,
    ) -> Poll<Result<Option<GetResult>, ZvError>> {
        let key = RequestKey::from_request(request);
        if let Some(outcome) = self.completed.get(&key) {
            return Poll::Ready(Ok(match outcome {
                ReadOutcome::Found(res) => Some(res.clone()),
                ReadOutcome::Missing => None,
            }));
        }
        if optional && self.missing_cache.contains(&key) {
            return Poll::Ready(Ok(None));
        }
        if let Some(pending) = self.pending.get_mut(&key) {
            if !pending.wakers.iter().any(|w| w.will_wake(waker)) {
                pending.wakers.push(waker.clone());
            }
        } else {
            self.pending.insert(
                key,
                PendingRead {
                    request,
                    optional,
                    exact_len,
                    wakers: vec![waker.clone()],
                },
            );
            self.queued.push(request);
        }
        Poll::Pending
    }
}

/// Sans-IO `zarr_virtual::Store` backed by [`StoreIo`] and [`VirtualUrlPolicy`].
#[derive(Debug, Clone)]
pub struct ProbeStore {
    io: Arc<Mutex<StoreIo>>,
    policy: Arc<VirtualUrlPolicy>,
}

impl ProbeStore {
    pub fn new(io: Arc<Mutex<StoreIo>>, policy: Arc<VirtualUrlPolicy>) -> Self {
        Self { io, policy }
    }

    pub fn io(&self) -> &Arc<Mutex<StoreIo>> {
        &self.io
    }

    pub fn policy(&self) -> &Arc<VirtualUrlPolicy> {
        &self.policy
    }

    async fn read_object(
        &self,
        object: ObjectId,
        optional: bool,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, ZvError> {
        let max_whole = opts
            .max_bytes
            .unwrap_or(MAX_ICECHUNK_RAW_OBJECT_BYTES)
            .min(MAX_ICECHUNK_RAW_OBJECT_BYTES);
        match opts.range {
            None => {
                let req = ReadRequest {
                    object,
                    mode: FetchMode::Whole,
                    offset: 0,
                    len: max_whole,
                };
                let res = self.await_request(req, optional, false).await?;
                if let (Some(r), Some(limit)) = (&res, opts.max_bytes)
                    && r.bytes.len() as u64 > limit
                {
                    return Err(ZvError::new_limit(
                        "response bytes",
                        r.bytes.len() as u64,
                        limit,
                    ));
                }
                Ok(res)
            }
            Some(GetRange::Bounded(range)) => {
                if let Some(limit) = opts.max_bytes
                    && range.len() > limit
                {
                    return Err(ZvError::new_limit("range bytes", range.len(), limit));
                }
                if range.is_empty() {
                    return Ok(Some(GetResult::new(Bytes::new())));
                }
                let req = ReadRequest {
                    object,
                    mode: FetchMode::Range,
                    offset: range.offset(),
                    len: range.len(),
                };
                let res = self.await_request(req, optional, true).await?;
                if let Some(r) = &res
                    && r.bytes.len() as u64 != range.len()
                {
                    return Err(ZvError::new(
                        ZvErrorKind::InvalidInput,
                        "short read on bounded virtual metadata range",
                    ));
                }
                Ok(res)
            }
            Some(GetRange::Suffix(0)) => {
                let req = ReadRequest {
                    object,
                    mode: FetchMode::Head,
                    offset: 0,
                    len: 0,
                };
                self.await_request(req, optional, false).await
            }
            Some(GetRange::Suffix(n)) => {
                let head_req = ReadRequest {
                    object,
                    mode: FetchMode::Head,
                    offset: 0,
                    len: 0,
                };
                let Some(head) = self.await_request(head_req, optional, false).await? else {
                    return Ok(None);
                };
                let total = head.total_size.ok_or_else(|| {
                    ZvError::new(ZvErrorKind::InvalidInput, "HEAD missing Content-Length")
                })?;
                let start = total.saturating_sub(n);
                let len = total - start;
                if let Some(limit) = opts.max_bytes
                    && len > limit
                {
                    return Err(ZvError::new_limit("suffix bytes", len, limit));
                }
                if len == 0 {
                    return Ok(Some(head));
                }
                let range_req = ReadRequest {
                    object,
                    mode: FetchMode::Range,
                    offset: start,
                    len,
                };
                let Some(mut res) = self.await_request(range_req, optional, true).await? else {
                    return Ok(None);
                };
                if res.total_size.is_none() {
                    res = res.with_total_size(total);
                }
                Ok(Some(res))
            }
        }
    }

    async fn await_request(
        &self,
        request: ReadRequest,
        optional: bool,
        exact_len: bool,
    ) -> Result<Option<GetResult>, ZvError> {
        let io = Arc::clone(&self.io);
        poll_fn(move |cx| {
            let mut guard = io
                .lock()
                .map_err(|_| ZvError::new(ZvErrorKind::Backend, "store broker poisoned"))?;
            guard.poll_request(request, optional, exact_len, cx.waker())
        })
        .await
    }
}

impl Store for ProbeStore {
    async fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, ZvError> {
        self.policy
            .validate_store_key(key)
            .map_err(|_| ZvError::new(ZvErrorKind::InvalidInput, "invalid virtual store key"))?;
        let object = {
            let guard = self
                .io
                .lock()
                .map_err(|_| ZvError::new(ZvErrorKind::Backend, "store broker poisoned"))?;
            let mut objects = guard
                .objects
                .lock()
                .map_err(|_| ZvError::new(ZvErrorKind::Backend, "object table poisoned"))?;
            objects
                .intern(ObjectUri::Store(key.to_owned()))
                .map_err(|_| ZvError::new(ZvErrorKind::Backend, "object table overflow"))?
        };
        let optional = is_optional_store_key(key);
        self.read_object(object, optional, opts).await
    }

    async fn get_external(
        &self,
        uri: &AuthorizedUri,
        opts: GetOptions<'_>,
    ) -> Result<Option<GetResult>, ZvError> {
        let approved = self
            .policy
            .authorize_external_uri(uri.as_str())
            .map_err(|_| {
                ZvError::new(
                    ZvErrorKind::Forbidden,
                    "external virtual target rejected by policy",
                )
            })?;
        let object = {
            let guard = self
                .io
                .lock()
                .map_err(|_| ZvError::new(ZvErrorKind::Backend, "store broker poisoned"))?;
            let mut objects = guard
                .objects
                .lock()
                .map_err(|_| ZvError::new(ZvErrorKind::Backend, "object table poisoned"))?;
            objects
                .intern(ObjectUri::Absolute(approved))
                .map_err(|_| ZvError::new(ZvErrorKind::Backend, "object table overflow"))?
        };
        // External metadata references must exist; 404 is a terminal error.
        self.read_object(object, false, opts).await
    }

    fn origin(&self) -> Origin {
        Origin::Remote
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::{Context, Waker};

    #[test]
    fn object_table_assigns_monotonic_non_root_ids_and_deduplicates() {
        let mut table = ObjectTable::new();
        let a = table.intern(ObjectUri::Store("repo".into())).unwrap();
        let b = table.intern(ObjectUri::Store("snapshots/s1".into())).unwrap();
        let a2 = table.intern(ObjectUri::Store("repo".into())).unwrap();
        assert_eq!(a, ObjectId(1));
        assert_eq!(b, ObjectId(2));
        assert_eq!(a, a2);
        assert_eq!(table.get(ObjectId::ROOT), None);
        assert_eq!(table.get(a), Some(ObjectUri::Store("repo".into())));
    }

    #[test]
    fn probe_store_resumes_on_found_and_optional_missing() {
        let policy = Arc::new(
            VirtualUrlPolicy::from_source_url("https://data.example.com/repo/").unwrap(),
        );
        let objects = Arc::new(Mutex::new(ObjectTable::new()));
        let io = Arc::new(Mutex::new(StoreIo::new(objects)));
        let store = ProbeStore::new(Arc::clone(&io), policy);

        // Optional missing `repo` -> Ok(None)
        let mut fut = std::pin::pin!(store.get("repo", GetOptions::default()));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        let reqs = io.lock().unwrap().drain_requests().unwrap();
        assert_eq!(reqs.len(), 1);
        assert!(io.lock().unwrap().allows_missing(reqs[0]));
        io.lock().unwrap().push_missing(reqs[0]).unwrap();
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(Ok(None)) => {}
            other => panic!("expected Ok(None), got {other:?}"),
        }

        // Required bounded range rejects short read
        let opts = GetOptions::default().with_bounded_range(10, 4).unwrap();
        let mut fut2 = std::pin::pin!(store.get("snapshots/abc", opts));
        assert!(matches!(fut2.as_mut().poll(&mut cx), Poll::Pending));
        let reqs2 = io.lock().unwrap().drain_requests().unwrap();
        assert_eq!(reqs2.len(), 1);
        assert!(!io.lock().unwrap().allows_missing(reqs2[0]));
        assert!(
            io.lock()
                .unwrap()
                .push_response(reqs2[0], ProbeResponse::default(), vec![1, 2])
                .is_err()
        );
    }
}
