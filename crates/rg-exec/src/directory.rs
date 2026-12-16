//! Query-owned visible directory nodes and bounded, local-only block reads.
use super::*;
use rg_core::{FetchMode, ReadRequest};
use rg_format::{BlockAddress, PageId};

#[derive(Clone, Copy)]
pub(super) enum Destination {
    Block(BlockKey),
    Page(PageId),
    #[cfg(feature = "format-virtual-zarr")]
    Job {
        page: PageId,
        request: ReadRequest,
    },
}

#[cfg(feature = "format-virtual-zarr")]
pub(super) struct ActiveDirectoryJob {
    pub job: Box<dyn rg_format::DirectoryReadJob>,
    pub keys: Vec<BlockKey>,
    pub queued: VecDeque<ReadRequest>,
    pub inflight: usize,
    pub poll_needed: bool,
}

#[derive(Default)]
pub(super) struct PendingReads {
    pub pages: BTreeMap<(SourceId, PageId), Vec<BlockKey>>,
    #[cfg(feature = "format-virtual-zarr")]
    pub jobs: BTreeMap<(SourceId, PageId), ActiveDirectoryJob>,
    pub inflight: BTreeMap<FetchId, Destination>,
    pub whole: VecDeque<CoalescedBlock>,
    depth: BTreeMap<BlockKey, u8>,
}

pub(super) fn valid(r: ReadRequest) -> bool {
    match r.mode {
        FetchMode::Range | FetchMode::Whole => {
            (r.mode == FetchMode::Range || r.offset == 0)
                && r.offset.checked_add(r.len).is_some()
                && usize::try_from(r.len)
                    .is_ok_and(|len| (1..=rg_format::MAX_DECODED_TILE_BYTES).contains(&len))
        }
        FetchMode::Head => r.len == 0 && r.offset == 0,
    }
}
impl Engine {
    pub(super) fn issue_directory_read(
        &mut self,
        source: SourceId,
        r: ReadRequest,
        destination: Destination,
    ) -> Action {
        self.preempt_background_for(source);
        let id = self.alloc_fetch_id();
        self.fetches.insert(id, Fetch::request(source, r));
        let q = self.query.as_mut().unwrap();
        if matches!(destination, Destination::Block(_)) {
            q.stats.http_block_fetches += 1;
        }
        q.directory.inflight.insert(id, destination);
        Action::Fetch {
            id,
            source,
            object: r.object,
            offset: r.offset,
            len: r.len,
            class: FetchClass::Foreground,
        }
    }
    pub(super) fn poll_indexed_page(
        &mut self,
        source: SourceId,
        page: PageId,
    ) -> Result<Action, ExecError> {
        #[cfg(feature = "format-virtual-zarr")]
        {
            let blocks: Vec<u32> = self
                .query
                .as_ref()
                .and_then(|q| q.directory.pages.get(&(source, page)))
                .map(|keys| keys.iter().map(|k| k.block_idx).collect())
                .ok_or(FormatError::FailedBlock)?;
            if let Some(job) = self
                .sources
                .reader(source)
                .ok_or(FormatError::FailedBlock)?
                .start_job(page, blocks)?
            {
                let q = self.query.as_mut().ok_or(FormatError::FailedBlock)?;
                let keys = q
                    .directory
                    .pages
                    .remove(&(source, page))
                    .ok_or(FormatError::FailedBlock)?;
                q.directory.jobs.insert(
                    (source, page),
                    ActiveDirectoryJob {
                        job,
                        keys,
                        queued: VecDeque::new(),
                        inflight: 0,
                        poll_needed: true,
                    },
                );
                return self.poll_directory_job(source, page);
            }
        }
        let destination = Destination::Page(page);
        if let Some(r) = self.sources.reader(source).unwrap().request(page)? {
            if !valid(r) {
                return Err(FormatError::FailedBlock.into());
            }
            return Ok(self.issue_directory_read(source, r, destination));
        }
        self.finish_directory_read(source, destination, &[])?;
        Ok(Action::Yield)
    }

    #[cfg(feature = "format-virtual-zarr")]
    pub(super) fn poll_directory_job(
        &mut self,
        source: SourceId,
        page: PageId,
    ) -> Result<Action, ExecError> {
        let step = {
            let q = self.query.as_mut().ok_or(FormatError::FailedBlock)?;
            let active = q
                .directory
                .jobs
                .get_mut(&(source, page))
                .ok_or(FormatError::FailedBlock)?;
            active.poll_needed = false;
            active.job.poll()?
        };
        match step {
            rg_format::DirectoryStep::Ready(results) => {
                let q = self.query.as_mut().ok_or(FormatError::FailedBlock)?;
                let active = q
                    .directory
                    .jobs
                    .remove(&(source, page))
                    .ok_or(FormatError::FailedBlock)?;
                drop(active.job);
                self.install_resolved_addresses(source, page, active.keys, results)?;
                self.sources.set_active_job_bytes(source, 0);
                Ok(Action::Yield)
            }
            rg_format::DirectoryStep::Need(reqs) => {
                if reqs.iter().any(|r| !valid(*r)) {
                    return Err(FormatError::FailedBlock.into());
                }
                let (next, job_bytes) = {
                    let q = self.query.as_mut().ok_or(FormatError::FailedBlock)?;
                    let active = q
                        .directory
                        .jobs
                        .get_mut(&(source, page))
                        .ok_or(FormatError::FailedBlock)?;
                    active.queued.extend(reqs);
                    let next = if active.inflight
                        < rg_format::zarr::virtual_policy::MAX_CONCURRENT_METADATA_READS
                    {
                        active.queued.pop_front()
                    } else {
                        None
                    };
                    (next, active.job.retained_meta_bytes() as u64)
                };
                self.sources.set_active_job_bytes(source, job_bytes);
                if let Some(r) = next {
                    let action = self.issue_directory_read(
                        source,
                        r,
                        Destination::Job { page, request: r },
                    );
                    if let Some(active) = self
                        .query
                        .as_mut()
                        .and_then(|q| q.directory.jobs.get_mut(&(source, page)))
                    {
                        active.inflight += 1;
                    }
                    Ok(action)
                } else {
                    Ok(Action::Idle)
                }
            }
        }
    }

    pub(super) fn finish_directory_read(
        &mut self,
        source: SourceId,
        destination: Destination,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        let page = match destination {
            Destination::Block(key) => {
                if self.decode_block_chunk(key, bytes, true)? {
                    self.notify_watermark_advanced(key);
                }
                return Ok(());
            }
            #[cfg(feature = "format-virtual-zarr")]
            Destination::Job { page, request } => {
                let (validator, size) = self
                    .sources
                    .children
                    .get(&(source, request.object))
                    .map_or((None, None), |(v, n)| (v.as_deref(), *n));
                let q = self.query.as_mut().ok_or(FormatError::FailedBlock)?;
                let active = q
                    .directory
                    .jobs
                    .get_mut(&(source, page))
                    .ok_or(FormatError::FailedBlock)?;
                active.inflight = active.inflight.saturating_sub(1);
                active.job.push(
                    request,
                    rg_format::probe::ProbeResponse { size, validator },
                    bytes.to_vec(),
                )?;
                active.poll_needed = true;
                let job_bytes = active.job.retained_meta_bytes() as u64;
                self.sources.set_active_job_bytes(source, job_bytes);
                return Ok(());
            }
            Destination::Page(page) => page,
        };
        let q = self.query.as_mut().ok_or(FormatError::FailedBlock)?;
        let keys = q
            .directory
            .pages
            .remove(&(source, page))
            .ok_or(FormatError::FailedBlock)?;
        let blocks: Vec<_> = keys.iter().map(|k| k.block_idx).collect();
        let results = self
            .sources
            .reader(source)
            .ok_or(FormatError::FailedBlock)?
            .resolve(page, &blocks, bytes)?;
        self.install_resolved_addresses(source, page, keys, results)?;
        #[cfg(feature = "format-virtual-zarr")]
        self.sources.refresh_source_charge(source);
        Ok(())
    }

    fn install_resolved_addresses(
        &mut self,
        source: SourceId,
        page: PageId,
        keys: Vec<BlockKey>,
        results: Vec<BlockAddress>,
    ) -> Result<(), ExecError> {
        if results.len() != keys.len() {
            return Err(FormatError::FailedBlock.into());
        }
        let q = self.query.as_mut().ok_or(FormatError::FailedBlock)?;
        let run = q.phase.run_mut().ok_or(FormatError::FailedBlock)?;
        for (key, address) in keys.into_iter().zip(results) {
            let pb = run
                .plan
                .blocks
                .get_mut(&key)
                .ok_or(FormatError::FailedBlock)?;
            pb.resolve_address(page, address)?;
            match address {
                BlockAddress::Pending { page: next } => {
                    let depth = q.directory.depth.entry(key).or_default();
                    *depth += 1;
                    if *depth > 64 {
                        return Err(FormatError::MaxRoundsExceeded {
                            rounds: 65,
                            max: 64,
                        }
                        .into());
                    }
                    q.directory
                        .pages
                        .entry((source, next))
                        .or_default()
                        .push(key)
                }
                BlockAddress::Whole { max_bytes, .. }
                    if max_bytes as usize > rg_format::MAX_DECODED_TILE_BYTES =>
                {
                    return Err(FormatError::BlockTooLarge.into());
                }
                BlockAddress::Range {
                    object,
                    offset,
                    len,
                } => {
                    q.physical_offsets.insert((source, object, offset));
                    q.stats.total_planned_block_bytes += u64::from(len);
                }
                BlockAddress::Sparse => run.remove_sparse_block(key),
                _ => {}
            }
        }
        Ok(())
    }
}

#[test]
fn range_probe_bounds_length_and_end_independently() {
    let range = |offset, len| ReadRequest {
        mode: FetchMode::Range,
        object: rg_core::ObjectId::ROOT,
        offset,
        len,
    };
    let limit = rg_format::MAX_DECODED_TILE_BYTES as u64;
    assert!(valid(range(1 << 40, limit)));
    assert!(!valid(range(0, limit + 1)));
    assert!(!valid(range(0, u64::MAX)));
    assert!(!valid(range(u64::MAX, 1)));
}
