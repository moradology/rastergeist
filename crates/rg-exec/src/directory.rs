//! Query-owned visible directory nodes and bounded, local-only block reads.
use super::*;
use rg_core::{FetchMode, ReadRequest};
use rg_format::{BlockAddress, PageId};

pub(super) enum Destination {
    Block(BlockKey),
    Page(PageId),
}
#[derive(Default)]
pub(super) struct PendingReads {
    pub pages: BTreeMap<(SourceId, PageId), Vec<BlockKey>>,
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
        if results.len() != keys.len() {
            return Err(FormatError::FailedBlock.into());
        }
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
