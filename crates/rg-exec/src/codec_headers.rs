//! TIFF directories name Zstandard without recording the frame's history
//! window. Inspect only the headers of cold blocks touched by the viewport.
//! Each prefix is fed into its eventual decoder, so no range is read twice.
use super::*;
use rg_core::{Algebra, CompositeKind};
use rg_plan::CompositeGrid;

pub(crate) struct Probe {
    pub key: BlockKey,
    pub offset: u64,
    pub compressed_len: u32,
    pub decoded_len: usize,
}

#[derive(Default)]
pub(crate) struct CodecHeaders {
    prepared: bool,
    pub(crate) queue: VecDeque<Probe>,
    pub(crate) charged: usize,
    pub(crate) inflight: BTreeMap<FetchId, Probe>,
    pub(crate) windows: BTreeMap<BlockKey, u32>,
    pub(crate) prefixes: BTreeMap<BlockKey, Vec<u8>>,
}

impl CodecHeaders {
    pub(crate) fn needed(
        &self,
        sources: &BTreeMap<SourceId, CogIndex>,
        stack: &[Vec<InputBinding>],
        kind: CompositeKind,
    ) -> bool {
        !self.prepared
            && kind.algebra() == Algebra::OrderStatistic
            && stack.iter().flatten().any(|b| {
                sources.get(&b.source).is_some_and(|cog| {
                    cog.ifds
                        .iter()
                        .any(|ifd| ifd.compression == rg_format::TiffCompression::Zstd)
                })
            })
    }

    pub(crate) fn prepare(
        &mut self,
        sources: &BTreeMap<SourceId, CogIndex>,
        stack: &[Vec<InputBinding>],
        grid: CompositeGrid,
        kind: CompositeKind,
        cached: &BlockStore,
    ) -> Result<bool, PlanError> {
        let graph = Plan::build_composite(sources, stack, grid, kind, usize::MAX, 16)?;
        self.queue.extend(
            graph
                .blocks
                .values()
                .filter(|b| {
                    b.spec.compression == rg_format::TiffCompression::Zstd
                        && b.spec.zarr_codec.is_none()
                        && !cached.contains_key(&b.key)
                        && b.compressed_len != 0
                })
                .map(|b| Probe {
                    key: b.key,
                    offset: b.offset,
                    compressed_len: b.compressed_len,
                    decoded_len: b.storage_bytes(),
                }),
        );
        self.prepared = true;
        Ok(!self.queue.is_empty())
    }
}

impl Engine {
    pub(crate) fn poll_codec_headers(&mut self) -> Option<Action> {
        let headers = &self.query.as_ref()?.codec_headers;
        if headers.queue.is_empty() {
            return (!headers.inflight.is_empty()).then_some(Action::Idle);
        }
        let budget = self.budget();
        let Some(index) = headers
            .queue
            .iter()
            .position(|p| budget.can_dispatch(self.network.origin(p.key.source)))
        else {
            return Some(Action::Idle);
        };
        let len = headers.queue[index].compressed_len.min(18);
        if !self.evict_for(len as usize, 0, &BTreeSet::new()) {
            return Some(
                self.fail_query(
                    PlanError::BudgetInfeasible {
                        needed: self.arena.used().saturating_add(len as usize),
                        budget: self.arena.budget(),
                    }
                    .into(),
                ),
            );
        }
        let id = self.alloc_fetch_id();
        let q = self.query.as_mut()?;
        let probe = q.codec_headers.queue.remove(index)?;
        let key = probe.key;
        let offset = probe.offset;
        q.codec_headers.inflight.insert(id, probe);
        q.codec_headers.charged += len as usize;
        self.arena.charge(len as usize);
        q.stats.http_block_fetches += 1;
        q.stats.issued_block_bytes += u64::from(len);
        self.fetches.insert(
            id,
            Fetch::metadata(key.source, offset..offset + u64::from(len)),
        );
        Some(Action::Fetch {
            object: rg_core::ObjectId::ROOT,
            source: key.source,
            id,
            offset,
            len: len.into(),
        })
    }
}
