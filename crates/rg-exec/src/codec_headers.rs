//! TIFF directories name Zstandard without recording the frame's history
//! window. Inspect only the headers of cold blocks touched by the viewport.
//! Each prefix is fed into its eventual decoder, so no range is read twice.
use super::*;
use rg_core::{Algebra, CompositeKind};
use rg_plan::CompositeGrid;

pub(crate) struct Probe {
    pub key: BlockKey,
    pub object: rg_core::ObjectId,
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
        sources: &BTreeMap<SourceId, SourceIndex>,
        stack: &[Vec<InputBinding>],
        kind: CompositeKind,
    ) -> bool {
        !self.prepared
            && kind.algebra() == Algebra::OrderStatistic
            && stack.iter().flatten().any(|b| {
                sources.get(&b.source).is_some_and(|cog| {
                    (0..cog.levels())
                        .any(|l| cog.spec(l as u16, 0).is_some_and(|s| s.caps().frame_header))
                })
            })
    }

    pub(crate) fn prepare(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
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
                    b.spec.caps().frame_header
                        && !cached.contains_key(&b.key)
                        && b.compressed_len != 0
                })
                .map(|b| Probe {
                    key: b.key,
                    object: b.object,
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
        let mut dispatch = None;
        for (index, probe) in headers.queue.iter().enumerate() {
            let key = probe.key;
            let len = probe.compressed_len.min(18) as usize;
            let block = CoalescedBlock {
                key,
                object: probe.object,
                offset: probe.offset,
                len: probe.compressed_len,
            };
            let entry = self.prefetch.store.matching(block).filter(|e| {
                e.origin == CompressedOrigin::Probe
                    || (self.prefetch_allowed(key.source)
                        && e.can_subscribe(self.prefetch.forecast.is_some()))
            });
            if let Some(e) = entry {
                if e.bytes.len() >= len {
                    let window = rg_format::zstd_frame_window(
                        &e.bytes[..len],
                        probe.decoded_len,
                        probe.compressed_len,
                    );
                    let headers = &mut self.query.as_mut()?.codec_headers;
                    headers.queue.remove(index);
                    if let Some(window) = window {
                        headers.windows.insert(key, window);
                    }
                    // Admission subscribes to this same producer or complete
                    // compressed copy. No second prefix or decoder is allocated.
                    return Some(Action::Yield);
                }
                if let Some(id) = e.producer
                    && self.fetches.contains_key(&id)
                {
                    // Raise the current GET's priority only until the header is
                    // available. Decoder ownership starts later at admission.
                    if self.fetches[&id].is_background() {
                        self.fetches.reassign(id, Some(probe.offset + len as u64));
                    }
                    continue;
                }
            }
            if dispatch.is_none() && budget.foreground_fits(self.network.origin(key.source)) {
                dispatch = Some((index, key.source, len));
            }
        }
        let Some((index, source, len)) = dispatch else {
            return Some(Action::Idle);
        };
        if self
            .fetches
            .values()
            .any(|f| f.owner() == Some(FetchOwner::Speculative))
        {
            self.preempt_background_for(source);
        }
        if !self.evict_for(len, 0, &BTreeSet::new()) {
            return Some(
                self.fail_query(
                    PlanError::BudgetInfeasible {
                        needed: self.arena.used().saturating_add(len),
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
        let object = probe.object;
        q.codec_headers.inflight.insert(id, probe);
        q.codec_headers.charged += len;
        self.arena.charge(len);
        q.stats.http_block_fetches += 1;
        q.stats.issued_block_bytes += len as u64;
        self.fetches.insert(
            id,
            Fetch::object_metadata(key.source, object, offset..offset + len as u64),
        );
        self.pending_actions.push_back(Action::Fetch {
            class: crate::FetchClass::Foreground,
            object,
            source: key.source,
            id,
            offset,
            len: len as u64,
        });
        self.pending_actions.pop_front()
    }
}
