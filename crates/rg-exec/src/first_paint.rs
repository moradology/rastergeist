//! First-paint scheduling for multiplexed transports with idle streams.
use super::{BlockKey, BlockState, CoalescedRange, Engine, Feed, FormatError, Transport};
use cogzilla_tiff::Compression;
use std::collections::VecDeque;

impl Engine {
    /// The key of the block currently fed by two readers, if any.
    pub(super) fn split_block_key(&self) -> Option<BlockKey> {
        self.blocks.iter().find_map(|(k, cb)| match &cb.state {
            BlockState::Decoding {
                feed: Feed::Split { .. },
                ..
            } => Some(*k),
            _ => None,
        })
    }

    pub(super) fn has_split_block(&self) -> bool {
        self.split_block_key().is_some()
    }

    pub(super) fn is_split_block(&self, key: BlockKey) -> bool {
        matches!(
            self.blocks.get(&key).map(|cb| &cb.state),
            Some(BlockState::Decoding {
                feed: Feed::Split { .. },
                ..
            })
        )
    }

    /// Turn the split block back into a single-reader block, releasing its
    /// tail reservation. Returns the buffered tail and its `(middle, end)`.
    pub(super) fn clear_split_block(&mut self) -> Option<(u64, u64, Vec<u8>)> {
        let key = self.split_block_key()?;
        self.take_split_tail(key)
    }

    fn take_split_tail(&mut self, key: BlockKey) -> Option<(u64, u64, Vec<u8>)> {
        let BlockState::Decoding { feed, .. } = &mut self.blocks.get_mut(&key)?.state else {
            return None;
        };
        let Feed::Split { middle, end, tail } = std::mem::replace(feed, Feed::Single) else {
            return None;
        };
        Self::release_arena_bytes(&mut self.arena_used, tail.capacity());
        Some((middle, end, tail))
    }

    pub(super) fn ingest_block_slice(
        &mut self,
        key: BlockKey,
        start: u64,
        data: &[u8],
        finishes_block: bool,
    ) -> Result<bool, FormatError> {
        let split = match self.blocks.get_mut(&key).map(|cb| &mut cb.state) {
            Some(BlockState::Decoding {
                feed: Feed::Split { middle, tail, .. },
                ..
            }) => Some((*middle, tail)),
            _ => None,
        };
        let Some((middle, tail)) = split else {
            return self.decode_block_chunk(key, data, finishes_block);
        };
        if start >= middle {
            tail.extend_from_slice(data);
            return Ok(false);
        }
        let prefix_complete = start + data.len() as u64 == middle;
        let mut advanced = self.decode_block_chunk(key, data, false)?;
        if prefix_complete {
            if let Some((middle, end, tail)) = self
                .take_split_tail(key)
                .filter(|(_, _, tail)| !tail.is_empty())
            {
                let complete = middle + tail.len() as u64 == end;
                advanced |= self.decode_block_chunk(key, &tail, complete)?;
            }
        }
        Ok(advanced)
    }

    pub(super) fn isolate_first_paint(&mut self) {
        let Some(q) = self.query.as_ref() else { return };
        // A speculative drain does not reserve a stream. Dispatch preempts it.
        let foreground = self.fetches.len() - usize::from(self.fetches.draining().is_some());
        let spare = self
            .cfg
            .max_inflight_fetches
            .saturating_sub(foreground + self.planned_ranges.len());
        if spare == 0
            || self.fixed_coalescing
            || q.stats.http_block_fetches != 0
        {
            return;
        }
        let Some(run) = q.phase.run() else { return };
        if run.units.done() != 0 || run.units.has_ready() {
            return;
        }
        let plan = &run.plan;
        let Some(unit) = plan.units.first() else {
            return;
        };
        let Some(dep) = unit.deps.first() else { return };
        let key = dep.block;
        // One physical tile must be sufficient for the first visible unit.
        if !unit.deps.iter().all(|d| d.block == key)
            || !self
                .network_estimate(key.source)
                .is_some_and(|net| net.transport == Transport::Multiplexed)
        {
            return;
        }
        let Some((mut lead, spare)) = isolate_tile(&mut self.planned_ranges, key, spare) else {
            return;
        };
        let block = lead.blocks[0];
        let end = lead.end;

        // Two readers can deliver the first row band in parallel. Otherwise the
        // full tile still gets its own stream. Keep headroom for a runnable output.
        let spec = plan.blocks[&key].spec;
        let available = self
            .cfg
            .arena_bytes
            .saturating_sub(self.arena_used)
            .saturating_sub(q.largest_admitted_output);
        if spare > 0 {
            if let Some(prefix) = first_band_split(spec, block.len, dep.row_end, available) {
                let middle = block.offset + prefix;
                let tail = Vec::with_capacity((end - middle) as usize);
                let charged = tail.capacity();
                if let Some(BlockState::Decoding { feed, .. }) =
                    self.blocks.get_mut(&key).map(|cb| &mut cb.state)
                {
                    *feed = Feed::Split { middle, end, tail };
                    self.arena_used += charged;
                    self.arena_peak = self.arena_peak.max(self.arena_used);
                    if let Some(q) = self.query.as_mut() {
                        q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
                    }
                } else {
                    self.planned_ranges.push_front(lead);
                    return;
                }
                lead.end = middle;
                self.planned_ranges.push_front(CoalescedRange {
                    source: key.source,
                    start: middle,
                    end,
                    blocks: vec![block],
                });
            }
        }
        self.planned_ranges.push_front(lead);
    }
}

// Keep each remaining run in physical order, even for a center-first camera plan.
fn isolate_tile(
    ranges: &mut VecDeque<CoalescedRange>,
    key: BlockKey,
    spare: usize,
) -> Option<(CoalescedRange, usize)> {
    let (range_idx, block_idx) = ranges.iter().enumerate().find_map(|(i, span)| {
        span.blocks
            .iter()
            .position(|b| b.key == key)
            .map(|j| (i, j))
    })?;
    let span = &ranges[range_idx];
    let block = span.blocks[block_idx];
    let end = block.offset + u64::from(block.len);
    let before = &span.blocks[..block_idx];
    let after = &span.blocks[block_idx + 1..];
    let extra = usize::from(!before.is_empty()) + usize::from(!after.is_empty());
    // Aliased TIFF offsets stay in one request so no bytes are read twice.
    let before_end = before.iter().map(|b| b.offset + u64::from(b.len)).max();
    if extra == 0
        || extra > spare
        || before_end.is_some_and(|hi| hi > block.offset)
        || after.first().is_some_and(|b| b.offset < end)
    {
        return None;
    }
    let mut span = ranges.remove(range_idx)?;
    let right = span.blocks.split_off(block_idx + 1);
    span.blocks.pop();
    if let Some(b) = right.first() {
        ranges.insert(
            range_idx,
            CoalescedRange {
                source: key.source,
                start: b.offset,
                end: span.end,
                blocks: right,
            },
        );
    }
    if let Some(hi) = before_end {
        span.end = hi;
        ranges.insert(range_idx, span);
    }
    let lead = CoalescedRange {
        source: key.source,
        start: block.offset,
        end,
        blocks: vec![block],
    };

    Some((lead, spare - extra))
}

// Use the exact raw row footprint or estimate compressed bytes by the fraction
// of tile rows needed. Allow 25% for DEFLATE headers and uneven row density.
// The estimate only chooses a byte boundary. The decoder determines readiness.
fn first_band_split(
    spec: rg_format::BlockSpec,
    len: u32,
    rows: u32,
    available: usize,
) -> Option<u64> {
    if rows == 0 || rows >= spec.height {
        return None;
    }
    let band = (u64::from(len) * u64::from(rows)).div_ceil(u64::from(spec.height));
    let band = match spec.compression {
        Compression::None => band,
        Compression::Deflate => band + band.div_ceil(4),
        _ => return None,
    };
    let prefix = band.div_ceil(2);
    let tail = u64::from(len).saturating_sub(prefix);
    (prefix > 0 && prefix < tail && tail <= available as u64).then_some(prefix)
}
