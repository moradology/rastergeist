//! First-paint scheduling for multiplexed transports with idle streams.
use super::{BlockKey, CoalescedRange, Engine, FormatError, Transport};
use cogzilla_tiff::Compression;
use std::collections::VecDeque;

/// Only the first visible block can have two concurrent readers. Reserve its suffix
/// against the arena so even a tail-first HTTP/2 delivery fits.
pub(super) struct SplitBlock {
    key: BlockKey,
    middle: u64,
    end: u64,
    buffered_tail: Vec<u8>,
    /// Arena bytes reserved for `buffered_tail`.
    charged: usize,
}

impl Engine {
    pub(super) fn clear_split_block(&mut self) -> Option<SplitBlock> {
        let split = self.split_block.take()?;
        Self::release_arena_bytes(&mut self.arena_used, split.charged);
        Some(split)
    }

    pub(super) fn split_block_key(&self) -> Option<BlockKey> {
        self.split_block.as_ref().map(|s| s.key)
    }

    pub(super) fn split_block_bytes(&self) -> usize {
        self.split_block.as_ref().map_or(0, |s| s.charged)
    }

    pub(super) fn ingest_block_slice(
        &mut self,
        key: BlockKey,
        start: u64,
        data: &[u8],
        finishes_block: bool,
    ) -> Result<bool, FormatError> {
        let Some(split) = self.split_block.as_mut().filter(|s| s.key == key) else {
            return self.decode_block_chunk(key, data, finishes_block);
        };
        if start >= split.middle {
            split.buffered_tail.extend_from_slice(data);
            return Ok(false);
        }
        let prefix_complete = start + data.len() as u64 == split.middle;
        let mut advanced = self.decode_block_chunk(key, data, false)?;
        if prefix_complete {
            if let Some(split) = self
                .clear_split_block()
                .filter(|s| !s.buffered_tail.is_empty())
            {
                let complete = split.middle + split.buffered_tail.len() as u64 == split.end;
                advanced |= self.decode_block_chunk(key, &split.buffered_tail, complete)?;
            }
        }
        Ok(advanced)
    }

    pub(super) fn isolate_first_paint(&mut self) {
        let Some(q) = self.query.as_ref() else { return };
        // A speculative drain does not reserve a stream. Dispatch preempts it.
        let foreground = self.fetches.len() - usize::from(self.drain.is_some());
        let spare = self
            .cfg
            .max_inflight_fetches
            .saturating_sub(foreground + self.planned_ranges.len());
        if spare == 0
            || self.fixed_coalescing
            || q.stats.http_block_fetches != 0
            || !q.completed_units.is_empty()
            || !q.ready_queue.is_empty()
        {
            return;
        }
        let Some(plan) = &q.plan else { return };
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
        // A block that stops at its row horizon is cancelled once the first rows arrive;
        // a second reader for its suffix would only fetch bytes nobody decodes.
        let whole_block = !self.cfg.early_stop || plan.blocks[&key].needed_rows >= spec.height;
        let available = self
            .cfg
            .arena_bytes
            .saturating_sub(self.arena_used)
            .saturating_sub(q.largest_admitted_output);
        if spare > 0 && whole_block && self.split_block.is_none() {
            if let Some(prefix) = first_band_split(spec, block.len, dep.row_end, available) {
                let middle = block.offset + prefix;
                let buffered_tail = Vec::with_capacity((end - middle) as usize);
                let charged = buffered_tail.capacity();
                self.arena_used += charged;
                self.arena_peak = self.arena_peak.max(self.arena_used);
                if let Some(q) = self.query.as_mut() {
                    q.stats.peak_arena_bytes = q.stats.peak_arena_bytes.max(self.arena_used);
                }
                self.split_block = Some(SplitBlock {
                    key,
                    middle,
                    end,
                    buffered_tail,
                    charged,
                });
                lead.end = middle;
                self.planned_ranges.push_front(CoalescedRange {
                    source: key.source,
                    object: block.object,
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
                object: b.object,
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
        object: block.object,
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
