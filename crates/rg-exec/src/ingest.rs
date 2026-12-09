//! Source registration, HTTP response validation, body ingest and fetch completion.

use super::{
    Action, BlockState, Engine, ExecError, FetchKind, RangeUse, ResponseMeta, enqueue_ready,
};
use cogzilla_tiff::CogIndex;
use rg_core::{BlockKey, FetchId, SourceId};
use rg_format::FormatError;

impl Engine {
    pub fn register_source_index(&mut self, source: SourceId, index: CogIndex) {
        self.level_boundaries.remove(&source);
        self.crs_cache.remove(&source);
        if self.sources.insert(source, index).is_some() {
            if let Some(q) = &self.query
                && q.inputs.iter().any(|i| i.source == source)
            {
                let query = q.id;
                self.teardown_active_query();
                self.pending_actions.push_back(Action::Failed {
                    query,
                    err: ExecError::SourceReplaced(source),
                });
            }
            self.histogram_cache.invalidate(source);
            self.validity.invalidate(source);
            self.validators.remove(&source);
            // Retained or draining GETs for the old revision must not feed new decoders.
            let stale: Vec<_> = self
                .fetches
                .iter()
                .filter(|(_, f)| f.source() == source)
                .map(|(&id, _)| id)
                .collect();
            for id in stale {
                self.discard_fetch(id, true);
            }
            if self.split_block_key().is_some_and(|k| k.source == source) {
                self.clear_split_block();
            }
            self.blocks.retain(|key, block| {
                if key.source != source {
                    return true;
                }
                Self::release_arena_bytes(&mut self.arena_used, block.state.allocated_bytes());
                false
            });
            self.assert_arena_accounting();
        }
    }

    fn release_dispatch(&mut self, id: FetchId) {
        if let Some(q) = &mut self.query {
            if q.awaiting_first_headers
                .is_some_and(|(first, _)| first == id)
            {
                q.awaiting_first_headers = None;
            }
        }
    }

    /// Validate HTTP response headers against the strict range & validator-pinning contract.
    pub fn response_begin(&mut self, id: FetchId, meta: &ResponseMeta) -> Result<(), ExecError> {
        let Some(kind) = self.fetches.get(&id) else {
            return Ok(());
        };
        if meta.status != 206 {
            return Err(ExecError::RangeContract(
                id,
                format!("expected HTTP 206 Partial Content, got {}", meta.status),
            ));
        }
        let (source, expected_start) = match kind {
            FetchKind::Metadata { source, offset, .. } => (*source, *offset),
            FetchKind::CoalescedBlocks { source, start, .. } => (*source, *start),
        };
        if let Some(ref v) = meta.validator {
            if let Some(pinned) = self.validators.get(&source) {
                if pinned != v {
                    return Err(ExecError::RangeContract(
                        id,
                        format!("source validator changed: pinned={pinned}, got={v}"),
                    ));
                }
            } else {
                self.validators.insert(source, v.clone());
            }
        }
        if let Some(rs) = meta.content_range_start {
            if rs != expected_start {
                return Err(ExecError::RangeContract(
                    id,
                    format!("Content-Range start {rs} != requested {expected_start}"),
                ));
            }
        }
        self.release_dispatch(id);
        self.network.begin(id, source);
        Ok(())
    }

    /// Push an arbitrary network chunk for an in-flight fetch.
    ///
    /// For coalesced multi-block fetches, bytes are demuxed directly into each overlapping
    /// block's `StreamBlockDecoder::push_bytes` and gap bytes are discarded in O(1).
    /// Blocks complete and advance row watermarks *mid-response* while later blocks are still in flight.
    pub fn ingest_bytes(&mut self, id: FetchId, chunk: &[u8]) -> Result<(), ExecError> {
        self.release_dispatch(id);
        self.network.ingest(id, chunk.len());
        let is_meta = matches!(self.fetches.get(&id), Some(FetchKind::Metadata { .. }));
        if is_meta {
            if let Some(FetchKind::Metadata { buf, .. }) = self.fetches.get_mut(&id) {
                buf.extend_from_slice(chunk);
            }
            if let Some(q) = self.query.as_mut() {
                q.stats.bytes_ingested_metadata += chunk.len() as u64;
            }
            return Ok(());
        }

        // Classify both sides of a shared boundary even for hosts that deliver
        // an entire response in one read. Crossing it can cancel the unpaid tail.
        let (owned, tail) = chunk.split_at(self.foreground_bytes(id, chunk.len()));
        if !owned.is_empty() {
            self.ingest_blocks(id, owned)?;
        }
        if !tail.is_empty() {
            self.ingest_blocks(id, tail)?;
        }
        Ok(())
    }

    /// Demux one chunk of a coalesced GET into each overlapping block decoder.
    /// Gap bytes are discarded in O(1).
    fn ingest_blocks(&mut self, id: FetchId, chunk: &[u8]) -> Result<(), ExecError> {
        let (chunk_start, overlaps, background) = {
            let Some(FetchKind::CoalescedBlocks {
                cursor,
                expected_end,
                blocks,
                finished,
                usage,
                ..
            }) = self.fetches.get_mut(&id)
            else {
                return Ok(());
            };
            let chunk_start = *cursor;
            let chunk_end = chunk_start.saturating_add(chunk.len() as u64);
            if chunk_end > *expected_end {
                return Err(ExecError::RangeContract(
                    id,
                    "body exceeds requested range".into(),
                ));
            }
            *cursor = chunk_end;

            // (index, key, slice start, slice end, finishes block, finishes this GET's share)
            let mut overlaps: Vec<(usize, BlockKey, usize, usize, bool, bool)> = Vec::new();
            for (idx, blk) in blocks.iter().enumerate() {
                if finished[idx] {
                    continue;
                }
                let blk_start = blk.offset;
                let blk_end = blk.offset + (blk.len as u64);
                let ov_start = chunk_start.max(blk_start);
                let ov_end = chunk_end.min(blk_end);
                if ov_start < ov_end {
                    let s = (ov_start - chunk_start) as usize;
                    let e = (ov_end - chunk_start) as usize;
                    let completes_now = chunk_end >= blk_end;
                    // A first-paint prefix GET owns only part of its block.
                    let share_done = chunk_end >= blk_end.min(*expected_end);
                    overlaps.push((idx, blk.key, s, e, completes_now, share_done));
                }
            }
            (chunk_start, overlaps, matches!(usage, RangeUse::Detached))
        };

        if !background && let Some(q) = self.query.as_mut() {
            q.stats.bytes_ingested_blocks += chunk.len() as u64;
        }

        let mut advanced_keys = Vec::new();
        for (idx, key, s, e, completes_now, share_done) in overlaps {
            let advanced = match self.ingest_block_slice(
                key,
                chunk_start + s as u64,
                &chunk[s..e],
                completes_now,
            ) {
                Ok(advanced) => advanced,
                Err(err) => {
                    if !background && let Some(q) = self.query.as_mut() {
                        q.failed = Some(ExecError::FetchFailed(id, err.to_string()));
                    }
                    // Settle blocks that stopped earlier in this chunk first, so their
                    // keys never linger to detach a later decoder of the same block.
                    self.retire_stopped_blocks();
                    self.discard_fetch(id, true);
                    return Err(ExecError::Format(err));
                }
            };
            if share_done
                && let Some(FetchKind::CoalescedBlocks { finished, .. }) = self.fetches.get_mut(&id)
            {
                finished[idx] = true;
            }
            if advanced {
                advanced_keys.push(key);
            }
        }

        for key in advanced_keys {
            self.notify_watermark_advanced(key);
        }
        // Once the last shared block has arrived, the rest of its coalesced GET is
        // speculative. Apply the same drain limits as at a query boundary.
        if let Some(FetchKind::CoalescedBlocks { cursor, usage, .. }) = self.fetches.get_mut(&id)
            && matches!(usage, RangeUse::SharedUntil(end) if *cursor >= *end)
        {
            *usage = RangeUse::Detached;
            self.reconcile_ranges();
        }
        self.retire_stopped_blocks();
        Ok(())
    }

    pub(super) fn decode_block_chunk(
        &mut self,
        key: BlockKey,
        data: &[u8],
        completes_now: bool,
    ) -> Result<bool, FormatError> {
        let Some(cb) = self.blocks.get_mut(&key) else {
            return Ok(completes_now);
        };
        cb.bytes_seen += data.len() as u64;
        self.tick += 1;
        cb.last_ingest = self.tick;
        let BlockState::Decoding { decoder, .. } = &mut cb.state else {
            return Ok(completes_now);
        };
        let prev_wm = decoder.watermark();
        let new_wm = decoder.push_bytes(data).and_then(|wm| {
            if completes_now {
                decoder.finish()
            } else {
                Ok(wm)
            }
        })?;
        // A decoder that reached its row horizon will never read another byte. Settle it
        // now (freeing codec state) and let the ingest drop its remaining bytes.
        let stopped = decoder.is_stopped();
        if completes_now || stopped {
            let placeholder = BlockState::Complete {
                spec: decoder.spec(),
                buf: Vec::new(),
                allocated_bytes: 0,
                rows: 0,
            };
            let BlockState::Decoding {
                decoder,
                allocated_bytes,
            } = std::mem::replace(&mut cb.state, placeholder)
            else {
                unreachable!("matched Decoding above");
            };
            let spec = decoder.spec();
            let rows = decoder.watermark();
            cb.state = BlockState::Complete {
                spec,
                buf: decoder.into_buffer(),
                allocated_bytes,
                rows,
            };
            if stopped {
                self.stopped_blocks.push(key);
            }
            if let Some(q) = self.query.as_mut()
                && q.plan.as_ref().is_some_and(|p| p.blocks.contains_key(&key))
            {
                let es = &mut q.stats.early_stop;
                es.rows_decoded += u64::from(rows);
                if spec.total_rows().is_some_and(|total| rows < total) {
                    es.early_stop_blocks += 1;
                    es.rows_saved += u64::from(spec.height - rows);
                }
            }
        }
        Ok(new_wm > prev_wm || completes_now)
    }

    /// Drop the remaining bytes of blocks that reached their row horizon from every range
    /// carrying them, and cancel each range none of whose blocks still needs a byte. A
    /// coalesced range with any block still short of its horizon keeps streaming (the
    /// stopped block's slices are skipped in O(1)).
    pub(super) fn retire_stopped_blocks(&mut self) {
        // `stopped_blocks` is filled and drained within one ingest (or one replacement).
        if self.stopped_blocks.is_empty() {
            return;
        }
        let stopped = std::mem::take(&mut self.stopped_blocks);
        // A first-paint split block's buffered suffix is no longer needed.
        if self.split_block_key().is_some_and(|k| stopped.contains(&k)) {
            self.clear_split_block();
        }
        // An unissued range (e.g. a first-paint suffix) never requests a stopped block.
        for span in &mut self.planned_ranges {
            span.blocks.retain(|b| !stopped.contains(&b.key));
            if let (Some(start), Some(end)) = (
                span.blocks.iter().map(|b| b.offset).min(),
                span.blocks
                    .iter()
                    .map(|b| b.offset + u64::from(b.len))
                    .max(),
            ) {
                span.start = span.start.max(start);
                span.end = span.end.min(end);
            }
        }
        self.planned_ranges.retain(|s| !s.blocks.is_empty());

        let plan = self.query.as_ref().and_then(|q| q.plan.as_ref());
        let mut cancel = Vec::new();
        let mut detached = false;
        for (&id, fetch) in &mut self.fetches {
            let FetchKind::CoalescedBlocks {
                blocks,
                finished,
                cursor,
                expected_end,
                usage,
                ..
            } = fetch
            else {
                continue;
            };
            let mut touched = false;
            for (block, done) in blocks.iter().zip(finished.iter_mut()) {
                if !*done && stopped.contains(&block.key) {
                    *done = true;
                    touched = true;
                }
            }
            if !touched || cursor >= expected_end {
                continue;
            }
            if finished.iter().all(|&done| done) {
                let background = matches!(usage, RangeUse::Detached);
                cancel.push((id, *expected_end - *cursor, background));
                continue;
            }
            // The rest only serves blocks of an earlier query: stop counting it as this
            // query's work, and let the drain policy decide whether it may finish.
            if let Some(plan) = plan
                && !matches!(usage, RangeUse::Detached)
            {
                let live_end = blocks
                    .iter()
                    .zip(finished.iter())
                    .filter(|(b, done)| !**done && plan.blocks.contains_key(&b.key))
                    .map(|(b, _)| b.offset + u64::from(b.len))
                    .max();
                match live_end {
                    Some(end) if end > *cursor => {
                        if end < *expected_end {
                            let shared = match usage {
                                RangeUse::SharedUntil(old) => end.min(*old),
                                _ => end,
                            };
                            *usage = RangeUse::SharedUntil(shared);
                        }
                    }
                    _ => {
                        *usage = RangeUse::Detached;
                        detached = true;
                    }
                }
            }
        }
        for (id, tail, background) in cancel {
            if !background && let Some(q) = self.query.as_mut() {
                q.stats.early_stop.fetches_cancelled += 1;
                q.stats.early_stop.bytes_cancelled += tail;
            }
            self.discard_fetch(id, true);
        }
        if detached {
            self.limit_detached();
        }
    }

    /// Signal completion (or failure) of an in-flight fetch.
    pub fn fetch_end(&mut self, id: FetchId, result: Result<(), String>) {
        self.release_dispatch(id);
        let Some(kind) = self.fetches.get(&id) else {
            return;
        };
        let error = match (result, kind) {
            (Err(msg), _) => Some(ExecError::FetchFailed(id, msg)),
            (
                Ok(()),
                FetchKind::CoalescedBlocks {
                    start,
                    cursor,
                    expected_end,
                    ..
                },
            ) if cursor < expected_end => Some(ExecError::RangeContract(
                id,
                format!(
                    "truncated 206 body: got {}/{} bytes",
                    cursor.saturating_sub(*start),
                    expected_end.saturating_sub(*start)
                ),
            )),
            (Ok(()), FetchKind::CoalescedBlocks { finished, .. }) if finished.contains(&false) => {
                Some(ExecError::RangeContract(
                    id,
                    "range ended with unfinished blocks".into(),
                ))
            }
            _ => None,
        };
        if let Some(err) = error {
            if !kind.is_background()
                && let Some(q) = self.query.as_mut()
            {
                q.failed = Some(err);
            }
            // Also retires the network sample as unsuccessful.
            self.discard_fetch(id, false);
            return;
        }
        if self.drain == Some(id) {
            self.drain = None;
        }
        // Only complete bodies feed the per-origin bandwidth estimate.
        self.network.end(id, true);
        // ingest_bytes finalized each decoder exactly at its block boundary.
        if let Some(FetchKind::Metadata {
            source,
            offset,
            buf,
            ..
        }) = self.fetches.remove(&id)
            && let Some(parser) = self.meta_parsers.get_mut(&source)
        {
            parser.push_chunk(offset, buf);
            self.pending_meta_sources.insert(source);
        }
    }

    fn notify_watermark_advanced(&mut self, key: BlockKey) {
        let Some(q) = self.query.as_mut() else {
            return;
        };
        let Some(plan) = q.plan.as_ref() else {
            return;
        };
        let Some(block) = plan.blocks.get(&key) else {
            return;
        };
        for &index in &block.use_positions {
            let unit = &plan.units[index];
            let uid = unit.id;
            if q.completed_units.contains(&uid) || q.ready_queue.contains(&uid) {
                continue;
            }
            let all_ready = unit.deps.iter().all(|dep| {
                self.blocks
                    .get(&dep.block)
                    .is_some_and(|cb| cb.state.dep_ready(dep))
            });
            if all_ready {
                if !q.admitted_units.contains(&uid) {
                    q.resident_candidates.insert(index);
                    continue;
                }
                enqueue_ready(&mut q.ready_queue, uid, &q.target);
            }
        }
    }
}
