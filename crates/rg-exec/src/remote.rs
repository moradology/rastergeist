//! Planner endpoints for the decode actor protocol.
use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

pub(super) fn next_epoch() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    // fetch_update supports the workspace MSRV (the new name needs 1.95).
    #[allow(deprecated)]
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .expect("engine epoch exhausted")
}

/// Physical RGB channels must already be the displayed channels.
pub(super) fn bitmap_slots(program: &QueryProgram) -> Option<[u8; 3]> {
    let QueryProgram::Rgb { programs, stretch } = program else {
        return None;
    };
    if *stretch != RgbStretch::uniform(0., 255., 1.) {
        return None;
    }
    let mut slots = [0; 3];
    for (slot, p) in slots.iter_mut().zip(programs) {
        let [instruction] = p.insns() else {
            return None;
        };
        let rg_expr::Op::Band {
            input_idx,
            scale,
            add_offset,
        } = instruction.op
        else {
            return None;
        };
        if scale.get() != 1. || add_offset.get() != 0. {
            return None;
        }
        *slot = input_idx;
    }
    Some(slots)
}

pub(super) fn bitmap_layer(
    program: &QueryProgram,
    inputs: &[InputBinding],
    sources: &crate::sources::SourceTable,
    level: u16,
) -> bool {
    let Some(slots) = bitmap_slots(program) else {
        return false;
    };
    let Some(first) = inputs.first() else {
        return false;
    };
    let Some(cog) = sources.index(first.source) else {
        return false;
    };
    let Some(ifd) = cog.spec(level, 0) else {
        return false;
    };
    ifd.encoding.is_jpeg()
        && ifd.samples_per_pixel() == 3
        && ifd.sample_type == rg_core::SampleType::Uint8
        && ifd.band_layout == rg_format::BandLayout::Together
        && cog.mask(level).is_none()
        && ifd.nodata.is_none()
        && slots.iter().enumerate().all(|(channel, &slot)| {
            inputs
                .get(usize::from(slot))
                .is_some_and(|b| b.source == first.source && usize::from(b.band) == channel)
        })
}

/// Identity of one ordered strip of decoded rows from a decoder lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripId {
    /// Decoder lane, or `u8::MAX` for the planner's own external JPEG decode.
    pub worker: u8,
    pub epoch: u32,
    pub key: BlockKey,
    pub generation: u32,
    pub row_start: u32,
}

/// The live destination of `strip` and its exclusive end row, or `None` when
/// the strip is stale. Never allocates and never changes engine state.
fn strip_dest(
    epoch: u32,
    blocks: &mut BlockStore,
    strip: StripId,
    len: usize,
) -> Result<Option<(&mut DecodedBlock, u32)>, ExecError> {
    if strip.epoch != epoch {
        return Ok(None);
    }
    let Some(cb) = blocks
        .get_mut(&strip.key)
        .filter(|b| b.generation == strip.generation)
    else {
        return Ok(None);
    };
    let (dest, limit) = match &mut cb.state {
        BlockState::Remote {
            worker,
            dest,
            stop_row,
            ..
        } if *worker == strip.worker => (dest, *stop_row),
        BlockState::External {
            dest, ready: true, ..
        } if strip.worker == u8::MAX => {
            let height = dest.height;
            (dest, height)
        }
        _ => return Ok(None),
    };
    if dest.rows != strip.row_start {
        return Ok(None);
    }
    if len == 0 || dest.stride == 0 || !len.is_multiple_of(dest.stride) {
        return Err(ExecError::DecodeProtocol("strip is not whole rows"));
    }
    let end = u32::try_from(len / dest.stride)
        .ok()
        .and_then(|n| strip.row_start.checked_add(n))
        .filter(|&r| r <= limit)
        .ok_or(ExecError::DecodeProtocol("strip exceeds row horizon"))?;
    Ok(Some((dest, end)))
}

fn count_stale_strip(query: &mut Option<ActiveQuery>) {
    if let Some(q) = query {
        q.stats.stale_strips += 1;
    }
}

impl Engine {
    pub(super) fn external_jpeg_enabled(&self, key: BlockKey) -> bool {
        self.external_jpeg && !self.jpeg_fallback.contains(&(key.source, key.ifd))
    }

    /// Opt a Rust host into external JPEG decode. The browser ABI defaults to zune.
    pub fn set_external_jpeg(&mut self, enabled: bool) {
        self.external_jpeg = enabled;
    }

    pub fn set_bitmap_upload(&mut self, enabled: bool) {
        self.bitmap_upload = enabled;
    }

    pub fn external_pending(&self, key: BlockKey, generation: u32, epoch: u32) -> bool {
        epoch == self.epoch
            && self.blocks.get(&key).is_some_and(|cb| {
                cb.generation == generation
                    && matches!(cb.state, BlockState::External { ready: true, .. })
            })
    }

    /// Common query-level eligibility for direct native JPEG bitmap upload.
    pub(super) fn bitmap_query_slots(&self, q: &ActiveQuery) -> Option<[u8; 3]> {
        if !self.bitmap_upload || !self.residency.is_paged() {
            return None;
        }
        let run = q.phase.run()?;
        if q.output.format != PixelFormat::Rgba8
            || q.output.histogram.is_some()
            || !matches!(run.analytics, Analytics::None)
            || run.frontier.is_some()
            || !run.scenes.is_empty()
            || !matches!(run.plan.kind, PlanKind::Native)
        {
            return None;
        }
        bitmap_slots(&q.program)
    }

    /// A display-only, identity RGB tile that the host can write straight into its
    /// normalized page pool. Every use of the block must be a strip of that tile.
    /// Rechecked after the asynchronous bitmap decode, including the query identity.
    pub fn bitmap_tile(
        &self,
        query: QueryId,
        key: BlockKey,
        generation: u32,
        epoch: u32,
    ) -> Option<NativeTileSpec> {
        if !self.external_pending(key, generation, epoch) {
            return None;
        }
        let q = self.query.as_ref().filter(|q| q.id == query)?;
        let slots = self.bitmap_query_slots(q)?;
        let run = q.phase.run()?;
        let spec = self.blocks.get(&key)?.state.spec();
        let cog = self.sources.index(key.source)?;
        if spec.nodata.is_some()
            || cog.mask(key.ifd).is_some()
            || spec.samples_per_pixel() != 3
            || spec.sample_type != rg_core::SampleType::Uint8
            || !spec.encoding.is_jpeg()
        {
            return None;
        }
        let uses = run.plan.block_to_units.get(&key)?;
        let tile = run.plan.units[uses.first()?.0 as usize].native_tile()?;
        let mut row = 0;
        for id in uses {
            let pos = id.0 as usize;
            let unit = &run.plan.units[pos];
            let r = unit.output_rect;
            if !matches!(unit.kind, UnitKind::Native { tile: t, output: rg_plan::NativeOutput::Display } if t == tile)
                || !matches!(
                    run.units.state(pos),
                    UnitState::Admitted | UnitState::Eligible
                )
                || r.y0 != row
                || r.x0 != 0
                || r.x1 != tile.valid_rect.width()
                || unit.deps.len() != 3
                || !slots.iter().enumerate().all(|(channel, slot)| {
                    unit.deps.iter().any(|d| {
                        d.input_idx == *slot
                            && usize::from(d.band_offset) == channel
                            && d.block == key
                            && d.tile_x_off == 0
                            && d.row_start == r.y0
                            && d.row_end == r.y1
                    })
                })
            {
                return None;
            }
            row = r.y1;
        }
        (row == tile.valid_rect.height()
            && tile.valid_rect.width() <= spec.width
            && row <= spec.height)
            .then_some(tile)
    }

    /// Commit only after a synchronous successful GPU write. No decoded block is
    /// published to CPU consumers. A later CPU query can re-admit the source.
    pub fn finish_bitmap(
        &mut self,
        query: QueryId,
        key: BlockKey,
        generation: u32,
        epoch: u32,
    ) -> bool {
        let Some(tile) = self.bitmap_tile(query, key, generation, epoch) else {
            return false;
        };
        let q = self.query.as_mut().unwrap();
        let run = q.phase.run_mut().unwrap();
        for id in &run.plan.block_to_units[&key] {
            let pos = id.0 as usize;
            if run.units.state(pos) == UnitState::Eligible {
                run.units.transition(pos, UnitState::Admitted);
            }
            run.units.transition(pos, UnitState::Done);
            q.stats.units_emitted += 1;
        }
        if run.units.none_live() {
            q.largest_admitted_output = 0;
        }
        if q.stats.first_emit_at_block_bytes.is_none() {
            q.stats.first_emit_at_block_bytes = Some(q.stats.bytes_ingested_blocks);
            q.stats.timeline.first_emit_ms = Self::since(self.clock_ms, q.submitted_ms);
        }
        q.stats.decode_paths.native_jpeg += 1;
        self.native_stats.strips += 1;
        self.native_stats.rows += u64::from(tile.valid_rect.height());
        self.residency
            .observe_strip(query, tile.tile_id, 0, tile.valid_rect.height(), None);
        self.stamp_coarse_coverage();
        self.drop_if(&key, |_| true);
        true
    }

    pub fn remote_response(&mut self, id: FetchId, meta: &ResponseMeta) -> Result<(), ExecError> {
        if self.decode_pool.is_active(id) {
            self.response_begin(id, meta)?;
        }
        Ok(())
    }
    /// Accept an ordered slice from a remote worker's credited transfer slab.
    /// Only a validated response and its original live generation can fill a reservation.
    #[allow(clippy::too_many_arguments)]
    pub fn remote_tee(
        &mut self,
        worker: u8,
        epoch: u32,
        fetch: FetchId,
        key: BlockKey,
        generation: u32,
        at: usize,
        bytes: &[u8],
    ) -> bool {
        if epoch != self.epoch || bytes.len() > self.decode_pool.slab_bytes
            || !self.fetches.get(&fetch).is_some_and(|f| f.phase == rg_transport::FetchPhase::Streaming)
            || !self.blocks.get(&key).is_some_and(|b| b.generation == generation
                && matches!(b.state, BlockState::Remote { worker: w, fetch: f, .. } if w == worker && f == fetch)) {
            return false;
        }
        let store = &mut self.prefetch.store;
        let revision = store.epoch(key.source);
        let Some(e) = store.entry_mut(&key) else {
            return false;
        };
        if e.origin != CompressedOrigin::Tee
            || e.producer != Some(fetch)
            || e.validator_epoch != revision
            || at != e.bytes.len()
            || bytes.len() > (e.block.len as usize).saturating_sub(at)
        {
            return false;
        }
        e.bytes_mut().extend_from_slice(bytes);
        true
    }

    pub fn remote_progress(&mut self, id: FetchId, cursor: u64) -> Result<(), ExecError> {
        if !self.decode_pool.is_active(id) {
            return Ok(());
        }
        let a = self
            .fetches
            .advance(id, cursor)
            .map_err(|e| ExecError::RangeContract(id, e.0))?;
        self.network.ingest_count(id, a.received);
        if let Some(q) = self.query.as_mut() {
            q.stats.bytes_ingested_blocks += a.foreground;
        }
        self.release_remote_prefix(id);
        Ok(())
    }

    // Progress can overtake the last rows in a shared prefix. Keep its
    // ownership until every decoder in that prefix has delivered its terminal.
    fn release_remote_prefix(&mut self, id: FetchId) {
        let Some(f) = self.fetches.get(&id) else {
            return;
        };
        let Some(FetchOwner::SharedUntil(end)) = f.owner() else {
            return;
        };
        if !f.pending_shares().any(|s| s.block.offset < end)
            && self.fetches.release_shared_if_reached(id)
        {
            self.reconcile_ranges();
        }
    }

    /// Validate an ordered strip and lend the destination rows it must fill.
    /// `None` is a late, repeated, or out-of-order strip: its host still owns
    /// the transfer slab and can immediately return the credit.
    ///
    /// The rows are not visible to any consumer until [`Engine::commit_rows`]
    /// revalidates the same strip. This call never allocates, so a host that
    /// writes the rows before its next engine call writes into stable memory.
    pub fn reserve_rows(
        &mut self,
        strip: StripId,
        len: usize,
    ) -> Result<Option<&mut [u8]>, ExecError> {
        self.strip_reservation = None;
        let Some((dest, end)) = strip_dest(self.epoch, &mut self.blocks, strip, len)? else {
            count_stale_strip(&mut self.query);
            return Ok(None);
        };
        self.strip_reservation = Some((strip, len));
        let stride = dest.stride;
        Ok(Some(
            &mut dest.buf[strip.row_start as usize * stride..end as usize * stride],
        ))
    }

    /// Discard any pending strip reservation without publishing rows.
    pub fn clear_strip_reservation(&mut self) {
        self.strip_reservation = None;
    }

    /// Publish the rows written into the latest reservation. Every identity,
    /// ordering and bounds check of [`Engine::reserve_rows`] is repeated against
    /// live state, so a reservation cannot outlive its block generation.
    pub fn commit_rows(&mut self, strip: StripId, len: usize) -> Result<bool, ExecError> {
        if self.strip_reservation.take() != Some((strip, len)) {
            return Err(ExecError::DecodeProtocol(
                "strip commit without its reservation",
            ));
        }
        let Some((dest, end)) = strip_dest(self.epoch, &mut self.blocks, strip, len)? else {
            count_stale_strip(&mut self.query);
            return Ok(false);
        };
        dest.rows = end;
        self.notify_watermark_advanced(strip.key);
        Ok(true)
    }

    /// Copying form of [`Engine::reserve_rows`] and [`Engine::commit_rows`].
    pub fn ingest_rows(
        &mut self,
        worker: u8,
        epoch: u32,
        key: BlockKey,
        generation: u32,
        row_start: u32,
        bytes: &[u8],
    ) -> Result<bool, ExecError> {
        let strip = StripId {
            worker,
            epoch,
            key,
            generation,
            row_start,
        };
        let Some(rows) = self.reserve_rows(strip, bytes.len())? else {
            return Ok(false);
        };
        rows.copy_from_slice(bytes);
        self.commit_rows(strip, bytes.len())
    }

    pub fn remote_cancelled(&mut self, worker: u8, epoch: u32, id: FetchId, _freed: u64) {
        // The acknowledgement's identity authorizes release, never an untrusted byte count.
        self.decode_pool.acknowledge(worker, epoch, id);
    }

    pub fn remote_block_event(
        &mut self,
        worker: u8,
        epoch: u32,
        key: BlockKey,
        generation: u32,
        end: BlockEnd,
    ) -> Result<bool, ExecError> {
        if epoch != self.epoch {
            return Ok(false);
        }
        let Some(cb) = self.blocks.get(&key).filter(|b| b.generation == generation) else {
            return Ok(false);
        };
        let (fetch, dest, horizon) = match &cb.state {
            BlockState::Remote {
                worker: w,
                fetch,
                dest,
                stop_row,
                ..
            } if *w == worker => (Some(*fetch), dest, *stop_row),
            BlockState::External {
                dest, ready: true, ..
            } if worker == u8::MAX => (None, dest, dest.height),
            _ => return Ok(false),
        };
        let stopped = matches!(end, BlockEnd::Stopped { .. });
        match end {
            BlockEnd::NeedsLocal => {
                let Some(id) = fetch else {
                    return Err(ExecError::DecodeProtocol("expected worker block"));
                };
                self.decode_pool.release_block(id, key, generation);
                self.fetches.abandon(key, generation);
                if self
                    .fetches
                    .get(&id)
                    .is_some_and(|f| f.pending_shares().next().is_none() && f.cursor < f.range.end)
                {
                    self.discard_fetch(id, true);
                }
                self.replay_block(key, Feed::LocalOnly)?;
                return Ok(true);
            }
            BlockEnd::Failed => {
                if let Some(id) = fetch {
                    if self.fetches.get(&id).is_some_and(|f| !f.is_background())
                        && let Some(q) = self.query.as_mut()
                    {
                        q.fail(ExecError::Format(FormatError::FailedBlock));
                    }
                    self.discard_fetch(id, true);
                } else {
                    self.external_failed(key, generation)?;
                }
                return Ok(true);
            }
            BlockEnd::Settled { rows } if rows == dest.height && rows == dest.rows => {}
            BlockEnd::Stopped { rows } if rows == dest.rows && rows < dest.height => {}
            _ => {
                return Err(ExecError::DecodeProtocol(
                    "terminal watermark disagrees with strips",
                ));
            }
        }
        if let Some(id) = fetch {
            self.decode_pool.release_block(id, key, generation);
            if let Some(f) = self.fetches.get(&id)
                && (!stopped || f.cursor >= f.range.end)
                && let Some(index) = f.shares().iter().position(|s| {
                    s.block.key == key && s.sink == rg_transport::ShareSink::Decoder(generation)
                })
            {
                self.fetches.mark_share_delivered(id, index);
            }
        }
        // An extend crossed the terminal event on the opposite FIFO. Replay
        // from the first byte under a fresh generation to meet the new horizon.
        let replay = stopped && horizon > dest.rows;
        let mut cb = self.blocks.remove(&key).unwrap();
        let before = cb.state.allocated_bytes();
        if cb.state.spec().encoding.is_jpeg()
            && let Some(q) = self.reader(&key)
        {
            if matches!(
                cb.state,
                BlockState::Remote {
                    native_jpeg: false,
                    ..
                }
            ) {
                q.stats.decode_paths.zune_jpeg += 1;
            } else {
                q.stats.decode_paths.native_jpeg += 1;
            }
        }
        let dest = match cb.state {
            BlockState::Remote { dest, .. } | BlockState::External { dest, .. } => dest,
            _ => unreachable!(),
        };
        self.arena.release(before - dest.buf.len());
        let extent = BlockExtent::of(&dest);
        if !replay {
            self.record_block_extent(key, &dest, extent);
        }
        cb.state = BlockState::Settled {
            allocated_bytes: dest.buf.len(),
            block: dest,
            extent,
        };
        self.blocks.insert(key, cb);
        if stopped {
            self.retire_stopped_block(key, generation);
        }
        if replay {
            if let Some(q) = self.query.as_mut() {
                q.stats.early_stop.partial_refetches += 1;
            }
            self.replay_block(key, Feed::Single)?;
        }
        if let Some(id) = fetch {
            self.release_remote_prefix(id);
        }
        self.notify_watermark_advanced(key);
        Ok(true)
    }

    /// Worker memory is gone. Reissue incomplete blocks with fresh generations
    /// and reuse the planner's already charged destination buffers.
    pub fn decoder_lost(&mut self, worker: u8) {
        let (ids, released) = self.decode_pool.lost(worker);
        self.arena.set_budget(self.arena.budget() + released);
        self.pending_actions.retain(|a| {
            !matches!(
                a,
                Action::DecodeFetch { worker: w, .. } | Action::ExtendDecode { worker: w, .. }
                    if *w == worker
            )
        });
        for id in ids {
            self.network.end(id, false);
            if let Some(fetch) = self.fetches.remove(&id) {
                self.producer_ended(id, &fetch, false);
            }
            self.pending_actions.retain(|a| {
                !matches!(
                    a,
                    Action::DecodeFetch { id: i, .. } | Action::Cancel { id: i } if *i == id
                )
            });
            let keys: Vec<_> = self
                .blocks
                .iter()
                .filter_map(|(k, b)| {
                    matches!(b.state,BlockState::Remote{fetch,..} if fetch==id).then_some(*k)
                })
                .collect();
            for key in keys {
                if let Err(e) = self.replay_block(key, Feed::Single)
                    && let Some(q) = self.query.as_mut()
                {
                    q.fail(e);
                }
            }
        }
        self.assert_arena_accounting();
    }

    fn replay_block(&mut self, key: BlockKey, feed: Feed) -> Result<(), ExecError> {
        let Some(run) = self.query.as_mut().and_then(|q| q.phase.run_mut()) else {
            self.forget_block(key);
            return Ok(());
        };
        let Some(pb) = run.plan.blocks.get(&key) else {
            self.forget_block(key);
            return Ok(());
        };
        for &pos in &pb.use_positions {
            run.units.wait_for_replay(pos);
        }
        let block = CoalescedBlock {
            object: pb.object,
            key,
            offset: pb.offset,
            len: pb.compressed_len,
        };
        let stop = self.cfg.early_stop.then_some(pb.needed_rows);
        let mut cb = self.blocks.remove(&key).unwrap();
        let bytes = cb.state.allocated_bytes();
        let dest = match cb.state {
            BlockState::Remote { dest, .. } | BlockState::Settled { block: dest, .. } => dest,
            _ => unreachable!(),
        };
        let tables = self
            .sources
            .index(key.source)
            .and_then(|i| i.jpeg_tables(key.ifd));
        let decoder = StreamBlockDecoder::with_buffer_and_jpeg_tables(dest.spec, dest.buf, tables)
            .inspect_err(|_| self.arena.release(bytes))?
            .with_stop_row(stop);
        cb.state = BlockState::Decoding {
            decoder,
            allocated_bytes: bytes,
            feed,
        };
        self.decoder_generation += 1;
        cb.generation = self.decoder_generation;
        cb.bytes_seen = 0;
        self.blocks.insert(key, cb);
        if let Some(q) = self.query.as_mut() {
            q.stats.blocks_fetched += 1;
        }
        self.planned_ranges.push_front(CoalescedRange {
            object: block.object,
            source: key.source,
            start: block.offset,
            end: block.offset + u64::from(block.len),
            blocks: vec![block],
        });
        Ok(())
    }

    pub(super) fn prepare_external(&mut self, fetch: &Fetch) {
        if !self.external_jpeg {
            return;
        }
        for s in fetch.shares() {
            let key = s.block.key;
            let Some(cb) = self.blocks.get(&key) else {
                continue;
            };
            let spec = cb.state.spec();
            if !spec.host_jpeg_samples()
                || cb.bytes_seen != 0
                || !self.external_jpeg_enabled(key)
                || !spec.encoding.is_jpeg()
                || !matches!(
                    cb.state,
                    BlockState::Decoding {
                        feed: Feed::Single,
                        ..
                    }
                )
            {
                continue;
            }
            let len = s.block.len as usize;
            let table = self
                .sources
                .index(key.source)
                .and_then(|i| i.jpeg_tables(key.ifd))
                .map_or(0, |t| t.len());
            // Charge the retained stream, spliced transfer and zune fallback
            // up front, using the same codec envelope as a worker.
            let descriptor = rg_decode::BlockDescriptor {
                key,
                generation: cb.generation,
                offset: s.block.offset,
                len: s.block.len,
                stop_row: None,
                spec,
                sink_mode: rg_format::SinkMode::Full,
                tee: false,
                jpeg_path: rg_decode::JpegPath::Native,
            };
            let Some(extra) = descriptor
                .footprint_with_tables(table)
                .and_then(|n| n.checked_sub(cb.state.allocated_bytes()))
            else {
                continue;
            };
            let headroom = self.query.as_ref().map_or(0, |q| q.largest_admitted_output);
            if extra > self.arena.free().saturating_sub(headroom) {
                continue;
            }
            let mut cb = self.blocks.remove(&key).unwrap();
            let BlockState::Decoding { decoder, .. } = cb.state else {
                unreachable!()
            };
            cb.state = BlockState::External {
                dest: DecodedBlock {
                    spec,
                    buf: decoder.into_buffer(),
                    stride: spec.row_stride_bytes().unwrap(),
                    height: spec.height,
                    rows: 0,
                },
                compressed: Vec::with_capacity(len),
                ready: false,
                extra,
            };
            self.arena.charge(extra);
            self.blocks.insert(key, cb);
        }
    }

    /// The active query, if a unit of it reads `key`: a decode can outlive the query it was for,
    /// or every unit that wanted it.
    pub(super) fn reader(&mut self, key: &BlockKey) -> Option<&mut ActiveQuery> {
        self.query
            .as_mut()
            .filter(|q| crate::blocks::share_is_live(q.phase.run(), key))
    }

    /// Re-decode the retained JPEG with zune if the external implementation fails.
    pub fn external_failed(&mut self, key: BlockKey, generation: u32) -> Result<(), ExecError> {
        if let Some(cb) = self
            .blocks
            .get_mut(&key)
            .filter(|cb| cb.generation == generation)
            && let BlockState::Remote { native_jpeg, .. } = &mut cb.state
        {
            if std::mem::take(native_jpeg) {
                self.jpeg_fallback.insert((key.source, key.ifd));
                if let Some(q) = self.reader(&key) {
                    q.stats.decode_paths.native_fallbacks += 1;
                }
            }
            return Ok(());
        }
        if !self.blocks.get(&key).is_some_and(|cb| {
            cb.generation == generation
                && matches!(cb.state, BlockState::External { ready: true, .. })
        }) {
            return Ok(());
        }
        let mut cb = self.blocks.remove(&key).unwrap();
        let BlockState::External {
            dest,
            compressed,
            extra,
            ..
        } = cb.state
        else {
            unreachable!()
        };
        self.jpeg_fallback.insert((key.source, key.ifd));
        if let Some(q) = self.reader(&key) {
            q.stats.decode_paths.native_fallbacks += 1;
        }
        let allocated_bytes = dest.buf.len();
        let tables = self
            .sources
            .index(key.source)
            .and_then(|i| i.jpeg_tables(key.ifd));
        let result = (|| {
            let mut decoder =
                StreamBlockDecoder::with_buffer_and_jpeg_tables(dest.spec, dest.buf, tables)?;
            decoder.push_bytes(&compressed)?;
            decoder.finish()
        })();
        drop(compressed);
        self.arena.release(extra);
        match result {
            Ok(block) => {
                if let Some(q) = self.reader(&key) {
                    q.stats.decode_paths.zune_jpeg += 1;
                }
                let extent = BlockExtent::of(&block);
                self.record_block_extent(key, &block, extent);
                cb.state = BlockState::Settled {
                    block,
                    extent,
                    allocated_bytes,
                };
                self.blocks.insert(key, cb);
                self.notify_watermark_advanced(key);
                Ok(())
            }
            Err(e) => {
                self.arena.release(allocated_bytes);
                // The tile can outlive its query: a replacement that never reads it, or whose
                // units on it are all done or hidden, goes on.
                let wanted = self.remaining_uses(&key) > 0 || self.pins(&key) > 0;
                let Some(q) = self.query.as_mut().filter(|_| wanted) else {
                    return Ok(());
                };
                q.fail(ExecError::Format(e));
                Err(ExecError::Format(FormatError::FailedBlock))
            }
        }
    }
}
