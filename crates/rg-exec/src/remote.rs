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

impl Engine {
    pub(super) fn external_jpeg_enabled(&self, key: BlockKey) -> bool {
        self.external_jpeg && !self.jpeg_fallback.contains(&(key.source, key.ifd))
    }

    /// Opt a Rust host into external JPEG decode. The browser ABI defaults to zune.
    pub fn set_external_jpeg(&mut self, enabled: bool) {
        self.external_jpeg = enabled;
    }

    pub fn external_pending(&self, key: BlockKey, generation: u32, epoch: u32) -> bool {
        epoch == self.epoch
            && self.blocks.get(&key).is_some_and(|cb| {
                cb.generation == generation
                    && matches!(cb.state, BlockState::External { ready: true, .. })
            })
    }

    pub fn remote_response(&mut self, id: FetchId, meta: &ResponseMeta) -> Result<(), ExecError> {
        if self.decode_pool.is_active(id) {
            self.response_begin(id, meta)?;
        }
        Ok(())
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

    /// Returns false for a late, repeated, or out-of-order strip. Its host still
    /// owns the transfer slab and can immediately return the credit.
    pub fn ingest_rows(
        &mut self,
        worker: u8,
        epoch: u32,
        key: BlockKey,
        generation: u32,
        row_start: u32,
        bytes: &[u8],
    ) -> Result<bool, ExecError> {
        let mut stale = || {
            if let Some(q) = self.query.as_mut() {
                q.stats.stale_strips += 1;
            }
            Ok(false)
        };
        if epoch != self.epoch {
            return stale();
        }
        let Some(cb) = self
            .blocks
            .get_mut(&key)
            .filter(|b| b.generation == generation)
        else {
            return stale();
        };
        let (dest, limit) = match &mut cb.state {
            BlockState::Remote {
                worker: w,
                dest,
                stop_row,
                ..
            } if *w == worker => (dest, *stop_row),
            BlockState::External {
                dest, ready: true, ..
            } if worker == u8::MAX => {
                let h = dest.height;
                (dest, h)
            }
            _ => return stale(),
        };
        if dest.rows != row_start {
            return stale();
        }
        if bytes.is_empty() || dest.stride == 0 || !bytes.len().is_multiple_of(dest.stride) {
            return Err(ExecError::DecodeProtocol("strip is not whole rows"));
        }
        let rows = u32::try_from(bytes.len() / dest.stride)
            .ok()
            .and_then(|n| row_start.checked_add(n))
            .filter(|&r| r <= limit)
            .ok_or(ExecError::DecodeProtocol("strip exceeds row horizon"))?;
        let start = row_start as usize * dest.stride;
        dest.buf[start..rows as usize * dest.stride].copy_from_slice(bytes);
        dest.rows = rows;
        self.notify_watermark_advanced(key);
        Ok(true)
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
        if cb.state.spec().compression == cogzilla_codec::Compression::Jpeg
            && let Some(q) = self.query.as_mut()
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
            self.fetches.remove(&id);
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
            .and_then(|i| i.ifds.get(key.ifd as usize))
            .and_then(|i| i.jpeg_tables.as_deref());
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
            if !matches!(
                (spec.samples_per_pixel, spec.photometric),
                (1, 0 | 1) | (3, 2 | 6)
            ) || !self.external_jpeg_enabled(key)
                || spec.compression != cogzilla_codec::Compression::Jpeg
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
                .and_then(|i| i.ifds.get(key.ifd as usize))
                .and_then(|i| i.jpeg_tables.as_ref())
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
                if let Some(q) = self.query.as_mut() {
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
        if let Some(q) = self.query.as_mut() {
            q.stats.decode_paths.native_fallbacks += 1;
        }
        let allocated_bytes = dest.buf.len();
        let tables = self
            .sources
            .index(key.source)
            .and_then(|i| i.ifds.get(key.ifd as usize))
            .and_then(|i| i.jpeg_tables.as_deref());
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
                if let Some(q) = self.query.as_mut() {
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
                if let Some(q) = self.query.as_mut() {
                    q.fail(ExecError::Format(e));
                }
                Err(ExecError::Format(FormatError::FailedBlock))
            }
        }
    }
}
