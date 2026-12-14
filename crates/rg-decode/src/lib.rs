//! Sans-IO remote TIFF block decoding. The host supplies response headers and
//! chunks, copies complete strips into transfer slabs, and acknowledges rows.
//! Decoders consume each chunk in place. A single 64 KiB staging buffer holds
//! only the suffix of a chunk that is waiting for slab credit, for every fetch
//! on this worker, even when that chunk requires many windows of output.
mod descriptor;
pub use descriptor::*;

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;

use rg_core::{BlockKey, FetchId, SourceId};
use rg_format::{BlockSpec, FormatError, StreamBlockDecoder, jpeg_fits_worker, splice_jpeg_tables};
use rg_transport::{
    BlockSlice, CoalescedBlock, DrainPolicy, Fetch, FetchOwner, FetchPhase, FetchTable,
    RangeContract, ResponseMeta,
};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockEnd {
    Settled {
        rows: u32,
    },
    Stopped {
        rows: u32,
    },
    Failed,
    /// A valid Zstd frame requires more window memory than this reservation.
    NeedsLocal,
}

#[derive(Debug)]
pub enum Event<'a> {
    Strip {
        fetch: FetchId,
        key: BlockKey,
        generation: u32,
        rows: Range<u32>,
        bytes: &'a [u8],
    },
    External {
        fetch: FetchId,
        key: BlockKey,
        generation: u32,
        spliced: Vec<u8>,
        spec: BlockSpec,
    },
    Block {
        fetch: FetchId,
        key: BlockKey,
        generation: u32,
        kind: BlockEnd,
    },
    Progress {
        fetch: FetchId,
        cursor: u64,
    },
}

#[derive(Debug, Error)]
pub enum DecodeError {
    #[error("row or input staging credit exhausted; retry the same chunk after exporting rows")]
    WouldOverrun,
    #[error("input chunk exceeds the worker staging slab")]
    ChunkTooLarge,
    #[error("unknown or inactive remote fetch")]
    Inactive,
    #[error("range contract: {0}")]
    Range(RangeContract),
    #[error("external result does not match the pending block")]
    External,
    #[error(transparent)]
    Format(#[from] FormatError),
}

/// Lifecycle of a native-JPEG tile handed to the host decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExternalState {
    /// Compressed bytes are still arriving; a failed or truncated body fails it.
    Receiving,
    /// Every byte arrived; waiting to be sent to the host. Survives fetch end.
    Ready,
    /// The host owns the decode; only its result (or fallback) settles the slot.
    Sent,
}

enum Body {
    Pending,
    Codec(Box<StreamBlockDecoder>),
    // Compressed bytes remain available until native decode succeeds or falls back.
    External { tile: Vec<u8>, state: ExternalState },
    Pixels(Vec<u8>),
}

impl Body {
    /// Still waiting for bytes from the network: the only state a failed or
    /// truncated fetch can fail.
    fn receiving(&self) -> bool {
        match self {
            Body::Pending | Body::Codec(_) => true,
            Body::External { state, .. } => *state == ExternalState::Receiving,
            Body::Pixels(_) => false,
        }
    }
}

type SlotId = (BlockKey, u32);
struct Slot {
    fetch: FetchId,
    desc: BlockDescriptor,
    body: Body,
    exported: u32,
    stride: usize,
    end: Option<BlockEnd>,
    charge: usize,
}

impl Slot {
    fn watermark(&self) -> u32 {
        match &self.body {
            Body::Pending | Body::External { .. } => 0,
            Body::Codec(codec) => codec.watermark(),
            Body::Pixels(_) => self.desc.spec.height,
        }
    }

    fn blocks_ingest(&self) -> bool {
        // Queue the early-stop terminal before accepting more of this block's
        // bytes. A withheld slab must not move the cancellation cursor.
        matches!(self.end, Some(BlockEnd::Stopped { .. }))
            || (self.end.is_none()
                && matches!(&self.body, Body::Codec(codec) if codec.window_full()))
    }

    fn activate(
        &mut self,
        tables: &BTreeMap<(SourceId, u16), Box<[u8]>>,
    ) -> Result<(), FormatError> {
        debug_assert!(matches!(self.body, Body::Pending));
        if self.desc.jpeg_path == JpegPath::Native {
            let mut tile = Vec::new();
            tile.try_reserve_exact(self.desc.len as usize)
                .map_err(|_| FormatError::BlockTooLarge)?;
            self.body = Body::External {
                tile,
                state: ExternalState::Receiving,
            };
        } else {
            let tbl = tables
                .get(&(self.desc.key.source, self.desc.key.ifd))
                .map(AsRef::as_ref);
            let mut d = StreamBlockDecoder::with_mode(
                self.desc.spec,
                Vec::new(),
                tbl,
                self.desc.sink_mode,
            )?
            .with_stop_row(self.desc.stop_row);
            d.bound_jpeg_scratch();
            d.set_zstd_window_limit(self.desc.zstd_window() as u64);
            if d.is_stopped() {
                self.end = Some(BlockEnd::Stopped { rows: 0 });
            }
            self.body = Body::Codec(Box::new(d));
        }
        Ok(())
    }

    /// Return consumed input and whether this slice is drained. A codec may
    /// still hold regenerated output even after consuming all its input.
    fn push(&mut self, input: &[u8], last: bool) -> Result<(usize, bool), FormatError> {
        if self.end.is_some() {
            return Ok((input.len(), true));
        }
        match &mut self.body {
            Body::Pending => unreachable!("slot activated before push"),
            Body::Codec(codec) => {
                let n = codec.push_partial_chunk(input, last)?;
                if codec.is_stopped() {
                    self.end = Some(BlockEnd::Stopped {
                        rows: codec.watermark(),
                    });
                    return Ok((input.len(), true));
                }
                let done = n == input.len() && !codec.window_full();
                if last && done {
                    codec.finish_in_place()?;
                    self.end = Some(BlockEnd::Settled {
                        rows: codec.watermark(),
                    });
                }
                Ok((n, done))
            }
            Body::External { tile, state } => {
                tile.extend_from_slice(input);
                if last && *state == ExternalState::Receiving {
                    *state = ExternalState::Ready;
                }
                Ok((input.len(), true))
            }
            Body::Pixels(_) => Ok((input.len(), true)),
        }
    }
}

struct Request {
    charge: usize,
    reserved_overlap: usize,
    active_charge: usize,
    validator: Option<String>,
    ended: bool,
    progress: Option<u64>,
}

struct Staged {
    fetch: FetchId,
    slices: VecDeque<BlockSlice>,
}

/// Feed queued slices of `input` to their decoders. Returns false when the
/// front slice is waiting for slab credit or for a non-overlapping active block
/// to retire, leaving it and its successors queued.
fn drain(
    staged: &mut Staged,
    input: &[u8],
    transport: &mut FetchTable,
    requests: &mut BTreeMap<FetchId, Request>,
    slots: &mut BTreeMap<SlotId, Slot>,
    tables: &BTreeMap<(SourceId, u16), Box<[u8]>>,
) -> bool {
    while let Some(s) = staged.slices.front_mut() {
        let rg_transport::ShareSink::Decoder(generation) =
            transport[&staged.fetch].shares()[s.share].sink
        else {
            unreachable!("worker streams have a decoder")
        };
        let slot_id = (s.key, generation);
        if let Some(slot) = slots.get(&slot_id)
            && slot.end.is_none()
            && matches!(slot.body, Body::Pending)
        {
            let fetch_id = slot.fetch;
            let footprint = slot.charge;
            let desc = slot.desc;
            let req = &requests[&fetch_id];
            // Only activate alongside blocks whose byte intervals overlap `desc`
            // (by Helly's theorem on 1D intervals, any clique of active blocks fits
            // inside `max_overlap_footprint` even as other blocks retire).
            let can_activate = req
                .active_charge
                .checked_add(footprint)
                .is_some_and(|n| n <= req.reserved_overlap)
                && (req.active_charge == 0
                    || slots.values().all(|other| {
                        other.fetch != fetch_id
                            || matches!(other.body, Body::Pending)
                            || other.desc.overlaps(&desc)
                    }));
            if !can_activate {
                return false;
            }
            let slot = slots.get_mut(&slot_id).unwrap();
            if slot.activate(tables).is_err() {
                slot.end = Some(BlockEnd::Failed);
            } else {
                requests.get_mut(&fetch_id).unwrap().active_charge += footprint;
            }
        }
        if let Some(slot) = slots.get_mut(&slot_id) {
            match slot.push(&input[s.range.clone()], s.completes_block) {
                Ok((_, true)) => {}
                Ok((n, false)) => {
                    s.range.start += n;
                    return false;
                }
                Err(error) => {
                    let exceeds_credit = matches!(error, FormatError::JpegNeedsLocal)
                        || error
                            .exceeded_zstd_window()
                            .is_some_and(|(_, limit)| limit == slot.desc.zstd_window() as u64);
                    slot.end = Some(if exceeds_credit {
                        BlockEnd::NeedsLocal
                    } else {
                        BlockEnd::Failed
                    });
                }
            }
        }
        if s.finishes_share {
            transport.mark_share_delivered(staged.fetch, s.share);
        }
        staged.slices.pop_front();
    }
    true
}

pub struct DecodeWorker {
    epoch: Option<u32>,
    budget: usize,
    max_window_rows: u32,
    reserved: usize,
    transport: FetchTable,
    requests: BTreeMap<FetchId, Request>,
    slots: BTreeMap<SlotId, Slot>,
    tables: BTreeMap<(SourceId, u16), Box<[u8]>>,
    staging: Vec<u8>,
    staged: Option<Staged>,
}

impl Default for DecodeWorker {
    fn default() -> Self {
        Self::with_budget(usize::MAX)
    }
}

impl DecodeWorker {
    /// The caller separately owns transfer slabs. `budget` includes compressed
    /// input staging, stored tables and all active block reservations.
    pub fn with_budget(budget: usize) -> Self {
        Self {
            epoch: None,
            budget,
            max_window_rows: u16::MAX.into(),
            reserved: 0,
            transport: FetchTable::default(),
            requests: BTreeMap::new(),
            slots: BTreeMap::new(),
            tables: BTreeMap::new(),
            staging: Vec::new(),
            staged: None,
        }
    }

    /// Largest row ring negotiated in the worker handshake (zero permits full sinks only).
    pub fn with_window_limit(mut self, rows: u16) -> Self {
        self.max_window_rows = rows.into();
        self
    }

    pub fn register_tables(
        &mut self,
        source: SourceId,
        ifd: u16,
        bytes: Vec<u8>,
    ) -> Result<(), DescError> {
        let key = (source, ifd);
        if let Some(prev) = self.tables.get(&key) {
            return if prev.as_ref() == bytes {
                Ok(())
            } else {
                Err(DescError("table changed without reset"))
            };
        }
        let charge = table_overhead(bytes.len()).ok_or(DescError("worker table budget"))?;
        if self
            .used()
            .checked_add(charge)
            .is_none_or(|n| n > self.budget)
        {
            return Err(DescError("worker table budget"));
        }
        self.tables.insert(key, bytes.into_boxed_slice());
        Ok(())
    }

    pub fn table_bytes(&self) -> usize {
        self.tables
            .values()
            .map(|t| table_overhead(t.len()).expect("validated table size"))
            .sum()
    }
    /// Transient block reservations plus request metadata retained through EOF.
    pub fn reserved(&self) -> usize {
        self.reserved
    }
    pub fn used(&self) -> usize {
        self.reserved + self.table_bytes() + self.staging.capacity()
    }
    pub fn has_fetch(&self, id: FetchId) -> bool {
        self.requests.contains_key(&id)
    }

    /// A stale reset cannot discard a newer epoch. Slab ownership lives in the host.
    pub fn reset(&mut self, epoch: u32) {
        if self.epoch.is_some_and(|current| epoch < current) {
            return;
        }
        self.transport = FetchTable::default();
        self.requests.clear();
        self.slots.clear();
        self.staged = None;
        // Tables are immutable for a source/IFD and installed once per worker lifetime.
        self.reserved = 0;
        self.epoch = Some(epoch);
    }

    pub fn begin_fetch(&mut self, blob: &[u8]) -> Result<FetchId, DescError> {
        let count = FetchDescriptor::record_count(blob)?;
        let request_charge = fetch_overhead(count).ok_or(DescError("request size overflow"))?;
        let available = self
            .budget
            .saturating_sub(self.used() - self.staging.capacity())
            .saturating_sub(STAGING_BYTES);
        if request_charge > available {
            return Err(DescError("worker request budget"));
        }
        let desc = FetchDescriptor::decode(blob)?;
        if self.epoch.is_some_and(|epoch| epoch != desc.epoch) || self.has_fetch(desc.fetch) {
            return Err(DescError("epoch or repeated fetch"));
        }
        let mut slots = BTreeMap::new();
        let mut blocks = Vec::with_capacity(desc.blocks.len());
        for b in desc.blocks {
            if matches!(b.sink_mode, rg_format::SinkMode::Window {rows} if rows > self.max_window_rows)
            {
                return Err(DescError("row window exceeds negotiated size"));
            }
            let id = (b.key, b.generation);
            if self.slots.contains_key(&id) {
                return Err(DescError("block already assigned"));
            }
            let tables = self
                .tables
                .get(&(b.key.source, b.key.ifd))
                .map(AsRef::as_ref);
            let bytes = b
                .footprint_with_tables(tables.map_or(0, <[u8]>::len))
                .ok_or(DescError("block size overflow"))?;
            let mut end = None;
            if b.jpeg_path != JpegPath::Native {
                StreamBlockDecoder::validate_mode(b.spec, b.sink_mode)
                    .map_err(|_| DescError("unsupported block decoder"))?;
                if !b.spec.packed_mask()
                    && b.spec.compression != cogzilla_codec::Compression::Jpeg
                    && b.stop_row == Some(0)
                {
                    end = Some(BlockEnd::Stopped { rows: 0 });
                }
            }
            blocks.push(CoalescedBlock {
                object: rg_core::ObjectId::ROOT,
                key: b.key,
                offset: b.offset,
                len: b.len,
            });
            slots.insert(
                id,
                Slot {
                    fetch: desc.fetch,
                    desc: b,
                    body: Body::Pending,
                    exported: 0,
                    stride: b.spec.row_stride_bytes().expect("validated stride"),
                    end,
                    charge: bytes,
                },
            );
        }
        let reserved_overlap = max_overlap_footprint(
            slots
                .values()
                .map(|s| (s.desc.offset, s.desc.len, s.charge)),
        )
        .ok_or(DescError("span size overflow"))?;
        let charge = request_charge
            .checked_add(reserved_overlap)
            .ok_or(DescError("span size overflow"))?;
        if charge > available {
            return Err(DescError("worker block budget"));
        }
        if self.staging.capacity() == 0 {
            self.staging
                .try_reserve_exact(STAGING_BYTES)
                .map_err(|_| DescError("input staging allocation"))?;
        }
        blocks.sort_by_key(|b| (b.offset, b.len));
        let fetch = Fetch::blocks(
            desc.source,
            desc.start..desc.end,
            blocks,
            FetchOwner::Foreground,
            DrainPolicy::default(),
        );
        // Descriptor validation guarantees one slot generation for each block key.
        let fetch = fetch
            .with_generations(|&key| slots.range((key, 0)..=(key, u32::MAX)).next().unwrap().0.1);
        self.transport.insert(desc.fetch, fetch.issued());
        self.requests.insert(
            desc.fetch,
            Request {
                charge: request_charge,
                reserved_overlap,
                active_charge: 0,
                validator: desc.validator,
                ended: false,
                progress: None,
            },
        );
        self.slots.append(&mut slots);
        self.reserved += charge;
        self.epoch = Some(desc.epoch);
        Ok(desc.fetch)
    }

    pub fn response_begin(
        &mut self,
        id: FetchId,
        meta: &ResponseMeta,
    ) -> Result<(), RangeContract> {
        let r = self
            .requests
            .get(&id)
            .ok_or_else(|| RangeContract("unknown remote fetch".into()))?;
        let f = &self.transport[&id];
        if r.ended || f.phase == FetchPhase::Streaming {
            return Err(RangeContract("response already begun or ended".into()));
        }
        if let Some(pinned) = r.validator.as_deref()
            && meta.validator.as_deref() != Some(pinned)
        {
            return Err(RangeContract("missing or changed pinned validator".into()));
        }
        self.transport.response_begin(id, meta, |_, _| Ok(()))?;
        Ok(())
    }

    /// Accept the entire chunk or leave its cursor and every decoder untouched.
    /// At most one accepted chunk may have a suffix waiting for slab credit.
    pub fn ingest(&mut self, id: FetchId, chunk: &[u8]) -> Result<(), DecodeError> {
        let r = self.requests.get(&id).ok_or(DecodeError::Inactive)?;
        let fetch = &self.transport[&id];
        if r.ended || fetch.phase != FetchPhase::Streaming {
            return Err(DecodeError::Inactive);
        }
        if chunk.len() > STAGING_BYTES {
            return Err(DecodeError::ChunkTooLarge);
        }
        let end = fetch
            .cursor
            .checked_add(chunk.len() as u64)
            .filter(|&n| n <= fetch.range.end)
            .ok_or_else(|| {
                DecodeError::Range(RangeContract("body exceeds requested range".into()))
            })?;
        if self.staged.is_some()
            || fetch.any_pending_until(end, |s| {
                matches!(s.sink, rg_transport::ShareSink::Decoder(generation) if self.slots.get(&(s.block.key, generation)).is_some_and(Slot::blocks_ingest))
            })
        {
            return Err(DecodeError::WouldOverrun);
        }
        // Descriptor generations are immutable for the lifetime of this GET.
        let slices = self
            .transport
            .ingest_at_generation(id, chunk, false, 0, |_| None)
            .map_err(DecodeError::Range)?
            .slices;
        self.requests.get_mut(&id).unwrap().progress = Some(end);
        // Decoders consume the caller's chunk in place. Only a suffix that is
        // waiting for slab credit outlives this call in the staging slab.
        let mut staged = Staged {
            fetch: id,
            slices: slices.into(),
        };
        if !drain(
            &mut staged,
            chunk,
            &mut self.transport,
            &mut self.requests,
            &mut self.slots,
            &self.tables,
        ) {
            // Aliased blocks may share bytes, so the retained suffix starts at
            // the earliest byte any waiting slice still needs.
            let base = staged
                .slices
                .iter()
                .map(|s| s.range.start)
                .min()
                .unwrap_or(chunk.len());
            self.staging.clear();
            self.staging.extend_from_slice(&chunk[base..]);
            for s in &mut staged.slices {
                s.range.start -= base;
                s.range.end -= base;
            }
            self.staged = Some(staged);
        }
        Ok(())
    }

    fn pump(&mut self) {
        if let Some(staged) = self.staged.as_mut()
            && drain(
                staged,
                &self.staging,
                &mut self.transport,
                &mut self.requests,
                &mut self.slots,
                &self.tables,
            )
        {
            self.staged = None;
        }
    }

    fn retire_slot(&mut self, fetch: FetchId, removed: Slot) {
        let was_active = !matches!(removed.body, Body::Pending);
        let removed_charge = removed.charge;
        drop(removed);
        let Some(req) = self.requests.get_mut(&fetch) else {
            return;
        };
        if was_active {
            req.active_charge -= removed_charge;
        }
        let new_overlap = max_overlap_footprint(
            self.slots
                .values()
                .filter(|s| s.fetch == fetch)
                .map(|s| (s.desc.offset, s.desc.len, s.charge)),
        )
        .expect("validated overlap");
        debug_assert!(req.active_charge <= new_overlap);
        let freed = req.reserved_overlap - new_overlap;
        req.reserved_overlap = new_overlap;
        self.reserved -= freed;
    }

    pub fn ack_rows(&mut self, key: BlockKey, generation: u32, upto: u32) {
        if let Some(s) = self.slots.get_mut(&(key, generation))
            && upto <= s.exported
            && let Body::Codec(d) = &mut s.body
        {
            d.ack_rows(upto);
            self.pump();
        }
    }

    pub fn extend_stop_row(&mut self, key: BlockKey, generation: u32, stop: Option<u32>) -> bool {
        let Some(s) = self.slots.get_mut(&(key, generation)) else {
            return false;
        };
        match &mut s.body {
            Body::Pending => {
                if s.desc.jpeg_path == JpegPath::Native
                    || s.desc.spec.packed_mask()
                    || s.desc.spec.compression == cogzilla_codec::Compression::Jpeg
                {
                    return true;
                }
                let wanted = stop.map_or(s.desc.spec.height, |r| r.min(s.desc.spec.height));
                let cur = s
                    .desc
                    .stop_row
                    .map_or(s.desc.spec.height, |r| r.min(s.desc.spec.height));
                if wanted <= cur {
                    return true;
                }
                if s.end.is_some() {
                    return false;
                }
                s.desc.stop_row = Some(wanted);
                true
            }
            Body::Codec(d) => d.extend_stop_row(stop),
            _ => true,
        }
    }

    /// Called after the network reader reaches EOF. Completed blocks still
    /// own their windows until all pending strips and terminal events are read.
    pub fn fetch_end(&mut self, id: FetchId, ok: bool) -> Result<(), DecodeError> {
        let r = self.requests.get_mut(&id).ok_or(DecodeError::Inactive)?;
        r.ended = true;
        let f = &self.transport[&id];
        let truncated = f.cursor != f.range.end;
        if !ok || truncated {
            // Staged slices of blocks whose final byte already arrived are
            // complete input waiting only for slab credit: keep them.
            let mut complete = std::collections::BTreeSet::new();
            if let Some(staged) = self.staged.as_mut().filter(|s| s.fetch == id) {
                complete.extend(
                    staged
                        .slices
                        .iter()
                        .filter(|s| s.completes_block)
                        .map(|s| s.key),
                );
                staged.slices.retain(|s| complete.contains(&s.key));
                if staged.slices.is_empty() {
                    self.staged = None;
                }
            }
            // Only slots still receiving bytes fail. A fully received native
            // JPEG tile (ready or sent to the host) settles through the host.
            for slot in self.slots.values_mut().filter(|s| {
                s.fetch == id
                    && s.end.is_none()
                    && s.body.receiving()
                    && !complete.contains(&s.desc.key)
            }) {
                slot.end = Some(BlockEnd::Failed);
            }
        }
        self.reap(id);
        if ok && truncated {
            Err(DecodeError::Range(RangeContract(
                "truncated 206 body".into(),
            )))
        } else {
            Ok(())
        }
    }

    fn reap(&mut self, id: FetchId) {
        if self
            .requests
            .get(&id)
            .is_some_and(|r| r.ended && r.progress.is_none())
            && !self.slots.values().any(|s| s.fetch == id)
            && self.staged.as_ref().is_none_or(|s| s.fetch != id)
        {
            self.reserved -= self.requests.remove(&id).unwrap().charge;
            self.transport.remove(&id);
            self.release_empty_maps();
        }
    }

    // BTreeMap::remove may keep its final empty root node. Once a worker is
    // idle there is no request reservation left against which to hold it.
    fn release_empty_maps(&mut self) {
        if self.requests.is_empty() {
            self.requests = BTreeMap::new();
            self.slots = BTreeMap::new();
            self.transport = FetchTable::default();
        }
    }

    pub fn cancel(&mut self, id: FetchId) -> usize {
        if self.staged.as_ref().is_some_and(|s| s.fetch == id) {
            self.staged = None;
        }
        self.slots.retain(|_, s| s.fetch != id);
        self.transport.remove(&id);
        let freed = self
            .requests
            .remove(&id)
            .map_or(0, |r| r.charge + r.reserved_overlap);
        self.release_empty_maps();
        self.reserved -= freed;
        freed
    }

    pub fn next_event(&mut self, slab_room: usize) -> Option<Event<'_>> {
        if let Some((fetch, cursor)) = self
            .requests
            .iter_mut()
            .find_map(|(&id, r)| r.progress.take().map(|c| (id, c)))
        {
            self.reap(fetch);
            return Some(Event::Progress { fetch, cursor });
        }
        let id = self.slots.iter().find_map(|(&id, s)| {
            let has_rows = s.exported < s.watermark();
            let ready = matches!(
                s.body,
                Body::External {
                    state: ExternalState::Ready,
                    ..
                }
            );
            let stride = s.stride;
            ((has_rows && slab_room >= stride) || (!has_rows && s.end.is_some()) || ready)
                .then_some(id)
        })?;
        let s = &self.slots[&id];
        let fetch = s.fetch;
        let (key, generation) = id;
        if s.exported == s.watermark()
            && let Some(kind) = s.end
        {
            let s = self.slots.remove(&id).unwrap();
            self.retire_slot(fetch, s);
            self.pump();
            self.reap(fetch);
            return Some(Event::Block {
                fetch,
                key,
                generation,
                kind,
            });
        }
        if let Body::External { tile, .. } = &s.body {
            let tables = self.tables.get(&(key.source, key.ifd)).map(AsRef::as_ref);
            let spliced = splice_jpeg_tables(tables, tile, s.desc.spec.photometric).into_owned();
            let spec = s.desc.spec;
            // The host's JPEG decoder is only configured for grayscale/RGB.
            if !jpeg_fits_worker(&spliced, spec)
                || !matches!(
                    (spec.samples_per_pixel, spec.photometric),
                    (1, 0 | 1) | (3, 2 | 6)
                )
            {
                drop(spliced);
                let s = self.slots.remove(&id).unwrap();
                self.retire_slot(fetch, s);
                self.pump();
                self.reap(fetch);
                return Some(Event::Block {
                    fetch,
                    key,
                    generation,
                    kind: BlockEnd::NeedsLocal,
                });
            }
            let Body::External { state, .. } = &mut self.slots.get_mut(&id).unwrap().body else {
                unreachable!()
            };
            *state = ExternalState::Sent;
            return Some(Event::External {
                fetch,
                key,
                generation,
                spliced,
                spec,
            });
        }
        let s = self.slots.get_mut(&id).unwrap();
        let stride = s.stride;
        let count = (slab_room / stride).min((s.watermark() - s.exported) as usize) as u32;
        let rows = s.exported..s.exported + count;
        s.exported = rows.end;
        let bytes = match &s.body {
            Body::Codec(d) => d.rows_bytes(rows.clone()),
            Body::Pixels(v) => &v[rows.start as usize * stride..rows.end as usize * stride],
            Body::Pending | Body::External { .. } => unreachable!(),
        };
        Some(Event::Strip {
            fetch,
            key,
            generation,
            rows,
            bytes,
        })
    }

    /// The host already transferred every native row directly from its pixel buffer.
    pub fn external_exported(&mut self, key: BlockKey, generation: u32) -> Result<(), DecodeError> {
        let s = self
            .slots
            .get_mut(&(key, generation))
            .ok_or(DecodeError::Inactive)?;
        if !matches!(
            s.body,
            Body::External {
                state: ExternalState::Sent,
                ..
            }
        ) || s.end.is_some()
        {
            return Err(DecodeError::External);
        }
        s.body = Body::Pixels(Vec::new());
        s.exported = s.desc.spec.height;
        s.end = Some(BlockEnd::Settled { rows: s.exported });
        Ok(())
    }

    pub fn complete_external(
        &mut self,
        key: BlockKey,
        generation: u32,
        pixels: Vec<u8>,
    ) -> Result<(), DecodeError> {
        let s = self
            .slots
            .get_mut(&(key, generation))
            .ok_or(DecodeError::Inactive)?;
        if !matches!(
            s.body,
            Body::External {
                state: ExternalState::Sent,
                ..
            }
        ) || s.end.is_some()
            || pixels.len() != s.desc.spec.total_decoded_bytes()?
        {
            return Err(DecodeError::External);
        }
        s.body = Body::Pixels(pixels);
        s.end = Some(BlockEnd::Settled {
            rows: s.desc.spec.height,
        });
        Ok(())
    }

    pub fn fallback_zune(&mut self, key: BlockKey, generation: u32) -> Result<(), DecodeError> {
        let s = self
            .slots
            .get_mut(&(key, generation))
            .ok_or(DecodeError::Inactive)?;
        let Body::External {
            tile,
            state: ExternalState::Sent,
        } = &s.body
        else {
            return Err(DecodeError::External);
        };
        if s.end.is_some() {
            return Err(DecodeError::Inactive);
        }
        let tables = self.tables.get(&(key.source, key.ifd)).map(AsRef::as_ref);
        let decoded = (|| {
            let mut d =
                StreamBlockDecoder::with_mode(s.desc.spec, Vec::new(), tables, s.desc.sink_mode)?;
            d.bound_jpeg_scratch();
            d.push_bytes(tile)?;
            d.finish_in_place()?;
            Ok::<_, FormatError>(d)
        })();
        match decoded {
            Ok(d) => {
                s.body = Body::Codec(Box::new(d));
                s.end = Some(BlockEnd::Settled {
                    rows: s.desc.spec.height,
                });
                Ok(())
            }
            Err(FormatError::JpegNeedsLocal) => {
                s.end = Some(BlockEnd::NeedsLocal);
                Ok(())
            }
            Err(e) => {
                s.end = Some(BlockEnd::Failed);
                Err(e.into())
            }
        }
    }
}

#[cfg(test)]
mod tests;
