//! Resolve the visible part of a Zarr chunk directory before data admission.
//! The geometry plan uses the same tile footprints as TIFF. No shard offset
//! escapes this module until its index and object extent have been checked.
use super::*;
use rg_core::ObjectId;
use rg_format::{BlockLocation, BlockSpec, ZarrIndex};
use std::ops::Range;

const JSON_LIMIT: u64 = 4 * 1024 * 1024;
const MAX_CONCURRENT_CHILD_METADATA: usize = 4;

pub(super) type ShardPages = BTreeMap<(SourceId, ObjectId), Vec<BlockKey>>;

#[derive(Default)]
struct Discovery {
    group: Vec<u8>,
    paths: Vec<String>,
    levels: BTreeMap<String, Vec<u8>>,
    used_packed: bool,
}

impl Discovery {
    fn next_pending(&self, mut is_in_flight: impl FnMut(ObjectId) -> bool) -> Option<ObjectId> {
        if self.group.is_empty() {
            return (!is_in_flight(ObjectId::ROOT)).then_some(ObjectId::ROOT);
        }
        self.paths.iter().enumerate().find_map(|(i, p)| {
            let object = ObjectId(i as u32 + 1);
            (!self.levels.contains_key(p) && !is_in_flight(object)).then_some(object)
        })
    }
    fn is_complete(&self) -> bool {
        !self.group.is_empty() && self.paths.iter().all(|p| self.levels.contains_key(p))
    }
    fn key(&self, object: ObjectId) -> Option<String> {
        if object == ObjectId::ROOT {
            Some("zarr.json".into())
        } else {
            Some(format!(
                "{}/zarr.json",
                self.paths.get(object.0 as usize - 1)?
            ))
        }
    }
}

struct PackedObject {
    bytes: Vec<u8>,
    offset: u64,
    size: u64,
    validator: Option<String>,
    trust: PackTrust,
}

// Query ownership drops unconfirmed bytes and pins on cancellation or replay.
pub(super) type StagedShards = BTreeMap<(SourceId, ObjectId), StagedShard>;

pub(super) struct StagedShard {
    meta: ObjectMeta,
    bytes: Vec<u8>,
    confirmed: bool,
}

#[derive(Default)]
struct ObjectMeta {
    size: Option<u64>,
    validator: Option<String>,
    require_validator: bool,
    packed: bool,
    pending_prefix: Option<Vec<u8>>,
}

#[derive(Default)]
pub(super) struct ZarrSources {
    loading: BTreeMap<SourceId, Discovery>,
    bases: BTreeMap<SourceId, String>,
    documents: BTreeMap<(SourceId, String), PackedObject>,
    snapshots: BTreeMap<String, PackedObject>,
    pub(super) ready: BTreeMap<SourceId, ZarrIndex>,
    objects: BTreeMap<(SourceId, ObjectId), ObjectMeta>,
}

impl ZarrSources {
    pub(super) fn contains(&self, source: SourceId) -> bool {
        self.loading.contains_key(&source) || self.ready.contains_key(&source)
    }
    pub(super) fn discovering(&self, source: SourceId) -> bool {
        self.loading.contains_key(&source)
    }
    pub(super) fn remove(&mut self, source: SourceId) -> bool {
        self.bases.remove(&source);
        self.documents.retain(|(s, _), _| *s != source);
        let had_loading = self.loading.remove(&source).is_some();
        let had_ready = self.ready.remove(&source).is_some();
        self.objects.retain(|(s, _), _| *s != source);
        had_loading || had_ready
    }
    pub(super) fn bind_geometry(
        &self,
        plan: &mut Plan,
        pages: &mut ShardPages,
        format: PixelFormat,
        budget: usize,
    ) -> Result<(), PlanError> {
        if self.ready.is_empty()
            || !plan
                .blocks
                .keys()
                .any(|k| self.ready.contains_key(&k.source))
        {
            return Ok(());
        }
        let geometry_blocks = std::mem::take(&mut plan.blocks);
        plan.block_to_units.clear();
        for unit in &mut plan.units {
            for dep in &mut unit.deps {
                let k = dep.block;
                if let Some(index) = self.ready.get(&k.source) {
                    let level = &index.geometry().ifds[k.ifd as usize];
                    let band = match level.planar_config {
                        cogzilla_tiff::PlanarConfig::Planar => {
                            (k.block_idx / (level.tiles_across * level.tiles_down)) as u16
                        }
                        cogzilla_tiff::PlanarConfig::Chunky => dep.band_offset,
                    };
                    dep.band_offset = index
                        .plane_for(k.ifd, band)
                        .ok_or(PlanError::InvalidBand(k.source, k.ifd, band))?;
                    dep.block.block_idx = index
                        .physical_block(k.ifd, k.block_idx)
                        .ok_or(PlanError::InvalidNativeTile("invalid Zarr chunk"))?;
                }
                let pb = plan.blocks.entry(dep.block).or_insert_with(|| {
                    let block = &geometry_blocks[&k];
                    rg_plan::PlannedBlock {
                        storage: block.storage,
                        zstd_window: block.zstd_window,
                        key: dep.block,
                        object: block.object,
                        offset: block.offset,
                        compressed_len: block.compressed_len,
                        spec: block.spec,
                        needed_rows: block.needed_rows,
                        fill: block.fill,
                        total_uses: 0,
                        use_positions: Vec::new(),
                    }
                });
                if pb.use_positions.last() != Some(&unit.order_idx) {
                    pb.use_positions.push(unit.order_idx);
                    pb.total_uses += 1;
                    plan.block_to_units
                        .entry(dep.block)
                        .or_default()
                        .push(unit.id);
                }
            }
        }
        for (key, pb) in &mut plan.blocks {
            let Some(index) = self.ready.get(&key.source) else {
                continue;
            };
            let physical = key.block_idx;
            pb.storage = rg_plan::BlockStorage::Whole;
            pb.zstd_window = None;
            pb.spec = index
                .block_spec(key.ifd, physical, None)
                .ok_or(PlanError::InvalidNativeTile("invalid Zarr chunk spec"))?;
            // All Zarr codecs publish complete chunks. This is especially important
            // for checksummed chunks and for planes which appear late in file order.
            pb.needed_rows = pb.spec.height;
            let loc = index
                .block_by_index(key.ifd, physical)
                .ok_or(PlanError::InvalidNativeTile("invalid Zarr location"))?;
            if let BlockLocation::Unresolved { object, .. } = loc {
                pb.object = object;
                pb.compressed_len = 0;
                pages.entry((key.source, object)).or_default().push(*key);
            } else {
                bind_location(pb, loc)?;
            }
        }
        // A physical chunk can hold several logical bands. Recheck the true
        // admission footprint after replacing the geometry-only descriptors.
        for unit in &plan.units {
            let needed = unit
                .block_keys()
                .iter()
                .try_fold(unit.output_bytes(format), |n, k| {
                    n.checked_add(plan.blocks[k].storage_bytes())
                });
            if needed.is_none_or(|size| size > budget) {
                return Err(PlanError::BudgetInfeasible {
                    needed: needed.unwrap_or(usize::MAX),
                    budget,
                });
            }
        }
        Ok(())
    }
}

fn bind_location(pb: &mut rg_plan::PlannedBlock, loc: BlockLocation) -> Result<(), PlanError> {
    match loc {
        BlockLocation::Data {
            object,
            offset,
            len,
        } => {
            pb.object = object;
            pb.offset = offset;
            pb.compressed_len = len;
        }
        BlockLocation::Fill { value } => {
            pb.fill = Some(value.ok_or(PlanError::InvalidNativeTile(
                "Zarr chunk lacks its fill sample",
            ))?);
            pb.offset = 0;
            pb.compressed_len = 0;
        }
        BlockLocation::Unresolved { .. } => {
            return Err(PlanError::InvalidNativeTile(
                "Zarr index did not resolve chunk",
            ));
        }
    }
    Ok(())
}

pub(super) fn filled_block(
    spec: BlockSpec,
    mut buf: Vec<u8>,
    value: f64,
) -> Result<DecodedBlock, FormatError> {
    use rg_core::{ByteOrder, SampleType};
    let bits = match spec.sample_type {
        SampleType::Uint8 => u64::from(value as u8),
        SampleType::Int8 => u64::from(value as i8 as u8),
        SampleType::Uint16 => u64::from(value as u16),
        SampleType::Int16 => u64::from(value as i16 as u16),
        SampleType::Uint32 => u64::from(value as u32),
        SampleType::Int32 => u64::from(value as i32 as u32),
        SampleType::Float32 => u64::from((value as f32).to_bits()),
        SampleType::Float64 => value.to_bits(),
        _ => return Err(FormatError::FailedBlock),
    };
    let n = spec.bytes_per_sample();
    let mut sample = bits.to_le_bytes();
    if spec.byte_order == ByteOrder::Big {
        sample[..n].reverse();
    }
    buf.resize(spec.total_decoded_bytes()?, 0);
    for dest in buf.chunks_exact_mut(n) {
        dest.copy_from_slice(&sample[..n]);
    }
    Ok(DecodedBlock {
        spec,
        buf,
        stride: spec.row_stride_bytes()?,
        height: spec.height,
        rows: spec.height,
    })
}

impl Engine {
    /// Declare a live array or multiscales group before submitting its first query.
    pub fn declare_zarr(&mut self, source: SourceId) {
        if !self.sources.is_ready(source) {
            self.zarr.loading.entry(source).or_default();
        }
    }
    /// Associate stable catalog URLs with range snapshots even when the host
    /// resolves a signed href or installs metadata and indices on different pages.
    pub fn declare_zarr_url(&mut self, source: SourceId, base: &str) {
        self.declare_zarr(source);
        self.zarr.bases.insert(
            source,
            base.split(['?', '#'])
                .next()
                .unwrap_or(base)
                .trim_end_matches('/')
                .to_owned(),
        );
    }

    pub fn offer_zarr_document(
        &mut self,
        source: SourceId,
        key: &str,
        bytes: Vec<u8>,
        validator: Option<String>,
        trust: PackTrust,
    ) -> bool {
        if bytes.len() as u64 > JSON_LIMIT
            || self.sources.is_ready(source)
            || trust == PackTrust::Verified && validator.is_none()
        {
            return false;
        }
        self.zarr.documents.insert(
            (source, key.to_owned()),
            PackedObject {
                size: bytes.len() as u64,
                bytes,
                offset: 0,
                validator,
                trust,
            },
        );
        true
    }
    pub fn offer_zarr_shard_snapshot(
        &mut self,
        url: &str,
        size: u64,
        offset: u64,
        bytes: Vec<u8>,
        validator: Option<String>,
        trust: PackTrust,
    ) -> bool {
        if trust == PackTrust::Verified && validator.is_none() {
            return false;
        }
        let url = url.split(['?', '#']).next().unwrap_or(url);
        self.zarr.snapshots.insert(
            url.to_owned(),
            PackedObject {
                size,
                offset,
                bytes,
                validator,
                trust,
            },
        );
        true
    }
    pub fn register_index(&mut self, source: SourceId, index: rg_format::SourceIndex) {
        match index {
            rg_format::SourceIndex::Tiff(index) => self.register_source_index(source, index),
            rg_format::SourceIndex::Zarr(index) => self.register_zarr_source(source, index),
        }
    }

    pub fn register_zarr_source(&mut self, source: SourceId, index: ZarrIndex) {
        let had_loading = self.zarr.loading.remove(&source).is_some();
        let had_ready = self.zarr.ready.remove(&source).is_some();
        if had_ready {
            self.zarr.objects.retain(|(id, _), _| *id != source);
        }
        self.zarr.documents.retain(|(id, _), _| *id != source);
        let replaced = self
            .sources
            .install_external(source, index.geometry().clone());
        if had_loading || had_ready || replaced {
            self.source_replaced(source);
        }
        self.zarr.ready.insert(source, index);
    }
    pub fn object_key(&self, source: SourceId, object: ObjectId) -> Option<String> {
        if let Some(state) = self.zarr.loading.get(&source) {
            return state.key(object);
        }
        self.zarr.ready.get(&source)?.object_key(object)
    }
    pub fn set_object_size(&mut self, source: SourceId, object: ObjectId, size: u64) {
        self.zarr.objects.entry((source, object)).or_default().size = Some(size);
    }

    pub(super) fn zarr_validator(&self, source: SourceId, object: ObjectId) -> Option<&str> {
        self.shard_meta(source, object)?.validator.as_deref()
    }

    fn shard_meta(&self, source: SourceId, object: ObjectId) -> Option<&ObjectMeta> {
        self.query
            .as_ref()
            .and_then(|q| q.staged_shards.get(&(source, object)))
            .map(|s| &s.meta)
            .or_else(|| self.zarr.objects.get(&(source, object)))
    }

    /// Return whether the validated snapshot still needs a confirming HEAD.
    fn prepare_zarr_shard_snapshot(
        &mut self,
        source: SourceId,
        object: ObjectId,
        snap: PackedObject,
    ) -> Option<bool> {
        let index = self.zarr.ready.get_mut(&source)?;
        let expected = index.index_range(object, snap.size).ok()?;
        if snap.offset != expected.start || snap.bytes.len() as u64 != expected.end - expected.start
        {
            return None;
        }
        let verified = snap.trust == PackTrust::Verified;
        let meta = ObjectMeta {
            size: Some(snap.size),
            validator: snap.validator,
            packed: true,
            require_validator: verified,
            pending_prefix: None,
        };
        if verified {
            if !index
                .install_dense_shard(object, snap.size, &snap.bytes)
                .ok()?
            {
                self.query.as_mut()?.staged_shards.insert(
                    (source, object),
                    StagedShard {
                        meta,
                        bytes: snap.bytes,
                        confirmed: false,
                    },
                );
                return Some(true);
            }
        } else {
            index.install_shard(object, snap.size, &snap.bytes).ok()?;
        }
        self.zarr.objects.insert((source, object), meta);
        Some(false)
    }

    fn issue_zarr_metadata(
        &mut self,
        source: SourceId,
        object: ObjectId,
        range: Range<u64>,
    ) -> Action {
        self.preempt_background_for(source);
        let id = self.alloc_fetch_id();
        let fetch = Fetch::object_metadata(source, object, range.clone());
        self.fetches.insert(id, fetch);
        self.pending_actions.push_back(Action::Fetch {
            class: crate::FetchClass::Foreground,
            id,
            source,
            object,
            offset: range.start,
            len: range.end - range.start,
        });
        self.pending_actions
            .pop_front()
            .expect("queued metadata request")
    }

    pub(super) fn poll_zarr_metadata(&mut self) -> Option<Action> {
        let q = self.query.as_ref()?;
        if self.zarr.loading.is_empty() {
            return None;
        }
        let mut awaiting = false;
        for input in &q.inputs {
            let source = input.source;
            let Some(state) = self.zarr.loading.get(&source) else {
                continue;
            };
            awaiting = true;
            let in_flight = self.fetches.values().filter(|f| f.source == source).count();
            let Some(object) = state.next_pending(|obj| {
                self.fetches
                    .values()
                    .any(|f| f.source == source && f.object == obj)
            }) else {
                continue;
            };
            let key = (source, state.key(object)?);
            if let Some(snapshot) = self.zarr.documents.get(&key) {
                if snapshot.trust == PackTrust::Verified {
                    if in_flight >= MAX_CONCURRENT_CHILD_METADATA
                        || !self.budget().foreground_fits(self.network.origin(source))
                    {
                        continue;
                    }
                    return Some(self.issue_zarr_metadata(source, object, 0..0));
                }
                let doc = self.zarr.documents.remove(&key)?;
                // A cache entry can be corrupt even when its outer RGPK CRC matches.
                self.replay_document(source, object, doc);
                return Some(Action::Yield);
            }
            if in_flight >= MAX_CONCURRENT_CHILD_METADATA
                || !self.budget().foreground_fits(self.network.origin(source))
            {
                continue;
            }
            return Some(self.issue_zarr_metadata(source, object, 0..JSON_LIMIT));
        }
        awaiting.then_some(Action::Idle)
    }

    pub(super) fn poll_zarr_pages(&mut self) -> Option<Action> {
        if self.query.as_ref()?.shard_pages.is_empty() {
            return None;
        }
        let budget = self.budget();
        let pending = self
            .query
            .as_ref()?
            .shard_pages
            .keys()
            .copied()
            .find(|&(source, object)| {
                !self
                    .fetches
                    .values()
                    .any(|f| f.source == source && f.object == object)
                    && budget.foreground_fits(self.network.origin(source))
            });
        if let Some((source, object)) = pending {
            let index = &self.zarr.ready[&source];
            if let Some(base) = self.zarr.bases.get(&source)
                && let Some(key) = index.object_key(object)
                && let Some(snap) = self.zarr.snapshots.remove(&format!("{base}/{key}"))
                && let Some(must_confirm) = self.prepare_zarr_shard_snapshot(source, object, snap)
            {
                if must_confirm {
                    return Some(self.issue_zarr_metadata(source, object, 0..0));
                }
                if let Err(e) = self.resolve_page(source, object) {
                    return Some(self.fail_query(e));
                }
                return Some(Action::Yield);
            }
            let waiting_size = self
                .zarr
                .objects
                .get(&(source, object))
                .is_some_and(|m| m.pending_prefix.is_some());
            let size = self
                .zarr
                .objects
                .get(&(source, object))
                .and_then(|m| m.size);
            let range = match size {
                None if waiting_size => 0..0,
                None => 0..u64::from(self.zarr.ready[&source].index_prefix(object).unwrap_or(0)), // HEAD for an unknown end index.
                Some(size) => match self.zarr.ready[&source].index_range(object, size) {
                    Ok(r) if r.is_empty() => {
                        if let Err(e) = self.install_visible_index(source, object, size, &[]) {
                            return Some(self.fail_query(e));
                        }
                        return Some(Action::Yield);
                    }
                    Ok(r) => r,
                    Err(e) => return Some(self.fail_query(e.into())),
                },
            };
            return Some(self.issue_zarr_metadata(source, object, range));
        }
        (!self.query.as_ref()?.shard_pages.is_empty()).then_some(Action::Idle)
    }

    fn resolve_page(&mut self, source: SourceId, object: ObjectId) -> Result<(), ExecError> {
        let Some(q) = &mut self.query else {
            return Ok(());
        };
        let Some(keys) = q.shard_pages.remove(&(source, object)) else {
            return Ok(());
        };
        let Some(run) = q.phase.run_mut() else {
            return Ok(());
        };
        let index = &self.zarr.ready[&source];
        for key in keys {
            let loc = index
                .block_by_index(key.ifd, key.block_idx)
                .ok_or(FormatError::FailedBlock)?;
            let pb = run
                .plan
                .blocks
                .get_mut(&key)
                .ok_or(FormatError::FailedBlock)?;
            bind_location(pb, loc)?;
            q.stats.total_planned_block_bytes += u64::from(pb.compressed_len);
            if let Some(sim) = &mut q.stats.min_sim {
                sim.total_compressed_bytes += u64::from(pb.compressed_len);
            }
        }
        Ok(())
    }
    fn install_visible_index(
        &mut self,
        source: SourceId,
        object: ObjectId,
        size: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        self.zarr
            .ready
            .get_mut(&source)
            .ok_or(FormatError::FailedBlock)?
            .install_shard(object, size, bytes)?;
        self.resolve_page(source, object)
    }
    pub(super) fn zarr_response_begin(
        &mut self,
        id: FetchId,
        source: SourceId,
        meta: &ResponseMeta,
    ) -> Result<(), ExecError> {
        let f = &self.fetches[&id];
        let object = f.object;
        let loading = self.zarr.loading.contains_key(&source);
        let head = f.range.is_empty() && f.is_metadata();
        if head && loading {
            let key = (
                source,
                self.zarr.loading[&source]
                    .key(object)
                    .ok_or(FormatError::FailedBlock)?,
            );
            let matches = self.zarr.documents.get(&key).is_some_and(|doc| {
                meta.status == 200
                    && meta.content_length.or(meta.complete_length) == Some(doc.size)
                    && doc.validator.is_some()
                    && doc.validator == meta.validator
            });
            if !matches {
                self.zarr.documents.remove(&key);
            }
            self.fetches.mark_streaming(id);
            return Ok(());
        }
        if !loading && meta.status == 404 {
            let was_data = !f.is_metadata();
            if let Some(q) = &mut self.query {
                q.staged_shards.remove(&(source, object));
            }
            self.zarr
                .ready
                .get_mut(&source)
                .ok_or(FormatError::FailedBlock)?
                .mark_missing(object)?;
            if was_data {
                // A replayed index (or a shard removed after its index GET)
                // can be the first place the runtime learns this object is absent.
                self.restart_zarr_query(id, source)?;
            } else {
                self.fetches.remove(&id);
                self.resolve_page(source, object)?;
            }
            self.native_stats.missing_shards += 1;
            if let Some(q) = &mut self.query {
                q.stats.missing_shards += 1;
            }
            return Ok(());
        }
        let size = if head && meta.status != 412 {
            if meta.status != 200 {
                return Err(ExecError::RangeContract(
                    id,
                    format!("expected HTTP 200 for shard HEAD, got {}", meta.status),
                ));
            }
            Some(
                meta.content_length
                    .or(meta.complete_length)
                    .ok_or_else(|| {
                        ExecError::RangeContract(id, "shard HEAD did not expose its size".into())
                    })?,
            )
        } else {
            meta.complete_length
        };
        if !loading {
            let empty = ObjectMeta::default();
            let obj = self.shard_meta(source, object).unwrap_or(&empty);
            if meta.status == 412
                || obj.packed && meta.status == 416
                || obj.size.zip(size).is_some_and(|(a, b)| a != b)
                || obj
                    .validator
                    .as_ref()
                    .zip(meta.validator.as_ref())
                    .is_some_and(|(a, b)| a != b)
                || (obj.require_validator || obj.validator.is_some()) && meta.validator.is_none()
            {
                let packed = obj.packed;
                self.zarr
                    .ready
                    .get_mut(&source)
                    .ok_or(FormatError::FailedBlock)?
                    .forget_shard(object);
                self.zarr.objects.remove(&(source, object));
                if packed {
                    self.restart_zarr_query(id, source)?;
                    return Ok(());
                }
                let message = "Zarr shard validator or size changed";
                if !self.fetches[&id].is_background() && self.query.is_some() {
                    let failed = self.fail_query(ExecError::RangeContract(id, message.into()));
                    self.pending_actions.push_back(failed);
                }
                self.source_replaced(source);
                return Err(ExecError::RangeContract(id, message.into()));
            }
        } else if size.is_some_and(|s| s > JSON_LIMIT) {
            return Err(ExecError::Format(FormatError::BlockTooLarge));
        }
        if head {
            self.fetches.mark_streaming(id);
        } else {
            self.fetches
                .response_begin(id, meta, |_, _| Ok(()))
                .map_err(|e| ExecError::RangeContract(id, e.0))?;
        }
        if head
            && let Some(staged) = self
                .query
                .as_mut()
                .and_then(|q| q.staged_shards.get_mut(&(source, object)))
        {
            staged.confirmed = true;
        } else if !loading {
            let obj = self.zarr.objects.entry((source, object)).or_default();
            if obj.size.is_none() {
                obj.size = size;
            }
            if obj.validator.is_none() {
                obj.validator.clone_from(&meta.validator);
            }
        }
        self.network.begin(id, source);
        Ok(())
    }
    fn restart_zarr_query(&mut self, id: FetchId, source: SourceId) -> Result<(), ExecError> {
        if let Err(err) = self.replay_active_query(ReplayCause::StaleZarrShard { source }) {
            self.invalidate_source_state(source);
            let message = err.to_string();
            if self.query.is_some() {
                let failed = self.fail_query(err);
                self.pending_actions.push_back(failed);
            }
            return Err(ExecError::RangeContract(id, message));
        }
        Ok(())
    }

    fn discard_zarr_fetches(&mut self, source: SourceId) {
        let stale: Vec<_> = self
            .fetches
            .iter()
            .filter(|(_, f)| f.source == source)
            .map(|(&id, _)| id)
            .collect();
        for id in stale {
            self.discard_fetch(id, true);
        }
    }

    fn replay_document(&mut self, source: SourceId, object: ObjectId, doc: PackedObject) {
        if let Some(state) = self.zarr.loading.get_mut(&source) {
            state.used_packed = true;
        }
        if self
            .finish_zarr_metadata(source, object, 0..doc.size, doc.bytes)
            .is_err()
        {
            self.discard_zarr_fetches(source);
            self.zarr.loading.insert(source, Discovery::default());
            self.zarr.documents.retain(|(id, _), _| *id != source);
        }
    }
    fn finish_zarr_discovery(&mut self, source: SourceId, index: ZarrIndex) {
        // Our own metadata GET completed the discovery. Only an external
        // registration can supersede a still-loading source.
        self.zarr.loading.remove(&source);
        self.register_zarr_source(source, index);
    }

    pub(super) fn finish_zarr_metadata(
        &mut self,
        source: SourceId,
        object: ObjectId,
        range: Range<u64>,
        buf: Vec<u8>,
    ) -> Result<(), ExecError> {
        if let Some(state) = self.zarr.loading.get_mut(&source) {
            let buf = if range.is_empty() {
                let key = (source, state.key(object).ok_or(FormatError::FailedBlock)?);
                let Some(doc) = self.zarr.documents.remove(&key) else {
                    return Ok(());
                };
                // A stale or malformed packed document is retried through a live range.
                self.replay_document(source, object, doc);
                return Ok(());
            } else {
                buf
            };
            if object == ObjectId::ROOT {
                match ZarrIndex::parse(&buf) {
                    Ok(index) => {
                        self.finish_zarr_discovery(source, index);
                        return Ok(());
                    }
                    Err(array_error) => {
                        let Ok(paths) = ZarrIndex::dataset_paths(&buf) else {
                            return Err(array_error.into());
                        };
                        if paths.is_empty() {
                            return Err(array_error.into());
                        }
                        state.group = buf;
                        state.paths = paths;
                    }
                }
            } else {
                let key = state
                    .paths
                    .get(object.0 as usize - 1)
                    .ok_or(FormatError::FailedBlock)?
                    .clone();
                state.levels.insert(key, buf);
                if state.is_complete() {
                    match ZarrIndex::multiscale(&state.group, &state.levels) {
                        Ok(index) => self.finish_zarr_discovery(source, index),
                        Err(e) => {
                            let used_packed = state.used_packed;
                            *state = Discovery::default();
                            self.discard_zarr_fetches(source);
                            if used_packed {
                                self.zarr.documents.retain(|(id, _), _| *id != source);
                                return Ok(());
                            }
                            return Err(e.into());
                        }
                    }
                }
            }
            return Ok(());
        }
        if range.is_empty()
            && let Some(staged) = self
                .query
                .as_mut()
                .and_then(|q| q.staged_shards.remove(&(source, object)))
        {
            if !staged.confirmed {
                return Err(ExecError::DecodeProtocol("unconfirmed packed shard"));
            }
            let size = staged.meta.size.ok_or(FormatError::FailedBlock)?;
            self.install_visible_index(source, object, size, &staged.bytes)?;
            self.zarr.objects.insert((source, object), staged.meta);
            return Ok(());
        }
        let meta = self.zarr.objects.entry((source, object)).or_default();
        let Some(size) = meta.size else {
            if range.is_empty() {
                return Err(ExecError::DecodeProtocol("Zarr shard size unavailable"));
            }
            // Content-Range is not always exposed to cross-origin clients. Keep the
            // prefix and confirm its extent with a simple HEAD before parsing offsets.
            meta.pending_prefix = Some(buf);
            return Ok(());
        };
        if range.is_empty() {
            if let Some(prefix) = meta.pending_prefix.take() {
                return self.install_visible_index(source, object, size, &prefix);
            }
            return Ok(());
        }
        self.install_visible_index(source, object, size, &buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shard_engine() -> Engine {
        let source = SourceId(1);
        let index = ZarrIndex::parse(
            br#"{
            "zarr_format":3, "node_type":"array", "data_type":"uint16",
            "shape":[1,1], "dimension_names":["y","x"], "fill_value":0,
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,1]}},
            "chunk_key_encoding":{"name":"v2"},
            "codecs":[{"name":"sharding_indexed","configuration":{
                "chunk_shape":[1,1], "index_location":"start",
                "codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}]
            }}]
        }"#,
        )
        .unwrap();
        let mut engine = Engine::new(Config::default());
        engine.declare_zarr_url(source, "https://example.test/array");
        engine.register_zarr_source(source, index);
        engine
    }

    fn submit(engine: &mut Engine) -> QueryId {
        let source = SourceId(1);
        engine.submit(QuerySpec {
            inputs: vec![InputBinding::fixed(source, 0, 0)],
            window: Rect::new(0, 0, 1, 1),
            reproj: None,
            program: Program::compile(&Expr::band(0)).unwrap(),
            resample: ResampleMode::Nearest,
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        })
    }

    fn next_fetch(engine: &mut Engine, expected: (u64, u64)) -> FetchId {
        for _ in 0..30 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id, offset, len, ..
                } => {
                    assert_eq!((offset, len), expected);
                    return id;
                }
                Action::Yield | Action::Cancel { .. } => (),
                other => panic!("expected fetch, got {other:?}"),
            }
        }
        panic!("no fetch");
    }

    fn packed_shard(bytes: Vec<u8>) -> Engine {
        let mut engine = shard_engine();
        assert!(engine.offer_zarr_shard_snapshot(
            "https://example.test/array/0.0",
            18,
            0,
            bytes,
            Some("v1".into()),
            PackTrust::Verified,
        ));
        submit(&mut engine);
        engine
    }

    #[test]
    fn superseded_verified_fill_requires_live_index() {
        let mut engine = packed_shard(vec![0xff; 16]);
        let head = next_fetch(&mut engine, (0, 0));
        assert_eq!(engine.fetch_validator(head), Some("v1"));
        submit(&mut engine);
        let live = next_fetch(&mut engine, (0, 16));
        assert_eq!(engine.fetch_validator(live), None);
        assert!(engine.fetches.get(&head).is_none());
    }

    fn head_meta(size: u64, validator: &str) -> ResponseMeta {
        ResponseMeta {
            status: 200,
            content_range_start: None,
            content_range_end_inclusive: None,
            content_length: Some(size),
            complete_length: None,
            validator: Some(validator.into()),
        }
    }

    #[test]
    fn verified_fill_head_mismatch_replays_without_staged_pin() {
        for meta in [head_meta(19, "v1"), head_meta(18, "v2")] {
            let mut engine = packed_shard(vec![0xff; 16]);
            let head = next_fetch(&mut engine, (0, 0));
            engine.response_begin(head, &meta).unwrap();
            let live = next_fetch(&mut engine, (0, 16));
            assert_eq!(engine.fetch_validator(live), None);
            assert!(engine.query.as_ref().unwrap().retry_target.is_some());
        }
    }

    #[test]
    fn verified_fill_failed_head_does_not_publish() {
        let mut engine = packed_shard(vec![0xff; 16]);
        let head = next_fetch(&mut engine, (0, 0));
        engine.response_begin(head, &head_meta(18, "v1")).unwrap();
        engine.fetch_end(head, Err("interrupted".into()));
        assert!(matches!(
            engine.poll(WorkBudget::UNLIMITED),
            Action::Failed { .. }
        ));
        submit(&mut engine);
        let live = next_fetch(&mut engine, (0, 16));
        assert_eq!(engine.fetch_validator(live), None);
    }

    #[test]
    fn verified_fill_publishes_only_after_matching_head_completes() {
        let mut engine = packed_shard(vec![0xff; 16]);
        let head = next_fetch(&mut engine, (0, 0));
        engine.response_begin(head, &head_meta(18, "v1")).unwrap();
        let location = |e: &Engine| e.zarr.ready[&SourceId(1)].block_by_index(0, 0).unwrap();
        assert!(matches!(
            location(&engine),
            BlockLocation::Unresolved { .. }
        ));
        engine.fetch_end(head, Ok(()));
        assert!(matches!(
            location(&engine),
            BlockLocation::Fill { value: Some(0.0) }
        ));
    }

    #[test]
    fn dense_verified_shard_skips_head_and_failed_replay_terminalizes() {
        for status in [404, 412] {
            let mut engine = packed_shard([16u64.to_le_bytes(), 2u64.to_le_bytes()].concat());
            let data = next_fetch(&mut engine, (16, 2));
            assert_eq!(engine.fetch_validator(data), Some("v1"));
            let active = engine.query.as_mut().unwrap();
            let expected = active.id;
            active.retry_target = None;
            let mut meta = ResponseMeta::partial(16..18, 18);
            meta.status = status;
            assert!(engine.response_begin(data, &meta).is_err());
            assert!(engine.fetches.get(&data).is_none());
            loop {
                match engine.poll(WorkBudget::UNLIMITED) {
                    Action::Cancel { .. } => continue,
                    Action::Failed {
                        query,
                        err: ExecError::DecodeProtocol(_),
                    } if query == expected => break,
                    other => panic!("expected failed query, got {other:?}"),
                }
            }
            assert!(engine.query.is_none());
        }
    }

    #[test]
    fn live_shard_reopens_after_validator_change() {
        let mut engine = shard_engine();
        let shard = [16u64.to_le_bytes(), 2u64.to_le_bytes()].concat();
        for failure in [Some(206), Some(412), None] {
            let etag = if failure.is_some() { "\"a\"" } else { "\"b\"" };
            submit(&mut engine);
            let mut result = None;
            let mut finished = false;
            for _ in 0..30 {
                match engine.poll(WorkBudget::UNLIMITED) {
                    Action::Fetch {
                        id, offset, len, ..
                    } => {
                        let mut meta = ResponseMeta::partial(offset..offset + len, 18);
                        if offset == 0 {
                            assert_eq!(engine.fetch_validator(id), None);
                            assert_eq!(len, 16);
                            // A malformed first response must not pin its identity.
                            let mut bad = ResponseMeta::partial(1..16, 19);
                            bad.validator = Some("\"bad\"".into());
                            assert!(engine.response_begin(id, &bad).is_err());
                            assert_eq!(engine.fetch_validator(id), None);
                            meta.validator = Some(etag.into());
                            engine.response_begin(id, &meta).unwrap();
                            engine.ingest_bytes(id, &shard).unwrap();
                        } else {
                            assert_eq!((offset, len), (16, 2));
                            let pinned = engine.fetch_validator(id).unwrap();
                            assert_eq!(pinned, etag);
                            if let Some(status) = failure {
                                meta.status = status;
                                meta.validator = (status == 206).then(|| "\"b\"".into());
                                assert!(engine.response_begin(id, &meta).is_err());
                                continue;
                            }
                            meta.validator = Some("\"b\"".into());
                            engine.response_begin(id, &meta).unwrap();
                            engine.ingest_bytes(id, &42u16.to_le_bytes()).unwrap();
                        }
                        engine.fetch_end(id, Ok(()));
                    }
                    Action::Emit { token, data, .. } => {
                        result = Some(f32::from_le_bytes(data[..4].try_into().unwrap()));
                        engine.release(token);
                    }
                    Action::Failed { .. } if failure.is_some() => {
                        finished = true;
                        break;
                    }
                    Action::Done { .. } if failure.is_none() => {
                        finished = true;
                        break;
                    }
                    Action::Yield | Action::Cancel { .. } => (),
                    other => panic!("unexpected action {other:?}"),
                }
            }
            assert!(finished);
            assert_eq!(result, failure.is_none().then_some(42.));
        }
    }

    #[test]
    fn partial_band_chunks_share_one_decoder_and_count_once_per_unit() {
        let index = ZarrIndex::parse(br#"{
            "zarr_format":3, "node_type":"array", "data_type":"uint16",
            "shape":[4,2,3], "dimension_names":["band","y","x"], "fill_value":0,
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,3]}},
            "chunk_key_encoding":{"name":"v2"}, "codecs":[{"name":"bytes","configuration":{"endian":"little"}}]
        }"#).unwrap();
        let source = SourceId(1);
        let inputs = [2, 3].map(|band| rg_georef::ResolvedBinding {
            source,
            ifd: 0,
            band,
        });
        let mut plan = Plan::build(
            &BTreeMap::from([(source, index.geometry().clone())]),
            &inputs,
            Rect::new(0, 0, 3, 2),
            1,
            256,
        )
        .unwrap();
        let mut metadata = ZarrSources::default();
        metadata.ready.insert(source, index);
        let mut pages = ShardPages::new();
        metadata
            .bind_geometry(&mut plan, &mut pages, PixelFormat::Rgba8, 256)
            .unwrap();
        assert_eq!(plan.blocks.len(), 1);
        let block = plan.blocks.values().next().unwrap();
        assert_eq!(block.key.block_idx, 1);
        assert_eq!(block.spec.total_decoded_bytes().unwrap(), 24);
        assert_eq!(block.use_positions, [0, 1]);
        assert_eq!(block.total_uses, 2);
        for unit in &plan.units {
            assert_eq!(unit.deps.len(), 2);
            assert_eq!(unit.deps[0].block, unit.deps[1].block);
            assert_eq!((unit.deps[0].band_offset, unit.deps[1].band_offset), (0, 1));
        }
    }

    fn multiscale_fixture(level_count: usize) -> (Vec<u8>, BTreeMap<String, Vec<u8>>) {
        let datasets: Vec<String> = (0..level_count)
            .map(|i| format!(r#"{{"path":"s{i}"}}"#))
            .collect();
        let group = format!(
            r#"{{"zarr_format":3,"node_type":"group","attributes":{{"proj:epsg":3857,"bounds":[0,0,64,64],"multiscales":[{{"datasets":[{}]}}]}}}}"#,
            datasets.join(",")
        )
        .into_bytes();
        let mut levels = BTreeMap::new();
        for i in 0..level_count {
            let dim = 64usize >> i;
            let arr = format!(
                r#"{{"zarr_format":3,"node_type":"array","data_type":"uint16","shape":[{dim},{dim}],"dimension_names":["y","x"],"fill_value":0,"chunk_grid":{{"name":"regular","configuration":{{"chunk_shape":[{dim},{dim}]}}}},"chunk_key_encoding":{{"name":"v2"}},"codecs":[{{"name":"bytes","configuration":{{"endian":"little"}}}}]}}"#
            )
            .into_bytes();
            levels.insert(format!("s{i}"), arr);
        }
        (group, levels)
    }

    #[test]
    fn concurrent_child_metadata_discovery_bounds_inflight_and_is_deterministic() {
        let (group, levels) = multiscale_fixture(6);
        let expected = ZarrIndex::multiscale(&group, &levels).unwrap();

        let source = SourceId(1);
        let mut cfg = Config::default();
        cfg.max_inflight_fetches = 8;
        let mut engine = Engine::new(cfg);
        engine.declare_zarr(source);
        engine.submit(QuerySpec {
            inputs: vec![InputBinding::fixed(source, 0, 0)],
            window: Rect::new(0, 0, 1, 1),
            reproj: None,
            program: Program::compile(&Expr::band(0)).unwrap(),
            resample: ResampleMode::Nearest,
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        });

        let deliver = |engine: &mut Engine, id: FetchId, body: &[u8]| {
            let mut meta = ResponseMeta::partial(0..body.len() as u64, body.len() as u64);
            meta.validator = Some(format!("\"v-{}\"", id.0));
            engine.response_begin(id, &meta).unwrap();
            engine.ingest_bytes(id, body).unwrap();
            engine.fetch_end(id, Ok(()));
        };

        // 1. Root zarr.json must be fetched alone first.
        let root_id = match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id,
                source: s,
                object,
                ..
            } => {
                assert_eq!(s, source);
                assert_eq!(object, ObjectId::ROOT);
                assert_eq!(engine.object_key(source, object).as_deref(), Some("zarr.json"));
                id
            }
            other => panic!("expected root Fetch, got {other:?}"),
        };
        assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Idle));
        deliver(&mut engine, root_id, &group);

        // 2. Once root completes, up to MAX_CONCURRENT_CHILD_METADATA (4) child fetches launch concurrently.
        let mut inflight: Vec<(FetchId, ObjectId, String)> = Vec::new();
        loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source: s,
                    object,
                    ..
                } => {
                    assert_eq!(s, source);
                    let key = engine.object_key(source, object).unwrap();
                    inflight.push((id, object, key));
                }
                Action::Idle => break,
                other => panic!("unexpected action while filling child wave: {other:?}"),
            }
        }
        assert_eq!(inflight.len(), MAX_CONCURRENT_CHILD_METADATA);
        assert_eq!(
            inflight.iter().map(|(_, _, k)| k.as_str()).collect::<Vec<_>>(),
            vec!["s0/zarr.json", "s1/zarr.json", "s2/zarr.json", "s3/zarr.json"]
        );

        // 3. Complete children out of order (s3 and s1 first), triggering s4 and s5 while s0 and s2 remain in flight.
        let (_, _, k3) = inflight.remove(3);
        let s3_id = FetchId(root_id.0 + 4);
        assert_eq!(k3, "s3/zarr.json");
        deliver(&mut engine, s3_id, &levels["s3"]);

        let (s1_id, _, k1) = inflight.remove(1);
        assert_eq!(k1, "s1/zarr.json");
        deliver(&mut engine, s1_id, &levels["s1"]);

        loop {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source: s,
                    object,
                    ..
                } => {
                    assert_eq!(s, source);
                    let key = engine.object_key(source, object).unwrap();
                    inflight.push((id, object, key));
                }
                Action::Idle => break,
                other => panic!("unexpected action while refilling child wave: {other:?}"),
            }
        }
        assert_eq!(inflight.len(), MAX_CONCURRENT_CHILD_METADATA);
        assert_eq!(
            inflight.iter().map(|(_, _, k)| k.as_str()).collect::<Vec<_>>(),
            vec!["s0/zarr.json", "s2/zarr.json", "s4/zarr.json", "s5/zarr.json"]
        );

        // 4. Complete remaining children in reverse order (s5, s4, s2, s0).
        while let Some((id, _, key)) = inflight.pop() {
            let level_name = key.strip_suffix("/zarr.json").unwrap();
            deliver(&mut engine, id, &levels[level_name]);
        }

        // 5. Discovery completes deterministically with the exact same multiscale geometry.
        assert!(!engine.zarr.discovering(source));
        let ready = engine.zarr.ready.get(&source).expect("zarr index ready");
        assert_eq!(ready.geometry().ifds.len(), expected.geometry().ifds.len());
        for (actual_ifd, expected_ifd) in ready
            .geometry()
            .ifds
            .iter()
            .zip(expected.geometry().ifds.iter())
        {
            assert_eq!(
                (actual_ifd.width, actual_ifd.height),
                (expected_ifd.width, expected_ifd.height)
            );
        }
    }

    #[test]
    fn concurrent_discovery_discards_inflight_fetches_on_external_replacement() {
        let (group, levels) = multiscale_fixture(5);
        let ready_index = ZarrIndex::multiscale(&group, &levels).unwrap();

        let source = SourceId(1);
        let mut cfg = Config::default();
        cfg.max_inflight_fetches = 8;
        let mut engine = Engine::new(cfg);
        engine.declare_zarr(source);
        engine.submit(QuerySpec {
            inputs: vec![InputBinding::fixed(source, 0, 0)],
            window: Rect::new(0, 0, 1, 1),
            reproj: None,
            program: Program::compile(&Expr::band(0)).unwrap(),
            resample: ResampleMode::Nearest,
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        });

        let root_id = match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch { id, .. } => id,
            other => panic!("expected root Fetch, got {other:?}"),
        };
        let meta = ResponseMeta::partial(0..group.len() as u64, group.len() as u64);
        engine.response_begin(root_id, &meta).unwrap();
        engine.ingest_bytes(root_id, &group).unwrap();
        engine.fetch_end(root_id, Ok(()));

        let mut launched = 0;
        while let Action::Fetch { .. } = engine.poll(WorkBudget::UNLIMITED) {
            launched += 1;
        }
        assert_eq!(launched, MAX_CONCURRENT_CHILD_METADATA);
        assert_eq!(engine.fetches.len(), MAX_CONCURRENT_CHILD_METADATA);

        // External registration while 4 child fetches are in flight must discard all 4 cleanly.
        engine.register_zarr_source(source, ready_index);
        assert!(engine.fetches.is_empty());
        assert!(!engine.zarr.discovering(source));
        assert!(engine.zarr.ready.contains_key(&source));
    }

    #[test]
    fn malformed_packed_child_before_live_sibling_recovers_via_live_discovery() {
        let (group, levels) = multiscale_fixture(2);
        let expected = ZarrIndex::multiscale(&group, &levels).unwrap();

        let source = SourceId(1);
        let mut cfg = Config::default();
        cfg.max_inflight_fetches = 8;
        let mut engine = Engine::new(cfg);
        engine.declare_zarr(source);
        // Offer a malformed packed s0/zarr.json while s1/zarr.json is fetched live.
        assert!(engine.offer_zarr_document(
            source,
            "s0/zarr.json",
            b"{not valid json".to_vec(),
            None,
            PackTrust::Unverified,
        ));
        engine.submit(QuerySpec {
            inputs: vec![InputBinding::fixed(source, 0, 0)],
            window: Rect::new(0, 0, 1, 1),
            reproj: None,
            program: Program::compile(&Expr::band(0)).unwrap(),
            resample: ResampleMode::Nearest,
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        });

        let deliver = |engine: &mut Engine, id: FetchId, body: &[u8]| {
            let mut meta = ResponseMeta::partial(0..body.len() as u64, body.len() as u64);
            meta.validator = Some(format!("\"v-{}\"", id.0));
            engine.response_begin(id, &meta).unwrap();
            engine.ingest_bytes(id, body).unwrap();
            engine.fetch_end(id, Ok(()));
        };

        // 1. Live root zarr.json completes first.
        let root_id = match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch { id, object, .. } => {
                assert_eq!(object, ObjectId::ROOT);
                id
            }
            other => panic!("expected root Fetch, got {other:?}"),
        };
        deliver(&mut engine, root_id, &group);

        // 2. Malformed packed s0/zarr.json is replayed first (Action::Yield), then live s1/zarr.json is fetched.
        assert!(matches!(engine.poll(WorkBudget::UNLIMITED), Action::Yield));
        let s1_id = match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch { id, object, .. } => {
                assert_eq!(
                    engine.object_key(source, object).as_deref(),
                    Some("s1/zarr.json")
                );
                id
            }
            other => panic!("expected live s1/zarr.json Fetch, got {other:?}"),
        };

        // 3. Valid live sibling s1/zarr.json finishes last -> ZarrIndex::multiscale fails on malformed packed s0,
        //    which must reset discovery and recover via live fetches instead of failing the query.
        deliver(&mut engine, s1_id, &levels["s1"]);
        assert!(engine.zarr.discovering(source));

        // 4. Live recovery re-fetches zarr.json, s0/zarr.json, and s1/zarr.json and completes cleanly.
        let mut live_fetches = Vec::new();
        for _ in 0..16 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch { id, object, .. } => {
                    let key = engine.object_key(source, object).unwrap();
                    live_fetches.push(key.clone());
                    let body = if key == "zarr.json" {
                        &group
                    } else {
                        &levels[key.strip_suffix("/zarr.json").unwrap()]
                    };
                    deliver(&mut engine, id, body);
                    if !engine.zarr.discovering(source) {
                        break;
                    }
                }
                Action::Yield => continue,
                other @ Action::Failed { .. } => panic!("query should recover, not fail: {other:?}"),
                other => panic!("unexpected action during live recovery: {other:?}"),
            }
        }
        assert_eq!(live_fetches, vec!["zarr.json", "s0/zarr.json", "s1/zarr.json"]);
        assert!(!engine.zarr.discovering(source));
        let ready = engine.zarr.ready.get(&source).expect("zarr index ready after live recovery");
        assert_eq!(ready.geometry().ifds.len(), expected.geometry().ifds.len());
    }

    #[test]
    fn background_zarr_shard_validator_change_fails_live_query() {
        let index = ZarrIndex::parse(br#"{
            "zarr_format":3, "node_type":"array", "data_type":"uint16",
            "shape":[1,1,1], "dimension_names":["band","y","x"], "fill_value":0,
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,1,1]}},
            "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
            "codecs":[{"name":"sharding_indexed","configuration":{
                "chunk_shape":[1,1,1], "codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}]
            }}],
            "attributes":{"spatial:bbox":[0,0,1,1],"proj:code":"EPSG:3857"}
        }"#).unwrap();
        let source = SourceId(1);
        let mut engine = Engine::new(Config::default());
        engine.register_zarr_source(source, index);
        let object = ObjectId(1);
        engine.zarr.objects.insert(
            (source, object),
            ObjectMeta {
                size: Some(32),
                validator: Some("\"v1\"".into()),
                packed: false,
                require_validator: false,
                pending_prefix: None,
            },
        );
        let q = engine.submit(QuerySpec {
            inputs: vec![InputBinding::fixed(source, 0, 0)],
            window: Rect::new(0, 0, 1, 1),
            reproj: None,
            resample: ResampleMode::Nearest,
            program: Program::compile(&Expr::band(0)).unwrap(),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        });
        let bg = FetchId(77);
        let mut fetch = Fetch::blocks(
            source,
            0..32,
            vec![CoalescedBlock {
                key: BlockKey {
                    source,
                    ifd: 0,
                    block_idx: 0,
                },
                object,
                offset: 0,
                len: 32,
            }],
            FetchOwner::Draining,
            DrainPolicy::MULTIPLEXED,
        )
        .issued();
        fetch.object = object;
        engine.fetches.insert(bg, fetch);

        let meta = ResponseMeta {
            status: 412,
            content_range_start: None,
            content_range_end_inclusive: None,
            content_length: Some(0),
            complete_length: None,
            validator: None,
        };
        assert!(matches!(
            engine.response_begin(bg, &meta),
            Err(ExecError::RangeContract(id, _)) if id == bg
        ));
        assert!(engine.query.is_none());
        assert!(engine.pending_actions.iter().any(|a| matches!(
            a,
            Action::Failed {
                query,
                err: ExecError::SourceReplaced(s),
            } if *query == q && *s == source
        )));
    }

    #[test]
    fn stale_zarr_shard_replay_does_not_leak_residency_cancellation() {
        let index = ZarrIndex::parse(br#"{
            "zarr_format":3, "node_type":"array", "data_type":"uint16",
            "shape":[1,1,1], "dimension_names":["band","y","x"], "fill_value":0,
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,1,1]}},
            "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
            "codecs":[{"name":"sharding_indexed","configuration":{
                "chunk_shape":[1,1,1], "codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}]
            }}],
            "attributes":{"spatial:bbox":[0,0,1,1],"proj:code":"EPSG:3857"}
        }"#).unwrap();
        let source = SourceId(1);
        let mut engine = Engine::new(Config::default());
        engine.set_ledger_residency(true);
        engine.set_paged_native(true, 256);
        engine.register_zarr_source(source, index);

        let program = Program::compile(&Expr::band(0)).unwrap();
        let q = engine.submit_native_camera(
            vec![InputBinding::fixed(source, 0, 0)],
            Camera3857 {
                bounds: [0.0, 0.0, 1.0, 1.0],
                width: 1,
                height: 1,
            },
            program,
            Vec::new(),
        );
        // Step until the shard index fetch is issued, while keeping the queued manifest undelivered.
        let mut shard_fetch = None;
        for _ in 0..8 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch { id, object, .. } if object != ObjectId::ROOT => {
                    shard_fetch = Some((id, object));
                    break;
                }
                Action::NativeView(_) | Action::Yield => {}
                other => panic!("unexpected action {other:?}"),
            }
        }
        let (fetch_id, object) = shard_fetch.expect("shard fetch issued");
        // Mark the shard as packed so 412 triggers `ReplayCause::StaleZarrShard`,
        // and queue a fresh pending view in residency so `invalidate(source)` drops it.
        engine.zarr.objects.insert(
            (source, object),
            ObjectMeta {
                size: Some(32),
                validator: Some("\"packed\"".into()),
                packed: true,
                require_validator: false,
                pending_prefix: None,
            },
        );
        let group = engine.residency.group(&[InputBinding::fixed(source, 0, 0)]);
        let _ = engine.residency.plan_paged_view(
            q,
            64 << 20,
            group,
            &[crate::page_residency::PagedTile {
                id: 0,
                coord: rg_core::TileCoord { ifd: 0, tx: 0, ty: 0 },
                rect: Rect::new(0, 0, 1, 1),
                root: false,
            }],
            None,
            None,
            &[crate::page_residency::LevelGeometry {
                dims: [1, 1],
                tile: [1, 1],
            }],
            false,
        );
        assert!(engine.residency.has_pending());

        let meta = ResponseMeta {
            status: 412,
            content_range_start: None,
            content_range_end_inclusive: None,
            content_length: Some(0),
            complete_length: None,
            validator: None,
        };
        engine.response_begin(fetch_id, &meta).unwrap();
        assert_eq!(engine.take_residency_cancellation(), None);
        assert_eq!(engine.query.as_ref().map(|q| q.id), Some(q));
    }
}
