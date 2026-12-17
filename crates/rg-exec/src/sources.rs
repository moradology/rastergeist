//! Source metadata table: one `SourceEntry` per source, parsing or ready.

use super::*;
use rg_core::ReadRequest;
use rg_format::probe::SourceProbe;
use std::cell::OnceCell;

// BlockKey sorts by source first. A cold pan should only visit the retiring
// source's blocks in each of the two warm stores.
pub(super) fn source_blocks(source: SourceId) -> std::ops::RangeInclusive<BlockKey> {
    BlockKey {
        source,
        ifd: 0,
        block_idx: 0,
    }..=BlockKey {
        source,
        ifd: u16::MAX,
        block_idx: u32::MAX,
    }
}

use rg_format::source::tiff::index_fits;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexOrigin {
    #[default]
    Probed,
    Pack {
        pack_rev: [u8; 16],
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PackTrust {
    #[default]
    Verified,
    Unverified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallStatus {
    Installed,
    Partial,
    Rejected,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum PinOutcome {
    Accepted,
    Changed(String),
    PackStale,
}

#[derive(Default)]
struct ObjectIdentity {
    trust: PackTrust,
    modified: Option<String>,
    origin: IndexOrigin,
    size: Option<u64>,
    /// Only an observed response may authorize using a sidecar to omit all I/O.
    confirmed_validator: Option<String>,
    response_observed: bool,
}

/// Lifecycle of one source's metadata. A source is either still being parsed or
/// ready; derived caches live inside `Ready`, so replacing the entry drops them.
pub(crate) enum SourceEntry {
    Parsing {
        parser: SourceProbe,
        /// Header ranges awaiting dispatch (FIFO per source).
        queued: VecDeque<ReadRequest>,
        /// The parser has new bytes (or has not run yet) and must be polled.
        poll_needed: bool,
        /// Validator pinned by metadata responses; carried into `Ready`.
        validator: Option<String>,
    },
    Ready {
        // The parsed index itself lives in `SourceTable::indices` so planners can
        // borrow a plain `BTreeMap<SourceId, SourceIndex>`; it is always present
        // exactly when the entry is `Ready`.
        validator: Option<String>,
        index_bytes: u64,
        identity_queued: bool,
        level_boundaries: OnceCell<Vec<u64>>,
        dense_levels: OnceCell<Vec<bool>>,
        crs: OnceCell<Option<CrsModel>>,
    },
}

#[derive(Default)]
struct CacheRecord {
    used: u64,
    bytes: u64,
}

#[derive(Default)]
pub(crate) struct SourceTable {
    // Only reconstructible COG metadata participates in the LRU.
    cache: BTreeMap<SourceId, CacheRecord>,
    clock: u64,
    bytes: u64,
    entries: BTreeMap<SourceId, SourceEntry>,
    identities: BTreeMap<SourceId, ObjectIdentity>,
    stats: BTreeMap<SourceId, rg_format::stats::BlockStatsTable>,
    indices: BTreeMap<SourceId, SourceIndex>,
    readers: BTreeMap<SourceId, Box<dyn Fn() -> SourceProbe + Send + Sync>>,
    pub(super) children: BTreeMap<(SourceId, rg_core::ObjectId), (Option<String>, Option<u64>)>,
    #[cfg(feature = "format-virtual-zarr")]
    active_job_bytes: BTreeMap<SourceId, u64>,
}

impl SourceTable {
    fn charge(&mut self, id: SourceId) {
        let mut bytes = 0u64;
        if let Some(entry) = self.entries.get(&id) {
            bytes = size_of::<SourceEntry>() as u64 + self.validator(id).map_or(0, str::len) as u64;
            bytes = bytes.saturating_add(match entry {
                SourceEntry::Parsing { parser, queued, .. } => {
                    parser.retained_meta_bytes() as u64
                        + (queued.capacity() * size_of::<ReadRequest>()) as u64
                }
                SourceEntry::Ready {
                    index_bytes,
                    level_boundaries,
                    dense_levels,
                    ..
                } => {
                    let boundaries = level_boundaries
                        .get()
                        .map_or(0, |v| v.capacity() * size_of::<u64>());
                    #[cfg(feature = "format-virtual-zarr")]
                    let live_index_bytes = self
                        .indices
                        .get(&id)
                        .map_or(*index_bytes, SourceIndex::retained_meta_bytes);
                    #[cfg(not(feature = "format-virtual-zarr"))]
                    let live_index_bytes = *index_bytes;
                    live_index_bytes
                        .saturating_add(boundaries as u64)
                        .saturating_add(dense_levels.get().map_or(0, Vec::capacity) as u64)
                }
            });
        }
        if let Some(identity) = self.identities.get(&id) {
            bytes = bytes
                .saturating_add(size_of::<ObjectIdentity>() as u64)
                .saturating_add(identity.modified.as_ref().map_or(0, String::capacity) as u64)
                .saturating_add(
                    identity
                        .confirmed_validator
                        .as_ref()
                        .map_or(0, String::capacity) as u64,
                );
        }
        if let Some(stats) = self.stats.get(&id) {
            bytes = bytes.saturating_add(stats.retained_meta_bytes() as u64);
        }
        #[cfg(feature = "format-virtual-zarr")]
        {
            for ((sid, _), (val, _)) in self
                .children
                .range((id, rg_core::ObjectId(0))..=(id, rg_core::ObjectId(u32::MAX)))
            {
                if *sid == id {
                    bytes = bytes
                        .saturating_add(32)
                        .saturating_add(val.as_ref().map_or(0, String::capacity) as u64);
                }
            }
            if let Some(&job_bytes) = self.active_job_bytes.get(&id) {
                bytes = bytes.saturating_add(job_bytes);
            }
        }
        let record = self.cache.entry(id).or_default();
        self.bytes = self
            .bytes
            .saturating_sub(record.bytes)
            .saturating_add(bytes);
        record.bytes = bytes;
    }

    pub(super) fn touch(&mut self, id: SourceId) {
        if let Some(record) = self.cache.get_mut(&id) {
            self.clock += 1;
            record.used = self.clock;
        }
    }

    fn admit(&mut self, id: SourceId) {
        // A COG re-probe cannot reconstruct an externally supplied directory.
        if matches!(self.index(id), Some(SourceIndex::Indexed(_)))
            && !self.readers.contains_key(&id)
        {
            return;
        }
        self.charge(id);
        self.touch(id);
    }

    /// Include lazily materialized level tables and response identities.
    pub(super) fn refresh_charges(&mut self, inputs: &[InputBinding]) {
        for input in inputs {
            if self.cache.contains_key(&input.source) {
                self.charge(input.source);
            }
        }
    }

    #[cfg(feature = "format-virtual-zarr")]
    pub(super) fn refresh_source_charge(&mut self, id: SourceId) {
        if self.cache.contains_key(&id) {
            self.charge(id);
        }
    }

    #[cfg(feature = "format-virtual-zarr")]
    pub(super) fn set_active_job_bytes(&mut self, id: SourceId, bytes: u64) {
        if bytes == 0 {
            self.active_job_bytes.remove(&id);
        } else {
            self.active_job_bytes.insert(id, bytes);
        }
        self.refresh_source_charge(id);
    }

    #[cfg(feature = "format-virtual-zarr")]
    pub(super) fn clear_active_job_bytes(&mut self) {
        let ids: Vec<SourceId> = self.active_job_bytes.keys().copied().collect();
        self.active_job_bytes.clear();
        for id in ids {
            self.refresh_source_charge(id);
        }
    }

    fn uncharge(&mut self, id: SourceId) {
        if let Some(record) = self.cache.remove(&id) {
            self.bytes = self.bytes.saturating_sub(record.bytes);
        }
    }

    /// Ready indices, for planners.
    pub(crate) fn indices(&self) -> &BTreeMap<SourceId, SourceIndex> {
        &self.indices
    }

    // Registration and probing preserve all TIFF metadata. Only numeric
    // queries constrain the selected levels, regardless of index origin.
    pub(super) fn validate_scalar_level(&self, id: SourceId, ifd: u16) -> Result<(), PlanError> {
        if let Some(level) = self.index(id).and_then(|index| index.level(ifd)) {
            rg_plan::validate_scalar_type(id, ifd, level.sample_type)?;
        }
        Ok(())
    }

    pub(crate) fn index(&self, id: SourceId) -> Option<&SourceIndex> {
        self.indices.get(&id)
    }

    pub(super) fn reader(&self, id: SourceId) -> Option<&dyn rg_format::DirectoryReader> {
        match self.index(id)? {
            SourceIndex::Indexed(i) => i.reader(),
            _ => None,
        }
    }
    pub(super) fn zarr(&self, id: SourceId) -> Option<&rg_format::ZarrIndex> {
        if let SourceIndex::Zarr(index) = self.indices.get(&id)? {
            Some(index)
        } else {
            None
        }
    }
    pub(super) fn zarr_mut(&mut self, id: SourceId) -> Option<&mut rg_format::ZarrIndex> {
        if let SourceIndex::Zarr(index) = self.indices.get_mut(&id)? {
            Some(index)
        } else {
            None
        }
    }
    pub(crate) fn is_ready(&self, id: SourceId) -> bool {
        self.indices.contains_key(&id)
    }

    pub(crate) fn is_parsing(&self, id: SourceId) -> bool {
        matches!(self.entries.get(&id), Some(SourceEntry::Parsing { .. }))
    }

    /// Cache once per source revision, so a warm formula edit never scans a
    /// full COG tile directory while negotiating the in-band validity port.
    pub fn dense_level(&self, id: SourceId, ifd: u16) -> bool {
        let Some(SourceEntry::Ready { dense_levels, .. }) = self.entries.get(&id) else {
            return false;
        };
        dense_levels.get_or_init(|| {
            let source = &self.indices[&id];
            (0..source.levels())
                .map(|l| source.dense(l as u16))
                .collect()
        })[usize::from(ifd)]
    }

    pub(crate) fn first_ready(&self) -> Option<SourceId> {
        self.indices.keys().next().copied()
    }

    /// Only the parser that observed the object can carry its identity into Ready.
    pub(super) fn finish_parse(&mut self, id: SourceId, index: impl Into<SourceIndex>) {
        let Some(SourceEntry::Parsing { validator, .. }) = self.entries.get_mut(&id) else {
            unreachable!("only a parsing source can complete");
        };
        let validator = validator.take();
        self.set_ready(id, index.into(), validator);
        self.admit(id);
    }

    /// External registration supersedes both in-flight parses and ready indices.
    pub(super) fn install_external(&mut self, id: SourceId, index: impl Into<SourceIndex>) -> bool {
        let replaced = self.entries.contains_key(&id);
        self.readers.remove(&id);
        if replaced {
            self.children.retain(|(s, _), _| *s != id);
            self.identities.remove(&id);
            self.stats.remove(&id);
        }
        self.uncharge(id);
        self.set_ready(id, index.into(), None);
        replaced
    }

    fn set_ready(&mut self, id: SourceId, index: SourceIndex, validator: Option<String>) {
        self.entries.insert(
            id,
            SourceEntry::Ready {
                validator,
                index_bytes: index.retained_meta_bytes(),
                identity_queued: false,
                level_boundaries: OnceCell::new(),
                dense_levels: OnceCell::new(),
                crs: OnceCell::new(),
            },
        );
        self.indices.insert(id, index);
    }

    /// Ensure a not-yet-ready source is parsing and due for a poll.
    pub(crate) fn want_parse(&mut self, id: SourceId) {
        match self
            .entries
            .entry(id)
            .or_insert_with(|| SourceEntry::Parsing {
                parser: self
                    .readers
                    .get(&id)
                    .map_or_else(SourceProbe::default, |make| make()),
                queued: VecDeque::new(),
                poll_needed: true,
                validator: None,
            }) {
            SourceEntry::Parsing { poll_needed, .. } => *poll_needed = true,
            SourceEntry::Ready { .. } => return,
        }
        self.admit(id);
    }

    pub(crate) fn any_poll_needed(&self) -> bool {
        self.entries.values().any(|e| {
            matches!(
                e,
                SourceEntry::Parsing {
                    poll_needed: true,
                    ..
                }
            )
        })
    }

    pub(crate) fn poll_needed_ids(&self) -> Vec<SourceId> {
        self.entries
            .iter()
            .filter(|(_, e)| {
                matches!(
                    e,
                    SourceEntry::Parsing {
                        poll_needed: true,
                        ..
                    }
                )
            })
            .map(|(&id, _)| id)
            .collect()
    }

    pub(crate) fn has_queued(&self, id: SourceId) -> bool {
        matches!(self.entries.get(&id), Some(SourceEntry::Parsing { queued, .. }) if !queued.is_empty())
    }

    pub(crate) fn parser_mut(&mut self, id: SourceId) -> Option<&mut SourceProbe> {
        match self.entries.get_mut(&id) {
            Some(SourceEntry::Parsing { parser, .. }) => Some(parser),
            _ => None,
        }
    }

    /// The parser asked for ranges: stop polling until their bytes arrive.
    pub(crate) fn queue_ranges(&mut self, id: SourceId, ranges: Vec<ReadRequest>) {
        if let Some(SourceEntry::Parsing {
            queued,
            poll_needed,
            ..
        }) = self.entries.get_mut(&id)
        {
            *poll_needed = false;
            queued.extend(ranges);
        }
    }

    /// Feed a fetched header chunk to a still-parsing source.
    pub(crate) fn push_chunk(
        &mut self,
        id: SourceId,
        request: ReadRequest,
        buf: Vec<u8>,
    ) -> Result<(), FormatError> {
        if let Some(SourceEntry::Parsing {
            parser,
            validator,
            poll_needed,
            ..
        }) = self.entries.get_mut(&id)
        {
            let (size, pin) = if request.object == rg_core::ObjectId::ROOT {
                (
                    self.identities.get(&id).and_then(|i| i.size),
                    validator.as_deref(),
                )
            } else {
                self.children
                    .get(&(id, request.object))
                    .map_or((None, None), |(v, n)| (*n, v.as_deref()))
            };
            parser.push(
                request,
                rg_format::probe::ProbeResponse {
                    size,
                    validator: pin,
                },
                buf,
            )?;
            *poll_needed = true;
            self.charge(id);
        }
        Ok(())
    }

    #[cfg(feature = "format-virtual-zarr")]
    pub(crate) fn allows_missing(&self, id: SourceId, request: ReadRequest) -> bool {
        match self.entries.get(&id) {
            Some(SourceEntry::Parsing { parser, .. }) => parser.allows_missing(request),
            _ => false,
        }
    }

    #[cfg(feature = "format-virtual-zarr")]
    pub(crate) fn push_missing(
        &mut self,
        id: SourceId,
        request: ReadRequest,
    ) -> Result<(), FormatError> {
        if let Some(SourceEntry::Parsing {
            parser,
            poll_needed,
            ..
        }) = self.entries.get_mut(&id)
        {
            parser.push_missing(request)?;
            *poll_needed = true;
            self.charge(id);
        }
        Ok(())
    }

    /// Queued header ranges in dispatch order (sources ascending, FIFO within).
    pub(crate) fn queued_sources(&self) -> Vec<SourceId> {
        let mut out = Vec::new();
        for (&id, e) in &self.entries {
            if let SourceEntry::Parsing { queued, .. } = e {
                out.extend(std::iter::repeat_n(id, queued.len()));
            } else if matches!(
                e,
                SourceEntry::Ready {
                    identity_queued: true,
                    ..
                }
            ) {
                out.push(id);
            }
        }
        out
    }

    /// Remove the `pos`th range of `queued_sources` order.
    pub(crate) fn take_queued(&mut self, mut pos: usize) -> Option<(SourceId, ReadRequest)> {
        for (&id, e) in &mut self.entries {
            if let SourceEntry::Parsing { queued, .. } = e {
                if pos < queued.len() {
                    let r = queued.remove(pos)?;
                    return Some((id, r));
                }
                pos -= queued.len();
            } else if let SourceEntry::Ready {
                identity_queued: queued @ true,
                ..
            } = e
            {
                if pos == 0 {
                    *queued = false;
                    return Some((
                        id,
                        ReadRequest {
                            object: rg_core::ObjectId::ROOT,
                            mode: rg_core::FetchMode::Range,
                            offset: 0,
                            len: 1,
                        },
                    ));
                }
                pos -= 1;
            }
        }
        None
    }

    pub(crate) fn validator(&self, id: SourceId) -> Option<&str> {
        match self.entries.get(&id)? {
            SourceEntry::Parsing { validator, .. } | SourceEntry::Ready { validator, .. } => {
                validator.as_deref()
            }
        }
    }

    pub(super) fn packed(&self, id: SourceId) -> bool {
        self.identities
            .get(&id)
            .is_some_and(|i| matches!(i.origin, IndexOrigin::Pack { .. }))
    }

    /// Geometry from a pack can authorize a skipped read only after a live
    /// response matched the packed validator and object length.
    pub(super) fn geometry_confirmed(&self, id: SourceId) -> bool {
        !self.packed(id)
            || self
                .identities
                .get(&id)
                .is_some_and(|i| i.trust == PackTrust::Verified && i.confirmed_validator.is_some())
    }

    pub(super) fn needs_identity(&self, id: SourceId) -> bool {
        self.identities.get(&id).is_some_and(|i| {
            matches!(i.origin, IndexOrigin::Pack { .. })
                && i.trust == PackTrust::Verified
                && !i.response_observed
        })
    }

    /// Validate a packed object when the plan cannot use block response headers.
    pub(super) fn queue_identity(&mut self, id: SourceId) -> bool {
        if self.needs_identity(id)
            && let Some(SourceEntry::Ready {
                identity_queued, ..
            }) = self.entries.get_mut(&id)
        {
            *identity_queued = true;
            return true;
        }
        false
    }

    pub(super) fn packed_index_fits(&self, id: SourceId, index: &CogIndex) -> bool {
        self.identities
            .get(&id)
            .filter(|i| matches!(i.origin, IndexOrigin::Pack { .. }))
            .and_then(|i| i.size)
            .is_none_or(|size| index_fits(index, size))
    }

    fn install_snapshot(
        &mut self,
        id: SourceId,
        chunks: impl IntoIterator<Item = (u64, Vec<u8>)>,
        validator: Option<String>,
        size: u64,
        origin: IndexOrigin,
    ) -> InstallStatus {
        // A late page must never replace an in-flight live parser or a warm index.
        if self.entries.contains_key(&id) {
            return InstallStatus::Rejected;
        }
        let mut parser = SparseCogParser::new();
        for (offset, bytes) in chunks {
            if offset
                .checked_add(bytes.len() as u64)
                .is_none_or(|end| end > size)
            {
                return InstallStatus::Rejected;
            }
            parser.push_chunk(offset, bytes);
        }
        let parsed = match parser.poll_parse(16 * 1024) {
            Ok(value) => value,
            Err(_) => return InstallStatus::Rejected,
        };
        if let SparseParseResult::Complete(index) = &parsed
            && !index_fits(index, size)
        {
            return InstallStatus::Rejected;
        }
        self.entries.insert(
            id,
            SourceEntry::Parsing {
                parser: SourceProbe::Tiff(parser),
                queued: VecDeque::new(),
                poll_needed: false,
                validator,
            },
        );
        self.identities.insert(
            id,
            ObjectIdentity {
                origin,
                size: Some(size),
                ..ObjectIdentity::default()
            },
        );
        match parsed {
            SparseParseResult::Complete(index) => {
                self.finish_parse(id, *index);
                InstallStatus::Installed
            }
            // Poll again on demand. A spatial page may contain assets outside the query.
            SparseParseResult::NeedsRanges(_) => {
                self.admit(id);
                InstallStatus::Partial
            }
        }
    }

    pub(super) fn pin_validator(&self, id: SourceId, meta: &ResponseMeta) -> PinOutcome {
        let slot = match self.entries.get(&id) {
            Some(SourceEntry::Parsing { validator, .. })
            | Some(SourceEntry::Ready { validator, .. }) => validator,
            None => return PinOutcome::Accepted,
        };
        let identity = self.identities.get(&id);
        let size_changed = identity
            .and_then(|i| i.size)
            .zip(meta.complete_length)
            .is_some_and(|(a, b)| a != b);
        if let Some(i) = identity.filter(|i| matches!(i.origin, IndexOrigin::Pack { .. })) {
            if size_changed || matches!(meta.status, 412 | 416) {
                return PinOutcome::PackStale;
            }
            let matches = match meta.validator.as_deref() {
                // An opt-in to an opaque origin still checks every exposed validator.
                None => i.trust == PackTrust::Unverified,
                Some(v) if slot.as_deref() == Some(v) && v.starts_with('"') => true,
                Some(v) if i.modified.as_deref() == Some(v) || slot.as_deref() == Some(v) => {
                    meta.complete_length.is_some() || i.trust == PackTrust::Unverified
                }
                Some(_) => slot.is_none() && i.trust == PackTrust::Unverified,
            };
            return if matches {
                PinOutcome::Accepted
            } else {
                PinOutcome::PackStale
            };
        }
        if size_changed {
            return PinOutcome::Changed("object size".into());
        }
        if meta.status == 412 {
            return PinOutcome::Changed("HTTP 412".into());
        }
        if matches!(meta.status, 200 | 206)
            && let Some(pinned) = slot
            && meta.validator.as_ref() != Some(pinned)
        {
            return PinOutcome::Changed(pinned.clone());
        }
        PinOutcome::Accepted
    }

    pub(super) fn observe_response(&mut self, id: SourceId, meta: &ResponseMeta) {
        let Some(SourceEntry::Parsing { validator, .. } | SourceEntry::Ready { validator, .. }) =
            self.entries.get_mut(&id)
        else {
            return;
        };
        if validator.is_none() {
            validator.clone_from(&meta.validator);
        }
        let identity = self.identities.entry(id).or_default();
        identity.response_observed = true;
        if let Some(n) = meta.complete_length.or_else(|| {
            (meta.status == 200)
                .then_some(meta.content_length)
                .flatten()
        }) {
            identity.size = Some(n);
            if let Some(v) = meta
                .validator
                .as_ref()
                .filter(|v| !v.is_empty() && !v.starts_with("W/"))
                && identity.confirmed_validator.as_ref() != Some(v)
            {
                identity.confirmed_validator = Some(v.clone());
            }
        }
    }

    pub(crate) fn attach_stats(
        &mut self,
        id: SourceId,
        table: rg_format::stats::BlockStatsTable,
    ) -> bool {
        let view = table.view();
        if view.validator.is_empty()
            || self.validator(id).is_some_and(|v| v != view.validator)
                && self.identities.get(&id).and_then(|i| i.modified.as_deref())
                    != Some(view.validator)
            || self
                .identities
                .get(&id)
                .and_then(|i| i.size)
                .is_some_and(|n| n != view.object_size)
        {
            return false;
        }
        self.stats.insert(id, table);
        true
    }

    pub(crate) fn stats(&self, id: SourceId) -> Option<&rg_format::stats::BlockStatsTable> {
        let table = self.stats.get(&id)?;
        let view = table.view();
        let identity = self.identities.get(&id)?;
        (identity.size == Some(view.object_size)
            && identity.confirmed_validator.as_deref() == Some(view.validator))
        .then_some(table)
    }

    /// Stats usable for approximate provisional stretch: live-confirmed stats, or
    /// cold verified pack-origin stats whose recorded validator and size match
    /// before the first live response arrives. Never used for pruning.
    pub(crate) fn provisional_stats(
        &self,
        id: SourceId,
    ) -> Option<&rg_format::stats::BlockStatsTable> {
        if let Some(table) = self.stats(id) {
            return Some(table);
        }
        let table = self.stats.get(&id)?;
        let view = table.view();
        let identity = self.identities.get(&id)?;
        let validator_matches = self.validator(id) == Some(view.validator)
            || identity.modified.as_deref() == Some(view.validator);
        (matches!(identity.origin, IndexOrigin::Pack { .. })
            && identity.trust == PackTrust::Verified
            && !identity.response_observed
            && !view.validator.is_empty()
            && identity.size == Some(view.object_size)
            && validator_matches)
            .then_some(table)
    }

    pub(crate) fn has_stats(&self) -> bool {
        !self.stats.is_empty()
    }

    pub(super) fn remove(&mut self, id: SourceId) {
        self.children.retain(|(s, _), _| *s != id);
        #[cfg(feature = "format-virtual-zarr")]
        self.active_job_bytes.remove(&id);
        self.uncharge(id);
        self.entries.remove(&id);
        self.indices.remove(&id);
        self.identities.remove(&id);
        self.stats.remove(&id);
    }

    /// Keep recorded bytes across view changes. An abandoned partial source becomes
    /// dormant until a new query requests it, so it never holds up unrelated sources.
    /// Sources in `keep` also retain their in-progress `Parsing` state so in-flight
    /// metadata fetches survive a superseding query that still references them.
    pub(crate) fn drop_parsing_except(
        &mut self,
        keep: Option<&std::collections::BTreeSet<SourceId>>,
    ) {
        self.entries.retain(|id, e| {
            if let SourceEntry::Ready {
                identity_queued, ..
            } = e
            {
                *identity_queued = false;
                return true;
            }
            if let SourceEntry::Parsing {
                queued,
                poll_needed,
                ..
            } = e
                && (keep.is_some_and(|k| k.contains(id))
                    || self
                        .identities
                        .get(id)
                        .is_some_and(|i| matches!(i.origin, IndexOrigin::Pack { .. })))
            {
                queued.clear();
                *poll_needed = false;
                return true;
            }
            if !self.children.is_empty() {
                self.children.retain(|(s, _), _| s != id);
            }
            self.identities.remove(id);
            self.stats.remove(id);
            if let Some(record) = self.cache.remove(id) {
                self.bytes = self.bytes.saturating_sub(record.bytes);
            }
            false
        });
    }

    /// Physical level boundaries of a ready source, if already derived.
    pub(crate) fn level_boundaries(
        &self,
        id: SourceId,
        object: rg_core::ObjectId,
    ) -> Option<&[u64]> {
        // Only TIFF has physical level boundaries, all on the root.
        if object != rg_core::ObjectId::ROOT {
            return None;
        }
        match self.entries.get(&id) {
            Some(SourceEntry::Ready {
                level_boundaries, ..
            }) => level_boundaries.get().map(Vec::as_slice),
            _ => None,
        }
    }

    pub(crate) fn ensure_level_boundaries(&self, id: SourceId) {
        if let (
            Some(SourceEntry::Ready {
                level_boundaries, ..
            }),
            Some(cog),
        ) = (self.entries.get(&id), self.indices.get(&id))
        {
            level_boundaries.get_or_init(|| cog.level_boundaries(rg_core::ObjectId::ROOT));
        }
    }

    pub(crate) fn crs(&self, id: SourceId) -> Option<Option<CrsModel>> {
        let (Some(SourceEntry::Ready { crs, .. }), Some(cog)) =
            (self.entries.get(&id), self.indices.get(&id))
        else {
            return None;
        };
        Some(
            crs.get_or_init(|| {
                cog.has_geo_transform()
                    .then(|| rg_georef::crs_from_geo_keys(cog.geo_keys()).ok())
                    .flatten()
            })
            .clone(),
        )
    }
}

struct EvictionQueue {
    pins: BTreeSet<SourceId>,
    victims: VecDeque<(u64, SourceId)>,
}

/// Exclusive access keeps the pin set stable while streaming a pack. Build the
/// LRU only on first pressure, then append new admissions in arrival order.
pub struct PackInstaller<'a> {
    engine: &'a mut Engine,
    queue: Option<EvictionQueue>,
}

impl PackInstaller<'_> {
    pub fn retained(&self, id: SourceId) -> bool {
        self.engine.sources.cache.contains_key(&id)
    }

    pub fn document(
        &mut self,
        id: SourceId,
        base: &str,
        key: &str,
        bytes: Vec<u8>,
        validator: Option<String>,
        trust: PackTrust,
    ) -> bool {
        self.engine.declare_zarr_url(id, base);
        self.engine
            .offer_zarr_document(id, key, bytes, validator, trust)
    }

    pub fn shard(
        &mut self,
        url: &str,
        size: u64,
        off: u64,
        bytes: Vec<u8>,
        validator: Option<String>,
        trust: PackTrust,
    ) -> bool {
        self.engine
            .offer_zarr_shard_snapshot(url, size, off, bytes, validator, trust)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn install(
        &mut self,
        id: SourceId,
        chunks: impl IntoIterator<Item = (u64, Vec<u8>)>,
        validator: Option<String>,
        size: u64,
        origin: IndexOrigin,
        modified: Option<String>,
        trust: PackTrust,
        stats: Option<&[u8]>,
    ) -> InstallStatus {
        let e = &mut self.engine;
        let status = e
            .sources
            .install_snapshot(id, chunks, validator, size, origin);
        if status == InstallStatus::Rejected {
            return status;
        }
        let identity = e
            .sources
            .identities
            .get_mut(&id)
            .expect("accepted snapshot");
        identity.trust = trust;
        identity.modified = modified;
        if let Some(bytes) = stats
            && let Ok(table) = rg_format::stats::BlockStatsTable::parse(bytes.to_vec())
        {
            e.sources.attach_stats(id, table);
        }
        e.sources.charge(id);
        if let Some(queue) = &mut self.queue
            && !queue.pins.contains(&id)
        {
            queue.victims.push_back((e.sources.cache[&id].used, id));
        }
        if e.source_cache_over_budget() {
            e.trim_from(self.queue.get_or_insert_with(|| e.eviction_queue()));
        }
        if self.retained(id) {
            status
        } else {
            InstallStatus::Rejected
        }
    }
}

impl Engine {
    /// COG entries and logical payload bytes (shared IFDs charged per source), excluding map nodes,
    /// allocator overhead, and the separate decoded and compressed block pools.
    pub fn source_cache_usage(&self) -> (usize, u64) {
        (self.sources.cache.len(), self.sources.bytes)
    }

    fn source_cache_over_budget(&self) -> bool {
        self.sources.cache.len() > self.cfg.source_cache_entries
            || self.sources.bytes > self.cfg.source_cache_bytes as u64
    }

    fn eviction_queue(&self) -> EvictionQueue {
        let mut pins: BTreeSet<_> = self.fetches.values().map(Fetch::source).collect();
        if let Some(q) = &self.query {
            pins.extend(q.inputs.iter().map(|b| b.source));
        }
        pins.extend(self.completed_probe.iter().map(|b| b.source));
        // The download can outlive its fetch and query. The ready block owns
        // the decode both while queued and after dispatch to the host.
        for (key, block) in &self.blocks {
            if block.residency(0, 0) == Residency::AwaitingHost {
                pins.insert(key.source);
            }
        }
        // Readout and composite pages may still refer to the published view
        // while a replacement is planning or an unrelated probe is running.
        if let Some(view) = &self.last_rendered {
            pins.extend(
                view.groups
                    .iter()
                    .chain(&view.levels)
                    .flatten()
                    .map(|b| b.source),
            );
        }
        self.residency.pin_sources(&mut pins);
        let mut victims: Vec<_> = self
            .sources
            .cache
            .iter()
            .filter(|(id, _)| !pins.contains(id))
            .map(|(&id, record)| (record.used, id))
            .collect();
        victims.sort_unstable();
        EvictionQueue {
            pins,
            victims: victims.into(),
        }
    }

    pub(super) fn trim_source_cache(&mut self) {
        if self.source_cache_over_budget() {
            self.trim_from(&mut self.eviction_queue());
        }
    }

    fn trim_from(&mut self, queue: &mut EvictionQueue) {
        while self.source_cache_over_budget() {
            let Some((_, source)) = queue.victims.pop_front() else {
                break;
            };
            self.sources.remove(source);
            // Do not signal replacement or roll back an unrelated manifest.
            self.evict_source_prefetch(source);
            self.drop_source_caches(source);
        }
    }

    pub fn install_snapshot(
        &mut self,
        id: SourceId,
        chunks: impl IntoIterator<Item = (u64, Vec<u8>)>,
        validator: Option<String>,
        size: u64,
        origin: IndexOrigin,
    ) -> InstallStatus {
        let status = self
            .sources
            .install_snapshot(id, chunks, validator, size, origin);
        if status != InstallStatus::Rejected {
            self.trim_source_cache();
            // Partial describes the parser result. Installed promises a usable index.
            if status == InstallStatus::Installed && !self.sources.cache.contains_key(&id) {
                return InstallStatus::Rejected;
            }
        }
        status
    }

    pub fn pack_installer(&mut self) -> PackInstaller<'_> {
        PackInstaller {
            engine: self,
            queue: None,
        }
    }

    /// Install an entry with both validators available to browsers. A bucket may
    /// expose Last-Modified while hiding a strong ETag from JavaScript.
    pub fn install_pack_snapshot(
        &mut self,
        id: SourceId,
        chunks: impl IntoIterator<Item = (u64, Vec<u8>)>,
        validator: Option<String>,
        size: u64,
        origin: IndexOrigin,
        modified: Option<String>,
        trust: PackTrust,
    ) -> InstallStatus {
        self.pack_installer()
            .install(id, chunks, validator, size, origin, modified, trust, None)
    }

    pub fn attach_stats(
        &mut self,
        source: SourceId,
        table: rg_format::stats::BlockStatsTable,
    ) -> bool {
        let accepted = self.sources.attach_stats(source, table);
        if accepted && !self.is_zarr(source) {
            self.sources.admit(source);
            self.trim_source_cache();
        }
        accepted
    }

    pub fn declare_reader(
        &mut self,
        id: SourceId,
        make: impl Fn() -> SourceProbe + Send + Sync + 'static,
    ) {
        self.sources
            .readers
            .entry(id)
            .or_insert_with(|| Box::new(make));
    }
    pub fn object_uri(
        &self,
        id: SourceId,
        object: rg_core::ObjectId,
    ) -> Option<rg_core::ObjectUri> {
        if let Some(key) = self.object_key(id, object) {
            return Some(rg_core::ObjectUri::Store(key));
        }
        if object == rg_core::ObjectId::ROOT {
            return None;
        }
        if let Some(SourceEntry::Parsing { parser: reader, .. }) = self.sources.entries.get(&id) {
            return reader.object_uri(object);
        }
        self.sources.reader(id)?.object_uri(object)
    }
    pub fn register_index(&mut self, source: SourceId, index: SourceIndex) {
        match index {
            index @ (SourceIndex::Tiff(_) | SourceIndex::Indexed(_)) => {
                self.register_external(source, index)
            }
            SourceIndex::Zarr(index) => self.register_zarr_source(source, index),
        }
    }

    pub fn register_source_index(&mut self, source: SourceId, index: CogIndex) {
        self.register_external(source, index.into());
    }
    fn register_external(&mut self, source: SourceId, index: SourceIndex) {
        let had_zarr = self.zarr.remove(source);
        let replaced = self.sources.install_external(source, index);
        if had_zarr || replaced {
            self.source_replaced(source);
        }
        self.sources.admit(source);
        self.trim_source_cache();
    }

    /// Single `SourceReplaced(source)` invalidation path: the table entry (and with it
    /// every derived cache) is already replaced; fail the active query using the
    /// source and drop everything keyed by the old revision.
    pub(crate) fn source_replaced(&mut self, source: SourceId) {
        if let Some(q) = &self.query
            && q.inputs.iter().any(|i| i.source == source)
        {
            let failed = self.fail_query(ExecError::SourceReplaced(source));
            self.pending_actions.push_back(failed);
        }
        self.invalidate_source_state(source);
    }

    /// Drop the published view's groups (and their levels) that reference the
    /// replaced `source`, so readouts never resolve the old revision's layout.
    /// Groups are emptied in place: scene indices (per-scene programs,
    /// composite winners) stay aligned, and an empty group reads as no data
    /// rather than falling back to another source.
    fn drop_rendered_groups(&mut self, source: SourceId) {
        let Some(rendered) = self.last_rendered.as_mut() else {
            return;
        };
        for group in rendered.groups.iter_mut().chain(&mut rendered.levels) {
            if group.iter().any(|b| b.source == source) {
                group.clear();
            }
        }
        // A level resolved from a dropped group goes with it, and vice versa.
        for (group, level) in rendered.groups.iter_mut().zip(&mut rendered.levels) {
            if group.is_empty() || level.is_empty() {
                group.clear();
                level.clear();
            }
        }
    }

    pub(super) fn invalidate_source_state(&mut self, source: SourceId) {
        self.clear_source_prefetch(source);
        if self
            .last_rendered
            .as_ref()
            .is_some_and(|r| r.references(source))
        {
            self.readout_cache.trim(&mut self.arena, 0);
            // Readout used the previous revision to prove losing values valid.
            self.composite_key_first = false;
            self.composite_key_first_skipped.clear();
            self.drop_rendered_groups(source);
        }
        // Evictions for the replaced tiles ride the next manifest. A manifest
        // the host has not received is dropped first, not resurrected later.
        let dropped = self.residency.invalidate(source);
        self.residency_event(dropped);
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
        self.drop_source_caches(source);
    }

    fn drop_source_caches(&mut self, source: SourceId) {
        self.decode_pool.invalidate_tables(source);
        self.jpeg_fallback.retain(|(s, _)| *s != source);
        self.histogram_cache.invalidate(source);
        self.scene_fits.invalidate(source);
        self.mask_cache.invalidate(source);
        self.validity.invalidate(source);
        if self.split_block_key().is_some_and(|k| k.source == source) {
            self.clear_split_block();
        }
        let keys: Vec<_> = self
            .blocks
            .range(source_blocks(source))
            .map(|(&key, _)| key)
            .collect();
        for key in keys {
            self.drop_if(&key, |_| true);
        }
        self.assert_arena_accounting();
    }
}

#[cfg(test)]
mod tests;
