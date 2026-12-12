//! Source metadata table: one `SourceEntry` per source, parsing or ready.

use super::*;
use std::cell::OnceCell;

pub(crate) fn physical_level_boundaries(cog: &CogIndex) -> Vec<u64> {
    if cog.ifds.len() < 2 {
        return Vec::new();
    }
    // Most COGs store each level in a disjoint region. For those, keep only
    // one boundary per level and avoid allocating a second full tile index.
    let mut extents: Vec<_> = cog
        .ifds
        .iter()
        .filter_map(|meta| {
            let mut offsets = meta
                .tile_offsets
                .iter()
                .zip(&meta.tile_byte_counts)
                .filter(|(_, len)| **len > 0)
                .map(|(&offset, _)| offset);
            let first = offsets.next()?;
            Some(offsets.fold((first, first), |(lo, hi), off| (lo.min(off), hi.max(off))))
        })
        .collect();
    extents.sort_unstable();
    if extents.windows(2).all(|pair| pair[0].1 < pair[1].0) {
        return extents.into_iter().skip(1).map(|(lo, _)| lo).collect();
    }

    let mut offsets: Vec<_> = cog
        .ifds
        .iter()
        .enumerate()
        .flat_map(|(ifd, meta)| {
            meta.tile_offsets
                .iter()
                .zip(&meta.tile_byte_counts)
                .filter(|(_, len)| **len > 0)
                .map(move |(&offset, _)| (offset, ifd))
        })
        .collect();
    offsets.sort_unstable();
    offsets
        .windows(2)
        .filter(|pair| pair[0].1 != pair[1].1)
        .map(|pair| pair[1].0)
        .collect()
}

// Live objects answer incorrect offsets with 416. Check recorded indices before
// planner range arithmetic, including indices completed by live top-up reads.
fn index_fits(index: &CogIndex, size: u64) -> bool {
    index.ifds.iter().all(|level| {
        level
            .tile_offsets
            .iter()
            .zip(&level.tile_byte_counts)
            .all(|(&offset, &len)| {
                len == 0
                    || offset
                        .checked_add(u64::from(len))
                        .is_some_and(|end| end <= size)
            })
    })
}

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
        parser: SparseCogParser,
        /// Header ranges awaiting dispatch (FIFO per source).
        queued: VecDeque<std::ops::Range<u64>>,
        /// The parser has new bytes (or has not run yet) and must be polled.
        poll_needed: bool,
        /// Validator pinned by metadata responses; carried into `Ready`.
        validator: Option<String>,
    },
    Ready {
        // The parsed index itself lives in `SourceTable::indices` so planners can
        // borrow a plain `BTreeMap<SourceId, CogIndex>`; it is always present
        // exactly when the entry is `Ready`.
        validator: Option<String>,
        identity_queued: bool,
        level_boundaries: OnceCell<Vec<u64>>,
        dense_levels: OnceCell<Vec<bool>>,
        crs: OnceCell<Option<CrsModel>>,
    },
}

#[derive(Default)]
pub(crate) struct SourceTable {
    entries: BTreeMap<SourceId, SourceEntry>,
    identities: BTreeMap<SourceId, ObjectIdentity>,
    stats: BTreeMap<SourceId, rg_format::stats::BlockStatsTable>,
    indices: BTreeMap<SourceId, CogIndex>,
}

impl SourceTable {
    /// Ready indices, for planners.
    pub(crate) fn indices(&self) -> &BTreeMap<SourceId, CogIndex> {
        &self.indices
    }

    pub(crate) fn index(&self, id: SourceId) -> Option<&CogIndex> {
        self.indices.get(&id)
    }

    pub(crate) fn is_ready(&self, id: SourceId) -> bool {
        self.indices.contains_key(&id)
    }

    /// Cache once per source revision, so a warm formula edit never scans a
    /// full COG tile directory while negotiating the in-band validity port.
    pub fn dense_level(&self, id: SourceId, ifd: u16) -> bool {
        let Some(SourceEntry::Ready { dense_levels, .. }) = self.entries.get(&id) else {
            return false;
        };
        dense_levels.get_or_init(|| {
            self.indices[&id]
                .ifds
                .iter()
                .map(|l| !l.tile_byte_counts.contains(&0) && !l.tile_offsets.contains(&0))
                .collect()
        })[usize::from(ifd)]
    }

    pub(crate) fn first_ready(&self) -> Option<SourceId> {
        self.indices.keys().next().copied()
    }

    /// Install `index` as `Ready` with fresh derived caches, replacing any previous
    /// entry. Returns whether a `Ready` entry was replaced (a `SourceReplaced`).
    /// A pending parse's validator pin is kept; a replaced ready entry's is dropped.
    pub(crate) fn install(&mut self, id: SourceId, index: CogIndex) -> bool {
        let prev = self.entries.remove(&id);
        let replaced = matches!(prev, Some(SourceEntry::Ready { .. }));
        if replaced {
            self.identities.remove(&id);
            self.stats.remove(&id);
        }
        let validator = match prev {
            Some(SourceEntry::Parsing { validator, .. }) => validator,
            _ => None,
        };
        self.entries.insert(
            id,
            SourceEntry::Ready {
                validator,
                identity_queued: false,
                level_boundaries: OnceCell::new(),
                dense_levels: OnceCell::new(),
                crs: OnceCell::new(),
            },
        );
        self.indices.insert(id, index);
        replaced
    }

    /// Ensure a not-yet-ready source is parsing and due for a poll.
    pub(crate) fn want_parse(&mut self, id: SourceId) {
        match self
            .entries
            .entry(id)
            .or_insert_with(|| SourceEntry::Parsing {
                parser: SparseCogParser::default(),
                queued: VecDeque::new(),
                poll_needed: true,
                validator: None,
            }) {
            SourceEntry::Parsing { poll_needed, .. } => *poll_needed = true,
            SourceEntry::Ready { .. } => {}
        }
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

    pub(crate) fn parser_mut(&mut self, id: SourceId) -> Option<&mut SparseCogParser> {
        match self.entries.get_mut(&id) {
            Some(SourceEntry::Parsing { parser, .. }) => Some(parser),
            _ => None,
        }
    }

    /// The parser asked for ranges: stop polling until their bytes arrive.
    pub(crate) fn queue_ranges(&mut self, id: SourceId, mut ranges: Vec<(u64, u64)>) {
        if let Some(SourceEntry::Parsing {
            queued,
            poll_needed,
            ..
        }) = self.entries.get_mut(&id)
        {
            *poll_needed = false;
            merge_metadata_ranges(&mut ranges);
            for (start, end) in ranges {
                queued.push_back(start..end);
            }
        }
    }

    /// Feed a fetched header chunk to a still-parsing source.
    pub(crate) fn push_chunk(&mut self, id: SourceId, offset: u64, buf: Vec<u8>) {
        if let Some(SourceEntry::Parsing {
            parser,
            poll_needed,
            ..
        }) = self.entries.get_mut(&id)
        {
            parser.push_chunk(offset, buf);
            *poll_needed = true;
        }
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
    pub(crate) fn take_queued(&mut self, mut pos: usize) -> Option<(SourceId, u64, u64)> {
        for (&id, e) in &mut self.entries {
            if let SourceEntry::Parsing { queued, .. } = e {
                if pos < queued.len() {
                    let r = queued.remove(pos)?;
                    return Some((id, r.start, r.end - r.start));
                }
                pos -= queued.len();
            } else if let SourceEntry::Ready {
                identity_queued: queued @ true,
                ..
            } = e
            {
                if pos == 0 {
                    *queued = false;
                    return Some((id, 0, 1));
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
                parser,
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
                self.install(id, *index);
                InstallStatus::Installed
            }
            // Poll again on demand. A spatial page may contain assets outside the query.
            SparseParseResult::NeedsRanges(_) => InstallStatus::Partial,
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
            if size_changed || meta.status == 416 {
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
        if let Some(v) = &meta.validator {
            if let Some(pinned) = slot.as_ref()
                && pinned != v
            {
                return PinOutcome::Changed(pinned.clone());
            }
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
        if let Some(n) = meta.complete_length {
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
        self.entries.remove(&id);
        self.indices.remove(&id);
        self.identities.remove(&id);
        self.stats.remove(&id);
    }

    /// Keep recorded bytes across view changes. An abandoned partial source becomes
    /// dormant until a new query requests it, so it never holds up unrelated sources.
    pub(crate) fn drop_parsing(&mut self) {
        self.entries.retain(|id, e| {
            if let SourceEntry::Ready {
                identity_queued, ..
            } = e
            {
                *identity_queued = false;
                return true;
            }
            if self
                .identities
                .get(id)
                .is_some_and(|i| matches!(i.origin, IndexOrigin::Pack { .. }))
                && let SourceEntry::Parsing {
                    queued,
                    poll_needed,
                    ..
                } = e
            {
                queued.clear();
                *poll_needed = false;
                return true;
            }
            self.identities.remove(id);
            false
        });
    }

    /// Physical level boundaries of a ready source, if already derived.
    pub(crate) fn level_boundaries(&self, id: SourceId) -> Option<&[u64]> {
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
            level_boundaries.get_or_init(|| physical_level_boundaries(cog));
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
                    .then(|| CrsModel::from_geo_keys(&cog.geo_keys).ok())
                    .flatten()
            })
            .clone(),
        )
    }
}

impl Engine {
    pub fn install_snapshot(
        &mut self,
        id: SourceId,
        chunks: impl IntoIterator<Item = (u64, Vec<u8>)>,
        validator: Option<String>,
        size: u64,
        origin: IndexOrigin,
    ) -> InstallStatus {
        self.sources
            .install_snapshot(id, chunks, validator, size, origin)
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
        let status = self.install_snapshot(id, chunks, validator, size, origin);
        if status != InstallStatus::Rejected
            && let Some(identity) = self.sources.identities.get_mut(&id)
        {
            identity.trust = trust;
            identity.modified = modified;
        }
        status
    }

    pub fn attach_stats(
        &mut self,
        source: SourceId,
        table: rg_format::stats::BlockStatsTable,
    ) -> bool {
        self.sources.attach_stats(source, table)
    }

    pub fn register_source_index(&mut self, source: SourceId, index: CogIndex) {
        self.zarr.remove(source);
        if self.sources.install(source, index) {
            self.source_replaced(source);
        }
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

    pub(super) fn invalidate_source_state(&mut self, source: SourceId) {
        self.clear_source_prefetch(source);
        if self
            .last_rendered_levels
            .iter()
            .flatten()
            .any(|b| b.source == source)
        {
            self.readout_cache.trim(&mut self.arena, 0);
            // Readout used the previous revision to prove losing values valid.
            self.composite_key_first = false;
            self.composite_key_first_skipped.clear();
        }
        self.decode_pool.invalidate_tables(source);
        self.jpeg_fallback.retain(|(s, _)| *s != source);
        self.histogram_cache.invalidate(source);
        self.validity.invalidate(source);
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
        if self.split_block_key().is_some_and(|k| k.source == source) {
            self.clear_split_block();
        }
        self.blocks.retain(|key, block| {
            if key.source != source {
                return true;
            }
            self.arena.release(block.state.allocated_bytes());
            false
        });
        self.assert_arena_accounting();
    }
}

// TIFF offsets and byte counts often sit back-to-back across all overviews.
// Each parser read needs one contiguous chunk. Combine touching reads without
// fetching gaps or turning a large index into one unbounded transfer.
fn merge_metadata_ranges(ranges: &mut Vec<(u64, u64)>) {
    const MAX_MERGED: u64 = 2 << 20;
    ranges.retain(|&(start, end)| start < end);
    ranges.sort_unstable();
    ranges.dedup_by(|next, prev| {
        if next.0 > prev.1 {
            return false;
        }
        if next.1 <= prev.1 {
            return true;
        }
        if next.1 - prev.0 > MAX_MERGED {
            return false;
        }
        prev.1 = next.1;
        true
    });
}

#[test]
fn metadata_batches_touching_tables_without_crossing_gaps_or_splitting_reads() {
    let mut ranges = vec![
        (32, 48),
        (0, 16),
        (16, 38),
        (8, 10),
        (48, 48),
        (49, 60),
        (60, 3 << 20),
        (62, 100),
        (3 << 20, (3 << 20) + 4),
    ];
    merge_metadata_ranges(&mut ranges);
    assert_eq!(
        ranges,
        [(0, 48), (49, 60), (60, 3 << 20), (3 << 20, (3 << 20) + 4)]
    );
}
