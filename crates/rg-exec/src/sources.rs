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
        level_boundaries: OnceCell<Vec<u64>>,
        dense_levels: OnceCell<Vec<bool>>,
        crs: OnceCell<Option<CrsModel>>,
    },
}

#[derive(Default)]
pub(crate) struct SourceTable {
    entries: BTreeMap<SourceId, SourceEntry>,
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
        let validator = match prev {
            Some(SourceEntry::Parsing { validator, .. }) => validator,
            _ => None,
        };
        self.entries.insert(
            id,
            SourceEntry::Ready {
                validator,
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
    pub(crate) fn queue_ranges(
        &mut self,
        id: SourceId,
        ranges: impl IntoIterator<Item = (u64, u64)>,
    ) {
        if let Some(SourceEntry::Parsing {
            queued,
            poll_needed,
            ..
        }) = self.entries.get_mut(&id)
        {
            *poll_needed = false;
            for (start, end) in ranges {
                if end > start {
                    queued.push_back(start..end);
                }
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

    /// Pin the response validator; `Err(pinned)` when it differs from the pinned one.
    pub(crate) fn pin_validator(&mut self, id: SourceId, v: &str) -> Result<(), String> {
        let slot = match self.entries.get_mut(&id) {
            Some(SourceEntry::Parsing { validator, .. })
            | Some(SourceEntry::Ready { validator, .. }) => validator,
            None => return Ok(()),
        };
        match slot {
            Some(pinned) if pinned != v => Err(pinned.clone()),
            Some(_) => Ok(()),
            None => {
                *slot = Some(v.to_owned());
                Ok(())
            }
        }
    }

    /// Drop all in-progress parses (query teardown); ready entries stay.
    pub(crate) fn drop_parsing(&mut self) {
        self.entries
            .retain(|_, e| matches!(e, SourceEntry::Ready { .. }));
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
    pub fn register_source_index(&mut self, source: SourceId, index: CogIndex) {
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
