//! Moved verbatim from `lib.rs`.

use super::*;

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
}
