//! Max-min fair sharing of HTTP slots across groups of sources.
use std::collections::BTreeMap;

use rg_core::SourceId;

/// Max-min fair HTTP slots across groups (mosaic scenes). A GET belongs to the first
/// group binding its source; the caller's range table is authoritative for live
/// requests, and a cursor breaks ties round-robin.
#[derive(Debug, Default)]
pub struct SceneSlots {
    source_group: BTreeMap<SourceId, usize>,
    next_group: usize,
}

impl SceneSlots {
    /// `groups` lists each group's sources in painter order.
    pub fn new<G>(groups: impl IntoIterator<Item = G>) -> Self
    where
        G: IntoIterator<Item = SourceId>,
    {
        let mut source_group = BTreeMap::new();
        for (group, sources) in groups.into_iter().enumerate() {
            for source in sources {
                // A shared physical source consumes just one slot per GET.
                source_group.entry(source).or_insert(group);
            }
        }
        Self {
            source_group,
            next_group: 0,
        }
    }

    pub fn owner(&self, source: SourceId) -> usize {
        self.source_group
            .get(&source)
            .copied()
            .unwrap_or(usize::MAX)
    }

    /// Pick among dispatchable candidates `(position, group)`: the group with
    /// the fewest live requests, then the next group after the cursor. Order
    /// within a group is preserved.
    pub fn choose(
        &mut self,
        candidates: impl Iterator<Item = (usize, usize)>,
        live: impl Iterator<Item = usize>,
    ) -> Option<usize> {
        let mut active = BTreeMap::<usize, usize>::new();
        for group in live {
            *active.entry(group).or_default() += 1;
        }
        let mut waiting = BTreeMap::new();
        for (pos, group) in candidates {
            waiting.entry(group).or_insert(pos);
        }
        let (&group, &pos) = waiting.iter().min_by_key(|&(&group, _)| {
            (
                active.get(&group).copied().unwrap_or(0),
                group < self.next_group,
                group,
            )
        })?;
        self.next_group = group.wrapping_add(1);
        Some(pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fair_slots_prefer_the_least_served_group_then_rotate() {
        let groups = [[1, 2], [3, 3]].map(|ids| ids.map(SourceId));
        let mut slots = SceneSlots::new(groups);
        assert_eq!((slots.owner(SourceId(2)), slots.owner(SourceId(3))), (0, 1));
        assert_eq!(slots.owner(SourceId(9)), usize::MAX);
        // Group 0 has two live GETs and group 1 none: group 1 wins.
        assert_eq!(
            slots.choose([(0, 0), (4, 1)].into_iter(), [0, 0].into_iter()),
            Some(4)
        );
        // Equal service: the cursor moves past group 1, so group 0 is next.
        assert_eq!(
            slots.choose([(0, 0), (4, 1)].into_iter(), [].into_iter()),
            Some(0)
        );
        assert_eq!(
            slots.choose([(0, 0), (4, 1)].into_iter(), [].into_iter()),
            Some(4)
        );
        assert_eq!(slots.choose([].into_iter(), [].into_iter()), None);
    }
}
