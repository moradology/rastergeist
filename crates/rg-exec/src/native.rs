use rg_core::PixelFormat;
use rg_expr::Program;
use rg_plan::{InputBinding, NativeTileSpec};

/// Explicit tile request. Resident keys are scoped to the caller's expression and sources.
#[derive(Clone, Debug)]
pub struct NativeQuerySpec {
    pub tiles: Vec<NativeTileSpec>,
    pub inputs: Vec<InputBinding>,
    pub program: Program,
    pub output_format: PixelFormat,
    pub have: Vec<(u16, u32, u32)>,
    pub band_rows: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NativeStats {
    /// Adaptive coordinate grids actually evaluated during raster execution (one per input patch).
    pub warp_calls: u64,
    /// Destination pixels in those grids, summed across input bindings.
    pub warp_px: u64,
    pub proj_points: u64,
    pub tiles_visible: u64,
    pub tiles_scheduled: u64,
    pub strips: u64,
    pub rows: u64,
    pub mesh_verts: u64,
    pub mesh_tris: u64,
    pub max_err_micro_px: u64,
    /// At the first strip, bytes received for its most recently fed physical dependency.
    pub first_strip_bytes_seen: u64,
    pub first_strip_block_len: u64,
}

/// Word storage guarantees a four-byte-aligned pointer for zero-copy texture uploads.
#[derive(Debug)]
pub struct StripData(Box<[u32]>);

impl StripData {
    pub(crate) fn new(byte_len: usize) -> Self {
        debug_assert_eq!(byte_len % 4, 0);
        Self(vec![0; byte_len / 4].into_boxed_slice())
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        // u32 permits every bit pattern. The mutable byte view has exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len() * 4) }
    }
}

impl std::ops::Deref for StripData {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // All words are initialized and the slice borrows the backing allocation.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 4) }
    }
}

impl NativeStats {
    pub(super) fn observe_view(&mut self, view: &rg_plan::NativeView) {
        self.tiles_visible = view.tiles.len() as u64;
        self.mesh_verts = view.tiles.iter().map(|t| t.vertices.len() as u64).sum();
        self.mesh_tris = view
            .tiles
            .iter()
            .map(|t| (t.indices.len() / 3) as u64)
            .sum();
        self.max_err_micro_px = view.max_err_micro_px.into();
        self.proj_points = view.proj_points;
    }
}

use super::{Action, FetchId, FetchKind, SourceId};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// The cursor breaks ties among waiting scenes with equally many active GETs.
/// The engine's range table is authoritative across metadata, tile admission
/// waves and transport reconfiguration.
pub(super) struct SceneSlots {
    source_scene: BTreeMap<SourceId, usize>,
    tile_scenes: Vec<usize>,
    next_scene: usize,
}

impl SceneSlots {
    pub fn new<'a>(scenes: impl Iterator<Item = &'a rg_plan::MosaicScene>) -> Self {
        let mut source_scene = BTreeMap::new();
        for (scene, spec) in scenes.enumerate() {
            for input in &spec.inputs {
                // A shared physical source consumes just one slot per GET.
                source_scene.entry(input.source).or_insert(scene);
            }
        }
        Self {
            source_scene,
            tile_scenes: Vec::new(),
            next_scene: 0,
        }
    }

    pub fn begin_tiles(&mut self, tile_scenes: Vec<usize>) {
        self.tile_scenes = tile_scenes;
        self.next_scene = 0;
    }

    // A source can appear in multiple scenes with different bands or IFDs.
    // Attribute a merged range once, to the first tile in execution order
    // which needs any of its blocks.
    pub fn scene_for_span(&self, plan: &rg_plan::Plan, span: &rg_plan::CoalescedRange) -> usize {
        let first = span
            .blocks
            .iter()
            .map(|b| plan.blocks[&b.key].use_positions[0])
            .min()
            .unwrap();
        let tile = plan.units[first].native_tile.unwrap();
        self.tile_scenes[tile.tile_id as usize]
    }

    fn owner(&self, range: &FetchKind) -> usize {
        match range {
            FetchKind::CoalescedBlocks {
                scene: Some(scene), ..
            } => *scene,
            FetchKind::Metadata { source, .. } | FetchKind::CoalescedBlocks { source, .. } => {
                self.source_scene.get(source).copied().unwrap_or(usize::MAX)
            }
        }
    }

    pub fn dispatch(
        &mut self,
        pending: &mut VecDeque<Action>,
        ranges: &BTreeMap<FetchId, FetchKind>,
        cap: usize,
    ) -> Option<Action> {
        if !matches!(pending.front()?, Action::Fetch { .. }) {
            return pending.pop_front();
        }

        // Join queued actions to the authoritative range table by ID. Anything
        // still in the table and absent from the queue is with the host, even
        // if its source wasn't selected for this scene roster.
        let mut waiting = BTreeMap::new();
        let mut queued_ids = BTreeSet::new();
        let mut pos = 0;
        pending.retain(|action| {
            if let Action::Fetch { id, .. } = action {
                let Some(range) = ranges.get(id) else {
                    return false;
                };
                if !queued_ids.insert(*id) {
                    return false;
                }
                waiting.entry(self.owner(range)).or_insert((0usize, pos));
            }
            pos += 1;
            true
        });
        if !matches!(pending.front()?, Action::Fetch { .. }) {
            return pending.pop_front();
        }
        if ranges.len() - queued_ids.len() >= cap {
            return None;
        }
        for (id, range) in ranges {
            if queued_ids.contains(id) {
                continue;
            }
            if let Some((active, _)) = waiting.get_mut(&self.owner(range)) {
                *active += 1;
            }
        }

        // Max-min fair allocation: give the next free slot to the waiting scene
        // with the fewest live requests. Once its queue drains, any unused
        // share immediately goes to the remaining scenes.
        let (&scene, &(_, pos)) = waiting
            .iter()
            .min_by_key(|&(&scene, &(active, _))| (active, scene < self.next_scene, scene))?;
        self.next_scene = scene.wrapping_add(1);
        pending.remove(pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_plan::MosaicScene;

    #[test]
    fn fresh_cursor_counts_live_ranges_and_groups_bands_per_scene() {
        let scenes = [[1, 2], [3, 3]].map(|ids| MosaicScene {
            inputs: ids.map(|id| InputBinding::auto(SourceId(id), 0)).to_vec(),
            bounds: None,
        });
        // Two requests for the first scene have already reached the host.
        // Ranges three and four have been admitted but are still queued.
        let mut ranges = BTreeMap::new();
        let mut pending = VecDeque::new();
        for (id, source) in [(1, 1), (2, 2), (3, 2), (4, 3)] {
            let (id, source) = (FetchId(id), SourceId(source));
            ranges.insert(
                id,
                FetchKind::Metadata {
                    source,
                    offset: 0,
                    buf: vec![],
                },
            );
            if id.0 >= 3 {
                pending.push_back(Action::Fetch {
                    id,
                    source,
                    offset: 0,
                    len: 1,
                });
            }
        }
        // A late callback/cancel can leave an action for an obsolete ID.
        pending.push_front(Action::Fetch {
            id: FetchId(99),
            source: SourceId(99),
            offset: 0,
            len: 1,
        });
        // Simulate a live orphan which doesn't belong to this roster. It
        // consumes a global slot until its completion regardless of ownership.
        ranges.insert(
            FetchId(5),
            FetchKind::Metadata {
                source: SourceId(55),
                offset: 0,
                buf: vec![],
            },
        );
        let mut slots = SceneSlots::new(scenes.iter());
        assert!(slots.dispatch(&mut pending, &ranges, 3).is_none());
        assert_eq!(pending.len(), 2);
        ranges.remove(&FetchId(5));
        assert!(slots.dispatch(&mut pending, &ranges, 2).is_none());
        assert!(matches!(
            slots.dispatch(&mut pending, &ranges, 3),
            Some(Action::Fetch { id: FetchId(4), .. })
        ));
        assert!(slots.dispatch(&mut pending, &ranges, 3).is_none());
        ranges.remove(&FetchId(4));
        assert!(matches!(
            slots.dispatch(&mut pending, &ranges, 3),
            Some(Action::Fetch { id: FetchId(3), .. })
        ));
    }
}
