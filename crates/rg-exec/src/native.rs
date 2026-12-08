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

use super::{Action, FetchId, SourceId};
use std::collections::{BTreeMap, VecDeque};

/// One cursor for metadata and tile GETs. Reservations last until fetch_end;
/// queued spans never occupy an HTTP slot.
pub(super) struct SceneSlots {
    order: Vec<SourceId>,
    cursor: usize,
    active: BTreeMap<FetchId, SourceId>,
    cap: usize,
}

impl SceneSlots {
    pub fn new(sources: impl Iterator<Item = SourceId>, cap: usize) -> Self {
        let mut order = vec![];
        for source in sources {
            if !order.contains(&source) {
                order.push(source);
            }
        }
        Self {
            order,
            cursor: 0,
            active: BTreeMap::new(),
            cap: cap.clamp(1, 6),
        }
    }

    pub fn finish(&mut self, id: FetchId) {
        self.active.remove(&id);
    }

    pub fn dispatch(&mut self, pending: &mut VecDeque<Action>) -> Option<Action> {
        if !matches!(pending.front()?, Action::Fetch { .. }) {
            return pending.pop_front();
        }
        if self.active.len() == self.cap {
            return None;
        }
        let n = self.order.len();
        let quota = self.cap.div_ceil(n.max(1));
        for offset in 0..n {
            let i = (self.cursor + offset) % n;
            let scene = self.order[i];
            if self.active.values().filter(|&&s| s == scene).count() >= quota {
                continue;
            }
            if let Some(pos) = pending
                .iter()
                .position(|a| matches!(a, Action::Fetch { source,.. } if *source == scene))
            {
                let action = pending.remove(pos)?;
                if let Action::Fetch { id, .. } = action {
                    self.active.insert(id, scene);
                }
                self.cursor = (i + 1) % n;
                return Some(action);
            }
        }
        None
    }
}
