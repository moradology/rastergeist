//! One immutable painter stack, planned in descending half-open ranges.
//! A delivered batch remains the only owner of scratch until the host has
//! enqueued its draw. No part of the next manifest can cross that barrier.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MosaicStrategy {
    #[default]
    Native,
    /// Standalone host supports an OverviewBegin barrier after discovery.
    Auto,
    Overview {
        scratch_cap: u64,
        max_batch_scenes: usize,
    },
}

const SCRATCH: u64 = 48 << 20;

// Leave 1/8 of available device memory for transitions and pool slack.
// Re-enter native only below 75% of the entry threshold.
fn threshold(available: u64, previous_overview: bool) -> u64 {
    let enter = SCRATCH.min(available / 8 * 7);
    if previous_overview {
        enter * 3 / 4
    } else {
        enter
    }
}

/// Price the fitted viewport, including filter donors and repeated worlds.
/// Zoom reserves are optional capacity, not required working-set bytes.
pub(crate) fn exceeds_native_budget(
    meshes: &[(usize, rg_plan::SceneMesh)],
    raw: Option<&[crate::band_pool::BandScene<'_>]>,
    mut limits: crate::page_residency::PagedLimits,
    display: rg_plan::PageCamera,
    previous_overview: bool,
    planning_budget: u64,
) -> bool {
    let mut remaining = threshold(limits.cap.saturating_sub(limits.fixed), previous_overview);
    limits.band = raw.is_some();
    // The evaluated route uses one shared pool and table for all scenes.
    let mut slots = 0;
    let shared = if raw.is_none() {
        let levels: Vec<_> = meshes
            .iter()
            .flat_map(|(_, m)| m.levels.iter())
            .map(|l| LevelGeometry {
                dims: l.dims,
                tile: l.tile,
            })
            .collect();
        // Use the allocator's actual capacity after mesh reserve, pool slack
        // and whole-layer rounding. The byte threshold alone can miss a shortfall.
        let (pool, table) = limits.geometry(&levels, PoolFormat::R32ui);
        slots = pool.map_or(0, |p| u64::from(p.slots()));
        remaining = remaining.saturating_sub(table.bytes());
        Some((limits.page_log2(&levels), table))
    } else {
        None
    };
    // Band views and the evaluated pass both visit the meshes front to back.
    for (i, (_, mesh)) in meshes.iter().rev().enumerate() {
        let view = raw.map(|views| &views[i]);
        let (log2, table) = match view {
            Some(v) => (
                limits.page_log2(&v.levels),
                limits.table_geometry(&v.levels),
            ),
            None => shared.expect("shared evaluated pool"),
        };
        let page = 1 << log2;
        let wanted = rg_plan::wanted_pages(mesh, display, page, table.side(), 0).len() as u64;
        let geometry = crate::residency::scene_geometry_bytes(
            mesh.vertices.len() as u64,
            mesh.indices.len() as u64,
        );
        let bytes = if let Some(v) = view {
            let root = v.levels.last().map_or(1, |l| {
                let [w, h] = l.dims.map(|n| n.div_ceil(page));
                u64::from(w) * u64::from(h)
            });
            let demand = v
                .expr
                .inputs
                .iter()
                .map(|b| {
                    table.bytes()
                        + crate::band_pool::min_pool_bytes(
                            wanted.max(root),
                            log2,
                            b.format,
                            limits.max_texture,
                            limits.max_layers,
                        )
                })
                .sum::<u64>();
            // The raw planner also divides its planning budget evenly among
            // visible scenes. A large root can exhaust that share on its own.
            if demand > planning_budget / meshes.len() as u64 {
                return true;
            }
            demand
        } else {
            let pages = wanted.max(1);
            let Some(left) = slots.checked_sub(pages) else {
                return true;
            };
            slots = left;
            pages * PoolGeometry::page_bytes(log2)
        };
        let Some(left) = remaining.checked_sub(geometry + bytes) else {
            return true;
        };
        remaining = left;
    }
    false
}

pub(crate) struct Cursor {
    target: Box<Target>,
    visible: Vec<usize>,
    range: std::ops::Range<usize>,
    scratch_cap: u64,
    automatic: bool,
    limit: usize,
    pub seq: u32,
    pub waiting: bool,
    pub begin_pending: bool,
    pub delivered: bool,
}

impl Cursor {
    pub fn new(
        target: &mut Target,
        per_scene: bool,
        fitted: Option<Vec<usize>>,
    ) -> Option<Self> {
        let Target::Mosaic {
            strategy:
                MosaicStrategy::Overview {
                    scratch_cap,
                    max_batch_scenes,
                },
            analytics: false,
            projection: None,
            scenes,
            camera,
            pixels,
            have,
            ..
        } = target
        else {
            return None;
        };
        let automatic = fitted.is_some();
        let visible = match fitted {
            Some(ids) => ids,
            // Invalid envelopes still take the ordinary fallible planner path.
            None => rg_mosaic::MosaicPlanner::paged_indices(scenes, *camera, per_scene).ok()?,
        };
        // Scratch starts empty. Never carry a native texture map into batch clones.
        have.clear();
        pixels.opaque.clear();
        let scratch_cap = *scratch_cap;
        let end = visible.len();
        let limit = (*max_batch_scenes).clamp(1, 16);
        Some(Self {
            target: Box::new(target.clone()),
            visible,
            delivered: false,
            range: end.saturating_sub(limit)..end,
            scratch_cap,
            limit,
            seq: 1,
            waiting: false,
            automatic,
            begin_pending: automatic,
        })
    }

    pub fn scratch_cap(&self) -> u64 {
        // Auto shrinks ordinary batches first. Only a singleton may exceed the
        // switching threshold, and the live device cap still applies.
        if self.automatic && self.range.len() > 1 {
            SCRATCH
        } else {
            self.scratch_cap
        }
    }

    pub fn batch(&self) -> &[usize] {
        &self.visible[self.range.clone()]
    }

    fn stage(&self) -> PlanStage {
        PlanStage::new((*self.target).clone())
    }
}

impl Engine {
    /// Shared by the warm progressive suffix and ephemeral overview batches.
    pub(crate) fn next_mosaic_stage(&mut self, stage: PlanStage) {
        self.reset_block_uses();
        self.fetches.clear_head_start();
        let q = self.query.as_mut().expect("active mosaic");
        q.residency_gen = self.residency.generation();
        q.physical_offsets.clear();
        q.largest_admitted_output = 0;
        q.phase = QueryPhase::Planning(stage);
    }

    /// Let the host replace pools with claim targets and report fixed bytes
    /// before the first scratch plan. Explicit overview hosts do this at submit.
    pub fn take_overview_begin(&mut self) -> bool {
        self.query
            .as_mut()
            .and_then(|q| q.overview.as_mut())
            .is_some_and(|c| std::mem::take(&mut c.begin_pending))
    }

    pub fn overview_ready(&self) -> Option<(u32, bool, u64)> {
        let c = self.query.as_ref()?.overview.as_ref()?;
        c.waiting
            .then(|| (c.seq, c.range.start == 0, self.residency.gpu_bytes()))
    }

    pub fn acknowledge_overview(&mut self, id: QueryId, seq: u32) -> bool {
        let Some(q) = self.query.as_mut().filter(|q| q.id == id && !q.is_failed()) else {
            return false;
        };
        let Some(c) = q.overview.as_mut().filter(|c| c.waiting && c.seq == seq) else {
            return false;
        };
        self.residency.clear();
        q.residency_gen = self.residency.generation();
        if c.range.start == 0 {
            q.overview = None;
            self.publish_rendered();
        } else {
            let end = c.range.start;
            c.range = end.saturating_sub(c.limit)..end;
            c.seq += 1;
            c.waiting = false;
            let stage = c.stage();
            self.next_mosaic_stage(stage);
        }
        true
    }

    // An overflow before manifest delivery has no host-side effects.
    pub(crate) fn shrink_overview(&mut self) -> bool {
        let Some(q) = self.query.as_mut() else {
            return false;
        };
        let Some(c) = q.overview.as_mut().filter(|c| c.range.len() > 1) else {
            return false;
        };
        c.limit = c.range.len() / 2;
        c.range.start = c.range.end - c.limit;
        q.phase = QueryPhase::Planning(c.stage());
        true
    }
}
