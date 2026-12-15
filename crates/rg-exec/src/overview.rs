//! One immutable painter stack, planned in descending half-open ranges.
//! A delivered batch remains the only owner of scratch until the host has
//! enqueued its draw. No part of the next manifest can cross that barrier.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MosaicStrategy {
    #[default]
    Native,
    Overview {
        scratch_cap: u64,
        max_batch_scenes: usize,
    },
}

pub(crate) struct Cursor {
    target: Box<Target>,
    pub range: std::ops::Range<usize>,
    pub scratch_cap: u64,
    limit: usize,
    pub seq: u32,
    pub waiting: bool,
}

impl Cursor {
    pub fn new(target: &Target) -> Option<Self> {
        let Target::Mosaic {
            strategy:
                MosaicStrategy::Overview {
                    scratch_cap,
                    max_batch_scenes,
                },
            analytics: false,
            projection: None,
            scenes,
            ..
        } = target
        else {
            return None;
        };
        let end = scenes.len();
        let limit = (*max_batch_scenes).clamp(1, 16);
        Some(Self {
            target: Box::new(target.clone()),
            range: end.saturating_sub(limit)..end,
            scratch_cap: *scratch_cap,
            limit,
            seq: 1,
            waiting: false,
        })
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

    pub fn overview_ready(&self) -> Option<(u32, bool, u64)> {
        let c = self.query.as_ref()?.overview.as_ref()?;
        c.waiting
            .then(|| (c.seq, c.range.start == 0, self.residency.gpu_bytes()))
    }

    pub fn acknowledge_overview(&mut self, id: QueryId, seq: u32) -> bool {
        let Some(q) = self.query.as_mut().filter(|q| q.id == id) else {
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
