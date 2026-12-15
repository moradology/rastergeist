//! Whole-unit predicate pushdown over validated block statistics.
use crate::{NativeOutput, Plan, UnitKind};
use rg_core::{BlockKey, SourceId};
use rg_expr::{AbsVal, Program, Prune, Validity3, decide};
use rg_kernel::{Affine1, CoarseSketch, ResampleMode, mixture_quantile};
use std::collections::{BTreeMap, BTreeSet};

/// Queries are always keyed by physical IFD, block, and sample plane.
pub trait BlockStats {
    fn abs(&self, key: BlockKey, plane: u32, nodata: Option<f64>) -> Option<AbsVal>;
    fn sketch(&self, key: BlockKey, plane: u32, nodata: Option<f64>) -> Option<CoarseSketch>;
    /// Includes invalid pixels, excludes right/bottom tile padding. Available from geometry
    /// even when the particular source has no sidecar.
    fn in_image_pixels(&self, key: BlockKey) -> Option<u64>;

    /// Optional joint distribution. Implementations must match the exact bytecode and the
    /// ordered physical bindings. Raw marginal sketches cannot answer this question.
    fn program_sketch(
        &self,
        _bytecode: &[u32],
        _bindings: &[(u8, BlockKey, u16)],
    ) -> Option<CoarseSketch> {
        None
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PruneReport {
    pub units_nodata: u32,
    pub units_const: u32,
    pub blocks_dropped: u32,
    pub bytes_dropped: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProvisionalStretch {
    pub p02: f32,
    pub p98: f32,
    pub approx: &'static str,
}

impl Plan {
    pub fn prune(
        &mut self,
        program: &Program,
        stats: &dyn BlockStats,
        resample: ResampleMode,
    ) -> PruneReport {
        self.prune_with_witnesses(program, stats, resample, None)
    }

    /// Also collect native tiles proven to pack a finite word for every texel.
    pub fn prune_with_witnesses(
        &mut self,
        program: &Program,
        stats: &dyn BlockStats,
        resample: ResampleMode,
        mut confirmed: Option<&mut BTreeSet<u32>>,
    ) -> PruneReport {
        // NativeRowPlanner appends each tile's complete-width strips in row order.
        // A gap (including a retained prefix) cannot complete a certificate.
        let mut valid_prefix = None;
        let mut report = PruneReport::default();
        if matches!(self.kind, crate::PlanKind::Composite { .. }) {
            return report;
        }
        let mut cache = BTreeMap::new();
        let mut inputs = vec![None; usize::from(program.num_inputs())];
        for unit in &mut self.units {
            // A raw GPU band goes to the renderer before the expression is evaluated.
            if unit.deps.is_empty()
                || unit.deps.iter().any(|d| d.role != crate::DepRole::Value)
                || matches!(
                    unit.kind,
                    UnitKind::Native {
                        output: NativeOutput::Band { .. },
                        ..
                    } | UnitKind::Fill { .. }
                )
            {
                continue;
            }
            inputs.fill(None);
            let complete = unit.deps.iter().all(|d| {
                let val = *cache.entry((d.block, d.band_offset)).or_insert_with(|| {
                    stats.abs(
                        d.block,
                        d.band_offset.into(),
                        self.blocks[&d.block].spec.nodata,
                    )
                });
                let Some(val) = val else {
                    return false;
                };
                if let Some(slot) = inputs.get_mut(usize::from(d.input_idx)) {
                    *slot = Some(slot.map_or(val, |prior: AbsVal| prior.join(val)));
                }
                true
            });
            if !complete {
                continue;
            }
            let warped = matches!(unit.kind, UnitKind::Warped(_));
            let bounds: Vec<_> = inputs
                .iter()
                .map(|v| {
                    // Missing slots may be sparse or mirrored GPU bands. Neither is evidence
                    // for a particular value. At a warp edge the owning texel may be outside.
                    let mut v = v.unwrap_or(AbsVal::UNKNOWN);
                    if warped {
                        if resample == ResampleMode::Bilinear {
                            v = v.bilinear();
                        }
                        if v.validity == Validity3::AllValid {
                            v.validity = Validity3::Mixed;
                        }
                    }
                    v
                })
                .collect();
            let output = program.eval_interval_refined(&bounds);
            if let Some(tiles) = confirmed.as_deref_mut()
                && let UnitKind::Native {
                    tile,
                    output: NativeOutput::Display,
                } = unit.kind
                && output.is_all_valid_finite()
            {
                let r = unit.output_rect;
                if r.x0 == 0
                    && r.width() == tile.valid_rect.width()
                    && (r.y0 == 0 || valid_prefix == Some((tile.tile_id, r.y0)))
                {
                    valid_prefix = Some((tile.tile_id, r.y1));
                    if r.y1 == tile.valid_rect.height() {
                        tiles.insert(tile.tile_id);
                    }
                }
            }
            let fill = decide(output);
            match fill {
                Prune::Fetch => continue,
                Prune::Const(_) => report.units_const += 1,
                Prune::Nodata => report.units_nodata += 1,
            }
            unit.deps.clear();
            let inner = Box::new(std::mem::replace(&mut unit.kind, UnitKind::Aligned));
            unit.kind = UnitKind::Fill { fill, inner };
        }
        if report.units_const == 0 && report.units_nodata == 0 {
            return report;
        }

        self.block_to_units.clear();
        for block in self.blocks.values_mut() {
            block.use_positions.clear();
            block.total_uses = 0;
            block.needed_rows = 0;
        }
        for unit in &self.units {
            let whole = matches!(
                unit.kind,
                UnitKind::Native {
                    output: NativeOutput::Display | NativeOutput::Band { .. },
                    ..
                }
            );
            for dep in &unit.deps {
                let block = self
                    .blocks
                    .get_mut(&dep.block)
                    .expect("dependency of a planned unit");
                block.needed_rows =
                    block
                        .needed_rows
                        .max(if whole || block.spec.caps().whole_chunk {
                            block.spec.height
                        } else {
                            dep.row_end
                        });
                if block.use_positions.last() != Some(&unit.order_idx) {
                    block.use_positions.push(unit.order_idx);
                    block.total_uses += 1;
                    self.block_to_units
                        .entry(dep.block)
                        .or_default()
                        .push(unit.id);
                }
            }
        }
        self.blocks.retain(|_, b| {
            if b.total_uses > 0 {
                return true;
            }
            report.blocks_dropped += 1;
            report.bytes_dropped += u64::from(b.compressed_len);
            false
        });
        report
    }

    /// Estimate the output quantiles over the union of source blocks. The callback supplies
    /// the selected source's raw Band calibration. Weight, bias and clamp come from the VM.
    pub fn provisional_stretch(
        &self,
        program: &Program,
        stats: &dyn BlockStats,
        affines: &dyn Fn(SourceId) -> Affine1,
    ) -> Option<ProvisionalStretch> {
        if self
            .units
            .iter()
            .any(|u| u.deps.iter().any(|d| d.role != crate::DepRole::Value))
        {
            return None;
        }
        let form = program
            .linear_form()
            .filter(|f| f.right.is_none() && f.numerator_scale.is_none());
        let mut parts = Vec::new();
        let mut covered = 0u128;
        let mut total = 0u128;
        if let Some(form) = form {
            let keys: BTreeSet<_> = self
                .units
                .iter()
                .flat_map(|u| u.deps.iter())
                .filter(|d| d.input_idx == form.left.input)
                .map(|d| (d.block, d.band_offset))
                .collect();
            for (key, plane) in keys {
                let pixels = u128::from(stats.in_image_pixels(key)?);
                total += pixels;
                if let Some(sketch) = stats.sketch(key, plane.into(), self.blocks[&key].spec.nodata)
                {
                    let affine = Affine1 {
                        weight: form.weights[0].get(),
                        bias: form.bias.get(),
                        bounds: form.bounds.map(|(lo, hi)| (lo.get(), hi.get())),
                        ..affines(key.source)
                    };
                    parts.push((sketch, affine));
                    covered += pixels;
                }
            }
        } else {
            // A joint sketch describes co-registered pixels. Warp patches may combine
            // unrelated footprints, so a precomputed pixelwise distribution cannot serve them.
            if matches!(self.kind, crate::PlanKind::Reprojected(_)) {
                return None;
            }
            let key = rg_expr::gpu::encode_gpu(program).ok()?;
            let bindings: BTreeSet<Vec<_>> = self
                .units
                .iter()
                .filter(|u| !u.deps.is_empty())
                .map(|u| {
                    let mut bindings: Vec<_> = u
                        .deps
                        .iter()
                        .map(|d| (d.input_idx, d.block, d.band_offset))
                        .collect();
                    bindings.sort_unstable();
                    bindings
                })
                .collect();
            for binds in bindings {
                let pixels = u128::from(stats.in_image_pixels(binds[0].1)?);
                total += pixels;
                if binds.len() == usize::from(program.num_inputs())
                    && let Some(sketch) = stats.program_sketch(key.words(), &binds)
                {
                    covered += pixels;
                    parts.push((sketch, Affine1::default()));
                }
            }
        }
        if total == 0 || covered * 10 < total * 9 {
            return None;
        }
        let parts: Vec<_> = parts
            .iter()
            .map(|(sketch, affine)| (sketch, *affine))
            .collect();
        let p02 = mixture_quantile(&parts, 0.02)?;
        let p98 = mixture_quantile(&parts, 0.98)?;
        Some(ProvisionalStretch {
            p02,
            p98,
            approx: "block-footprint",
        })
    }
}
