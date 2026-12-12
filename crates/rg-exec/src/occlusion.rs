//! Unified occlusion-pruning policy for mosaic execution.
//!
//! Occlusion culling appears at three points in the engine:
//! 1. Pre-decode block-statistics witnesses in [`crate::planning`].
//! 2. Raw-band mosaic opacity recertification and upper-scene eligibility in [`crate::band_pool`].
//! 3. Paged mosaic residency witnesses in [`crate::page_residency`].
//!
//! All three sites consult [`decide_occlusion`] so the shared safety invariants
//! (first-valid compositing, dynamic coverage enablement, opaque styling,
//! sampling reach, confirmed geometry, analytics preservation, and opacity
//! evidence) live in one explicit place.

/// How the upper layer's opacity was established for an occlusion proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpacityEvidence {
    /// Complete rendered upper pixels (e.g. R32UI or RGBA8 pages with no nodata).
    RenderedPixels,
    /// Raw band values certified by continuous-domain proof or per-texel VM evaluation.
    RawBandEval,
    /// Pre-decode block statistics proving every output pixel is valid.
    BlockStats,
}

/// Inputs to the unified occlusion-pruning policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OcclusionContext {
    /// True when the composite semantics are first-valid (painter's order).
    pub first_valid: bool,
    /// True when `Config::dynamic_coverage` is enabled.
    pub dynamic_coverage: bool,
    /// True when the active color LUT / style cannot discard or make pixels transparent.
    pub lut_opaque: bool,
    /// True when sampling is nearest-neighbor (or the proof already accounts for
    /// bilinear interpolation across the filter footprint / continuous domain).
    pub nearest_sampling: bool,
    /// True when every participating source's geometry is confirmed against the server.
    pub geometry_confirmed: bool,
    /// True when viewport analytics (histogram / sketch) still require this tile.
    pub analytics_needs_tile: bool,
    /// Opacity proof backing the occlusion claim, if available.
    pub evidence: Option<OpacityEvidence>,
}

/// Why an occlusion candidate must be kept instead of pruned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeepReason {
    /// Non-first-valid compositing (e.g. min/max/median) needs lower layers.
    NonFirstValid,
    /// Dynamic coverage culling is disabled by configuration.
    DynamicCoverageDisabled,
    /// The active style/LUT may produce transparent or discarded pixels.
    StyleMayDiscard,
    /// Bilinear sampling can reach across texel boundaries without a continuous-domain proof.
    BilinearReach,
    /// Source geometry has not been confirmed (e.g. unverified packed metadata).
    UnconfirmedGeometry,
    /// Viewport analytics still require this tile's samples.
    AnalyticsRequired,
    /// No sufficient opacity evidence is available to prove occlusion.
    InsufficientEvidence,
}

/// Result of evaluating whether a lower tile/page may be pruned by an upper layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OcclusionDecision {
    Prune,
    Keep(KeepReason),
}

impl OcclusionDecision {
    #[inline]
    pub(crate) fn should_prune(self) -> bool {
        matches!(self, Self::Prune)
    }
}

/// Pure occlusion-pruning decision shared by planning, raw-band pools, and page residency.
pub(crate) fn decide_occlusion(ctx: OcclusionContext) -> OcclusionDecision {
    if !ctx.first_valid {
        return OcclusionDecision::Keep(KeepReason::NonFirstValid);
    }
    if !ctx.dynamic_coverage {
        return OcclusionDecision::Keep(KeepReason::DynamicCoverageDisabled);
    }
    if !ctx.lut_opaque {
        return OcclusionDecision::Keep(KeepReason::StyleMayDiscard);
    }
    if !ctx.nearest_sampling {
        return OcclusionDecision::Keep(KeepReason::BilinearReach);
    }
    if !ctx.geometry_confirmed {
        return OcclusionDecision::Keep(KeepReason::UnconfirmedGeometry);
    }
    if ctx.analytics_needs_tile {
        return OcclusionDecision::Keep(KeepReason::AnalyticsRequired);
    }
    match ctx.evidence {
        Some(
            OpacityEvidence::RenderedPixels
            | OpacityEvidence::RawBandEval
            | OpacityEvidence::BlockStats,
        ) => OcclusionDecision::Prune,
        None => OcclusionDecision::Keep(KeepReason::InsufficientEvidence),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prunable(evidence: OpacityEvidence) -> OcclusionContext {
        OcclusionContext {
            first_valid: true,
            dynamic_coverage: true,
            lut_opaque: true,
            nearest_sampling: true,
            geometry_confirmed: true,
            analytics_needs_tile: false,
            evidence: Some(evidence),
        }
    }

    #[test]
    fn prunes_with_any_valid_evidence_when_all_guards_pass() {
        for evidence in [
            OpacityEvidence::RenderedPixels,
            OpacityEvidence::RawBandEval,
            OpacityEvidence::BlockStats,
        ] {
            let decision = decide_occlusion(prunable(evidence));
            assert_eq!(decision, OcclusionDecision::Prune);
            assert!(decision.should_prune());
        }
    }

    #[test]
    fn keeps_when_non_first_valid() {
        let mut ctx = prunable(OpacityEvidence::RenderedPixels);
        ctx.first_valid = false;
        assert_eq!(
            decide_occlusion(ctx),
            OcclusionDecision::Keep(KeepReason::NonFirstValid)
        );
        assert!(!decide_occlusion(ctx).should_prune());
    }

    #[test]
    fn keeps_when_dynamic_coverage_disabled() {
        let mut ctx = prunable(OpacityEvidence::RenderedPixels);
        ctx.dynamic_coverage = false;
        assert_eq!(
            decide_occlusion(ctx),
            OcclusionDecision::Keep(KeepReason::DynamicCoverageDisabled)
        );
    }

    #[test]
    fn keeps_when_style_may_discard() {
        let mut ctx = prunable(OpacityEvidence::RenderedPixels);
        ctx.lut_opaque = false;
        assert_eq!(
            decide_occlusion(ctx),
            OcclusionDecision::Keep(KeepReason::StyleMayDiscard)
        );
    }

    #[test]
    fn keeps_when_bilinear_reach_unproven() {
        let mut ctx = prunable(OpacityEvidence::RawBandEval);
        ctx.nearest_sampling = false;
        assert_eq!(
            decide_occlusion(ctx),
            OcclusionDecision::Keep(KeepReason::BilinearReach)
        );
    }

    #[test]
    fn keeps_when_geometry_unconfirmed() {
        let mut ctx = prunable(OpacityEvidence::BlockStats);
        ctx.geometry_confirmed = false;
        assert_eq!(
            decide_occlusion(ctx),
            OcclusionDecision::Keep(KeepReason::UnconfirmedGeometry)
        );
    }

    #[test]
    fn keeps_when_analytics_requires_tile() {
        let mut ctx = prunable(OpacityEvidence::BlockStats);
        ctx.analytics_needs_tile = true;
        assert_eq!(
            decide_occlusion(ctx),
            OcclusionDecision::Keep(KeepReason::AnalyticsRequired)
        );
    }

    #[test]
    fn keeps_when_evidence_is_missing() {
        let mut ctx = prunable(OpacityEvidence::RenderedPixels);
        ctx.evidence = None;
        assert_eq!(
            decide_occlusion(ctx),
            OcclusionDecision::Keep(KeepReason::InsufficientEvidence)
        );
    }
}
