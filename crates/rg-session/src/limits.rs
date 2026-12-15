//! The single source of truth for every input-count limit the engine enforces.
//!
//! Hosts read these through [`Limits::current`] (wire command `Cmd::Limits`) instead of
//! hard-coding their own copies. A host may impose a *tighter* UX cap (the JS client caps
//! one layer at 16 sources) but must never accept more than the values here.

/// Painter scenes in one native mosaic.
pub const MAX_SCENES: u32 = 1024;
/// Maximum number of independent one-pixel contributions.
pub const MAX_SERIES_SCENES: u32 = 1024;
/// Inputs (expression slots) bound by one mosaic scene.
pub const MAX_INPUTS_PER_SCENE: u32 = 256;
/// Total `(source, band)` bindings across all scenes of one mosaic.
pub const MAX_MOSAIC_INPUTS: u32 = 4096;
/// `(source, band)` bindings of a single-layer native camera / RGB query.
pub const MAX_BINDINGS: u32 = 256;
/// Sources in one header-only probe.
pub const MAX_PROBE_SOURCES: u32 = 256;

/// A mosaic's drawable must span at least 1/this of the planned camera on each axis while a
/// manifest relying on padded coverage proofs is displayed (`rg_mosaic::MOSAIC_MIN_DRAW_FRACTION`).
pub const MOSAIC_MIN_DRAW_FRACTION: u32 = rg_exec::MOSAIC_MIN_DRAW_FRACTION;

/// The limits above as one value (the reply of `Cmd::Limits`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_scenes: u32,
    pub max_inputs_per_scene: u32,
    pub max_mosaic_inputs: u32,
    pub max_bindings: u32,
    pub max_probe_sources: u32,
    pub mosaic_min_draw_fraction: u32,
}

impl Limits {
    pub const fn current() -> Self {
        Self {
            max_scenes: MAX_SCENES,
            max_inputs_per_scene: MAX_INPUTS_PER_SCENE,
            max_mosaic_inputs: MAX_MOSAIC_INPUTS,
            max_bindings: MAX_BINDINGS,
            max_probe_sources: MAX_PROBE_SOURCES,
            mosaic_min_draw_fraction: MOSAIC_MIN_DRAW_FRACTION,
        }
    }

    pub const fn words(self) -> [u32; 6] {
        [
            self.max_scenes,
            self.max_inputs_per_scene,
            self.max_mosaic_inputs,
            self.max_bindings,
            self.max_probe_sources,
            self.mosaic_min_draw_fraction,
        ]
    }
}
