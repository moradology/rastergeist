//! The 256-lane bytecode VM evaluates expressions with three-state validity.
//! Band transforms, weighted two-band sums, and ratios with a difference
//! numerator can stream directly to R32UI words using four-lane vectors. Both paths
//! share ordered clamp and finite-value packing, with SIMD128 on Wasm, NEON
//! on ARM64, and portable lanes elsewhere.

mod quad;
pub use quad::{R32uiPlan, WriteRowOutcome};

pub mod sketch;
pub use sketch::{CoarseSketch, DdSketch};
pub mod stretch;
pub use stretch::{Affine1, mixture_quantile};

pub mod bandmath;
pub mod composite;
#[cfg(feature = "contours")]
pub mod contour;
#[cfg(feature = "contours")]
pub use contour::{GridLayout, ScalarGrid};
pub mod focal;
mod math_fast;
#[cfg(feature = "stencils")]
pub mod speckle;
#[cfg(feature = "stencils")]
pub mod terrain;
mod histogram;
pub use histogram::{Histogram, HistogramStrip};
#[cfg(feature = "zonal-stats")]
pub mod zonal;
#[cfg(feature = "zonal-stats")]
pub use zonal::{StripZonalPort, ZonalSummary};

pub mod load;
pub use load::{
    RawBlockSummary, RowView, SampleError, ScalarSampleType, decode_sample_f64, nodata_matches,
    nodata_representable, reconcile_nodata,
};

mod pack;
pub use pack::{RgbStretch, apply_opacity, pack_rgb_rgba8, source_opacity};

pub use cmaps::{ColormapError, ColormapLut, ColormapName};

mod ramp;
pub use ramp::{ColorRamp, discrete_index, lut_index};

mod resample;
pub use resample::{ResampleMode, SourceWindow};

mod vm;
pub use vm::{Frame, Validity};

// Shared names that `quad` and `r32ui_tests` resolve through `super`.
use load::exact_f32;
#[cfg(test)]
use load::summary_from_counts;
use rg_core::{ByteOrder, LANES, SampleType, Summary};
#[cfg(test)]
use rg_expr::{F32Bits, Insn, Op, Program};

#[cfg(test)]
mod r32ui_tests;

#[cfg(test)]
mod interval_tests;
