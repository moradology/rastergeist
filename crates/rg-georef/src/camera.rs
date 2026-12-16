//! Statically dispatched target camera types.
//!
//! `TargetGrid` and `TargetCamera` describe display target semantics at the
//! planning boundary; mathematical kernels remain concrete per target.

#[cfg(feature = "pixel-grid")]
use crate::PlanError;

/// Display coordinate domain for a camera submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum TargetGrid {
    WebMercator3857,

    #[cfg(feature = "pixel-grid")]
    PixelGrid2D,
}

/// Target-tagged camera for callers opting into the generalized submission API.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetCamera {
    pub grid: TargetGrid,
    pub bounds: [f64; 4],
    pub width: u32,
    pub height: u32,
}

/// Camera in canonical source pixel-edge coordinates `[left, top, right, bottom]`.
///
/// Coordinate contract:
/// - Origin at the upper-left pixel edge `(0, 0)`.
/// - Positive X rightward, positive Y downward.
/// - Source extent `[0, width) × [0, height)`.
/// - Pixel centers at `(x + 0.5, y + 0.5)`.
/// - Fractional bounds and anisotropic zoom supported; no wrapping or latitude cap.
#[cfg(feature = "pixel-grid")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelCamera {
    pub bounds: [f64; 4],
    pub width: u32,
    pub height: u32,
}

#[cfg(feature = "pixel-grid")]
impl PixelCamera {
    /// Validate finite bounds (`left < right`, `top < bottom`) and positive viewport dimensions.
    pub fn validate(self) -> Result<(), PlanError> {
        let [left, top, right, bottom] = self.bounds;
        if self.width == 0
            || self.height == 0
            || !self.bounds.iter().all(|v| v.is_finite())
            || left >= right
            || top >= bottom
        {
            return Err(PlanError::InvalidCamera);
        }
        let [sx, sy] = self.resolution();
        if !(sx.is_finite() && sy.is_finite() && sx > 0.0 && sy > 0.0) {
            return Err(PlanError::InvalidCamera);
        }
        Ok(())
    }

    /// Reference source pixels per screen pixel along `[x, y]`.
    #[inline]
    pub fn resolution(self) -> [f64; 2] {
        [
            (self.bounds[2] - self.bounds[0]) / f64::from(self.width),
            (self.bounds[3] - self.bounds[1]) / f64::from(self.height),
        ]
    }

    /// Exact affine overview-selection scale `sx.min(sy)`.
    #[inline]
    pub fn target_scale(self) -> f64 {
        let [sx, sy] = self.resolution();
        sx.min(sy)
    }

    /// Map a screen pixel coordinate `(screen_x, screen_y)` (pixel-center convention)
    /// to reference source pixel-edge coordinates `[u, v]`.
    #[inline]
    pub fn screen_to_source(self, screen_x: f64, screen_y: f64) -> [f64; 2] {
        let [sx, sy] = self.resolution();
        [
            self.bounds[0] + (screen_x + 0.5) * sx,
            self.bounds[1] + (screen_y + 0.5) * sy,
        ]
    }

    /// Map a reference source pixel-edge coordinate `(u, v)` to screen pixel coordinates.
    #[inline]
    pub fn source_to_screen(self, u: f64, v: f64) -> [f64; 2] {
        let [sx, sy] = self.resolution();
        [
            (u - self.bounds[0]) / sx - 0.5,
            (v - self.bounds[1]) / sy - 0.5,
        ]
    }

    /// Test whether a source pixel-edge rectangle `[left, top, right, bottom]`
    /// overlaps this camera's bounds. Empty or non-finite rectangles return `false`.
    pub fn intersects(self, b: [f64; 4]) -> Result<bool, PlanError> {
        self.validate()?;
        if !b.iter().all(|x| x.is_finite()) || b[0] >= b[2] || b[1] >= b[3] {
            return Ok(false);
        }
        Ok(b[0] < self.bounds[2]
            && b[2] > self.bounds[0]
            && b[1] < self.bounds[3]
            && b[3] > self.bounds[1])
    }
}

#[cfg(feature = "pixel-grid")]
impl From<PixelCamera> for TargetCamera {
    #[inline]
    fn from(c: PixelCamera) -> Self {
        Self {
            grid: TargetGrid::PixelGrid2D,
            bounds: c.bounds,
            width: c.width,
            height: c.height,
        }
    }
}
