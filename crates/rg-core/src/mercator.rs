//! Spherical Web Mercator (`EPSG:3857`) constants.
//!
//! Generic 2D planar box and periodic-wrapping helpers live in [`crate::plane`]
//! and are re-exported here for compatibility.

pub use crate::plane::{Bounds, EMPTY, extend, touches, wrap_near};

/// Sphere radius of spherical Web Mercator, in metres.
pub const EARTH_RADIUS: f64 = cogzilla_raster::mercator::WEB_MERCATOR_R;
/// Half-extent of the square Web Mercator domain (`π · EARTH_RADIUS` metres).
pub const CAP: f64 = 20_037_508.342_789_244;
/// Period of `EPSG:3857` in `x`.
pub const WORLD: f64 = 2.0 * CAP;
/// Latitude (degrees) at which spherical Web Mercator reaches `±CAP`.
pub const MAX_LAT: f64 = cogzilla_raster::mercator::WEB_MERCATOR_MAX_LAT;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_agree_with_the_sphere() {
        assert_eq!(CAP, std::f64::consts::PI * EARTH_RADIUS);
        let edge = EARTH_RADIUS * MAX_LAT.to_radians().tan().asinh();
        assert!((edge - CAP).abs() < 1e-6);
    }
}
