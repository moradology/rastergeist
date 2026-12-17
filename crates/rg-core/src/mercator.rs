//! Spherical Web Mercator (`EPSG:3857`) constants, periodic wrapping and `[f64; 4]` boxes.

/// Sphere radius of spherical Web Mercator, in metres.
pub const EARTH_RADIUS: f64 = pure_proj_core::tiles::WEB_MERCATOR_R;
/// Half-extent of the square Web Mercator domain (`π · EARTH_RADIUS` metres).
pub const CAP: f64 = 20_037_508.342_789_244;
/// Period of `EPSG:3857` in `x`.
pub const WORLD: f64 = 2.0 * CAP;
/// Latitude (degrees) at which spherical Web Mercator reaches `±CAP`.
pub const MAX_LAT: f64 = pure_proj_core::tiles::WEB_MERCATOR_MAX_LAT;

/// `EPSG:3857` bounds `(min_x, min_y, max_x, max_y)` of XYZ tile `z/x/y`.
///
/// Same arithmetic as `cogzilla-raster` 0.15's `tile_bounds_3857` (`max_x = min_x + span`), so
/// XYZ tiles keep the bit-exact extents they had before that dependency was dropped.
pub fn xyz_tile_bounds(z: u8, x: u32, y: u32) -> (f64, f64, f64, f64) {
    let origin_shift = std::f64::consts::PI * EARTH_RADIUS;
    let span = (2.0 * origin_shift) / (1u64 << z) as f64;
    let min_x = -origin_shift + f64::from(x) * span;
    let max_y = origin_shift - f64::from(y) * span;
    (min_x, max_y - span, min_x + span, max_y)
}

/// The copy of `x` (modulo `period`) nearest to `reference`.
///
/// Tie rule: when `x` is already exactly half a period from `reference`, both
/// copies are equally near and `x` is returned unchanged. This lets a global
/// raster keep ownership of its left edge and exclude its right edge.
///
/// Further out, an exact tie (an odd number of half periods, at least three)
/// resolves to the copy on the far side of `reference` from `x`.
#[inline]
pub fn wrap_near(x: f64, reference: f64, period: f64) -> f64 {
    if (reference - x).abs() <= period * 0.5 {
        x
    } else {
        x + ((reference - x) / period).round() * period
    }
}

/// Wrap an `EPSG:3857` x coordinate into `[-CAP, CAP)`.
///
/// Leaves coordinates already in `[-CAP, CAP)` bit-for-bit unchanged so small
/// values do not lose precision from adding and subtracting `CAP`.
#[inline]
pub fn wrap_x(x: f64) -> f64 {
    if (-CAP..CAP).contains(&x) {
        x
    } else {
        (x + CAP).rem_euclid(WORLD) - CAP
    }
}

/// Axis-aligned box `[min_x, min_y, max_x, max_y]`.
///
/// Distinct from the named-field [`crate::Bounds`].
pub type Bounds = [f64; 4];

/// The box containing nothing: the identity for [`extend`].
pub const EMPTY: Bounds = [
    f64::INFINITY,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NEG_INFINITY,
];

/// Grow `b` to contain the point `p`.
#[inline]
pub fn extend(b: &mut Bounds, p: [f64; 2]) {
    for i in 0..2 {
        b[i] = b[i].min(p[i]);
        b[i + 2] = b[i + 2].max(p[i]);
    }
}

/// Whether two closed boxes intersect, including along an edge or at a corner.
#[inline]
pub fn touches(a: Bounds, b: Bounds) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_agree_with_the_sphere() {
        assert_eq!(CAP, std::f64::consts::PI * EARTH_RADIUS);
        let edge = EARTH_RADIUS * MAX_LAT.to_radians().tan().asinh();
        assert!((edge - CAP).abs() < 1e-6);
    }

    #[test]
    fn wrap_near_picks_the_nearest_copy() {
        for period in [360., WORLD, std::f64::consts::TAU] {
            let x = period * 0.125;
            for k in [-3., -1., 0., 1., 3.] {
                let got = wrap_near(x + k * period, 0., period);
                assert!((got - x).abs() < period * 1e-12, "{period} {k} {got}");
            }
        }
    }

    #[test]
    fn wrap_near_keeps_x_at_a_half_period_tie() {
        for (period, half) in [(360., 180.), (WORLD, CAP)] {
            assert_eq!(wrap_near(half, 0., period), half);
            assert_eq!(wrap_near(-half, 0., period), -half);
            assert_eq!(wrap_near(0., half, period), 0.);
            assert_eq!(wrap_near(0., -half, period), 0.);
        }
        // Three half periods out, the tie resolves past the reference.
        assert_eq!(wrap_near(540., 0., 360.), -180.);
        assert_eq!(wrap_near(-540., 0., 360.), 180.);
    }

    #[test]
    fn wrap_x_preserves_canonical_precision() {
        let near_edge = 1019.9999999999_f64;
        assert_eq!(wrap_x(near_edge).to_bits(), near_edge.to_bits());
        assert_eq!(wrap_x(-CAP).to_bits(), (-CAP).to_bits());
        assert_eq!(wrap_x(CAP), -CAP);
        assert!((wrap_x(near_edge + WORLD) - near_edge).abs() < 1e-7);
        assert!((wrap_x(near_edge - WORLD) - near_edge).abs() < 1e-7);
    }

    #[test]
    fn boxes_extend_from_empty_and_touch_when_closed() {
        let mut b = EMPTY;
        assert!(!touches(b, [0., 0., 1., 1.]));
        extend(&mut b, [2., -1.]);
        assert_eq!(b, [2., -1., 2., -1.]);
        extend(&mut b, [-3., 4.]);
        assert_eq!(b, [-3., -1., 2., 4.]);
        assert!(touches(b, [2., 4., 5., 5.]));
        assert!(!touches(b, [2.5, 0., 5., 1.]));
    }
}
