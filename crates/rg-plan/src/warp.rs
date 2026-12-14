use super::*;
use std::cell::Cell;

/// Casting just below an integer can round onto the next texel, even after
/// subtracting a small window origin. Preserve the owning texel at that tie.
fn local_coord(value: f64, origin: u32) -> f32 {
    let local = value - f64::from(origin);
    let rounded = local as f32;
    if f64::from(rounded).floor() > local.floor() {
        rounded.next_down()
    } else {
        rounded
    }
}

trait BitEq {
    fn bit_eq(&self, other: &Self) -> bool;
}

impl BitEq for f64 {
    #[inline]
    fn bit_eq(&self, other: &Self) -> bool {
        !self.is_nan() && self.to_bits() == other.to_bits()
    }
}

impl BitEq for bool {
    #[inline]
    fn bit_eq(&self, other: &Self) -> bool {
        self == other
    }
}

impl BitEq for i8 {
    #[inline]
    fn bit_eq(&self, other: &Self) -> bool {
        self == other
    }
}

impl BitEq for cogzilla_proj::SweepAxis {
    #[inline]
    fn bit_eq(&self, other: &Self) -> bool {
        self == other
    }
}

impl<const N: usize> BitEq for [f64; N] {
    #[inline]
    fn bit_eq(&self, other: &Self) -> bool {
        self.iter().zip(other).all(|(a, b)| a.bit_eq(b))
    }
}

macro_rules! impl_bit_eq {
    ($ty:path { $($f:ident),+ $(,)? }) => {
        impl BitEq for $ty {
            fn bit_eq(&self, other: &Self) -> bool {
                let $ty { $($f),+ } = self;
                $( $f.bit_eq(&other.$f) )&&+
            }
        }
    };
}

impl_bit_eq!(cogzilla_proj::Ellipsoid { a, f, e, e2 });
impl_bit_eq!(cogzilla_proj::HelmertTransform {
    local_ellip, dx, dy, dz, rx, ry, rz, scale
});
impl_bit_eq!(cogzilla_proj::TransverseMercator {
    lon0, k0, false_easting, false_northing, e, rect_a, alpha, beta, delta, m0, unit
});
impl_bit_eq!(cogzilla_proj::AlbersEqualArea {
    a, e, e2, lon0, n, c, rho0, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::LambertConformalConic {
    a, e, lon0, n, f_const, rho0, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::PolarStereographic {
    a, e, lon0, south, scale_factor, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::LambertAzimuthalEqualArea {
    a, e, e2, lon0, lat0, pole, qp, rq, sin_b1, cos_b1, d, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::Sinusoidal {
    a, e2, lon0, rect_a, to_mu, from_mu, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::CylindricalEqualArea {
    a, e, e2, lon0, k0, qp, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::EqualEarth {
    a, e, e2, lon0, qp, rq, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::Mollweide {
    a, lon0, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::Equirectangular {
    a, e2, lon0, lat0, cos_lat_ts, r_parallel, rect_a, m0, to_mu, from_mu, false_easting,
    false_northing, unit
});
impl_bit_eq!(cogzilla_proj::Mercator {
    e, lon0, ak, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::ObliqueStereographic {
    e, lon0, k0, r, n, c, ln_c, chi0, sin_chi0, cos_chi0, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::SwissObliqueMercator {
    e, lon0, alpha, b0, sin_b0, cos_b0, k, r, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::Geostationary {
    a, b, e2, ab2, ba2, h, big_h, lon0, sweep, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::HotineObliqueMercator {
    e, big_a, big_b, big_e, lon0, gamma0, sin_gamma0, cos_gamma0, alpha_c, gamma_c,
    sin_gamma_c, cos_gamma_c, u_c, no_uoff, false_easting, false_northing, unit
});
impl_bit_eq!(cogzilla_proj::Krovak {
    e, lon0, alpha, sin_alpha_c, cos_alpha_c, s0, ln_k, n, rho0, east_north, false_easting,
    false_northing, unit
});

impl BitEq for cogzilla_proj::RotatedPole {
    fn bit_eq(&self, other: &Self) -> bool {
        // Derived private trigonometric caches are checked via `PartialEq`;
        // public inputs are checked bitwise so signed zeros stay distinct.
        self == other
            && self.grid_north_pole_lat.bit_eq(&other.grid_north_pole_lat)
            && self.grid_north_pole_lon.bit_eq(&other.grid_north_pole_lon)
            && self.north_pole_grid_lon.bit_eq(&other.north_pole_grid_lon)
    }
}

/// Structural bitwise equality across all `CrsModel` variants and parameters.
/// Rejects NaN parameters and distinguishes `-0.0` from `+0.0` with zero allocations.
fn bit_identical_crs(a: &CrsModel, b: &CrsModel) -> bool {
    match (a, b) {
        (CrsModel::Epsg3857, CrsModel::Epsg3857)
        | (CrsModel::WorldMercator, CrsModel::WorldMercator)
        | (CrsModel::Geographic, CrsModel::Geographic) => true,
        (CrsModel::TransverseMercator(x), CrsModel::TransverseMercator(y)) => x.bit_eq(y),
        (CrsModel::Albers(x), CrsModel::Albers(y)) => x.bit_eq(y),
        (CrsModel::LambertConformalConic(x), CrsModel::LambertConformalConic(y)) => x.bit_eq(y),
        (CrsModel::PolarStereographic(x), CrsModel::PolarStereographic(y)) => x.bit_eq(y),
        (CrsModel::Laea(x), CrsModel::Laea(y)) => x.bit_eq(y),
        (CrsModel::Sinusoidal(x), CrsModel::Sinusoidal(y)) => x.bit_eq(y),
        (CrsModel::CylindricalEqualArea(x), CrsModel::CylindricalEqualArea(y)) => x.bit_eq(y),
        (CrsModel::EqualEarth(x), CrsModel::EqualEarth(y)) => x.bit_eq(y),
        (CrsModel::Mollweide(x), CrsModel::Mollweide(y)) => x.bit_eq(y),
        (CrsModel::Equirectangular(x), CrsModel::Equirectangular(y)) => x.bit_eq(y),
        (CrsModel::Mercator(x), CrsModel::Mercator(y)) => x.bit_eq(y),
        (CrsModel::ObliqueStereographic(x), CrsModel::ObliqueStereographic(y)) => x.bit_eq(y),
        (CrsModel::SwissObliqueMercator(x), CrsModel::SwissObliqueMercator(y)) => x.bit_eq(y),
        (CrsModel::Geostationary(x), CrsModel::Geostationary(y)) => x.bit_eq(y),
        (CrsModel::HotineObliqueMercator(x), CrsModel::HotineObliqueMercator(y)) => x.bit_eq(y),
        (CrsModel::RotatedPole(x), CrsModel::RotatedPole(y)) => x.bit_eq(y),
        (CrsModel::Krovak(x), CrsModel::Krovak(y)) => x.bit_eq(y),
        (
            CrsModel::DatumShifted {
                inner: i1,
                helmert: h1,
            },
            CrsModel::DatumShifted {
                inner: i2,
                helmert: h2,
            },
        ) => bit_identical_crs(i1, i2) && h1.bit_eq(h2),
        (
            CrsModel::Epsg3857
            | CrsModel::WorldMercator
            | CrsModel::Geographic
            | CrsModel::TransverseMercator(_)
            | CrsModel::Albers(_)
            | CrsModel::LambertConformalConic(_)
            | CrsModel::PolarStereographic(_)
            | CrsModel::Laea(_)
            | CrsModel::Sinusoidal(_)
            | CrsModel::CylindricalEqualArea(_)
            | CrsModel::EqualEarth(_)
            | CrsModel::Mollweide(_)
            | CrsModel::Equirectangular(_)
            | CrsModel::Mercator(_)
            | CrsModel::ObliqueStereographic(_)
            | CrsModel::SwissObliqueMercator(_)
            | CrsModel::Geostationary(_)
            | CrsModel::HotineObliqueMercator(_)
            | CrsModel::RotatedPole(_)
            | CrsModel::Krovak(_)
            | CrsModel::DatumShifted { .. },
            _,
        ) => false,
    }
}

impl ReprojPlanMeta {
    pub(crate) fn new(
        dst_crs: CrsModel,
        dst_pixel_to_crs: Affine2D,
        src_crs_models: Vec<CrsModel>,
        src_grids: Vec<GeoGrid>,
        resolved_ifds: Vec<u16>,
    ) -> Self {
        assert_eq!(src_crs_models.len(), src_grids.len());
        // `fill_patch` reads only the destination mapping, the slot's grid and its CRS.
        // Never use the tolerant `same_pixel_edge_grid` here: a 1e-9 shift moves samples.
        let uv_class = (0..src_grids.len())
            .map(|i| {
                (0..i)
                    .find(|&j| {
                        src_grids[i].bit_identical_unprojection(&src_grids[j])
                            && bit_identical_crs(&src_crs_models[i], &src_crs_models[j])
                    })
                    .unwrap_or(i)
            })
            .collect();
        Self {
            dst_crs,
            dst_pixel_to_crs,
            src_crs_models,
            src_grids,
            resolved_ifds,
            uv_class,
            planning_warp_calls: 0,
            planning_proj_points: 0,
        }
    }

    /// The lowest slot whose `fill_patch` output equals this slot's bit for bit,
    /// for the same destination rectangle and window origin.
    pub fn uv_class(&self, slot: usize) -> usize {
        self.uv_class[slot]
    }

    pub fn tile_shape(&self, slot: usize) -> (u32, u32) {
        self.src_grids[slot].tile_shape()
    }

    /// Compute source-window-local coordinates and the half-open rectangle of owning
    /// texels. Planning and execution use the same projection and footprint test.
    pub fn fill_patch(
        &self,
        slot: usize,
        rect: Rect,
        origin: [u32; 2],
        u: &mut [f32],
        v: &mut [f32],
    ) -> (Rect, u64) {
        let grid = &self.src_grids[slot];
        let src = &self.src_crs_models[slot];
        let (w, h) = (rect.width() as usize, rect.height() as usize);
        let points = Cell::new(0);
        let exact = |i: usize, j: usize| {
            points.set(points.get() + 1);
            let (x, y) = self.dst_pixel_to_crs.forward(
                f64::from(rect.x0) + i as f64 + 0.5,
                f64::from(rect.y0) + j as f64 + 0.5,
            );
            self.dst_crs
                .transform_point(src, x, y)
                .map_or((f64::NAN, f64::NAN), |(x, y)| {
                    grid.unproject_in_crs(src, x, y)
                })
        };
        // Affine transforms are cheap to evaluate directly. For curved transforms
        // retain adaptive interpolation where its 0.05-texel precision is representable.
        let adaptive = src != &self.dst_crs && grid.width.max(grid.height) < (1 << 19);
        if adaptive {
            u.fill(f32::NAN);
            v.fill(f32::NAN);
            let cfg = AdaptiveGridConfig {
                grid_w: w,
                grid_h: h,
                halo: 0,
                out_w: w,
                out_h: h,
                src_w: grid.width as f32,
                src_h: grid.height as f32,
                check_subcell: false,
                jump_guard: true,
            };
            fill_adaptive_grid(
                &cfg,
                |i, j| {
                    let (x, y) = exact(i, j);
                    (x as f32, y as f32)
                },
                |_, _, _, _| false,
                u,
                v,
            );
        }
        let mut bounds = Rect::new(grid.width, grid.height, 0, 0);
        for j in 0..h {
            for i in 0..w {
                let k = j * w + i;
                // Interpolation can cross any texel boundary. Resolve ownership
                // before rounding to source-window-local f32 coordinates.
                let near_edge = |p: f32| (p - p.round()).abs() <= 0.1;
                let (x, y) = if !adaptive || near_edge(u[k]) || near_edge(v[k]) {
                    exact(i, j)
                } else {
                    (f64::from(u[k]), f64::from(v[k]))
                };
                if (0.0..f64::from(grid.width)).contains(&x)
                    && (0.0..f64::from(grid.height)).contains(&y)
                {
                    let (col, row) = (x as u32, y as u32);
                    bounds.x0 = bounds.x0.min(col);
                    bounds.y0 = bounds.y0.min(row);
                    bounds.x1 = bounds.x1.max(col + 1);
                    bounds.y1 = bounds.y1.max(row + 1);
                    u[k] = local_coord(x, origin[0]);
                    v[k] = local_coord(y, origin[1]);
                } else {
                    u[k] = f32::NAN;
                    v[k] = f32::NAN;
                }
            }
        }
        (bounds, points.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_identical_crs_distinguishes_signed_zero_and_nan() {
        let a = CrsModel::from_epsg(32610).unwrap();
        let mut b = a.clone();
        assert!(bit_identical_crs(&a, &b));
        if let CrsModel::TransverseMercator(tm) = &mut b {
            tm.false_northing = -0.0;
        }
        assert_eq!(a, b);
        assert!(!bit_identical_crs(&a, &b));

        let mut c = a.clone();
        if let CrsModel::TransverseMercator(tm) = &mut c {
            tm.false_northing = f64::NAN;
        }
        assert!(!bit_identical_crs(&c, &c));

        let r_pos = CrsModel::RotatedPole(cogzilla_proj::RotatedPole::new(0.0, 0.0, 0.0));
        let r_neg = CrsModel::RotatedPole(cogzilla_proj::RotatedPole::new(-0.0, 0.0, 0.0));
        assert!(bit_identical_crs(&r_pos, &r_pos));
        assert!(!bit_identical_crs(&r_pos, &r_neg));
    }
}
