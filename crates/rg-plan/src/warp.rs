use super::*;
use pure_proj::Warp;
use rg_georef::pure_affine;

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
                            && src_crs_models[i].bit_eq(&src_crs_models[j])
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
        (
            self.evaluate_patch(slot, rect, Some((origin, u, v))),
            rect.area(),
        )
    }

    pub(super) fn patch_bounds(&self, slot: usize, rect: Rect) -> Rect {
        self.evaluate_patch(slot, rect, None)
    }

    fn evaluate_patch(
        &self,
        slot: usize,
        rect: Rect,
        mut output: Option<([u32; 2], &mut [f32], &mut [f32])>,
    ) -> Rect {
        let grid = &self.src_grids[slot];
        let src = &self.src_crs_models[slot];
        let dst = self.dst_pixel_to_crs;
        let warp = grid.warp(src, &self.dst_crs, dst);
        let mut bounds = Rect::new(grid.width, grid.height, 0, 0);
        let w = rect.width() as usize;
        if rect.is_empty() {
            return bounds;
        }
        if output.is_none()
            && let Some(warp) = &warp
        {
            return warp
                .source_bounds_in_grid(
                    rect.x0 as usize,
                    rect.y0 as usize,
                    w,
                    rect.height() as usize,
                    [grid.width, grid.height],
                )
                .map_or(bounds, |b| {
                    Rect::new(
                        b.min_x as u32,
                        b.min_y as u32,
                        b.max_x as u32 + 1,
                        b.max_y as u32 + 1,
                    )
                });
        }

        // A scaled overview can be invertible even when its base determinant
        // falls below Warp's threshold. Keep canonical unprojection for that case.
        let in_crs = warp.is_none();
        let warp = warp.unwrap_or_else(|| {
            Warp::new(
                src,
                &pure_proj::Affine2D::IDENTITY,
                &self.dst_crs,
                &pure_affine(dst),
            )
            .expect("identity affine is invertible")
        });
        let (mut cols, mut rows) = ([0.; 256], [0.; 256]);
        let mut index = 0;
        for y in rect.y0..rect.y1 {
            for x in (rect.x0..rect.x1).step_by(cols.len()) {
                let n = cols.len().min((rect.x1 - x) as usize);
                let _ = warp.row_from(y as usize, x as usize, &mut cols[..n], &mut rows[..n]);
                for i in 0..n {
                    let (u, v) = if in_crs {
                        grid.unproject_in_crs(src, cols[i], rows[i])
                    } else {
                        (cols[i], rows[i])
                    };
                    let inside = (0.0..f64::from(grid.width)).contains(&u)
                        && (0.0..f64::from(grid.height)).contains(&v);
                    if inside {
                        bounds.x0 = bounds.x0.min(u as u32);
                        bounds.y0 = bounds.y0.min(v as u32);
                        bounds.x1 = bounds.x1.max(u as u32 + 1);
                        bounds.y1 = bounds.y1.max(v as u32 + 1);
                    }
                    if let Some((origin, us, vs)) = &mut output {
                        (us[index], vs[index]) = if inside {
                            (local_coord(u, origin[0]), local_coord(v, origin[1]))
                        } else {
                            (f32::NAN, f32::NAN)
                        };
                    }
                    index += 1;
                }
            }
        }
        bounds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pure_proj::{Ellipsoid, Projection};
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};

    #[test]
    fn crs_model_bit_eq_distinguishes_signed_zero_and_nan() {
        let a = CrsModel::new(Projection::TransverseMercator(
            pure_proj::projections::TransverseMercator::new(
                Ellipsoid::WGS84,
                -123.0,
                0.0,
                0.9996,
                500_000.0,
                0.0,
            ),
        ));
        let b = CrsModel::new(Projection::TransverseMercator(
            pure_proj::projections::TransverseMercator::new(
                Ellipsoid::WGS84,
                -123.0,
                0.0,
                0.9996,
                500_000.0,
                -0.0,
            ),
        ));
        assert!(a.bit_eq(&a));
        assert_eq!(a, b);
        assert!(!a.bit_eq(&b));

        let c = CrsModel::new(Projection::TransverseMercator(
            pure_proj::projections::TransverseMercator::new(
                Ellipsoid::WGS84,
                -123.0,
                0.0,
                0.9996,
                500_000.0,
                f64::NAN,
            ),
        ));
        assert!(!c.bit_eq(&c));

        let r_pos = CrsModel::new(Projection::RotatedPole(
            pure_proj::projections::RotatedPole::new(0.0, 0.0, 0.0),
        ));
        let r_neg = CrsModel::new(Projection::RotatedPole(
            pure_proj::projections::RotatedPole::new(-0.0, 0.0, 0.0),
        ));
        assert!(r_pos.bit_eq(&r_pos));
        assert!(!r_pos.bit_eq(&r_neg));
    }

    #[test]
    fn fill_patch_nonzero_x0_matches_warp_row_full_width_slice() {
        let cases = [
            (
                "same_crs_projected",
                CrsModel::from_epsg(32610).unwrap(),
                Affine2D::from_gdal([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0]),
                CrsModel::from_epsg(32610).unwrap(),
                Affine2D::from_gdal([500_005.0, 10.0, 0.0, 4_199_995.0, 0.0, -10.0]),
            ),
            (
                "cross_crs_projected",
                CrsModel::from_epsg(32610).unwrap(),
                Affine2D::from_gdal([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0]),
                CrsModel::WEB_MERCATOR,
                Affine2D::from_gdal([-13_692_000.0, 12.0, 0.0, 4_572_000.0, 0.0, -12.0]),
            ),
        ];

        for (name, src_crs, src_affine, dst_crs, dst_affine) in cases {
            let epsg = src_crs.epsg().unwrap() as u16;
            let base = IfdMetaBuilder::new(256, 256)
                .tile_size(256, 256)
                .pixel_to_crs(src_affine)
                .build();
            let cog = CogIndexBuilder::from_ifd(base).epsg(epsg).build();
            let grid = GeoGrid::new(&cog.into(), 0).unwrap();
            let meta = ReprojPlanMeta::new(
                dst_crs.clone(),
                dst_affine,
                vec![src_crs.clone()],
                vec![grid],
                vec![0],
            );

            let full_w = 96usize;
            let h = 6usize;
            let mut full_u = vec![0.0f32; full_w * h];
            let mut full_v = vec![0.0f32; full_w * h];
            meta.fill_patch(
                0,
                Rect::new(0, 10, full_w as u32, 10 + h as u32),
                [0, 0],
                &mut full_u,
                &mut full_v,
            );

            // Also verify direct `Warp::row` vs `Warp::row_from` bit-identity.
            let warp = Warp::new(
                &src_crs,
                &pure_affine(src_affine),
                &dst_crs,
                &pure_affine(dst_affine),
            )
            .expect("valid warp");
            let mut raw_full_cols = vec![0.0f64; full_w];
            let mut raw_full_rows = vec![0.0f64; full_w];
            let _ = warp.row(10, &mut raw_full_cols, &mut raw_full_rows);

            for (x0, pw) in [(17u32, 29u32), (37, 41), (64, 32)] {
                let mut sub_u = vec![0.0f32; (pw as usize) * h];
                let mut sub_v = vec![0.0f32; (pw as usize) * h];
                meta.fill_patch(
                    0,
                    Rect::new(x0, 10, x0 + pw, 10 + h as u32),
                    [0, 0],
                    &mut sub_u,
                    &mut sub_v,
                );
                for j in 0..h {
                    for i in 0..pw as usize {
                        let fk = j * full_w + x0 as usize + i;
                        let pk = j * pw as usize + i;
                        assert_eq!(
                            sub_u[pk].to_bits(),
                            full_u[fk].to_bits(),
                            "{name}: u mismatch at x0={x0}, ({i}, {j})"
                        );
                        assert_eq!(
                            sub_v[pk].to_bits(),
                            full_v[fk].to_bits(),
                            "{name}: v mismatch at x0={x0}, ({i}, {j})"
                        );
                    }
                }

                let mut raw_sub_cols = vec![0.0f64; pw as usize];
                let mut raw_sub_rows = vec![0.0f64; pw as usize];
                let _ = warp.row_from(10, x0 as usize, &mut raw_sub_cols, &mut raw_sub_rows);
                for i in 0..pw as usize {
                    assert_eq!(
                        raw_sub_cols[i].to_bits(),
                        raw_full_cols[x0 as usize + i].to_bits(),
                        "{name}: Warp::row_from col mismatch at x0={x0}, i={i}"
                    );
                    assert_eq!(
                        raw_sub_rows[i].to_bits(),
                        raw_full_rows[x0 as usize + i].to_bits(),
                        "{name}: Warp::row_from row mismatch at x0={x0}, i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn overview_right_edge_matches_canonical_unproject() {
        // Non-periodic projected raster: base width 517, overview width 259.
        // Inverting the rounded overview affine maps x = 517.0 to 258.99999999999994
        // (falsely inside), whereas canonical `GeoGrid::unproject_in_crs` maps it to
        // exact 259.0 (outside `[0, 259)`).
        let base = IfdMetaBuilder::new(517, 517)
            .tile_size(256, 256)
            .pixel_to_crs(Affine2D::from_gdal([0.0, 1.0, 0.0, 517.0, 0.0, -1.0]))
            .build();
        let over = IfdMetaBuilder::new(259, 259)
            .tile_size(256, 256)
            .pixel_to_crs(Affine2D::from_gdal([
                0.0,
                517.0 / 259.0,
                0.0,
                517.0,
                0.0,
                -517.0 / 259.0,
            ]))
            .build();
        let cog = CogIndexBuilder::from_ifds(vec![base, over])
            .epsg(32610)
            .build();
        let grid = GeoGrid::new(&cog.into(), 1).unwrap();
        assert!(!grid.is_unreduced());

        let crs = CrsModel::from_epsg(32610).unwrap();
        let dst_affine = Affine2D::from_gdal([516.5, 1.0, 0.0, 517.0, 0.0, -1.0]);
        let meta = ReprojPlanMeta::new(crs.clone(), dst_affine, vec![crs], vec![grid], vec![1]);
        let mut u = [0.0f32; 2];
        let mut v = [0.0f32; 2];
        // Pixel i = 0 has center x = 516.5 + 0.5 = 517.0 (exact right edge -> outside).
        let (bounds, _) = meta.fill_patch(0, Rect::new(0, 0, 2, 1), [0, 0], &mut u, &mut v);
        assert!(
            u[0].is_nan() && v[0].is_nan(),
            "expected NaN at exact right edge, got ({}, {})",
            u[0],
            v[0]
        );
        assert!(u[1].is_nan() && v[1].is_nan());
        assert!(bounds.is_empty());
        assert_eq!(meta.patch_bounds(0, Rect::new(0, 0, 2, 1)), bounds);
    }

    #[test]
    fn fill_patch_is_partition_invariant_across_patch_widths() {
        let cases: Vec<(
            &str,
            CrsModel,
            Affine2D,
            CrsModel,
            Affine2D,
            Option<(u32, u32)>,
        )> = vec![
            (
                "geographic_same_crs",
                CrsModel::WGS84,
                Affine2D::from_gdal([-180.0, 0.1, 0.0, 10.0, 0.0, -0.1]),
                CrsModel::WGS84,
                Affine2D::from_gdal([-180.0, 0.1, 0.0, 10.0, 0.0, -0.1]),
                None,
            ),
            (
                "projected_same_crs",
                CrsModel::from_epsg(32610).unwrap(),
                Affine2D::from_gdal([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0]),
                CrsModel::from_epsg(32610).unwrap(),
                Affine2D::from_gdal([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0]),
                None,
            ),
            (
                "projected_cross_crs",
                CrsModel::from_epsg(32610).unwrap(),
                Affine2D::from_gdal([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0]),
                CrsModel::WEB_MERCATOR,
                Affine2D::from_gdal([-13_692_000.0, 12.0, 0.0, 4_572_000.0, 0.0, -12.0]),
                None,
            ),
            (
                "periodic_overview",
                CrsModel::WGS84,
                Affine2D::from_gdal([170., 0.05, 0., 10., 0., -0.05]),
                CrsModel::WGS84,
                Affine2D::from_gdal([-191., 0.5, 0., 10., 0., -0.05]),
                Some((517, 259)),
            ),
            (
                "tiny_base_determinant",
                CrsModel::WGS84,
                Affine2D::from_gdal([0., 8e-16, 0., 0., 0., -8e-16]),
                CrsModel::WGS84,
                Affine2D::from_gdal([0., 8e-16, 0., 0., 0., -8e-16]),
                Some((517, 259)),
            ),
            (
                "projected_overview",
                CrsModel::from_epsg(32610).unwrap(),
                Affine2D::from_gdal([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0]),
                CrsModel::from_epsg(32610).unwrap(),
                Affine2D::from_gdal([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0]),
                Some((517, 259)),
            ),
        ];

        for (name, src_crs, src_affine, dst_crs, dst_affine, over) in cases {
            let epsg = src_crs.epsg().unwrap() as u16;
            let (cog, ifd_idx) = if let Some((bw, ow)) = over {
                let base = IfdMetaBuilder::new(bw, bw)
                    .tile_size(256, 256)
                    .pixel_to_crs(src_affine)
                    .build();
                let s = f64::from(bw) / f64::from(ow);
                let ov_affine = Affine2D {
                    a: src_affine.a * s,
                    b: src_affine.b * s,
                    d: src_affine.d * s,
                    e: src_affine.e * s,
                    ..src_affine
                };
                let ov = IfdMetaBuilder::new(ow, ow)
                    .tile_size(256, 256)
                    .pixel_to_crs(ov_affine)
                    .build();
                (
                    CogIndexBuilder::from_ifds(vec![base, ov])
                        .epsg(epsg)
                        .build(),
                    1,
                )
            } else {
                let base = IfdMetaBuilder::new(256, 256)
                    .tile_size(256, 256)
                    .pixel_to_crs(src_affine)
                    .build();
                (CogIndexBuilder::from_ifd(base).epsg(epsg).build(), 0)
            };
            let grid = GeoGrid::new(&cog.into(), ifd_idx).unwrap();
            let meta = ReprojPlanMeta::new(
                dst_crs,
                dst_affine,
                vec![src_crs],
                vec![grid],
                vec![ifd_idx as u16],
            );

            let h = 4u32;
            let mut u64_full = vec![0.0f32; (64 * h) as usize];
            let mut v64_full = vec![0.0f32; (64 * h) as usize];
            meta.fill_patch(
                0,
                Rect::new(0, 0, 64, h),
                [0, 0],
                &mut u64_full,
                &mut v64_full,
            );

            if over.is_some() {
                let grid = &meta.src_grids[0];
                for i in 0..64 {
                    let (x, y) = dst_affine.forward(i as f64 + 0.5, 0.5);
                    let (u, v) = grid.unproject_in_crs(&meta.src_crs_models[0], x, y);
                    if (0.0..f64::from(grid.width)).contains(&u) {
                        assert_eq!(u64_full[i], local_coord(u, 0), "{name} at {i}");
                        assert_eq!(v64_full[i], local_coord(v, 0), "{name} at {i}");
                    } else {
                        assert!(u64_full[i].is_nan() && v64_full[i].is_nan());
                    }
                }
            }
            for pw in [16u32, 32u32] {
                let mut x0 = 0u32;
                while x0 < 64 {
                    let mut up = vec![0.0f32; (pw * h) as usize];
                    let mut vp = vec![0.0f32; (pw * h) as usize];
                    let rect = Rect::new(x0, 0, x0 + pw, h);
                    let (bounds, _) = meta.fill_patch(0, rect, [0, 0], &mut up, &mut vp);
                    assert_eq!(meta.patch_bounds(0, rect), bounds, "{name} at {x0}");
                    for j in 0..h as usize {
                        for i in 0..pw as usize {
                            let fk = j * 64 + x0 as usize + i;
                            let pk = j * pw as usize + i;
                            assert_eq!(
                                up[pk].to_bits(),
                                u64_full[fk].to_bits(),
                                "{name}: u mismatch at ({}, {j}) for patch width {pw}",
                                x0 as usize + i
                            );
                            assert_eq!(
                                vp[pk].to_bits(),
                                v64_full[fk].to_bits(),
                                "{name}: v mismatch at ({}, {j}) for patch width {pw}",
                                x0 as usize + i
                            );
                        }
                    }
                    x0 += pw;
                }
            }
        }
    }
}
