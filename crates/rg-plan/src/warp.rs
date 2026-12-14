use super::*;
use pure_proj::{DatumBridge, GridFallback, Projection, Warp};
use rg_georef::pure_affine;
use std::sync::Arc;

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

/// Structural bitwise equality across all `CrsModel` projections and datum bridges.
/// Rejects NaN parameters (via `PartialEq`) and distinguishes `-0.0` from `+0.0`
/// across all fields, including private projection parameters and `#[non_exhaustive]` variants.
fn bit_identical_crs(a: &CrsModel, b: &CrsModel) -> bool {
    if a != b {
        return false;
    }
    match (a.datum_bridge(), b.datum_bridge()) {
        (
            DatumBridge::Grid {
                grid: g1,
                outside: o1,
            },
            DatumBridge::Grid {
                grid: g2,
                outside: o2,
            },
        ) => {
            if !Arc::ptr_eq(g1, g2) {
                return false;
            }
            let outside_eq = match (o1, o2) {
                (GridFallback::Fail, GridFallback::Fail)
                | (GridFallback::Identity, GridFallback::Identity) => true,
                (GridFallback::Helmert(h1), GridFallback::Helmert(h2)) => {
                    format!("{h1:?}") == format!("{h2:?}")
                }
                _ => false,
            };
            outside_eq && format!("{:?}", a.projection()) == format!("{:?}", b.projection())
        }
        _ => format!("{a:?}") == format!("{b:?}"),
    }
}

#[inline]
fn record_row(
    cols: &[f64],
    rows: &[f64],
    gw: f64,
    gh: f64,
    origin: [u32; 2],
    u_row: &mut [f32],
    v_row: &mut [f32],
    bounds: &mut Rect,
) {
    for i in 0..cols.len() {
        let (x, y) = (cols[i], rows[i]);
        if (0.0..gw).contains(&x) && (0.0..gh).contains(&y) {
            let (col, row) = (x as u32, y as u32);
            bounds.x0 = bounds.x0.min(col);
            bounds.y0 = bounds.y0.min(row);
            bounds.x1 = bounds.x1.max(col + 1);
            bounds.y1 = bounds.y1.max(row + 1);
            u_row[i] = local_coord(x, origin[0]);
            v_row[i] = local_coord(y, origin[1]);
        } else {
            u_row[i] = f32::NAN;
            v_row[i] = f32::NAN;
        }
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
        let mut bounds = Rect::new(grid.width, grid.height, 0, 0);
        if w == 0 || h == 0 {
            return (bounds, 0);
        }

        // Always evaluate destination pixel centers against the unshifted global
        // `dst_pixel_to_crs` so arbitrary patch partitions (16 / 32 / 64 px) produce
        // bit-identical coordinates.
        let dst_affine = pure_affine(self.dst_pixel_to_crs);
        let src_affine = pure_affine(grid.pixel_to_crs);

        const STACK_W: usize = 256;
        let mut cols_stack = [0.0f64; STACK_W];
        let mut rows_stack = [0.0f64; STACK_W];
        let mut cols_heap;
        let mut rows_heap;
        let (cols, rows): (&mut [f64], &mut [f64]) = if w <= STACK_W {
            (&mut cols_stack[..w], &mut rows_stack[..w])
        } else {
            cols_heap = vec![0.0f64; w];
            rows_heap = vec![0.0f64; w];
            (&mut cols_heap, &mut rows_heap)
        };

        let gw = f64::from(grid.width);
        let gh = f64::from(grid.height);
        let periodic = src.is_geographic() || src.is_web_mercator();
        // Use `pure_proj::Warp` for full-resolution non-periodic grids. Reduced overviews
        // must go through `GeoGrid::unproject_in_crs` so base-IFD inversion + `rescale`
        // preserves exact half-open right/bottom edge ownership.
        let use_warp_formula = !periodic && grid.is_unreduced();

        if use_warp_formula && rect.x0 == 0 {
            if let Some(warp) = Warp::new(src, &src_affine, &self.dst_crs, &dst_affine) {
                for j in 0..h {
                    let _ = warp.row(rect.y0 + j as u32, cols, rows);
                    let row_off = j * w;
                    record_row(
                        cols,
                        rows,
                        gw,
                        gh,
                        origin,
                        &mut u[row_off..row_off + w],
                        &mut v[row_off..row_off + w],
                        &mut bounds,
                    );
                }
                return (bounds, (w * h) as u64);
            }
        }

        if use_warp_formula {
            if let Some(src_inv) = src_affine.invert() {
                let same_crs_composed = (self.dst_crs == *src
                    && !matches!(src.projection(), Projection::RotatedPole(_)))
                .then(|| {
                    let (i, o) = (&src_inv, &dst_affine);
                    pure_proj::Affine2D {
                        a: i.a * o.a + i.b * o.d,
                        b: i.a * o.b + i.b * o.e,
                        c: i.a * o.c + i.b * o.f + i.c,
                        d: i.d * o.a + i.e * o.d,
                        e: i.d * o.b + i.e * o.e,
                        f: i.d * o.c + i.e * o.f + i.f,
                    }
                });

                if let Some(m) = same_crs_composed {
                    for j in 0..h {
                        let y_c = f64::from(rect.y0 + j as u32) + 0.5;
                        let (bx, by) = (m.b * y_c + m.c, m.e * y_c + m.f);
                        for i in 0..w {
                            let x_c = f64::from(rect.x0 + i as u32) + 0.5;
                            let (ux, vy) = (m.a * x_c + bx, m.d * x_c + by);
                            if ux.is_finite() && vy.is_finite() {
                                cols[i] = ux;
                                rows[i] = vy;
                            } else {
                                cols[i] = f64::NAN;
                                rows[i] = f64::NAN;
                            }
                        }
                        let row_off = j * w;
                        record_row(
                            cols,
                            rows,
                            gw,
                            gh,
                            origin,
                            &mut u[row_off..row_off + w],
                            &mut v[row_off..row_off + w],
                            &mut bounds,
                        );
                    }
                } else {
                    let tr = self.dst_crs.transformer_to(src);
                    let o = &dst_affine;
                    for j in 0..h {
                        let y_c = f64::from(rect.y0 + j as u32) + 0.5;
                        let (bx, by) = (o.b * y_c + o.c, o.e * y_c + o.f);
                        for i in 0..w {
                            let x_c = f64::from(rect.x0 + i as u32) + 0.5;
                            cols[i] = o.a * x_c + bx;
                            rows[i] = o.d * x_c + by;
                        }
                        let _ = tr.points_soa(cols, rows);
                        for (cx, ry) in cols.iter_mut().zip(rows.iter_mut()) {
                            let (ux, vy) = src_inv.forward(*cx, *ry);
                            if ux.is_finite() && vy.is_finite() {
                                *cx = ux;
                                *ry = vy;
                            } else {
                                *cx = f64::NAN;
                                *ry = f64::NAN;
                            }
                        }
                        let row_off = j * w;
                        record_row(
                            cols,
                            rows,
                            gw,
                            gh,
                            origin,
                            &mut u[row_off..row_off + w],
                            &mut v[row_off..row_off + w],
                            &mut bounds,
                        );
                    }
                }
                return (bounds, (w * h) as u64);
            }
        }

        // Canonical path for reduced overviews, periodic CRSs (geographic / Web Mercator),
        // or degenerate affines: global pixel centers -> SoA CRS transform -> `GeoGrid::unproject_in_crs`.
        let tr = self.dst_crs.transformer_to(src);
        let o = &dst_affine;
        for j in 0..h {
            let y_c = f64::from(rect.y0 + j as u32) + 0.5;
            let (bx, by) = (o.b * y_c + o.c, o.e * y_c + o.f);
            for i in 0..w {
                let x_c = f64::from(rect.x0 + i as u32) + 0.5;
                cols[i] = o.a * x_c + bx;
                rows[i] = o.d * x_c + by;
            }
            let _ = tr.points_soa(cols, rows);
            for (cx, ry) in cols.iter_mut().zip(rows.iter_mut()) {
                if cx.is_finite() && ry.is_finite() {
                    let (ux, vy) = grid.unproject_in_crs(src, *cx, *ry);
                    *cx = ux;
                    *ry = vy;
                } else {
                    *cx = f64::NAN;
                    *ry = f64::NAN;
                }
            }
            let row_off = j * w;
            record_row(
                cols,
                rows,
                gw,
                gh,
                origin,
                &mut u[row_off..row_off + w],
                &mut v[row_off..row_off + w],
                &mut bounds,
            );
        }
        (bounds, (w * h) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use pure_proj::Ellipsoid;

    #[test]
    fn bit_identical_crs_distinguishes_signed_zero_and_nan() {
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
        assert!(bit_identical_crs(&a, &a));
        assert_eq!(a, b);
        assert!(!bit_identical_crs(&a, &b));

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
        assert!(!bit_identical_crs(&c, &c));

        let r_pos = CrsModel::new(Projection::RotatedPole(
            pure_proj::projections::RotatedPole::new(0.0, 0.0, 0.0),
        ));
        let r_neg = CrsModel::new(Projection::RotatedPole(
            pure_proj::projections::RotatedPole::new(-0.0, 0.0, 0.0),
        ));
        assert!(bit_identical_crs(&r_pos, &r_pos));
        assert!(!bit_identical_crs(&r_pos, &r_neg));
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
        let grid = GeoGrid::new(&cog, 1).unwrap();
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
            let grid = GeoGrid::new(&cog, ifd_idx).unwrap();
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

            for pw in [16u32, 32u32] {
                let mut x0 = 0u32;
                while x0 < 64 {
                    let mut up = vec![0.0f32; (pw * h) as usize];
                    let mut vp = vec![0.0f32; (pw * h) as usize];
                    meta.fill_patch(0, Rect::new(x0, 0, x0 + pw, h), [0, 0], &mut up, &mut vp);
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
