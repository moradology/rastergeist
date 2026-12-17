//! Zero-alloc steady-state streaming strip zonal statistics over `exactcover`.
//!
//! Designed for `rg-exec`'s 16-row strip pipeline where tiles may arrive in
//! arbitrary network order: [`StripZonalPort`] interval-prunes strips disjoint
//! from the projected mask's bounding window, evaluates sub-pixel coverage and
//! exact covered ground areas into a reusable [`CoverageScratch`] via
//! [`ProjectedMask::coverage_and_area_into`], and folds valid/masked cells
//! directly into [`StreamingZonalAcc`] (plus an optional [`DdSketch`] for
//! bounded-memory quantiles).

use crate::DdSketch;
pub use exactcover::{
    Affine2D, BandStats, CellAreas, CellWeight, CoverageScratch, Error as ZonalError, GeomKind,
    GeomMeasure, Grid, GridKind, PIXEL_SET_EPS, PolygonMask, ProjectedMask, Result as ZonalResult,
    StatCount, StatScalar, StreamingZonalAcc, Weighting, Window, ZoneGeometry,
};

/// Coverage at or below this contributes nothing, matching `exactcover`'s documented cutoff
/// (crate-private since exactcover 0.3).
const COV_EPS: f64 = 1e-12;

/// Result of a completed [`StripZonalPort`] accumulation.
#[derive(Debug, Clone, PartialEq)]
pub struct ZonalSummary {
    /// Full `exactcover` statistics record (`min`, `max`, `mean`, `std`, `sum`,
    /// `count`, `valid_pixels`, `masked_pixels`, `valid_percent`, `measure`).
    pub stats: BandStats,
    /// Minimum valid sample value.
    pub min: Option<f64>,
    /// Maximum valid sample value.
    pub max: Option<f64>,
    /// Weighted mean of valid samples.
    pub mean: Option<f64>,
    /// Weighted population standard deviation of valid samples.
    pub std: Option<f64>,
    /// Coverage-weighted sum of valid samples.
    pub sum: f64,
    /// Summed sub-pixel coverage count of valid samples.
    pub count: f64,
    /// Covered ground area (m²) for polygon zones, when known.
    pub area_m2: Option<f64>,
    /// Number of valid pixels in the pixel set.
    pub valid_pixels: f64,
    /// Masked pixel count or equivalent coverage.
    pub masked_pixels: f64,
    /// Valid percentage on `0.0..=100.0`.
    pub valid_percent: f64,
    /// Number of strips that intersected the mask window and were evaluated.
    pub strips_evaluated: u64,
    /// Number of strips pruned as empty or disjoint from the mask window.
    pub strips_skipped: u64,
    /// Optional bounded-memory quantile sketch over valid pixel-set samples.
    sketch: Option<DdSketch>,
}

impl ZonalSummary {
    /// Estimate quantile `q` in `[0.0, 1.0]` from the attached [`DdSketch`],
    /// or `None` if no sketch was configured or no valid samples were seen.
    #[inline]
    pub fn quantile(&self, q: f64) -> Option<f64> {
        self.sketch
            .as_ref()
            .and_then(|s| s.quantile(q))
            .map(f64::from)
    }

    /// Estimate percentile `p` in `[0.0, 100.0]` from the attached [`DdSketch`],
    /// or `None` if no sketch was configured or no valid samples were seen.
    #[inline]
    pub fn percentile(&self, p: f64) -> Option<f64> {
        if !(0.0..=100.0).contains(&p) {
            return None;
        }
        self.quantile(p * 0.01)
    }

    /// Borrow the underlying [`DdSketch`], if enabled.
    #[inline]
    pub fn sketch(&self) -> Option<&DdSketch> {
        self.sketch.as_ref()
    }
}

/// Streaming strip-by-strip zonal statistics port backed by `exactcover`.
///
/// Pre-allocates a [`CoverageScratch`] for `max_strip_width × max_strip_height`
/// strips so steady-state [`Self::push_strip`] calls perform zero heap
/// allocations and never retain decoded tiles.
///
/// # Area weighting & floating-point order
///
/// - On planar grids, [`Weighting::Area`] is exact (`frac * |det(affine)|`).
/// - On [`GridKind::Geographic`] grids, [`Weighting::Area`] uses
///   [`ProjectedMask::coverage_and_area_into`] + [`exactcover::CoverageView::area_at`]
///   for exact clipped WGS84 authalic ground areas on both interior and
///   fractional boundary cells, matching whole-raster `zonal_stats_band`.
/// - Out-of-order strips match the whole-raster reference to full `f64`
///   precision (`min`, `max`, `valid_pixels`, and `masked_pixels` are strictly
///   order-independent; weighted sums/moments agree within standard `f64`
///   rounding for arbitrary floats and are bit-identical for exact integer /
///   dyadic inputs).
#[derive(Debug, Clone)]
pub struct StripZonalPort {
    mask: ProjectedMask,
    mask_window: Option<Window>,
    cell_areas: Option<CellAreas>,
    weighting: Weighting,
    scratch: CoverageScratch,
    acc: StreamingZonalAcc,
    sketch: Option<DdSketch>,
    residual_sketch: Option<DdSketch>,
    nodata: Option<f32>,
    strips_evaluated: u64,
    strips_skipped: u64,
}

impl StripZonalPort {
    /// Create a streaming zonal port for `mask`, pre-sizing the reusable
    /// coverage scratch buffer for strips up to `max_strip_width × max_strip_height`.
    ///
    /// Uses [`Weighting::Area`] by default with automatic cell areas:
    /// WGS84 authalic areas for [`GridKind::Geographic`] grids and constant
    /// affine cell area (`unit_m = 1.0`) for [`GridKind::Planar`] grids.
    pub fn new(mask: ProjectedMask, max_strip_width: usize, max_strip_height: usize) -> Self {
        let mask_window = mask.window();
        let kind = mask.kind().unwrap_or(GeomKind::Polygon);
        Self {
            mask,
            mask_window,
            cell_areas: None,
            weighting: Weighting::Area,
            scratch: CoverageScratch::for_window(max_strip_width, max_strip_height),
            acc: StreamingZonalAcc::new(kind),
            sketch: None,
            residual_sketch: None,
            nodata: None,
            strips_evaluated: 0,
            strips_skipped: 0,
        }
    }

    /// Select coverage weighting vs. ground-area weighting for `mean` and `std`.
    #[inline]
    #[must_use]
    pub fn with_weighting(mut self, weighting: Weighting) -> Self {
        self.weighting = weighting;
        self
    }

    /// Override per-cell ground areas (e.g. from [`CellAreas::from_mapping`] for
    /// projected grids with non-constant ellipsoidal scale).
    ///
    /// Fails with [`ZonalError::WindowMismatch`] if `areas` is non-constant and
    /// its window does not cover [`Self::mask_window`].
    pub fn with_cell_areas(mut self, areas: CellAreas) -> ZonalResult<Self> {
        if !areas.is_constant()
            && let Some(mw) = self.mask_window
        {
            match areas.window() {
                Some(aw) if window_contains(aw, mw) => {}
                Some(aw) => {
                    return Err(ZonalError::WindowMismatch {
                        what: "cell areas",
                        expected: mw,
                        actual: aw,
                    });
                }
                None => {}
            }
        }
        self.cell_areas = Some(areas);
        Ok(self)
    }

    /// Configure a finite nodata sentinel to exclude alongside `NaN` / `±inf`.
    ///
    /// Normalized once to `f32` (`nodata as f32`) so sentinels like `0.1_f64`
    /// match `0.1_f32` strip samples without binary-widening mismatch.
    #[inline]
    #[must_use]
    pub fn with_nodata(mut self, nodata: f64) -> Self {
        let nd_f32 = nodata as f32;
        self.nodata = (nodata.is_finite() && nd_f32.is_finite()).then_some(nd_f32);
        self
    }

    /// Enable bounded-memory quantile estimation via [`DdSketch`].
    #[inline]
    #[must_use]
    pub fn with_ddsketch(mut self) -> Self {
        self.sketch = Some(DdSketch::new());
        self.residual_sketch = Some(DdSketch::new());
        self
    }

    /// Borrow the underlying projected mask.
    #[inline]
    pub fn mask(&self) -> &ProjectedMask {
        &self.mask
    }

    /// Cached bounding pixel window of the projected mask, or `None` if disjoint
    /// from the raster grid.
    #[inline]
    pub fn mask_window(&self) -> Option<Window> {
        self.mask_window
    }

    /// Allocated cell capacity of the reusable [`CoverageScratch`].
    #[inline]
    pub fn scratch_capacity(&self) -> usize {
        self.scratch.capacity()
    }

    /// Number of strips evaluated so far.
    #[inline]
    pub fn strips_evaluated(&self) -> u64 {
        self.strips_evaluated
    }

    /// Number of strips pruned as empty or disjoint so far.
    #[inline]
    pub fn strips_skipped(&self) -> u64 {
        self.strips_skipped
    }

    /// Reset accumulated statistics while retaining the pre-allocated scratch
    /// buffers and projected mask for reuse across bands or timesteps.
    pub fn reset(&mut self) {
        self.acc.reset();
        if self.sketch.is_some() {
            self.sketch = Some(DdSketch::new());
            self.residual_sketch = Some(DdSketch::new());
        }
        self.strips_evaluated = 0;
        self.strips_skipped = 0;
    }

    /// Push one decoded/evaluated `f32` strip covering `window` in arbitrary
    /// order.
    ///
    /// Returns `Ok(false)` immediately without computing coverage when `window`
    /// is empty or disjoint from `self.mask_window()`. Otherwise computes
    /// sub-pixel coverage into the reusable scratch buffer and folds cells into
    /// [`StreamingZonalAcc`], returning `Ok(true)`.
    ///
    /// When `valid_mask` is `Some(mask)`, any pixel with `mask[i] == 0` is
    /// treated as masked/nodata. Non-finite values (`NaN`, `±inf`) and values
    /// matching [`Self::with_nodata`] are also treated as masked.
    pub fn push_strip(
        &mut self,
        window: Window,
        values: &[f32],
        valid_mask: Option<&[u8]>,
    ) -> ZonalResult<bool> {
        let expected = window.cells().ok_or_else(|| {
            ZonalError::InvalidInput("strip window cell count overflows usize".into())
        })?;
        if values.len() != expected {
            return Err(ZonalError::LengthMismatch {
                what: "strip values",
                expected,
                actual: values.len(),
            });
        }
        if let Some(mask) = valid_mask
            && mask.len() != expected
        {
            return Err(ZonalError::LengthMismatch {
                what: "strip valid_mask",
                expected,
                actual: mask.len(),
            });
        }

        if window.is_empty() || !self.intersects_mask(window) {
            self.strips_skipped += 1;
            return Ok(false);
        }

        let use_exact_areas =
            self.cell_areas.is_none() && self.mask.kind() == Some(GeomKind::Polygon);
        let cov = if use_exact_areas {
            self.mask
                .coverage_and_area_into(window, &mut self.scratch)?
        } else {
            self.mask.coverage_into(window, &mut self.scratch)?
        };
        let cov_slice = cov.as_slice();
        debug_assert_eq!(cov_slice.len(), values.len());

        let width = window.width;
        let col0 = window.col0;
        let row0 = window.row0;
        let nodata = self.nodata;
        let weighting = self.weighting;
        let cell_areas = self.cell_areas.as_ref();

        for (idx, (&frac, &raw)) in cov_slice.iter().zip(values.iter()).enumerate() {
            if frac <= COV_EPS {
                continue;
            }
            let in_pixel_set = frac > PIXEL_SET_EPS;
            let mask_ok = valid_mask.is_none_or(|m| m[idx] != 0);
            let nodata_ok = nodata.is_none_or(|nd| raw != nd);

            if mask_ok && raw.is_finite() && nodata_ok {
                let v = f64::from(raw);
                let local_r = idx / width;
                let local_c = idx - local_r * width;
                let area_m2 = if use_exact_areas {
                    cov.area_at(local_c, local_r).unwrap_or(0.0)
                } else {
                    frac * cell_area_at(cell_areas, col0 + local_c, row0 + local_r)
                };
                let stat_weight = match weighting {
                    Weighting::Coverage => frac,
                    Weighting::Area => area_m2,
                };
                let cw = CellWeight::new(frac, stat_weight).with_area_m2(area_m2);
                self.acc.push(v, cw, in_pixel_set)?;
                if let Some(sketch) = &mut self.sketch {
                    if in_pixel_set {
                        sketch.add(raw);
                        self.residual_sketch = None;
                    } else if let Some(res) = &mut self.residual_sketch {
                        res.add(raw);
                    }
                }
            } else {
                self.acc.push_masked(1, usize::from(in_pixel_set));
            }
        }

        self.strips_evaluated += 1;
        Ok(true)
    }

    /// Finalize and return the raw [`BandStats`] from [`StreamingZonalAcc`].
    pub fn finish_band_stats(&self) -> BandStats {
        let total_area_px = (self.mask.kind() == Some(GeomKind::Polygon))
            .then(|| self.mask.area_px())
            .filter(|a| a.is_finite());
        self.acc.finish(total_area_px)
    }

    /// Finalize and return a structured [`ZonalSummary`] with scalar accessors
    /// and optional [`DdSketch`] quantiles.
    pub fn finish(&self) -> ZonalSummary {
        let stats = self.finish_band_stats();
        let sketch = if stats.residual_pixel_set {
            self.residual_sketch.clone()
        } else {
            self.sketch.clone()
        };
        self.summary(stats, sketch)
    }

    /// Finalize a pixel-set report. Passing no polygon area makes exactcover
    /// count masked samples and compute validity over touched pixels, while
    /// preserving fractional coverage for sum, count and area.
    pub fn into_pixel_summary(mut self) -> ZonalSummary {
        let stats = self.acc.finish(None);
        let sketch = if stats.residual_pixel_set {
            self.residual_sketch.take()
        } else {
            self.sketch.take()
        };
        self.summary(stats, sketch)
    }

    fn summary(&self, stats: BandStats, sketch: Option<DdSketch>) -> ZonalSummary {
        let area_m2 = match stats.measure {
            GeomMeasure::Polygon { area_m2 } => area_m2,
            _ => None,
        };
        ZonalSummary {
            min: stats.min.map(StatScalar::as_f64),
            max: stats.max.map(StatScalar::as_f64),
            mean: stats.mean,
            std: stats.std,
            sum: stats.sum,
            count: stats.count.as_f64(),
            area_m2,
            valid_pixels: stats.valid_pixels.as_f64(),
            masked_pixels: stats.masked_pixels.as_f64(),
            valid_percent: stats.valid_percent,
            strips_evaluated: self.strips_evaluated,
            strips_skipped: self.strips_skipped,
            stats,
            sketch,
        }
    }

    #[inline]
    fn intersects_mask(&self, strip: Window) -> bool {
        let Some(mw) = self.mask_window else {
            return false;
        };
        windows_intersect(strip, mw)
    }
}

#[inline]
fn cell_area_at(cell_areas: Option<&CellAreas>, col: usize, row: usize) -> f64 {
    let Some(areas) = cell_areas else {
        return 1.0;
    };
    if areas.is_constant() {
        return areas.at(0, 0);
    }
    match areas.window() {
        Some(aw)
            if col >= aw.col0 && col < aw.col_end() && row >= aw.row0 && row < aw.row_end() =>
        {
            areas.at(col - aw.col0, row - aw.row0)
        }
        _ => 0.0,
    }
}

/// Returns `true` when two pixel windows share at least one pixel.
#[inline]
pub const fn windows_intersect(a: Window, b: Window) -> bool {
    !a.is_empty()
        && !b.is_empty()
        && a.col0 < b.col_end()
        && b.col0 < a.col_end()
        && a.row0 < b.row_end()
        && b.row0 < a.row_end()
}

/// Returns `true` when window `outer` completely covers `inner`.
#[inline]
const fn window_contains(outer: Window, inner: Window) -> bool {
    outer.col0 <= inner.col0
        && outer.col_end() >= inner.col_end()
        && outer.row0 <= inner.row0
        && outer.row_end() >= inner.row_end()
}

#[cfg(test)]
mod tests {
    use super::*;
    use exactcover::{StatsOptions, zonal_stats_band};

    fn make_planar_grid(width: u32, height: u32) -> Grid {
        Grid::from_bbox(
            [0.0, 0.0, f64::from(width), f64::from(height)],
            width,
            height,
            GridKind::Planar,
        )
        .expect("valid planar grid")
    }

    fn strip_windows(width: usize, height: usize, strip_h: usize) -> Vec<Window> {
        let mut out = Vec::new();
        let mut r = 0;
        while r < height {
            let h = strip_h.min(height - r);
            out.push(Window::new(0, r, width, h));
            r += h;
        }
        out
    }

    fn extract_strip(band: &[f32], grid_w: usize, win: Window) -> Vec<f32> {
        let mut out = Vec::with_capacity(win.width * win.height);
        for r in win.row0..win.row_end() {
            let start = r * grid_w + win.col0;
            out.extend_from_slice(&band[start..start + win.width]);
        }
        out
    }

    #[test]
    fn out_of_order_16_row_strips_match_whole_raster_reference() {
        let (w, h) = (64usize, 64usize);
        let grid = make_planar_grid(w as u32, h as u32);
        // Diagonal diamond polygon spanning rows 8..56, cols 10..54 with fractional
        // boundary cells so sub-pixel coverage is exercised thoroughly.
        let poly = ZoneGeometry::Polygon(vec![vec![
            [32.0, 8.25],
            [53.75, 32.0],
            [32.0, 55.75],
            [10.25, 32.0],
            [32.0, 8.25],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).expect("valid polygon");

        // Exact dyadic values (0.25 increments) to test strict bit-identical
        // accumulation across strip orderings as well as whole-raster parity.
        let band: Vec<f32> = (0..w * h)
            .map(|i| {
                let r = i / w;
                let c = i % w;
                ((r as f32) * 0.5) + ((c as f32) * 0.25)
            })
            .collect();

        let ref_stats = zonal_stats_band(
            &grid,
            &mask,
            &band,
            &StatsOptions::default().with_weighting(Weighting::Area),
        )
        .expect("reference zonal_stats_band");

        let projected = mask.project(&grid);
        let strips = strip_windows(w, h, 16);
        assert_eq!(strips.len(), 4);

        let orders: [(&str, [usize; 4]); 3] = [
            ("in-order", [0, 1, 2, 3]),
            ("reversed", [3, 2, 1, 0]),
            ("shuffled", [2, 0, 3, 1]),
        ];

        let mut baseline: Option<ZonalSummary> = None;
        for (label, order) in orders {
            let mut port = StripZonalPort::new(projected.clone(), w, 16);
            let initial_cap = port.scratch_capacity();
            assert!(initial_cap >= w * 16);

            for &idx in &order {
                let win = strips[idx];
                let slice = extract_strip(&band, w, win);
                let evaluated = port.push_strip(win, &slice, None).expect("push_strip");
                assert!(evaluated, "{label}: strip {idx} should intersect polygon");
            }
            // Zero-alloc steady state: scratch capacity never grew.
            assert_eq!(port.scratch_capacity(), initial_cap);
            assert_eq!(port.strips_evaluated(), 4);
            assert_eq!(port.strips_skipped(), 0);

            let summary = port.finish();
            assert_eq!(
                summary.min,
                ref_stats.min.map(StatScalar::as_f64),
                "{label}: min mismatch"
            );
            assert_eq!(
                summary.max,
                ref_stats.max.map(StatScalar::as_f64),
                "{label}: max mismatch"
            );
            assert_eq!(
                summary.valid_pixels,
                ref_stats.valid_pixels.as_f64(),
                "{label}: valid_pixels mismatch"
            );
            assert_eq!(
                summary.masked_pixels,
                ref_stats.masked_pixels.as_f64(),
                "{label}: masked_pixels mismatch"
            );
            assert!(
                (summary.count - ref_stats.count.as_f64()).abs() <= 1e-12,
                "{label}: count {} vs {}",
                summary.count,
                ref_stats.count.as_f64()
            );
            assert!(
                (summary.sum - ref_stats.sum).abs() <= 1e-9,
                "{label}: sum {} vs {}",
                summary.sum,
                ref_stats.sum
            );
            assert!(
                (summary.mean.unwrap() - ref_stats.mean.unwrap()).abs() <= 1e-12,
                "{label}: mean {:?} vs {:?}",
                summary.mean,
                ref_stats.mean
            );
            assert!(
                (summary.std.unwrap() - ref_stats.std.unwrap()).abs() <= 1e-12,
                "{label}: std {:?} vs {:?}",
                summary.std,
                ref_stats.std
            );
            let ref_area = match ref_stats.measure {
                GeomMeasure::Polygon { area_m2 } => area_m2,
                _ => None,
            };
            assert!(
                (summary.area_m2.unwrap() - ref_area.unwrap()).abs() <= 1e-12,
                "{label}: area {:?} vs {:?}",
                summary.area_m2,
                ref_area
            );

            // In-order strips produce bit-identical count & sum to the whole-raster
            // reference; West's single-pass online mean/std agrees to ~1e-13 with
            // `zonal_stats_band`'s two-pass reduction.
            if label == "in-order" {
                assert_eq!(summary.count.to_bits(), ref_stats.count.as_f64().to_bits());
                assert_eq!(summary.sum.to_bits(), ref_stats.sum.to_bits());
                assert!(
                    (summary.mean.unwrap() - ref_stats.mean.unwrap()).abs() <= 1e-13,
                    "in-order mean mismatch: {:?} vs {:?}",
                    summary.mean,
                    ref_stats.mean
                );
                assert!(
                    (summary.std.unwrap() - ref_stats.std.unwrap()).abs() <= 1e-13,
                    "in-order std mismatch: {:?} vs {:?}",
                    summary.std,
                    ref_stats.std
                );
                baseline = Some(summary);
            } else {
                let base = baseline.as_ref().unwrap();
                assert_eq!(summary.min, base.min);
                assert_eq!(summary.max, base.max);
                assert_eq!(summary.valid_pixels, base.valid_pixels);
                assert_eq!(summary.masked_pixels, base.masked_pixels);
            }
        }
    }

    #[test]
    fn out_of_order_strips_bit_identical_on_axis_aligned_integer_polygon() {
        // Axis-aligned polygon covering exact integer pixels with exact integer
        // cell weights and values: all permutations produce strictly bit-identical
        // count, sum, mean, std, min, max, and area.
        let (w, h) = (32usize, 64usize);
        let grid = make_planar_grid(w as u32, h as u32);
        let poly = ZoneGeometry::Polygon(vec![vec![
            [4.0, 16.0],
            [20.0, 16.0],
            [20.0, 48.0],
            [4.0, 48.0],
            [4.0, 16.0],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).unwrap();
        let band: Vec<f32> = (0..w * h).map(|i| ((i % 16) as f32) * 2.0).collect();
        let projected = mask.project(&grid);
        let strips = strip_windows(w, h, 16);

        let run = |order: &[usize]| -> ZonalSummary {
            let mut port = StripZonalPort::new(projected.clone(), w, 16);
            for &idx in order {
                let win = strips[idx];
                let slice = extract_strip(&band, w, win);
                port.push_strip(win, &slice, None).unwrap();
            }
            port.finish()
        };

        let in_order = run(&[0, 1, 2, 3]);
        let reversed = run(&[3, 2, 1, 0]);
        let shuffled = run(&[2, 0, 3, 1]);

        for other in [&reversed, &shuffled] {
            assert_eq!(other.min, in_order.min);
            assert_eq!(other.max, in_order.max);
            assert_eq!(other.count.to_bits(), in_order.count.to_bits());
            assert_eq!(other.sum.to_bits(), in_order.sum.to_bits());
            assert_eq!(
                other.mean.unwrap().to_bits(),
                in_order.mean.unwrap().to_bits()
            );
            assert_eq!(
                other.std.unwrap().to_bits(),
                in_order.std.unwrap().to_bits()
            );
            assert_eq!(
                other.area_m2.unwrap().to_bits(),
                in_order.area_m2.unwrap().to_bits()
            );
        }
    }

    #[test]
    fn disjoint_strips_are_pruned_without_coverage_work() {
        let (w, h) = (32usize, 64usize);
        let grid = make_planar_grid(w as u32, h as u32);
        // Polygon lives strictly in rows 16..32 (y in 32..48 on north-up grid).
        let poly = ZoneGeometry::Polygon(vec![vec![
            [4.0, 32.0],
            [12.0, 32.0],
            [12.0, 48.0],
            [4.0, 48.0],
            [4.0, 32.0],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).unwrap();
        let projected = mask.project(&grid);
        let mut port = StripZonalPort::new(projected, w, 16);

        let strips = strip_windows(w, h, 16);
        let zeros = vec![10.0f32; w * 16];

        assert!(!port.push_strip(strips[0], &zeros, None).unwrap());
        assert!(port.push_strip(strips[1], &zeros, None).unwrap());
        assert!(!port.push_strip(strips[2], &zeros, None).unwrap());
        assert!(!port.push_strip(strips[3], &zeros, None).unwrap());

        assert_eq!(port.strips_evaluated(), 1);
        assert_eq!(port.strips_skipped(), 3);
        let summary = port.finish();
        assert_eq!(summary.count, 8.0 * 16.0);
        assert_eq!(summary.mean, Some(10.0));
    }

    #[test]
    fn nodata_nan_and_valid_mask_are_excluded() {
        let (w, h) = (16usize, 16usize);
        let grid = make_planar_grid(w as u32, h as u32);
        // 4x4 square covering cols 0..4, rows 0..4 (y in 12..16).
        let poly = ZoneGeometry::Polygon(vec![vec![
            [0.0, 12.0],
            [4.0, 12.0],
            [4.0, 16.0],
            [0.0, 16.0],
            [0.0, 12.0],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).unwrap();
        let projected = mask.project(&grid);

        let mut band = vec![10.0f32; w * h];
        let mut valid_mask = vec![1u8; w * h];
        // Inside the 4x4 polygon (rows 0..4, cols 0..4):
        // - (0, 0) = NaN
        // - (0, 1) = -9999.0 (sentinel nodata)
        // - (0, 2) = 50.0 but masked out by valid_mask = 0
        // - (0, 3) = +inf
        // Remaining 12 cells are valid with value 10.0 (except (1, 0) = 22.0).
        band[0] = f32::NAN;
        band[1] = -9999.0;
        band[2] = 50.0;
        valid_mask[2] = 0;
        band[3] = f32::INFINITY;
        band[w] = 22.0;

        let mut port = StripZonalPort::new(projected, w, 16)
            .with_nodata(-9999.0)
            .with_ddsketch();
        let evaluated = port
            .push_strip(Window::new(0, 0, w, h), &band, Some(&valid_mask))
            .unwrap();
        assert!(evaluated);

        let summary = port.finish();
        assert_eq!(summary.valid_pixels, 12.0);
        assert_eq!(summary.masked_pixels, 4.0);
        assert_eq!(summary.count, 12.0);
        assert_eq!(summary.min, Some(10.0));
        assert_eq!(summary.max, Some(22.0));
        // (11 * 10 + 1 * 22) / 12 = 132 / 12 = 11.0
        assert_eq!(summary.mean, Some(11.0));
        assert_eq!(summary.sum, 132.0);
        assert!((summary.valid_percent - 75.0).abs() <= 1e-12);

        // DdSketch median should be close to 10.0.
        let p50 = summary.percentile(50.0).expect("ddsketch median");
        assert!((p50 - 10.0).abs() <= 0.25, "p50={p50}");
    }

    #[test]
    fn length_mismatch_returns_error() {
        let grid = make_planar_grid(16, 16);
        let poly = ZoneGeometry::Polygon(vec![vec![
            [0.0, 0.0],
            [8.0, 0.0],
            [8.0, 8.0],
            [0.0, 8.0],
            [0.0, 0.0],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).unwrap();
        let mut port = StripZonalPort::new(mask.project(&grid), 16, 16);

        let err = port
            .push_strip(Window::new(0, 0, 16, 16), &[0.0; 10], None)
            .unwrap_err();
        assert!(matches!(err, ZonalError::LengthMismatch { .. }));

        let err_mask = port
            .push_strip(Window::new(0, 0, 16, 16), &[0.0; 256], Some(&[1u8; 8]))
            .unwrap_err();
        assert!(matches!(err_mask, ZonalError::LengthMismatch { .. }));
    }

    #[test]
    fn geographic_grid_uses_wgs84_authalic_area_weighting() {
        let (w, h) = (32usize, 32usize);
        // Geographic grid spanning [0..32] lon x [0..32] lat (1 deg cells).
        let grid = Grid::from_bbox(
            [0.0, 0.0, 32.0, 32.0],
            w as u32,
            h as u32,
            GridKind::Geographic,
        )
        .expect("valid geographic grid");
        // Polygon spanning equator (lat 0..8) and mid-latitudes (lat 16..24):
        // equatorial cells have strictly larger WGS84 area than higher-latitude cells.
        let poly = ZoneGeometry::Polygon(vec![vec![
            [4.0, 2.0],
            [20.0, 2.0],
            [20.0, 26.0],
            [4.0, 26.0],
            [4.0, 2.0],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).unwrap();
        let band: Vec<f32> = (0..w * h).map(|i| (i / w) as f32).collect();
        let ref_stats = zonal_stats_band(
            &grid,
            &mask,
            &band,
            &StatsOptions::default().with_weighting(Weighting::Area),
        )
        .unwrap();

        let mut port = StripZonalPort::new(mask.project(&grid), w, 16);
        for win in strip_windows(w, h, 16).into_iter().rev() {
            let slice = extract_strip(&band, w, win);
            port.push_strip(win, &slice, None).unwrap();
        }
        let summary = port.finish();
        assert!((summary.count - ref_stats.count.as_f64()).abs() <= 1e-12);
        assert!((summary.mean.unwrap() - ref_stats.mean.unwrap()).abs() <= 1e-10);
        let ref_area = match ref_stats.measure {
            GeomMeasure::Polygon { area_m2 } => area_m2.unwrap(),
            _ => panic!("expected polygon area"),
        };
        assert!(summary.area_m2.unwrap() > 1e11);
        assert!(
            ((summary.area_m2.unwrap() - ref_area) / ref_area).abs() <= 1e-10,
            "geographic area mismatch: {} vs {ref_area}",
            summary.area_m2.unwrap()
        );
    }

    #[test]
    fn high_latitude_geographic_strips_match_exact_clipped_area() {
        // High-latitude geographic grid [0..16] lon x [70..86] lat (0.5 deg cells).
        // Diagonal diamond with fractional boundary cells near the pole where
        // naive `frac * cell_area` diverges significantly from exact clipped
        // ellipsoidal integration.
        let (w, h) = (32usize, 32usize);
        let grid = Grid::from_bbox(
            [0.0, 70.0, 16.0, 86.0],
            w as u32,
            h as u32,
            GridKind::Geographic,
        )
        .expect("valid high-lat geographic grid");
        let poly = ZoneGeometry::Polygon(vec![vec![
            [8.0, 71.15],
            [14.35, 78.0],
            [8.0, 85.35],
            [1.65, 78.0],
            [8.0, 71.15],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).unwrap();
        let band: Vec<f32> = (0..w * h)
            .map(|i| {
                let r = i / w;
                let c = i % w;
                ((r as f32) * 1.5) + ((c as f32) * 0.25)
            })
            .collect();

        let ref_stats = zonal_stats_band(
            &grid,
            &mask,
            &band,
            &StatsOptions::default().with_weighting(Weighting::Area),
        )
        .unwrap();
        let ref_area = match ref_stats.measure {
            GeomMeasure::Polygon { area_m2 } => area_m2.unwrap(),
            _ => panic!("expected polygon area"),
        };

        let projected = mask.project(&grid);
        let strips = strip_windows(w, h, 8);
        for (label, order) in [
            ("in-order", [0, 1, 2, 3]),
            ("reversed", [3, 2, 1, 0]),
            ("shuffled", [2, 0, 3, 1]),
        ] {
            let mut port = StripZonalPort::new(projected.clone(), w, 8);
            for &idx in &order {
                let win = strips[idx];
                let slice = extract_strip(&band, w, win);
                port.push_strip(win, &slice, None).unwrap();
            }
            let summary = port.finish();
            let area = summary.area_m2.unwrap();
            assert!(
                ((area - ref_area) / ref_area).abs() <= 1e-12,
                "{label}: high-lat area mismatch: {area} vs {ref_area} (rel err {})",
                ((area - ref_area) / ref_area).abs()
            );
            assert!(
                (summary.mean.unwrap() - ref_stats.mean.unwrap()).abs() <= 1e-12,
                "{label}: high-lat mean mismatch: {:?} vs {:?}",
                summary.mean,
                ref_stats.mean
            );
            assert!(
                (summary.std.unwrap() - ref_stats.std.unwrap()).abs() <= 1e-12,
                "{label}: high-lat std mismatch: {:?} vs {:?}",
                summary.std,
                ref_stats.std
            );
            assert!(
                (summary.count - ref_stats.count.as_f64()).abs() <= 1e-12,
                "{label}: high-lat count mismatch: {} vs {}",
                summary.count,
                ref_stats.count.as_f64()
            );
        }
    }

    #[test]
    fn non_representable_f64_nodata_excludes_matching_f32_samples() {
        let grid = make_planar_grid(4, 4);
        let poly = ZoneGeometry::Polygon(vec![vec![
            [0.0, 2.0],
            [2.0, 2.0],
            [2.0, 4.0],
            [0.0, 4.0],
            [0.0, 2.0],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).unwrap();
        let mut band = vec![5.0f32; 16];
        // Two pixels inside the 2x2 polygon hold 0.1_f32; widening to f64 yields
        // 0.10000000149011612 != 0.1_f64, so comparison must normalize to f32.
        band[0] = 0.1_f32;
        band[1] = 0.1_f32;

        let mut port = StripZonalPort::new(mask.project(&grid), 4, 4).with_nodata(0.1_f64);
        port.push_strip(Window::new(0, 0, 4, 4), &band, None)
            .unwrap();
        let summary = port.finish();
        assert_eq!(summary.valid_pixels, 2.0);
        assert_eq!(summary.masked_pixels, 2.0);
        assert_eq!(summary.min, Some(5.0));
        assert_eq!(summary.max, Some(5.0));
    }

    #[test]
    fn tiny_polygon_below_pixel_set_eps_retains_ddsketch_quantiles() {
        let grid = make_planar_grid(4, 4);
        // 1e-4 x 1e-4 square -> area = 1e-8 px^2 (above COV_EPS=1e-12, below PIXEL_SET_EPS=1e-6).
        let poly = ZoneGeometry::Polygon(vec![vec![
            [1.5, 1.5],
            [1.5001, 1.5],
            [1.5001, 1.5001],
            [1.5, 1.5001],
            [1.5, 1.5],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).unwrap();
        let band = vec![42.0f32; 16];

        let mut port = StripZonalPort::new(mask.project(&grid), 4, 4).with_ddsketch();
        port.push_strip(Window::new(0, 0, 4, 4), &band, None)
            .unwrap();
        let summary = port.finish();
        assert!(summary.stats.residual_pixel_set);
        assert_eq!(summary.mean, Some(42.0));
        let p50 = summary
            .percentile(50.0)
            .expect("residual sketch must provide quantiles for tiny polygons");
        assert!((p50 - 42.0).abs() <= 0.5, "p50={p50}");
    }

    #[test]
    fn mismatched_cell_areas_window_is_rejected() {
        let grid = Grid::from_bbox([0.0, 0.0, 16.0, 16.0], 16, 16, GridKind::Geographic).unwrap();
        let poly = ZoneGeometry::Polygon(vec![vec![
            [2.0, 2.0],
            [10.0, 2.0],
            [10.0, 10.0],
            [2.0, 10.0],
            [2.0, 2.0],
        ]]);
        let mask = PolygonMask::from_geometry(&poly).unwrap();
        let projected = mask.project(&grid);

        // Non-constant geographic CellAreas covering only a small sub-window.
        let too_small = CellAreas::geographic(&grid, Window::new(0, 0, 4, 4));
        let err = StripZonalPort::new(projected.clone(), 16, 16)
            .with_cell_areas(too_small)
            .unwrap_err();
        assert!(matches!(err, ZonalError::WindowMismatch { .. }));

        // Full-grid CellAreas covers mask.window() and is accepted.
        let full = CellAreas::geographic(&grid, grid.window());
        assert!(
            StripZonalPort::new(projected, 16, 16)
                .with_cell_areas(full)
                .is_ok()
        );
    }
}
