//! The 256-lane bytecode VM evaluates expressions with three-state validity.
//! Band transforms, weighted two-band sums, and ratios with a difference
//! numerator can stream directly to R32UI words using four-lane vectors. Both paths
//! share ordered clamp and finite-value packing, with SIMD128 on Wasm, NEON
//! on ARM64, and portable lanes elsewhere.

mod quad;
pub use quad::R32uiPlan;

mod sketch;
pub use sketch::DdSketch;

use cogzilla_codec::ByteOrder;
use rg_core::{F32Reg, LANES, Mask, SampleType, Summary};
use rg_expr::{Insn, MAX_REGS, Program};

/// Deterministic streaming histogram + scalar statistics accumulator (dual output port).
/// Per-unit partials are merged in `UnitId` order so `sum` is bit-identical across any
/// network chunking, arrival order, or worker count.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    pub min: f32,
    pub max: f32,
    pub bins: Vec<u64>,
    pub valid_count: u64,
    pub invalid_count: u64,
    pub sum: f64,
}

impl Histogram {
    pub fn new(min: f32, max: f32, num_bins: usize) -> Self {
        Self {
            min,
            max,
            bins: vec![0; num_bins.max(1)],
            valid_count: 0,
            invalid_count: 0,
            sum: 0.0,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        debug_assert_eq!(self.bins.len(), other.bins.len());
        for (dst, &src) in self.bins.iter_mut().zip(&other.bins) {
            *dst += src;
        }
        self.valid_count += other.valid_count;
        self.invalid_count += other.invalid_count;
        self.sum += other.sum;
    }
}

// The scatter into separate counters prevents some LLVM versions from
// vectorizing the preceding four bin calculations on wasm32.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn histogram_bins4(v: [f32; 4], min: f32, scale: f32, last: usize) -> [usize; 4] {
    use core::arch::wasm32::*;
    let values = f32x4(v[0], v[1], v[2], v[3]);
    let scaled = f32x4_mul(f32x4_sub(values, f32x4_splat(min)), f32x4_splat(scale));
    let bins = u32x4_min(u32x4_trunc_sat_f32x4(scaled), u32x4_splat(last as u32));
    [
        u32x4_extract_lane::<0>(bins) as usize,
        u32x4_extract_lane::<1>(bins) as usize,
        u32x4_extract_lane::<2>(bins) as usize,
        u32x4_extract_lane::<3>(bins) as usize,
    ]
}

/// Keep independent counters across all chunks of a strip. Folding only at the
/// strip boundary avoids a read-after-write dependency for constant-valued runs.
pub struct HistogramStrip<'a> {
    hist: Option<&'a mut Histogram>,
    sketch: Option<&'a mut DdSketch>,
    local: [[u64; 128]; 4],
    inv_span: f32,
    last: usize,
}

impl<'a> HistogramStrip<'a> {
    pub fn new(hist: &'a mut Histogram) -> Self {
        Self::build(Some(hist), None)
    }

    pub fn with_sketch(sketch: &'a mut DdSketch, hist: Option<&'a mut Histogram>) -> Self {
        Self::build(hist, Some(sketch))
    }

    fn build(hist: Option<&'a mut Histogram>, sketch: Option<&'a mut DdSketch>) -> Self {
        let (min, max, n) = hist
            .as_ref()
            .map_or((0., 0., 1), |h| (h.min, h.max, h.bins.len()));
        let inv_span = if max > min {
            n as f32 / (max - min)
        } else {
            0.
        };
        Self {
            hist,
            sketch,
            local: [[0; 128]; 4],
            inv_span,
            last: n - 1,
        }
    }

    /// Count the displayed expression words for a span of a resident native tile.
    /// Encoded nodata decodes to +infinity and follows camera finite-only validity.
    pub fn accumulate_r32ui(&mut self, words: &[u32]) {
        let mut values = [0.; LANES];
        for chunk in words.chunks(LANES) {
            for (dst, &word) in values.iter_mut().zip(chunk) {
                *dst = f32::from_bits(word ^ rg_core::r32ui::XOR_MASK);
            }
            self.values::<false, false, true>(&values[..chunk.len()], &[]);
        }
    }

    pub fn accumulate(&mut self, frame: &Frame, reg: usize, start: usize, end: usize) {
        self.range::<true>(frame, reg, start, end);
    }

    /// Legacy output histograms include unmasked infinities.
    pub fn accumulate_non_camera(&mut self, frame: &Frame, reg: usize, start: usize, end: usize) {
        self.range::<false>(frame, reg, start, end);
    }

    /// Emit the entire display chunk as R32UI words and accumulate its sorted,
    /// disjoint visible spans. Packing uses the same SIMD store as
    /// [`Frame::pack_r32ui`], so display bytes match a histogram-free query exactly.
    pub fn pack_r32ui(
        &mut self,
        frame: &Frame,
        reg: usize,
        len: usize,
        spans: impl Iterator<Item = std::ops::Range<usize>>,
        out: &mut [u8],
    ) {
        frame.pack_r32ui(reg, len, out);
        for span in spans {
            self.accumulate(frame, reg, span.start, span.end);
        }
    }

    fn range<const FINITE_ONLY: bool>(
        &mut self,
        frame: &Frame,
        reg: usize,
        start: usize,
        end: usize,
    ) {
        let vals = &frame.f[reg].0[start..end];
        match frame.s[reg] {
            Summary::NoneValid => {
                if let Some(hist) = &mut self.hist {
                    hist.invalid_count += vals.len() as u64;
                }
                if let Some(sketch) = &mut self.sketch {
                    sketch.invalid_count += vals.len() as u64;
                }
            }
            Summary::AllValid => {
                let largest = vals.iter().fold(0, |m, v| m.max(v.to_bits() & 0x7fff_ffff));
                if largest < f32::INFINITY.to_bits() {
                    self.values::<false, true, FINITE_ONLY>(vals, &[]);
                } else {
                    self.values::<false, false, FINITE_ONLY>(vals, &[]);
                }
            }
            Summary::Mixed => {
                self.values::<true, false, FINITE_ONLY>(vals, &frame.m[reg].0[start..end])
            }
        }
    }

    #[inline]
    fn values<const MASKED: bool, const FINITE: bool, const FINITE_ONLY: bool>(
        &mut self,
        vals: &[f32],
        mask: &[u8],
    ) {
        if self.hist.is_none() {
            let sketch = self.sketch.as_deref_mut().expect("sketch-only strip");
            for (i, &v) in vals.iter().enumerate() {
                let ok = (FINITE || v.is_finite()) && (!MASKED || mask[i] != 0);
                if ok {
                    sketch.add_finite(v);
                } else {
                    sketch.invalid_count += 1;
                }
            }
            return;
        }
        if self.last < 128 {
            self.count::<MASKED, FINITE, true, FINITE_ONLY>(vals, mask);
        } else {
            self.count::<MASKED, FINITE, false, FINITE_ONLY>(vals, mask);
        }
    }

    #[inline]
    fn count<const MASKED: bool, const FINITE: bool, const LOCAL: bool, const FINITE_ONLY: bool>(
        &mut self,
        vals: &[f32],
        mask: &[u8],
    ) {
        let hist = self.hist.as_deref_mut().expect("fixed-bin strip");
        let (min, scale, last) = (hist.min, self.inv_span, self.last);
        let index = |v: f32| {
            let t = (v - min) * scale;
            if LOCAL {
                ((t as u32).min(last as u32)) as usize
            } else {
                (t as usize).min(last)
            }
        };
        let valid_value = |v: f32| {
            FINITE
                || if FINITE_ONLY {
                    v.is_finite()
                } else {
                    !v.is_nan()
                }
        };
        let mut sum = hist.sum;
        let mut valid = 0;
        let (quads, tail) = vals.as_chunks::<4>();
        for (i, &v) in quads.iter().enumerate() {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let bins = histogram_bins4(v, min, scale, last);
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let bins = v.map(index);
            let ok: [bool; 4] =
                std::array::from_fn(|k| valid_value(v[k]) && (!MASKED || mask[4 * i + k] != 0));
            for k in 0..4 {
                // Adding -0 leaves every finite f64 unchanged, even a -0
                // accumulator. Invalid lanes thus need no data-dependent branch.
                if ok[k]
                    && let Some(sketch) = &mut self.sketch
                {
                    sketch.record::<FINITE_ONLY>(v[k]);
                }
                let addend = if ok[k] { v[k] } else { -0.0 };
                sum += f64::from(addend);
                let increment = u64::from(ok[k]);
                if LOCAL {
                    self.local[k][bins[k] & 127] += increment;
                } else {
                    hist.bins[bins[k]] += increment;
                }
                valid += increment;
            }
        }
        for (k, &v) in tail.iter().enumerate() {
            let i = 4 * quads.len() + k;
            let ok = valid_value(v) && (!MASKED || mask[i] != 0);
            if ok {
                if let Some(sketch) = &mut self.sketch {
                    sketch.record::<FINITE_ONLY>(v);
                }
                sum += f64::from(v);
                let bin = index(v);
                if LOCAL {
                    self.local[k][bin & 127] += 1;
                } else {
                    hist.bins[bin] += 1;
                }
                valid += 1;
            }
        }
        hist.sum = sum;
        hist.valid_count += valid;
        let invalid = vals.len() as u64 - valid;
        hist.invalid_count += invalid;
        if let Some(sketch) = &mut self.sketch {
            sketch.invalid_count += invalid;
        }
    }
}

impl Drop for HistogramStrip<'_> {
    fn drop(&mut self) {
        if let Some(sketch) = &mut self.sketch {
            sketch.finish_moments();
        }
        if self.last < 128
            && let Some(hist) = &mut self.hist
        {
            for (i, dst) in hist.bins.iter_mut().enumerate() {
                *dst += self.local.iter().map(|lane| lane[i]).sum::<u64>();
            }
        }
    }
}

/// Resampling kernel for reprojected / misaligned source windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleMode {
    Nearest,
    Bilinear,
}

/// Contiguous decoded f32 + validity window covering `[src_x0..src_x0+w) × [src_y0..src_y0+h)`.
/// Used for reprojection, resampling, and stencil halos so inner loops never branch on tile edges.
pub struct SourceWindow {
    pub src_x0: i32,
    pub src_y0: i32,
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
    pub valid: Vec<u8>,
}

impl SourceWindow {
    pub fn new(src_x0: i32, src_y0: i32, width: usize, height: usize) -> Self {
        let len = width * height;
        Self {
            src_x0,
            src_y0,
            width,
            height,
            values: vec![0.0; len],
            valid: vec![0; len],
        }
    }

    /// Resample one row of `len` output pixels at source coordinates `(u_row, v_row)`
    /// into a contiguous f32+mask row buffer.
    pub fn resample_row(
        &self,
        mode: ResampleMode,
        u_row: &[f32],
        v_row: &[f32],
        out_f: &mut [f32],
        out_m: &mut [u8],
    ) {
        let w = self.width as i32;
        let h = self.height as i32;
        let x0 = self.src_x0 as f32;
        let y0 = self.src_y0 as f32;

        match mode {
            ResampleMode::Nearest => {
                for i in 0..u_row.len() {
                    let u = u_row[i];
                    let v = v_row[i];
                    if !u.is_finite() || !v.is_finite() {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                        continue;
                    }
                    let lx = (u - x0).floor() as i32;
                    let ly = (v - y0).floor() as i32;
                    if lx < 0 || ly < 0 || lx >= w || ly >= h {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                        continue;
                    }
                    let idx = (ly as usize) * self.width + (lx as usize);
                    if self.valid[idx] != 0 {
                        out_f[i] = self.values[idx];
                        out_m[i] = 0xFF;
                    } else {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                    }
                }
            }
            ResampleMode::Bilinear => {
                for i in 0..u_row.len() {
                    let x = u_row[i] - x0;
                    let y = v_row[i] - y0;
                    // The mesh owns this fragment only inside its half-open pixel-edge
                    // footprint. Its own texel also owns the validity mask.
                    if !(0.0..self.width as f32).contains(&x)
                        || !(0.0..self.height as f32).contains(&y)
                        || self.valid[y as usize * self.width + x as usize] == 0
                    {
                        out_f[i] = 0.0;
                        out_m[i] = 0;
                        continue;
                    }
                    let fx = x - 0.5;
                    let fy = y - 0.5;
                    let ix = fx.floor() as i32;
                    let iy = fy.floor() as i32;
                    let dx = fx - (ix as f32);
                    let dy = fy - (iy as f32);

                    let mut wsum = 0.0f32;
                    let mut vsum = 0.0f32;
                    let coords = [
                        (ix, iy, (1.0 - dx) * (1.0 - dy)),
                        (ix + 1, iy, dx * (1.0 - dy)),
                        (ix, iy + 1, (1.0 - dx) * dy),
                        (ix + 1, iy + 1, dx * dy),
                    ];
                    for (cx, cy, wt) in coords {
                        if wt > 0.0 && cx >= 0 && cy >= 0 && cx < w && cy < h {
                            let idx = (cy as usize) * self.width + (cx as usize);
                            if self.valid[idx] != 0 {
                                vsum += self.values[idx] * wt;
                                wsum += wt;
                            }
                        }
                    }
                    if wsum > 0.0 {
                        out_f[i] = vsum / wsum;
                        out_m[i] = 0xFF;
                    } else {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                    }
                }
            }
        }
    }
}

/// Zero-copy view of a single decoded source row for one band, or a pre-resampled f32+mask row.
#[derive(Clone, Copy)]
pub enum RowView<'a> {
    /// A sparse physical block still occupies its expression input slot.
    Invalid,
    Raw {
        bytes: &'a [u8],
        sample_type: SampleType,
        byte_order: ByteOrder,
        samples_per_pixel: u16,
        band_offset: u16,
        nodata: Option<f64>,
    },
    ResampledF32 {
        values: &'a [f32],
        valid: &'a [u8],
    },
}

/// Linear + optional gamma stretch for 3-band True-Color RGB (`Rgba8` output).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbStretch {
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// Display gamma (> 0.0). `1.0` is linear; e.g. `2.0` applies `t^(1/2.0)` to brighten midtones.
    pub gamma: f32,
}

impl RgbStretch {
    pub const fn uniform(min: f32, max: f32, gamma: f32) -> Self {
        Self {
            min: [min; 3],
            max: [max; 3],
            gamma,
        }
    }
}

/// 256-entry RGBA8 color ramp / discrete palette LUT (1 KiB — stays hot in L1d).
#[derive(Debug, Clone, Copy)]
pub struct ColorRamp {
    pub min: f32,
    pub max: f32,
    pub discrete: bool,
    pub lut: [[u8; 4]; 256],
}

/// Clamp and truncate a continuous ramp coordinate, as used by the display packer.
#[inline]
pub fn lut_index(v: f32, min: f32, inv_span: f32) -> usize {
    ((v - min) * inv_span).clamp(0.0, 255.0) as usize
}

/// Map a categorical class value to an exact integer palette index `0..=255`.
/// Non-finite or out-of-range values return `None` (never clamped to valid classes).
#[inline]
pub fn discrete_index(v: f32) -> Option<usize> {
    if !v.is_finite() {
        return None;
    }
    let r = (v + 0.5).floor();
    if (0.0..=255.0).contains(&r) {
        Some(r as usize)
    } else {
        None
    }
}

impl ColorRamp {
    pub fn fill_lut(&self, out: &mut [u8; 1024]) {
        out.copy_from_slice(self.lut.as_flattened());
    }

    pub fn grayscale(min: f32, max: f32) -> Self {
        let mut lut = [[0u8; 4]; 256];
        for (i, entry) in lut.iter_mut().enumerate() {
            let v = i as u8;
            *entry = [v, v, v, 255];
        }
        Self {
            min,
            max,
            discrete: false,
            lut,
        }
    }

    /// Classic red-yellow-green NDVI ramp over `[min, max]`.
    pub fn ndvi(min: f32, max: f32) -> Self {
        let mut lut = [[0u8; 4]; 256];
        for (i, entry) in lut.iter_mut().enumerate() {
            let t = i as f32 / 255.0;
            let (r, g, b) = if t < 0.5 {
                let u = t * 2.0;
                (215.0 + u * 40.0, 48.0 + u * 207.0, 39.0 + u * 152.0)
            } else {
                let u = (t - 0.5) * 2.0;
                (255.0 - u * 229.0, 255.0 - u * 103.0, 191.0 - u * 111.0)
            };
            *entry = [r as u8, g as u8, b as u8, 255];
        }
        Self {
            min,
            max,
            discrete: false,
            lut,
        }
    }

    /// Perceptually uniform Viridis colormap over `[min, max]`.
    pub fn viridis(min: f32, max: f32) -> Self {
        const STOPS: [[f32; 3]; 5] = [
            [68.0, 1.0, 84.0],
            [59.0, 82.0, 139.0],
            [33.0, 145.0, 140.0],
            [94.0, 201.0, 98.0],
            [253.0, 231.0, 37.0],
        ];
        Self::from_stops(min, max, &STOPS)
    }

    /// High-contrast Magma colormap over `[min, max]`.
    pub fn magma(min: f32, max: f32) -> Self {
        const STOPS: [[f32; 3]; 5] = [
            [0.0, 0.0, 4.0],
            [81.0, 18.0, 124.0],
            [183.0, 55.0, 121.0],
            [251.0, 136.0, 97.0],
            [252.0, 253.0, 191.0],
        ];
        Self::from_stops(min, max, &STOPS)
    }

    /// Build a discrete categorical palette from `(class_id, [r, g, b, a])` pairs.
    /// Unmapped class IDs remain transparent `[0, 0, 0, 0]`.
    pub fn palette(entries: &[(u8, [u8; 4])]) -> Self {
        let mut lut = [[0u8; 4]; 256];
        for &(id, rgba) in entries {
            lut[id as usize] = rgba;
        }
        Self {
            min: 0.0,
            max: 255.0,
            discrete: true,
            lut,
        }
    }

    /// Official USGS NLCD Land Cover discrete palette (all 20 CONUS + Alaska classes).
    pub fn nlcd() -> Self {
        Self::palette(&[
            (11, [70, 107, 159, 255]),  // Open Water
            (12, [209, 222, 248, 255]), // Perennial Ice/Snow
            (21, [222, 197, 197, 255]), // Developed, Open Space
            (22, [217, 146, 130, 255]), // Developed, Low Intensity
            (23, [235, 0, 0, 255]),     // Developed, Medium Intensity
            (24, [171, 0, 0, 255]),     // Developed, High Intensity
            (31, [179, 172, 159, 255]), // Barren Land
            (41, [104, 171, 95, 255]),  // Deciduous Forest
            (42, [28, 95, 44, 255]),    // Evergreen Forest
            (43, [181, 197, 143, 255]), // Mixed Forest
            (51, [175, 150, 60, 255]),  // Dwarf Scrub (Alaska)
            (52, [204, 184, 121, 255]), // Shrub/Scrub
            (71, [223, 223, 194, 255]), // Grassland/Herbaceous
            (72, [209, 209, 130, 255]), // Sedge/Herbaceous (Alaska)
            (73, [163, 204, 81, 255]),  // Lichens (Alaska)
            (74, [130, 186, 158, 255]), // Moss (Alaska)
            (81, [220, 217, 57, 255]),  // Pasture/Hay
            (82, [171, 108, 40, 255]),  // Cultivated Crops
            (90, [184, 217, 235, 255]), // Woody Wetlands
            (95, [108, 159, 184, 255]), // Emergent Herbaceous Wetlands
        ])
    }

    /// Official ESA WorldCover discrete palette (11 classes).
    pub fn worldcover() -> Self {
        Self::palette(&[
            (10, [0, 100, 0, 255]),      // Tree cover
            (20, [255, 187, 34, 255]),   // Shrubland
            (30, [255, 255, 76, 255]),   // Grassland
            (40, [240, 150, 255, 255]),  // Cropland
            (50, [250, 0, 0, 255]),      // Built-up
            (60, [180, 180, 180, 255]),  // Bare / sparse vegetation
            (70, [240, 240, 240, 255]),  // Snow and ice
            (80, [0, 100, 200, 255]),    // Permanent water bodies
            (90, [0, 150, 160, 255]),    // Herbaceous wetland
            (95, [0, 207, 117, 255]),    // Mangroves
            (100, [250, 230, 160, 255]), // Moss and lichen
        ])
    }

    fn from_stops(min: f32, max: f32, stops: &[[f32; 3]]) -> Self {
        let mut lut = [[0u8; 4]; 256];
        let segs = (stops.len() - 1) as f32;
        for (i, entry) in lut.iter_mut().enumerate() {
            let t = (i as f32 / 255.0) * segs;
            let idx = (t.floor() as usize).min(stops.len() - 2);
            let u = t - idx as f32;
            let a = stops[idx];
            let b = stops[idx + 1];
            *entry = [
                (a[0] + (b[0] - a[0]) * u) as u8,
                (a[1] + (b[1] - a[1]) * u) as u8,
                (a[2] + (b[2] - a[2]) * u) as u8,
                255,
            ];
        }
        Self {
            min,
            max,
            discrete: false,
            lut,
        }
    }
}

/// Reusable L1-resident VM register frame (~20 KiB total).
pub struct Frame {
    pub f: [F32Reg; MAX_REGS],
    pub m: [Mask; MAX_REGS],
    pub s: [Summary; MAX_REGS],
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            f: [F32Reg::default(); MAX_REGS],
            m: [Mask::ALL_VALID; MAX_REGS],
            s: [Summary::AllValid; MAX_REGS],
        }
    }
}

impl Frame {
    pub fn new() -> Self {
        Self::default()
    }

    /// Execute `program` for `len` pixels starting at column `x0` in `inputs`.
    /// Returns the output register index.
    pub fn eval_chunk(
        &mut self,
        program: &Program,
        inputs: &[RowView<'_>],
        x0: usize,
        len: usize,
    ) -> usize {
        debug_assert!(len <= LANES);
        for &insn in &program.insns {
            match insn {
                Insn::LoadBand {
                    dst,
                    input_idx,
                    scale,
                    add_offset,
                } => {
                    let d = dst as usize;
                    let view = inputs[input_idx as usize];
                    let summary = load_band_chunk(
                        view,
                        x0,
                        len,
                        scale,
                        add_offset,
                        &mut self.f[d].0,
                        &mut self.m[d].0,
                    );
                    self.s[d] = summary;
                }
                Insn::Splat { dst, val } => {
                    let d = dst as usize;
                    self.f[d].0[..len].fill(val);
                    self.s[d] = Summary::AllValid;
                }
                Insn::Add { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = self.f[a].0[i] + self.f[b].0[i];
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::Sub { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = self.f[a].0[i] - self.f[b].0[i];
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::Mul { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = self.f[a].0[i] * self.f[b].0[i];
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::Div { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    quad::frame_div(self, d, a, b, len);
                }
                Insn::Abs { dst, a } => {
                    let (d, a) = (dst as usize, a as usize);
                    self.s[d] = self.s[a];
                    if self.s[d] == Summary::NoneValid {
                        continue;
                    }
                    if d != a && self.s[d] == Summary::Mixed {
                        self.m[d] = self.m[a];
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = self.f[a].0[i].abs();
                    }
                }
                Insn::Sqrt { dst, a } => {
                    let (d, a) = (dst as usize, a as usize);
                    let sa = self.s[a];
                    if sa == Summary::NoneValid {
                        self.s[d] = Summary::NoneValid;
                        continue;
                    }
                    let mut any_neg = false;
                    for i in 0..len {
                        let v = self.f[a].0[i];
                        if v < 0.0 {
                            self.f[d].0[i] = 0.0;
                            self.m[d].0[i] = 0x00;
                            any_neg = true;
                        } else {
                            self.f[d].0[i] = v.sqrt();
                            self.m[d].0[i] = if sa == Summary::AllValid {
                                0xFF
                            } else {
                                self.m[a].0[i]
                            };
                        }
                    }
                    self.s[d] = if any_neg || sa == Summary::Mixed {
                        Summary::from_mask(&self.m[d], len)
                    } else {
                        Summary::AllValid
                    };
                }
                Insn::Log10 { dst, a } => {
                    let (d, a) = (dst as usize, a as usize);
                    let sa = self.s[a];
                    if sa == Summary::NoneValid {
                        self.s[d] = Summary::NoneValid;
                        continue;
                    }
                    let mut any_nonpos = false;
                    for i in 0..len {
                        let v = self.f[a].0[i];
                        if v <= 0.0 {
                            self.f[d].0[i] = 0.0;
                            self.m[d].0[i] = 0x00;
                            any_nonpos = true;
                        } else {
                            self.f[d].0[i] = v.log10();
                            self.m[d].0[i] = if sa == Summary::AllValid {
                                0xFF
                            } else {
                                self.m[a].0[i]
                            };
                        }
                    }
                    self.s[d] = if any_nonpos || sa == Summary::Mixed {
                        Summary::from_mask(&self.m[d], len)
                    } else {
                        Summary::AllValid
                    };
                }
                Insn::Clamp { dst, a, lo, hi } => {
                    let (d, a) = (dst as usize, a as usize);
                    self.s[d] = self.s[a];
                    if self.s[d] == Summary::NoneValid {
                        continue;
                    }
                    if d != a && self.s[d] == Summary::Mixed {
                        self.m[d] = self.m[a];
                    }
                    quad::frame_clamp(self, d, a, lo, hi);
                }
                Insn::CmpGt { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = if self.f[a].0[i] > self.f[b].0[i] {
                            1.0
                        } else {
                            0.0
                        };
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::CmpLt { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    self.s[d] = sum;
                    if sum == Summary::NoneValid {
                        continue;
                    }
                    for i in 0..LANES {
                        self.f[d].0[i] = if self.f[a].0[i] < self.f[b].0[i] {
                            1.0
                        } else {
                            0.0
                        };
                    }
                    if sum == Summary::Mixed {
                        combine_and_mask(&mut self.m, d, a, b, sa, sb);
                    }
                }
                Insn::Select {
                    dst,
                    cond,
                    then_v,
                    else_v,
                } => {
                    let (d, c, t, e) = (
                        dst as usize,
                        cond as usize,
                        then_v as usize,
                        else_v as usize,
                    );
                    let (sc, st, se) = (self.s[c], self.s[t], self.s[e]);
                    if sc == Summary::NoneValid {
                        self.s[d] = Summary::NoneValid;
                        continue;
                    }
                    // Capture selector once BEFORE writing f[d] (fixes dst == cond aliasing!).
                    let fc = self.f[c].0;
                    let ft = self.f[t].0;
                    let fe = self.f[e].0;
                    let mut sel = [0u8; LANES];
                    for i in 0..LANES {
                        let pick_then = fc[i] != 0.0;
                        self.f[d].0[i] = if pick_then { ft[i] } else { fe[i] };
                        sel[i] = (pick_then as u8).wrapping_neg();
                    }
                    if sc == Summary::AllValid && st == Summary::AllValid && se == Summary::AllValid
                    {
                        self.s[d] = Summary::AllValid;
                    } else {
                        let mc_buf = if sc == Summary::Mixed {
                            self.m[c].0
                        } else {
                            [0xFF; LANES]
                        };
                        let mt_buf = match st {
                            Summary::AllValid => [0xFF; LANES],
                            Summary::NoneValid => [0x00; LANES],
                            Summary::Mixed => self.m[t].0,
                        };
                        let me_buf = match se {
                            Summary::AllValid => [0xFF; LANES],
                            Summary::NoneValid => [0x00; LANES],
                            Summary::Mixed => self.m[e].0,
                        };
                        for i in 0..LANES {
                            let chosen_m = (sel[i] & mt_buf[i]) | (!sel[i] & me_buf[i]);
                            self.m[d].0[i] = mc_buf[i] & chosen_m;
                        }
                        self.s[d] = Summary::from_mask(&self.m[d], len);
                    }
                }
                Insn::IsValid { dst, a } => {
                    let (d, a) = (dst as usize, a as usize);
                    match self.s[a] {
                        Summary::AllValid => self.f[d].0[..len].fill(1.0),
                        Summary::NoneValid => self.f[d].0[..len].fill(0.0),
                        Summary::Mixed => {
                            for i in 0..len {
                                self.f[d].0[i] = if self.m[a].0[i] != 0 { 1.0 } else { 0.0 };
                            }
                        }
                    }
                    self.s[d] = Summary::AllValid;
                }
                Insn::Coalesce { dst, a, b } => {
                    let (d, a, b) = (dst as usize, a as usize, b as usize);
                    let (sa, sb) = (self.s[a], self.s[b]);
                    match (sa, sb) {
                        (Summary::AllValid, _) => {
                            if d != a {
                                self.f[d] = self.f[a];
                            }
                            self.s[d] = Summary::AllValid;
                        }
                        (Summary::NoneValid, _) => {
                            if d != b {
                                self.f[d] = self.f[b];
                                self.m[d] = self.m[b];
                            }
                            self.s[d] = sb;
                        }
                        (_, Summary::NoneValid) => {
                            if d != a {
                                self.f[d] = self.f[a];
                                self.m[d] = self.m[a];
                            }
                            self.s[d] = sa;
                        }
                        _ => {
                            let fa = self.f[a].0;
                            let fb = self.f[b].0;
                            let ma_buf = self.m[a].0;
                            let mb_buf = if sb == Summary::AllValid {
                                [0xFF; LANES]
                            } else {
                                self.m[b].0
                            };
                            for i in 0..LANES {
                                if ma_buf[i] != 0 {
                                    self.f[d].0[i] = fa[i];
                                    self.m[d].0[i] = 0xFF;
                                } else {
                                    self.f[d].0[i] = fb[i];
                                    self.m[d].0[i] = mb_buf[i];
                                }
                            }
                            self.s[d] = Summary::from_mask(&self.m[d], len);
                        }
                    }
                }
            }
        }
        program.output_reg as usize
    }

    /// Pack `len` pixels from `reg` into RGBA8 bytes using `ramp`. Invalid pixels emit `[0, 0, 0, 0]`.
    pub fn pack_rgba8(&self, reg: usize, len: usize, ramp: &ColorRamp, out: &mut [u8]) {
        debug_assert!(out.len() >= len * 4);
        let summary = self.s[reg];
        if summary == Summary::NoneValid {
            out[..len * 4].fill(0);
            return;
        }
        let inv_span = if ramp.max > ramp.min {
            255.0 / (ramp.max - ramp.min)
        } else {
            0.0
        };
        let vals = &self.f[reg].0;
        let mask = &self.m[reg].0;
        for i in 0..len {
            let off = i * 4;
            if summary == Summary::Mixed && mask[i] == 0 {
                out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            let v = vals[i];
            if ramp.discrete {
                match discrete_index(v) {
                    Some(idx) => out[off..off + 4].copy_from_slice(&ramp.lut[idx]),
                    None => out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]),
                }
            } else {
                if v.is_nan() {
                    out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
                    continue;
                }
                let idx = lut_index(v, ramp.min, inv_span);
                out[off..off + 4].copy_from_slice(&ramp.lut[idx]);
            }
        }
    }

    /// Accumulate `len` pixels from `reg` into a per-unit `Histogram` partial.
    pub fn accumulate_histogram(&self, reg: usize, len: usize, hist: &mut Histogram) {
        HistogramStrip::new(hist).accumulate_non_camera(self, reg, 0, len);
    }

    /// Accumulate finite camera lanes into a sketch and optional exact fixed bins.
    pub fn accumulate_sketch(
        &self,
        reg: usize,
        len: usize,
        sketch: &mut DdSketch,
        hist: Option<&mut Histogram>,
    ) {
        HistogramStrip::with_sketch(sketch, hist).accumulate(self, reg, 0, len);
    }

    /// Accumulate finite camera samples in the half-open lane interval.
    #[inline]
    pub fn accumulate_histogram_range(
        &self,
        reg: usize,
        start: usize,
        end: usize,
        hist: &mut Histogram,
    ) {
        let mut strip = HistogramStrip::new(hist);
        strip.accumulate(self, reg, start, end);
    }

    /// Pack one little-endian R32UI texel per lane, including unaligned fragments.
    /// Only +infinity could XOR to zero, and all nonfinite lanes are invalid.
    /// Shares the four-lane SIMD store with the fused [`R32uiPlan`] rows.
    pub fn pack_r32ui(&self, reg: usize, len: usize, out: &mut [u8]) {
        quad::pack_frame(self, reg, len, out);
    }

    /// Write `len` raw little-endian f32 values from `reg` into `out` (invalid pixels written as `f32::NAN`).
    pub fn pack_f32(&self, reg: usize, len: usize, out: &mut [u8]) {
        debug_assert!(out.len() >= len * 4);
        let summary = self.s[reg];
        let vals = &self.f[reg].0;
        let mask = &self.m[reg].0;
        for i in 0..len {
            let v = if summary == Summary::NoneValid || (summary == Summary::Mixed && mask[i] == 0)
            {
                f32::NAN
            } else {
                vals[i]
            };
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Pack 3 evaluated channels (`R, G, B`) into `len` RGBA8 pixels using `stretch`.
/// Any pixel where any channel is invalid or non-finite emits `[0, 0, 0, 0]`.
#[allow(clippy::too_many_arguments)]
pub fn pack_rgb_rgba8(
    r_f: &F32Reg,
    r_m: &Mask,
    r_s: Summary,
    g_f: &F32Reg,
    g_m: &Mask,
    g_s: Summary,
    b_f: &F32Reg,
    b_m: &Mask,
    b_s: Summary,
    len: usize,
    stretch: &RgbStretch,
    out: &mut [u8],
) {
    debug_assert!(out.len() >= len * 4);
    let combined = r_s.and(g_s).and(b_s);
    if combined == Summary::NoneValid {
        out[..len * 4].fill(0);
        return;
    }
    let inv_span = [
        if stretch.max[0] > stretch.min[0] {
            1.0 / (stretch.max[0] - stretch.min[0])
        } else {
            0.0
        },
        if stretch.max[1] > stretch.min[1] {
            1.0 / (stretch.max[1] - stretch.min[1])
        } else {
            0.0
        },
        if stretch.max[2] > stretch.min[2] {
            1.0 / (stretch.max[2] - stretch.min[2])
        } else {
            0.0
        },
    ];
    let use_gamma =
        stretch.gamma.is_finite() && stretch.gamma > 0.0 && (stretch.gamma - 1.0).abs() > 1e-6;
    let inv_gamma = if use_gamma { 1.0 / stretch.gamma } else { 1.0 };

    for i in 0..len {
        let off = i * 4;
        if combined == Summary::Mixed
            && ((r_s == Summary::Mixed && r_m.0[i] == 0)
                || (g_s == Summary::Mixed && g_m.0[i] == 0)
                || (b_s == Summary::Mixed && b_m.0[i] == 0))
        {
            out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        let rv = r_f.0[i];
        let gv = g_f.0[i];
        let bv = b_f.0[i];
        if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() {
            out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        let mut tr = ((rv - stretch.min[0]) * inv_span[0]).clamp(0.0, 1.0);
        let mut tg = ((gv - stretch.min[1]) * inv_span[1]).clamp(0.0, 1.0);
        let mut tb = ((bv - stretch.min[2]) * inv_span[2]).clamp(0.0, 1.0);
        if use_gamma {
            tr = tr.powf(inv_gamma);
            tg = tg.powf(inv_gamma);
            tb = tb.powf(inv_gamma);
        }
        out[off] = (tr * 255.0 + 0.5) as u8;
        out[off + 1] = (tg * 255.0 + 0.5) as u8;
        out[off + 2] = (tb * 255.0 + 0.5) as u8;
        out[off + 3] = 255;
    }
}

#[inline]
fn combine_and_mask(
    masks: &mut [Mask; MAX_REGS],
    dst: usize,
    a: usize,
    b: usize,
    sa: Summary,
    sb: Summary,
) {
    match (sa, sb) {
        (Summary::AllValid, Summary::Mixed) => masks[dst] = masks[b],
        (Summary::Mixed, Summary::AllValid) => masks[dst] = masks[a],
        _ => {
            for i in 0..LANES {
                masks[dst].0[i] = masks[a].0[i] & masks[b].0[i];
            }
        }
    }
}

// A rounded f64 sentinel can accidentally match a different, valid f32 sample.
#[inline]
fn exact_f32(value: f64) -> Option<f32> {
    let narrowed = value as f32;
    (f64::from(narrowed) == value).then_some(narrowed)
}

fn load_band_chunk(
    view: RowView<'_>,
    x0: usize,
    len: usize,
    scale: f32,
    add_offset: f32,
    out_f: &mut [f32; LANES],
    out_m: &mut [u8; LANES],
) -> Summary {
    // Choose the transform once per chunk. The identity specialization contains no
    // floating-point arithmetic, so a valid -0.0 survives the load unchanged.
    if scale == 1.0 && add_offset == 0.0 {
        load_band_values(view, x0, len, out_f, out_m, |v| v)
    } else {
        load_band_values(view, x0, len, out_f, out_m, |v| (v + add_offset) * scale)
    }
}

fn load_band_values(
    view: RowView<'_>,
    x0: usize,
    len: usize,
    out_f: &mut [f32; LANES],
    out_m: &mut [u8; LANES],
    transform: impl Fn(f32) -> f32,
) -> Summary {
    let mut any_invalid = false;
    let mut any_valid = false;

    match view {
        RowView::Invalid => {
            out_f[..len].fill(0.0);
            out_m[..len].fill(0);
            return Summary::NoneValid;
        }
        RowView::ResampledF32 { values, valid } => {
            for i in 0..len {
                let idx = x0 + i;
                if valid[idx] == 0 {
                    out_f[i] = 0.0;
                    out_m[i] = 0x00;
                    any_invalid = true;
                } else {
                    out_f[i] = transform(values[idx]);
                    out_m[i] = 0xFF;
                    any_valid = true;
                }
            }
        }
        RowView::Raw {
            bytes,
            sample_type,
            byte_order,
            samples_per_pixel,
            band_offset,
            nodata,
        } => {
            // Specialized contiguous fast paths (hoist dtype/endian/nodata match outside the loop
            // so LLVM auto-vectorizes u16/f32/u8 widening to WASM SIMD128).
            if samples_per_pixel == 1 && band_offset == 0 && byte_order == ByteOrder::Little {
                match sample_type {
                    SampleType::Uint16 => {
                        let base = x0 * 2;
                        let slice = &bytes[base..base + len * 2];
                        // Exact round-trip check: filters out NaN, negative, fractional, and >65535 sentinels!
                        let exact_nd = nodata
                            .filter(|&nd| !nd.is_nan() && f64::from(nd as u16) == nd)
                            .map(|nd| nd as u16);
                        if let Some(nd_u16) = exact_nd {
                            let mut valid_cnt = 0usize;
                            for ((pair, dst_f), dst_m) in slice
                                .chunks_exact(2)
                                .zip(out_f[..len].iter_mut())
                                .zip(out_m[..len].iter_mut())
                            {
                                let raw = u16::from_le_bytes([pair[0], pair[1]]);
                                let ok = (raw != nd_u16) as u8;
                                *dst_m = ok.wrapping_neg();
                                *dst_f = if ok != 0 { transform(raw as f32) } else { 0.0 };
                                valid_cnt += ok as usize;
                            }
                            return summary_from_counts(valid_cnt, len);
                        } else {
                            for (pair, dst_f) in slice.chunks_exact(2).zip(out_f[..len].iter_mut())
                            {
                                let raw = u16::from_le_bytes([pair[0], pair[1]]);
                                *dst_f = transform(raw as f32);
                            }
                            return if len > 0 {
                                Summary::AllValid
                            } else {
                                Summary::NoneValid
                            };
                        }
                    }
                    SampleType::Float32 => {
                        let base = x0 * 4;
                        let slice = &bytes[base..base + len * 4];
                        match (nodata.is_some_and(f64::is_nan), nodata.and_then(exact_f32)) {
                            (true, _) => {
                                let mut valid_cnt = 0usize;
                                for ((quad, dst_f), dst_m) in slice
                                    .chunks_exact(4)
                                    .zip(out_f[..len].iter_mut())
                                    .zip(out_m[..len].iter_mut())
                                {
                                    let raw =
                                        f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                                    let ok = (!raw.is_nan()) as u8;
                                    *dst_m = ok.wrapping_neg();
                                    *dst_f = if ok != 0 { transform(raw) } else { 0.0 };
                                    valid_cnt += ok as usize;
                                }
                                return summary_from_counts(valid_cnt, len);
                            }
                            (false, Some(nd_f32)) => {
                                let mut valid_cnt = 0usize;
                                for ((quad, dst_f), dst_m) in slice
                                    .chunks_exact(4)
                                    .zip(out_f[..len].iter_mut())
                                    .zip(out_m[..len].iter_mut())
                                {
                                    let raw =
                                        f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                                    let ok = (raw != nd_f32) as u8;
                                    *dst_m = ok.wrapping_neg();
                                    *dst_f = if ok != 0 { transform(raw) } else { 0.0 };
                                    valid_cnt += ok as usize;
                                }
                                return summary_from_counts(valid_cnt, len);
                            }
                            _ => {
                                // Unrepresentable f64 sentinel can never equal any f32 sample.
                                for (quad, dst_f) in
                                    slice.chunks_exact(4).zip(out_f[..len].iter_mut())
                                {
                                    let raw =
                                        f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                                    *dst_f = transform(raw);
                                }
                                return if len > 0 {
                                    Summary::AllValid
                                } else {
                                    Summary::NoneValid
                                };
                            }
                        }
                    }
                    SampleType::Uint8 => {
                        let slice = &bytes[x0..x0 + len];
                        let exact_nd = nodata
                            .filter(|&nd| !nd.is_nan() && f64::from(nd as u8) == nd)
                            .map(|nd| nd as u8);
                        if let Some(nd_u8) = exact_nd {
                            let mut valid_cnt = 0usize;
                            for ((&raw, dst_f), dst_m) in slice
                                .iter()
                                .zip(out_f[..len].iter_mut())
                                .zip(out_m[..len].iter_mut())
                            {
                                let ok = (raw != nd_u8) as u8;
                                *dst_m = ok.wrapping_neg();
                                *dst_f = if ok != 0 { transform(raw as f32) } else { 0.0 };
                                valid_cnt += ok as usize;
                            }
                            return summary_from_counts(valid_cnt, len);
                        } else {
                            for (&raw, dst_f) in slice.iter().zip(out_f[..len].iter_mut()) {
                                *dst_f = transform(raw as f32);
                            }
                            return if len > 0 {
                                Summary::AllValid
                            } else {
                                Summary::NoneValid
                            };
                        }
                    }
                    _ => {}
                }
            }
            return load_strided(view, x0, len, &transform, out_f, out_m);
        }
    }

    if !any_valid {
        Summary::NoneValid
    } else if !any_invalid {
        Summary::AllValid
    } else {
        Summary::Mixed
    }
}

#[cold]
fn load_strided(
    view: RowView<'_>,
    x0: usize,
    len: usize,
    transform: &impl Fn(f32) -> f32,
    values: &mut [f32; LANES],
    mask: &mut [u8; LANES],
) -> Summary {
    let RowView::Raw {
        bytes,
        sample_type,
        byte_order,
        samples_per_pixel,
        band_offset,
        nodata,
    } = view
    else {
        unreachable!()
    };
    let bps = sample_type.bytes_per_sample();
    let mut valid = 0;
    for i in 0..len {
        let start = ((x0 + i) * samples_per_pixel as usize + band_offset as usize) * bps;
        let raw = read_sample_f64(&bytes[start..start + bps], sample_type, byte_order);
        let missing = nodata.is_some_and(|nd| nd == raw || nd.is_nan() && raw.is_nan());
        mask[i] = u8::from(!missing).wrapping_neg();
        values[i] = if missing { 0. } else { transform(raw as f32) };
        valid += usize::from(!missing);
    }
    summary_from_counts(valid, len)
}

#[inline]
fn summary_from_counts(valid_cnt: usize, len: usize) -> Summary {
    if valid_cnt == 0 {
        Summary::NoneValid
    } else if valid_cnt == len {
        Summary::AllValid
    } else {
        Summary::Mixed
    }
}

/// Public helper to decode a single sample from raw block bytes into `f64` (used by window assembly).
#[inline]
pub fn decode_sample_f64(bytes: &[u8], st: SampleType, bo: ByteOrder) -> f64 {
    read_sample_f64(bytes, st, bo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_expr::{Expr, Program};

    fn seeded_dirty_frame() -> Frame {
        let mut frame = Frame::new();
        for r in 0..MAX_REGS {
            for i in 0..LANES {
                frame.f[r].0[i] = if i % 2 == 0 { 0.0 } else { f32::NAN };
                frame.m[r].0[i] = 0x55;
            }
            frame.s[r] = Summary::Mixed;
        }
        frame
    }

    #[test]
    fn select_dst_equals_cond_preserves_valid_zero_and_masks() {
        // Specifically exercises Opus/Astra Bug 1: dst == cond, cond=1, then=0.0 (valid), else=invalid!
        let mut frame = seeded_dirty_frame();
        let prog = Program {
            insns: vec![
                Insn::LoadBand {
                    dst: 0,
                    input_idx: 0,
                    scale: 1.0,
                    add_offset: 0.0,
                }, // cond
                Insn::LoadBand {
                    dst: 1,
                    input_idx: 1,
                    scale: 1.0,
                    add_offset: 0.0,
                }, // then
                Insn::LoadBand {
                    dst: 2,
                    input_idx: 2,
                    scale: 1.0,
                    add_offset: 0.0,
                }, // else
                Insn::Select {
                    dst: 0,
                    cond: 0,
                    then_v: 1,
                    else_v: 2,
                }, // dst == cond!
                Insn::IsValid { dst: 3, a: 0 },
            ],
            output_reg: 0,
            num_regs: 4,
            num_inputs: 3,
        };

        for len in [1usize, 13, 255, 256] {
            let cond_v = vec![1.0f32; len];
            let cond_m = vec![0xFFu8; len];
            let then_v = vec![0.0f32; len]; // valid zero!
            let then_m = vec![0xFFu8; len];
            let else_v = vec![99.0f32; len];
            let else_m = vec![0x00u8; len]; // invalid else!

            let inputs = [
                RowView::ResampledF32 {
                    values: &cond_v,
                    valid: &cond_m,
                },
                RowView::ResampledF32 {
                    values: &then_v,
                    valid: &then_m,
                },
                RowView::ResampledF32 {
                    values: &else_v,
                    valid: &else_m,
                },
            ];
            let out = frame.eval_chunk(&prog, &inputs, 0, len);
            assert_eq!(out, 0);
            assert_eq!(
                frame.s[0],
                Summary::AllValid,
                "len={len}: valid zero must remain AllValid"
            );
            for i in 0..len {
                assert_eq!(frame.f[0].0[i], 0.0);
                assert_eq!(frame.f[3].0[i], 1.0, "IsValid must be 1.0 at lane {i}");
            }
        }
    }

    #[test]
    fn add_and_coalesce_aliasing_do_not_read_stale_masks() {
        // Exercises Astra's adjacent alias bug (dst == AllValid operand, other == Mixed)
        // AND Coalesce(Mixed, NoneValid) with stale m[b] = 0xFF.
        let mut frame = seeded_dirty_frame();
        // Force stale 0x00 mask in r0 while r0 will be loaded as AllValid!
        frame.m[0].0.fill(0x00);
        frame.m[2].0.fill(0xFF); // stale 0xFF in r2 which will be NoneValid!

        let a_v = [10.0f32; 16];
        let a_m = [0xFFu8; 16]; // AllValid
        let b_v = [2.0f32; 16];
        let mut b_m = [0xFFu8; 16];
        b_m[3] = 0x00; // Mixed
        let c_v = [999.0f32; 16];
        let c_m = [0x00u8; 16]; // NoneValid

        let prog = Program {
            insns: vec![
                Insn::LoadBand {
                    dst: 0,
                    input_idx: 0,
                    scale: 1.0,
                    add_offset: 0.0,
                },
                Insn::LoadBand {
                    dst: 1,
                    input_idx: 1,
                    scale: 1.0,
                    add_offset: 0.0,
                },
                Insn::LoadBand {
                    dst: 2,
                    input_idx: 2,
                    scale: 1.0,
                    add_offset: 0.0,
                },
                Insn::Add { dst: 0, a: 0, b: 1 }, // dst == AllValid operand!
                Insn::Coalesce { dst: 0, a: 0, b: 2 }, // Coalesce(Mixed, NoneValid)!
            ],
            output_reg: 0,
            num_regs: 3,
            num_inputs: 3,
        };
        let inputs = [
            RowView::ResampledF32 {
                values: &a_v,
                valid: &a_m,
            },
            RowView::ResampledF32 {
                values: &b_v,
                valid: &b_m,
            },
            RowView::ResampledF32 {
                values: &c_v,
                valid: &c_m,
            },
        ];
        frame.eval_chunk(&prog, &inputs, 0, 16);
        assert_eq!(frame.s[0], Summary::Mixed);
        for i in 0..16 {
            if i == 3 {
                assert_eq!(
                    frame.m[0].0[i], 0x00,
                    "lane 3 must stay invalid (no resurrection)"
                );
            } else {
                assert_eq!(
                    frame.m[0].0[i], 0xFF,
                    "lane {i} must stay valid (no stale mask)"
                );
                assert_eq!(frame.f[0].0[i], 12.0);
            }
        }
    }

    #[test]
    fn div_short_chunk_stays_all_valid_despite_zero_tail() {
        let mut frame = seeded_dirty_frame();
        let prog = Program::compile(&Expr::div(Expr::band(0), Expr::band(1))).unwrap();
        let a = [10.0f32; 13];
        let b = [2.0f32; 13];
        let m = [0xFFu8; 13];
        let inputs = [
            RowView::ResampledF32 {
                values: &a,
                valid: &m,
            },
            RowView::ResampledF32 {
                values: &b,
                valid: &m,
            },
        ];
        let out = frame.eval_chunk(&prog, &inputs, 0, 13);
        assert_eq!(frame.s[out], Summary::AllValid);
        for i in 0..13 {
            assert_eq!(frame.f[out].0[i], 5.0);
        }
    }

    #[test]
    fn specialized_loaders_match_generic_on_unrepresentable_nodata_sentinels() {
        // U16 with nodata = -9999.0, NaN, 0.5, 70000.0 must NOT mask pixel 0 or 65535!
        let u16_samples: [u16; 4] = [0, 1, 100, 65535];
        let u16_bytes: Vec<u8> = u16_samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        for nd in [-9999.0, f64::NAN, 0.5, 70000.0, f64::INFINITY] {
            let mut out_f = [0.0f32; LANES];
            let mut out_m = [0x00u8; LANES];
            let sum = load_band_chunk(
                RowView::Raw {
                    bytes: &u16_bytes,
                    sample_type: SampleType::Uint16,
                    byte_order: ByteOrder::Little,
                    samples_per_pixel: 1,
                    band_offset: 0,
                    nodata: Some(nd),
                },
                0,
                4,
                1.0,
                0.0,
                &mut out_f,
                &mut out_m,
            );
            assert_eq!(
                sum,
                Summary::AllValid,
                "u16 nodata={nd} must not match any sample"
            );
            assert_eq!(&out_f[..4], &[0.0, 1.0, 100.0, 65535.0]);
        }

        // F32 with unrepresentable f64 sentinel 16_777_217.0 must NOT mask 16_777_216.0f32!
        let f32_samples: [f32; 3] = [0.0, 16_777_216.0, f32::INFINITY];
        let f32_bytes: Vec<u8> = f32_samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        for nd in [16_777_217.0, 1e39, 1e-300] {
            let mut out_f = [0.0f32; LANES];
            let mut out_m = [0x00u8; LANES];
            let sum = load_band_chunk(
                RowView::Raw {
                    bytes: &f32_bytes,
                    sample_type: SampleType::Float32,
                    byte_order: ByteOrder::Little,
                    samples_per_pixel: 1,
                    band_offset: 0,
                    nodata: Some(nd),
                },
                0,
                3,
                1.0,
                0.0,
                &mut out_f,
                &mut out_m,
            );
            assert_eq!(
                sum,
                Summary::AllValid,
                "f32 nodata={nd} must not invent match"
            );
        }
    }

    #[test]
    fn discrete_palette_exact_lookup_no_clamping_or_blending() {
        let nlcd = ColorRamp::nlcd();
        assert!(nlcd.discrete);
        assert_eq!(nlcd.lut[11], [70, 107, 159, 255]); // Open Water
        assert_eq!(nlcd.lut[42], [28, 95, 44, 255]); // Evergreen Forest
        assert_eq!(nlcd.lut[51], [175, 150, 60, 255]); // Alaska Dwarf Scrub
        assert_eq!(nlcd.lut[74], [130, 186, 158, 255]); // Alaska Moss
        assert_eq!(nlcd.lut[13], [0, 0, 0, 0]); // Unmapped class stays transparent

        // Also test opaque, distinct endpoint classes (0 and 255) so clamping -1 -> 0 or 256 -> 255 fails loudly!
        let endpoints = ColorRamp::palette(&[
            (0, [1, 2, 3, 255]),
            (11, [70, 107, 159, 255]),
            (255, [250, 240, 230, 255]),
        ]);
        let mut ep_frame = Frame::new();
        let ep_vals = [0.0f32, -0.49, -0.51, -1.0, 255.0, 255.49, 255.5, 256.0];
        ep_frame.f[0].0[..ep_vals.len()].copy_from_slice(&ep_vals);
        ep_frame.s[0] = Summary::AllValid;
        let mut ep_out = vec![0xAAu8; ep_vals.len() * 4];
        ep_frame.pack_rgba8(0, ep_vals.len(), &endpoints, &mut ep_out);
        assert_eq!(&ep_out[0..4], &[1, 2, 3, 255]); // 0.0 -> class 0
        assert_eq!(&ep_out[4..8], &[1, 2, 3, 255]); // -0.49 -> rounds to 0
        assert_eq!(&ep_out[8..12], &[0, 0, 0, 0]); // -0.51 -> -1 -> invalid (NOT clamped to 0!)
        assert_eq!(&ep_out[12..16], &[0, 0, 0, 0]); // -1.0 -> invalid
        assert_eq!(&ep_out[16..20], &[250, 240, 230, 255]); // 255.0 -> class 255
        assert_eq!(&ep_out[20..24], &[250, 240, 230, 255]); // 255.49 -> rounds to 255
        assert_eq!(&ep_out[24..28], &[0, 0, 0, 0]); // 255.5 -> 256 -> invalid (NOT clamped to 255!)
        assert_eq!(&ep_out[28..32], &[0, 0, 0, 0]); // 256.0 -> invalid

        let wc = ColorRamp::worldcover();
        assert!(wc.discrete);
        assert_eq!(wc.lut[10], [0, 100, 0, 255]);
        assert_eq!(wc.lut[80], [0, 100, 200, 255]);
        assert_eq!(wc.lut[15], [0, 0, 0, 0]);

        let mut frame = Frame::new();
        let vals = [
            11.0f32,  // Open Water
            42.0,     // Evergreen Forest
            13.0,     // Unmapped -> [0,0,0,0]
            -1.0,     // Negative -> must NOT clamp to 0
            256.0,    // >255 -> must NOT clamp to 255
            f32::NAN, // NaN -> [0,0,0,0]
            f32::INFINITY,
            10.6, // rounds to 11
            -0.4, // rounds to 0 (unmapped)
            -0.6, // rounds to -1 -> out of range
        ];
        frame.f[0].0[..vals.len()].copy_from_slice(&vals);
        frame.s[0] = Summary::AllValid;

        let mut out = vec![0xAAu8; vals.len() * 4];
        frame.pack_rgba8(0, vals.len(), &nlcd, &mut out);

        assert_eq!(&out[0..4], &[70, 107, 159, 255]);
        assert_eq!(&out[4..8], &[28, 95, 44, 255]);
        assert_eq!(&out[8..12], &[0, 0, 0, 0]);
        assert_eq!(&out[12..16], &[0, 0, 0, 0]);
        assert_eq!(&out[16..20], &[0, 0, 0, 0]);
        assert_eq!(&out[20..24], &[0, 0, 0, 0]);
        assert_eq!(&out[24..28], &[0, 0, 0, 0]);
        assert_eq!(&out[28..32], &[70, 107, 159, 255]);
        assert_eq!(&out[32..36], &[0, 0, 0, 0]);
        assert_eq!(&out[36..40], &[0, 0, 0, 0]);
    }
}

#[inline]
fn read_sample_f64(bytes: &[u8], st: SampleType, bo: ByteOrder) -> f64 {
    match (st, bo) {
        (SampleType::Uint8, _) => bytes[0] as f64,
        (SampleType::Int8, _) => (bytes[0] as i8) as f64,
        (SampleType::Uint16, ByteOrder::Little) => u16::from_le_bytes([bytes[0], bytes[1]]) as f64,
        (SampleType::Uint16, ByteOrder::Big) => u16::from_be_bytes([bytes[0], bytes[1]]) as f64,
        (SampleType::Int16, ByteOrder::Little) => i16::from_le_bytes([bytes[0], bytes[1]]) as f64,
        (SampleType::Int16, ByteOrder::Big) => i16::from_be_bytes([bytes[0], bytes[1]]) as f64,
        (SampleType::Uint32, ByteOrder::Little) => {
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
        }
        (SampleType::Uint32, ByteOrder::Big) => {
            u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
        }
        (SampleType::Int32, ByteOrder::Little) => {
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
        }
        (SampleType::Int32, ByteOrder::Big) => {
            i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
        }
        (SampleType::Float32, ByteOrder::Little) => {
            f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
        }
        (SampleType::Float32, ByteOrder::Big) => {
            f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
        }
        (SampleType::Float64, ByteOrder::Little) => f64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        (SampleType::Float64, ByteOrder::Big) => f64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        _ => 0.0,
    }
}

#[cfg(test)]
mod pack_tests {
    use super::*;
    use rg_core::r32ui;

    #[test]
    fn exported_lut_and_index_match_display_bytes() {
        let mut frame = Frame::new();
        let mut values: Vec<_> = (-512..=1536).map(|i| i as f32 / 4.).collect();
        values.extend([
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::MIN,
            f32::MAX,
            -1.,
            254.,
        ]);
        for ramp in [
            ColorRamp::grayscale(-1., 254.),
            ColorRamp::ndvi(-1., 254.),
            ColorRamp::viridis(-1., 254.),
            ColorRamp::magma(-1., 254.),
        ] {
            let mut lut = [0; 1024];
            ramp.fill_lut(&mut lut);
            for chunk in values.chunks(LANES) {
                let mut packed = [0; LANES * 4];
                frame.f[0].0[..chunk.len()].copy_from_slice(chunk);
                frame.pack_rgba8(0, chunk.len(), &ramp, &mut packed);
                for (i, &v) in chunk.iter().enumerate() {
                    let idx = lut_index(v, ramp.min, 255. / (ramp.max - ramp.min));
                    assert_eq!(idx, ((v + 1.) as usize).min(255));
                    let expected = if v.is_nan() {
                        &[0; 4]
                    } else {
                        &lut[idx * 4..idx * 4 + 4]
                    };
                    assert_eq!(&packed[i * 4..i * 4 + 4], expected);
                }
            }
        }
    }

    #[test]
    fn non_camera_histogram_counts_unmasked_infinities() {
        let mut frame = Frame::new();
        frame.f[0].0[..5].copy_from_slice(&[f32::NEG_INFINITY, f32::NAN, 0., 1., f32::INFINITY]);
        frame.m[0].0[..5].copy_from_slice(&[255, 255, 0, 255, 255]);
        frame.s[0] = Summary::Mixed;
        let mut hist = Histogram::new(0., 1., 2);
        frame.accumulate_histogram(0, 5, &mut hist);
        assert_eq!((hist.valid_count, hist.invalid_count), (3, 2));
        assert_eq!(hist.bins, [1, 2]);
        assert!(hist.sum.is_nan());
    }

    #[test]
    fn histogram_subranges_match_r32ui_display_for_all_summaries_and_bin_paths() {
        let mut frame = Frame::new();
        let values = [
            f32::NAN,
            1e25,
            1.,
            f32::INFINITY,
            -1e25,
            1.,
            -0.,
            f32::NEG_INFINITY,
            f32::MIN,
            f32::MAX,
            -0.5,
            1.0,
        ];
        for i in 0..LANES {
            frame.f[0].0[i] = values[i % values.len()];
            frame.m[0].0[i] = if i % 5 == 1 { 0 } else { 255 };
        }
        for summary in [Summary::AllValid, Summary::Mixed, Summary::NoneValid] {
            frame.s[0] = summary;
            let mut packed = [0; 4 * LANES];
            frame.pack_r32ui(0, LANES, &mut packed);
            for n in [1, 64, 73, 129] {
                let mut actual = Histogram::new(-1., 1., n);
                actual.sum = -0.0;
                let mut expected = actual.clone();
                for (start, end) in [(3, 4), (4, 139), (141, 254)] {
                    frame.accumulate_histogram_range(0, start, end, &mut actual);
                    for word in packed[start * 4..end * 4].chunks_exact(4) {
                        let word = u32::from_le_bytes(word.try_into().unwrap());
                        if let Some(v) = r32ui::decode(word) {
                            expected.sum += f64::from(v);
                            expected.valid_count += 1;
                            let bin = ((v + 1.) * (n as f32 / 2.)) as usize;
                            expected.bins[bin.min(n - 1)] += 1;
                        } else {
                            expected.invalid_count += 1;
                        }
                    }
                    assert_eq!(actual.sum.to_bits(), expected.sum.to_bits());
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn r32ui_round_trips_finite_bits_and_reserves_zero_for_invalid_lanes() {
        #[repr(align(4))]
        struct Buffer([u8; 4 * LANES]);
        let mut out = Buffer([255; 4 * LANES]);
        assert_eq!(out.0.as_ptr().align_offset(4), 0);
        let mut frame = Frame::new();
        let mut bits = 42u32;
        for summary in [Summary::Mixed, Summary::AllValid, Summary::NoneValid] {
            frame.s[0] = summary;
            for _ in 0..64 {
                for i in 0..LANES {
                    bits = bits.wrapping_mul(1664525).wrapping_add(1013904223);
                    frame.f[0].0[i] = f32::from_bits(bits);
                    frame.m[0].0[i] = if i % 3 == 1 { 0 } else { 255 };
                }
                let cases = [
                    f32::NAN,
                    -0.,
                    0.,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::from_bits(0xff80_0001), // negative signaling NaN
                    4000.,
                    1234.125,
                    -1.,
                    1.,
                    -0.1765,
                    f32::from_bits(1),
                    f32::from_bits(0x807f_ffff),
                    f32::MIN_POSITIVE,
                    f32::MAX,
                    f32::MIN,
                ];
                frame.f[0].0[..cases.len()].copy_from_slice(&cases);
                frame.pack_r32ui(0, LANES, &mut out.0);
                let mut fragment = Buffer([0xa5; 4 * LANES]);
                let end = 1 + 4 * cases.len();
                frame.pack_r32ui(0, cases.len(), &mut fragment.0[1..end]);
                assert_eq!(&fragment.0[1..end], &out.0[..end - 1]);
                assert_eq!((fragment.0[0], fragment.0[end]), (0xa5, 0xa5));
                for (i, bytes) in out.0.chunks_exact(4).enumerate() {
                    let word = u32::from_le_bytes(bytes.try_into().unwrap());
                    let v = frame.f[0].0[i];
                    if v.is_finite()
                        && (summary == Summary::AllValid
                            || summary == Summary::Mixed && frame.m[0].0[i] != 0)
                    {
                        assert_eq!(r32ui::decode(word).map(f32::to_bits), Some(v.to_bits()));
                    } else {
                        assert_eq!(word, r32ui::NODATA);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod r32ui_tests;
