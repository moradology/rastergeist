//! 256-lane SIMD128 bytecode VM, 3-state validity algebra, and typed output ports.
//!
//! All hot arithmetic loops are fixed-length `[f32; LANES]` loops without relaxed-SIMD
//! so LLVM auto-vectorizes cleanly to `wasm32 +simd128` and native SIMD while remaining
//! bit-identical across platforms.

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

#[inline]
fn write_pair(out: &mut [u8], v: f32, valid: bool) {
    let pair = if valid {
        (u64::from(1f32.to_bits()) << 32) | u64::from(v.to_bits())
    } else {
        0
    };
    out.copy_from_slice(&pair.to_le_bytes());
}

/// Keep independent counters across all chunks of a strip. Folding only at the
/// strip boundary avoids a read-after-write dependency for constant-valued runs.
pub struct HistogramStrip<'a> {
    hist: &'a mut Histogram,
    local: [[u64; 128]; 4],
    inv_span: f32,
    last: usize,
}

impl<'a> HistogramStrip<'a> {
    pub fn new(hist: &'a mut Histogram) -> Self {
        let n = hist.bins.len();
        let inv_span = if hist.max > hist.min {
            n as f32 / (hist.max - hist.min)
        } else {
            0.
        };
        Self {
            hist,
            local: [[0; 128]; 4],
            inv_span,
            last: n - 1,
        }
    }

    pub fn accumulate(&mut self, frame: &Frame, reg: usize, start: usize, end: usize) {
        self.range::<false, true>(frame, reg, start, end, &mut []);
    }

    /// Legacy output histograms include unmasked infinities.
    pub fn accumulate_non_camera(&mut self, frame: &Frame, reg: usize, start: usize, end: usize) {
        self.range::<false, false>(frame, reg, start, end, &mut []);
    }

    /// Emit the entire display chunk and accumulate its sorted, disjoint visible spans.
    pub fn pack_rg32f(
        &mut self,
        frame: &Frame,
        reg: usize,
        len: usize,
        spans: impl Iterator<Item = std::ops::Range<usize>>,
        out: &mut [u8],
    ) {
        let mut written = 0;
        for span in spans {
            if written < span.start {
                frame.pack_rg32f_range(reg, written, span.start, &mut out[written * 8..span.start * 8]);
            }
            self.range::<true, true>(frame, reg, span.start, span.end, &mut out[span.start * 8..span.end * 8]);
            written = span.end;
        }
        if written < len {
            frame.pack_rg32f_range(reg, written, len, &mut out[written * 8..]);
        }
    }

    fn range<const PACK: bool, const FINITE_ONLY: bool>(
        &mut self,
        frame: &Frame,
        reg: usize,
        start: usize,
        end: usize,
        out: &mut [u8],
    ) {
        let vals = &frame.f[reg].0[start..end];
        match frame.s[reg] {
            Summary::NoneValid => {
                self.hist.invalid_count += vals.len() as u64;
                if PACK {
                    out.fill(0);
                }
            }
            Summary::AllValid => {
                let largest = vals.iter().fold(0, |m, v| m.max(v.to_bits() & 0x7fff_ffff));
                if largest < f32::INFINITY.to_bits() {
                    self.values::<false, true, PACK, FINITE_ONLY>(vals, &[], out);
                } else {
                    self.values::<false, false, PACK, FINITE_ONLY>(vals, &[], out);
                }
            }
            Summary::Mixed => {
                self.values::<true, false, PACK, FINITE_ONLY>(vals, &frame.m[reg].0[start..end], out)
            }
        }
    }

    #[inline]
    fn values<const MASKED: bool, const FINITE: bool, const PACK: bool, const FINITE_ONLY: bool>(
        &mut self,
        vals: &[f32],
        mask: &[u8],
        out: &mut [u8],
    ) {
        if self.last < 128 {
            self.count::<MASKED, FINITE, true, PACK, FINITE_ONLY>(vals, mask, out);
        } else {
            self.count::<MASKED, FINITE, false, PACK, FINITE_ONLY>(vals, mask, out);
        }
    }

    #[inline]
    fn count<const MASKED: bool, const FINITE: bool, const LOCAL: bool, const PACK: bool, const FINITE_ONLY: bool>(
        &mut self,
        vals: &[f32],
        mask: &[u8],
        out: &mut [u8],
    ) {
        let (min, scale, last) = (self.hist.min, self.inv_span, self.last);
        let index = |v: f32| {
            let t = (v - min) * scale;
            if LOCAL {
                ((t as u32).min(last as u32)) as usize
            } else {
                (t as usize).min(last)
            }
        };
        let valid_value = |v: f32| FINITE || if FINITE_ONLY { v.is_finite() } else { !v.is_nan() };
        let mut sum = self.hist.sum;
        let mut valid = 0;
        let (quads, tail) = vals.as_chunks::<4>();
        for (i, &v) in quads.iter().enumerate() {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let bins = histogram_bins4(v, min, scale, last);
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let bins = v.map(index);
            let ok: [bool; 4] = std::array::from_fn(|k| {
                valid_value(v[k]) && (!MASKED || mask[4 * i + k] != 0)
            });
            for k in 0..4 {
                // Adding -0 leaves every finite f64 unchanged, even a -0
                // accumulator. Invalid lanes thus need no data-dependent branch.
                if PACK {
                    let at = (i * 4 + k) * 8;
                    write_pair(&mut out[at..at + 8], v[k], ok[k]);
                }
                let addend = if ok[k] { v[k] } else { -0.0 };
                sum += f64::from(addend);
                let increment = u64::from(ok[k]);
                if LOCAL {
                    self.local[k][bins[k] & 127] += increment;
                } else {
                    self.hist.bins[bins[k]] += increment;
                }
                valid += increment;
            }
        }
        for (k, &v) in tail.iter().enumerate() {
            let i = 4 * quads.len() + k;
            let ok = valid_value(v) && (!MASKED || mask[i] != 0);
            if PACK {
                write_pair(&mut out[i * 8..i * 8 + 8], v, ok);
            }
            if ok {
                sum += f64::from(v);
                let bin = index(v);
                if LOCAL {
                    self.local[k][bin & 127] += 1;
                } else {
                    self.hist.bins[bin] += 1;
                }
                valid += 1;
            }
        }
        self.hist.sum = sum;
        self.hist.valid_count += valid;
        self.hist.invalid_count += vals.len() as u64 - valid;
    }
}

impl Drop for HistogramStrip<'_> {
    fn drop(&mut self) {
        if self.last < 128 {
            for (i, dst) in self.hist.bins.iter_mut().enumerate() {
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
                    let u = u_row[i];
                    let v = v_row[i];
                    if !u.is_finite() || !v.is_finite() {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                        continue;
                    }
                    // Pixel-center convention: center of pixel (ix, iy) is (ix + 0.5, iy + 0.5).
                    let fx = (u - x0) - 0.5;
                    let fy = (v - y0) - 0.5;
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

/// 256-entry RGBA8 color ramp LUT (1 KiB — stays hot in L1d).
#[derive(Debug, Clone, Copy)]
pub struct ColorRamp {
    pub min: f32,
    pub max: f32,
    pub lut: [[u8; 4]; 256],
}

/// Clamp and truncate a ramp coordinate, as used by the display packer.
#[inline]
pub fn lut_index(v: f32, min: f32, inv_span: f32) -> usize {
    ((v - min) * inv_span).clamp(0.0, 255.0) as usize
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
        Self { min, max, lut }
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
        Self { min, max, lut }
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
        Self { min, max, lut }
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
    pub fn eval_chunk(&mut self, program: &Program, inputs: &[RowView<'_>], x0: usize, len: usize) -> usize {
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
                    let (sa, sb) = (self.s[a], self.s[b]);
                    let sum = sa.and(sb);
                    if sum == Summary::NoneValid {
                        self.s[d] = Summary::NoneValid;
                        continue;
                    }
                    // Snapshot numerator/denominator into stack locals so LLVM sees non-aliasing
                    // arrays and emits WASM f32x4.div + f32x4.ne cleanly.
                    let fa = self.f[a].0;
                    let fb = self.f[b].0;
                    let mut zero_mask = [0u8; LANES];
                    for i in 0..LANES {
                        let denom = fb[i];
                        let is_nz = denom != 0.0;
                        self.f[d].0[i] = if is_nz { fa[i] / denom } else { 0.0 };
                        zero_mask[i] = (is_nz as u8).wrapping_neg();
                    }
                    // Reduce only active prefix [..len] so stale 0.0 tail lanes don't defeat AllValid!
                    let mut any_zero = 0u8;
                    for &m in &zero_mask[..len] {
                        any_zero |= !m;
                    }
                    if sum == Summary::AllValid && any_zero == 0 {
                        self.s[d] = Summary::AllValid;
                    } else {
                        match (sa, sb) {
                            (Summary::AllValid, Summary::AllValid) => {
                                self.m[d].0 = zero_mask;
                            }
                            (Summary::AllValid, Summary::Mixed) => {
                                let mb = self.m[b].0;
                                for i in 0..LANES {
                                    self.m[d].0[i] = mb[i] & zero_mask[i];
                                }
                            }
                            (Summary::Mixed, Summary::AllValid) => {
                                let ma = self.m[a].0;
                                for i in 0..LANES {
                                    self.m[d].0[i] = ma[i] & zero_mask[i];
                                }
                            }
                            _ => {
                                let ma = self.m[a].0;
                                let mb = self.m[b].0;
                                for i in 0..LANES {
                                    self.m[d].0[i] = ma[i] & mb[i] & zero_mask[i];
                                }
                            }
                        }
                        self.s[d] = Summary::from_mask(&self.m[d], len);
                    }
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
                            self.m[d].0[i] = if sa == Summary::AllValid { 0xFF } else { self.m[a].0[i] };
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
                            self.m[d].0[i] = if sa == Summary::AllValid { 0xFF } else { self.m[a].0[i] };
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
                    for i in 0..LANES {
                        let v = self.f[a].0[i];
                        self.f[d].0[i] = if v < lo {
                            lo
                        } else if v > hi {
                            hi
                        } else {
                            v
                        };
                    }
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
                        self.f[d].0[i] = if self.f[a].0[i] > self.f[b].0[i] { 1.0 } else { 0.0 };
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
                        self.f[d].0[i] = if self.f[a].0[i] < self.f[b].0[i] { 1.0 } else { 0.0 };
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
                    let (d, c, t, e) = (dst as usize, cond as usize, then_v as usize, else_v as usize);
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
                    if sc == Summary::AllValid && st == Summary::AllValid && se == Summary::AllValid {
                        self.s[d] = Summary::AllValid;
                    } else {
                        let mc_buf = if sc == Summary::Mixed { self.m[c].0 } else { [0xFF; LANES] };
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
                            let mb_buf = if sb == Summary::AllValid { [0xFF; LANES] } else { self.m[b].0 };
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
            if v.is_nan() {
                out[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            let idx = lut_index(v, ramp.min, inv_span);
            out[off..off + 4].copy_from_slice(&ramp.lut[idx]);
        }
    }

    /// Accumulate `len` pixels from `reg` into a per-unit `Histogram` partial.
    pub fn accumulate_histogram(&self, reg: usize, len: usize, hist: &mut Histogram) {
        HistogramStrip::new(hist).accumulate_non_camera(self, reg, 0, len);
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

    /// Write little-endian (value, validity) pairs. Native StripData provides f32 alignment
    /// for GPU uploads. Window fragments may use arbitrary byte storage.
    pub fn pack_rg32f(&self, reg: usize, len: usize, out: &mut [u8]) {
        self.pack_rg32f_range(reg, 0, len, out);
    }

    fn pack_rg32f_range(&self, reg: usize, start: usize, end: usize, out: &mut [u8]) {
        for (i, pair) in (start..end).zip(out[..(end - start) * 8].chunks_exact_mut(8)) {
            let v = self.f[reg].0[i];
            let valid = match self.s[reg] {
                Summary::AllValid => true,
                Summary::NoneValid => false,
                Summary::Mixed => self.m[reg].0[i] != 0,
            };
            write_pair(pair, v, valid && v.is_finite());
        }
    }

    /// Write `len` raw little-endian f32 values from `reg` into `out` (invalid pixels written as `f32::NAN`).
    pub fn pack_f32(&self, reg: usize, len: usize, out: &mut [u8]) {
        debug_assert!(out.len() >= len * 4);
        let summary = self.s[reg];
        let vals = &self.f[reg].0;
        let mask = &self.m[reg].0;
        for i in 0..len {
            let v = if summary == Summary::NoneValid || (summary == Summary::Mixed && mask[i] == 0) {
                f32::NAN
            } else {
                vals[i]
            };
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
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

fn load_band_chunk(
    view: RowView<'_>,
    x0: usize,
    len: usize,
    scale: f32,
    add_offset: f32,
    out_f: &mut [f32; LANES],
    out_m: &mut [u8; LANES],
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
                    out_f[i] = (values[idx] + add_offset) * scale;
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
                                *dst_f = if ok != 0 { ((raw as f32) + add_offset) * scale } else { 0.0 };
                                valid_cnt += ok as usize;
                            }
                            return summary_from_counts(valid_cnt, len);
                        } else {
                            for (pair, dst_f) in slice.chunks_exact(2).zip(out_f[..len].iter_mut()) {
                                let raw = u16::from_le_bytes([pair[0], pair[1]]);
                                *dst_f = ((raw as f32) + add_offset) * scale;
                            }
                            return if len > 0 { Summary::AllValid } else { Summary::NoneValid };
                        }
                    }
                    SampleType::Float32 => {
                        let base = x0 * 4;
                        let slice = &bytes[base..base + len * 4];
                        match nodata {
                            Some(nd) if nd.is_nan() => {
                                let mut valid_cnt = 0usize;
                                for ((quad, dst_f), dst_m) in slice
                                    .chunks_exact(4)
                                    .zip(out_f[..len].iter_mut())
                                    .zip(out_m[..len].iter_mut())
                                {
                                    let raw = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                                    let ok = (!raw.is_nan()) as u8;
                                    *dst_m = ok.wrapping_neg();
                                    *dst_f = if ok != 0 { (raw + add_offset) * scale } else { 0.0 };
                                    valid_cnt += ok as usize;
                                }
                                return summary_from_counts(valid_cnt, len);
                            }
                            Some(nd) if f64::from(nd as f32) == nd => {
                                let nd_f32 = nd as f32;
                                let mut valid_cnt = 0usize;
                                for ((quad, dst_f), dst_m) in slice
                                    .chunks_exact(4)
                                    .zip(out_f[..len].iter_mut())
                                    .zip(out_m[..len].iter_mut())
                                {
                                    let raw = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                                    let ok = (raw != nd_f32) as u8;
                                    *dst_m = ok.wrapping_neg();
                                    *dst_f = if ok != 0 { (raw + add_offset) * scale } else { 0.0 };
                                    valid_cnt += ok as usize;
                                }
                                return summary_from_counts(valid_cnt, len);
                            }
                            _ => {
                                // Unrepresentable f64 sentinel can never equal any f32 sample.
                                for (quad, dst_f) in slice.chunks_exact(4).zip(out_f[..len].iter_mut()) {
                                    let raw = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                                    *dst_f = (raw + add_offset) * scale;
                                }
                                return if len > 0 { Summary::AllValid } else { Summary::NoneValid };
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
                                *dst_f = if ok != 0 { ((raw as f32) + add_offset) * scale } else { 0.0 };
                                valid_cnt += ok as usize;
                            }
                            return summary_from_counts(valid_cnt, len);
                        } else {
                            for (&raw, dst_f) in slice.iter().zip(out_f[..len].iter_mut()) {
                                *dst_f = ((raw as f32) + add_offset) * scale;
                            }
                            return if len > 0 { Summary::AllValid } else { Summary::NoneValid };
                        }
                    }
                    _ => {
                        let bps = sample_type.bytes_per_sample();
                        for i in 0..len {
                            let byte_off = (x0 + i) * bps;
                            let raw_f64 = read_sample_f64(
                                &bytes[byte_off..byte_off + bps],
                                sample_type,
                                byte_order,
                            );
                            let is_nd = match nodata {
                                Some(nd) if nd.is_nan() => raw_f64.is_nan(),
                                Some(nd) => raw_f64 == nd,
                                None => false,
                            };
                            if is_nd {
                                out_f[i] = 0.0;
                                out_m[i] = 0x00;
                                any_invalid = true;
                            } else {
                                out_f[i] = ((raw_f64 as f32) + add_offset) * scale;
                                out_m[i] = 0xFF;
                                any_valid = true;
                            }
                        }
                    }
                }
            } else {
                let spp = samples_per_pixel as usize;
                let boff = band_offset as usize;
                let bps = sample_type.bytes_per_sample();
                for i in 0..len {
                    let sample_idx = (x0 + i) * spp + boff;
                    let byte_off = sample_idx * bps;
                    let raw_f64 =
                        read_sample_f64(&bytes[byte_off..byte_off + bps], sample_type, byte_order);
                    let is_nd = match nodata {
                        Some(nd) if nd.is_nan() => raw_f64.is_nan(),
                        Some(nd) => raw_f64 == nd,
                        None => false,
                    };
                    if is_nd {
                        out_f[i] = 0.0;
                        out_m[i] = 0x00;
                        any_invalid = true;
                    } else {
                        out_f[i] = ((raw_f64 as f32) + add_offset) * scale;
                        out_m[i] = 0xFF;
                        any_valid = true;
                    }
                }
            }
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
                Insn::LoadBand { dst: 0, input_idx: 0, scale: 1.0, add_offset: 0.0 }, // cond
                Insn::LoadBand { dst: 1, input_idx: 1, scale: 1.0, add_offset: 0.0 }, // then
                Insn::LoadBand { dst: 2, input_idx: 2, scale: 1.0, add_offset: 0.0 }, // else
                Insn::Select { dst: 0, cond: 0, then_v: 1, else_v: 2 },               // dst == cond!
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
                RowView::ResampledF32 { values: &cond_v, valid: &cond_m },
                RowView::ResampledF32 { values: &then_v, valid: &then_m },
                RowView::ResampledF32 { values: &else_v, valid: &else_m },
            ];
            let out = frame.eval_chunk(&prog, &inputs, 0, len);
            assert_eq!(out, 0);
            assert_eq!(frame.s[0], Summary::AllValid, "len={len}: valid zero must remain AllValid");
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
                Insn::LoadBand { dst: 0, input_idx: 0, scale: 1.0, add_offset: 0.0 },
                Insn::LoadBand { dst: 1, input_idx: 1, scale: 1.0, add_offset: 0.0 },
                Insn::LoadBand { dst: 2, input_idx: 2, scale: 1.0, add_offset: 0.0 },
                Insn::Add { dst: 0, a: 0, b: 1 },      // dst == AllValid operand!
                Insn::Coalesce { dst: 0, a: 0, b: 2 }, // Coalesce(Mixed, NoneValid)!
            ],
            output_reg: 0,
            num_regs: 3,
            num_inputs: 3,
        };
        let inputs = [
            RowView::ResampledF32 { values: &a_v, valid: &a_m },
            RowView::ResampledF32 { values: &b_v, valid: &b_m },
            RowView::ResampledF32 { values: &c_v, valid: &c_m },
        ];
        frame.eval_chunk(&prog, &inputs, 0, 16);
        assert_eq!(frame.s[0], Summary::Mixed);
        for i in 0..16 {
            if i == 3 {
                assert_eq!(frame.m[0].0[i], 0x00, "lane 3 must stay invalid (no resurrection)");
            } else {
                assert_eq!(frame.m[0].0[i], 0xFF, "lane {i} must stay valid (no stale mask)");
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
            RowView::ResampledF32 { values: &a, valid: &m },
            RowView::ResampledF32 { values: &b, valid: &m },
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
            assert_eq!(sum, Summary::AllValid, "u16 nodata={nd} must not match any sample");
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
            assert_eq!(sum, Summary::AllValid, "f32 nodata={nd} must not invent match");
        }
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
    fn histogram_subranges_match_display_for_all_summaries_and_bin_paths() {
        let mut frame = Frame::new();
        let values = [
            f32::NAN, 1e25, 1., f32::INFINITY, -1e25, 1., -0.,
            f32::NEG_INFINITY, f32::MIN, f32::MAX, -0.5, 1.0,
        ];
        for i in 0..LANES {
            frame.f[0].0[i] = values[i % values.len()];
            frame.m[0].0[i] = if i % 5 == 1 { 0 } else { 255 };
        }
        for summary in [Summary::AllValid, Summary::Mixed, Summary::NoneValid] {
            frame.s[0] = summary;
            let mut packed = [0; 8 * LANES];
            frame.pack_rg32f(0, LANES, &mut packed);
            for n in [1, 64, 73, 129] {
                let mut actual = Histogram::new(-1., 1., n);
                actual.sum = -0.0;
                let mut expected = actual.clone();
                for (start, end) in [(3, 4), (4, 139), (141, 254)] {
                    frame.accumulate_histogram_range(0, start, end, &mut actual);
                    for pair in packed[start*8..end*8].chunks_exact(8) {
                        if pair[4..] == 1.0f32.to_le_bytes() {
                            let v = f32::from_le_bytes(pair[..4].try_into().unwrap());
                            expected.sum += f64::from(v);
                            expected.valid_count += 1;
                            let bin = ((v + 1.) * (n as f32 / 2.)) as usize;
                            expected.bins[bin.min(n-1)] += 1;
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
    fn rg32f_canonical_pairs_for_arbitrary_float_bits_and_masks() {
        #[repr(align(4))]
        struct Buffer([u8; 8 * LANES]);
        let mut out = Buffer([255; 8 * LANES]);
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
                frame.f[0].0[..5].copy_from_slice(&[
                    f32::NAN,
                    -0.,
                    0.,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                ]);
                frame.pack_rg32f(0, LANES, &mut out.0);
                let mut fragment = Buffer([0; 8 * LANES]);
                frame.pack_rg32f(0, 1, &mut fragment.0[1..9]);
                assert_eq!(&fragment.0[1..9], &out.0[..8]);
                for (i, pair) in out.0.chunks_exact(8).enumerate() {
                    let v = frame.f[0].0[i];
                    if v.is_finite()
                        && (summary == Summary::AllValid
                            || summary == Summary::Mixed && frame.m[0].0[i] != 0)
                    {
                        assert_eq!(&pair[..4], &v.to_le_bytes());
                        assert_eq!(&pair[4..], &1f32.to_le_bytes());
                    } else {
                        assert_eq!(pair, [0; 8]);
                    }
                }
            }
        }
    }
}
