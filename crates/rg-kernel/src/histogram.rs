use crate::{DdSketch, Frame};
use rg_core::Summary;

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

    fn range<const FINITE_ONLY: bool>(&mut self, frame: &Frame, reg: usize, start: usize, end: usize) {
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
        let valid_value = |v: f32| FINITE || if FINITE_ONLY { v.is_finite() } else { !v.is_nan() };
        let mut sum = hist.sum;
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

impl Frame {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::{LANES, r32ui};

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
            f32::NAN, 1e25, 1., f32::INFINITY, -1e25, 1., -0.,
            f32::NEG_INFINITY, f32::MIN, f32::MAX, -0.5, 1.0,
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
                    for word in packed[start*4..end*4].chunks_exact(4) {
                        let word = u32::from_le_bytes(word.try_into().unwrap());
                        if let Some(v) = r32ui::decode(word) {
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
}
