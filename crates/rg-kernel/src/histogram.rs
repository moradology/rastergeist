use crate::sketch::SketchWriter;
use crate::{DdSketch, Frame};
use crate::Validity;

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

/// Independent per-lane counters for histograms of at most `LOCAL_BINS` bins.
const LOCAL_BINS: usize = 128;
type LocalBins = [[u64; LOCAL_BINS]; 4];

/// Where fixed-bin counts land while a strip is open.
// `Local` stays inline: boxing it would allocate per strip.
#[allow(clippy::large_enum_variant)]
enum Bins<'a> {
    /// Folded into `hist.bins` by [`HistogramStrip::finish`].
    Local {
        hist: &'a mut Histogram,
        lanes: LocalBins,
    },
    Direct(&'a mut Histogram),
}

enum Target<'a> {
    Bins(Bins<'a>),
    Sketch(SketchWriter<'a>),
    Both(Bins<'a>, SketchWriter<'a>),
}

#[derive(Clone, Copy)]
struct Binning {
    min: f32,
    scale: f32,
    last: usize,
}

trait Counters {
    /// Bin indices fit in 32 bits.
    const NARROW: bool;
    fn add(&mut self, lane: usize, bin: usize, n: u64);
}

impl Counters for LocalBins {
    const NARROW: bool = true;
    #[inline(always)]
    fn add(&mut self, lane: usize, bin: usize, n: u64) {
        self[lane][bin & (LOCAL_BINS - 1)] += n;
    }
}

impl Counters for [u64] {
    const NARROW: bool = false;
    #[inline(always)]
    fn add(&mut self, _lane: usize, bin: usize, n: u64) {
        self[bin] += n;
    }
}

impl<'a> Bins<'a> {
    #[inline]
    fn new(hist: &'a mut Histogram) -> Self {
        if hist.bins.len() <= LOCAL_BINS {
            Self::Local {
                hist,
                lanes: [[0; LOCAL_BINS]; 4],
            }
        } else {
            Self::Direct(hist)
        }
    }

    fn hist(&mut self) -> &mut Histogram {
        match self {
            Self::Local { hist, .. } | Self::Direct(hist) => hist,
        }
    }

    #[inline]
    fn count<const MASKED: bool, const FINITE: bool, const FINITE_ONLY: bool>(
        &mut self,
        vals: &[f32],
        mask: &[u8],
        binning: Binning,
        sketch: Option<&mut SketchWriter<'_>>,
    ) {
        let valid = match self {
            Self::Local { hist, lanes } => count::<MASKED, FINITE, FINITE_ONLY, _>(
                vals,
                mask,
                binning,
                lanes,
                &mut hist.sum,
                sketch,
            ),
            Self::Direct(hist) => count::<MASKED, FINITE, FINITE_ONLY, _>(
                vals,
                mask,
                binning,
                hist.bins.as_mut_slice(),
                &mut hist.sum,
                sketch,
            ),
        };
        let hist = self.hist();
        hist.valid_count += valid;
        hist.invalid_count += vals.len() as u64 - valid;
    }
}

/// Scatter one run into `counters`, `sum` and the optional sketch. Returns the
/// number of lanes the fixed bins accepted.
#[inline]
fn count<const MASKED: bool, const FINITE: bool, const FINITE_ONLY: bool, C: Counters + ?Sized>(
    vals: &[f32],
    mask: &[u8],
    Binning { min, scale, last }: Binning,
    counters: &mut C,
    sum: &mut f64,
    mut sketch: Option<&mut SketchWriter<'_>>,
) -> u64 {
    let index = |v: f32| {
        let t = (v - min) * scale;
        if C::NARROW {
            ((t as u32).min(last as u32)) as usize
        } else {
            (t as usize).min(last)
        }
    };
    let valid_value = |v: f32| FINITE || if FINITE_ONLY { v.is_finite() } else { !v.is_nan() };
    let mut total = *sum;
    let mut valid = 0;
    let (quads, tail) = vals.as_chunks::<4>();
    for (i, &v) in quads.iter().enumerate() {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let bins = histogram_bins4(v, min, scale, last);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let bins = v.map(index);
        if FINITE && !MASKED {
            for k in 0..4 {
                if let Some(sketch) = &mut sketch {
                    sketch.record::<true>(v[k]);
                }
                total += f64::from(v[k]);
                counters.add(k, bins[k], 1);
            }
            valid += 4;
            continue;
        }
        let ok: [bool; 4] =
            std::array::from_fn(|k| valid_value(v[k]) && (!MASKED || mask[4 * i + k] != 0));
        for k in 0..4 {
            // Adding -0 leaves every finite f64 unchanged, even a -0
            // accumulator. Invalid lanes thus need no data-dependent branch.
            if ok[k]
                && let Some(sketch) = &mut sketch
            {
                sketch.record::<FINITE_ONLY>(v[k]);
            }
            let addend = if ok[k] { v[k] } else { -0.0 };
            total += f64::from(addend);
            let increment = u64::from(ok[k]);
            counters.add(k, bins[k], increment);
            valid += increment;
        }
    }
    for (k, &v) in tail.iter().enumerate() {
        let i = 4 * quads.len() + k;
        let ok = valid_value(v) && (!MASKED || mask[i] != 0);
        if ok {
            if let Some(sketch) = &mut sketch {
                sketch.record::<FINITE_ONLY>(v);
            }
            total += f64::from(v);
            counters.add(k, index(v), 1);
            valid += 1;
        }
    }
    *sum = total;
    if let Some(sketch) = sketch {
        sketch.add_invalid(vals.len() as u64 - valid);
    }
    valid
}

/// Keep independent counters across all chunks of a strip. Folding only at the
/// strip boundary avoids a read-after-write dependency for constant-valued runs.
///
/// Call [`finish`](Self::finish) to publish the bins and sketch moments.
#[must_use = "a strip publishes its counts only through `finish`"]
pub struct HistogramStrip<'a> {
    target: Target<'a>,
    binning: Binning,
    finished: bool,
}

impl<'a> HistogramStrip<'a> {
    #[inline]
    pub fn new(hist: &'a mut Histogram) -> Self {
        let binning = Self::binning(Some(hist));
        Self::build(Target::Bins(Bins::new(hist)), binning)
    }

    #[inline]
    pub fn with_sketch(sketch: &'a mut DdSketch, hist: Option<&'a mut Histogram>) -> Self {
        let binning = Self::binning(hist.as_deref());
        let sketch = SketchWriter::new(sketch);
        let target = match hist {
            Some(hist) => Target::Both(Bins::new(hist), sketch),
            None => Target::Sketch(sketch),
        };
        Self::build(target, binning)
    }

    fn binning(hist: Option<&Histogram>) -> Binning {
        let (min, max, n) = hist.map_or((0., 0., 1), |h| (h.min, h.max, h.bins.len()));
        Binning {
            min,
            scale: if max > min {
                n as f32 / (max - min)
            } else {
                0.
            },
            last: n - 1,
        }
    }

    #[inline]
    fn build(target: Target<'a>, binning: Binning) -> Self {
        Self {
            target,
            binning,
            finished: false,
        }
    }

    /// Fold local bins into the histogram and finalize the sketch moments.
    #[inline]
    pub fn finish(mut self) {
        self.finished = true;
        if let Target::Bins(Bins::Local { hist, lanes })
        | Target::Both(Bins::Local { hist, lanes }, _) = &mut self.target
        {
            for (i, dst) in hist.bins.iter_mut().enumerate() {
                *dst += lanes.iter().map(|lane| lane[i]).sum::<u64>();
            }
        }
        // Dropping `self` drops any `SketchWriter`, which finalizes the moments.
    }

    pub fn accumulate(&mut self, frame: &Frame, reg: usize, start: usize, end: usize) {
        self.range::<true>(frame, reg, start, end);
    }

    /// Count displayed R32UI words of a resident native tile (the host's
    /// texture mirror). Encoded nodata decodes to +infinity and follows the
    /// camera's finite-only validity, exactly as the evaluated strip would.
    pub fn accumulate_r32ui(&mut self, words: &[u32]) {
        self.decode_r32ui(words, |word| word);
    }

    /// Count little-endian R32UI pixels, including unaligned display slices.
    pub fn accumulate_r32ui_bytes(&mut self, bytes: &[u8]) {
        let (words, tail) = bytes.as_chunks::<4>();
        assert!(tail.is_empty(), "incomplete R32UI pixel");
        self.decode_r32ui(words, u32::from_le_bytes);
    }

    fn decode_r32ui<T: Copy>(&mut self, words: &[T], decode: impl Fn(T) -> u32) {
        let mut values = [0f32; 256];
        for chunk in words.chunks(values.len()) {
            let mut largest = 0u32;
            for (dst, &word) in values.iter_mut().zip(chunk) {
                let bits = decode(word) ^ rg_core::r32ui::XOR_MASK;
                largest = largest.max(bits & 0x7fff_ffff);
                *dst = f32::from_bits(bits);
            }
            if largest < f32::INFINITY.to_bits() {
                self.values::<false, true, true>(&values[..chunk.len()], &[]);
            } else {
                self.values::<false, false, true>(&values[..chunk.len()], &[]);
            }
        }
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
        match frame.validity(reg) {
            Validity::None => self.add_invalid(vals.len() as u64),
            Validity::All => {
                let largest = vals.iter().fold(0, |m, v| m.max(v.to_bits() & 0x7fff_ffff));
                if largest < f32::INFINITY.to_bits() {
                    self.values::<false, true, FINITE_ONLY>(vals, &[]);
                } else {
                    self.values::<false, false, FINITE_ONLY>(vals, &[]);
                }
            }
            Validity::Mixed(mask) => {
                self.values::<true, false, FINITE_ONLY>(vals, &mask[start..end])
            }
        }
    }

    fn add_invalid(&mut self, n: u64) {
        match &mut self.target {
            Target::Bins(bins) => bins.hist().invalid_count += n,
            Target::Sketch(sketch) => sketch.add_invalid(n),
            Target::Both(bins, sketch) => {
                bins.hist().invalid_count += n;
                sketch.add_invalid(n);
            }
        }
    }

    #[inline]
    fn values<const MASKED: bool, const FINITE: bool, const FINITE_ONLY: bool>(
        &mut self,
        vals: &[f32],
        mask: &[u8],
    ) {
        let binning = self.binning;
        match &mut self.target {
            Target::Bins(bins) => {
                bins.count::<MASKED, FINITE, FINITE_ONLY>(vals, mask, binning, None);
            }
            Target::Both(bins, sketch) => {
                bins.count::<MASKED, FINITE, FINITE_ONLY>(vals, mask, binning, Some(sketch));
            }
            Target::Sketch(sketch) => {
                for (i, &v) in vals.iter().enumerate() {
                    if (FINITE || v.is_finite()) && (!MASKED || mask[i] != 0) {
                        sketch.record::<true>(v);
                    } else {
                        sketch.add_invalid(1);
                    }
                }
            }
        }
    }
}

impl Drop for HistogramStrip<'_> {
    fn drop(&mut self) {
        debug_assert!(
            self.finished || std::thread::panicking(),
            "HistogramStrip dropped without finish()"
        );
    }
}

impl Frame {
    /// Accumulate `len` pixels from `reg` into a per-unit `Histogram` partial.
    pub fn accumulate_histogram(&self, reg: usize, len: usize, hist: &mut Histogram) {
        let mut strip = HistogramStrip::new(hist);
        strip.accumulate_non_camera(self, reg, 0, len);
        strip.finish();
    }

    /// Accumulate finite camera lanes into a sketch and optional exact fixed bins.
    pub fn accumulate_sketch(
        &self,
        reg: usize,
        len: usize,
        sketch: &mut DdSketch,
        hist: Option<&mut Histogram>,
    ) {
        let mut strip = HistogramStrip::with_sketch(sketch, hist);
        strip.accumulate(self, reg, 0, len);
        strip.finish();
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
        strip.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::{LANES, Summary, r32ui};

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

    #[test]
    fn finish_publishes_bins_and_moments_for_every_target() {
        let mut frame = Frame::new();
        for i in 0..LANES {
            frame.f[0].0[i] = (i % 7) as f32;
        }
        for n in [1, LOCAL_BINS, LOCAL_BINS + 1] {
            let mut reference = DdSketch::new();
            frame.f[0].0.iter().for_each(|&v| reference.add(v));

            let mut bins_only = Histogram::new(0., 7., n);
            let mut strip = HistogramStrip::new(&mut bins_only);
            // Several chunks must fold exactly once.
            strip.accumulate(&frame, 0, 0, 100);
            strip.accumulate(&frame, 0, 100, LANES);
            strip.finish();
            assert_eq!(bins_only.bins.iter().sum::<u64>(), LANES as u64);

            let mut sketch_only = DdSketch::new();
            let mut strip = HistogramStrip::with_sketch(&mut sketch_only, None);
            strip.accumulate(&frame, 0, 0, 100);
            strip.accumulate(&frame, 0, 100, LANES);
            strip.finish();
            assert_eq!(sketch_only, reference);

            let mut both_hist = Histogram::new(0., 7., n);
            let mut both_sketch = DdSketch::new();
            let mut strip = HistogramStrip::with_sketch(&mut both_sketch, Some(&mut both_hist));
            strip.accumulate(&frame, 0, 0, 100);
            strip.accumulate(&frame, 0, 100, LANES);
            strip.finish();
            assert_eq!(both_sketch, reference);
            assert_eq!(both_hist, bins_only);
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "dropped without finish")]
    fn dropping_an_unfinished_strip_is_a_debug_error() {
        let mut hist = Histogram::new(0., 1., 1);
        drop(HistogramStrip::new(&mut hist));
    }

    #[test]
    fn fused_r32ui_bytes_analytics_match_vm_bit_for_bit() {
        use crate::{R32uiPlan, RowView, WriteRowOutcome};
        use rg_core::{ByteOrder, SampleType};
        use rg_expr::{Expr, Program};

        let w = 257usize;
        let mut red = Vec::with_capacity(w * 2);
        let mut nir = Vec::with_capacity(w * 2);
        for x in 0..w {
            let (r, n): (u16, u16) = match x % 11 {
                0 => (0, 0),
                1 => (0, 500),
                2 => (500, 0),
                3 => (1000, 1000),
                4 => (4000, 1200),
                5 => (1200, 4000),
                _ => (((x * 37) % 6000 + 1) as u16, ((x * 53) % 6000 + 1) as u16),
            };
            red.extend_from_slice(&r.to_le_bytes());
            nir.extend_from_slice(&n.to_le_bytes());
        }
        let views = [
            RowView::Raw {
                bytes: &red,
                sample_type: SampleType::Uint16,
                byte_order: ByteOrder::Little,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(0.0),
            },
            RowView::Raw {
                bytes: &nir,
                sample_type: SampleType::Uint16,
                byte_order: ByteOrder::Little,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(0.0),
            },
        ];
        let prog = Program::compile(&Expr::norm_diff(Expr::band(1), Expr::band(0))).unwrap();
        let plan = R32uiPlan::compile(&prog).unwrap();
        let spans = [3..19, 25..256, 256..257];

        // Reference: VM + pack_r32ui + accumulate
        let mut frame = Frame::new();
        let mut vm_out = vec![0u8; w * 4];
        let mut vm_hist = Histogram::new(-1.0, 1.0, 128);
        let mut vm_sketch = DdSketch::new();
        {
            let mut strip = HistogramStrip::with_sketch(&mut vm_sketch, Some(&mut vm_hist));
            let mut x = 0;
            while x < w {
                let end = (x + LANES).min(w);
                let len = end - x;
                let reg = frame.eval_chunk(&prog, &views, x, len).unwrap();
                let chunk_spans = spans
                    .iter()
                    .filter(|s| s.end > x && s.start < end)
                    .map(|s| s.start.saturating_sub(x)..s.end.min(end) - x);
                strip.pack_r32ui(&frame, reg, len, chunk_spans, &mut vm_out[x * 4..end * 4]);
                x = end;
            }
            strip.finish();
        }

        // Fused: R32uiPlan::write_row + accumulate_r32ui_bytes
        let mut fused_out = vec![0u8; w * 4];
        let mut fused_hist = Histogram::new(-1.0, 1.0, 128);
        let mut fused_sketch = DdSketch::new();
        {
            let mut strip = HistogramStrip::with_sketch(&mut fused_sketch, Some(&mut fused_hist));
            assert_eq!(
                plan.write_row(&views, 0, &mut fused_out),
                WriteRowOutcome::Written
            );
            for span in &spans {
                strip.accumulate_r32ui_bytes(&fused_out[span.start * 4..span.end * 4]);
            }
            strip.finish();
        }

        assert_eq!(fused_out, vm_out);
        assert_eq!(fused_hist, vm_hist);
        assert_eq!(fused_hist.sum.to_bits(), vm_hist.sum.to_bits());
        assert_eq!(fused_sketch, vm_sketch);
        assert_eq!(fused_sketch.min_val.to_bits(), vm_sketch.min_val.to_bits());
        assert_eq!(fused_sketch.max_val.to_bits(), vm_sketch.max_val.to_bits());
        assert_eq!(fused_sketch.mean().to_bits(), vm_sketch.mean().to_bits());
        assert_eq!(fused_sketch.m2().to_bits(), vm_sketch.m2().to_bits());
    }
}
