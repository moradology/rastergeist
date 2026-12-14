//! Four pixels and their VM validity bits. Finiteness is an output-port rule:
//! infinity and NaN can still participate in clamp, comparisons, and is_valid.
use super::{ByteOrder, Frame, LANES, RowView, SampleType, Summary, exact_f32};

pub(crate) mod masked;
#[cfg_attr(
    all(target_arch = "wasm32", target_feature = "simd128"),
    path = "quad/wasm.rs"
)]
#[cfg_attr(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    path = "quad/neon.rs"
)]
mod ops;
use ops::{
    M, V, add, and, div, finite, from_f32, lt, mask, mul, ne, packed_mask, select, splat,
    store_values, store_words, sub, upper_bound, validity, values,
};

#[derive(Clone, Copy)]
struct Quad {
    v: V,
    ok: M,
}

// Invalid lanes may carry arbitrary float bits until packing. Only the
// validity mask is authoritative. R32UI always writes the zero nodata word for them.
impl Quad {
    #[inline(always)]
    fn pack(self, out: &mut [u8; 16]) {
        let q = self.finite_output();
        store_words(q.v, q.ok, out);
    }

    #[inline]
    fn finite_output(self) -> Self {
        Self {
            v: self.v,
            ok: and(self.ok, finite(self.v)),
        }
    }

    fn pack_prefix(self, out: &mut [u8]) {
        if let Some(full) = out.first_chunk_mut() {
            self.pack(full);
        } else {
            let mut last = [0; 16];
            self.pack(&mut last);
            out.copy_from_slice(&last[..out.len()]);
        }
    }
}

#[inline]
fn clamp_values(v: V, lo: f32, hi: f32) -> V {
    // The VM gives the low comparison precedence, including for reversed bounds.
    select(splat(lo), upper_bound(v, splat(hi)), lt(v, splat(lo)))
}

// The VM permits destination/source register aliasing. Read both source quads
// before writing the destination, with no whole-register snapshots.
pub(super) fn frame_clamp(frame: &mut Frame, d: usize, a: usize, lo: f32, hi: f32, len: usize) {
    for i in 0..len.div_ceil(4) {
        let v = values(&frame.f[a].0.as_chunks::<4>().0[i]);
        store_values(
            clamp_values(v, lo, hi),
            &mut frame.f[d].0.as_chunks_mut::<4>().0[i],
        );
    }
}

#[inline]
fn mask_word(frame: &Frame, r: usize, i: usize) -> u32 {
    match frame.s[r] {
        Summary::AllValid => u32::MAX,
        Summary::NoneValid => 0,
        Summary::Mixed => u32::from_le_bytes(frame.m[r].0.as_chunks::<4>().0[i]),
    }
}

#[inline]
fn select_values(frame: &mut Frame, d: usize, t: usize, e: usize, i: usize, pick: M) {
    let yes = values(&frame.f[t].0.as_chunks::<4>().0[i]);
    let no = values(&frame.f[e].0.as_chunks::<4>().0[i]);
    store_values(
        select(yes, no, pick),
        &mut frame.f[d].0.as_chunks_mut::<4>().0[i],
    );
}

pub(super) fn frame_select(frame: &mut Frame, d: usize, c: usize, t: usize, e: usize, len: usize) {
    if frame.s[c] == Summary::NoneValid {
        frame.s[d] = Summary::NoneValid;
        return;
    }
    let all = [c, t, e].iter().all(|&r| frame.s[r] == Summary::AllValid);
    for i in 0..len.div_ceil(4) {
        // Capture the selector before writing: d may alias any operand.
        let pick = ne(values(&frame.f[c].0.as_chunks::<4>().0[i]), splat(0.));
        select_values(frame, d, t, e, i, pick);
        if !all {
            let bits = packed_mask(pick);
            let chosen = (bits & mask_word(frame, t, i)) | (!bits & mask_word(frame, e, i));
            frame.m[d].0.as_chunks_mut::<4>().0[i] =
                (mask_word(frame, c, i) & chosen).to_le_bytes();
        }
    }
    frame.s[d] = if all {
        Summary::AllValid
    } else {
        Summary::from_mask(&frame.m[d], len)
    };
}

/// The caller has already handled uniform left operands.
pub(super) fn frame_coalesce(frame: &mut Frame, d: usize, a: usize, b: usize, len: usize) {
    debug_assert_eq!(frame.s[a], Summary::Mixed);
    for i in 0..len.div_ceil(4) {
        let pick = validity(&frame.m[a].0.as_chunks::<4>().0[i]);
        select_values(frame, d, a, b, i, pick);
        frame.m[d].0.as_chunks_mut::<4>().0[i] =
            (packed_mask(pick) | mask_word(frame, b, i)).to_le_bytes();
    }
    frame.s[d] = Summary::from_mask(&frame.m[d], len);
}

pub(super) fn frame_div(frame: &mut Frame, d: usize, a: usize, b: usize, len: usize) {
    let sa = frame.s[a];
    let sb = frame.s[b];
    if sa.and(sb) == Summary::NoneValid {
        frame.s[d] = Summary::NoneValid;
        return;
    }
    // AllValid registers can have stale mask storage. Force their bytes on
    // without branching on either source summary inside the divide loop.
    let force_a = if sa == Summary::AllValid { u32::MAX } else { 0 };
    let force_b = if sb == Summary::AllValid { u32::MAX } else { 0 };
    let mut any = 0;
    let mut missing = 0;
    for i in 0..len.div_ceil(4) {
        let x = values(&frame.f[a].0.as_chunks::<4>().0[i]);
        let y = values(&frame.f[b].0.as_chunks::<4>().0[i]);
        let nz = ne(y, splat(0.));
        let ma = u32::from_le_bytes(frame.m[a].0.as_chunks::<4>().0[i]) | force_a;
        let mb = u32::from_le_bytes(frame.m[b].0.as_chunks::<4>().0[i]) | force_b;
        let ok = ma & mb & packed_mask(nz);
        frame.m[d].0.as_chunks_mut::<4>().0[i] = ok.to_le_bytes();
        store_values(
            select(div(x, y), splat(0.), nz),
            &mut frame.f[d].0.as_chunks_mut::<4>().0[i],
        );
        // Ignore stale bytes beyond the active prefix in the final quad.
        let active = u32::MAX >> (8 * (4 - (len - i * 4).min(4)));
        any |= ok & active;
        missing |= !ok & active;
    }
    frame.s[d] = if missing == 0 {
        Summary::AllValid
    } else if any == 0 {
        Summary::NoneValid
    } else {
        Summary::Mixed
    };
}

pub(super) fn pack_frame(frame: &Frame, reg: usize, len: usize, out: &mut [u8]) {
    assert!(len <= LANES);
    let out = &mut out[..len * 4];
    let summary = frame.s[reg];
    if summary == Summary::NoneValid {
        out.fill(0);
        return;
    }
    for ((v, m), dst) in frame.f[reg]
        .0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(frame.m[reg].0.as_chunks::<4>().0)
        .zip(out.chunks_mut(16))
    {
        Quad {
            v: values(v),
            ok: if summary == Summary::Mixed {
                validity(m)
            } else {
                mask(true)
            },
        }
        .pack_prefix(dst);
    }
}

#[derive(Clone, Copy)]
struct Band {
    input: u8,
    offset: f32,
    scale: f32,
}

mod plan;

/// A terminal expression that streams its value and validity directly to R32UI words.
pub struct R32uiPlan {
    left: Band,
    right: Option<Band>,
    formula: Formula,
}

impl Band {
    fn calibrate(self, raw: V) -> V {
        // Match the VM loader: an identity band copies its bits, so -0.0 survives.
        if self.offset == 0. && self.scale == 1. {
            raw
        } else {
            mul(add(raw, splat(self.offset)), splat(self.scale))
        }
    }
}

enum Samples<'a> {
    F32(&'a [u8]),
    U16(&'a [u8]),
    U8(&'a [u8]),
    Resampled(&'a [f32], &'a [u8]),
}

struct Source<'a> {
    samples: Samples<'a>,
    band: Band,
    sentinel: f32,
}

impl<'a> Source<'a> {
    #[inline(never)]
    fn bind(view: RowView<'a>, band: Band, x: usize, len: usize) -> Option<Self> {
        let end = x.checked_add(len)?;
        let (samples, nodata) = match view {
            RowView::ResampledF32 { values, valid } => (
                Samples::Resampled(values.get(x..end)?, valid.get(x..end)?),
                None,
            ),
            RowView::Raw {
                bytes,
                sample_type,
                byte_order: ByteOrder::Little,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata,
            } => {
                let stride = sample_type.bytes_per_sample();
                let bytes = bytes.get(x.checked_mul(stride)?..end.checked_mul(stride)?)?;
                let samples = match sample_type {
                    SampleType::Float32 => Samples::F32(bytes),
                    SampleType::Uint16 => Samples::U16(bytes),
                    SampleType::Uint8 => Samples::U8(bytes),
                    _ => return None,
                };
                (samples, nodata)
            }
            _ => return None,
        };
        // A raw NaN propagates through all terminal formulas and is rejected
        // at packing. Other nodata values must match the uncalibrated sample.
        Some(Self {
            samples,
            band,
            sentinel: nodata.and_then(exact_f32).unwrap_or(f32::NAN),
        })
    }

    #[inline(never)]
    fn quad(&self, i: usize) -> Quad {
        let raw = match self.samples {
            Samples::F32(src) => from_f32(&block(src, i)),
            Samples::U8(src) => values(&block(src, i).map(f32::from)),
            Samples::U16(src) => ops::from_four_u16(&block(src, i)),
            Samples::Resampled(v, m) => {
                return Quad {
                    v: self.band.calibrate(values(&block(v, i))),
                    ok: validity(&block(m, i)),
                };
            }
        };
        Quad {
            v: self.band.calibrate(raw),
            ok: ne(raw, splat(self.sentinel)),
        }
    }
}

// Only the final vector may be short. Pad it without reading past the bound row.
#[inline]
fn block<T: Copy + Default, const N: usize>(src: &[T], i: usize) -> [T; N] {
    let (full, tail) = src.as_chunks::<N>();
    if let Some(chunk) = full.get(i) {
        return *chunk;
    }
    debug_assert_eq!(i, full.len());
    let mut last = [T::default(); N];
    last[..tail.len()].copy_from_slice(tail);
    last
}

/// Result of [`R32uiPlan::write_row`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum WriteRowOutcome {
    Written,
    /// Nothing was written: an active input needs the general VM loader.
    FallbackToVm,
}

impl R32uiPlan {
    /// Returns [`WriteRowOutcome::FallbackToVm`] before writing if an active input
    /// needs the general VM loader.
    pub fn write_row(&self, inputs: &[RowView<'_>], x: usize, out: &mut [u8]) -> WriteRowOutcome {
        assert_eq!(out.len() % 4, 0);
        let len = out.len() / 4;
        let left = inputs[self.left.input as usize];
        let right = self.right.map(|band| (inputs[band.input as usize], band));
        if matches!(left, RowView::Invalid) || matches!(right, Some((RowView::Invalid, _))) {
            out.fill(0);
            return WriteRowOutcome::Written;
        }
        let Some(left) = Source::bind(left, self.left, x, len) else {
            return WriteRowOutcome::FallbackToVm;
        };
        let right = match right {
            Some((v, b)) => {
                let Some(r) = Source::bind(v, b, x, len) else {
                    return WriteRowOutcome::FallbackToVm;
                };
                Some(r)
            }
            None => None,
        };

        let done = match (&left.samples, &right) {
            (Samples::F32(bytes), None)
                if self.left.offset.to_bits() == 0
                    && self.left.scale == 1.
                    && self.formula.weights[0] == 1.
                    && self.formula.bias.to_bits() == (-0.0f32).to_bits()
                    && self.formula.bounds.is_none_or(finite_ordered) =>
            {
                let (blocks, _) = out.as_chunks_mut::<32>();
                write_f32_identity(
                    bytes.as_chunks::<32>().0,
                    blocks,
                    left.sentinel,
                    self.formula.bounds,
                );
                blocks.len() * 8
            }
            (
                Samples::U16(l),
                Some(Source {
                    samples: Samples::U16(r),
                    band,
                    sentinel,
                }),
            ) => {
                let (blocks, _) = out.as_chunks_mut::<16>();
                write_u16_pairs(
                    l.as_chunks::<8>().0,
                    r.as_chunks::<8>().0,
                    blocks,
                    [self.left, *band],
                    [splat(left.sentinel), splat(*sentinel)],
                    &self.formula,
                );
                blocks.len() * 4
            }
            _ => 0,
        };

        for (i, dst) in out[done * 4..].chunks_mut(16).enumerate() {
            let i = done / 4 + i;
            let l = left.quad(i);
            // A missing second term contributes -0, the additive identity for
            // both signs of zero. This keeps one kernel for every input pairing.
            let r = right.as_ref().map_or(
                Quad {
                    v: splat(-0.),
                    ok: mask(true),
                },
                |row| row.quad(i),
            );
            self.formula
                .evaluate(l.v, r.v, and(l.ok, r.ok))
                .pack_prefix(dst);
        }
        WriteRowOutcome::Written
    }
}

/// The weighted sum feeds either the output or the denominator of a scaled difference.
struct Formula {
    weights: [f32; 2],
    bias: f32,
    numerator_scale: Option<f32>,
    bounds: Option<(f32, f32)>,
}

impl Formula {
    #[inline]
    fn evaluate(&self, l: V, r: V, mut ok: M) -> Quad {
        let sum = add(
            add(
                mul(l, splat(self.weights[0])),
                mul(r, splat(self.weights[1])),
            ),
            splat(self.bias),
        );
        let v = if let Some(k) = self.numerator_scale {
            // An unclamped zero-denominator quotient is already rejected by pack.
            if self.bounds.is_some() {
                ok = and(ok, ne(sum, splat(0.)));
            }
            div(mul(sub(l, r), splat(k)), sum)
        } else {
            sum
        };
        Quad {
            v: self.bounds.map_or(v, |(lo, hi)| clamp_values(v, lo, hi)),
            ok,
        }
    }
}

#[inline(never)]
fn write_u16_pairs(
    left: &[[u8; 8]],
    right: &[[u8; 8]],
    blocks: &mut [[u8; 16]],
    bands: [Band; 2],
    sentinel: [V; 2],
    formula: &Formula,
) {
    // With unit scales, calibration is just the offset addition. Keep the two
    // original additions before the quotient so their f32 rounding is preserved.
    if bands.iter().all(|b| b.scale == 1.)
        && formula.weights == [1., 1.]
        && formula.bias.to_bits() == (-0.0f32).to_bits()
        && formula.numerator_scale == Some(1.)
    {
        let offsets = bands.map(|b| splat(b.offset));
        let ndvi = |l, r| {
            let (l, r) = (add(l, offsets[0]), add(r, offsets[1]));
            let den = add(l, r);
            (div(sub(l, r), den), den)
        };
        match formula.bounds {
            None => {
                return write_pairs(left, right, blocks, sentinel, |l, r, ok| {
                    Quad {
                        v: ndvi(l, r).0,
                        ok,
                    }
                    .finite_output()
                });
            }
            // Finite sums and differences can produce NaN only at a zero
            // denominator. A finite ordered clamp absorbs either infinity.
            Some((lo, hi))
                if finite_ordered((lo, hi))
                    && bands.iter().all(|b| b.offset.abs() <= f32::MAX / 4.) =>
            {
                return write_pairs(left, right, blocks, sentinel, |l, r, ok| {
                    let (v, den) = ndvi(l, r);
                    Quad {
                        v: ordered_clamp(v, lo, hi),
                        ok: and(ok, ne(den, splat(0.))),
                    }
                });
            }
            _ => {}
        }
    }

    write_pairs(left, right, blocks, sentinel, |l, r, ok| {
        formula
            .evaluate(bands[0].calibrate(l), bands[1].calibrate(r), ok)
            .finite_output()
    });
}

#[inline(always)]
fn write_pairs(
    left: &[[u8; 8]],
    right: &[[u8; 8]],
    blocks: &mut [[u8; 16]],
    sentinel: [V; 2],
    evaluate: impl Fn(V, V, M) -> Quad,
) {
    for ((l, r), dst) in left.iter().zip(right).zip(blocks) {
        let l = ops::from_four_u16(l);
        let r = ops::from_four_u16(r);
        let ok = and(ne(l, sentinel[0]), ne(r, sentinel[1]));
        let q = evaluate(l, r, ok);
        store_words(q.v, q.ok, dst);
    }
}

#[inline(never)]
fn write_f32_identity(
    rows: &[[u8; 32]],
    blocks: &mut [[u8; 32]],
    sentinel: f32,
    bounds: Option<(f32, f32)>,
) {
    let nd = splat(sentinel);
    match bounds {
        // R32UI is bit-exact, so the identity copy keeps -0.0 like the VM.
        None if sentinel.is_nan() => write_f32_blocks(rows, blocks, |raw| Quad {
            v: raw,
            ok: finite(raw),
        }),
        None => write_f32_blocks(rows, blocks, |raw| Quad {
            v: raw,
            ok: and(ne(raw, nd), finite(raw)),
        }),
        // Finite ordered bounds map both infinities to a valid endpoint.
        // NaN is the only nonfinite input that remains nonfinite.
        Some((lo, hi)) => write_f32_blocks(rows, blocks, |raw| Quad {
            v: ordered_clamp(raw, lo, hi),
            ok: and(ne(raw, nd), ops::eq(raw, raw)),
        }),
    }
}

#[inline]
fn finite_ordered((lo, hi): (f32, f32)) -> bool {
    lo.is_finite() && hi.is_finite() && lo <= hi
}

#[inline]
fn ordered_clamp(v: V, lo: f32, hi: f32) -> V {
    // Pseudo-min/max preserve the first operand on ties and unordered lanes.
    upper_bound(ops::lower_bound(v, splat(lo)), splat(hi))
}

#[inline(always)]
fn write_f32_blocks(rows: &[[u8; 32]], blocks: &mut [[u8; 32]], evaluate: impl Fn(V) -> Quad) {
    for (src, dst) in rows.iter().zip(blocks) {
        for (src, dst) in src
            .as_chunks::<16>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<16>().0)
        {
            let q = evaluate(from_f32(src));
            store_words(q.v, q.ok, dst);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod composite;
