use rg_core::{ByteOrder, LANES, SampleType, Summary};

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

/// A borrowed run of pixels from one logical band. Selecting a plane in
/// plane-major storage yields consecutive samples; interleaved bands retain
/// their native stride. Both feed the same numeric and validity kernels.
#[derive(Clone, Copy)]
pub struct BandSamples<'a> {
    pub bytes: &'a [u8],
    pub stride: u16,
    pub plane: u16,
}
impl<'a> BandSamples<'a> {
    #[inline]
    pub fn byte_offset(self, pixel: usize, bytes_per_sample: usize) -> usize {
        (pixel * usize::from(self.stride) + usize::from(self.plane)) * bytes_per_sample
    }

    pub fn view(
        self,
        sample_type: SampleType,
        byte_order: ByteOrder,
        nodata: Option<f64>,
    ) -> RowView<'a> {
        RowView::Raw {
            bytes: self.bytes,
            sample_type,
            byte_order,
            samples_per_pixel: self.stride,
            band_offset: self.plane,
            nodata,
        }
    }
}

const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0; // 2^63
const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0; // 2^64

// A rounded f64 sentinel can accidentally match a different, valid f32 sample.
#[inline]
pub(crate) fn exact_f32(value: f64) -> Option<f32> {
    let narrowed = value as f32;
    (f64::from(narrowed) == value).then_some(narrowed)
}

#[inline]
fn exact_i64(value: f64) -> Option<i64> {
    (value.is_finite()
        && value.fract() == 0.0
        && value >= (i64::MIN as f64)
        && value < TWO_POW_63)
        .then_some(value as i64)
}

#[inline]
fn exact_u64(value: f64) -> Option<u64> {
    (value.is_finite() && value.fract() == 0.0 && value >= 0.0 && value < TWO_POW_64)
        .then_some(value as u64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SampleError {
    #[error("unsupported scalar sample type: {0:?}")]
    Unsupported(SampleType),
    #[error("sample buffer too short or offset overflow")]
    ShortBuffer,
    #[error("invalid row layout or chunk size")]
    InvalidLayout,
}

/// Numeric representation after unpacking sub-byte and 12-bit TIFF samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarSampleType {
    Uint8,
    Int8,
    Uint16,
    Int16,
    Uint32,
    Int32,
    Uint64,
    Int64,
    Float32,
    Float64,
}

impl TryFrom<SampleType> for ScalarSampleType {
    type Error = SampleError;

    fn try_from(st: SampleType) -> Result<Self, Self::Error> {
        use SampleType::*;
        Ok(match st {
            Bool | Uint1 | Uint4 | Uint8 => Self::Uint8,
            Uint12 | Uint16 => Self::Uint16,
            Int8 => Self::Int8,
            Int16 => Self::Int16,
            Uint32 => Self::Uint32,
            Int32 => Self::Int32,
            Uint64 => Self::Uint64,
            Int64 => Self::Int64,
            Float32 => Self::Float32,
            Float64 => Self::Float64,
            Float16 | CInt16 | CInt32 | CFloat32 | CFloat64 => {
                return Err(SampleError::Unsupported(st));
            }
        })
    }
}

impl BandSamples<'_> {
    /// Read a selected pixel without indexing the row until its extent is checked.
    #[inline]
    pub fn decode(self, pixel: usize, ty: SampleType, order: ByteOrder) -> Result<f64, SampleError> {
        let scalar = self.validate(ty, pixel, 1)?;
        let offset = self.byte_offset(pixel, ty.bytes_per_sample());
        Ok(read_sample_f64(&self.bytes[offset..], scalar, order))
    }

    #[inline]
    pub(crate) fn validate(
        self,
        ty: SampleType,
        x: usize,
        len: usize,
    ) -> Result<ScalarSampleType, SampleError> {
        let scalar = ScalarSampleType::try_from(ty)?;
        if self.plane >= self.stride {
            return Err(SampleError::InvalidLayout);
        }
        // Only the selected sample of the last pixel must be present.
        if len != 0 {
            let end = x
                .checked_add(len - 1)
                .and_then(|last| last.checked_mul(usize::from(self.stride)))
                .and_then(|base| base.checked_add(usize::from(self.plane) + 1))
                .and_then(|samples| samples.checked_mul(ty.bytes_per_sample()))
                .ok_or(SampleError::ShortBuffer)?;
            if end > self.bytes.len() {
                return Err(SampleError::ShortBuffer);
            }
        }
        Ok(scalar)
    }
}

pub(crate) fn load_band_chunk(
    view: RowView<'_>,
    x0: usize,
    len: usize,
    scale: f32,
    add_offset: f32,
    out_f: &mut [f32; LANES],
    out_m: &mut [u8; LANES],
) -> Result<Summary, SampleError> {
    if len > LANES {
        return Err(SampleError::InvalidLayout);
    }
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
) -> Result<Summary, SampleError> {
    let mut any_invalid = false;
    let mut any_valid = false;

    match view {
        RowView::Invalid => {
            out_f[..len].fill(0.0);
            out_m[..len].fill(0);
            return Ok(Summary::NoneValid);
        }
        RowView::ResampledF32 { values, valid } => {
            if x0
                .checked_add(len)
                .is_none_or(|end| end > values.len().min(valid.len()))
            {
                return Err(SampleError::ShortBuffer);
            }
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
            let scalar = BandSamples {
                bytes,
                stride: samples_per_pixel,
                plane: band_offset,
            }
            .validate(sample_type, x0, len)?;
            if len == 0 {
                return Ok(Summary::NoneValid);
            }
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
                            return Ok(summary_from_counts(valid_cnt, len));
                        } else {
                            for (pair, dst_f) in slice.chunks_exact(2).zip(out_f[..len].iter_mut())
                            {
                                let raw = u16::from_le_bytes([pair[0], pair[1]]);
                                *dst_f = transform(raw as f32);
                            }
                            return Ok(Summary::AllValid);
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
                                return Ok(summary_from_counts(valid_cnt, len));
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
                                return Ok(summary_from_counts(valid_cnt, len));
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
                                return Ok(Summary::AllValid);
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
                            return Ok(summary_from_counts(valid_cnt, len));
                        } else {
                            for (&raw, dst_f) in slice.iter().zip(out_f[..len].iter_mut()) {
                                *dst_f = transform(raw as f32);
                            }
                            return Ok(Summary::AllValid);
                        }
                    }
                    _ => {}
                }
            }
            return Ok(load_strided(
                view, scalar, x0, len, &transform, out_f, out_m,
            ));
        }
    }

    Ok(if !any_valid {
        Summary::NoneValid
    } else if !any_invalid {
        Summary::AllValid
    } else {
        Summary::Mixed
    })
}

#[cold]
fn load_strided(
    view: RowView<'_>,
    scalar: ScalarSampleType,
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
    match sample_type {
        SampleType::Int64 => {
            let exact_nd = nodata.and_then(exact_i64);
            for i in 0..len {
                let start = ((x0 + i) * samples_per_pixel as usize + band_offset as usize) * bps;
                let raw = read_i64(&bytes[start..start + bps], byte_order);
                let missing = exact_nd == Some(raw);
                mask[i] = u8::from(!missing).wrapping_neg();
                values[i] = if missing { 0. } else { transform(raw as f32) };
                valid += usize::from(!missing);
            }
            return summary_from_counts(valid, len);
        }
        SampleType::Uint64 => {
            let exact_nd = nodata.and_then(exact_u64);
            for i in 0..len {
                let start = ((x0 + i) * samples_per_pixel as usize + band_offset as usize) * bps;
                let raw = read_u64(&bytes[start..start + bps], byte_order);
                let missing = exact_nd == Some(raw);
                mask[i] = u8::from(!missing).wrapping_neg();
                values[i] = if missing { 0. } else { transform(raw as f32) };
                valid += usize::from(!missing);
            }
            return summary_from_counts(valid, len);
        }
        _ => {}
    }
    for i in 0..len {
        let start = ((x0 + i) * samples_per_pixel as usize + band_offset as usize) * bps;
        let raw = read_sample_f64(&bytes[start..start + bps], scalar, byte_order);
        let missing = nodata_matches(sample_type, nodata, raw);
        mask[i] = u8::from(!missing).wrapping_neg();
        values[i] = if missing { 0. } else { transform(raw as f32) };
        valid += usize::from(!missing);
    }
    summary_from_counts(valid, len)
}

#[inline]
pub(crate) fn summary_from_counts(valid_cnt: usize, len: usize) -> Summary {
    if valid_cnt == 0 {
        Summary::NoneValid
    } else if valid_cnt == len {
        Summary::AllValid
    } else {
        Summary::Mixed
    }
}

/// `raw` is the decoded source value widened to f64. Comparing in `f64` before
/// narrowing to `f32` avoids inventing rounded sentinel matches for wide types.
#[inline]
pub fn nodata_matches(_sample_type: SampleType, nodata: Option<f64>, raw: f64) -> bool {
    nodata.is_some_and(|nd| nd == raw || nd.is_nan() && raw.is_nan())
}

/// Exact sample counts and extrema for one in-image block plane. The indexer
/// checks the plane's pixel count fits u32 before feeding its samples here.
#[derive(Debug, Clone, Copy)]
pub struct RawBlockSummary {
    pub min: f64,
    pub max: f64,
    pub valid_count: u32,
    pub sentinel_count: u32,
    pub has_valid_nan: bool,
}

impl Default for RawBlockSummary {
    fn default() -> Self {
        Self {
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            valid_count: 0,
            sentinel_count: 0,
            has_valid_nan: false,
        }
    }
}

impl RawBlockSummary {
    /// Returns the validity of the raw sample under the indexed sentinel.
    pub fn record(&mut self, ty: SampleType, nodata: Option<f64>, raw: f64) -> bool {
        if nodata_matches(ty, nodata, raw) {
            self.sentinel_count += 1;
            return false;
        }
        self.valid_count += 1;
        if raw.is_nan() {
            self.has_valid_nan = true;
        } else {
            self.min = self.min.min(raw);
            self.max = self.max.max(raw);
        }
        true
    }
}

/// Whether `nodata` can equal any decoded sample of `ty` (under `nodata_matches`).
#[inline]
pub fn nodata_representable(ty: SampleType, v: f64) -> bool {
    match ty {
        SampleType::Bool | SampleType::Uint1 => v == 0.0 || v == 1.0,
        SampleType::Uint4 => v.is_finite() && v.fract() == 0.0 && (0.0..=15.0).contains(&v),
        SampleType::Uint8 => {
            v.is_finite() && v.fract() == 0.0 && (0.0..=f64::from(u8::MAX)).contains(&v)
        }
        SampleType::Int8 => {
            v.is_finite()
                && v.fract() == 0.0
                && (f64::from(i8::MIN)..=f64::from(i8::MAX)).contains(&v)
        }
        SampleType::Uint12 => v.is_finite() && v.fract() == 0.0 && (0.0..=4095.0).contains(&v),
        SampleType::Uint16 => {
            v.is_finite() && v.fract() == 0.0 && (0.0..=f64::from(u16::MAX)).contains(&v)
        }
        SampleType::Int16 => {
            v.is_finite()
                && v.fract() == 0.0
                && (f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&v)
        }
        SampleType::Uint32 => {
            v.is_finite() && v.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&v)
        }
        SampleType::Int32 => {
            v.is_finite()
                && v.fract() == 0.0
                && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&v)
        }
        SampleType::Uint64 => exact_u64(v).is_some(),
        SampleType::Int64 => exact_i64(v).is_some(),
        SampleType::Float32 => v.is_nan() || f64::from(v as f32) == v,
        SampleType::Float64 => true,
        SampleType::Float16
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::CFloat32
        | SampleType::CFloat64 => true,
    }
}

/// Recover the raw value hull before applying a different runtime sentinel.
/// A changed sentinel inside the hull can introduce invalid lanes. Counts alone
/// cannot distinguish their exact number.
#[allow(clippy::too_many_arguments)]
pub fn reconcile_nodata(
    sample_type: SampleType,
    mut min: f64,
    mut max: f64,
    mut valid: u32,
    total: u32,
    sentinels: u32,
    mut has_nan: bool,
    indexed: Option<f64>,
    runtime: Option<f64>,
) -> rg_expr::AbsVal {
    use rg_expr::{AbsVal, Validity3::*};
    if total == 0
        || valid.checked_add(sentinels) != Some(total)
        || sentinels != 0 && indexed.is_none()
    {
        return AbsVal::UNKNOWN;
    }
    let same = match (indexed, runtime) {
        (None, None) => true,
        (Some(a), Some(b)) => a == b || a.is_nan() && b.is_nan(),
        _ => false,
    };
    if valid == 0 {
        min = f64::INFINITY;
        max = f64::NEG_INFINITY;
        has_nan = false;
    } else if min.is_nan()
        || max.is_nan()
        || min > max && !(has_nan && min == f64::INFINITY && max == f64::NEG_INFINITY)
    {
        return AbsVal::UNKNOWN;
    }
    if !same && sentinels != 0 {
        if let Some(s) = indexed {
            valid += sentinels;
            if s.is_nan() {
                has_nan = true;
            } else {
                min = min.min(s);
                max = max.max(s);
            }
        }
    }
    if valid == 0 {
        return AbsVal::INVALID;
    }
    let may_match = !same
        && runtime.is_some_and(|v| {
            nodata_representable(sample_type, v)
                && ((has_nan && v.is_nan()) || (min <= v && v <= max))
        });
    AbsVal {
        validity: if valid == total && !may_match {
            AllValid
        } else {
            Mixed
        },
        lo: min as f32,
        hi: max as f32,
        nan: has_nan,
    }
}

/// Decode the first scalar sample, rejecting unsupported types and short buffers.
#[inline]
pub fn decode_sample_f64(bytes: &[u8], st: SampleType, bo: ByteOrder) -> Result<f64, SampleError> {
    let scalar = ScalarSampleType::try_from(st)?;
    if bytes.len() < st.bytes_per_sample() {
        return Err(SampleError::ShortBuffer);
    }
    Ok(read_sample_f64(bytes, scalar, bo))
}

#[inline]
fn read_u64(bytes: &[u8], bo: ByteOrder) -> u64 {
    let arr = [
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ];
    match bo {
        ByteOrder::Little => u64::from_le_bytes(arr),
        ByteOrder::Big => u64::from_be_bytes(arr),
    }
}

#[inline]
fn read_i64(bytes: &[u8], bo: ByteOrder) -> i64 {
    let arr = [
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ];
    match bo {
        ByteOrder::Little => i64::from_le_bytes(arr),
        ByteOrder::Big => i64::from_be_bytes(arr),
    }
}

#[inline]
fn read_sample_f64(bytes: &[u8], st: ScalarSampleType, bo: ByteOrder) -> f64 {
    match st {
        ScalarSampleType::Uint8 => bytes[0] as f64,
        ScalarSampleType::Int8 => (bytes[0] as i8) as f64,
        ScalarSampleType::Uint16 => match bo {
            ByteOrder::Little => u16::from_le_bytes([bytes[0], bytes[1]]) as f64,
            ByteOrder::Big => u16::from_be_bytes([bytes[0], bytes[1]]) as f64,
        },
        ScalarSampleType::Int16 => match bo {
            ByteOrder::Little => i16::from_le_bytes([bytes[0], bytes[1]]) as f64,
            ByteOrder::Big => i16::from_be_bytes([bytes[0], bytes[1]]) as f64,
        },
        ScalarSampleType::Uint32 => match bo {
            ByteOrder::Little => {
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
            }
            ByteOrder::Big => u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        },
        ScalarSampleType::Int32 => match bo {
            ByteOrder::Little => {
                i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
            }
            ByteOrder::Big => i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        },
        ScalarSampleType::Uint64 => read_u64(bytes, bo) as f64,
        ScalarSampleType::Int64 => read_i64(bytes, bo) as f64,
        ScalarSampleType::Float32 => match bo {
            ByteOrder::Little => {
                f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
            }
            ByteOrder::Big => f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        },
        ScalarSampleType::Float64 => match bo {
            ByteOrder::Little => f64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
            ByteOrder::Big => f64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_samples_fail_before_scalar_vm_or_masked_loads() {
        use SampleType::*;
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let mut frame = crate::Frame::new();
        let band = BandSamples {
            bytes: &[0; 64],
            stride: 2,
            plane: 1,
        };
        for ty in [Float16, CInt16, CInt32, CFloat32, CFloat64] {
            let err = SampleError::Unsupported(ty);
            for order in [ByteOrder::Little, ByteOrder::Big] {
                assert_eq!(decode_sample_f64(band.bytes, ty, order), Err(err));
                assert_eq!(band.decode(1, ty, order), Err(err));
                let row = band.view(ty, order, None);
                assert_eq!(frame.eval_chunk(&program, &[row], 0, 2), Err(err));
                let unsupported = (band, ty, order);
                let zeros = (band, Uint8, order);
                for (value, mask) in [(unsupported, zeros), (zeros, unsupported)] {
                    assert_eq!(
                        crate::composite::load_masked_row(
                            value,
                            mask,
                            None,
                            &mut [0.; 2],
                            &mut [0; 2]
                        ),
                        Err(err)
                    );
                }
            }
        }
    }

    #[test]
    fn scalar_and_vm_check_sample_extent_before_reading() {
        use SampleType::*;
        let program = rg_expr::Program::compile(&rg_expr::Expr::band(0)).unwrap();
        let mut frame = crate::Frame::new();
        let bytes = [0; 48];
        for ty in [
            Bool, Uint1, Uint4, Uint8, Int8, Uint12, Uint16, Int16, Uint32, Int32, Float32, Uint64,
            Int64, Float64,
        ] {
            let width = ty.bytes_per_sample();
            for order in [ByteOrder::Little, ByteOrder::Big] {
                for n in 0..width {
                    assert_eq!(
                        decode_sample_f64(&bytes[..n], ty, order),
                        Err(SampleError::ShortBuffer)
                    );
                }
                for stride in [1, 2] {
                    let end = 3 * usize::from(stride) * width;
                    let row = |n| {
                        BandSamples {
                            bytes: &bytes[..n],
                            stride,
                            plane: stride - 1,
                        }
                        .view(ty, order, None)
                    };
                    assert!(frame.eval_chunk(&program, &[row(end)], 1, 2).is_ok());
                    assert_eq!(
                        frame.eval_chunk(&program, &[row(end - 1)], 1, 2),
                        Err(SampleError::ShortBuffer)
                    );
                    assert_eq!(
                        frame.eval_chunk(&program, &[row(end)], usize::MAX, 2),
                        Err(SampleError::ShortBuffer)
                    );
                }
            }
        }
        let short = RowView::ResampledF32 {
            values: &[1.],
            valid: &[],
        };
        assert_eq!(
            frame.eval_chunk(&program, &[short], 0, 1),
            Err(SampleError::ShortBuffer)
        );
        assert_eq!(
            frame.eval_chunk(&program, &[], 0, 1),
            Err(SampleError::InvalidLayout)
        );
        assert_eq!(
            frame.eval_chunk(&program, &[short], 0, LANES + 1),
            Err(SampleError::InvalidLayout)
        );
    }

    #[test]
    fn masked_fast_path_checks_both_planes_before_writing() {
        let plane = |bytes| BandSamples { bytes, stride: 1, plane: 0 };
        let value = (plane(&[1; 8]), SampleType::Uint16, ByteOrder::Little);
        let mask = (plane(&[1; 4]), SampleType::Uint8, ByteOrder::Little);
        let mut out = [42.; 4];
        let mut valid = [42; 4];
        for shorten_mask in [false, true] {
            let (mut v, mut m) = (value, mask);
            if shorten_mask {
                m.0.bytes = &m.0.bytes[..3];
            } else {
                v.0.bytes = &v.0.bytes[..7];
            }
            assert_eq!(
                crate::composite::load_masked_row(v, m, None, &mut out, &mut valid),
                Err(SampleError::ShortBuffer)
            );
            assert_eq!(out, [42.; 4]);
            assert_eq!(valid, [42; 4]);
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
            )
            .unwrap();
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
            )
            .unwrap();
            assert_eq!(
                sum,
                Summary::AllValid,
                "f32 nodata={nd} must not invent match"
            );
        }
    }

    #[test]
    fn int64_and_uint64_decode_little_and_big_endian() {
        let i64_samples: [i64; 8] = [0, 1, -1, 42, -9999, 16_777_217, 1_000_000_000_000, i64::MIN];
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let bytes: Vec<u8> = i64_samples
                .iter()
                .flat_map(|v| match bo {
                    ByteOrder::Little => v.to_le_bytes(),
                    ByteOrder::Big => v.to_be_bytes(),
                })
                .collect();
            for (i, &expected) in i64_samples.iter().enumerate() {
                let decoded =
                    decode_sample_f64(&bytes[i * 8..(i + 1) * 8], SampleType::Int64, bo).unwrap();
                assert_eq!(decoded, expected as f64, "i64 {bo:?} lane {i}");
            }

            let mut out_f = [0.0f32; LANES];
            let mut out_m = [0x00u8; LANES];
            let sum = load_band_chunk(
                RowView::Raw {
                    bytes: &bytes,
                    sample_type: SampleType::Int64,
                    byte_order: bo,
                    samples_per_pixel: 1,
                    band_offset: 0,
                    nodata: None,
                },
                0,
                i64_samples.len(),
                1.0,
                0.0,
                &mut out_f,
                &mut out_m,
            )
            .unwrap();
            assert_eq!(sum, Summary::AllValid);
            for (i, &expected) in i64_samples.iter().enumerate() {
                assert_eq!(out_f[i], expected as f64 as f32, "i64 load {bo:?} lane {i}");
                assert_eq!(out_m[i], 0xFF);
            }
        }

        let u64_samples: [u64; 7] = [
            0,
            1,
            42,
            16_777_217,
            1_000_000_000_000,
            (1u64 << 53) - 1,
            u64::MAX,
        ];
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let bytes: Vec<u8> = u64_samples
                .iter()
                .flat_map(|v| match bo {
                    ByteOrder::Little => v.to_le_bytes(),
                    ByteOrder::Big => v.to_be_bytes(),
                })
                .collect();
            for (i, &expected) in u64_samples.iter().enumerate() {
                let decoded =
                    decode_sample_f64(&bytes[i * 8..(i + 1) * 8], SampleType::Uint64, bo).unwrap();
                assert_eq!(decoded, expected as f64, "u64 {bo:?} lane {i}");
            }

            let mut out_f = [0.0f32; LANES];
            let mut out_m = [0x00u8; LANES];
            let sum = load_band_chunk(
                RowView::Raw {
                    bytes: &bytes,
                    sample_type: SampleType::Uint64,
                    byte_order: bo,
                    samples_per_pixel: 1,
                    band_offset: 0,
                    nodata: None,
                },
                0,
                u64_samples.len(),
                1.0,
                0.0,
                &mut out_f,
                &mut out_m,
            )
            .unwrap();
            assert_eq!(sum, Summary::AllValid);
            for (i, &expected) in u64_samples.iter().enumerate() {
                assert_eq!(out_f[i], expected as f64 as f32, "u64 load {bo:?} lane {i}");
                assert_eq!(out_m[i], 0xFF);
            }
        }
    }

    #[test]
    fn int64_and_uint64_nodata_compares_in_f64_before_narrowing_to_f32() {
        // 16_777_216 and 16_777_217 both narrow to 16_777_216.0f32, and
        // 2^53 - 2 and 2^53 - 1 both narrow to 2^53 as f32, yet remain distinct in f64.
        let i64_samples: [i64; 5] = [
            -9999,
            16_777_216,
            16_777_217,
            (1i64 << 53) - 2,
            (1i64 << 53) - 1,
        ];
        let i64_bytes: Vec<u8> = i64_samples.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut out_f = [0.0f32; LANES];
        let mut out_m = [0x00u8; LANES];
        let sum = load_band_chunk(
            RowView::Raw {
                bytes: &i64_bytes,
                sample_type: SampleType::Int64,
                byte_order: ByteOrder::Little,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(16_777_216.0),
            },
            0,
            i64_samples.len(),
            1.0,
            0.0,
            &mut out_f,
            &mut out_m,
        )
        .unwrap();
        assert_eq!(sum, Summary::Mixed);
        assert_eq!(&out_m[..5], &[0xFF, 0x00, 0xFF, 0xFF, 0xFF]);
        assert_eq!(out_f[0], -9999.0);
        assert_eq!(out_f[1], 0.0);
        assert_eq!(out_f[2], 16_777_217.0f64 as f32);

        let sum = load_band_chunk(
            RowView::Raw {
                bytes: &i64_bytes,
                sample_type: SampleType::Int64,
                byte_order: ByteOrder::Little,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(((1i64 << 53) - 2) as f64),
            },
            0,
            i64_samples.len(),
            1.0,
            0.0,
            &mut out_f,
            &mut out_m,
        )
        .unwrap();
        assert_eq!(sum, Summary::Mixed);
        assert_eq!(&out_m[..5], &[0xFF, 0xFF, 0xFF, 0x00, 0xFF]);

        let u64_samples: [u64; 4] = [0, 16_777_216, 16_777_217, (1u64 << 53) - 1];
        let u64_bytes: Vec<u8> = u64_samples.iter().flat_map(|v| v.to_be_bytes()).collect();
        let sum = load_band_chunk(
            RowView::Raw {
                bytes: &u64_bytes,
                sample_type: SampleType::Uint64,
                byte_order: ByteOrder::Big,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(16_777_216.0),
            },
            0,
            u64_samples.len(),
            1.0,
            0.0,
            &mut out_f,
            &mut out_m,
        )
        .unwrap();
        assert_eq!(sum, Summary::Mixed);
        assert_eq!(&out_m[..4], &[0xFF, 0x00, 0xFF, 0xFF]);

        // Unrepresentable sentinels must never match.
        for nd in [-1.0, 0.5, f64::NAN, f64::INFINITY] {
            assert!(!nodata_representable(SampleType::Uint64, nd));
            let sum = load_band_chunk(
                RowView::Raw {
                    bytes: &u64_bytes,
                    sample_type: SampleType::Uint64,
                    byte_order: ByteOrder::Big,
                    samples_per_pixel: 1,
                    band_offset: 0,
                    nodata: Some(nd),
                },
                0,
                u64_samples.len(),
                1.0,
                0.0,
                &mut out_f,
                &mut out_m,
            )
            .unwrap();
            assert_eq!(sum, Summary::AllValid, "u64 nodata={nd}");
        }
        assert!(nodata_representable(SampleType::Uint64, 0.0));
        assert!(nodata_representable(
            SampleType::Uint64,
            18_446_744_073_709_549_568.0
        ));
        assert!(!nodata_representable(SampleType::Uint64, TWO_POW_64));
        assert!(!nodata_representable(SampleType::Uint64, u64::MAX as f64));
        assert!(nodata_representable(SampleType::Int64, i64::MIN as f64));
        assert!(nodata_representable(
            SampleType::Int64,
            9_223_372_036_854_774_784.0
        ));
        assert!(!nodata_representable(SampleType::Int64, TWO_POW_63));
        assert!(!nodata_representable(SampleType::Int64, i64::MAX as f64));
        assert!(!nodata_representable(SampleType::Int64, 0.5));
        assert!(!nodata_representable(SampleType::Int64, f64::NAN));
    }

    #[test]
    fn int64_and_uint64_nodata_exact_integer_comparison_above_2_pow_53() {
        // 9007199254740992 (2^53) and 9007199254740993 (2^53 + 1) both round to
        // 9007199254740992.0 in f64, so converting raw samples to f64 before
        // comparing would falsely mask 9007199254740993.
        let i64_samples: [i64; 4] = [
            9_007_199_254_740_992,
            9_007_199_254_740_993,
            i64::MAX - 1,
            i64::MAX,
        ];
        let i64_bytes: Vec<u8> = i64_samples.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut out_f = [0.0f32; LANES];
        let mut out_m = [0x00u8; LANES];
        let sum = load_band_chunk(
            RowView::Raw {
                bytes: &i64_bytes,
                sample_type: SampleType::Int64,
                byte_order: ByteOrder::Little,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(9_007_199_254_740_992.0),
            },
            0,
            i64_samples.len(),
            1.0,
            0.0,
            &mut out_f,
            &mut out_m,
        )
        .unwrap();
        assert_eq!(sum, Summary::Mixed);
        assert_eq!(&out_m[..4], &[0x00, 0xFF, 0xFF, 0xFF]);

        // Sentinel 2^63 (i64::MAX as f64) is outside i64's domain and must not match i64::MAX or i64::MAX - 1.
        let sum = load_band_chunk(
            RowView::Raw {
                bytes: &i64_bytes,
                sample_type: SampleType::Int64,
                byte_order: ByteOrder::Little,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(TWO_POW_63),
            },
            0,
            i64_samples.len(),
            1.0,
            0.0,
            &mut out_f,
            &mut out_m,
        )
        .unwrap();
        assert_eq!(sum, Summary::AllValid);
        assert_eq!(&out_m[..4], &[0xFF, 0xFF, 0xFF, 0xFF]);

        let u64_samples: [u64; 4] = [
            9_007_199_254_740_992,
            9_007_199_254_740_993,
            u64::MAX - 1,
            u64::MAX,
        ];
        let u64_bytes: Vec<u8> = u64_samples.iter().flat_map(|v| v.to_be_bytes()).collect();

        let sum = load_band_chunk(
            RowView::Raw {
                bytes: &u64_bytes,
                sample_type: SampleType::Uint64,
                byte_order: ByteOrder::Big,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(9_007_199_254_740_992.0),
            },
            0,
            u64_samples.len(),
            1.0,
            0.0,
            &mut out_f,
            &mut out_m,
        )
        .unwrap();
        assert_eq!(sum, Summary::Mixed);
        assert_eq!(&out_m[..4], &[0x00, 0xFF, 0xFF, 0xFF]);

        // Sentinel 2^64 (u64::MAX as f64) is outside u64's domain and must not match u64::MAX or u64::MAX - 1.
        let sum = load_band_chunk(
            RowView::Raw {
                bytes: &u64_bytes,
                sample_type: SampleType::Uint64,
                byte_order: ByteOrder::Big,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(TWO_POW_64),
            },
            0,
            u64_samples.len(),
            1.0,
            0.0,
            &mut out_f,
            &mut out_m,
        )
        .unwrap();
        assert_eq!(sum, Summary::AllValid);
        assert_eq!(&out_m[..4], &[0xFF, 0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn int64_and_uint64_band_math_norm_diff() {
        use crate::{Frame, Validity};
        use rg_expr::{Expr, Program};

        // (b1 - b0) / (b1 + b0)
        let expr = Expr::div(
            Expr::sub(Expr::band(1), Expr::band(0)),
            Expr::add(Expr::band(1), Expr::band(0)),
        );
        let program = Program::compile(&expr).unwrap();

        // Int64 (little-endian): valid small, valid large, nodata in b0, zero denominator
        let i64_b0: [i64; 4] = [100, 1_000_000_000, -9999, -50];
        let i64_b1: [i64; 4] = [300, 3_000_000_000, 500, 50];
        let b0_bytes: Vec<u8> = i64_b0.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b1_bytes: Vec<u8> = i64_b1.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut frame = Frame::new();
        let inputs = [
            RowView::Raw {
                bytes: &b0_bytes,
                sample_type: SampleType::Int64,
                byte_order: ByteOrder::Little,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(-9999.0),
            },
            RowView::Raw {
                bytes: &b1_bytes,
                sample_type: SampleType::Int64,
                byte_order: ByteOrder::Little,
                samples_per_pixel: 1,
                band_offset: 0,
                nodata: Some(-9999.0),
            },
        ];
        let out = frame.eval_chunk(&program, &inputs, 0, 4).unwrap();
        let Validity::Mixed(mask) = frame.validity(out) else {
            panic!("expected mixed validity for i64 norm_diff");
        };
        assert_eq!(&mask[..4], &[0xFF, 0xFF, 0x00, 0x00]);
        assert!((frame.f[out].0[0] - 0.5).abs() < 1e-6);
        assert!((frame.f[out].0[1] - 0.5).abs() < 1e-6);

        // Uint64 (big-endian, interleaved 2-band tile): valid small, valid large, nodata, 0/0
        let u64_pairs: [(u64, u64); 4] = [
            (200, 600),
            (2_000_000_000, 6_000_000_000),
            (9999, 500),
            (0, 0),
        ];
        let interleaved: Vec<u8> = u64_pairs
            .iter()
            .flat_map(|(a, b)| [a.to_be_bytes(), b.to_be_bytes()])
            .flatten()
            .collect();
        let inputs = [
            RowView::Raw {
                bytes: &interleaved,
                sample_type: SampleType::Uint64,
                byte_order: ByteOrder::Big,
                samples_per_pixel: 2,
                band_offset: 0,
                nodata: Some(9999.0),
            },
            RowView::Raw {
                bytes: &interleaved,
                sample_type: SampleType::Uint64,
                byte_order: ByteOrder::Big,
                samples_per_pixel: 2,
                band_offset: 1,
                nodata: Some(9999.0),
            },
        ];
        let out = frame.eval_chunk(&program, &inputs, 0, 4).unwrap();
        let Validity::Mixed(mask) = frame.validity(out) else {
            panic!("expected mixed validity for u64 norm_diff");
        };
        assert_eq!(&mask[..4], &[0xFF, 0xFF, 0x00, 0x00]);
        assert!((frame.f[out].0[0] - 0.5).abs() < 1e-6);
        assert!((frame.f[out].0[1] - 0.5).abs() < 1e-6);
    }
}
