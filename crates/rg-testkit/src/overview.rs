//! 2× overview averaging, from cogzilla-tiff 0.15's `downsample_2x_raw` (MIT).
//!
//! Each overview pixel is the area-weighted mean of the source pixels it covers, skipping
//! nodata, NaN and pixels whose alpha is not positive. Integer means round to nearest with
//! ties away from zero. The alpha band itself keeps its largest positive value.

use crate::geotiff::GeoTiffSample;

/// Nodata in the sample type's own representation, for exact comparisons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum OverviewNodata {
    None,
    Nan,
    Int(i128),
    Float(f64),
}

impl OverviewNodata {
    pub(crate) fn parse(sample: GeoTiffSample, nodata: Option<&str>) -> Self {
        let Some(text) = nodata.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::None;
        };
        if text.eq_ignore_ascii_case("nan") {
            return if sample.is_float() {
                Self::Nan
            } else {
                Self::None
            };
        }
        let float = text.parse::<f64>().ok();
        let range = match sample {
            GeoTiffSample::U8 => Some((0, i128::from(u8::MAX))),
            GeoTiffSample::U16 => Some((0, i128::from(u16::MAX))),
            GeoTiffSample::U32 => Some((0, i128::from(u32::MAX))),
            GeoTiffSample::U64 => Some((0, i128::from(u64::MAX))),
            GeoTiffSample::I8 => Some((i128::from(i8::MIN), i128::from(i8::MAX))),
            GeoTiffSample::I16 => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
            GeoTiffSample::I32 => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
            GeoTiffSample::I64 => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
            GeoTiffSample::F32 | GeoTiffSample::F64 => None,
        };
        if let Some((lo, hi)) = range {
            // Integer text first, then an integral float such as "-9999.0".
            let exact = text.parse::<i128>().ok().or_else(|| {
                float
                    .filter(|f| f.is_finite() && f.fract() == 0.0 && f.abs() < 2f64.powi(64))
                    .map(|f| f as i128)
            });
            return exact
                .filter(|v| (lo..=hi).contains(v))
                .map_or(Self::None, Self::Int);
        }
        let value = match sample {
            GeoTiffSample::F32 => text
                .parse::<f32>()
                .ok()
                .map(f64::from)
                .or_else(|| float.map(|v| f64::from(v as f32))),
            _ => float,
        };
        match value {
            Some(v) if v.is_nan() => Self::Nan,
            Some(v) => Self::Float(v),
            None => Self::None,
        }
    }
}

/// Visit each overview pixel with its source pixels and integer overlap weights.
fn overview_footprints(w: usize, h: usize, mut visit: impl FnMut(usize, &[(usize, u64)])) {
    let (dw, dh) = (w.div_ceil(2), h.div_ceil(2));
    if w.is_multiple_of(2) && h.is_multiple_of(2) {
        for y in 0..dh {
            for x in 0..dw {
                let i = 2 * (y * w + x);
                visit(
                    y * dw + x,
                    &[(i, 1), (i + 1, 1), (i + w, 1), (i + w + 1, 1)],
                );
            }
        }
        return;
    }
    // Edges in units of 1/dst source pixels; the common denominator cancels in the mean.
    let overlaps = |i: usize, src: usize, dst: usize| {
        let dst = dst as u64;
        let left = i as u64 * src as u64;
        let right = left + src as u64;
        (left / dst..right.div_ceil(dst))
            .map(move |j| (j as usize, right.min((j + 1) * dst) - left.max(j * dst)))
    };
    for y in 0..dh {
        for x in 0..dw {
            let mut taps = [(0, 0); 9];
            let mut count = 0;
            for (sy, wy) in overlaps(y, h, dh) {
                for (sx, wx) in overlaps(x, w, dw) {
                    taps[count] = (sy * w + sx, wx * wy);
                    count += 1;
                }
            }
            visit(y * dw + x, &taps[..count]);
        }
    }
}

/// Exact integer mean rounded to nearest, ties away from zero.
fn integer_mean(samples: impl Iterator<Item = (i128, u64)>) -> Option<i128> {
    let (mut sum, mut total) = (0, 0);
    for (value, weight) in samples {
        sum += value * i128::from(weight);
        total += i128::from(weight);
    }
    (total > 0).then(|| (sum + sum.signum() * (total / 2)) / total)
}

fn float_mean(samples: &[(f64, u64)]) -> f64 {
    let &[(first, _), ..] = samples else {
        return f64::NAN;
    };
    if samples.len() == 1 {
        return first;
    }
    let total: u64 = samples.iter().map(|&(_, w)| w).sum();
    let sum = samples.iter().fold(0.0, |acc, &(v, w)| acc + v * w as f64);
    if sum.is_finite() {
        return sum / total as f64;
    }
    if samples.iter().all(|&(v, _)| v == first) {
        return first;
    }
    // Scale every weight by the same power of two to avoid intermediate overflow.
    let scale = total.next_power_of_two() as f64;
    samples
        .iter()
        .fold(0.0, |acc, &(v, w)| acc + v * (w as f64 / scale))
        / (total as f64 / scale)
}

/// 2× downsample of `src` (`w × h`, `bands` little-endian samples per pixel).
#[allow(clippy::too_many_arguments)]
pub(crate) fn downsample_2x(
    src: &[u8],
    w: usize,
    h: usize,
    bands: usize,
    sample: GeoTiffSample,
    planar: bool,
    alpha_band: Option<usize>,
    nodata: OverviewNodata,
) -> Vec<u8> {
    let bw = sample.byte_width();
    let dst_plane = w.div_ceil(2) * h.div_ceil(2);
    let src_plane = w * h;
    let mut dst = vec![0; dst_plane * bands * bw];
    let raw = |i: usize| &src[i * bw..(i + 1) * bw];
    let read_float = |i: usize| match sample {
        GeoTiffSample::F32 => f64::from(f32::from_le_bytes(raw(i).try_into().unwrap())),
        GeoTiffSample::F64 => f64::from_le_bytes(raw(i).try_into().unwrap()),
        _ => unreachable!(),
    };
    let read_int = |i: usize| -> i128 {
        let b = raw(i);
        match sample {
            GeoTiffSample::U8 => i128::from(b[0]),
            GeoTiffSample::I8 => i128::from(b[0] as i8),
            GeoTiffSample::U16 => i128::from(u16::from_le_bytes(b.try_into().unwrap())),
            GeoTiffSample::I16 => i128::from(i16::from_le_bytes(b.try_into().unwrap())),
            GeoTiffSample::U32 => i128::from(u32::from_le_bytes(b.try_into().unwrap())),
            GeoTiffSample::I32 => i128::from(i32::from_le_bytes(b.try_into().unwrap())),
            GeoTiffSample::U64 => i128::from(u64::from_le_bytes(b.try_into().unwrap())),
            GeoTiffSample::I64 => i128::from(i64::from_le_bytes(b.try_into().unwrap())),
            _ => unreachable!(),
        }
    };
    let int_nodata = match nodata {
        OverviewNodata::Int(v) => Some(v),
        _ => None,
    };
    let float_nodata = match nodata {
        OverviewNodata::Float(v) => Some(v),
        OverviewNodata::Nan => Some(f64::NAN),
        _ => None,
    };
    let idx = |pixel: usize, band: usize, plane: usize| {
        if planar {
            band * plane + pixel
        } else {
            pixel * bands + band
        }
    };

    overview_footprints(w, h, |pixel, taps| {
        let mut alpha_ok = [true; 9];
        if let Some(ab) = alpha_band {
            for (k, &(i, _)) in taps.iter().enumerate() {
                let at = idx(i, ab, src_plane);
                alpha_ok[k] = if sample.is_float() {
                    let v = read_float(at);
                    v.is_finite() && v > 0.0
                } else {
                    read_int(at) > 0
                };
            }
        }
        for b in 0..bands {
            let out = &mut dst[idx(pixel, b, dst_plane) * bw..][..bw];
            let indices = taps.iter().map(|&(i, w)| (idx(i, b, src_plane), w));
            let valid = indices
                .clone()
                .enumerate()
                .filter(|&(k, _)| alpha_ok[k])
                .map(|(_, iw)| iw);
            let is_alpha = alpha_band == Some(b);
            if sample.is_float() {
                let value = if is_alpha {
                    indices
                        .map(|(i, _)| read_float(i))
                        .filter(|v| v.is_finite())
                        .fold(0.0, f64::max)
                } else {
                    let values: Vec<_> = valid
                        .map(|(i, w)| (read_float(i), w))
                        .filter(|&(v, _)| !v.is_nan() && Some(v) != float_nodata)
                        .collect();
                    if values.is_empty() {
                        float_nodata.unwrap_or_else(|| {
                            if indices.clone().all(|(i, _)| read_float(i).is_nan()) {
                                f64::NAN
                            } else {
                                0.0
                            }
                        })
                    } else {
                        // Float32 averages use a positive-zero accumulator.
                        let mean = float_mean(&values);
                        if sample == GeoTiffSample::F32 {
                            mean + 0.0
                        } else {
                            mean
                        }
                    }
                };
                if sample == GeoTiffSample::F32 {
                    out.copy_from_slice(&(value as f32).to_le_bytes());
                } else {
                    out.copy_from_slice(&value.to_le_bytes());
                }
            } else {
                let value = if is_alpha {
                    // Keep the largest positive alpha, or the lowest signed invalid sentinel.
                    let (mut max, mut min) = (0, 0);
                    for (i, _) in indices {
                        let v = read_int(i);
                        max = max.max(v);
                        min = min.min(v);
                    }
                    if max > 0 { max } else { min }
                } else {
                    let values = valid
                        .map(|(i, w)| (read_int(i), w))
                        .filter(|&(v, _)| Some(v) != int_nodata);
                    integer_mean(values).or(int_nodata).unwrap_or(0)
                };
                out.copy_from_slice(&value.to_le_bytes()[..bw]);
            }
        }
    });
    dst
}
