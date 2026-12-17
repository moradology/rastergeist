use super::{
    ByteOrder, SampleType, V, and, exact_f32, ne, ops, packed_mask, select, splat, store_values,
    validity, values,
};
use crate::load::{BandSamples, SampleError, decode_sample_f64, nodata_matches};

type Plane<'a> = (BandSamples<'a>, SampleType, ByteOrder);

/// Decode one composite input with an external nonzero validity mask.
/// Nodata is tested before narrowing. Invalid pixels always become positive zero.
pub fn load_masked_row(
    value: Plane<'_>,
    mask: Plane<'_>,
    nodata: Option<f64>,
    out: &mut [f32],
    valid: &mut [u8],
) -> Result<(), SampleError> {
    if out.len() != valid.len() {
        return Err(SampleError::InvalidLayout);
    }
    value.0.validate(value.1, 0, out.len())?;
    mask.0.validate(mask.1, 0, out.len())?;
    let (v, ty, order) = value;
    let (m, mt, _) = mask;
    let mut done = 0;
    if v.stride == 1
        && v.plane == 0
        && order == ByteOrder::Little
        && m.stride == 1
        && m.plane == 0
        && matches!(mt, SampleType::Uint1 | SampleType::Uint8 | SampleType::Bool)
    {
        let src = v.bytes;
        let masks = &m.bytes[..out.len()];
        done = match ty {
            SampleType::Uint8 => quads(src, masks, nodata, out, valid, |b: &[u8; 4]| {
                values(&b.map(f32::from))
            }),
            SampleType::Uint16 => quads(src, masks, nodata, out, valid, ops::from_four_u16),
            SampleType::Float32 => quads(src, masks, nodata, out, valid, |b: &[u8; 16]| {
                // The scalar f32 -> f64 -> f32 conversion quiets signaling
                // NaNs. LLVM can elide that round trip for a vector load.
                values(&std::array::from_fn(|i| {
                    let x = f32::from_le_bytes(b.as_chunks::<4>().0[i]);
                    f32::from_bits(x.to_bits() | (u32::from(x.is_nan()) << 22))
                }))
            }),
            _ => 0,
        };
    }
    // Strided, wide and big-endian samples, plus the final 0..3 pixels.
    for i in done..out.len() {
        let raw = if sample(mask, i)? != 0.0 {
            Some(sample(value, i)?)
        } else {
            None
        };
        let keep = raw.filter(|&x| !nodata_matches(ty, nodata, x));
        out[i] = keep.unwrap_or(0.0) as f32;
        valid[i] = u8::from(keep.is_some()).wrapping_neg();
    }
    Ok(())
}

fn sample((band, ty, order): Plane<'_>, i: usize) -> Result<f64, SampleError> {
    let size = ty.bytes_per_sample();
    let start = band.byte_offset(i, size);
    decode_sample_f64(&band.bytes[start..start + size], ty, order)
}

#[inline]
fn quads<const N: usize>(
    src: &[u8],
    masks: &[u8],
    nodata: Option<f64>,
    out: &mut [f32],
    valid: &mut [u8],
    decode: impl Fn(&[u8; N]) -> V,
) -> usize {
    // Every supported source is exactly representable as f32. An inexact
    // sentinel cannot match. NaN nodata requires a separate ordered check.
    let sentinel = splat(nodata.and_then(exact_f32).unwrap_or(f32::NAN));
    let reject_nan = nodata.is_some_and(f64::is_nan);
    let n = out.len() / 4;
    let src = &src.as_chunks::<N>().0[..n];
    let masks = masks.as_chunks::<4>().0;
    let out = out.as_chunks_mut::<4>().0;
    let valid = valid.as_chunks_mut::<4>().0;
    for i in 0..n {
        let raw = decode(&src[i]);
        let keep = if reject_nan {
            ops::eq(raw, raw)
        } else {
            ne(raw, sentinel)
        };
        let ok = and(validity(&masks[i]), keep);
        store_values(select(raw, splat(0.), ok), &mut out[i]);
        valid[i] = packed_mask(ok).to_le_bytes();
    }
    n * 4
}

#[cfg(test)]
mod tests {
    use super::*;

    fn band(bytes: &[u8]) -> BandSamples<'_> {
        BandSamples {
            bytes,
            stride: 1,
            plane: 0,
        }
    }

    #[test]
    fn masked_rows_match_scalar_bits() {
        use SampleType::*;
        for width in [1usize, 7, 8, 9, 15, 16, 17, 63, 64, 65, 100, 257] {
            for percent in [0, 1, 50, 100] {
                let masks: Vec<_> = (0..width)
                    .map(|i| {
                        if (i * 37) % 100 < percent {
                            [1, 128, 255][i % 3]
                        } else {
                            0
                        }
                    })
                    .collect();
                for ty in [Uint8, Uint16, Float32, Float64] {
                    let mut bytes = vec![0xcc];
                    for i in 0..width {
                        let x = [
                            0.,
                            -0.,
                            1.,
                            -2.,
                            f32::INFINITY,
                            f32::NEG_INFINITY,
                            f32::from_bits(0x7fc12345),
                            f32::from_bits(0x7f812345),
                        ][i % 8];
                        match ty {
                            Uint8 => bytes.push(i as u8),
                            Uint16 => bytes.extend_from_slice(&((i * 257) as u16).to_le_bytes()),
                            Float32 => bytes.extend_from_slice(&x.to_le_bytes()),
                            _ => bytes.extend_from_slice(&(1.0 + i as f64 * 1e-10).to_le_bytes()),
                        }
                    }
                    let plane = (band(&bytes[1..]), ty, ByteOrder::Little);
                    let mask = (band(&masks), Uint1, ByteOrder::Little);
                    for nd in [
                        None,
                        Some(0.),
                        Some(1.),
                        Some(1.0 + 1e-10),
                        Some(f64::NAN),
                        Some(f64::INFINITY),
                    ] {
                        let mut out = vec![-1.; width];
                        let mut valid = vec![42; width];
                        load_masked_row(plane, mask, nd, &mut out, &mut valid).unwrap();
                        for i in 0..width {
                            let raw = sample(plane, i).unwrap();
                            let keep = masks[i] != 0
                                && !nd.is_some_and(|x| x == raw || (x.is_nan() && raw.is_nan()));
                            let expected = if keep { raw as f32 } else { 0. };
                            assert_eq!(
                                out[i].to_bits(),
                                expected.to_bits(),
                                "{ty:?} {nd:?} lane {i}"
                            );
                            assert_eq!(valid[i], if keep { 255 } else { 0 });
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn interleaved_big_endian_mask_and_values() {
        let plane = |bytes| {
            (
                BandSamples {
                    bytes,
                    stride: 2,
                    plane: 1,
                },
                SampleType::Uint16,
                ByteOrder::Big,
            )
        };
        let mut out = [0.; 4];
        let mut valid = [0; 4];
        load_masked_row(
            plane(&[0, 0, 1, 2, 0, 0, 1, 0, 0, 0, 0, 3, 0, 0, 0, 4]),
            plane(&[0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2]),
            Some(3.),
            &mut out,
            &mut valid,
        )
        .unwrap();
        assert_eq!(out, [258., 0., 0., 4.]);
        assert_eq!(valid, [255, 0, 0, 255]);
    }
}
