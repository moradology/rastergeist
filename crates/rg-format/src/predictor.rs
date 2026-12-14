use cogzilla_codec::{Compression, Predictor};
use cogzilla_raster::SampleType;
use rg_core::ByteOrder;

use crate::FormatError;

pub(crate) fn supports_predictor(predictor: Predictor, sample_type: SampleType) -> bool {
    match predictor {
        Predictor::None => true,
        Predictor::HorizontalInt => matches!(
            sample_type,
            SampleType::Uint8
                | SampleType::Int8
                | SampleType::Uint16
                | SampleType::Int16
                | SampleType::Uint32
                | SampleType::Int32
                | SampleType::Float32
        ),
        Predictor::FloatingPoint => sample_type.bytes_per_sample() >= 2,
    }
}

// Predictor 3 with one channel is an inclusive scan of the row's bytes.
fn prefix_sum_bytes(input: &[u8], output: &mut [u8]) {
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let mut sum = 0u8;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (input, output, mut sum) = {
        use std::arch::aarch64::*;
        let (groups, tail) = input.as_chunks::<16>();
        let (dst, dst_tail) = output.as_chunks_mut::<16>();
        // SAFETY: NEON is enabled and each load and store spans a complete group.
        unsafe {
            let zero = vdupq_n_u8(0);
            let mut carry = zero;
            for (src, dst) in groups.iter().zip(dst) {
                let mut v = vld1q_u8(src.as_ptr());
                v = vaddq_u8(v, vextq_u8::<15>(zero, v));
                v = vaddq_u8(v, vextq_u8::<14>(zero, v));
                v = vaddq_u8(v, vextq_u8::<12>(zero, v));
                v = vaddq_u8(v, vextq_u8::<8>(zero, v));
                v = vaddq_u8(v, carry);
                vst1q_u8(dst.as_mut_ptr(), v);
                carry = vdupq_laneq_u8::<15>(v);
            }
            (tail, dst_tail, vgetq_lane_u8::<0>(carry))
        }
    };
    for (&delta, byte) in input.iter().zip(output) {
        sum = sum.wrapping_add(delta);
        *byte = sum;
    }
}

/// Reverse TIFF Predictor=3 (floating-point horizontal byte-plane differencing) per row.
///
/// # Panics
/// If `scratch` is shorter than `row`.
pub fn undo_float_predictor(
    row: &mut [u8],
    scratch: &mut [u8],
    sample_type: SampleType,
    spp: usize,
    byte_order: ByteOrder,
    compression: Compression,
) -> Result<(), FormatError> {
    let bps = sample_type.bytes_per_sample();
    if bps < 2 || row.len() % bps != 0 {
        return Err(FormatError::UnsupportedCodec {
            compression,
            predictor: Predictor::FloatingPoint,
            sample_type,
        });
    }
    let scratch = &mut scratch[..row.len()];
    if spp == 1 {
        prefix_sum_bytes(row, scratch);
    } else {
        scratch.copy_from_slice(row);
        for i in spp..scratch.len() {
            scratch[i] = scratch[i].wrapping_add(scratch[i - spp]);
        }
    }

    // TIFF stores planes MSB first. Hand the unshuffler planes in output byte order.
    let count = row.len() / bps;
    let plane = |b: usize| {
        let b = if byte_order == ByteOrder::Little {
            bps - 1 - b
        } else {
            b
        };
        &scratch[b * count..(b + 1) * count]
    };
    use cogzilla_codec::unshuffle::{unshuffle_planes_2, unshuffle_planes_4, unshuffle_planes_8};
    match bps {
        2 => unshuffle_planes_2(plane(0), plane(1), row),
        4 => unshuffle_planes_4(plane(0), plane(1), plane(2), plane(3), row),
        8 => unshuffle_planes_8(std::array::from_fn(plane), row),
        _ => {
            for (i, sample) in row.chunks_exact_mut(bps).enumerate() {
                for (b, byte) in sample.iter_mut().enumerate() {
                    *byte = plane(b)[i];
                }
            }
        }
    }
    Ok(())
}

/// Reverse TIFF Predictor=2 (horizontal differencing) in-place on a single decoded row.
pub fn undo_horizontal_predictor(
    row: &mut [u8],
    sample_type: SampleType,
    spp: usize,
    byte_order: ByteOrder,
    compression: Compression,
) -> Result<(), FormatError> {
    match sample_type {
        SampleType::Uint8 | SampleType::Int8 => {
            for i in spp..row.len() {
                row[i] = row[i].wrapping_add(row[i - spp]);
            }
        }
        SampleType::Uint16 | SampleType::Int16 => {
            let step = spp * 2;
            let mut i = step;
            while i + 1 < row.len() {
                let prev = match byte_order {
                    ByteOrder::Little => u16::from_le_bytes([row[i - step], row[i - step + 1]]),
                    ByteOrder::Big => u16::from_be_bytes([row[i - step], row[i - step + 1]]),
                };
                let cur = match byte_order {
                    ByteOrder::Little => u16::from_le_bytes([row[i], row[i + 1]]),
                    ByteOrder::Big => u16::from_be_bytes([row[i], row[i + 1]]),
                };
                let sum = cur.wrapping_add(prev);
                let out = match byte_order {
                    ByteOrder::Little => sum.to_le_bytes(),
                    ByteOrder::Big => sum.to_be_bytes(),
                };
                row[i] = out[0];
                row[i + 1] = out[1];
                i += 2;
            }
        }
        SampleType::Uint32 | SampleType::Int32 | SampleType::Float32 => {
            let step = spp * 4;
            let mut i = step;
            while i + 3 < row.len() {
                let prev = match byte_order {
                    ByteOrder::Little => u32::from_le_bytes([
                        row[i - step],
                        row[i - step + 1],
                        row[i - step + 2],
                        row[i - step + 3],
                    ]),
                    ByteOrder::Big => u32::from_be_bytes([
                        row[i - step],
                        row[i - step + 1],
                        row[i - step + 2],
                        row[i - step + 3],
                    ]),
                };
                let cur = match byte_order {
                    ByteOrder::Little => {
                        u32::from_le_bytes([row[i], row[i + 1], row[i + 2], row[i + 3]])
                    }
                    ByteOrder::Big => {
                        u32::from_be_bytes([row[i], row[i + 1], row[i + 2], row[i + 3]])
                    }
                };
                let sum = cur.wrapping_add(prev);
                let out = match byte_order {
                    ByteOrder::Little => sum.to_le_bytes(),
                    ByteOrder::Big => sum.to_be_bytes(),
                };
                row[i..i + 4].copy_from_slice(&out);
                i += 4;
            }
        }
        _ => {
            return Err(FormatError::UnsupportedCodec {
                compression,
                predictor: Predictor::HorizontalInt,
                sample_type,
            });
        }
    }
    Ok(())
}
