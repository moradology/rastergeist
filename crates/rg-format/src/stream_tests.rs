use super::*;
use std::io::Write;

const CHUNKS: [usize; 5] = [1, 7, 64, 1024, 4096];

fn spec(compression: Compression, width: u32, height: u32) -> BlockSpec {
    BlockSpec {
        width,
        height,
        depth: 1,
        compression,
        sample_type: SampleType::Uint8,
        samples_per_pixel: 1,
        planar_config: PlanarConfig::Chunky,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: 1,
        nodata: None,
    }
}

fn encode(codec: Compression, bytes: &[u8]) -> Vec<u8> {
    match codec {
        Compression::Lzw => weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
            .encode(bytes)
            .unwrap(),
        Compression::Zstd => ::zstd::bulk::compress(bytes, 3).unwrap(),
        _ => unreachable!(),
    }
}

fn samples(len: usize) -> Vec<u8> {
    let mut state = 2359u32;
    (0..len)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            // Include both long phrases and nearly incompressible intervals.
            if i % 199 < 89 {
                (i % 3) as u8
            } else {
                state as u8
            }
        })
        .collect()
}

// Encode the predictors from the original sample bytes, including arbitrary
// float bit patterns. Never use a numeric conversion to compare float samples.
fn predict(spec: BlockSpec, raw: &[u8]) -> Vec<u8> {
    let mut encoded = raw.to_vec();
    let bps = spec.bytes_per_sample();
    let spp = usize::from(spec.samples_per_pixel);
    let stride = spec.row_stride_bytes().unwrap();
    for (source, row) in raw
        .chunks_exact(stride)
        .zip(encoded.chunks_exact_mut(stride))
    {
        match spec.predictor {
            Predictor::None => {}
            Predictor::HorizontalInt => {
                for i in (spp * bps..stride).step_by(bps) {
                    let mut borrow = false;
                    for significance in 0..bps {
                        let b = if spec.byte_order == ByteOrder::Little {
                            significance
                        } else {
                            bps - 1 - significance
                        };
                        let (delta, a) = source[i + b].overflowing_sub(source[i + b - spp * bps]);
                        let (delta, b_out) = delta.overflowing_sub(u8::from(borrow));
                        row[i + b] = delta;
                        borrow = a || b_out;
                    }
                }
            }
            Predictor::FloatingPoint => {
                let count = stride / bps;
                for (i, sample) in source.chunks_exact(bps).enumerate() {
                    for (b, &byte) in sample.iter().enumerate() {
                        let plane = if spec.byte_order == ByteOrder::Big {
                            b
                        } else {
                            bps - 1 - b
                        };
                        row[plane * count + i] = byte;
                    }
                }
                for i in (spp..stride).rev() {
                    row[i] = row[i].wrapping_sub(row[i - spp]);
                }
            }
        }
    }
    encoded
}

// Verify every row the first time it is advertised, then compare the whole buffer.
// Return the input position at which 16 rows became available.
fn check_chunks(spec: BlockSpec, bytes: &[u8], expected: &[u8], chunk: usize) -> Option<usize> {
    let mut dec = StreamBlockDecoder::new(spec).unwrap();
    let mut watermark = 0;
    let mut seen = 0;
    let mut first = None;
    let stride = spec.row_stride_bytes().unwrap();
    for part in bytes.chunks(chunk) {
        seen += part.len();
        let next = dec.push_bytes(part).unwrap();
        assert!((watermark..=spec.height).contains(&next));
        for row in watermark..next {
            let start = row as usize * stride;
            assert_eq!(dec.row_bytes(row), &expected[start..start + stride]);
        }
        watermark = next;
        if watermark >= 16 {
            first.get_or_insert(seen);
        }
    }
    assert_eq!(dec.finish().unwrap(), spec.height);
    assert_eq!(dec.into_buffer(), expected);
    first
}

#[test]
fn chunk_parity_across_predictors_orders_and_channels() {
    for codec in [Compression::Lzw, Compression::Zstd] {
        for (predictor, sample_type) in [
            (Predictor::None, SampleType::Uint8),
            (Predictor::HorizontalInt, SampleType::Uint8),
            (Predictor::HorizontalInt, SampleType::Uint16),
            (Predictor::HorizontalInt, SampleType::Uint32),
            (Predictor::FloatingPoint, SampleType::Float32),
            (Predictor::FloatingPoint, SampleType::Float64),
        ] {
            for byte_order in [ByteOrder::Little, ByteOrder::Big] {
                for samples_per_pixel in [1, 3] {
                    let spec = BlockSpec {
                        predictor,
                        sample_type,
                        byte_order,
                        samples_per_pixel,
                        ..spec(codec, 113, 19)
                    };
                    let raw = samples(spec.total_decoded_bytes().unwrap());
                    let filtered = predict(spec, &raw);
                    let bytes = encode(codec, &filtered);
                    let mut reference = vec![0; filtered.len()];
                    let n = match codec {
                        Compression::Lzw => cogzilla_codec::lzw::LzwDecoder::new()
                            .decode(&bytes, &mut reference)
                            .unwrap(),
                        _ => cogzilla_codec::zstd_into(&bytes, &mut reference).unwrap(),
                    };
                    assert_eq!(n, raw.len());
                    assert_eq!(reference, filtered);
                    for chunk in CHUNKS {
                        check_chunks(spec, &bytes, &raw, chunk);
                    }
                }
            }
        }
    }
}

#[test]
fn sixteen_rows_before_quarter_of_compressed_tile() {
    for codec in [Compression::Lzw, Compression::Zstd] {
        let spec = BlockSpec {
            predictor: Predictor::FloatingPoint,
            sample_type: SampleType::Float32,
            ..spec(codec, 512, 512)
        };
        let raw = samples(spec.total_decoded_bytes().unwrap());
        let bytes = encode(codec, &predict(spec, &raw));
        for chunk in CHUNKS {
            let first = check_chunks(spec, &bytes, &raw, chunk).unwrap();
            assert!(
                first * 4 < bytes.len(),
                "{codec:?}, chunk {chunk}, first {first}/{}",
                bytes.len()
            );
        }
    }
}

// Explicit widths make boundary and invalid-code fixtures independent of the decoder.
fn pack(codes: &[(u16, u8)]) -> Vec<u8> {
    let mut bytes = vec![
        0;
        codes
            .iter()
            .map(|&(_, w)| usize::from(w))
            .sum::<usize>()
            .div_ceil(8)
    ];
    let mut pos = 0;
    for &(code, width) in codes {
        for bit in (0..width).rev() {
            bytes[pos / 8] |= (((code >> bit) & 1) as u8) << (7 - pos % 8);
            pos += 1;
        }
    }
    bytes
}

#[test]
fn lzw_kwkwk_resets_and_trailing_padding() {
    // KwKwK can extend a phrase containing distinct bytes (AB -> ABA).
    let mixed = pack(&[256, 65, 66, 258, 260, 257].map(|c| (c, 9)));
    for chunk in CHUNKS {
        check_chunks(spec(Compression::Lzw, 1, 7), &mixed, b"ABABABA", chunk);
    }
    // AAA, then BBBBBB after two consecutive clear codes.
    let mut bytes = pack(&[256, 65, 258, 256, 256, 66, 258, 259, 257].map(|c| (c, 9)));
    bytes.extend_from_slice(&[0xff; 24]);
    for chunk in CHUNKS {
        check_chunks(spec(Compression::Lzw, 1, 9), &bytes, b"AAABBBBBB", chunk);
    }
}

#[test]
fn lzw_early_change_full_table_and_last_two_entries() {
    let mut codes = vec![(256, 9)];
    let mut expected = Vec::new();
    // 3839 literals define all entries 258..=4095. Entry N expands to
    // the pair beginning at literal N-258.
    for i in 0..3839usize {
        let width = match i {
            0..=253 => 9,
            254..=765 => 10,
            766..=1789 => 11,
            _ => 12,
        };
        codes.push(((i % 251) as u16, width));
        expected.push((i % 251) as u8);
    }
    codes.extend([
        (4094, 12),
        (4095, 12),
        (4095, 12),
        (256, 12),
        (256, 9),
        (90, 9),
        (257, 9),
    ]);
    for idx in [4094 - 258, 4095 - 258, 4095 - 258] {
        expected.extend([(idx % 251) as u8, ((idx + 1) % 251) as u8]);
    }
    expected.push(90);
    for chunk in CHUNKS {
        check_chunks(
            spec(Compression::Lzw, 1, expected.len() as u32),
            &pack(&codes),
            &expected,
            chunk,
        );
    }
}

fn rejects(spec: BlockSpec, bytes: &[u8]) {
    for chunk in [1, 7, bytes.len().max(1)] {
        let mut dec = StreamBlockDecoder::new(spec).unwrap();
        let result = bytes
            .chunks(chunk)
            .try_for_each(|part| dec.push_bytes(part).map(drop));
        if result.is_err() {
            assert!(dec.push_bytes(&[]).is_err());
        }
        assert!(dec.finish().is_err(), "accepted {bytes:?}");
    }
}

#[test]
fn lzw_rejects_undefined_codes_and_overflow() {
    for (width, codes) in [
        (1, vec![256, 258, 257]),
        (1, vec![256, 65, 300, 257]),
        (2, vec![256, 65, 258, 257]),
        (1, vec![256, 65, 256, 258, 257]),
    ] {
        rejects(
            spec(Compression::Lzw, width, 1),
            &pack(&codes.iter().map(|&c| (c, 9)).collect::<Vec<_>>()),
        );
    }
}

#[test]
fn lzw_accepts_complete_rows_without_eoi_and_rejects_truncation() {
    let block = pack(&[(256, 9), (65, 9), (66, 9)]);
    for chunk in CHUNKS {
        check_chunks(spec(Compression::Lzw, 1, 2), &block, b"AB", chunk);
    }

    for codes in [vec![(256, 9), (65, 9)], vec![(256, 9), (65, 9), (257, 9)]] {
        let mut dec = StreamBlockDecoder::new(spec(Compression::Lzw, 1, 2)).unwrap();
        assert_eq!(dec.push_bytes(&pack(&codes)).unwrap(), 1);
        assert!(matches!(
            dec.finish(),
            Err(FormatError::TruncatedBlock {
                decoded_rows: 1,
                expected_rows: 2
            })
        ));
        assert!(matches!(
            dec.push_bytes(&block),
            Err(FormatError::FailedBlock)
        ));
        assert!(matches!(dec.finish(), Err(FormatError::FailedBlock)));
    }
}

fn skippable(payload: &[u8]) -> Vec<u8> {
    let mut frame = 0x184d2a5fu32.to_le_bytes().to_vec();
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(payload);
    frame
}

fn with_checksum(raw: &[u8]) -> Vec<u8> {
    let mut encoder = ::zstd::stream::Encoder::new(Vec::new(), 3).unwrap();
    encoder.include_checksum(true).unwrap();
    encoder.write_all(raw).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn zstd_multiple_frames_split_predictor_rows_and_skip_payloads() {
    let spec = BlockSpec {
        sample_type: SampleType::Float64,
        predictor: Predictor::FloatingPoint,
        ..spec(Compression::Zstd, 41, 23)
    };
    let raw = samples(spec.total_decoded_bytes().unwrap());
    let filtered = predict(spec, &raw);
    let mut bytes = skippable(&[23; 511]);
    bytes.extend(with_checksum(&filtered[..379]));
    bytes.extend(skippable(&[]));
    bytes.extend(with_checksum(&filtered[379..]));
    bytes.extend(skippable(&[37; 17]));
    for chunk in CHUNKS {
        check_chunks(spec, &bytes, &raw, chunk);
    }
}

#[test]
fn zstd_rejects_incomplete_units_even_after_all_pixels_arrive() {
    let spec = spec(Compression::Zstd, 16, 1);
    let valid = with_checksum(&[42; 16]);
    // The final block is ready even when its checksum is still in flight.
    let mut dec = StreamBlockDecoder::new(spec).unwrap();
    assert_eq!(dec.push_bytes(&valid[..valid.len() - 4]).unwrap(), 1);
    for end in 0..valid.len() {
        rejects(spec, &valid[..end]);
    }
    let mut bad_checksum = valid.clone();
    *bad_checksum.last_mut().unwrap() ^= 1;
    rejects(spec, &bad_checksum);
    let skip = skippable(&[37; 17]);
    for end in 1..skip.len() {
        rejects(spec, &[&valid[..], &skip[..end]].concat());
    }
    rejects(spec, &[&valid[..], &[1, 2, 3, 4]].concat());
    rejects(spec, &[&valid[..], &[0; 4]].concat());
}

#[test]
fn zstd_rejects_bad_header_block_payload_and_output_size() {
    let spec = spec(Compression::Zstd, 1, 1);
    let header = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 1];
    for payload in [
        &[7, 0, 0][..],
        &[13, 0, 0, 0],
        &[17, 0, 0, 1, 2],
        &[5, 0, 0],
        &[1, 0, 0],
    ] {
        rejects(spec, &[&header[..], payload].concat());
    }
    rejects(spec, &[0x28, 0xb5, 0x2f, 0xfd, 8, 0]);
    rejects(spec, &encode(Compression::Zstd, &[1, 2]));
}

#[test]
fn zstd_wraps_history_across_flushed_blocks() {
    // Force cross-block matches in a small window. After every flush the
    // resulting prefix must already be readable, including after the ring wraps.
    let spec = spec(Compression::Zstd, 173, 40);
    let mut encoder = ::zstd::stream::Encoder::new(Vec::new(), 3).unwrap();
    encoder.window_log(10).unwrap();
    encoder.include_checksum(true).unwrap();
    let mut row = samples(173);
    let mut expected = Vec::new();
    let mut boundaries = Vec::new();
    for i in 0..spec.height {
        row[i as usize] ^= i as u8;
        encoder.write_all(&row).unwrap();
        encoder.flush().unwrap();
        boundaries.push(encoder.get_ref().len());
        expected.extend_from_slice(&row);
    }
    let bytes = encoder.finish().unwrap();
    let mut decoder = StreamBlockDecoder::new(spec).unwrap();
    let mut start = 0;
    for (i, end) in boundaries.into_iter().enumerate() {
        assert_eq!(
            decoder.push_bytes(&bytes[start..end]).unwrap(),
            (i + 1) as u32
        );
        assert_eq!(decoder.row_bytes(i as u32), &expected[i * 173..][..173]);
        start = end;
    }
    decoder.push_bytes(&bytes[start..]).unwrap();
    assert_eq!(decoder.finish().unwrap(), spec.height);
    for chunk in CHUNKS {
        check_chunks(spec, &bytes, &expected, chunk);
    }
}

#[test]
fn zstd_raw_and_rle_blocks_publish_immediately() {
    // Single-segment frame, declared output size 17. First block is 2 raw
    // bytes. The final block has one RLE payload byte producing 15 more.
    let bytes = [
        0x28, 0xb5, 0x2f, 0xfd, 0x20, 17, 16, 0, 0, 65, 66, 123, 0, 0, 67,
    ];
    let spec = spec(Compression::Zstd, 1, 17);
    let mut dec = StreamBlockDecoder::new(spec).unwrap();
    assert_eq!(dec.push_bytes(&bytes[..11]).unwrap(), 2);
    assert_eq!(dec.push_bytes(&bytes[11..14]).unwrap(), 2);
    assert_eq!(dec.push_bytes(&bytes[14..]).unwrap(), 17);
    dec.finish().unwrap();
    assert_eq!(dec.into_buffer(), b"ABCCCCCCCCCCCCCCC");
}

#[test]
fn unrepresentable_block_dimensions_are_rejected_before_decoding() {
    let huge = BlockSpec {
        samples_per_pixel: u16::MAX,
        ..spec(Compression::Lzw, u32::MAX, u32::MAX)
    };
    assert!(matches!(
        huge.total_decoded_bytes(),
        Err(FormatError::BlockTooLarge)
    ));
    assert!(matches!(
        StreamBlockDecoder::new(huge),
        Err(FormatError::BlockTooLarge)
    ));
}

fn xorshift64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn raw_block_publishes_its_first_rows_mid_payload() {
    let spec = spec(Compression::Zstd, 512, 256);
    let mut rng = 0x6ef9_1243_abcd_u64;
    let raw: Vec<_> = (0..128 * 1024)
        .map(|_| xorshift64(&mut rng) as u8)
        .collect();
    // Single-segment 128 KiB frame, with one last raw block of that size.
    let header = [0x28, 0xb5, 0x2f, 0xfd, 0xa0, 0, 0, 2, 0, 1, 0, 16];
    for header_chunk in [1, header.len()] {
        let mut dec = StreamBlockDecoder::new(spec).unwrap();
        for part in header.chunks(header_chunk) {
            assert_eq!(dec.push_bytes(part).unwrap(), 0);
        }
        assert_eq!(dec.push_bytes(&raw[..511]).unwrap(), 0);
        assert_eq!(dec.push_bytes(&raw[511..512]).unwrap(), 1);
        assert_eq!(dec.row_bytes(0), &raw[..512]);
        assert_eq!(dec.push_bytes(&raw[512..8192]).unwrap(), 16);
        assert_eq!(dec.row_bytes(15), &raw[15 * 512..8192]);
        dec.push_bytes(&raw[8192..]).unwrap();
        assert_eq!(dec.finish().unwrap(), 256);
        assert_eq!(dec.into_buffer(), raw);
    }
}

#[test]
fn block_maximum_size_checks_headers_and_regenerated_bytes() {
    let header = [0x28, 0xb5, 0x2f, 0xfd, 0, 0]; // 1 KiB window, no FCS
    for block_type in 0..3 {
        let oversized = (1025u32 << 3) | (block_type << 1) | 1;
        let mut dec = StreamBlockDecoder::new(spec(Compression::Zstd, 1025, 1)).unwrap();
        dec.push_bytes(&header).unwrap();
        assert!(dec.push_bytes(&oversized.to_le_bytes()[..3]).is_err());
        assert!(dec.finish().is_err());
    }
    // Compressed block with 1025 RLE literals and zero sequences.
    rejects(
        spec(Compression::Zstd, 1025, 1),
        &[&header[..], &[37, 0, 0, 0x15, 0x40, 42, 0]].concat(),
    );
}

#[test]
fn zstd_match_reads_a_row_already_reversed_in_place() {
    // Raw block contains one predictor-2 row. The compressed block contains
    // no literals and one sequence. RLE tables select LL=0, OF=3, ML=5.
    // The three extra bits in 0x0b give offset value 11 (distance 8).
    let first = [
        0x28, 0xb5, 0x2f, 0xfd, 0x20, 16, 64, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    ];
    let second = [61, 0, 0, 0, 1, 0x54, 0, 3, 5, 0x0b];
    let frame = [&first[..], &second].concat();
    let filtered = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(
        ::zstd::bulk::decompress(&frame, 16).unwrap(),
        filtered.repeat(2)
    );
    let spec = BlockSpec {
        predictor: Predictor::HorizontalInt,
        ..spec(Compression::Zstd, 8, 2)
    };
    let expected = [1, 3, 6, 10, 15, 21, 28, 36];
    let mut dec = StreamBlockDecoder::new(spec).unwrap();
    assert_eq!(dec.push_bytes(&first).unwrap(), 1);
    assert_eq!(dec.row_bytes(0), &expected);
    assert_eq!(dec.push_bytes(&second).unwrap(), 2);
    assert_eq!(dec.row_bytes(1), &expected);
    assert_eq!(dec.finish().unwrap(), 2);
    check_chunks(spec, &frame, &expected.repeat(2), 1);
}

#[test]
fn last_row_is_visible_before_checksum_validation() {
    let raw = samples(256);
    let frame = with_checksum(&raw);
    let (body, trailer) = frame.split_at(frame.len() - 4);
    let spec = spec(Compression::Zstd, 16, 16);
    for corrupt in [false, true] {
        let mut dec = StreamBlockDecoder::new(spec).unwrap();
        assert_eq!(dec.push_bytes(body).unwrap(), 16);
        assert_eq!(dec.row_bytes(15), &raw[240..]);
        dec.push_bytes(&trailer[..3]).unwrap();
        let result = dec.push_bytes(&[trailer[3] ^ u8::from(corrupt)]);
        assert_eq!(result.is_err(), corrupt);
        assert_eq!(dec.finish().is_err(), corrupt);
    }
}

#[test]
fn lzw_zero_run_expands_long_grouped_phrases() {
    // KwKwK codes generate lengths 2..=130, including each partial suffix size.
    let mut codes = vec![(256, 9), (0, 9)];
    codes.extend((258..=386).map(|code| (code, 9)));
    codes.push((257, 9));
    let raw = vec![0; 130 * 131 / 2];
    for chunk in CHUNKS {
        check_chunks(spec(Compression::Lzw, 65, 131), &pack(&codes), &raw, chunk);
    }
}

// The LZW oracle stops at destination capacity. One extra byte distinguishes
// an overflowing stream from an exact tile.
fn reference_filtered(codec: Compression, bytes: &[u8], size: usize) -> Option<Vec<u8>> {
    match codec {
        Compression::Lzw => {
            let mut dst = vec![0; size + 1];
            let n = cogzilla_codec::lzw::LzwDecoder::new()
                .decode(bytes, &mut dst)
                .ok()?;
            dst.truncate(n);
            Some(dst)
        }
        Compression::Zstd => ::zstd::bulk::decompress(bytes, size + 1).ok(),
        _ => unreachable!(),
    }
}

#[test]
fn seeded_chunk_splits_and_mutations_keep_watermarks_monotone() {
    let mut seed = 0xd1b5_4a32_d192_ed03;
    for codec in [Compression::Lzw, Compression::Zstd] {
        for (predictor, sample_type) in [
            (Predictor::None, SampleType::Uint8),
            (Predictor::HorizontalInt, SampleType::Uint16),
            (Predictor::FloatingPoint, SampleType::Float32),
        ] {
            let spec = BlockSpec {
                predictor,
                sample_type,
                ..spec(codec, 32, 64)
            };
            let raw = samples(spec.total_decoded_bytes().unwrap());
            let expected_filtered = predict(spec, &raw);
            let original = encode(codec, &expected_filtered);
            for trial in 0..256 {
                let mut bytes = original.clone();
                if trial % 4 != 0 {
                    for _ in 0..1 + trial % 3 {
                        let index = xorshift64(&mut seed) as usize % bytes.len();
                        bytes[index] ^= 1 << (xorshift64(&mut seed) % 8);
                    }
                }
                let mut dec = StreamBlockDecoder::new(spec).unwrap();
                let mut rest = bytes.as_slice();
                let mut watermark = 0;
                while !rest.is_empty() {
                    let n = rest.len().min(1 + xorshift64(&mut seed) as usize % 97);
                    let result = dec.push_bytes(&rest[..n]);
                    assert!((watermark..=spec.height).contains(&dec.watermark()));
                    watermark = dec.watermark();
                    if result.is_err() {
                        assert!(dec.finish().is_err());
                        break;
                    }
                    rest = &rest[n..];
                }
                let result = dec.finish();
                let reference = reference_filtered(codec, &bytes, raw.len());
                if bytes == original {
                    assert_eq!(reference.as_deref(), Some(expected_filtered.as_slice()));
                }
                if let Some(filtered) = reference {
                    if filtered.len() != raw.len() {
                        assert!(
                            result.is_err(),
                            "{codec:?} {predictor:?} trial {trial}: size"
                        );
                        continue;
                    }
                    assert_eq!(result.unwrap(), spec.height);
                    let pixels = dec.into_buffer();
                    if bytes == original {
                        assert_eq!(pixels, raw);
                    }
                    // Reapply the independent forward predictor to compare the
                    // exact filtered bytes, including arbitrary float bit patterns.
                    assert_eq!(
                        predict(spec, &pixels),
                        filtered,
                        "{codec:?} {predictor:?} trial {trial}"
                    );
                } else if let Ok(rows) = result {
                    assert_eq!(rows, spec.height);
                }
            }
        }
    }
}

#[test]
fn concatenated_frame_content_size_must_fit_remaining_output() {
    let mut dec = StreamBlockDecoder::new(spec(Compression::Zstd, 1, 2)).unwrap();
    dec.push_bytes(&encode(Compression::Zstd, &[42])).unwrap();
    assert_eq!(dec.watermark(), 1);
    let two_byte_frame_header = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 2];
    assert!(dec.push_bytes(&two_byte_frame_header).is_err());
    assert_eq!(dec.row_bytes(0), &[42]);
    assert!(dec.finish().is_err());
}

// ---------------------------------------------------------------------------
// Early stop (`stop_row`)
// ---------------------------------------------------------------------------

const EARLY_STOP_CODECS: [Compression; 4] = [
    Compression::None,
    Compression::Deflate,
    Compression::Lzw,
    Compression::Zstd,
];

const EARLY_STOP_PREDICTORS: [(Predictor, SampleType); 5] = [
    (Predictor::None, SampleType::Uint8),
    (Predictor::HorizontalInt, SampleType::Uint8),
    (Predictor::HorizontalInt, SampleType::Uint16),
    (Predictor::HorizontalInt, SampleType::Uint32),
    (Predictor::FloatingPoint, SampleType::Float32),
];

fn encode_any(codec: Compression, bytes: &[u8]) -> Vec<u8> {
    match codec {
        Compression::None => bytes.to_vec(),
        Compression::Deflate => {
            let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
            z.write_all(bytes).unwrap();
            z.finish().unwrap()
        }
        _ => encode(codec, bytes),
    }
}

/// Push `bytes` in `chunk`-sized pieces with horizon `stop`, checking every published row
/// against `expected` and that the watermark never crosses the horizon. Returns the
/// decoder, the push count, and the input offset at which the decoder stopped.
fn run_stop(
    spec: BlockSpec,
    bytes: &[u8],
    expected: &[u8],
    chunk: usize,
    stop: Option<u32>,
) -> (StreamBlockDecoder, Vec<u32>, Option<usize>) {
    let mut dec = StreamBlockDecoder::new(spec).unwrap().with_stop_row(stop);
    let horizon = stop.map_or(spec.height, |s| s.min(spec.height));
    assert_eq!(dec.stop_row(), horizon);
    let stride = spec.row_stride_bytes().unwrap();
    let mut marks = Vec::new();
    let mut watermark = 0;
    let mut stopped_at = None;
    let mut seen = 0;
    for part in bytes.chunks(chunk) {
        seen += part.len();
        let next = dec.push_bytes(part).unwrap();
        assert!(
            (watermark..=horizon).contains(&next),
            "{next} > horizon {horizon}"
        );
        for row in watermark..next {
            let start = row as usize * stride;
            assert_eq!(
                dec.row_bytes(row),
                &expected[start..start + stride],
                "row {row}"
            );
        }
        watermark = next;
        marks.push(next);
        if dec.is_stopped() && stopped_at.is_none() {
            stopped_at = Some(seen);
        }
    }
    assert_eq!(dec.finish().unwrap(), horizon);
    (dec, marks, stopped_at)
}

#[test]
fn early_stop_is_bit_exact_for_every_codec_and_predictor() {
    for codec in EARLY_STOP_CODECS {
        for (predictor, sample_type) in EARLY_STOP_PREDICTORS {
            for byte_order in [ByteOrder::Little, ByteOrder::Big] {
                let spec = BlockSpec {
                    predictor,
                    sample_type,
                    byte_order,
                    ..spec(codec, 97, 41)
                };
                let raw = samples(spec.total_decoded_bytes().unwrap());
                let bytes = encode_any(codec, &predict(spec, &raw));
                let stride = spec.row_stride_bytes().unwrap();
                for stop in [0, 1, 7, 16, 40] {
                    for chunk in CHUNKS {
                        let (dec, _, stopped_at) = run_stop(spec, &bytes, &raw, chunk, Some(stop));
                        assert!(dec.is_stopped(), "{codec:?} stop {stop}");
                        assert_eq!(dec.watermark(), stop);
                        // Uncompressed and DEFLATE stop exactly at the horizon's byte.
                        if matches!(codec, Compression::None) {
                            let at = stopped_at.unwrap_or(0);
                            assert!(at <= stop as usize * stride + chunk);
                        }
                        let buf = dec.into_buffer();
                        let limit = stop as usize * stride;
                        assert_eq!(&buf[..limit], &raw[..limit]);
                        // Nothing past the horizon was written or un-predicted, by any
                        // codec: a phrase or block crossing it is cut at the horizon.
                        for (i, &b) in buf.iter().enumerate().skip(limit) {
                            assert_eq!(b, 0, "{codec:?} {predictor:?} stop {stop}: byte {i}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn stop_at_or_past_height_is_identical_to_none() {
    for codec in EARLY_STOP_CODECS {
        for (predictor, sample_type) in EARLY_STOP_PREDICTORS {
            let spec = BlockSpec {
                predictor,
                sample_type,
                ..spec(codec, 64, 33)
            };
            let raw = samples(spec.total_decoded_bytes().unwrap());
            let bytes = encode_any(codec, &predict(spec, &raw));
            for chunk in CHUNKS {
                let (full, full_marks, _) = run_stop(spec, &bytes, &raw, chunk, None);
                assert!(!full.is_stopped());
                let full = full.into_buffer();
                assert_eq!(full, raw);
                for stop in [spec.height, spec.height + 1, u32::MAX] {
                    let (dec, marks, stopped) = run_stop(spec, &bytes, &raw, chunk, Some(stop));
                    assert!(!dec.is_stopped() && stopped.is_none());
                    assert_eq!(marks, full_marks, "{codec:?} stop {stop}");
                    assert_eq!(dec.into_buffer(), full);
                }
            }
        }
    }
}

#[test]
fn whole_block_horizon_still_validates_the_trailer() {
    // `Some(height)` must keep `None`'s strictness: a truncated stream is an error.
    for codec in [Compression::Deflate, Compression::Zstd, Compression::None] {
        let spec = spec(codec, 32, 16);
        let raw = samples(spec.total_decoded_bytes().unwrap());
        let bytes = encode_any(codec, &raw);
        let mut dec = StreamBlockDecoder::new(spec)
            .unwrap()
            .with_stop_row(Some(16));
        dec.push_bytes(&bytes[..bytes.len() / 2]).unwrap();
        assert!(dec.finish().is_err(), "{codec:?}");
    }
    // Full-height DEFLATE must reject a missing or corrupt Adler-32 trailer even when
    // all pixel rows filled before the trailer chunk arrived (chunk-boundary invariant).
    let s = spec(Compression::Deflate, 32, 16);
    let raw = samples(s.total_decoded_bytes().unwrap());
    let bytes = encode_any(Compression::Deflate, &raw);
    for stop in [None, Some(16), Some(17)] {
        // Missing 4-byte Adler-32 trailer.
        let mut missing = StreamBlockDecoder::new(s).unwrap().with_stop_row(stop);
        missing.push_bytes(&bytes[..bytes.len() - 4]).unwrap();
        assert!(missing.finish().is_err(), "missing trailer stop={stop:?}");

        // Corrupt trailer delivered in a separate push after payload bytes.
        let mut corrupt = bytes.clone();
        *corrupt.last_mut().unwrap() ^= 0xff;
        let mut dec = StreamBlockDecoder::new(s).unwrap().with_stop_row(stop);
        let res = dec
            .push_bytes(&corrupt[..corrupt.len() - 4])
            .and_then(|_| dec.push_bytes(&corrupt[corrupt.len() - 4..]))
            .and_then(|_| dec.finish());
        assert!(res.is_err(), "corrupt split trailer stop={stop:?}");
    }
}

#[test]
fn stopped_decoder_ignores_trailing_input_and_finishes_without_trailer() {
    for codec in EARLY_STOP_CODECS {
        // Several Zstd blocks (128 KiB of output each), so a short horizon ends early.
        let spec = BlockSpec {
            predictor: Predictor::HorizontalInt,
            sample_type: SampleType::Uint16,
            ..spec(codec, 256, 512)
        };
        let raw = samples(spec.total_decoded_bytes().unwrap());
        let bytes = encode_any(codec, &predict(spec, &raw));
        let mut dec = StreamBlockDecoder::new(spec)
            .unwrap()
            .with_stop_row(Some(8));
        let mut fed = 0;
        for part in bytes.chunks(64) {
            fed += part.len();
            dec.push_bytes(part).unwrap();
            if dec.is_stopped() {
                break;
            }
        }
        assert!(dec.is_stopped(), "{codec:?}");
        assert!(fed < bytes.len(), "{codec:?} consumed the whole stream");
        // Garbage after the stop is never decoded, and the missing trailer is fine.
        assert_eq!(dec.push_bytes(&[0xff; 4096]).unwrap(), 8);
        assert_eq!(dec.finish().unwrap(), 8);
        let stride = spec.row_stride_bytes().unwrap();
        assert_eq!(dec.rows_bytes(0..8), &raw[..8 * stride]);
    }
}

#[test]
fn horizon_grows_monotonically_until_the_decoder_stops() {
    for codec in EARLY_STOP_CODECS {
        let spec = BlockSpec {
            predictor: Predictor::HorizontalInt,
            sample_type: SampleType::Uint16,
            ..spec(codec, 128, 64)
        };
        let raw = samples(spec.total_decoded_bytes().unwrap());
        let bytes = encode_any(codec, &predict(spec, &raw));
        let stride = spec.row_stride_bytes().unwrap();

        // Raised before reaching it: the decoder continues to the larger horizon.
        let mut dec = StreamBlockDecoder::new(spec)
            .unwrap()
            .with_stop_row(Some(4));
        assert!(dec.extend_stop_row(Some(2)), "lowering is a no-op");
        assert_eq!(dec.stop_row(), 4);
        assert!(dec.extend_stop_row(Some(40)));
        assert_eq!(dec.stop_row(), 40);
        for part in bytes.chunks(17) {
            dec.push_bytes(part).unwrap();
        }
        assert_eq!(dec.finish().unwrap(), 40);
        assert_eq!(dec.rows_bytes(0..40), &raw[..40 * stride]);

        // Raised to the whole block before stopping: identical to `None`.
        let mut dec = StreamBlockDecoder::new(spec)
            .unwrap()
            .with_stop_row(Some(4));
        assert!(dec.extend_stop_row(None));
        for part in bytes.chunks(17) {
            dec.push_bytes(part).unwrap();
        }
        assert_eq!(dec.finish().unwrap(), 64);
        assert_eq!(dec.into_buffer(), raw);

        // Raised after stopping: the caller must decode again.
        let mut dec = StreamBlockDecoder::new(spec)
            .unwrap()
            .with_stop_row(Some(4));
        for part in bytes.chunks(17) {
            dec.push_bytes(part).unwrap();
        }
        assert!(dec.is_stopped());
        assert!(
            dec.extend_stop_row(Some(4)),
            "an equal horizon is satisfied"
        );
        assert!(!dec.extend_stop_row(Some(5)));
        assert!(!dec.extend_stop_row(None));
        assert_eq!(dec.stop_row(), 4);
    }
}

#[test]
fn deflate_top_window_inflates_a_small_fraction_of_the_stream() {
    // A 64-row horizon in a 1024-row uint16 tile stops after a small prefix.
    let spec = BlockSpec {
        predictor: Predictor::HorizontalInt,
        sample_type: SampleType::Uint16,
        ..spec(Compression::Deflate, 256, 1024)
    };
    let mut raw = Vec::with_capacity(spec.total_decoded_bytes().unwrap());
    for y in 0..1024u32 {
        for x in 0..256u32 {
            let v = (1000 + (x * 7 + y * 3) % 500 + (x ^ y) % 13) as u16;
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let bytes = encode_any(Compression::Deflate, &predict(spec, &raw));
    let (dec, _, stopped_at) = run_stop(spec, &bytes, &raw, 1024, Some(64));
    assert_eq!(dec.watermark(), 64);
    let at = stopped_at.unwrap();
    assert!(at * 4 < bytes.len(), "stopped at {at}/{}", bytes.len());
}

/// Block count of a single Zstd frame without a dictionary.
fn zstd_blocks(frame: &[u8]) -> usize {
    let fhd = frame[4];
    let single = fhd & 0x20 != 0;
    let fcs = [usize::from(single), 2, 4, 8][usize::from(fhd >> 6)];
    let mut at = 5 + usize::from(!single) + [0, 1, 2, 4][usize::from(fhd & 3)] + fcs;
    let mut blocks = 0;
    loop {
        let h = u32::from_le_bytes([frame[at], frame[at + 1], frame[at + 2], 0]);
        let size = (h >> 3) as usize;
        let body = if (h >> 1) & 3 == 1 { 1 } else { size };
        blocks += 1;
        at += 3 + body;
        if h & 1 != 0 {
            return blocks;
        }
    }
}

#[test]
fn zstd_stops_inside_a_single_block_at_the_horizon() {
    // A 256x256 uint16 tile is exactly one 128 KiB Zstd block. A 16-row horizon must stop
    // ruzstd's sequence execution (or RLE fill, or raw copy) at 16 rows, not regenerate
    // the whole block and slice it afterwards.
    let spec = BlockSpec {
        predictor: Predictor::HorizontalInt,
        sample_type: SampleType::Uint16,
        ..spec(Compression::Zstd, 256, 256)
    };
    let stride = spec.row_stride_bytes().unwrap();
    let total = spec.total_decoded_bytes().unwrap();
    assert_eq!(total, 128 * 1024);
    let mut noise = 0x2545_f491_4f6c_dd1d_u64;
    let compressed: Vec<u8> = samples(total);
    let raw_block: Vec<u8> = (0..total).map(|_| xorshift64(&mut noise) as u8).collect();
    let rle_block = vec![7u8; total];
    for (name, filtered) in [
        ("compressed", compressed),
        ("raw", raw_block),
        ("rle", rle_block),
    ] {
        let bytes = ::zstd::bulk::compress(&filtered, 3).unwrap();
        assert_eq!(zstd_blocks(&bytes), 1, "{name}");
        let mut expected = filtered.clone();
        for row in expected.chunks_exact_mut(stride) {
            undo_horizontal_predictor(row, spec.sample_type, 1, spec.byte_order).unwrap();
        }
        for (stop, chunk) in [(16, bytes.len()), (16, 97), (1, bytes.len()), (255, 4096)] {
            let mut dec = StreamBlockDecoder::new(spec)
                .unwrap()
                .with_stop_row(Some(stop));
            for part in bytes.chunks(chunk) {
                dec.push_bytes(part).unwrap();
            }
            assert_eq!(dec.finish().unwrap(), stop, "{name}");
            let StreamBlockDecoder::Zstd(z) = &dec else {
                unreachable!()
            };
            let limit = stop as usize * stride;
            assert_eq!(
                z.regenerated, limit,
                "{name} stop {stop}: regenerated past the horizon"
            );
            assert_eq!(
                dec.rows_bytes(0..stop),
                &expected[..limit],
                "{name} stop {stop}"
            );
            assert!(dec.into_buffer()[limit..].iter().all(|&b| b == 0));
        }
        let mut full = StreamBlockDecoder::new(spec).unwrap();
        full.push_bytes(&bytes).unwrap();
        assert_eq!(full.finish().unwrap(), 256);
        let StreamBlockDecoder::Zstd(z) = &full else {
            unreachable!()
        };
        assert_eq!(z.regenerated, total, "{name}");
        assert_eq!(full.into_buffer(), expected);
    }
}

#[test]
fn lzw_cuts_a_phrase_that_crosses_the_horizon() {
    // Periodic, never-zero bytes grow long LZW phrases (and KwKwK codes), so most
    // horizons fall inside a phrase. Not one byte may land past the horizon.
    for predictor in [Predictor::None, Predictor::HorizontalInt] {
        let spec = BlockSpec {
            predictor,
            ..spec(Compression::Lzw, 61, 128)
        };
        let raw: Vec<u8> = (0..spec.total_decoded_bytes().unwrap())
            .map(|i| (i % 251) as u8 + 1)
            .collect();
        let bytes = encode(Compression::Lzw, &predict(spec, &raw));
        let stride = spec.row_stride_bytes().unwrap();
        for stop in 1..128 {
            for chunk in [1, 13, bytes.len()] {
                let mut dec = StreamBlockDecoder::new(spec)
                    .unwrap()
                    .with_stop_row(Some(stop));
                for part in bytes.chunks(chunk) {
                    dec.push_bytes(part).unwrap();
                }
                assert_eq!(dec.finish().unwrap(), stop);
                let limit = stop as usize * stride;
                let buf = dec.into_buffer();
                assert_eq!(&buf[..limit], &raw[..limit], "{predictor:?} stop {stop}");
                assert!(
                    buf[limit..].iter().all(|&b| b == 0),
                    "{predictor:?} stop {stop} chunk {chunk}: bytes past the horizon"
                );
            }
        }
    }
}
