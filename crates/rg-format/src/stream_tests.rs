use super::*;

use rg_core::ByteOrder;
use std::io::Write;

const CHUNKS: [usize; 5] = [1, 7, 64, 1024, 4096];

fn spec(compression: BlockEncoding, width: u32, height: u32) -> BlockSpec {
    BlockSpec {
        width,
        height,
        encoding: compression,
        sample_type: SampleType::Uint8,
        layout: crate::SampleLayout::Interleaved { spp: 1 },
        band_layout: BandLayout::Together,
        predictor: SampleEncoding::None,
        byte_order: ByteOrder::Little,
        interpretation: crate::SampleInterpretation::Gray,
        nodata: None,
    }
}

fn encode(codec: BlockEncoding, bytes: &[u8]) -> Vec<u8> {
    match codec {
        BlockEncoding::Lzw => {
            weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
                .encode(bytes)
                .unwrap()
        }
        BlockEncoding::Zstd => ::zstd::bulk::compress(bytes, 3).unwrap(),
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
    let spp = usize::from(spec.samples_per_pixel());
    let stride = spec.row_stride_bytes().unwrap();
    for (source, row) in raw
        .chunks_exact(stride)
        .zip(encoded.chunks_exact_mut(stride))
    {
        match spec.predictor {
            SampleEncoding::None => {}
            SampleEncoding::HorizontalInt => {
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
            SampleEncoding::FloatingPoint => {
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
    let block = dec.finish().unwrap();
    assert_eq!((block.height, block.stride), (spec.height, stride));
    assert_eq!(block.buf, expected);
    first
}

#[test]
fn chunk_parity_across_predictors_orders_and_channels() {
    for codec in [BlockEncoding::Lzw, BlockEncoding::Zstd] {
        for (predictor, sample_type) in [
            (SampleEncoding::None, SampleType::Uint8),
            (SampleEncoding::HorizontalInt, SampleType::Uint8),
            (SampleEncoding::HorizontalInt, SampleType::Uint16),
            (SampleEncoding::HorizontalInt, SampleType::Uint32),
            (SampleEncoding::FloatingPoint, SampleType::Float32),
            (SampleEncoding::FloatingPoint, SampleType::Float64),
        ] {
            for byte_order in [ByteOrder::Little, ByteOrder::Big] {
                for samples_per_pixel in [1, 3] {
                    let spec = BlockSpec {
                        predictor,
                        sample_type,
                        byte_order,
                        layout: crate::SampleLayout::Interleaved {
                            spp: samples_per_pixel,
                        },
                        ..spec(codec, 113, 19)
                    };
                    let raw = samples(spec.total_decoded_bytes().unwrap());
                    let filtered = predict(spec, &raw);
                    let bytes = encode(codec, &filtered);
                    let mut reference = vec![0; filtered.len()];
                    let n = match codec {
                        BlockEncoding::Lzw => lzw_oracle(&bytes, &mut reference).unwrap(),
                        _ => ::zstd::bulk::decompress_to_buffer(&bytes, &mut reference).unwrap(),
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
    for codec in [BlockEncoding::Lzw, BlockEncoding::Zstd] {
        let spec = BlockSpec {
            predictor: SampleEncoding::FloatingPoint,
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
        check_chunks(spec(BlockEncoding::Lzw, 1, 7), &mixed, b"ABABABA", chunk);
    }
    let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Lzw, 1, 7)).unwrap();
    dec.push_partial_chunk(&mixed, true).unwrap();
    assert_eq!(dec.finish().unwrap().buf, b"ABABABA");
    // AAA, then BBBBBB after two consecutive clear codes.
    let mut bytes = pack(&[256, 65, 258, 256, 256, 66, 258, 259, 257].map(|c| (c, 9)));
    bytes.extend_from_slice(&[0xff; 24]);
    for chunk in CHUNKS {
        check_chunks(spec(BlockEncoding::Lzw, 1, 9), &bytes, b"AAABBBBBB", chunk);
    }
    let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Lzw, 1, 9)).unwrap();
    dec.push_partial_chunk(&bytes, true).unwrap();
    assert_eq!(dec.finish().unwrap().buf, b"AAABBBBBB");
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
    let packed = pack(&codes);
    for chunk in CHUNKS {
        check_chunks(
            spec(BlockEncoding::Lzw, 1, expected.len() as u32),
            &packed,
            &expected,
            chunk,
        );
    }
    let mut dec =
        StreamBlockDecoder::new(spec(BlockEncoding::Lzw, 1, expected.len() as u32)).unwrap();
    dec.push_partial_chunk(&packed, true).unwrap();
    assert_eq!(dec.finish().unwrap().buf, expected);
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
            spec(BlockEncoding::Lzw, width, 1),
            &pack(&codes.iter().map(|&c| (c, 9)).collect::<Vec<_>>()),
        );
    }
}

#[test]
fn lzw_accepts_complete_rows_without_eoi_and_rejects_truncation() {
    let block = pack(&[(256, 9), (65, 9), (66, 9)]);
    for chunk in CHUNKS {
        check_chunks(spec(BlockEncoding::Lzw, 1, 2), &block, b"AB", chunk);
    }

    for codes in [vec![(256, 9), (65, 9)], vec![(256, 9), (65, 9), (257, 9)]] {
        let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Lzw, 1, 2)).unwrap();
        assert_eq!(dec.push_bytes(&pack(&codes)).unwrap(), 1);
        assert!(matches!(
            dec.finish(),
            Err(FormatError::TruncatedBlock {
                decoded_rows: 1,
                expected_rows: 2
            })
        ));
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
        predictor: SampleEncoding::FloatingPoint,
        ..spec(BlockEncoding::Zstd, 41, 23)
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

// Frames covering each header field width and block type, between skippable
// frames whose magic and size fields also straddle every one-byte boundary.
#[test]
fn zstd_header_fields_split_across_chunks() {
    const MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
    let long = samples(300);
    let tail = samples(97);
    let mut low_magic = skippable(&[5; 300]);
    low_magic[0] = 0x50;
    let parts = [
        low_magic,
        // Single segment, 4-byte zero dictionary ID, 1-byte FCS, raw block.
        [&MAGIC[..], &[0x23, 0, 0, 0, 0, 3, 25, 0, 0], b"ABC"].concat(),
        skippable(&[]),
        // Window descriptor, no FCS, RLE block then an empty last raw block.
        [&MAGIC[..], &[0, 0, 42, 0, 0, b'x', 1, 0, 0]].concat(),
        // 2-byte zero dictionary ID and 4-byte FCS.
        [&MAGIC[..], &[0x82, 0, 0, 0, 2, 0, 0, 0, 17, 0, 0], b"yz"].concat(),
        // 2-byte FCS, compressed.
        encode(BlockEncoding::Zstd, &long),
        skippable(&[7; 5]),
        with_checksum(&tail),
        skippable(&[9; 3]),
    ];
    let bytes = parts.concat();
    let expected = [&b"ABCxxxxxyz"[..], &long, &tail].concat();
    assert_eq!(
        ::zstd::bulk::decompress(&bytes, expected.len()).unwrap(),
        expected
    );
    let spec = spec(BlockEncoding::Zstd, 1, expected.len() as u32);
    check_chunks(spec, &bytes, &expected, 1);
    // Also split once at every position, so a staged prefix meets a long remainder.
    for split in 0..=bytes.len() {
        let (head, rest) = bytes.split_at(split);
        accepts(spec, &[head, rest], &expected);
    }
}

#[test]
fn zstd_rejects_incomplete_units_even_after_all_pixels_arrive() {
    let spec = spec(BlockEncoding::Zstd, 16, 1);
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
    let spec = spec(BlockEncoding::Zstd, 1, 1);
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
    rejects(spec, &encode(BlockEncoding::Zstd, &[1, 2]));
}

#[test]
fn zstd_wraps_history_across_flushed_blocks() {
    // Force cross-block matches in a small window. After every flush the
    // resulting prefix must already be readable, including after the ring wraps.
    let spec = spec(BlockEncoding::Zstd, 173, 40);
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
    assert_eq!(decoder.finish().unwrap().height, spec.height);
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
    let spec = spec(BlockEncoding::Zstd, 1, 17);
    let mut dec = StreamBlockDecoder::new(spec).unwrap();
    assert_eq!(dec.push_bytes(&bytes[..11]).unwrap(), 2);
    assert_eq!(dec.push_bytes(&bytes[11..14]).unwrap(), 2);
    assert_eq!(dec.push_bytes(&bytes[14..]).unwrap(), 17);
    assert_eq!(dec.finish().unwrap().buf, b"ABCCCCCCCCCCCCCCC");
}

#[test]
fn unrepresentable_block_dimensions_are_rejected_before_decoding() {
    let huge = BlockSpec {
        layout: crate::SampleLayout::Interleaved { spp: u16::MAX },
        ..spec(BlockEncoding::Lzw, u32::MAX, u32::MAX)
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
    let spec = spec(BlockEncoding::Zstd, 512, 256);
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
        let block = dec.finish().unwrap();
        assert_eq!(block.height, 256);
        assert_eq!(block.buf, raw);
    }
}

#[test]
fn block_maximum_size_checks_headers_and_regenerated_bytes() {
    let header = [0x28, 0xb5, 0x2f, 0xfd, 0, 0]; // 1 KiB window, no FCS
    for block_type in 0..3 {
        let oversized = (1025u32 << 3) | (block_type << 1) | 1;
        let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Zstd, 1025, 1)).unwrap();
        dec.push_bytes(&header).unwrap();
        assert!(dec.push_bytes(&oversized.to_le_bytes()[..3]).is_err());
        assert!(dec.finish().is_err());
    }
    // Compressed block with 1025 RLE literals and zero sequences.
    rejects(
        spec(BlockEncoding::Zstd, 1025, 1),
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
        predictor: SampleEncoding::HorizontalInt,
        ..spec(BlockEncoding::Zstd, 8, 2)
    };
    let expected = [1, 3, 6, 10, 15, 21, 28, 36];
    let mut dec = StreamBlockDecoder::new(spec).unwrap();
    assert_eq!(dec.push_bytes(&first).unwrap(), 1);
    assert_eq!(dec.row_bytes(0), &expected);
    assert_eq!(dec.push_bytes(&second).unwrap(), 2);
    assert_eq!(dec.row_bytes(1), &expected);
    assert_eq!(dec.finish().unwrap().height, 2);
    check_chunks(spec, &frame, &expected.repeat(2), 1);
}

#[test]
fn last_row_is_visible_before_checksum_validation() {
    let raw = samples(256);
    let frame = with_checksum(&raw);
    let (body, trailer) = frame.split_at(frame.len() - 4);
    let spec = spec(BlockEncoding::Zstd, 16, 16);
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
        check_chunks(
            spec(BlockEncoding::Lzw, 65, 131),
            &pack(&codes),
            &raw,
            chunk,
        );
    }
}

/// Independent whole-buffer TIFF LZW oracle (MSB-first, early change): decodes into `dst`,
/// stopping when it is full, and returns the bytes written.
fn lzw_oracle(src: &[u8], dst: &mut [u8]) -> Result<usize, weezl::LzwError> {
    let mut decoder = weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
    let (mut read, mut written) = (0, 0);
    // `decode_bytes` may return before filling `dst` (e.g. after a clear code); keep going
    // until the stream ends, the input runs out, or `dst` is full.
    while written < dst.len() {
        let result = decoder.decode_bytes(&src[read..], &mut dst[written..]);
        read += result.consumed_in;
        written += result.consumed_out;
        match result.status? {
            weezl::LzwStatus::Done | weezl::LzwStatus::NoProgress => break,
            weezl::LzwStatus::Ok if result.consumed_in == 0 && result.consumed_out == 0 => break,
            weezl::LzwStatus::Ok => {}
        }
    }
    Ok(written)
}

// The LZW oracle stops at destination capacity. One extra byte distinguishes
// an overflowing stream from an exact tile.
fn reference_filtered(codec: BlockEncoding, bytes: &[u8], size: usize) -> Option<Vec<u8>> {
    match codec {
        BlockEncoding::Lzw => {
            let mut dst = vec![0; size + 1];
            let n = lzw_oracle(bytes, &mut dst).ok()?;
            dst.truncate(n);
            Some(dst)
        }
        BlockEncoding::Zstd => ::zstd::bulk::decompress(bytes, size + 1).ok(),
        _ => unreachable!(),
    }
}

#[test]
fn seeded_chunk_splits_and_mutations_keep_watermarks_monotone() {
    let mut seed = 0xd1b5_4a32_d192_ed03;
    for codec in [BlockEncoding::Lzw, BlockEncoding::Zstd] {
        for (predictor, sample_type) in [
            (SampleEncoding::None, SampleType::Uint8),
            (SampleEncoding::HorizontalInt, SampleType::Uint16),
            (SampleEncoding::FloatingPoint, SampleType::Float32),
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
                        break;
                    }
                    rest = &rest[n..];
                }
                let push_failed = !rest.is_empty();
                let result = dec.finish();
                assert!(!push_failed || result.is_err());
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
                    let block = result.unwrap();
                    assert_eq!(block.height, spec.height);
                    let pixels = block.buf;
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
                } else if let Ok(block) = result {
                    assert_eq!(block.height, spec.height);
                }
            }
        }
    }
}

#[test]
fn concatenated_frame_content_size_must_fit_remaining_output() {
    let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Zstd, 1, 2)).unwrap();
    dec.push_bytes(&encode(BlockEncoding::Zstd, &[42])).unwrap();
    assert_eq!(dec.watermark(), 1);
    let two_byte_frame_header = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 2];
    assert!(dec.push_bytes(&two_byte_frame_header).is_err());
    assert_eq!(dec.row_bytes(0), &[42]);
    assert!(dec.finish().is_err());
}

#[test]
fn unsupported_predictor_errors_report_block_compression() {
    for codec in [BlockEncoding::Raw, BlockEncoding::Lzw, BlockEncoding::Zstd] {
        for (predictor, sample_type) in [
            (SampleEncoding::HorizontalInt, SampleType::Float64),
            (SampleEncoding::FloatingPoint, SampleType::Uint8),
        ] {
            for height in [0, 1] {
                let spec = BlockSpec {
                    predictor,
                    sample_type,
                    ..spec(codec, 4, height)
                };
                let result = StreamBlockDecoder::new(spec);
                assert!(
                    matches!(
                        result,
                        Err(FormatError::UnsupportedCodec {
                            compression,
                            predictor: p,
                            sample_type: t,
                        }) if compression == codec && p == predictor && t == sample_type
                    ),
                    "{codec:?} {predictor:?} h={height}: {}",
                    result.is_ok()
                );
            }
        }
    }
}

#[test]
fn window_push_bytes_short_consumption_poisons_decoder() {
    for codec in [BlockEncoding::Raw, BlockEncoding::Deflate] {
        let spec = spec(codec, 16, 64);
        let raw = samples(16 * 64);
        let input = match codec {
            BlockEncoding::Raw => raw.clone(),
            BlockEncoding::Deflate => zlib(&raw),
            _ => unreachable!(),
        };
        let mut dec =
            StreamBlockDecoder::with_mode(spec, vec![], None, SinkMode::Window { rows: 1 })
                .unwrap();
        assert!(
            matches!(dec.push_bytes(&input), Err(FormatError::InvalidWindow)),
            "{codec:?} should fail with InvalidWindow"
        );
        dec.ack_rows(dec.watermark());
        assert!(matches!(dec.push_bytes(&[]), Err(FormatError::FailedBlock)));
        assert!(matches!(
            dec.push_partial(&[]),
            Err(FormatError::FailedBlock)
        ));
        assert!(matches!(
            dec.finish_in_place(),
            Err(FormatError::FailedBlock)
        ));
    }
    // Zstd emits on block/frame boundaries, so fill the window with a first frame and
    // deliver a second frame via push_bytes while the window is full.
    let zspec = spec(BlockEncoding::Zstd, 16, 64);
    let zraw = samples(16 * 64);
    let zfirst = encode(BlockEncoding::Zstd, &zraw[..512]);
    let zsecond = encode(BlockEncoding::Zstd, &zraw[512..]);
    let mut zdec =
        StreamBlockDecoder::with_mode(zspec, vec![], None, SinkMode::Window { rows: 1 }).unwrap();
    let _ = zdec.push_partial(&zfirst).unwrap();
    assert!(zdec.window_full());
    assert!(matches!(
        zdec.push_bytes(&zsecond),
        Err(FormatError::InvalidWindow)
    ));
    zdec.ack_rows(zdec.watermark());
    assert!(matches!(
        zdec.push_partial(&[]),
        Err(FormatError::FailedBlock)
    ));
    assert!(matches!(
        zdec.finish_in_place(),
        Err(FormatError::FailedBlock)
    ));

    // When input fits within the window, push_bytes succeeds normally.
    let mut dec = StreamBlockDecoder::with_mode(
        spec(BlockEncoding::Raw, 4, 2),
        vec![],
        None,
        SinkMode::Window { rows: 1 },
    )
    .unwrap();
    assert_eq!(dec.push_bytes(&[1, 2, 3, 4]).unwrap(), 1);
    dec.ack_rows(1);
    assert_eq!(dec.push_bytes(&[5, 6, 7, 8]).unwrap(), 2);
    dec.finish_in_place().unwrap();
}

#[test]
fn with_stop_row_zero_then_nonzero_resets_stopped_state() {
    for codec in [
        BlockEncoding::Raw,
        BlockEncoding::Deflate,
        BlockEncoding::Zstd,
    ] {
        let spec = spec(codec, 8, 8);
        let raw = samples(64);
        let input = match codec {
            BlockEncoding::Raw => raw.clone(),
            BlockEncoding::Deflate => zlib(&raw),
            _ => encode(codec, &raw),
        };
        let mut dec = StreamBlockDecoder::new(spec)
            .unwrap()
            .with_stop_row(Some(0))
            .with_stop_row(Some(5));
        assert!(!dec.is_stopped());
        assert_eq!(dec.stop_row(), 5);
        assert_eq!(dec.push_bytes(&input).unwrap(), 5);
        assert!(dec.is_stopped());
        let block = dec.finish().unwrap();
        assert_eq!(block.rows, 5);
        assert_eq!(block.rows_bytes(0..5), &raw[..40]);

        let mut full = StreamBlockDecoder::new(spec)
            .unwrap()
            .with_stop_row(Some(0))
            .with_stop_row(None);
        assert!(!full.is_stopped());
        assert_eq!(full.stop_row(), 8);
        assert_eq!(full.push_bytes(&input).unwrap(), 8);
        assert!(!full.is_stopped());
        let block = full.finish().unwrap();
        assert_eq!(block.rows, 8);
        assert_eq!(block.rows_bytes(0..8), &raw[..]);
    }
}

// Characterization of each codec's end-of-stream policy: what happens to bytes
// after a complete block, to output past the block size, and to a missing
// end-of-stream marker. JPEG's cases live beside its fixtures in codec/jpeg.rs.

fn zlib(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

// Push each part separately, then require a complete block equal to `expected`.
fn accepts(spec: BlockSpec, parts: &[&[u8]], expected: &[u8]) {
    let mut dec = StreamBlockDecoder::new(spec).unwrap();
    for part in parts {
        dec.push_bytes(part).unwrap();
    }
    let block = dec.finish().unwrap();
    assert_eq!(block.height, spec.height);
    assert_eq!(block.buf, expected);
}

#[test]
fn raw_ignores_trailing_and_oversized_input() {
    let spec = spec(BlockEncoding::Raw, 2, 2);
    accepts(spec, &[b"ABCDxyz"], b"ABCD");
    accepts(spec, &[b"ABCD", b"xyz"], b"ABCD");
    rejects(spec, b"ABC");
}

#[test]
fn deflate_ignores_trailing_bytes_and_oversized_output() {
    let spec = spec(BlockEncoding::Deflate, 2, 2);
    let exact = zlib(b"ABCD");
    accepts(spec, &[&exact, b"junk"], b"ABCD");
    for chunk in CHUNKS {
        let junk = [&exact[..], b"junk"].concat();
        accepts(spec, &junk.chunks(chunk).collect::<Vec<_>>(), b"ABCD");
        let long = zlib(b"ABCDEFGH");
        accepts(spec, &long.chunks(chunk).collect::<Vec<_>>(), b"ABCD");
    }
}

#[test]
fn deflate_accepts_complete_rows_without_end_of_stream() {
    let spec = spec(BlockEncoding::Deflate, 2, 2);
    let exact = zlib(b"ABCD");
    let (body, adler) = exact.split_at(exact.len() - 4);
    accepts(spec, &[body], b"ABCD");
    // Once every row is present the checksum is no longer consulted.
    let mut corrupt = adler.to_vec();
    corrupt[3] ^= 1;
    accepts(spec, &[body, &corrupt], b"ABCD");
    // A short stream is still a truncated block, ended or not.
    let short = zlib(b"AB");
    for bytes in [&short[..], &short[..short.len() - 4]] {
        let mut dec = StreamBlockDecoder::new(spec).unwrap();
        dec.push_bytes(bytes).unwrap();
        assert!(matches!(
            dec.finish(),
            Err(FormatError::TruncatedBlock {
                decoded_rows: 1,
                expected_rows: 2
            })
        ));
    }
}

#[test]
fn lzw_ignores_bytes_after_eoi_but_rejects_codes_past_a_full_block() {
    let spec = spec(BlockEncoding::Lzw, 1, 2);
    let ended = pack(&[256, 65, 66, 257].map(|c| (c, 9)));
    accepts(spec, &[&ended, &[0xff; 16]], b"AB");
    // Without EOI, a control code or partial code after the last row is harmless.
    let cleared = pack(&[256, 65, 66, 256].map(|c| (c, 9)));
    accepts(spec, &[&cleared], b"AB");
    // A further data code is oversized output, even when pushed separately.
    let long = pack(&[256, 65, 66, 67].map(|c| (c, 9)));
    rejects(spec, &long);
    let mut dec = StreamBlockDecoder::new(spec).unwrap();
    assert_eq!(dec.push_bytes(&long[..4]).unwrap(), 2);
    assert!(matches!(
        dec.push_bytes(&long[4..]),
        Err(FormatError::Lzw("phrase exceeds TIFF block size"))
    ));
}

#[test]
fn lzw_publishes_no_rows_from_a_failing_push() {
    let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Lzw, 1, 4)).unwrap();
    assert!(
        dec.push_bytes(&pack(&[256, 65, 66, 300].map(|c| (c, 9))))
            .is_err()
    );
    assert_eq!(dec.watermark(), 0);
}

#[test]
fn zstd_accepts_only_skippable_frames_after_a_complete_block() {
    let spec = spec(BlockEncoding::Zstd, 1, 2);
    let exact = encode(BlockEncoding::Zstd, b"AB");
    accepts(spec, &[&exact, &skippable(&[7; 9])], b"AB");
    rejects(spec, &[&exact[..], b"junk"].concat());
    rejects(spec, &[&exact[..], b"j"].concat());
    rejects(
        spec,
        &[&exact[..], &encode(BlockEncoding::Zstd, b"C")].concat(),
    );
}

// ---------------------------------------------------------------------------
// Early stop (`stop_row`)
// ---------------------------------------------------------------------------

const EARLY_STOP_CODECS: [BlockEncoding; 4] = [
    BlockEncoding::Raw,
    BlockEncoding::Deflate,
    BlockEncoding::Lzw,
    BlockEncoding::Zstd,
];

const EARLY_STOP_PREDICTORS: [(SampleEncoding, SampleType); 5] = [
    (SampleEncoding::None, SampleType::Uint8),
    (SampleEncoding::HorizontalInt, SampleType::Uint8),
    (SampleEncoding::HorizontalInt, SampleType::Uint16),
    (SampleEncoding::HorizontalInt, SampleType::Uint32),
    (SampleEncoding::FloatingPoint, SampleType::Float32),
];

fn encode_any(codec: BlockEncoding, bytes: &[u8]) -> Vec<u8> {
    match codec {
        BlockEncoding::Raw => bytes.to_vec(),
        BlockEncoding::Deflate => zlib(bytes),
        _ => encode(codec, bytes),
    }
}

struct StopRun {
    block: DecodedBlock,
    marks: Vec<u32>,
    /// Whether the decoder reported `is_stopped` just before `finish`.
    stopped: bool,
    /// Input offset at which the decoder first reported stopped.
    stopped_at: Option<usize>,
}

/// Push `bytes` in `chunk`-sized pieces with horizon `stop`, checking every published row
/// against `expected` and that the watermark never crosses the horizon.
fn run_stop(
    spec: BlockSpec,
    bytes: &[u8],
    expected: &[u8],
    chunk: usize,
    stop: Option<u32>,
) -> StopRun {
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
    let stopped = dec.is_stopped();
    let block = dec.finish().unwrap();
    assert_eq!(block.rows, horizon);
    assert_eq!(block.height, spec.height);
    StopRun {
        block,
        marks,
        stopped,
        stopped_at,
    }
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
                        let run = run_stop(spec, &bytes, &raw, chunk, Some(stop));
                        assert!(run.stopped, "{codec:?} stop {stop}");
                        if matches!(codec, BlockEncoding::Raw) {
                            let at = run.stopped_at.unwrap_or(0);
                            assert!(at <= stop as usize * stride + chunk);
                        }
                        let limit = stop as usize * stride;
                        assert_eq!(run.block.rows_bytes(0..stop), &raw[..limit]);
                        // Nothing past the horizon was written or un-predicted, by any
                        // codec: a phrase or block crossing it is cut at the horizon.
                        for (i, &b) in run.block.buf.iter().enumerate().skip(limit) {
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
                let full = run_stop(spec, &bytes, &raw, chunk, None);
                assert!(!full.stopped);
                assert_eq!(full.block.buf, raw);
                for stop in [spec.height, spec.height + 1, u32::MAX] {
                    let run = run_stop(spec, &bytes, &raw, chunk, Some(stop));
                    assert!(!run.stopped && run.stopped_at.is_none());
                    assert_eq!(run.marks, full.marks, "{codec:?} stop {stop}");
                    assert_eq!(run.block.buf, full.block.buf);
                }
            }
        }
    }
}

#[test]
fn whole_block_horizon_keeps_nones_strictness() {
    // `Some(height)` must behave like `None`: a stream missing rows is an error.
    for codec in [
        BlockEncoding::Deflate,
        BlockEncoding::Zstd,
        BlockEncoding::Raw,
    ] {
        let spec = spec(codec, 32, 16);
        let raw = samples(spec.total_decoded_bytes().unwrap());
        let bytes = encode_any(codec, &raw);
        for stop in [None, Some(16), Some(17)] {
            let mut dec = StreamBlockDecoder::new(spec).unwrap().with_stop_row(stop);
            dec.push_bytes(&bytes[..bytes.len() / 2]).unwrap();
            assert!(dec.finish().is_err(), "{codec:?} {stop:?}");
        }
    }
}

#[test]
fn stopped_decoder_ignores_trailing_input_and_finishes_without_trailer() {
    for codec in EARLY_STOP_CODECS {
        // Several Zstd blocks (128 KiB of output each), so a short horizon ends early.
        let spec = BlockSpec {
            predictor: SampleEncoding::HorizontalInt,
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
        let block = dec.finish().unwrap();
        assert_eq!(block.rows, 8);
        let stride = spec.row_stride_bytes().unwrap();
        assert_eq!(block.rows_bytes(0..8), &raw[..8 * stride]);
    }
}

#[test]
fn horizon_grows_monotonically_until_the_decoder_stops() {
    for codec in EARLY_STOP_CODECS {
        let spec = BlockSpec {
            predictor: SampleEncoding::HorizontalInt,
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
        let block = dec.finish().unwrap();
        assert_eq!(block.rows, 40);
        assert_eq!(block.rows_bytes(0..40), &raw[..40 * stride]);

        // Raised to the whole block before stopping: identical to `None`.
        let mut dec = StreamBlockDecoder::new(spec)
            .unwrap()
            .with_stop_row(Some(4));
        assert!(dec.extend_stop_row(None));
        for part in bytes.chunks(17) {
            dec.push_bytes(part).unwrap();
        }
        let block = dec.finish().unwrap();
        assert_eq!(block.rows, 64);
        assert_eq!(block.buf, raw);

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
        predictor: SampleEncoding::HorizontalInt,
        sample_type: SampleType::Uint16,
        ..spec(BlockEncoding::Deflate, 256, 1024)
    };
    let mut raw = Vec::with_capacity(spec.total_decoded_bytes().unwrap());
    for y in 0..1024u32 {
        for x in 0..256u32 {
            let v = (1000 + (x * 7 + y * 3) % 500 + (x ^ y) % 13) as u16;
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let bytes = encode_any(BlockEncoding::Deflate, &predict(spec, &raw));
    let run = run_stop(spec, &bytes, &raw, 1024, Some(64));
    assert_eq!(run.block.rows, 64);
    let at = run.stopped_at.unwrap();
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
        predictor: SampleEncoding::HorizontalInt,
        sample_type: SampleType::Uint16,
        ..spec(BlockEncoding::Zstd, 256, 256)
    };
    let stride = spec.row_stride_bytes().unwrap();
    let total = spec.total_decoded_bytes().unwrap();
    assert_eq!(total, 128 * 1024);
    let mut noise = 0x2545_f491_4f6c_dd1d_u64;
    let compressed: Vec<u8> = samples(total);
    let raw_block: Vec<u8> = (0..total)
        .map(|_| {
            noise ^= noise << 13;
            noise ^= noise >> 7;
            noise ^= noise << 17;
            noise as u8
        })
        .collect();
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
            undo_horizontal_predictor(row, spec.sample_type, 1, spec.byte_order, spec.encoding)
                .unwrap();
        }
        for (stop, chunk) in [(16, bytes.len()), (16, 97), (1, bytes.len()), (255, 4096)] {
            let mut dec = StreamBlockDecoder::new(spec)
                .unwrap()
                .with_stop_row(Some(stop));
            for part in bytes.chunks(chunk) {
                dec.push_bytes(part).unwrap();
            }
            let limit = stop as usize * stride;
            assert_eq!(
                dec.zstd_regenerated(),
                Some(limit),
                "{name} stop {stop}: regenerated past the horizon"
            );
            let block = dec.finish().unwrap();
            assert_eq!(block.rows, stop, "{name}");
            assert_eq!(block.rows_bytes(0..stop), &expected[..limit], "{name}");
            assert!(block.buf[limit..].iter().all(|&b| b == 0));
        }
        let mut full = StreamBlockDecoder::new(spec).unwrap();
        full.push_bytes(&bytes).unwrap();
        assert_eq!(full.zstd_regenerated(), Some(total), "{name}");
        assert_eq!(full.finish().unwrap().buf, expected);
    }
}

#[test]
fn lzw_cuts_a_phrase_that_crosses_the_horizon() {
    // Periodic, never-zero bytes grow long LZW phrases (and KwKwK codes), so most
    // horizons fall inside a phrase. Not one byte may land past the horizon.
    for predictor in [SampleEncoding::None, SampleEncoding::HorizontalInt] {
        let spec = BlockSpec {
            predictor,
            ..spec(BlockEncoding::Lzw, 61, 128)
        };
        let raw: Vec<u8> = (0..spec.total_decoded_bytes().unwrap())
            .map(|i| (i % 251) as u8 + 1)
            .collect();
        let bytes = encode(BlockEncoding::Lzw, &predict(spec, &raw));
        let stride = spec.row_stride_bytes().unwrap();
        for stop in 1..128 {
            for chunk in [1, 13, bytes.len()] {
                let mut dec = StreamBlockDecoder::new(spec)
                    .unwrap()
                    .with_stop_row(Some(stop));
                for part in bytes.chunks(chunk) {
                    dec.push_bytes(part).unwrap();
                }
                let block = dec.finish().unwrap();
                assert_eq!(block.rows, stop);
                let limit = stop as usize * stride;
                assert_eq!(
                    &block.buf[..limit],
                    &raw[..limit],
                    "{predictor:?} stop {stop}"
                );
                assert!(
                    block.buf[limit..].iter().all(|&b| b == 0),
                    "{predictor:?} stop {stop} chunk {chunk}: bytes past the horizon"
                );
            }
        }
    }
}

#[test]
fn deflate_stop_keeps_the_ignore_trailing_policy() {
    // Early stop must not change main's DEFLATE policy for full-height blocks.
    let spec = spec(BlockEncoding::Deflate, 2, 2);
    let exact = zlib(b"ABCD");
    let run_all = |stop| {
        let mut dec = StreamBlockDecoder::new(spec).unwrap().with_stop_row(stop);
        dec.push_bytes(&exact[..exact.len() - 4]).unwrap();
        dec.finish().unwrap()
    };
    assert_eq!(run_all(None).buf, b"ABCD");
    assert_eq!(run_all(Some(2)).buf, b"ABCD");
    assert_eq!(run_all(Some(1)).rows, 1);
}

#[test]
fn window_drains_high_expansion_input_without_overwriting_live_predictor_rows() {
    for compression in [
        BlockEncoding::Raw,
        BlockEncoding::Deflate,
        BlockEncoding::Lzw,
        BlockEncoding::Zstd,
    ] {
        for (sample_type, predictor) in [
            (SampleType::Uint16, SampleEncoding::HorizontalInt),
            (SampleType::Float32, SampleEncoding::FloatingPoint),
        ] {
            let spec = BlockSpec {
                predictor,
                sample_type,
                ..spec(compression, 23, 73)
            };
            let stride = spec.row_stride_bytes().unwrap();
            let expected: Vec<u8> = (0..stride * 73).map(|i| (i % 13) as u8).collect();
            let filtered = predict(spec, &expected);
            let input = match compression {
                BlockEncoding::Zstd => with_checksum(&filtered),
                BlockEncoding::Deflate => zlib(&filtered),
                BlockEncoding::Lzw => encode(compression, &filtered),
                _ => filtered,
            };
            for window in [1u32, 3, 11] {
                for chunk_size in [7, input.len()] {
                    let mut dec = StreamBlockDecoder::with_mode(
                        spec,
                        vec![],
                        None,
                        SinkMode::Window { rows: window },
                    )
                    .unwrap();
                    let mut offset = 0;
                    let mut exported = 0;
                    while offset != input.len() || exported != spec.height {
                        let end = input.len().min(offset + chunk_size);
                        let consumed = dec.push_partial(&input[offset..end]).unwrap();
                        offset += consumed;
                        let live = dec.exportable_rows();
                        assert_eq!(live.start, exported);
                        assert!(live.len() <= window as usize);
                        if dec.window_full() {
                            assert_eq!(dec.push_partial(&input[offset..end]).unwrap(), 0);
                        }
                        let count = live.len().min(2);
                        assert!(
                            consumed != 0 || count != 0,
                            "{compression:?} made no progress"
                        );
                        let next = exported + count as u32;
                        assert_eq!(
                            dec.rows_bytes(exported..next),
                            &expected[exported as usize * stride..next as usize * stride]
                        );
                        exported = next;
                        dec.ack_rows(exported);
                    }
                    dec.finish_in_place().unwrap();
                    assert_eq!(dec.into_buffer().len(), window as usize * stride);
                }
            }
        }
    }
}

#[test]
fn window_refuses_jpeg_and_out_of_window_reads() {
    assert!(matches!(
        StreamBlockDecoder::with_mode(
            spec(BlockEncoding::Jpeg, 2, 3),
            vec![],
            None,
            SinkMode::Window { rows: 1 }
        ),
        Err(FormatError::InvalidWindow)
    ));
    let mut dec = StreamBlockDecoder::with_mode(
        spec(BlockEncoding::Raw, 2, 3),
        vec![],
        None,
        SinkMode::Window { rows: 1 },
    )
    .unwrap();
    assert_eq!(dec.push_partial(b"aabbcc").unwrap(), 2);
    dec.ack_rows(1);
    assert_eq!(dec.push_partial(b"bbcc").unwrap(), 2);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dec.row_bytes(0))).is_err());
}

#[test]
fn window_rejects_zstd_history_above_worker_limit() {
    let spec = spec(BlockEncoding::Zstd, 64, 64);
    let mut dec =
        StreamBlockDecoder::with_mode(spec, vec![], None, SinkMode::Window { rows: 1 }).unwrap();
    dec.set_zstd_window_limit(512);
    let data = encode(BlockEncoding::Zstd, &vec![0; 4096]);
    assert!(matches!(
        dec.push_partial(&data),
        Err(FormatError::ZstdDecode(_))
    ));
}

#[test]
fn zstd_window_cannot_extend_a_block_already_cut_beyond_its_published_rows() {
    let spec = spec(BlockEncoding::Zstd, 16, 128);
    let expected = vec![7; 16 * 128];
    let input = encode(BlockEncoding::Zstd, &expected);
    let mut dec = StreamBlockDecoder::with_mode(spec, vec![], None, SinkMode::Window { rows: 1 })
        .unwrap()
        .with_stop_row(Some(96));
    let mut pos = dec.push_partial(&input).unwrap();
    assert_eq!(dec.watermark(), 1);
    assert!(!dec.is_stopped());
    assert_eq!(dec.zstd_regenerated(), Some(96 * 16));
    assert!(!dec.extend_stop_row(Some(128)));
    while !dec.is_stopped() {
        dec.ack_rows(dec.watermark());
        pos += dec.push_partial(&input[pos..]).unwrap();
    }
    assert_eq!(dec.watermark(), 96);
    assert_eq!(pos, input.len());
    dec.finish_in_place().unwrap();
}

#[test]
fn internal_masks_unpack_msb_first_with_per_row_padding_in_all_lossless_codecs() {
    let (w, h) = (19_u32, 37_u32);
    let packed = samples((w.div_ceil(8) * h) as usize);
    let expected: Vec<_> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| {
            if packed[(y * w.div_ceil(8) + x / 8) as usize] & (0x80 >> (x % 8)) != 0 {
                255
            } else {
                0
            }
        })
        .collect();
    for codec in [
        BlockEncoding::Raw,
        BlockEncoding::Deflate,
        BlockEncoding::Lzw,
        BlockEncoding::Zstd,
    ] {
        let input = match codec {
            BlockEncoding::Raw => packed.clone(),
            BlockEncoding::Deflate => {
                let mut writer =
                    flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
                writer.write_all(&packed).unwrap();
                writer.finish().unwrap()
            }
            _ => encode(codec, &packed),
        };
        let block = BlockSpec {
            sample_type: SampleType::Uint1,
            interpretation: crate::SampleInterpretation::Mask,
            ..spec(codec, w, h)
        };
        for chunk in [1, 7, 1024] {
            check_chunks(block, &input, &expected, chunk);
        }
    }
}

fn raw_deflate(bytes: &[u8], level: flate2::Compression) -> Vec<u8> {
    let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), level);
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn raw_deflate_decodes_single_chunk_and_split_first_chunks() {
    let (w, h) = (32_u32, 16_u32);
    let expected = samples((w * h) as usize);
    let block = spec(BlockEncoding::Deflate, w, h);

    for level in [
        flate2::Compression::none(),
        flate2::Compression::fast(),
        flate2::Compression::default(),
    ] {
        let compressed = raw_deflate(&expected, level);
        // Single chunk
        accepts(block, &[&compressed], &expected);
        // 1-byte first chunk, then rest
        accepts(block, &[&compressed[..1], &compressed[1..]], &expected);
        // 1-byte, 1-byte, then rest
        accepts(
            block,
            &[&compressed[..1], &compressed[1..2], &compressed[2..]],
            &expected,
        );
        // Arbitrary chunk sizes including 1-byte streaming
        for chunk in [1, 2, 3, 7, 64] {
            check_chunks(block, &compressed, &expected, chunk);
        }
        // Windowed sink with 1-byte first chunk
        let mut dec =
            StreamBlockDecoder::with_mode(block, Vec::new(), None, SinkMode::Window { rows: 1 })
                .unwrap();
        let mut decoded = Vec::with_capacity(expected.len());
        let mut chunks: Vec<&[u8]> = vec![&compressed[..1], &compressed[1..]];
        for mut part in chunks.drain(..) {
            while !part.is_empty() {
                let n = dec.push_partial(part).unwrap();
                part = &part[n..];
                let rows = dec.exportable_rows();
                if !rows.is_empty() {
                    decoded.extend_from_slice(dec.rows_bytes(rows.clone()));
                    dec.ack_rows(rows.end);
                }
            }
        }
        dec.finish_in_place().unwrap();
        let rows = dec.exportable_rows();
        if !rows.is_empty() {
            decoded.extend_from_slice(dec.rows_bytes(rows.clone()));
            dec.ack_rows(rows.end);
        }
        assert_eq!(decoded, expected);
    }
}

#[test]
fn zlib_deflate_and_corrupt_streams_behave_cleanly_with_split_chunks() {
    let (w, h) = (16_u32, 8_u32);
    let expected = samples((w * h) as usize);
    let block = spec(BlockEncoding::Deflate, w, h);
    let wrapped = zlib(&expected);

    // Zlib-wrapped deflate still works across 1-byte and split first chunks
    accepts(block, &[&wrapped], &expected);
    accepts(block, &[&wrapped[..1], &wrapped[1..]], &expected);
    accepts(
        block,
        &[&wrapped[..1], &wrapped[1..2], &wrapped[2..]],
        &expected,
    );
    for chunk in [1, 2, 7] {
        check_chunks(block, &wrapped, &expected, chunk);
    }

    // Corrupt non-zlib garbage fails cleanly (both whole and 1-byte-first)
    let garbage = [0xff_u8, 0xff, 0xff, 0xff, 0x00, 0xaa];
    for parts in [
        vec![&garbage[..]],
        vec![&garbage[..1], &garbage[1..]],
        vec![&garbage[..1], &garbage[1..2], &garbage[2..]],
    ] {
        let mut dec = StreamBlockDecoder::new(block).unwrap();
        let res = parts
            .into_iter()
            .try_for_each(|p| dec.push_bytes(p).map(|_| ()))
            .and_then(|()| dec.finish().map(|_| ()));
        assert!(matches!(res, Err(FormatError::Deflate(_))), "{res:?}");
    }

    // Valid zlib header followed by corrupt body fails cleanly
    let mut bad_body = wrapped.clone();
    bad_body[2] ^= 0xff;
    bad_body[3] ^= 0xff;
    for parts in [
        vec![&bad_body[..]],
        vec![&bad_body[..1], &bad_body[1..2], &bad_body[2..]],
    ] {
        let mut dec = StreamBlockDecoder::new(block).unwrap();
        let res = parts
            .into_iter()
            .try_for_each(|p| dec.push_bytes(p).map(|_| ()))
            .and_then(|()| dec.finish().map(|_| ()));
        assert!(res.is_err(), "expected error for corrupt zlib body");
    }

    // Single truncated byte fails cleanly on finish
    let mut dec = StreamBlockDecoder::new(block).unwrap();
    let _ = dec.push_bytes(&[0x78]);
    assert!(dec.finish().is_err());
}

#[test]
fn oversized_unpacked_block_rejected_before_allocation() {
    use crate::MAX_DECODED_TILE_BYTES;

    assert_eq!(MAX_DECODED_TILE_BYTES, 128 * 1024 * 1024);

    // Just over the 128 MiB cap (128 MiB + 1 byte)
    let just_over = spec(
        BlockEncoding::Deflate,
        (MAX_DECODED_TILE_BYTES + 1) as u32,
        1,
    );
    assert!(matches!(
        StreamBlockDecoder::new(just_over),
        Err(FormatError::BlockTooLarge)
    ));
    assert!(matches!(
        StreamBlockDecoder::with_buffer(just_over, Vec::new()),
        Err(FormatError::BlockTooLarge)
    ));
    assert!(matches!(
        StreamBlockDecoder::with_mode(just_over, Vec::new(), None, SinkMode::Window { rows: 1 }),
        Err(FormatError::BlockTooLarge)
    ));

    // Multi-GiB block that does not overflow usize on 64-bit targets must fail
    // immediately at construction time without attempting to allocate.
    let four_gib = spec(BlockEncoding::Raw, 65_536, 65_536);
    assert_eq!(
        four_gib.total_decoded_bytes().unwrap(),
        4 * 1024 * 1024 * 1024
    );
    assert!(matches!(
        StreamBlockDecoder::new(four_gib),
        Err(FormatError::BlockTooLarge)
    ));

    // A tall strip whose full unpacked size exceeds 128 MiB is rejected in Full
    // mode, but allowed in Window mode when the resident ring fits the cap.
    let tall_strip = spec(BlockEncoding::Deflate, 16_384, 16_384);
    assert_eq!(tall_strip.total_decoded_bytes().unwrap(), 256 * 1024 * 1024);
    assert!(matches!(
        StreamBlockDecoder::new(tall_strip),
        Err(FormatError::BlockTooLarge)
    ));
    assert!(
        StreamBlockDecoder::with_mode(tall_strip, Vec::new(), None, SinkMode::Window { rows: 4 })
            .is_ok()
    );
    assert!(matches!(
        StreamBlockDecoder::with_mode(
            tall_strip,
            Vec::new(),
            None,
            SinkMode::Window { rows: 8193 }
        ),
        Err(FormatError::BlockTooLarge)
    ));
}

#[test]
fn ambiguous_raw_deflate_with_valid_zlib_header_falls_back_cleanly() {
    // 0x7801 % 31 == 0 passes the RFC 1950 zlib header check, yet the stream is
    // valid raw DEFLATE decoding to b"A" and fails zlib decoding before any output.
    let ambiguous: [u8; 11] = [
        0x78, 0x01, 0x00, 0xfe, 0xff, 0x41, 0x01, 0x00, 0x00, 0xff, 0xff,
    ];
    let block = spec(BlockEncoding::Deflate, 1, 1);

    // Whole buffer
    accepts(block, &[&ambiguous], b"A");
    // 1-byte split and 1-byte streaming
    accepts(block, &[&ambiguous[..1], &ambiguous[1..]], b"A");
    accepts(
        block,
        &[&ambiguous[..1], &ambiguous[1..2], &ambiguous[2..]],
        b"A",
    );
    check_chunks(block, &ambiguous, b"A", 1);

    // Window mode (whole buffer and 1-byte chunks)
    for chunk_size in [ambiguous.len(), 1] {
        let mut dec =
            StreamBlockDecoder::with_mode(block, Vec::new(), None, SinkMode::Window { rows: 1 })
                .unwrap();
        let mut decoded = Vec::new();
        for mut part in ambiguous.chunks(chunk_size) {
            while !part.is_empty() {
                let n = dec.push_partial(part).unwrap();
                part = &part[n..];
                let rows = dec.exportable_rows();
                if !rows.is_empty() {
                    decoded.extend_from_slice(dec.rows_bytes(rows.clone()));
                    dec.ack_rows(rows.end);
                }
            }
        }
        dec.finish_in_place().unwrap();
        let rows = dec.exportable_rows();
        if !rows.is_empty() {
            decoded.extend_from_slice(dec.rows_bytes(rows.clone()));
            dec.ack_rows(rows.end);
        }
        assert_eq!(decoded, b"A", "window mode chunk_size={chunk_size}");
    }
}

#[test]
fn tifflzw_whole_block_fast_path_strips_tiles_and_predictors() {
    let shapes = [(5u32, 7u32), (257, 16), (65, 7), (64, 64), (17, 19)];
    let cases = [
        (SampleEncoding::None, SampleType::Uint8),
        (SampleEncoding::HorizontalInt, SampleType::Uint8),
        (SampleEncoding::HorizontalInt, SampleType::Int8),
        (SampleEncoding::HorizontalInt, SampleType::Uint16),
        (SampleEncoding::HorizontalInt, SampleType::Int16),
        (SampleEncoding::HorizontalInt, SampleType::Uint32),
        (SampleEncoding::HorizontalInt, SampleType::Int32),
        (SampleEncoding::HorizontalInt, SampleType::Float32),
        (SampleEncoding::FloatingPoint, SampleType::Float16),
        (SampleEncoding::FloatingPoint, SampleType::Float32),
        (SampleEncoding::FloatingPoint, SampleType::Float64),
        (SampleEncoding::FloatingPoint, SampleType::CFloat32),
        (SampleEncoding::FloatingPoint, SampleType::CFloat64),
    ];
    for &(width, height) in &shapes {
        for &(predictor, sample_type) in &cases {
            for byte_order in [ByteOrder::Little, ByteOrder::Big] {
                for spp in [1u16, 2, 3, 4] {
                    let block = BlockSpec {
                        sample_type,
                        layout: crate::SampleLayout::Interleaved { spp },
                        band_layout: if spp == 1 {
                            BandLayout::Separate
                        } else {
                            BandLayout::Together
                        },
                        predictor,
                        byte_order,
                        ..spec(BlockEncoding::Lzw, width, height)
                    };
                    let raw = samples(block.total_decoded_bytes().unwrap());
                    let compressed = encode(BlockEncoding::Lzw, &predict(block, &raw));

                    let mut dec = StreamBlockDecoder::new(block).unwrap();
                    let consumed = dec.push_partial_chunk(&compressed, true).unwrap();
                    assert_eq!(consumed, compressed.len());
                    assert_eq!(dec.watermark(), height);
                    let decoded = dec.finish().unwrap();
                    assert_eq!(
                        decoded.buf, raw,
                        "tifflzw fast path mismatch: {width}x{height} {predictor:?} {sample_type:?} {byte_order:?} spp={spp}"
                    );
                }
            }
        }
    }
}

#[test]
fn predictor3_decodes_whole_and_split_rows_from_borrowed_input() {
    for sample_type in [
        SampleType::Float16,
        SampleType::Float32,
        SampleType::Float64,
        SampleType::CFloat64,
    ] {
        for byte_order in [ByteOrder::Little, ByteOrder::Big] {
            for spp in [1, 2, 3, 4, 5, 8, 17] {
                let block = BlockSpec {
                    sample_type,
                    byte_order,
                    layout: SampleLayout::Interleaved { spp },
                    predictor: SampleEncoding::FloatingPoint,
                    ..spec(BlockEncoding::Raw, 37, 7)
                };
                let stride = block.row_stride_bytes().unwrap();
                let raw = samples(block.total_decoded_bytes().unwrap());
                let predicted = predict(block, &raw);
                for chunk in [stride, stride + 1, 3 * stride - 1, raw.len()] {
                    check_chunks(block, &predicted, &raw, chunk);
                }
            }
        }
    }
}

#[test]
fn cfloat64_predictor3_round_trips_streaming_and_direct() {
    for byte_order in [ByteOrder::Little, ByteOrder::Big] {
        for spp in [1u16, 3] {
            let block = BlockSpec {
                sample_type: SampleType::CFloat64,
                layout: crate::SampleLayout::Interleaved { spp },
                band_layout: if spp == 1 {
                    BandLayout::Separate
                } else {
                    BandLayout::Together
                },
                predictor: SampleEncoding::FloatingPoint,
                byte_order,
                ..spec(BlockEncoding::Lzw, 13, 5)
            };
            let raw = samples(block.total_decoded_bytes().unwrap());
            let predicted = predict(block, &raw);
            let compressed = encode(BlockEncoding::Lzw, &predicted);

            // Streaming chunked decode
            check_chunks(block, &compressed, &raw, 17);

            // Direct `undo_float_predictor` per-row call
            let stride = block.row_stride_bytes().unwrap();
            let mut direct = predicted.clone();
            let mut scratch = vec![0u8; stride];
            for row in direct.chunks_exact_mut(stride) {
                undo_float_predictor(
                    row,
                    &mut scratch,
                    SampleType::CFloat64,
                    usize::from(spp),
                    byte_order,
                    BlockEncoding::Lzw,
                )
                .unwrap();
            }
            assert_eq!(
                direct, raw,
                "direct CFloat64 P3 mismatch: {byte_order:?} spp={spp}"
            );
        }
    }
}

#[test]
fn tifflzw_whole_block_early_stop_and_hostile_streams() {
    // Early-stop horizon cutting across long LZW phrases on the whole-block fast path.
    for (predictor, sample_type) in [
        (SampleEncoding::None, SampleType::Uint8),
        (SampleEncoding::HorizontalInt, SampleType::Uint16),
        (SampleEncoding::FloatingPoint, SampleType::Float32),
    ] {
        let block = BlockSpec {
            predictor,
            sample_type,
            ..spec(BlockEncoding::Lzw, 61, 64)
        };
        let stride = block.row_stride_bytes().unwrap();
        let raw: Vec<u8> = (0..block.total_decoded_bytes().unwrap())
            .map(|i| (i % 251) as u8 + 1)
            .collect();
        let compressed = encode(BlockEncoding::Lzw, &predict(block, &raw));
        for stop in [1u32, 7, 31, 63] {
            let mut dec = StreamBlockDecoder::new(block)
                .unwrap()
                .with_stop_row(Some(stop));
            assert_eq!(
                dec.push_partial_chunk(&compressed, true).unwrap(),
                compressed.len()
            );
            assert_eq!(dec.watermark(), stop);
            let decoded = dec.finish().unwrap();
            let limit = stop as usize * stride;
            assert_eq!(decoded.rows, stop);
            assert_eq!(&decoded.buf[..limit], &raw[..limit]);
            assert!(
                decoded.buf[limit..].iter().all(|&b| b == 0),
                "{predictor:?} stop={stop}: bytes past horizon were modified"
            );
        }
    }

    // Trailing garbage after EOI is ignored.
    let mut with_trailing = pack(&[256, 65, 66, 257].map(|c| (c, 9)));
    with_trailing.extend_from_slice(&[0xff; 24]);
    let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Lzw, 1, 2)).unwrap();
    assert_eq!(
        dec.push_partial_chunk(&with_trailing, true).unwrap(),
        with_trailing.len()
    );
    assert_eq!(dec.finish().unwrap().buf, b"AB");

    // Complete block without EOI is accepted; truncated block (with or without EOI) is rejected.
    let no_eoi_complete = pack(&[(256, 9), (65, 9), (66, 9)]);
    let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Lzw, 1, 2)).unwrap();
    dec.push_partial_chunk(&no_eoi_complete, true).unwrap();
    assert_eq!(dec.finish().unwrap().buf, b"AB");

    for truncated in [
        pack(&[(256, 9), (65, 9)]),
        pack(&[(256, 9), (65, 9), (257, 9)]),
    ] {
        let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Lzw, 1, 2)).unwrap();
        dec.push_partial_chunk(&truncated, true).unwrap();
        assert!(matches!(
            dec.finish(),
            Err(FormatError::TruncatedBlock {
                decoded_rows: 1,
                expected_rows: 2
            })
        ));
    }

    // Hostile streams: undefined code, non-literal after CLEAR, output overflow -> 0 rows published.
    for (width, codes) in [
        (1, vec![256, 258, 257]),
        (1, vec![256, 65, 300, 257]),
        (2, vec![256, 65, 66, 67, 257]),
        (2, vec![256, 65, 66, 67]),
        (1, vec![256, 65, 256, 258, 257]),
    ] {
        let hostile = pack(&codes.iter().map(|&c| (c, 9)).collect::<Vec<_>>());
        let mut dec = StreamBlockDecoder::new(spec(BlockEncoding::Lzw, width, 1)).unwrap();
        assert!(matches!(
            dec.push_partial_chunk(&hostile, true),
            Err(FormatError::Lzw(_))
        ));
        assert_eq!(dec.watermark(), 0);
        assert!(dec.finish().is_err());
    }
}
