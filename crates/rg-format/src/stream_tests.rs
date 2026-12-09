use super::*;
use cogzilla_codec::PlanarConfig;
use rg_core::ByteOrder;
use std::io::Write;

const CHUNKS: [usize; 5] = [1, 7, 64, 1024, 4096];

fn spec(compression: Compression, width: u32, height: u32) -> BlockSpec {
    BlockSpec {
        width,
        height,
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
    let block = dec.finish().unwrap();
    assert_eq!((block.height, block.stride), (spec.height, stride));
    assert_eq!(block.buf, expected);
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
        encode(Compression::Zstd, &long),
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
    let spec = spec(Compression::Zstd, 1, expected.len() as u32);
    check_chunks(spec, &bytes, &expected, 1);
    // Also split once at every position, so a staged prefix meets a long remainder.
    for split in 0..=bytes.len() {
        let (head, rest) = bytes.split_at(split);
        accepts(spec, &[head, rest], &expected);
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
    let spec = spec(Compression::Zstd, 1, 17);
    let mut dec = StreamBlockDecoder::new(spec).unwrap();
    assert_eq!(dec.push_bytes(&bytes[..11]).unwrap(), 2);
    assert_eq!(dec.push_bytes(&bytes[11..14]).unwrap(), 2);
    assert_eq!(dec.push_bytes(&bytes[14..]).unwrap(), 17);
    assert_eq!(dec.finish().unwrap().buf, b"ABCCCCCCCCCCCCCCC");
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
    assert_eq!(dec.finish().unwrap().height, 2);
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
    let mut dec = StreamBlockDecoder::new(spec(Compression::Zstd, 1, 2)).unwrap();
    dec.push_bytes(&encode(Compression::Zstd, &[42])).unwrap();
    assert_eq!(dec.watermark(), 1);
    let two_byte_frame_header = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 2];
    assert!(dec.push_bytes(&two_byte_frame_header).is_err());
    assert_eq!(dec.row_bytes(0), &[42]);
    assert!(dec.finish().is_err());
}

#[test]
fn unsupported_predictor_errors_report_block_compression() {
    for codec in [Compression::None, Compression::Lzw, Compression::Zstd] {
        for (predictor, sample_type) in [
            (Predictor::HorizontalInt, SampleType::Float64),
            (Predictor::FloatingPoint, SampleType::Uint8),
        ] {
            let spec = BlockSpec {
                predictor,
                sample_type,
                ..spec(codec, 4, 1)
            };
            let raw = vec![0; spec.total_decoded_bytes().unwrap()];
            let input = match codec {
                Compression::None => raw,
                _ => encode(codec, &raw),
            };
            let mut dec = StreamBlockDecoder::new(spec).unwrap();
            let result = dec.push_bytes(&input).and_then(|_| dec.finish());
            assert!(
                matches!(
                    result,
                    Err(FormatError::UnsupportedCodec {
                        compression,
                        predictor: p,
                        sample_type: t,
                    }) if compression == codec && p == predictor && t == sample_type
                ),
                "{codec:?} {predictor:?}: {result:?}"
            );
        }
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
    let spec = spec(Compression::None, 2, 2);
    accepts(spec, &[b"ABCDxyz"], b"ABCD");
    accepts(spec, &[b"ABCD", b"xyz"], b"ABCD");
    rejects(spec, b"ABC");
}

#[test]
fn deflate_ignores_trailing_bytes_and_oversized_output() {
    let spec = spec(Compression::Deflate, 2, 2);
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
    let spec = spec(Compression::Deflate, 2, 2);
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
    let spec = spec(Compression::Lzw, 1, 2);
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
    let mut dec = StreamBlockDecoder::new(spec(Compression::Lzw, 1, 4)).unwrap();
    assert!(
        dec.push_bytes(&pack(&[256, 65, 66, 300].map(|c| (c, 9))))
            .is_err()
    );
    assert_eq!(dec.watermark(), 0);
}

#[test]
fn zstd_accepts_only_skippable_frames_after_a_complete_block() {
    let spec = spec(Compression::Zstd, 1, 2);
    let exact = encode(Compression::Zstd, b"AB");
    accepts(spec, &[&exact, &skippable(&[7; 9])], b"AB");
    rejects(spec, &[&exact[..], b"junk"].concat());
    rejects(spec, &[&exact[..], b"j"].concat());
    rejects(
        spec,
        &[&exact[..], &encode(Compression::Zstd, b"C")].concat(),
    );
}
