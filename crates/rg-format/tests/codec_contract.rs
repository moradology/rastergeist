use rg_core::{ByteOrder, SampleType};
use rg_format::*;
#[cfg(feature = "metadata")]
use std::io::Write;

fn spec(encoding: BlockEncoding) -> BlockSpec {
    BlockSpec {
        width: 8,
        height: 8,
        sample_type: SampleType::Uint8,
        layout: SampleLayout::Interleaved { spp: 1 },
        band_layout: BandLayout::Together,
        byte_order: ByteOrder::Little,
        predictor: SampleEncoding::None,
        interpretation: SampleInterpretation::Gray,
        encoding,
        nodata: None,
    }
}

#[test]
fn block_spec_remains_copy_and_bounded() {
    fn copy<T: Copy>() {}
    copy::<BlockSpec>();
    assert!(size_of::<BlockSpec>() <= 40);
    assert_eq!(size_of::<rg_core::BlockKey>(), 12);
}

#[cfg(feature = "metadata")]
#[test]
fn tiff_spec_translation_matches_legacy() {
    // A constant gray DC block, with one code each for DC=0 and EOB.
    let mut jpeg = vec![0xff, 0xd8, 0xff, 0xdb, 0, 67, 0];
    jpeg.extend([1; 64]);
    for table in [0, 16] {
        jpeg.extend([0xff, 0xc4, 0, 20, table, 1]);
        jpeg.extend([0; 15]);
        jpeg.push(0);
    }
    jpeg.extend([0xff, 0xc0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    jpeg.extend([0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, 0x3f, 0xff, 0xd9]);
    let raw = [128; 64];
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
    z.write_all(&raw).unwrap();
    let lzw = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(&raw)
        .unwrap();
    // First published row under byte-at-a-time input, measured on the legacy decoder.
    for (tag, encoding, expected_first, bytes) in [
        (1, BlockEncoding::Raw, Some(8), raw.to_vec()),
        (8, BlockEncoding::Deflate, Some(7), z.finish().unwrap()),
        (5, BlockEncoding::Lzw, Some(6), lzw),
        (
            50000,
            BlockEncoding::Zstd,
            Some(17),
            zstd::bulk::compress(&raw, 1).unwrap(),
        ),
        (7, BlockEncoding::Jpeg, None, jpeg),
    ] {
        // Single-strip classic TIFF. Exercise the real tag and directory adapters.
        let mut file = b"II*\0\x08\0\0\0\x09\0".to_vec();
        for (id, kind, value) in [
            (256u16, 4u16, 8u32),
            (257, 4, 8),
            (258, 3, 8),
            (259, 3, tag),
            (262, 3, 1),
            (273, 4, 122),
            (277, 3, 1),
            (278, 4, 8),
            (279, 4, bytes.len() as u32),
        ] {
            file.extend(id.to_le_bytes());
            file.extend(kind.to_le_bytes());
            file.extend(1u32.to_le_bytes());
            file.extend(value.to_le_bytes());
        }
        file.extend([0; 4]);
        file.extend(&bytes);
        let index = parse_cog(&file).unwrap();
        let s = BlockSpec::from_ifd(&index.ifds[0], 0, None);
        assert_eq!(s.encoding, encoding);
        assert_eq!(s.interpretation, SampleInterpretation::Gray);
        assert_eq!(s.row_stride_bytes().unwrap(), 8);
        let mut decoder = StreamBlockDecoder::new(s).unwrap();
        let mut first = None;
        for (i, byte) in bytes.iter().enumerate() {
            if decoder.push_bytes(std::slice::from_ref(byte)).unwrap() > 0 {
                first.get_or_insert(i + 1);
            }
        }
        assert_eq!(first, expected_first, "{encoding:?}");
        assert_eq!(decoder.watermark(), if encoding.is_jpeg() { 0 } else { 8 });
        let out = decoder.finish().unwrap();
        assert_eq!((out.stride, out.rows), (8, 8));
        assert_eq!(out.buf, raw);
    }
}

fn chunk(crc32c: Crc32c) -> BlockEncoding {
    BlockEncoding::Chunk(CodecParams {
        compression: ChunkCompression::None,
        crc32c,
    })
}

#[test]
fn codec_capabilities_match_decoder_modes() {
    use BlockEncoding::*;
    for encoding in [
        Raw,
        Deflate,
        Lzw,
        Zstd,
        Jpeg,
        chunk(Crc32c::None),
        chunk(Crc32c::Outer),
    ] {
        let s = spec(encoding);
        let caps = s.caps();
        let window = StreamBlockDecoder::with_mode(s, vec![], None, SinkMode::Window { rows: 2 });
        assert_eq!(window.is_ok(), caps.row_window);
        let mut decoder = StreamBlockDecoder::new(s).unwrap().with_stop_row(Some(2));
        assert_eq!(decoder.stop_row(), if caps.early_stop { 2 } else { 8 });
        assert_eq!(caps.worker, !matches!(encoding, Chunk(_)));
        assert_eq!(caps.frame_header, encoding == Zstd);
        if encoding == chunk(Crc32c::None) {
            assert!(caps.whole_chunk && caps.publish_rows && !caps.early_stop);
            assert_eq!(decoder.push_bytes(&[42; 8]).unwrap(), 1);
        }
    }
}

#[test]
fn checked_chunks_publish_only_after_validation() {
    for crc in [Crc32c::Inner, Crc32c::Outer] {
        let s = spec(chunk(crc));
        assert!(s.caps().verify_before_publish && !s.caps().publish_rows);
        for corrupt in [false, true] {
            let mut decoder = StreamBlockDecoder::new(s).unwrap();
            let data = [7; 64];
            let trailer = (crc32c(&data) ^ u32::from(corrupt)).to_le_bytes();
            assert_eq!(decoder.push_bytes(&data).unwrap(), 0);
            assert_eq!(decoder.push_bytes(&trailer).unwrap(), 0);
            assert_eq!(decoder.finish_in_place().is_err(), corrupt);
            assert_eq!(decoder.watermark(), if corrupt { 0 } else { 8 });
        }
    }
}

#[test]
fn plane_layout_preserves_sample_offsets() {
    let interleaved = SampleLayout::Interleaved { spp: 2 };
    let sequential = SampleLayout::PlaneSequential { planes: 2 };
    for p in 0..3 {
        for band in 0..2 {
            assert_eq!(
                [1, 4, 2, 5, 3, 6][interleaved.plane_offset(band, p, 3).unwrap()],
                [1, 2, 3, 4, 5, 6][sequential.plane_offset(band, p, 3).unwrap()]
            );
        }
    }
}
