use cogzilla_codec::{
    BandData, BlockLayout, Compression, PlanarConfig, Predictor, decode_tile_rows_exact_unmasked,
};
use cogzilla_raster::SampleType;
use rg_core::ByteOrder;

use super::{BlockCodec, Trailing};
use crate::sink::RowSink;
use crate::{FormatError, TiffByteOrder};

fn to_tiff_byte_order(order: ByteOrder) -> TiffByteOrder {
    match order {
        ByteOrder::Little => TiffByteOrder::Little,
        ByteOrder::Big => TiffByteOrder::Big,
    }
}

pub(super) struct JpegBlockDecoder {
    jpeg_tables: Option<Box<[u8]>>,
    compressed: Vec<u8>,
}

impl JpegBlockDecoder {
    pub(super) fn new(jpeg_tables: Option<&[u8]>) -> Self {
        Self {
            jpeg_tables: jpeg_tables.map(|t| t.to_vec().into_boxed_slice()),
            compressed: Vec::new(),
        }
    }
}

impl BlockCodec for JpegBlockDecoder {
    // The JPEG decoder stops at the image's end marker.
    const TRAILING: Trailing = Trailing::Ignore;

    fn push(&mut self, input: &[u8], _sink: &mut RowSink) -> Result<(), FormatError> {
        self.compressed.extend_from_slice(input);
        Ok(())
    }

    // The whole image decodes at once; construction rejects predictors.
    fn finish(&mut self, sink: &mut RowSink) -> Result<(), FormatError> {
        let spec = sink.spec();
        let spp = spec.samples_per_pixel as usize;
        let layout = BlockLayout {
            tile_width: spec.width,
            tile_height: spec.height,
            sample_type: SampleType::Uint8,
            samples_per_pixel: spec.samples_per_pixel,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jpeg,
            predictor: Predictor::None,
            byte_order: to_tiff_byte_order(spec.byte_order),
            photometric: spec.photometric,
            extra_samples: Vec::new(),
            jpeg_tables: self.jpeg_tables.take(),
            is_stripped: false,
            ycbcr: None,
        };
        let decoded =
            decode_tile_rows_exact_unmasked(&self.compressed, &layout, None, spec.height)?;
        self.compressed.clear();
        self.compressed.shrink_to_fit();

        let pixels = (spec.width as usize) * (spec.height as usize);
        if decoded.bands.len() < spp {
            return Err(FormatError::Codec(cogzilla_codec::CodecError::Jpeg(
                format!("JPEG decoded {} bands, expected {spp}", decoded.bands.len()),
            )));
        }

        if spp == 1 {
            match &decoded.bands[0].data {
                BandData::U8 { data, .. } => {
                    if data.len() < pixels {
                        return Err(FormatError::TruncatedBlock {
                            decoded_rows: (data.len() / spec.width.max(1) as usize) as u32,
                            expected_rows: spec.height,
                        });
                    }
                    sink.spare()[..pixels].copy_from_slice(&data[..pixels]);
                }
                _ => {
                    return Err(FormatError::UnsupportedCodec {
                        compression: spec.compression,
                        predictor: spec.predictor,
                        sample_type: spec.sample_type,
                    });
                }
            }
        } else if spp == 3
            && let BandData::RgbU8Channel { rgb, .. } = &decoded.bands[0].data
        {
            let expected = pixels * 3;
            if rgb.len() < expected {
                return Err(FormatError::TruncatedBlock {
                    decoded_rows: (rgb.len() / sink.stride().max(1)) as u32,
                    expected_rows: spec.height,
                });
            }
            sink.spare()[..expected].copy_from_slice(&rgb[..expected]);
        } else {
            let mut band_slices: Vec<&[u8]> = Vec::with_capacity(spp);
            for b in 0..spp {
                match &decoded.bands[b].data {
                    BandData::U8 { data, .. } => {
                        if data.len() < pixels {
                            return Err(FormatError::TruncatedBlock {
                                decoded_rows: (data.len() / spec.width.max(1) as usize) as u32,
                                expected_rows: spec.height,
                            });
                        }
                        band_slices.push(&data[..pixels]);
                    }
                    _ => {
                        return Err(FormatError::UnsupportedCodec {
                            compression: spec.compression,
                            predictor: spec.predictor,
                            sample_type: spec.sample_type,
                        });
                    }
                }
            }
            let dst = sink.spare();
            for i in 0..pixels {
                let off = i * spp;
                for (c, slice) in band_slices.iter().enumerate() {
                    dst[off + c] = slice[i];
                }
            }
        }

        sink.commit(sink.capacity())?;
        Ok(())
    }
}

#[cfg(test)]
mod jpeg_tests {
    use super::*;
    use crate::{BlockSpec, StreamBlockDecoder};

    fn make_dc_jpeg(width: u16, height: u16, comps: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let n_comp = comps.len() as u8;
        assert!(n_comp == 1 || n_comp == 3);
        let bx = (width as usize).div_ceil(8);
        let by = (height as usize).div_ceil(8);

        let mut dqt = vec![0xFF, 0xDB, 0x00, 67, 0x00];
        dqt.extend_from_slice(&[1u8; 64]);

        let mut dht_dc = vec![0xFF, 0xC4, 0x00, 31, 0x00];
        let mut dc_counts = [0u8; 16];
        dc_counts[3] = 12;
        dht_dc.extend_from_slice(&dc_counts);
        dht_dc.extend(0u8..12);

        let mut dht_ac = vec![0xFF, 0xC4, 0x00, 20, 0x10];
        let mut ac_counts = [0u8; 16];
        ac_counts[0] = 1;
        dht_ac.extend_from_slice(&ac_counts);
        dht_ac.push(0x00);

        let sof_len = (8 + 3 * n_comp as u16).to_be_bytes();
        let mut sof = vec![0xFF, 0xC0, sof_len[0], sof_len[1], 8];
        sof.extend_from_slice(&height.to_be_bytes());
        sof.extend_from_slice(&width.to_be_bytes());
        sof.push(n_comp);
        for c in 0..n_comp {
            sof.extend_from_slice(&[c + 1, 0x11, 0x00]);
        }

        let sos_len = (6 + 2 * n_comp as u16).to_be_bytes();
        let mut sos = vec![0xFF, 0xDA, sos_len[0], sos_len[1], n_comp];
        for c in 0..n_comp {
            sos.extend_from_slice(&[c + 1, 0x00]);
        }
        sos.extend_from_slice(&[0x00, 0x3F, 0x00]);

        let mut bits = Vec::new();
        let mut bit_buf = 0u32;
        let mut bit_cnt = 0u8;
        let mut push_bits = |val: u32, len: u8| {
            bit_buf = (bit_buf << len) | (val & ((1u32 << len) - 1));
            bit_cnt += len;
            while bit_cnt >= 8 {
                bit_cnt -= 8;
                let byte = ((bit_buf >> bit_cnt) & 0xFF) as u8;
                bits.push(byte);
                if byte == 0xFF {
                    bits.push(0x00);
                }
            }
        };

        let mut prev_dc = [0i32; 3];
        for _ in 0..(bx * by) {
            for (c, &val) in comps.iter().enumerate() {
                let dc = (val as i32 - 128) * 8;
                let diff = dc - prev_dc[c];
                prev_dc[c] = dc;
                if diff == 0 {
                    push_bits(0, 4);
                } else {
                    let abs = diff.unsigned_abs();
                    let cat = (32 - abs.leading_zeros()) as u8;
                    push_bits(cat as u32, 4);
                    let mag = if diff > 0 {
                        diff as u32
                    } else {
                        ((1i32 << cat) - 1 + diff) as u32
                    };
                    push_bits(mag, cat);
                }
                push_bits(0, 1);
            }
        }
        drop(push_bits);
        if bit_cnt > 0 {
            let pad = 8 - bit_cnt;
            let byte = (((bit_buf << pad) | ((1u32 << pad) - 1)) & 0xFF) as u8;
            bits.push(byte);
            if byte == 0xFF {
                bits.push(0x00);
            }
        }

        let mut standalone = vec![0xFF, 0xD8];
        standalone.extend_from_slice(&dqt);
        standalone.extend_from_slice(&dht_dc);
        standalone.extend_from_slice(&dht_ac);
        standalone.extend_from_slice(&sof);
        standalone.extend_from_slice(&sos);
        standalone.extend_from_slice(&bits);
        standalone.extend_from_slice(&[0xFF, 0xD9]);

        let mut tables = vec![0xFF, 0xD8];
        tables.extend_from_slice(&dqt);
        tables.extend_from_slice(&dht_dc);
        tables.extend_from_slice(&dht_ac);
        tables.extend_from_slice(&[0xFF, 0xD9]);

        let mut abbrev = vec![0xFF, 0xD8];
        abbrev.extend_from_slice(&sof);
        abbrev.extend_from_slice(&sos);
        abbrev.extend_from_slice(&bits);
        abbrev.extend_from_slice(&[0xFF, 0xD9]);

        (standalone, tables, abbrev)
    }

    #[test]
    fn jpeg_1band_grayscale_with_and_without_tables() {
        let (standalone, tables, abbrev) = make_dc_jpeg(16, 16, &[180]);
        let spec = BlockSpec {
            width: 16,
            height: 16,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jpeg,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            nodata: None,
        };

        for (payload, jt) in [
            (standalone.as_slice(), None),
            (abbrev.as_slice(), Some(tables.as_slice())),
        ] {
            let mut dec =
                StreamBlockDecoder::with_buffer_and_jpeg_tables(spec, Vec::new(), jt).unwrap();
            let mid = payload.len() / 2;
            assert_eq!(dec.push_bytes(&payload[..mid]).unwrap(), 0);
            assert_eq!(dec.push_bytes(&payload[mid..]).unwrap(), 0);
            let block = dec.finish().unwrap();
            assert_eq!(block.height, 16);
            for row in 0..16 {
                let bytes = block.row_bytes(row);
                assert_eq!(bytes.len(), 16);
                assert!(bytes.iter().all(|&v| v.abs_diff(180) <= 1));
            }
        }
    }

    #[test]
    fn jpeg_3band_ycbcr_rgb_with_and_without_tables() {
        let (standalone, tables, abbrev) = make_dc_jpeg(16, 16, &[128, 128, 200]);
        let spec = BlockSpec {
            width: 16,
            height: 16,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 3,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jpeg,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 6,
            nodata: None,
        };

        for (payload, jt) in [
            (standalone.as_slice(), None),
            (abbrev.as_slice(), Some(tables.as_slice())),
        ] {
            let mut dec =
                StreamBlockDecoder::with_buffer_and_jpeg_tables(spec, Vec::new(), jt).unwrap();
            assert_eq!(dec.push_bytes(payload).unwrap(), 0);
            let block = dec.finish().unwrap();
            assert_eq!(block.height, 16);
            let row = block.row_bytes(0);
            assert_eq!(row.len(), 16 * 3);
            for px in row.chunks_exact(3) {
                assert!(px[0].abs_diff(229) <= 2, "R={}", px[0]);
                assert!(px[1].abs_diff(77) <= 2, "G={}", px[1]);
                assert!(px[2].abs_diff(128) <= 2, "B={}", px[2]);
            }
        }
    }

    fn gray_spec(side: u32) -> BlockSpec {
        BlockSpec {
            width: side,
            height: side,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jpeg,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            nodata: None,
        }
    }

    fn decode(spec: BlockSpec, payload: &[u8]) -> Result<Vec<u8>, FormatError> {
        let mut dec = StreamBlockDecoder::new(spec)?;
        dec.push_bytes(payload)?;
        Ok(dec.finish()?.buf)
    }

    #[test]
    fn jpeg_rejects_predictors() {
        for predictor in [Predictor::HorizontalInt, Predictor::FloatingPoint] {
            let spec = BlockSpec {
                predictor,
                ..gray_spec(16)
            };
            assert!(matches!(
                StreamBlockDecoder::new(spec),
                Err(FormatError::UnsupportedCodec { predictor: p, .. }) if p == predictor
            ));
        }
    }

    #[test]
    fn jpeg_ignores_trailing_bytes_and_tolerates_missing_eoi() {
        let (full, _, _) = make_dc_jpeg(16, 16, &[180]);
        let trailing = [&full[..], &[7; 32]].concat();
        for payload in [&trailing[..], &full[..full.len() - 2]] {
            let pixels = decode(gray_spec(16), payload).unwrap();
            assert!(pixels.iter().all(|&v| v.abs_diff(180) <= 1));
        }
        // Lenient: cut entropy data still reports a complete block.
        assert!(decode(gray_spec(16), &full[..full.len() - 6]).is_ok());
    }

    #[test]
    fn jpeg_rejects_oversized_images_but_accepts_undersized_ones() {
        let (large, _, _) = make_dc_jpeg(24, 24, &[180]);
        assert!(matches!(
            decode(gray_spec(16), &large),
            Err(FormatError::Codec(_))
        ));
        let (small, _, _) = make_dc_jpeg(8, 8, &[180]);
        assert!(decode(gray_spec(16), &small).is_ok());
    }
}
