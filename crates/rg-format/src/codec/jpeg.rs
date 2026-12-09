use cogzilla_codec::CodecError;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use super::{BlockCodec, Trailing};
use crate::FormatError;
use crate::sink::RowSink;

/// Upper bound on a decoded JPEG block, matching cogzilla-codec's tile cap.
const MAX_DECODED_BLOCK_BYTES: usize = 1 << 30;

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

fn jpeg_err(msg: impl Into<String>) -> FormatError {
    FormatError::Codec(CodecError::Jpeg(msg.into()))
}

/// Splice shared TIFF JPEGTables (tag 347) in front of an abbreviated tile bitstream.
fn merge_tables(tables: &[u8], tile: &[u8]) -> Option<Vec<u8>> {
    if tables.len() < 4 || tile.len() < 2 {
        return None;
    }
    let t_end = if tables.ends_with(&[0xFF, 0xD9]) {
        tables.len() - 2
    } else {
        tables.len()
    };
    let c_start = if tile.starts_with(&[0xFF, 0xD8]) { 2 } else { 0 };
    let mut out = Vec::with_capacity(t_end + tile.len() - c_start);
    out.extend_from_slice(&tables[..t_end]);
    out.extend_from_slice(&tile[c_start..]);
    Some(out)
}

impl BlockCodec for JpegBlockDecoder {
    // The JPEG decoder stops at the image's end marker.
    const TRAILING: Trailing = Trailing::Ignore;

    fn push(&mut self, input: &[u8], _sink: &mut RowSink) -> Result<(), FormatError> {
        self.compressed.extend_from_slice(input);
        Ok(())
    }

    // The whole image decodes at once; construction rejects predictors. This calls zune-jpeg
    // directly (instead of cogzilla-codec's tile dispatcher) so the wasm build does not link
    // the unused predictor / WebP / LERC paths that dispatcher branches into.
    fn finish(&mut self, sink: &mut RowSink) -> Result<(), FormatError> {
        let spec = sink.spec();
        let spp = spec.samples_per_pixel as usize;
        let tile_w = spec.width as usize;
        let tile_h = spec.height as usize;

        let merged = self
            .jpeg_tables
            .take()
            .and_then(|t| merge_tables(&t, &self.compressed));
        let bytes: &[u8] = merged.as_deref().unwrap_or(&self.compressed);

        let opts = DecoderOptions::default()
            .set_max_width(tile_w.next_multiple_of(16))
            .set_max_height(tile_h.next_multiple_of(16));
        let mut dec = JpegDecoder::new_with_options(bytes, opts);
        dec.decode_headers().map_err(|e| jpeg_err(e.to_string()))?;
        let (jw, jh) = dec
            .dimensions()
            .ok_or_else(|| jpeg_err("JPEG header missing dimensions"))?;

        let out_cs = match (spp, spec.photometric) {
            (1, _) => ColorSpace::Luma,
            // Photometric=2 (RGB): keep the stream's own colorspace so zune-jpeg does no
            // conversion (RGB with Adobe transform=0, YCbCr otherwise).
            (3, 2) => dec.get_input_colorspace().unwrap_or(ColorSpace::YCbCr),
            (3, _) => ColorSpace::RGB,
            (4, _) => dec.get_input_colorspace().unwrap_or(ColorSpace::RGBA),
            _ => return Err(jpeg_err(format!("unsupported JPEG band count: {spp}"))),
        };
        if out_cs.num_components() != spp {
            return Err(jpeg_err(format!(
                "JPEG colorspace {out_cs:?} has {} components, expected {spp}",
                out_cs.num_components()
            )));
        }
        jw.checked_mul(jh)
            .and_then(|px| px.checked_mul(spp))
            .filter(|&b| b > 0 && b <= MAX_DECODED_BLOCK_BYTES)
            .ok_or_else(|| {
                jpeg_err(format!("JPEG dimensions {jw}x{jh}x{spp} exceed max decoded block size"))
            })?;
        dec.set_options(opts.jpeg_set_out_colorspace(out_cs));

        let expected = tile_w * tile_h * spp;
        let dst = &mut sink.spare()[..expected];
        if jw == tile_w {
            let out_len = dec.output_buffer_size().unwrap_or(expected);
            if out_len <= expected {
                dec.decode_into(&mut dst[..out_len])
                    .map_err(|e| jpeg_err(e.to_string()))?;
                dst[out_len..].fill(0);
            } else {
                let pixels = dec.decode().map_err(|e| jpeg_err(e.to_string()))?;
                dst.copy_from_slice(&pixels[..expected]);
            }
        } else {
            // MCU-padded or narrower stream: copy row-by-row so rows don't shear.
            let pixels = dec.decode().map_err(|e| jpeg_err(e.to_string()))?;
            let src_stride = jw * spp;
            let dst_stride = tile_w * spp;
            let copy_bytes = jw.min(tile_w) * spp;
            dst.fill(0);
            for y in 0..jh.min(tile_h) {
                let so = y * src_stride;
                if so + copy_bytes > pixels.len() {
                    break;
                }
                dst[y * dst_stride..y * dst_stride + copy_bytes]
                    .copy_from_slice(&pixels[so..so + copy_bytes]);
            }
        }
        self.compressed.clear();
        self.compressed.shrink_to_fit();

        sink.commit(sink.capacity())?;
        Ok(())
    }
}

#[cfg(test)]
mod jpeg_tests {
    use super::*;
    use crate::{BlockSpec, StreamBlockDecoder};
    use cogzilla_codec::{Compression, PlanarConfig, Predictor};
    use cogzilla_raster::SampleType;
    use rg_core::ByteOrder;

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
