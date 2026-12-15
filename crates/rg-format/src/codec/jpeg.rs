use std::borrow::Cow;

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
    pub(super) bound_scratch: bool,
}

impl JpegBlockDecoder {
    pub(super) fn new(jpeg_tables: Option<&[u8]>) -> Self {
        Self {
            jpeg_tables: jpeg_tables.map(|t| t.to_vec().into_boxed_slice()),
            compressed: Vec::new(),
            bound_scratch: false,
        }
    }
}

fn jpeg_err(msg: impl Into<String>) -> FormatError {
    FormatError::Codec(CodecError::Jpeg(msg.into()))
}

/// Header fields used to select a JPEG decoder without touching entropy data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegInfo {
    pub precision: u8,
    /// Low byte of the Start Of Frame marker (for example 0xc0 for baseline).
    pub sof: u8,
    pub components: u8,
    /// Horizontal and vertical sampling packed in the high and low nibbles.
    pub sampling: [u8; 4],
    pub width: u16,
    pub height: u16,
    pub adobe_transform: Option<u8>,
}

// Walk marker segments, never scanning entropy, COM or nested segment payload for markers.
// Retain the transform byte offset so the splice can correct an explicit YCbCr hint.
fn sniff(bytes: &[u8]) -> Option<(JpegInfo, Option<usize>)> {
    let mut pos = 2;
    if !bytes.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut info = None;
    let mut transform = None;
    loop {
        if *bytes.get(pos)? != 0xff {
            return None;
        }
        while bytes.get(pos) == Some(&0xff) {
            pos += 1;
        }
        let marker = *bytes.get(pos)?;
        pos += 1;
        match marker {
            0xda | 0xd9 => break,
            0x01 | 0xd0..=0xd7 => continue,
            0x00 | 0xd8 => return None,
            _ => {}
        }
        let size = u16::from_be_bytes(*bytes.get(pos..)?.first_chunk::<2>()?) as usize;
        let end = pos.checked_add(size)?;
        let payload = bytes.get(pos + 2..end)?;
        match marker {
            0xee if payload.len() >= 12 && payload.starts_with(b"Adobe") => {
                transform = Some(pos + 2 + 11);
            }
            0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                let &[precision, h0, h1, w0, w1, components] = payload.first_chunk::<6>()?;
                let entries = payload.get(6..)?;
                if components == 0 || entries.len() != components as usize * 3 {
                    return None;
                }
                let mut sampling = [0; 4];
                for (sample, component) in sampling.iter_mut().zip(entries.as_chunks::<3>().0) {
                    *sample = component[1];
                }
                info = Some(JpegInfo {
                    precision,
                    sof: marker,
                    components,
                    sampling,
                    width: u16::from_be_bytes([w0, w1]),
                    height: u16::from_be_bytes([h0, h1]),
                    adobe_transform: None,
                });
            }
            _ => {}
        }
        pos = end;
    }
    let mut info = info?;
    info.adobe_transform = transform.map(|i| bytes[i]);
    Some((info, transform))
}

pub fn jpeg_sniff(bytes: &[u8]) -> Option<JpegInfo> {
    sniff(bytes).map(|(info, _)| info)
}

/// The shape and sampling envelope charged at assignment. Unusual streams can
/// still be retried on the local decoder with its normal TIFF compatibility rules.
pub fn jpeg_fits_worker(bytes: &[u8], spec: crate::BlockSpec) -> bool {
    let Some(info) = jpeg_sniff(bytes) else {
        return false;
    };
    spec.sample_type == cogzilla_raster::SampleType::Uint8
        && spec.predictor == crate::SampleEncoding::None
        && matches!(info.sof, 0xc0 | 0xc2)
        && info.precision == 8
        && info.components as u16 == spec.samples_per_pixel()
        && matches!(info.components, 1 | 3 | 4)
        && info.width > 0
        && info.height > 0
        && u32::from(info.width).div_ceil(16) <= spec.width.div_ceil(16)
        && u32::from(info.height).div_ceil(16) <= spec.height.div_ceil(16)
        && info.sampling[..info.components as usize]
            .iter()
            .all(|s| matches!(s, 0x11 | 0x21 | 0x12 | 0x22))
}

/// Form the JPEG interchange stream from TIFF tag 347 and a tile. Tile-local
/// table definitions follow shared definitions, preserving JPEG override semantics.
pub fn splice_jpeg_tables<'a>(
    tables: Option<&[u8]>,
    tile: &'a [u8],
    interpretation: crate::SampleInterpretation,
) -> Cow<'a, [u8]> {
    const SOI: [u8; 2] = [0xff, 0xd8];
    const EOI: [u8; 2] = [0xff, 0xd9];
    const RGB_HINT: &[u8; 16] = b"\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00";
    let mut bytes: Cow<'a, [u8]> = Cow::Borrowed(tile);
    let mut insert_at = 2;
    if let Some(tables) = tables.filter(|t| t.len() >= 4 && tile.len() >= 2) {
        let prefix = tables.strip_suffix(&EOI).unwrap_or(tables);
        let suffix = tile.strip_prefix(&SOI).unwrap_or(tile);
        let mut merged = Vec::with_capacity(
            prefix.len()
                + suffix.len()
                + usize::from(interpretation == crate::SampleInterpretation::Rgb) * RGB_HINT.len(),
        );
        merged.extend_from_slice(prefix);
        merged.extend_from_slice(suffix);
        insert_at = prefix.len();
        bytes = Cow::Owned(merged);
    }
    if interpretation == crate::SampleInterpretation::Rgb
        && let Some((info, transform)) = sniff(&bytes)
        && info.components == 3
        && info.precision == 8
    {
        match transform {
            Some(i) if bytes[i] != 0 => bytes.to_mut()[i] = 0,
            None => match &mut bytes {
                Cow::Borrowed(tile) => {
                    let (head, tail) = tile.split_at(insert_at);
                    bytes = Cow::Owned([head, RGB_HINT.as_slice(), tail].concat());
                }
                Cow::Owned(merged) => {
                    // The merge reserved room for APP14. Reuse it without allocating
                    // another copy of the compressed image.
                    let end = merged.len();
                    merged.extend_from_slice(RGB_HINT);
                    merged.copy_within(insert_at..end, insert_at + RGB_HINT.len());
                    merged[insert_at..insert_at + RGB_HINT.len()].copy_from_slice(RGB_HINT);
                }
            },
            _ => {}
        }
    }
    bytes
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
        let spp = spec.samples_per_pixel() as usize;
        let tile_w = spec.width as usize;
        let tile_h = spec.height as usize;

        let merged = splice_jpeg_tables(
            self.jpeg_tables.as_deref(),
            &self.compressed,
            spec.interpretation,
        );
        let bytes = merged.as_ref();
        if self.bound_scratch && !jpeg_fits_worker(bytes, spec) {
            return Err(FormatError::JpegNeedsLocal);
        }

        let opts = DecoderOptions::default()
            .set_max_width(tile_w.next_multiple_of(16))
            .set_max_height(tile_h.next_multiple_of(16));
        let mut dec = JpegDecoder::new_with_options(bytes, opts);
        dec.decode_headers().map_err(|e| jpeg_err(e.to_string()))?;
        let (jw, jh) = dec
            .dimensions()
            .ok_or_else(|| jpeg_err("JPEG header missing dimensions"))?;

        let out_cs = match (spp, spec.interpretation) {
            (1, _) => ColorSpace::Luma,
            // Photometric=2 (RGB): keep the stream's own colorspace so zune-jpeg does no
            // conversion (RGB with Adobe transform=0, YCbCr otherwise).
            (3, crate::SampleInterpretation::Rgb) => match dec.get_input_colorspace() {
                // zune parses Adobe transform 0 as CMYK during header decode and
                // resolves it to RGB for three components at the start of scan decode.
                Some(ColorSpace::CMYK) if dec.info().is_some_and(|i| i.components == 3) => {
                    ColorSpace::RGB
                }
                other => other.unwrap_or(ColorSpace::YCbCr),
            },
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
        let decoded_bytes = jw
            .checked_mul(jh)
            .and_then(|px| px.checked_mul(spp))
            .filter(|&b| b > 0 && b <= MAX_DECODED_BLOCK_BYTES)
            .ok_or_else(|| {
                jpeg_err(format!(
                    "JPEG dimensions {jw}x{jh}x{spp} exceed max decoded block size"
                ))
            })?;
        if jw < tile_w || jh < tile_h {
            return Err(jpeg_err(format!(
                "JPEG dimensions {jw}x{jh} are smaller than tile {tile_w}x{tile_h}"
            )));
        }
        dec.set_options(opts.jpeg_set_out_colorspace(out_cs));

        let expected = tile_w * tile_h * spp;
        let dst = &mut sink.spare()[..expected];
        let copied = if jw == tile_w {
            let out_len = dec
                .output_buffer_size()
                .ok_or_else(|| jpeg_err("JPEG decoder missing output buffer size"))?;
            if out_len < expected {
                return Err(jpeg_err(format!(
                    "JPEG output buffer {out_len} bytes is smaller than expected {expected}"
                )));
            }
            if out_len == expected {
                // Lenient zune-jpeg mode can succeed on truncated entropy without writing
                // every pixel; zero `dst` so stale reused-buffer bytes can never leak.
                dst.fill(0);
                dec.decode_into(dst).map_err(|e| jpeg_err(e.to_string()))?;
            } else {
                let pixels = dec.decode().map_err(|e| jpeg_err(e.to_string()))?;
                if pixels.len() < expected {
                    return Err(jpeg_err(format!(
                        "JPEG decoded {} bytes, expected at least {expected}",
                        pixels.len()
                    )));
                }
                dst.copy_from_slice(&pixels[..expected]);
            }
            expected
        } else {
            // MCU-padded stream: copy row-by-row so rows don't shear.
            let pixels = dec.decode().map_err(|e| jpeg_err(e.to_string()))?;
            let src_stride = jw * spp;
            let dst_stride = tile_w * spp;
            if pixels.len() < decoded_bytes {
                return Err(jpeg_err(format!(
                    "JPEG decoded {} bytes, expected at least {decoded_bytes}",
                    pixels.len()
                )));
            }
            for y in 0..tile_h {
                let so = y * src_stride;
                dst[y * dst_stride..y * dst_stride + dst_stride]
                    .copy_from_slice(&pixels[so..so + dst_stride]);
            }
            tile_h * dst_stride
        };
        self.compressed.clear();
        self.compressed.shrink_to_fit();

        sink.commit(copied)?;
        Ok(())
    }
}

#[cfg(test)]
mod jpeg_tests {
    use super::*;
    use crate::{BandLayout, BlockEncoding, SampleEncoding};
    use crate::{BlockSpec, StreamBlockDecoder};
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
            layout: crate::SampleLayout::Interleaved { spp: 1 },
            band_layout: BandLayout::Together,
            encoding: BlockEncoding::Jpeg,
            predictor: SampleEncoding::None,
            byte_order: ByteOrder::Little,
            interpretation: crate::SampleInterpretation::Gray,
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
            layout: crate::SampleLayout::Interleaved { spp: 3 },
            band_layout: BandLayout::Together,
            encoding: BlockEncoding::Jpeg,
            predictor: SampleEncoding::None,
            byte_order: ByteOrder::Little,
            interpretation: crate::SampleInterpretation::YCbCr,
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

    #[test]
    fn rgb_tiff_injects_one_adobe_hint_and_preserves_components() {
        let (standalone, tables, abbreviated) = make_dc_jpeg(16, 8, &[21, 123, 235]);
        let spec = BlockSpec {
            height: 8,
            layout: crate::SampleLayout::Interleaved { spp: 3 },
            interpretation: crate::SampleInterpretation::Rgb,
            ..gray_spec(16)
        };
        for (tile, common) in [
            (standalone.as_slice(), None),
            (&abbreviated[2..], Some(tables.as_slice())),
        ] {
            let bytes = splice_jpeg_tables(common, tile, crate::SampleInterpretation::Rgb);
            let info = jpeg_sniff(&bytes).unwrap();
            assert_eq!(
                (
                    info.sof,
                    info.precision,
                    info.components,
                    info.width,
                    info.height
                ),
                (0xc0, 8, 3, 16, 8)
            );
            assert_eq!(info.sampling, [0x11, 0x11, 0x11, 0]);
            assert_eq!(info.adobe_transform, Some(0));
            assert!(matches!(
                splice_jpeg_tables(None, &bytes, crate::SampleInterpretation::Rgb),
                Cow::Borrowed(_)
            ));
            let pixels = decode(spec, &bytes).unwrap();
            for rgb in pixels.as_chunks::<3>().0 {
                assert_eq!(*rgb, [21, 123, 235]);
            }
            let mut wrong = bytes.into_owned();
            let marker = sniff(&wrong).unwrap().1.unwrap();
            wrong[marker] = 1;
            assert_eq!(
                jpeg_sniff(&splice_jpeg_tables(
                    None,
                    &wrong,
                    crate::SampleInterpretation::Rgb
                ))
                .unwrap()
                .adobe_transform,
                Some(0)
            );
        }
    }

    #[test]
    fn splice_preserves_marker_order_optional_delimiters_and_trailing_bytes() {
        let (mut standalone, mut tables, _) = make_dc_jpeg(8, 8, &[128, 128, 200]);
        standalone.extend_from_slice(b"after EOI");
        tables.truncate(tables.len() - 2);
        // DRI restart interval 0; local DQT and DHT intentionally repeat the shared tables.
        tables.extend_from_slice(&[0xff, 0xdd, 0, 4, 0, 0]);
        let merged = splice_jpeg_tables(
            Some(&tables),
            &standalone[2..],
            crate::SampleInterpretation::YCbCr,
        );
        assert_eq!(&merged[..tables.len()], &tables);
        assert_eq!(&merged[tables.len()..], &standalone[2..]);
        assert_eq!(jpeg_sniff(&merged).unwrap().adobe_transform, None);
        for short in [&[][..], &[0xff, 0xd8], &[0xff, 0xd8, 0xff]] {
            assert!(matches!(
                splice_jpeg_tables(Some(short), &standalone, crate::SampleInterpretation::YCbCr),
                Cow::Borrowed(_)
            ));
        }
        assert!(matches!(
            splice_jpeg_tables(Some(&tables), &[0xff], crate::SampleInterpretation::YCbCr),
            Cow::Borrowed(_)
        ));
        assert!(jpeg_sniff(&[0xff, 0xd8, 0xff, 0xc0, 0, 1]).is_none());
    }

    #[test]
    fn worker_gates_component_planes_and_mcu_dimensions_before_zune_allocates() {
        let (large, _, _) = make_dc_jpeg(24, 24, &[171]);
        let (rgb, _, _) = make_dc_jpeg(16, 16, &[171, 23, 90]);
        let (mut sampled, _, _) = make_dc_jpeg(16, 16, &[171]);
        let sof = sampled.windows(2).position(|p| p == [0xff, 0xc0]).unwrap();
        sampled[sof + 11] = 0x41;
        for bytes in [&large[..], &rgb, &sampled] {
            let mut dec = StreamBlockDecoder::new(gray_spec(16)).unwrap();
            dec.bound_jpeg_scratch();
            dec.push_bytes(bytes).unwrap();
            assert!(matches!(
                dec.finish_in_place(),
                Err(FormatError::JpegNeedsLocal)
            ));
        }
        // JPEGs padded within the final MCU are common in edge tiles and are budgeted.
        let mut padded = StreamBlockDecoder::new(gray_spec(17)).unwrap();
        padded.bound_jpeg_scratch();
        padded.push_bytes(&large).unwrap();
        assert_eq!(padded.finish().unwrap().rows, 17);
    }

    fn gray_spec(side: u32) -> BlockSpec {
        BlockSpec {
            width: side,
            height: side,
            sample_type: SampleType::Uint8,
            layout: crate::SampleLayout::Interleaved { spp: 1 },
            band_layout: BandLayout::Together,
            encoding: BlockEncoding::Jpeg,
            predictor: SampleEncoding::None,
            byte_order: ByteOrder::Little,
            interpretation: crate::SampleInterpretation::Gray,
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
        for predictor in [SampleEncoding::HorizontalInt, SampleEncoding::FloatingPoint] {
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
        // Lenient: cut entropy data still reports a complete block, and never leaks
        // stale bytes from a reused destination buffer.
        let mut dec = StreamBlockDecoder::with_buffer(gray_spec(16), vec![0xAA; 16 * 16]).unwrap();
        dec.push_bytes(&full[..full.len() - 6]).unwrap();
        let pixels = dec.finish().unwrap().buf;
        assert!(pixels.iter().all(|&v| v != 0xAA));
    }

    #[test]
    fn jpeg_rejects_oversized_and_undersized_images_but_accepts_mcu_padded() {
        let (large, _, _) = make_dc_jpeg(24, 24, &[180]);
        assert!(matches!(
            decode(gray_spec(16), &large),
            Err(FormatError::Codec(_))
        ));
        for (w, h) in [(8, 8), (8, 16), (16, 8)] {
            let (small, _, _) = make_dc_jpeg(w, h, &[180]);
            assert!(
                matches!(decode(gray_spec(16), &small), Err(FormatError::Codec(_))),
                "expected undersized {w}x{h} JPEG to fail for 16x16 tile"
            );
        }
        // MCU-padded images larger than the tile (within next_multiple_of(16)) succeed.
        let padded_xy = decode(gray_spec(17), &large).unwrap();
        assert_eq!(padded_xy.len(), 17 * 17);
        assert!(padded_xy.iter().all(|&v| v.abs_diff(180) <= 1));

        let (tall, _, _) = make_dc_jpeg(16, 24, &[180]);
        let tall_spec = BlockSpec {
            width: 16,
            height: 17,
            ..gray_spec(16)
        };
        let padded_y = decode(tall_spec, &tall).unwrap();
        assert_eq!(padded_y.len(), 16 * 17);
        assert!(padded_y.iter().all(|&v| v.abs_diff(180) <= 1));
    }
}
