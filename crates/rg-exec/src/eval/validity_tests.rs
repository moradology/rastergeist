use super::*;
use cogzilla_codec::PlanarConfig;
use cogzilla_raster::{Affine2D, SampleType};
use cogzilla_tiff::{
    Compression, MaskBlockLayout, MaskIfdMeta, Predictor,
    fixture::{CogIndexBuilder, IfdMetaBuilder},
};

fn render(
    ifd: cogzilla_tiff::IfdMeta,
    bytes: &[u8],
    rgb: bool,
    scale: Option<f64>,
) -> Vec<[u8; 4]> {
    let mut engine = Engine::new(Config::default());
    let index = CogIndexBuilder::from_ifd(ifd)
        .epsg(3857)
        .nodata(99.)
        .build();
    engine.register_source_index(SourceId(0), index);
    let reproj = scale.map(|a| ReprojTarget {
        dst_crs: CrsModel::WEB_MERCATOR,
        dst_pixel_to_crs: Affine2D {
            a,
            b: 0.,
            c: 0.,
            d: 0.,
            e: -1.,
            f: 1.,
        },
        width: (2. / a) as u32,
        height: 1,
        patch_size: 16,
        resample_halo: 1,
    });
    let window = Rect::new(0, 0, 2, 1);
    let inputs = (0..if rgb { 3 } else { 1 })
        .map(|band| InputBinding::fixed(SourceId(0), 0, band))
        .collect();
    let program = |i| Program::compile(&Expr::band(i)).unwrap();
    if rgb {
        engine.submit_rgb(
            inputs,
            window,
            reproj,
            ResampleMode::Bilinear,
            [program(0), program(1), program(2)],
            RgbStretch::uniform(0., 65535., 1.),
        );
    } else {
        engine.submit(QuerySpec {
            inputs,
            window,
            reproj,
            resample: ResampleMode::Bilinear,
            program: program(0),
            output: OutputSpec {
                format: PixelFormat::F32,
                ramp: None,
                histogram: None,
            },
        });
    }
    let mut pixels = Vec::new();
    for _ in 0..100 {
        match engine.poll(WorkBudget::UNLIMITED) {
            Action::Fetch {
                id, offset, len, ..
            } => {
                engine
                    .response_begin(
                        id,
                        &ResponseMeta {
                            status: 206,
                            content_range_start: Some(offset),
                            content_range_end_inclusive: Some(offset + len - 1),
                            content_length: Some(len),
                            complete_length: None,
                            validator: None,
                        },
                    )
                    .unwrap();
                engine
                    .ingest_bytes(id, &bytes[offset as usize..(offset + len) as usize])
                    .unwrap();
                engine.fetch_end(id, Ok(()));
            }
            Action::Emit { token, data, .. } => {
                pixels.extend_from_slice(data.as_chunks::<4>().0);
                engine.release(token);
            }
            Action::Done { .. } => {
                engine.assert_arena_accounting();
                return pixels;
            }
            Action::Yield => (),
            a => panic!("unexpected action {a:?}"),
        }
    }
    panic!("render stalled")
}

fn tile() -> IfdMetaBuilder {
    IfdMetaBuilder::new(2, 1)
        .tile_size(2, 1)
        .bbox([0., 0., 2., 1.])
}

fn masked_tile(bits_per_sample: u16, len: u32) -> cogzilla_tiff::IfdMeta {
    let mut ifd = tile().offsets_and_counts(vec![1], vec![2]).build();
    ifd.mask_ifd = Some(Box::new(MaskIfdMeta {
        width: 2,
        height: 1,
        tile_width: 2,
        tile_height: 1,
        tiles_across: 1,
        tiles_down: 1,
        bits_per_sample,
        compression: Compression::None,
        predictor: Predictor::None,
        is_stripped: false,
        layout: MaskBlockLayout {
            tile_width: 2,
            tile_height: 1,
            predictor: Predictor::None,
            compression: Compression::None,
            bits_per_sample,
        },
        tile_offsets: Box::new([3]),
        tile_byte_counts: Box::new([len]),
    }));
    ifd
}

#[test]
fn internal_mask_and_nodata_gate_render_taps() {
    let sample = |mask: u8, right: u8, scale| {
        let ifd = masked_tile(1, 1);
        render(ifd, &[0, 10, right, mask], false, scale)
            .into_iter()
            .map(f32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    for scale in [None, Some(1.)] {
        let empty = sample(0, 90, scale);
        assert_eq!(empty.len(), 2);
        assert!(empty.iter().all(|v| v.is_nan()));
        assert_eq!(sample(255, 90, scale), [10., 90.]);
        let nd = sample(255, 99, scale);
        assert_eq!(nd[0], 10.);
        assert!(nd[1].is_nan());
    }
    assert_eq!(sample(255, 90, Some(2.)), [50.]);
    assert_eq!(sample(128, 90, Some(2.)), [10.]);
    assert_eq!(sample(255, 99, Some(2.)), [10.]);
}

#[test]
fn rgba16_straight_and_associated_planar_and_chunky() {
    for planar in [false, true] {
        for tag in [1, 2] {
            let color = if tag == 1 {
                [32768u16, 16384, 8192, 32768]
            } else {
                [65535, 32768, 16384, 32768]
            };
            let mut bytes = vec![0];
            let mut builder = tile()
                .sample_type(SampleType::Uint16)
                .bands(4)
                .extra_samples(vec![tag]);
            let hidden = [0u16, 65535, 0, 0];
            if planar {
                builder = builder
                    .planar(PlanarConfig::Planar)
                    .offsets_and_counts(vec![1, 5, 9, 13], vec![4; 4]);
                for i in 0..4 {
                    bytes.extend(color[i].to_le_bytes());
                    bytes.extend(hidden[i].to_le_bytes());
                }
            } else {
                builder = builder.offsets_and_counts(vec![1], vec![16]);
                bytes.extend(color.into_iter().chain(hidden).flat_map(u16::to_le_bytes));
            }
            let ifd = builder.build();
            for scale in [None, Some(1.)] {
                assert_eq!(
                    render(ifd.clone(), &bytes, true, scale),
                    [[255, 128, 64, 128], [0; 4]]
                );
            }
            assert_eq!(render(ifd, &bytes, true, Some(2.)), [[255, 128, 64, 64]]);
        }
    }
}

#[test]
fn one_nodata_rgb_channel_stays_transparent_and_unspecified_extra_is_not_alpha() {
    let ifd = tile()
        .sample_type(SampleType::Uint16)
        .bands(4)
        .extra_samples(vec![0])
        .offsets_and_counts(vec![1], vec![16])
        .build();
    let mut bytes = vec![0];
    bytes.extend(
        [65535u16, 99, 0, 65535, 65535, 0, 0, 0]
            .into_iter()
            .flat_map(u16::to_le_bytes),
    );
    assert_eq!(render(ifd, &bytes, true, None), [[0; 4], [255, 0, 0, 255]]);
}

#[test]
fn byte_mask_accepts_one_and_sparse_mask_needs_no_data() {
    for scale in [None, Some(1.)] {
        let pixels = render(masked_tile(8, 2), &[0, 10, 90, 1, 0], false, scale);
        assert_eq!(f32::from_le_bytes(pixels[0]), 10.);
        assert!(f32::from_le_bytes(pixels[1]).is_nan());
        // An empty backing store makes any accidental fetch fail.
        let sparse = render(masked_tile(8, 0), &[], false, scale);
        assert_eq!(sparse.len(), 2);
        assert!(sparse.into_iter().all(|p| f32::from_le_bytes(p).is_nan()));
    }
}

#[test]
fn opaque_red_to_transparent_midpoint_preserves_half_coverage() {
    let ifd = tile()
        .sample_type(SampleType::Uint16)
        .bands(4)
        .extra_samples(vec![2])
        .offsets_and_counts(vec![1], vec![16])
        .build();
    let mut bytes = vec![0];
    bytes.extend(
        [65535u16, 0, 0, 65535, 0, 0, 65535, 0]
            .into_iter()
            .flat_map(u16::to_le_bytes),
    );
    assert_eq!(render(ifd, &bytes, true, Some(2.)), [[255, 0, 0, 128]]);
}

#[test]
fn unequal_alpha_weights_colors_before_stretch() {
    let ifd = tile()
        .sample_type(SampleType::Uint16)
        .bands(4)
        .extra_samples(vec![2])
        .offsets_and_counts(vec![1], vec![16])
        .build();
    let mut bytes = vec![0];
    bytes.extend(
        [65535u16, 0, 0, 16384, 0, 0, 65535, 49151]
            .into_iter()
            .flat_map(u16::to_le_bytes),
    );
    assert_eq!(render(ifd, &bytes, true, Some(2.)), [[64, 0, 191, 128]]);
}

#[test]
fn undeclared_nan_is_excluded_before_bilinear_normalization() {
    let ifd = tile()
        .sample_type(SampleType::Float32)
        .offsets_and_counts(vec![1], vec![8])
        .build();
    let mut bytes = vec![0];
    bytes.extend([10., f32::NAN].into_iter().flat_map(f32::to_le_bytes));
    assert_eq!(
        render(ifd.clone(), &bytes, false, Some(2.)),
        [10f32.to_le_bytes()]
    );
    let upsampled = render(ifd, &bytes, false, Some(0.5));
    assert_eq!(f32::from_le_bytes(upsampled[1]), 10.);
    assert!(f32::from_le_bytes(upsampled[2]).is_nan());
}
