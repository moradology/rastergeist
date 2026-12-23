use super::*;
use rg_core::{PixelFormat, Rect, SampleType};
use rg_exec::{CompositeOp, Config, MosaicScene, OutputSpec, SeriesLevel};
use rg_expr::{Expr, Program};
use rg_format::parse_cog;
use rg_kernel::ResampleMode;
use rg_plan::{Camera3857, InputBinding, ReprojTarget};

const ID: SourceId = SourceId(17);
const BOUNDS: [f64; 4] = [0., 0., 512., 512.];

fn window(ifd: u16) -> QuerySpec {
    QuerySpec {
        inputs: vec![InputBinding::fixed(ID, ifd, 0)],
        window: Rect::new(0, 0, 16, 16),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    }
}

fn rejected(net: &mut SimNet, engine: &mut Engine, ty: SampleType) {
    let before = net.requests.len();
    let err = net
        .drive(engine, |_, a| match a {
            Action::PlannedGeometry(_) | Action::NativeView(_) => Ok(()),
            _ => panic!("unexpected output {a:?}"),
        })
        .unwrap_err();
    assert!(
        err.contains("plan error") && err.contains(&format!("{ty:?}")),
        "{err}"
    );
    assert_eq!(net.requests.len(), before);
}

#[test]
fn parsed_half_float_probes_but_rejects_vm_warp_point_and_composite() {
    // U16 and binary16 have identical storage. Change the classic TIFF
    // SampleFormat SHORT to IEEE floating point, leaving the 16 bits intact.
    let mut bytes = inspect_tests::cog_bytes(3857, BOUNDS, 0, false);
    assert_eq!(&bytes[..4], b"II*\0");
    let off = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let n = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()) as usize;
    let tag = bytes[off + 2..][..12 * n]
        .chunks_exact_mut(12)
        .find(|e| e[..2] == 339u16.to_le_bytes())
        .unwrap();
    tag[8..10].copy_from_slice(&3u16.to_le_bytes());
    let cog = parse_cog(&bytes).unwrap();
    let ty = SampleType::Float16;
    assert_eq!(cog.ifds[0].sample_type, ty);

    let mut net = SimNet::new(42, 97, 3001);
    net.add_source(ID, bytes, "half");
    let mut engine = Engine::new(cold_block_config());
    engine.submit_probe(&[ID]);
    net.drive(&mut engine, |_, a| panic!("probe emitted {a:?}"))
        .unwrap();
    assert!(engine.has_source_metadata(ID));
    engine.submit(window(0));
    rejected(&mut net, &mut engine, ty);
    let mut warped = window(0);
    warped.reproj = Some(ReprojTarget {
        dst_crs: pure_proj::CrsModel::WEB_MERCATOR,
        dst_pixel_to_crs: cog.ifds[0].pixel_to_crs,
        width: 16,
        height: 16,
        patch_size: 16,
        resample_halo: 0,
    });
    engine.submit(warped);
    rejected(&mut net, &mut engine, ty);
    let scene = MosaicScene {
        inputs: vec![InputBinding::auto(ID, 0)],
        bounds: None,
    };
    engine.submit_point_series(
        vec![scene.clone()],
        1.,
        1.,
        SeriesLevel::Finest,
        window(0).program,
    );
    rejected(&mut net, &mut engine, ty);
    assert!(engine.inspect_point_3857(1., 1.).is_none());
    engine.submit_composite(
        vec![scene],
        Camera3857 {
            bounds: BOUNDS,
            width: 16,
            height: 16,
        },
        window(0).program,
        CompositeOp::Mean,
        true,
        false,
        None,
    );
    rejected(&mut net, &mut engine, ty);
}

#[test]
fn registered_complex_overview_rejected_only_when_selected() {
    let bytes = inspect_tests::cog_bytes(3857, BOUNDS, 0, true);
    let mut cog = parse_cog(&bytes).unwrap();
    let mut net = SimNet::new(11, 100, 3000);
    net.add_source(ID, bytes, "overview");
    for ty in [
        SampleType::CInt16,
        SampleType::CInt32,
        SampleType::CFloat32,
        SampleType::CFloat64,
    ] {
        std::sync::Arc::make_mut(&mut cog.ifds)[1].level.sample_type = ty;
        let mut engine = Engine::new(cold_block_config());
        engine.register_source_index(ID, cog.clone());
        engine.submit(window(1));
        rejected(&mut net, &mut engine, ty);
        engine.submit_point_series(
            vec![MosaicScene {
                inputs: vec![InputBinding::auto(ID, 0)],
                bounds: None,
            }],
            1.,
            1.,
            SeriesLevel::Fixed(1),
            window(0).program,
        );
        rejected(&mut net, &mut engine, ty);
        let (pixels, _) = net.run_query(&mut engine, window(0)).unwrap();
        assert_eq!(&pixels[4..8], &8f32.to_le_bytes());
    }
}

#[test]
fn float32_nodata_text_masks_render_drill_and_hover() {
    use rg_testkit::geotiff::*;
    for (text, fill) in [
        ("-9999", -9999f32),
        ("-9999.8999999999996", -9999.9),
        ("1e+20", 1e20),
        ("-3.4e+38", -3.4e38),
        ("-3.4028235e+38", f32::MIN),
    ] {
        let spec = GeoTiffSpec {
            width: 16,
            height: 16,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: Some(text),
            bbox: [0., 0., 16., 16.],
            epsg: 3857,
        };
        let bytes = write_geotiff_with_options(&spec, GeoTiffWriteOptions::default(), |buf| {
            for i in 0..256 {
                let v = if i % 16 < 8 { fill } else { 7. };
                buf.extend_from_slice(&v.to_le_bytes());
            }
        })
        .to_vec();
        let mut net = SimNet::new(3, 97, 3001);
        net.add_source(ID, bytes, "nodata");
        let mut engine = Engine::new(Config::default());
        engine.submit_probe(&[ID]);
        net.drive(&mut engine, |_, a| panic!("probe emitted {a:?}"))
            .unwrap();
        let (pixels, _) = net.run_query(&mut engine, window(0)).unwrap();
        for (i, px) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*px);
            assert!(if i % 16 < 8 { v.is_nan() } else { v == 7. }, "{text}: pixel {i} is {v}");
        }
        for (x, valid) in [(1.5, false), (9.5, true)] {
            let hit = engine.inspect_point_3857(x, 8.5).unwrap();
            assert_eq!(hit.valid, valid, "{text}: {hit:?}");
            let scene = MosaicScene {
                inputs: vec![InputBinding::auto(ID, 0)],
                bounds: None,
            };
            let series = engine.inspect_stack_3857(
                &[scene],
                x,
                8.5,
                SeriesLevel::Finest,
                &window(0).program,
            );
            assert_eq!(series[0].valid, valid, "{text}: {:?}", series[0]);
        }
    }
}
