use super::*;
use rg_core::{PixelFormat, Rect, SampleType};
use rg_exec::{CompositeOp, MosaicScene, OutputSpec, SeriesLevel};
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
