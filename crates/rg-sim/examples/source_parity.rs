//! Run this same example on both revisions and diff stdout. TimedNet's
//! action digest includes every fetch, cancellation, fragment and terminal stats.
use rg_core::{PixelFormat, Rect, SourceId};
use rg_exec::{Action, Config, Engine, OutputSpec, QuerySpec};
use rg_expr::{Expr, Program};
use rg_kernel::ResampleMode;
use rg_plan::InputBinding;
use rg_sim::timed::{Profile, TimedNet};

fn main() {
    for bytes in [
        include_bytes!("../../../js/demo/fixtures/seam_3857.tif").as_slice(),
        include_bytes!("../../../js/demo/fixtures/svalbard_deflate_3413.tif").as_slice(),
        include_bytes!("../../../js/demo/fixtures/landcover_nlcd_5070.tif").as_slice(),
    ] {
        compare(bytes);
    }
}
fn compare(bytes: &[u8]) {
    let source = SourceId(1);
    let query = || QuerySpec {
        inputs: vec![InputBinding::fixed(source, 0, 0)],
        window: Rect::new(0, 0, 128, 128),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: Some((0., 255., 64)),
        },
    };
    let mut expected = None;
    for seed in (1..=6).map(|i| 9973 * i) {
        let mut e = Engine::new(Config {
            compressed_bytes: 0,
            header_probe_bytes: 1024,
            ..Config::default()
        });
        let mut net = TimedNet::new(seed);
        net.action_digest = Some(0xcbf29ce484222325);
        net.add_source(&mut e, source, 1, Profile::P2, bytes.into(), "v1");
        e.submit(query());
        net.run_until(&mut e, 1., |_, a| panic!("{a:?}"));
        e.submit(query());
        let mut out = vec![0; 128 * 128 * 4];
        let mut done = false;
        net.run_until(&mut e, 60_000., |e, a| match a {
            Action::Emit {
                rect, data, token, ..
            } => {
                let stride = rect.width() as usize * 4;
                for (y, row) in data.chunks_exact(stride).enumerate() {
                    let start = ((y + rect.y0 as usize) * 128 + rect.x0 as usize) * 4;
                    out[start..start + stride].copy_from_slice(row);
                }
                e.release(token);
            }
            Action::Done { stats, .. } => {
                assert!(stats.histogram.is_some());
                println!("{seed} {stats:?}");
                let result = (out.clone(), format!("{:?}", stats.histogram));
                assert_eq!(expected.get_or_insert_with(|| result.clone()), &result);
                done = true;
            }
            other => panic!("{other:?}"),
        });
        assert!(done);
        println!("{seed} {:?}", net.action_digest);
        for r in net.requests {
            println!(
                "{:?}",
                (
                    r.id,
                    r.source,
                    r.offset,
                    r.len,
                    r.cancelled,
                    r.dispatch_ms,
                    r.end_ms,
                    r.delivery
                )
            );
        }
    }
}
