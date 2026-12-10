//! Indexed vs unindexed NDVI on real Sentinel Hub eo-learn L1C acquisitions.
//! Fixture provenance and the independent upstream NDVI oracle live with the TIFFs.
use super::*;
use rg_core::{PixelFormat, Rect, r32ui};
use rg_exec::{Config, OutputSpec};
use rg_expr::{Expr, Program, Prune, decide};
use rg_format::stats::BlockStatsTable;
use rg_kernel::{ResampleMode, reconcile_nodata};
use rg_plan::InputBinding;

const ID: SourceId = SourceId(9);
const ETAG: &str = "\"fixture-v1\"";
const W: usize = 100;
const H: usize = 101;
const TILE: usize = 16;

fn run(file: &[u8], table: Option<BlockStatsTable>, program: &Program) -> (Vec<u8>, QueryStats) {
    let mut e = Engine::new(Config {
        streaming_band_rows: TILE as u32,
        coalesce_max_gap_bytes: 0,
        ..Default::default()
    });
    let mut net = SimNet::new(419, 89, 217);
    net.add_source(ID, file.to_vec(), ETAG);
    e.submit_probe(&[ID]);
    net.drive(&mut e, |_, act| {
        panic!("unexpected output during probe {act:?}")
    })
    .unwrap();
    if let Some(t) = table {
        assert!(e.attach_stats(ID, t));
    }
    let query = QuerySpec {
        inputs: (0..2)
            .map(|band| InputBinding::fixed(ID, 0, band))
            .collect(),
        window: Rect::new(0, 0, W as u32, H as u32),
        program: program.clone(),
        reproj: None,
        resample: ResampleMode::Nearest,
        output: OutputSpec {
            format: PixelFormat::R32ui,
            ramp: None,
            histogram: Some((-1., 1., 64)),
        },
    };
    net.run_query(&mut e, query).unwrap()
}

#[test]
fn sentinel2_l1c_predicate_pushdown_matches_reference_ndvi() {
    let ndvi = Expr::norm_diff(Expr::band(1), Expr::band(0));
    let program = Program::compile(&Expr::where_gt(
        ndvi.clone(),
        Expr::constant(0.6),
        ndvi,
        Expr::div(Expr::constant(0.), Expr::constant(0.)),
    ))
    .unwrap();
    let samples: [(&[u8], u32); 3] = [
        (
            include_bytes!("../tests/fixtures/sentinel2/2015-07-11.tif"),
            0x27dfe626,
        ),
        (
            include_bytes!("../tests/fixtures/sentinel2/2015-07-31.tif"),
            0x08f637bf,
        ),
        (
            include_bytes!("../tests/fixtures/sentinel2/2015-08-20.tif"),
            0x31862f16,
        ),
    ];
    let mut naive = 0;
    let mut refined = 0;
    let mut optimal = 0;
    let mut metrics = [[0u64; 3]; 2];
    for (file, expected) in samples {
        let cog = cogzilla_tiff::parse_cog(file).unwrap();
        let bytes = rg_index::index_stats(&mut &*file, &cog, file.len() as u64, ETAG, 5).unwrap();
        let table = BlockStatsTable::parse(bytes).unwrap();
        let (control, live) = run(file, None, &program);
        assert_eq!(
            rg_format::crc32c(&control),
            expected,
            "upstream eo-learn NDVI"
        );
        let mut block = 0;
        for y0 in (0..H).step_by(TILE) {
            for x0 in (0..W).step_by(TILE) {
                let all_invalid = (y0..(y0 + TILE).min(H)).all(|y| {
                    (x0..(x0 + TILE).min(W)).all(|x| {
                        let offset = (y * W + x) * 4;
                        control[offset..offset + 4] == r32ui::NODATA.to_le_bytes()
                    })
                });
                optimal += u32::from(all_invalid);
                let bands = [0, 1].map(|plane| {
                    let r = table.view().record(0, block, plane).unwrap();
                    reconcile_nodata(
                        cog.ifds[0].sample_type,
                        r.min,
                        r.max,
                        r.valid_count,
                        r.total_count,
                        r.sentinel_count,
                        r.has_valid_nan,
                        None,
                        None,
                    )
                });
                naive += u32::from(decide(program.eval_interval(&bands)) == Prune::Nodata);
                block += 1;
            }
        }
        let (actual, pruned) = run(file, Some(table), &program);
        assert_eq!(actual, control);
        assert_eq!(pruned.histogram, live.histogram);
        refined += pruned.min_sim.as_ref().unwrap().pruned.units_nodata;
        for (acc, result) in metrics.iter_mut().zip([&live, &pruned]) {
            acc[0] += result.issued_block_bytes;
            acc[1] += u64::from(result.blocks_fetched);
            acc[2] += result.native.evaluated_lanes;
        }
    }
    assert_eq!((naive, refined, optimal), (52, 72, 80));
    assert!(refined * 10 >= optimal * 8);
    eprintln!(
        "Real Sentinel-2, 147 blocks, naive {naive}/{optimal}, refined {refined}/{optimal}. [bytes, blocks, lanes] {:?} -> {:?}",
        metrics[0], metrics[1]
    );
}
