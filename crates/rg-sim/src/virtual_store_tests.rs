//! Render the browser witness against an independent, uncompressed TIFF layout.
use super::*;
use rg_core::{ObjectId, PixelFormat, Rect, SampleType};
use rg_exec::{Config, OutputSpec};
use rg_expr::{Expr, Program};
use rg_format::{
    fixture::{CogIndexBuilder, IfdMetaBuilder},
    probe::SourceProbe,
    zarr::kerchunk::KerchunkProbe,
};
use rg_kernel::ResampleMode;
use rg_plan::InputBinding;
use serde_json::json;

fn chunk(start: u16) -> Vec<u8> {
    let mut data = vec![2, 1, 2, 2, 32, 0, 0, 0, 32, 0, 0, 0, 48, 0, 0, 0];
    data.extend((start..start + 16).flat_map(u16::to_le_bytes));
    data
}

#[test]
fn mixed_kerchunk_matches_raw_tiff_across_fragmentation_and_replay() {
    let manifest=json!({"version":1,"refs":{
        ".zgroup":r#"{"zarr_format":2}"#,
        "temp/.zarray":json!({"zarr_format":2,"shape":[8,8],"chunks":[4,4],"dtype":"<u2",
        "order":"C","filters":null,"compressor":{"id":"blosc","cname":"lz4","clevel":5,"shuffle":1},"fill_value":201}).to_string(),
        "temp/.zattrs":r#"{"_ARRAY_DIMENSIONS":["y","x"]}"#,
        "temp/0.0":["a.bin",128,48],
        "temp/0.1":["b.bin"],
        "temp/1.0":"base64:AgECAiAAAAAgAAAAMAAAAGQAZQBmAGcAaABpAGoAawBsAG0AbgBvAHAAcQByAHMA"
    }}).to_string().into_bytes();
    let id = SourceId(7);
    let query = || QuerySpec {
        inputs: vec![InputBinding::fixed(id, 0, 0)],
        window: Rect::new(0, 0, 8, 8),
        reproj: None,
        resample: ResampleMode::Nearest,
        program: Program::compile(&Expr::band(0)).unwrap(),
        output: OutputSpec {
            format: PixelFormat::F32,
            ramp: None,
            histogram: None,
        },
    };
    let mut oracle = Engine::new(Config::default());
    let ifd = IfdMetaBuilder::new(8, 8)
        .tile_size(4, 4)
        .sample_type(SampleType::Uint16)
        .offsets_and_counts(vec![16, 48, 80, 112], vec![32; 4])
        .build();
    oracle.register_index(id, CogIndexBuilder::from_ifd(ifd).epsg(3857).build().into());
    let mut raw = vec![0; 16];
    raw.extend(
        (10u16..26)
            .chain(50..66)
            .chain(100..116)
            .chain([201; 16])
            .flat_map(u16::to_le_bytes),
    );
    let mut net = SimNet::new(1, 1, 4);
    net.add_source(id, raw, "oracle");
    let expected = net.run_query(&mut oracle, query()).unwrap().0;
    for i in 1..=6 {
        let mut engine = Engine::new(Config::default());
        engine.declare_reader(id, || {
            SourceProbe::Indexed(Box::new(KerchunkProbe::new("temp".into())))
        });
        let mut net = SimNet::new(9973 * i, 1, if i == 1 { 1 } else { 17 });
        net.add_source(id, manifest.clone(), "manifest");
        net.add_object(id, ObjectId(1), [vec![0; 128], chunk(10)].concat(), "a");
        net.add_object(id, ObjectId(2), chunk(50), "b");
        for _ in 0..2 {
            assert_eq!(net.run_query(&mut engine, query()).unwrap().0, expected);
        }
    }
}
