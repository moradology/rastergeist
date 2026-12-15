use super::*;
use rg_core::{ObjectId, PixelFormat, Rect, SampleType};
use rg_exec::{Config, OutputSpec};
use rg_expr::{Expr, Program};
use rg_format::{
    BlockAddress, Directory, EdgeBlocks, IndexedRaster, SourceIndex, TiffByteOrder, ZarrIndex,
    fixture::{CogIndexBuilder, IfdMetaBuilder},
};
use rg_kernel::ResampleMode;
use rg_plan::{InputBinding, Plan, ResolvedBinding};

const ID: SourceId = SourceId(7);

fn render(index: SourceIndex) -> Vec<f32> {
    render_window(index, 0, Rect::new(0, 0, 2, 3))
}

fn render_window(index: SourceIndex, band: u16, window: Rect) -> Vec<f32> {
    let mut engine = Engine::new(Config::default());
    engine.register_index(ID, index);
    let mut net = SimNet::new(15, 1, 4);
    let mut bytes = vec![0; 16];
    for i in 1u16..=6 {
        bytes.extend_from_slice(&(i * 257 + 3).to_be_bytes());
    }
    net.add_source(ID, bytes, "test");
    let (result, _) = net
        .run_query(
            &mut engine,
            QuerySpec {
                inputs: vec![InputBinding::fixed(ID, 0, band)],
                window,
                reproj: None,
                resample: ResampleMode::Nearest,
                program: Program::compile(&Expr::band(0)).unwrap(),
                output: OutputSpec {
                    format: PixelFormat::F32,
                    ramp: None,
                    histogram: None,
                },
            },
        )
        .unwrap();
    result
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn strips() -> SourceIndex {
    let mut d = IfdMetaBuilder::new(2, 3)
        .tile_size(2, 2)
        .sample_type(SampleType::Uint16)
        .offsets_and_counts(vec![16, 24], vec![8, 4])
        .build();
    d.is_stripped = true;
    d.layout.byte_order = TiffByteOrder::Big;
    CogIndexBuilder::from_ifd(d).epsg(3857).build().into()
}

fn indexed(directory: Directory) -> SourceIndex {
    let spec = strips().spec(0, 0).unwrap();
    SourceIndex::Indexed(Box::new(
        IndexedRaster::new(2, 3, spec, EdgeBlocks::ClippedRows, None, directory).unwrap(),
    ))
}

#[test]
fn indexed_raw_reader_matches_cog() {
    let expected = render(strips());
    assert_eq!(expected, [260., 517., 774., 1031., 1288., 1545.]);
    assert_eq!(
        render(indexed(Directory::Regular {
            offset: 16,
            stride: 8
        })),
        expected
    );
}

#[test]
fn sparse_and_fill_are_distinct() {
    let source = indexed(Directory::Pages {
        page_size: 1,
        pages: vec![
            Box::new([BlockAddress::Sparse]),
            Box::new([BlockAddress::Fill { value: 42. }]),
        ],
    });
    let values = render(source);
    assert!(values[..4].iter().all(|v| v.is_nan()));
    assert_eq!(values[4..], [42., 42.]);
}

#[test]
fn registration_compatibility_matrix() {
    let a = strips();
    let b = indexed(Directory::Regular {
        offset: 16,
        stride: 8,
    });
    assert!(rg_georef::equivalent_crs(&a, &a));
    assert!(rg_georef::equivalent_crs(&b, &b));
    assert!(!rg_georef::equivalent_crs(&a, &b));
    let bindings = [ID, SourceId(8)].map(|source| ResolvedBinding {
        source,
        ifd: 0,
        band: 0,
    });
    let build = |other| {
        Plan::build(
            &BTreeMap::from([(ID, b.clone()), (SourceId(8), other)]),
            &bindings,
            Rect::new(0, 0, 2, 3),
            1,
            128,
        )
    };
    assert!(build(b.clone()).is_ok());
    assert!(build(a).is_err());
}

fn shared() -> (Plan, ZarrIndex) {
    let z=ZarrIndex::parse(br#"{"zarr_format":3,"node_type":"array","data_type":"uint16","shape":[6,2,3],"dimension_names":["band","y","x"],"fill_value":0,"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[3,2,3]}},"chunk_key_encoding":{"name":"v2"},"codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}"#).unwrap();
    let bindings = [3, 4, 5].map(|band| ResolvedBinding {
        source: ID,
        band,
        ifd: 0,
    });
    let plan = Plan::build(
        &BTreeMap::from([(ID, z.clone().into())]),
        &bindings,
        Rect::new(0, 0, 3, 2),
        1,
        48,
    )
    .unwrap();
    (plan, z)
}
#[test]
fn physical_chunk_aliases_are_counted_once() {
    let (plan, _) = shared();
    assert_eq!(plan.blocks.len(), 1);
    let b = plan.blocks.values().next().unwrap();
    assert_eq!(
        (b.key.block_idx, b.total_uses, b.storage_bytes()),
        (1, 2, 36)
    );
    assert_eq!(b.use_positions, [0, 1]);
    for unit in &plan.units {
        assert_eq!(
            unit.deps
                .iter()
                .map(|d| (d.block, d.band_offset))
                .collect::<Vec<_>>(),
            [(b.key, 0), (b.key, 1), (b.key, 2)]
        );
    }
}
#[test]
fn pending_resolution_preserves_plan_identity() {
    let (mut plan, mut z) = shared();
    let b = plan.blocks.values_mut().next().unwrap();
    let page = ObjectId(2);
    assert_eq!(
        b.address(),
        BlockAddress::Pending {
            page: rg_format::PageId(page.0)
        }
    );
    let before = (
        b.key,
        b.use_positions.clone(),
        b.storage_bytes(),
        b.needed_rows,
    );
    z.install_shard(page, 36, &[]).unwrap();
    let addr = z.address(0, b.key.block_idx).unwrap();
    assert!(b.resolve_address(rg_format::PageId(1), addr).is_err());
    b.resolve_address(rg_format::PageId(page.0), addr).unwrap();
    assert_eq!(
        b.address(),
        BlockAddress::Range {
            object: page,
            offset: 0,
            len: 36
        }
    );
    assert_eq!(
        before,
        (
            b.key,
            b.use_positions.clone(),
            b.storage_bytes(),
            b.needed_rows
        )
    );
    assert!(b.resolve_address(rg_format::PageId(page.0), addr).is_err());
}

#[test]
fn raw_plane_partial_window_reads_the_second_plane() {
    let mut spec = strips().spec(0, 0).unwrap();
    spec.width = 1;
    spec.height = 3;
    spec.layout = rg_format::SampleLayout::PlaneSequential { planes: 2 };
    let index = SourceIndex::Indexed(Box::new(
        IndexedRaster::new(
            1,
            3,
            spec,
            EdgeBlocks::Padded,
            None,
            Directory::Regular {
                offset: 16,
                stride: 12,
            },
        )
        .unwrap(),
    ));
    let window = Rect::new(0, 0, 1, 2);
    let plan = Plan::build(
        &BTreeMap::from([(ID, index.clone())]),
        &[ResolvedBinding {
            source: ID,
            ifd: 0,
            band: 1,
        }],
        window,
        1,
        128,
    )
    .unwrap();
    let block = plan.blocks.values().next().unwrap();
    assert_eq!(block.needed_rows, 3);
    assert!(!block.spec.caps().early_stop);
    assert_eq!(render_window(index, 1, window), [1031., 1288.]);
}

#[test]
fn indexed_directory_survives_cog_cache_pressure() {
    let mut engine = Engine::new(Config {
        source_cache_entries: 1,
        ..Config::default()
    });
    engine.register_index(
        ID,
        indexed(Directory::Regular {
            offset: 16,
            stride: 8,
        }),
    );
    engine.register_index(SourceId(8), strips());
    engine.register_index(SourceId(9), strips());
    assert!(!engine.has_source_metadata(SourceId(8)));
    assert!(engine.has_source_metadata(SourceId(9)));
    assert!(engine.has_source_metadata(ID));
    assert_eq!(engine.source_cache_usage().0, 1);
}

#[derive(Debug)]
struct Paged;

impl rg_format::DirectoryReader for Paged {
    fn page(&self, _: u32) -> rg_format::PageId {
        rg_format::PageId(25)
    }
    fn request(
        &self,
        page: rg_format::PageId,
    ) -> Result<Option<rg_core::ReadRequest>, rg_format::FormatError> {
        Ok(Some(rg_core::ReadRequest {
            object: ObjectId(9),
            mode: rg_core::FetchMode::Range,
            offset: u64::from(page.0 - 25),
            len: 1,
        }))
    }
    fn resolve(
        &self,
        page: rg_format::PageId,
        blocks: &[u32],
        bytes: &[u8],
    ) -> Result<Vec<BlockAddress>, rg_format::FormatError> {
        assert_eq!(bytes, &[page.0 as u8]);
        Ok(blocks
            .iter()
            .map(|&i| match (page.0, i) {
                (25, _) => BlockAddress::Pending {
                    page: rg_format::PageId(26),
                },
                (26, 0) => BlockAddress::Range {
                    object: ObjectId(1),
                    offset: 0,
                    len: 8,
                },
                (26, 1) => BlockAddress::Whole {
                    object: ObjectId(2),
                    max_bytes: 16,
                },
                _ => panic!(),
            })
            .collect())
    }
    fn retained_meta_bytes(&self) -> usize {
        0
    }
    fn object_uri(&self, o: ObjectId) -> Option<rg_core::ObjectUri> {
        Some(rg_core::ObjectUri::FileRelative(o.0.to_string()))
    }
}

#[test]
fn dependent_pages_and_independent_objects_match_tiff() {
    let oracle = render(strips());
    for seed in 1..=6 {
        let mut engine = Engine::new(Config::default());
        engine.register_index(ID, indexed(Directory::Deferred(std::sync::Arc::new(Paged))));
        let mut net = SimNet::new(9973 * seed, 1, 4);
        net.add_object(ID, ObjectId(9), vec![25, 26], "index");
        let data: Vec<_> = (1u16..=6)
            .flat_map(|i| (i * 257 + 3).to_be_bytes())
            .collect();
        net.add_object(ID, ObjectId(1), data[..8].to_vec(), "left");
        net.add_object(ID, ObjectId(2), data[8..].to_vec(), "right");
        let (result, _) = net
            .run_query(
                &mut engine,
                QuerySpec {
                    inputs: vec![InputBinding::fixed(ID, 0, 0)],
                    window: Rect::new(0, 0, 2, 3),
                    reproj: None,
                    resample: ResampleMode::Nearest,
                    program: Program::compile(&Expr::band(0)).unwrap(),
                    output: OutputSpec {
                        format: PixelFormat::F32,
                        ramp: None,
                        histogram: None,
                    },
                },
            )
            .unwrap();
        assert_eq!(
            result,
            oracle
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }
}
