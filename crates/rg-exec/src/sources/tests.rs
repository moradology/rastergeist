use super::*;
use rg_format::stats::{BlockStatsTable, Level, Record, StatsBuilder};

const ID: SourceId = SourceId(7);
const TIFF: &[u8] = include_bytes!("../../../../js/demo/fixtures/seam_3857.tif");
const SIZE: u64 = TIFF.len() as u64;
const ETAG: &str = "\"old\"";

fn sidecar() -> BlockStatsTable {
    let bytes = StatsBuilder {
        validator: ETAG,
        object_size: SIZE,
        nodata: None,
        lossy: false,
        planes_per_block: 1,
        sample_type: cogzilla_raster::SampleType::Float32,
        sketch_bits: 0,
        levels: &[Level {
            width: 1,
            height: 1,
            blocks_across: 1,
            blocks_down: 1,
            first_record: 0,
            n_records: 1,
        }],
        records: &[Record {
            min: 1.,
            max: 1.,
            valid_count: 1,
            total_count: 1,
            sentinel_count: 0,
            has_valid_nan: false,
            sketch: None,
        }],
    }
    .encode()
    .unwrap();
    BlockStatsTable::parse(bytes).unwrap()
}

fn begin_probe(e: &mut Engine) -> (QueryId, FetchId, ResponseMeta) {
    let query = e.submit_probe(&[ID]);
    let Action::Fetch {
        id, offset: 0, len, ..
    } = e.poll(WorkBudget::UNLIMITED)
    else {
        panic!("expected metadata fetch");
    };
    let len = len.min(SIZE);
    let meta = ResponseMeta {
        status: 206,
        content_range_start: Some(0),
        content_range_end_inclusive: Some(len - 1),
        content_length: Some(len),
        complete_length: Some(SIZE),
        validator: Some(ETAG.into()),
    };
    e.response_begin(id, &meta).unwrap();
    assert!(e.sources.parser_mut(ID).is_some());
    assert_eq!(e.sources.validator(ID), Some(ETAG));
    assert!(e.attach_stats(ID, sidecar()));
    assert!(e.sources.stats(ID).is_some());
    (query, id, meta)
}

fn assert_fresh(e: &Engine) {
    assert!(e.sources.is_ready(ID));
    assert_eq!(e.sources.validator(ID), None);
    assert!(!e.sources.identities.contains_key(&ID));
    assert!(!e.sources.has_stats());
}

#[test]
fn external_registration_retires_live_parse() {
    for (packed, zarr) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut e = Engine::new(Config::default());
        if packed {
            // Also exercise a live top-up of a partially installed pack.
            assert_eq!(
                e.install_pack_snapshot(
                    ID,
                    [],
                    Some(ETAG.into()),
                    SIZE,
                    IndexOrigin::Pack { pack_rev: [1; 16] },
                    Some("old date".into()),
                    PackTrust::Verified
                ),
                InstallStatus::Partial
            );
        }
        let (query, id, meta) = begin_probe(&mut e);
        assert_eq!(e.sources.packed(ID), packed);
        assert_eq!(
            e.install_snapshot(ID, [], None, SIZE, IndexOrigin::Probed),
            InstallStatus::Rejected
        );
        if zarr {
            let index = rg_format::ZarrIndex::parse(
                br#"{
                "zarr_format":3,"node_type":"array","shape":[8,8],"data_type":"uint16",
                "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[8,8]}},
                "chunk_key_encoding":{"name":"default"},"fill_value":0,
                "codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                "attributes":{"proj:epsg":3857,"bounds":[0,0,8,8]}
            }"#,
            )
            .unwrap();
            e.register_zarr_source(ID, index);
        } else {
            use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
            let index = CogIndexBuilder::from_ifd(IfdMetaBuilder::new(8, 8).build())
                .epsg(3857)
                .build();
            e.register_source_index(ID, index);
        }
        assert_fresh(&e);
        assert!(e.fetches.get(&id).is_none());
        assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Cancel { id: old } if old == id));
        assert!(
            matches!(e.poll(WorkBudget::UNLIMITED), Action::Failed { query: q, err: ExecError::SourceReplaced(ID) } if q == query)
        );
        e.response_begin(id, &meta).unwrap();
        e.ingest_bytes(id, TIFF).unwrap();
        e.fetch_end(id, Ok(()));
        assert_fresh(&e);
        assert_eq!(e.zarr.contains(ID), zarr);
        assert_eq!(e.sources.index(ID).unwrap().ifds[0].width, 8);
    }
}

#[test]
fn parser_completion_keeps_identity_until_ready_replacement() {
    let mut e = Engine::new(Config::default());
    let (query, id, meta) = begin_probe(&mut e);
    e.ingest_bytes(id, &TIFF[..meta.content_length.unwrap() as usize])
        .unwrap();
    e.fetch_end(id, Ok(()));
    assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Done { query: q, .. } if q == query));
    assert_eq!(e.sources.validator(ID), Some(ETAG));
    assert!(e.sources.stats(ID).is_some());
    assert_eq!(
        e.install_snapshot(ID, [], None, SIZE, IndexOrigin::Probed),
        InstallStatus::Rejected
    );
    let next = e.submit_probe(&[ID]);
    e.register_source_index(ID, cogzilla_tiff::parse_cog(TIFF).unwrap());
    assert!(
        matches!(e.poll(WorkBudget::UNLIMITED), Action::Failed { query, err: ExecError::SourceReplaced(ID) } if query == next)
    );
    assert_fresh(&e);
}

#[test]
fn zarr_discovery_completes_without_replacement_and_external_retires_discovery() {
    const ZARR_JSON: &[u8] = br#"{
        "zarr_format":3,"node_type":"array","shape":[8,8],"data_type":"uint16",
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[8,8]}},
        "chunk_key_encoding":{"name":"default"},"fill_value":0,
        "codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
        "attributes":{"proj:epsg":3857,"bounds":[0,0,8,8]}
    }"#;

    let mut e = Engine::new(Config::default());
    e.declare_zarr(ID);
    let query = e.submit_probe(&[ID]);
    let Action::Fetch { id, .. } = e.poll(WorkBudget::UNLIMITED) else {
        panic!("expected zarr metadata fetch");
    };
    let size = ZARR_JSON.len() as u64;
    e.response_begin(
        id,
        &ResponseMeta {
            status: 206,
            content_range_start: Some(0),
            content_range_end_inclusive: Some(size - 1),
            content_length: Some(size),
            complete_length: Some(size),
            validator: Some(ETAG.into()),
        },
    )
    .unwrap();
    e.ingest_bytes(id, ZARR_JSON).unwrap();
    e.fetch_end(id, Ok(()));
    assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Done { query: q, .. } if q == query));
    assert_fresh(&e);
    assert!(e.zarr.contains(ID));
    assert!(!e.zarr.discovering(ID));

    let mut e2 = Engine::new(Config::default());
    e2.declare_zarr(ID);
    let q2 = e2.submit_probe(&[ID]);
    let Action::Fetch { id: id2, .. } = e2.poll(WorkBudget::UNLIMITED) else {
        panic!("expected zarr metadata fetch");
    };
    e2.register_zarr_source(ID, rg_format::ZarrIndex::parse(ZARR_JSON).unwrap());
    assert!(matches!(e2.poll(WorkBudget::UNLIMITED), Action::Cancel { id: old } if old == id2));
    assert!(
        matches!(e2.poll(WorkBudget::UNLIMITED), Action::Failed { query: q, err: ExecError::SourceReplaced(ID) } if q == q2)
    );
    assert_fresh(&e2);
}
