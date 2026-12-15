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
            use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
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
        assert_eq!(e.is_zarr(ID), zarr);
        assert_eq!(e.sources.index(ID).unwrap().level(0).unwrap().width, 8);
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
    e.register_source_index(ID, rg_format::parse_cog(TIFF).unwrap());
    assert!(
        matches!(e.poll(WorkBudget::UNLIMITED), Action::Failed { query, err: ExecError::SourceReplaced(ID) } if query == next)
    );
    assert_fresh(&e);
}

#[test]
fn lru_refreshes_warm_hits_and_drops_revision_state() {
    let mut e = Engine::new(Config {
        source_cache_entries: 2,
        ..Default::default()
    });
    let (_, fetch, meta) = begin_probe(&mut e);
    e.ingest_bytes(fetch, &TIFF[..meta.content_length.unwrap() as usize])
        .unwrap();
    e.fetch_end(fetch, Ok(()));
    assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Done { .. }));
    let index = rg_format::parse_cog(TIFF).unwrap();
    e.register_source_index(SourceId(8), index.clone());
    e.submit_probe(&[ID]);
    assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Done { .. }));
    e.register_source_index(SourceId(9), index.clone());
    assert!(!e.has_source_metadata(SourceId(8)));
    assert!(e.sources.stats(ID).is_some());
    // A new query releases the completed probe's result pins.
    e.submit_probe(&[SourceId(9)]);
    assert!(matches!(e.poll(WorkBudget::UNLIMITED), Action::Done { .. }));
    e.register_source_index(SourceId(10), index);
    assert!(!e.has_source_metadata(ID));
    assert!(!e.sources.identities.contains_key(&ID));
    assert!(!e.sources.has_stats());
    e.submit_probe(&[ID]);
    let Action::Fetch { id, .. } = e.poll(WorkBudget::UNLIMITED) else {
        panic!()
    };
    assert_eq!(e.fetch_validator(id), None);
}

#[test]
fn byte_pressure_protects_active_and_inflight_sources() {
    let mut e = Engine::new(Config::default());
    let index = rg_format::parse_cog(TIFF).unwrap();
    e.register_source_index(ID, index.clone());
    let bytes = usize::try_from(e.source_cache_usage().1).unwrap();
    e.cfg.source_cache_bytes = bytes;
    let other = SourceId(8);
    e.submit_probe(&[ID]);
    let fetch = e.alloc_fetch_id();
    e.fetches.insert(fetch, Fetch::metadata(ID, 0..1));
    e.register_source_index(other, index.clone());
    assert!(e.has_source_metadata(ID));
    assert!(!e.has_source_metadata(other));
    e.cfg.source_cache_bytes = 0;
    e.trim_source_cache();
    assert!(e.has_source_metadata(ID));
    e.discard_fetch(fetch, false);
    e.trim_source_cache();
    assert!(e.has_source_metadata(ID));
    e.cancel_active();
    assert_eq!(e.source_cache_usage(), (0, 0));
    e.cfg.source_cache_bytes = bytes;
    e.register_source_index(other, index);
    let fetch = e.alloc_fetch_id();
    e.fetches.insert(fetch, Fetch::metadata(other, 0..1));
    assert_eq!(
        e.install_snapshot(
            ID,
            [(0, TIFF[..8].to_vec())],
            None,
            SIZE,
            IndexOrigin::Probed
        ),
        InstallStatus::Partial
    );
    assert!(e.has_source_metadata(other));
    assert!(!e.sources.is_parsing(ID));
    assert_eq!(
        e.install_snapshot(ID, [(0, TIFF.to_vec())], None, SIZE, IndexOrigin::Probed),
        InstallStatus::Rejected
    );
    assert!(!e.has_source_metadata(ID));
    assert!(e.has_source_metadata(other));
}

#[test]
fn shared_ifds_charge_more_than_four_gib_without_wrapping() {
    let mut index = rg_format::parse_cog(TIFF).unwrap();
    std::sync::Arc::make_mut(&mut index.ifds)[0].tile_offsets = vec![0; 1 << 19].into_boxed_slice();
    let mut table = SourceTable::default();
    for id in 0..1024 {
        table.install_external(SourceId(id), index.clone());
        table.admit(SourceId(id));
    }
    let one = table.cache[&SourceId(0)].bytes;
    assert!(table.bytes > u64::from(u32::MAX));
    assert_eq!(table.bytes, 1024 * one);
    table.charge(SourceId(0));
    table.remove(SourceId(1));
    assert_eq!(table.bytes, 1023 * one);
}
