use super::*;

use std::io::Write;

use cogzilla_codec::{Compression, PlanarConfig, Predictor};
use rg_core::{ByteOrder, SampleType};
use rg_format::SinkMode;

fn block(idx: u32, offset: u64, len: u32) -> BlockDescriptor {
    BlockDescriptor {
        key: BlockKey {
            source: SourceId(23),
            ifd: 7,
            block_idx: idx,
        },
        generation: 11,
        offset,
        len,
        stop_row: None,
        spec: BlockSpec {
            width: 4,
            height: 8,
            sample_type: SampleType::Uint8,
            layout: rg_format::SampleLayout::Interleaved { spp: 1 },
            zarr_codec: None,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            byte_order: ByteOrder::Big,
            photometric: 1,
            nodata: Some(-1.0),
        },
        sink_mode: SinkMode::Window { rows: 2 },
        tee: false,
        jpeg_path: JpegPath::Zune,
    }
}

fn desc(blocks: Vec<BlockDescriptor>) -> FetchDescriptor {
    FetchDescriptor {
        epoch: 12,
        fetch: FetchId(9007199254740993),
        source: SourceId(23),
        start: blocks.iter().map(|b| b.offset).min().unwrap(),
        end: blocks
            .iter()
            .map(|b| b.offset + u64::from(b.len))
            .max()
            .unwrap(),
        validator: Some("etag".into()),
        blocks,
    }
}

fn meta(d: &FetchDescriptor) -> ResponseMeta {
    ResponseMeta {
        status: 206,
        content_range_start: Some(d.start),
        content_range_end_inclusive: Some(d.end - 1),
        content_length: Some(d.end - d.start),
        complete_length: Some(d.end),
        validator: d.validator.clone(),
    }
}

fn open(w: &mut DecodeWorker, d: &FetchDescriptor) {
    assert_eq!(w.begin_fetch(&d.encode().unwrap()).unwrap(), d.fetch);
    w.response_begin(d.fetch, &meta(d)).unwrap();
}

#[test]
fn descriptor_golden_offsets_omit_nodata_and_reject_malformed() {
    let d = desc(vec![block(17, 1u64 << 54, 32)]);
    let wire = d.encode().unwrap();
    assert_eq!(wire.len(), 41 + 4 + 52);
    assert_eq!(&wire[..8], b"RGFD\x01\x00\x01\x00");
    assert_eq!(&wire[8..12], &12u32.to_le_bytes());
    assert_eq!(&wire[12..20], &d.fetch.0.to_le_bytes());
    assert_eq!(&wire[40..45], b"\x04etag");
    let b = &wire[45..];
    assert_eq!(&b[..8], &[23, 0, 0, 0, 7, 0, 2, 0]);
    assert_eq!(&b[16..24], &(1u64 << 54).to_le_bytes());
    assert_eq!(&b[28..32], &u32::MAX.to_le_bytes());
    assert_eq!(
        &b[32..],
        &[4, 0, 0, 0, 8, 0, 0, 0, 3, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0]
    );
    let parsed = FetchDescriptor::decode(&wire).unwrap();
    assert_eq!(parsed.blocks[0].spec.nodata, None);
    assert_eq!(parsed.encode().unwrap(), wire);
    for len in 0..wire.len() {
        assert!(FetchDescriptor::decode(&wire[..len]).is_err());
    }
    for pos in [
        0,
        4,
        6,
        40,
        41,
        45,
        45 + 40,
        45 + 43,
        45 + 44,
        45 + 46,
        45 + 48,
        45 + 51,
    ] {
        let mut bad = wire.clone();
        bad[pos] = 255;
        assert!(FetchDescriptor::decode(&bad).is_err(), "offset {pos}");
    }
    let mut trailing = wire;
    trailing.push(0);
    assert!(FetchDescriptor::decode(&trailing).is_err());
}

#[test]
fn all_or_nothing_overrun_across_aliased_blocks_and_gaps() {
    let first = block(1, 100, 32);
    let mut second = block(2, 104, 32);
    second.sink_mode = SinkMode::Full;
    let d = desc(vec![first, second]);
    let mut w = DecodeWorker::default();
    open(&mut w, &d);
    let input: Vec<_> = (0..36).collect();
    w.ingest(d.fetch, &input[..8]).unwrap();
    assert!(matches!(
        w.ingest(d.fetch, &input[8..]),
        Err(DecodeError::WouldOverrun)
    ));
    assert!(matches!(
        w.next_event(0),
        Some(Event::Progress { cursor: 108, .. })
    ));
    let mut seen: BTreeMap<BlockKey, Vec<u8>> = BTreeMap::new();
    let mut settled = 0;
    let drain =
        |w: &mut DecodeWorker, seen: &mut BTreeMap<BlockKey, Vec<u8>>, settled: &mut usize| {
            while let Some(e) = w.next_event(4) {
                match e {
                    Event::Strip {
                        key,
                        generation,
                        rows,
                        bytes,
                        ..
                    } => {
                        let out = seen.entry(key).or_default();
                        assert_eq!(rows.start as usize * 4, out.len());
                        out.extend_from_slice(bytes);
                        w.ack_rows(key, generation, rows.end);
                    }
                    Event::Block {
                        kind: BlockEnd::Settled { rows: 8 },
                        ..
                    } => *settled += 1,
                    Event::Progress { .. } => {}
                    e => panic!("unexpected {e:?}"),
                }
            }
        };
    drain(&mut w, &mut seen, &mut settled);
    w.ingest(d.fetch, &input[8..]).unwrap();
    w.fetch_end(d.fetch, true).unwrap();
    drain(&mut w, &mut seen, &mut settled);
    assert_eq!(seen[&first.key], input[..32]);
    assert_eq!(seen[&second.key], input[4..]);
    assert_eq!(settled, 2);
    assert_eq!(w.reserved(), 0);
    assert!(!w.has_fetch(d.fetch));
}

fn export_all(w: &mut DecodeWorker, seen: &mut BTreeMap<BlockKey, Vec<u8>>) {
    while let Some(e) = w.next_event(4) {
        if let Event::Strip {
            key,
            generation,
            rows,
            bytes,
            ..
        } = e
        {
            seen.entry(key).or_default().extend_from_slice(bytes);
            w.ack_rows(key, generation, rows.end);
        }
    }
}

#[test]
fn immediately_consumed_input_is_borrowed_and_never_staged() {
    let mut b = block(0, 0, 32);
    b.sink_mode = SinkMode::Full;
    let d = desc(vec![b]);
    let mut w = DecodeWorker::default();
    open(&mut w, &d);
    let input: Vec<_> = (0..32).collect();
    for chunk in input.chunks(12) {
        w.ingest(d.fetch, chunk).unwrap();
        assert!(w.staged.is_none());
        assert!(w.staging.is_empty());
    }
    assert_eq!(w.staging.capacity(), STAGING_BYTES);
    w.fetch_end(d.fetch, true).unwrap();
    let mut seen = BTreeMap::new();
    export_all(&mut w, &mut seen);
    assert_eq!(seen[&b.key], input);
    assert!(!w.has_fetch(d.fetch));
}

#[test]
fn only_the_suffix_blocked_by_slab_credit_is_retained() {
    let b = block(0, 0, 32);
    let d = desc(vec![b]);
    let mut w = DecodeWorker::default();
    open(&mut w, &d);
    let input: Vec<_> = (0..32).collect();
    // Two rows fill the window. The other four rows wait for credit.
    w.ingest(d.fetch, &input[..24]).unwrap();
    assert_eq!(w.staging, input[8..24]);
    let staged = w.staged.as_ref().unwrap();
    assert_eq!(staged.slices.len(), 1);
    assert_eq!(staged.slices[0].range, 0..16);
    assert!(matches!(
        w.ingest(d.fetch, &input[24..]),
        Err(DecodeError::WouldOverrun)
    ));
    let mut seen = BTreeMap::new();
    export_all(&mut w, &mut seen);
    assert!(w.staged.is_none());
    w.ingest(d.fetch, &input[24..]).unwrap();
    w.fetch_end(d.fetch, true).unwrap();
    export_all(&mut w, &mut seen);
    assert_eq!(seen[&b.key], input);
    assert_eq!(w.reserved(), 0);
}

#[test]
fn retained_suffix_starts_at_the_earliest_byte_an_aliased_block_still_needs() {
    let first = block(1, 100, 32);
    let mut second = block(2, 104, 32);
    second.sink_mode = SinkMode::Full;
    let d = desc(vec![first, second]);
    let mut w = DecodeWorker::default();
    open(&mut w, &d);
    let input: Vec<_> = (0..36).collect();
    // The first block stalls after two rows while the second, which shares
    // bytes 4.., has not started.
    w.ingest(d.fetch, &input).unwrap();
    assert_eq!(w.staging, input[4..]);
    let ranges: Vec<_> = w
        .staged
        .as_ref()
        .unwrap()
        .slices
        .iter()
        .map(|s| s.range.clone())
        .collect();
    assert_eq!(ranges, [4..28, 0..32]);
    w.fetch_end(d.fetch, true).unwrap();
    let mut seen = BTreeMap::new();
    export_all(&mut w, &mut seen);
    assert_eq!(seen[&first.key], input[..32]);
    assert_eq!(seen[&second.key], input[4..]);
    assert_eq!(w.reserved(), 0);
    assert!(!w.has_fetch(d.fetch));
}

#[test]
fn high_ratio_deflate_progresses_through_one_row_slabs_at_eof() {
    let pixels: Vec<_> = (0..32768).map(|i| (i % 17) as u8).collect();
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    z.write_all(&pixels).unwrap();
    let input = z.finish().unwrap();
    let mut b = block(0, 0, input.len() as u32);
    b.spec.compression = Compression::Deflate;
    b.spec.width = 128;
    b.spec.height = 256;
    b.sink_mode = SinkMode::Window { rows: 1 };
    let d = desc(vec![b]);
    let mut w = DecodeWorker::with_budget(
        STAGING_BYTES + fetch_overhead(1).unwrap() + b.footprint().unwrap(),
    );
    open(&mut w, &d);
    w.ingest(d.fetch, &input).unwrap();
    w.fetch_end(d.fetch, true).unwrap();
    let mut out = vec![];
    while let Some(e) = w.next_event(128) {
        match e {
            Event::Strip {
                key,
                generation,
                rows,
                bytes,
                ..
            } => {
                assert_eq!(rows.end - rows.start, 1);
                out.extend_from_slice(bytes);
                w.ack_rows(key, generation, rows.end);
            }
            Event::Block {
                kind: BlockEnd::Settled { rows: 256 },
                ..
            }
            | Event::Progress { .. } => {}
            e => panic!("{e:?}"),
        }
    }
    assert_eq!(out, pixels);
    assert_eq!(w.used(), STAGING_BYTES);
    assert!(!w.has_fetch(d.fetch));
}

#[test]
fn stopped_horizon_can_grow_only_before_it_is_reached() {
    let mut b = block(0, 0, 32);
    b.stop_row = Some(1);
    let d = desc(vec![b]);
    let mut w = DecodeWorker::default();
    open(&mut w, &d);
    assert!(w.extend_stop_row(b.key, b.generation, Some(2)));
    w.ingest(d.fetch, &[7; 12]).unwrap();
    assert!(!w.extend_stop_row(b.key, b.generation, None));
    assert!(matches!(
        w.next_event(0),
        Some(Event::Progress { cursor: 12, .. })
    ));
    assert!(
        matches!(w.next_event(8),Some(Event::Strip{rows,bytes,..}) if rows==(0..2) && bytes==[7;8])
    );
    w.ack_rows(b.key, b.generation, 2);
    assert!(matches!(
        w.next_event(0),
        Some(Event::Block {
            kind: BlockEnd::Stopped { rows: 2 },
            ..
        })
    ));
    assert_eq!(w.cancel(d.fetch), fetch_overhead(1).unwrap());
}

#[test]
fn missing_response_validator_requires_an_unpinned_descriptor() {
    let mut d = desc(vec![block(0, 150, 32)]);
    let mut response = meta(&d);
    response.validator = None;
    let mut pinned = DecodeWorker::default();
    pinned.begin_fetch(&d.encode().unwrap()).unwrap();
    assert!(pinned.response_begin(d.fetch, &response).is_err());
    assert!(matches!(
        pinned.ingest(d.fetch, &[1]),
        Err(DecodeError::Inactive)
    ));
    pinned.response_begin(d.fetch, &meta(&d)).unwrap();

    d.validator = None;
    let mut unpinned = DecodeWorker::default();
    unpinned.begin_fetch(&d.encode().unwrap()).unwrap();
    unpinned.response_begin(d.fetch, &response).unwrap();
    unpinned.ingest(d.fetch, &[1]).unwrap();
}

#[test]
fn truncated_body_and_wrong_validator_cannot_settle() {
    let b = block(0, 150, 32);
    let d = desc(vec![b]);
    let mut w = DecodeWorker::default();
    w.begin_fetch(&d.encode().unwrap()).unwrap();
    let mut m = meta(&d);
    m.status = 503;
    assert!(w.response_begin(d.fetch, &m).is_err());
    assert!(matches!(
        w.ingest(d.fetch, &[1]),
        Err(DecodeError::Inactive)
    ));
    m.status = 206;
    m.validator = Some("new version".into());
    assert!(w.response_begin(d.fetch, &m).is_err());
    assert!(w.response_begin(d.fetch, &meta(&d)).is_ok());
    w.ingest(d.fetch, &[0; 2]).unwrap();
    assert!(matches!(
        w.fetch_end(d.fetch, true),
        Err(DecodeError::Range(_))
    ));
    assert!(matches!(
        w.next_event(0),
        Some(Event::Progress { cursor: 152, .. })
    ));
    assert!(matches!(
        w.next_event(0),
        Some(Event::Block {
            kind: BlockEnd::Failed,
            ..
        })
    ));
    assert!(!w.has_fetch(d.fetch));
    assert_eq!(w.reserved(), 0);
}

#[test]
fn cancellation_frees_staged_suffix_and_epoch_reset_fences_old_fetches() {
    let b = block(0, 0, 32);
    let d = desc(vec![b]);
    let mut w = DecodeWorker::default();
    open(&mut w, &d);
    w.ingest(d.fetch, &[1; 24]).unwrap();
    assert_eq!(
        w.cancel(d.fetch),
        fetch_overhead(1).unwrap() + b.footprint().unwrap()
    );
    assert!(w.next_event(99).is_none());
    w.reset(13);
    assert!(w.begin_fetch(&d.encode().unwrap()).is_err());
    w.reset(12);
    assert!(w.begin_fetch(&d.encode().unwrap()).is_err());
    let mut d = d;
    d.epoch = 13;
    open(&mut w, &d);
    assert_eq!(
        w.reserved(),
        fetch_overhead(1).unwrap() + b.footprint().unwrap()
    );
}

#[test]
fn admission_is_atomic_on_budget_exhaustion() {
    let b = block(0, 0, 32);
    let d = desc(vec![b, block(1, 100, 32)]);
    let mut w = DecodeWorker::with_budget(
        STAGING_BYTES + fetch_overhead(1).unwrap() + b.footprint().unwrap(),
    );
    assert!(w.begin_fetch(&d.encode().unwrap()).is_err());
    assert_eq!(w.reserved(), 0);
    assert!(!w.has_fetch(d.fetch));
    assert_eq!(w.used(), 0);
    open(&mut w, &desc(vec![b]));
    assert!(w.register_tables(b.key.source, b.key.ifd, vec![1]).is_err());
}

#[test]
fn stop_waiting_for_slab_fences_the_network_cursor() {
    let mut b = block(1, 100, 32);
    b.stop_row = Some(2);
    let d = desc(vec![b]);
    let mut w = DecodeWorker::default();
    open(&mut w, &d);
    w.ingest(d.fetch, &[0; 8]).unwrap();
    assert!(matches!(
        w.next_event(0),
        Some(Event::Progress { cursor: 108, .. })
    ));
    assert!(w.next_event(0).is_none());
    assert!(matches!(
        w.ingest(d.fetch, &[0; 8]),
        Err(DecodeError::WouldOverrun)
    ));
    assert!(matches!(w.next_event(8),Some(Event::Strip{rows,..}) if rows==(0..2)));
    w.ack_rows(b.key, b.generation, 2);
    assert!(matches!(
        w.ingest(d.fetch, &[0; 8]),
        Err(DecodeError::WouldOverrun)
    ));
    assert!(matches!(
        w.next_event(0),
        Some(Event::Block {
            kind: BlockEnd::Stopped { rows: 2 },
            ..
        })
    ));
    w.cancel(d.fetch);
}

#[test]
fn zstd_window_beyond_worker_credit_requests_local_retry() {
    // 128 MiB streaming window around one raw byte. The local decoder can
    // handle this frame with its usual history limit and lazy reservation.
    let payload = [0x28, 0xb5, 0x2f, 0xfd, 0, 0x88, 9, 0, 0, 42];
    let mut b = block(0, 0, payload.len() as u32);
    b.spec.width = 1;
    b.spec.height = 1;
    b.spec.compression = Compression::Zstd;
    let mut local = StreamBlockDecoder::new(b.spec).unwrap();
    local.push_bytes(&payload).unwrap();
    assert_eq!(local.finish().unwrap().buf, [42]);
    let d = desc(vec![b]);
    let mut w = DecodeWorker::default();
    open(&mut w, &d);
    w.ingest(d.fetch, &payload).unwrap();
    w.fetch_end(d.fetch, true).unwrap();
    assert!(matches!(w.next_event(0), Some(Event::Progress { .. })));
    assert!(matches!(
        w.next_event(0),
        Some(Event::Block {
            kind: BlockEnd::NeedsLocal,
            ..
        })
    ));
    assert_eq!(w.reserved(), 0);
}
