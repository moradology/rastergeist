//! Standalone binary, so no other tests run on the measured allocator.
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use cogzilla_codec::{Compression, PlanarConfig, Predictor};
use rg_core::{BlockKey, ByteOrder, FetchId, SampleType, SourceId};
use rg_decode::{
    BlockDescriptor, BlockEnd, DecodeWorker, Event, FetchDescriptor, JpegPath, STAGING_BYTES,
};
use rg_format::{BlockSpec, SinkMode};
use rg_transport::ResponseMeta;

struct Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static METER: Meter = Meter;

// SAFETY: The allocator forwards layouts and addresses unchanged to System.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            PEAK.fetch_max(
                LIVE.fetch_add(layout.size(), Relaxed) + layout.size(),
                Relaxed,
            );
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(p, layout) }
    }
}

fn measure(codec: Compression, input: &[u8], width: u32, height: u32, window_rows: u32) {
    let sink_mode = if matches!(codec, Compression::Lzw | Compression::Jpeg) {
        SinkMode::Full
    } else {
        SinkMode::Window { rows: window_rows }
    };
    let b = BlockDescriptor {
        key: BlockKey {
            source: SourceId(0),
            ifd: 0,
            block_idx: 0,
        },
        generation: 0,
        offset: 0,
        len: input.len() as u32,
        stop_row: None,
        spec: BlockSpec {
            width,
            height,
            sample_type: SampleType::Uint8,
            layout: rg_format::SampleLayout::Interleaved { spp: 1 },
            zarr_codec: None,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: codec,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            nodata: None,
        },
        sink_mode,
        tee: false,
        jpeg_path: JpegPath::Zune,
    };
    let d = FetchDescriptor {
        epoch: 0,
        fetch: FetchId(1),
        source: b.key.source,
        start: 0,
        end: u64::from(b.len),
        validator: None,
        blocks: vec![b],
    };
    let blob = d.encode().unwrap();
    let budget = STAGING_BYTES + rg_decode::fetch_overhead(1).unwrap() + b.footprint().unwrap();
    let mut actor = DecodeWorker::with_budget(budget);
    let response = ResponseMeta {
        status: 206,
        content_range_start: Some(0),
        content_range_end_inclusive: Some(d.end - 1),
        content_length: Some(d.end),
        complete_length: Some(d.end),
        validator: None,
    };
    let baseline = LIVE.load(Relaxed);
    PEAK.store(baseline, Relaxed);
    actor.begin_fetch(&blob).unwrap();
    actor.response_begin(d.fetch, &response).unwrap();
    let mut exported = 0;
    for chunk in input.chunks(1024) {
        actor.ingest(d.fetch, chunk).unwrap();
        while let Some(e) = actor.next_event(4096) {
            match e {
                Event::Strip { rows, bytes, .. } => {
                    assert_eq!(rows.start, exported);
                    assert_eq!(bytes.len() as u32, (rows.end - rows.start) * width);
                    exported = rows.end;
                    actor.ack_rows(b.key, 0, rows.end);
                }
                Event::Block {
                    kind: BlockEnd::Settled { rows },
                    ..
                } => assert_eq!(rows, height),
                Event::Progress { .. } => {}
                e => panic!("{e:?}"),
            }
        }
    }
    actor.fetch_end(d.fetch, true).unwrap();
    assert!(!actor.has_fetch(d.fetch));
    let peak = PEAK.load(Relaxed) - baseline;
    assert!(
        LIVE.load(Relaxed) - baseline <= actor.used(),
        "uncounted idle allocation"
    );
    assert_eq!(exported, height);
    eprintln!("{codec:?}: {peak} B observed, {budget} B reserved");
    assert!(
        peak <= budget,
        "{codec:?} allocated {peak} with a {budget}-byte reservation"
    );
}

#[test]
fn block_reservations_cover_live_heap_with_ingest_and_control_state() {
    measure(Compression::None, &[77], 1, 1, 1);
    // Clear, literal 'A', EOI encoded using 9-bit TIFF codes.
    measure(Compression::Lzw, &[0x80, 0x10, 0x60, 0x20], 1, 1, 1);
    let plain = vec![12u8; 8192];
    let mut encoder = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::best());
    encoder.write_all(&plain).unwrap();
    measure(
        Compression::Deflate,
        &encoder.finish().unwrap(),
        1,
        plain.len() as u32,
        32,
    );
    // One RLE block, 128 KiB decoded output. The frame must drain history
    // through repeated strip acknowledgements without exceeding its charge.
    let mut zstd = vec![0x28, 0xb5, 0x2f, 0xfd, 0, 0x38];
    zstd.extend_from_slice(&(((128u32 * 1024) << 3) | 3).to_le_bytes()[..3]);
    zstd.push(73);
    measure(Compression::Zstd, &zstd, 1, 128 * 1024, 128);
    // A raw eight-byte prefix followed by a compressed backreference block.
    let sequences = [
        0x28, 0xb5, 0x2f, 0xfd, 0x20, 16, 64, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 61, 0, 0, 0, 1, 0x54,
        0, 3, 5, 0x0b,
    ];
    measure(Compression::Zstd, &sequences, 1, 16, 1);
    measure(
        Compression::Jpeg,
        include_bytes!("fixtures/gray-progressive.jpg"),
        256,
        256,
        0,
    );
    measure_boundary_handoff();
}

/// A boundary-crossing chunk settles block 0 while staging block 1. Retiring
/// block 0 in `next_event()` must drop block 0's decoder BEFORE `pump()`
/// activates block 1, keeping peak live heap within a single block's reservation.
fn measure_boundary_handoff() {
    let w = 256u32;
    let h = 256u32;
    let pixels: Vec<u8> = (0..(w * h) as usize).map(|i| (i % 251) as u8).collect();
    let mut enc = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::fast());
    enc.write_all(&pixels).unwrap();
    let compressed = enc.finish().unwrap();

    let mut wire = Vec::with_capacity(compressed.len() * 2);
    wire.extend_from_slice(&compressed);
    wire.extend_from_slice(&compressed);

    let make = |idx: u32, offset: u64| BlockDescriptor {
        key: BlockKey {
            source: SourceId(0),
            ifd: 0,
            block_idx: idx,
        },
        generation: 0,
        offset,
        len: compressed.len() as u32,
        stop_row: None,
        spec: BlockSpec {
            width: w,
            height: h,
            sample_type: SampleType::Uint8,
            layout: rg_format::SampleLayout::Interleaved { spp: 1 },
            zarr_codec: None,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Deflate,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            nodata: None,
        },
        sink_mode: SinkMode::Full,
        tee: false,
        jpeg_path: JpegPath::Zune,
    };
    let b0 = make(0, 0);
    let b1 = make(1, compressed.len() as u64);
    let d = FetchDescriptor {
        epoch: 0,
        fetch: FetchId(2),
        source: SourceId(0),
        start: 0,
        end: wire.len() as u64,
        validator: None,
        blocks: vec![b0, b1],
    };
    let blob = d.encode().unwrap();
    // Budget covers only ONE full block (max_overlap), NOT two simultaneous decoders.
    let budget = STAGING_BYTES + rg_decode::fetch_overhead(2).unwrap() + b0.footprint().unwrap();
    let mut actor = DecodeWorker::with_budget(budget);
    let response = ResponseMeta {
        status: 206,
        content_range_start: Some(0),
        content_range_end_inclusive: Some(d.end - 1),
        content_length: Some(d.end),
        complete_length: Some(d.end),
        validator: None,
    };
    let baseline = LIVE.load(Relaxed);
    PEAK.store(baseline, Relaxed);
    actor.begin_fetch(&blob).unwrap();
    actor.response_begin(d.fetch, &response).unwrap();
    let mut settled = 0usize;
    for chunk in wire.chunks(32 * 1024) {
        loop {
            match actor.ingest(d.fetch, chunk) {
                Ok(()) => break,
                Err(rg_decode::DecodeError::WouldOverrun) => {
                    while let Some(e) = actor.next_event(64 * 1024) {
                        match e {
                            Event::Strip {
                                key,
                                generation,
                                rows,
                                ..
                            } => actor.ack_rows(key, generation, rows.end),
                            Event::Block {
                                kind: BlockEnd::Settled { rows },
                                ..
                            } => {
                                assert_eq!(rows, h);
                                settled += 1;
                            }
                            Event::Progress { .. } => {}
                            other => panic!("{other:?}"),
                        }
                    }
                }
                Err(e) => panic!("{e:?}"),
            }
        }
        while let Some(e) = actor.next_event(64 * 1024) {
            match e {
                Event::Strip {
                    key,
                    generation,
                    rows,
                    ..
                } => actor.ack_rows(key, generation, rows.end),
                Event::Block {
                    kind: BlockEnd::Settled { rows },
                    ..
                } => {
                    assert_eq!(rows, h);
                    settled += 1;
                }
                Event::Progress { .. } => {}
                other => panic!("{other:?}"),
            }
        }
    }
    actor.fetch_end(d.fetch, true).unwrap();
    assert_eq!(settled, 2);
    assert!(!actor.has_fetch(d.fetch));
    let peak = PEAK.load(Relaxed) - baseline;
    assert!(
        peak <= budget,
        "boundary handoff allocated {peak} B with a {budget} B single-block reservation"
    );
}
