//! cargo run --release -p rg-decode --example share_bench
//! One GET per iteration. Transport includes index construction and settlement.
//! Worker timing covers ingestion, export and EOF after descriptor admission.
use cogzilla_codec::{Compression, PlanarConfig, Predictor};
use rg_core::{BlockKey, ByteOrder, FetchId, ObjectId, SampleType, SourceId};
use rg_decode::{BlockDescriptor, DecodeWorker, Event, FetchDescriptor, JpegPath, STAGING_BYTES};
use rg_format::{BlockSpec, SinkMode};
use rg_transport::{CoalescedBlock, Fetch, FetchOwner, FetchTable, ResponseMeta};
use std::{collections::BTreeMap, hint::black_box, time::Instant};

const LEN: usize = 16384;
const ID: FetchId = FetchId(1);
const SOURCE: SourceId = SourceId(0);

fn block(i: usize) -> BlockDescriptor {
    // Alternate a 2 KiB hole with a 2 KiB overlap.
    BlockDescriptor {
        key: BlockKey {
            source: SOURCE,
            ifd: 0,
            block_idx: i as u32,
        },
        generation: 1,
        offset: (i * LEN + (i % 2) * 2048) as u64,
        len: LEN as u32,
        stop_row: None,
        spec: BlockSpec {
            width: 256,
            height: 64,
            sample_type: SampleType::Uint8,
            layout: rg_format::SampleLayout::Interleaved { spp: 1 },
            zarr_codec: None,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            nodata: None,
        },
        sink_mode: SinkMode::Full,
        tee: false,
        jpeg_path: JpegPath::Zune,
    }
}

fn measure(n: usize, kib: usize) {
    let blocks: Vec<_> = (0..n).map(block).collect();
    let end = blocks.last().unwrap().offset + LEN as u64;
    let input: Vec<_> = (0..end)
        .map(|i| ((i * 73) ^ (i >> 8) ^ (i >> 16)) as u8)
        .collect();
    let ranges: Vec<_> = blocks
        .iter()
        .map(|b| CoalescedBlock {
            object: ObjectId::ROOT,
            key: b.key,
            offset: b.offset,
            len: b.len,
        })
        .collect();
    let generations: BTreeMap<_, _> = blocks.iter().map(|b| (b.key, b.generation)).collect();
    let blob = FetchDescriptor {
        epoch: 0,
        fetch: ID,
        source: SOURCE,
        start: 0,
        end,
        validator: None,
        blocks,
    }
    .encode()
    .unwrap();
    let response = ResponseMeta {
        status: 206,
        content_range_start: Some(0),
        content_range_end_inclusive: Some(end - 1),
        content_length: Some(end),
        complete_length: Some(end),
        validator: None,
    };
    let size = kib * 1024;
    let mut hits = 0;
    let iterations = 4096 / n;
    let start = Instant::now();
    for _ in 0..iterations {
        let mut table = FetchTable::default();
        table.insert(
            ID,
            Fetch::blocks(
                SOURCE,
                0..end,
                ranges.clone(),
                FetchOwner::Foreground,
                Default::default(),
            )
            .with_generations(|_| 1),
        );
        let mut bytes = 0;
        for chunk in input.chunks(size) {
            let result = table
                .ingest_at_generation(ID, black_box(chunk), true, 1, |k| {
                    generations.get(k).copied()
                })
                .unwrap();
            for s in black_box(result.slices) {
                bytes += s.range.len();
                hits += 1;
                if s.finishes_share {
                    table.mark_share_delivered(ID, s.share);
                }
            }
        }
        assert_eq!(bytes, n * LEN);
    }
    let transport = start.elapsed().as_secs_f64() * 1e6 / iterations as f64;
    let mut actor = DecodeWorker::with_budget(usize::MAX);
    let mut worker = 0.;
    let runs = 1024 / n;
    for run in 0..=runs {
        actor.begin_fetch(&blob).unwrap();
        actor.response_begin(ID, &response).unwrap();
        let mut seen = vec![0; n];
        let start = Instant::now();
        for chunk in input.chunks(size).map(Some).chain([None]) {
            if let Some(chunk) = chunk {
                for part in chunk.chunks(STAGING_BYTES) {
                    actor.ingest(ID, black_box(part)).unwrap();
                }
            } else {
                actor.fetch_end(ID, true).unwrap();
            }
            while let Some(event) = actor.next_event(128 << 10) {
                if let Event::Strip {
                    key,
                    generation,
                    rows,
                    bytes,
                    ..
                } = event
                {
                    let i = key.block_idx as usize;
                    assert_eq!(rows.start as usize * 256, seen[i]);
                    let base = ranges[i].offset as usize + seen[i];
                    if run == 0 {
                        assert_eq!(bytes, &input[base..base + bytes.len()]);
                    }
                    seen[i] += black_box(bytes).len();
                    actor.ack_rows(key, generation, rows.end);
                }
            }
        }
        if run != 0 {
            worker += start.elapsed().as_secs_f64() * 1e6;
        }
        assert!(!actor.has_fetch(ID));
        assert!(seen.iter().all(|&len| len == LEN));
    }
    println!(
        "{n} {kib} {} {} {} {transport:.5} {:.5}",
        input.len().div_ceil(size),
        hits / iterations,
        n * LEN,
        worker / runs as f64
    );
}

fn main() {
    println!("shares KiB chunks intersections decoded transport_us worker_us");
    for n in [1, 16, 64, 256] {
        for kib in [4, 8, 16, 32, 64, 128] {
            measure(n, kib);
        }
    }
}
