//! Compressed input ingestion of the decode worker actor (issue #86).
//! `cargo bench -p rg-decode --bench ingest`
//!
//! Chunks arrive at the 64 KiB staging size, as they do from the worker's
//! network reader. The timer covers the whole actor: accepting a chunk, then
//! exporting and acknowledging its rows, which resumes any suffix that waited
//! for slab credit. Allocations are counted inside `DecodeWorker::ingest` only.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use rg_core::{BlockKey, ByteOrder, FetchId, SampleType, SourceId};
use rg_decode::{
    BlockDescriptor, DecodeError, DecodeWorker, Event, FetchDescriptor, JpegPath, STAGING_BYTES,
};
use rg_format::{BandLayout, BlockEncoding, SampleEncoding};
use rg_format::{BlockSpec, SinkMode};
use rg_transport::ResponseMeta;

struct Meter;
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED: AtomicU64 = AtomicU64::new(0);
#[global_allocator]
static METER: Meter = Meter;

// SAFETY: The allocator forwards layouts and addresses unchanged to System.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        ALLOCATED.fetch_add(layout.size() as u64, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        ALLOCATED.fetch_add(size as u64, Relaxed);
        unsafe { System.realloc(p, layout, size) }
    }
}

const WIDTH: u32 = 1024;
const HEIGHT: u32 = 1024;

#[derive(Default)]
struct Totals {
    actor: Duration,
    chunks: u64,
    refused: u64,
    compressed: u64,
    decoded: u64,
    allocations: u64,
    allocated: u64,
}

fn drain(actor: &mut DecodeWorker, slab: usize, totals: &mut Totals) {
    while let Some(e) = actor.next_event(slab) {
        if let Event::Strip {
            key,
            generation,
            rows,
            bytes,
            ..
        } = e
        {
            totals.decoded += black_box(bytes).len() as u64;
            actor.ack_rows(key, generation, rows.end);
        }
    }
}

/// Decode one 1 MiB block per fetch, `blocks` times, on a single actor.
fn run(
    codec: BlockEncoding,
    sink_mode: SinkMode,
    input: &[u8],
    slab: usize,
    blocks: u64,
) -> Totals {
    let mut actor = DecodeWorker::default();
    let mut totals = Totals::default();
    for i in 0..blocks {
        let b = BlockDescriptor {
            key: BlockKey {
                source: SourceId(0),
                ifd: 0,
                block_idx: i as u32,
            },
            generation: 0,
            offset: 0,
            len: input.len() as u32,
            stop_row: None,
            spec: BlockSpec {
                width: WIDTH,
                height: HEIGHT,
                sample_type: SampleType::Uint8,
                layout: rg_format::SampleLayout::Interleaved { spp: 1 },
                band_layout: BandLayout::Together,
                encoding: codec,
                predictor: SampleEncoding::None,
                byte_order: ByteOrder::Little,
                interpretation: rg_format::SampleInterpretation::Gray,
                nodata: None,
            },
            sink_mode,
            tee: false,
            jpeg_path: JpegPath::Zune,
        };
        let d = FetchDescriptor {
            epoch: 0,
            fetch: FetchId(i + 1),
            source: b.key.source,
            start: 0,
            end: u64::from(b.len),
            validator: None,
            blocks: vec![b],
        };
        actor.begin_fetch(&d.encode().unwrap()).unwrap();
        let response = ResponseMeta {
            status: 206,
            content_range_start: Some(0),
            content_range_end_inclusive: Some(d.end - 1),
            content_length: Some(d.end),
            complete_length: Some(d.end),
            validator: None,
        };
        actor.response_begin(d.fetch, &response).unwrap();
        for chunk in input.chunks(STAGING_BYTES) {
            loop {
                let (count, bytes) = (ALLOCATIONS.load(Relaxed), ALLOCATED.load(Relaxed));
                let start = Instant::now();
                let result = actor.ingest(d.fetch, black_box(chunk));
                totals.allocations += ALLOCATIONS.load(Relaxed) - count;
                totals.allocated += ALLOCATED.load(Relaxed) - bytes;
                drain(&mut actor, slab, &mut totals);
                totals.actor += start.elapsed();
                match result {
                    Ok(()) => break,
                    // Rows of the previous chunk still wait for slab credit.
                    Err(DecodeError::WouldOverrun) => totals.refused += 1,
                    Err(e) => panic!("{e}"),
                }
            }
            totals.chunks += 1;
            totals.compressed += chunk.len() as u64;
        }
        let start = Instant::now();
        actor.fetch_end(d.fetch, true).unwrap();
        drain(&mut actor, slab, &mut totals);
        totals.actor += start.elapsed();
        assert!(!actor.has_fetch(d.fetch));
    }
    assert_eq!(totals.decoded, blocks * u64::from(WIDTH * HEIGHT));
    totals
}

fn report(name: &str, codec: BlockEncoding, sink_mode: SinkMode, input: &[u8], slab: usize) {
    const BLOCKS: u64 = 256;
    run(codec, sink_mode, input, slab, 16);
    let mut best = run(codec, sink_mode, input, slab, BLOCKS);
    for _ in 0..6 {
        let next = run(codec, sink_mode, input, slab, BLOCKS);
        if next.actor < best.actor {
            best = next;
        }
    }
    let mib = |n: u64| n as f64 / (1 << 20) as f64;
    let seconds = best.actor.as_secs_f64();
    println!(
        "{name:<34} {:>8.1} compressed MiB/s {:>8.1} decoded MiB/s {:>7.2} us/chunk \
         {:>5.2} allocs/chunk {:>7.0} alloc B/chunk {:>5.2} refusals/chunk",
        mib(best.compressed) / seconds,
        mib(best.decoded) / seconds,
        seconds * 1e6 / best.chunks as f64,
        best.allocations as f64 / best.chunks as f64,
        best.allocated as f64 / best.chunks as f64,
        best.refused as f64 / best.chunks as f64,
    );
}

fn main() {
    // Incompressible pixels: stored blocks keep the inflate cost near a copy,
    // so the transport overhead around the codec is what varies.
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let noise: Vec<u8> = (0..WIDTH * HEIGHT)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u8
        })
        .collect();
    // Smooth imagery with sensor noise in the low bits (about 2:1).
    let terrain: Vec<u8> = noise
        .iter()
        .enumerate()
        .map(|(i, n)| ((i as u32 % WIDTH) / 8 + (i as u32 / WIDTH) / 16) as u8 + (n & 7))
        .collect();
    let deflate = |pixels: &[u8]| {
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(pixels).unwrap();
        z.finish().unwrap()
    };
    // A quarter of each 64 KiB chunk fits the row window: the rest waits for credit.
    let window = SinkMode::Window { rows: 16 };
    let slab = 128 << 10;
    report(
        "none, full sink (immediate)",
        BlockEncoding::Raw,
        SinkMode::Full,
        &noise,
        slab,
    );
    report(
        "none, 16-row window (credit)",
        BlockEncoding::Raw,
        window,
        &noise,
        slab,
    );
    report(
        "deflate stored, full sink",
        BlockEncoding::Deflate,
        SinkMode::Full,
        &deflate(&noise),
        slab,
    );
    report(
        "deflate 2:1, full sink (immediate)",
        BlockEncoding::Deflate,
        SinkMode::Full,
        &deflate(&terrain),
        slab,
    );
    report(
        "deflate 2:1, 16-row window (credit)",
        BlockEncoding::Deflate,
        window,
        &deflate(&terrain),
        slab,
    );
}
