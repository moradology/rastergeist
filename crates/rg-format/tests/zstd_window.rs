// Separate test binary so allocation measurements only include these tiny frames.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use cogzilla_codec::{Compression, PlanarConfig, Predictor};
use cogzilla_raster::SampleType;
use rg_core::ByteOrder;
use rg_format::{BlockSpec, StreamBlockDecoder};

struct CountingAllocator;
static LARGEST: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

// SAFETY: Both operations forward the original arguments to the system allocator.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn decoder(reuse: bool) -> StreamBlockDecoder {
    let mut decoder = StreamBlockDecoder::new(BlockSpec {
        width: 1,
        height: 1,
        sample_type: SampleType::Uint8,
        layout: rg_format::SampleLayout::Interleaved { spp: 1 },
        zarr_codec: None,
        samples_per_pixel: 1,
        planar_config: PlanarConfig::Chunky,
        compression: Compression::Zstd,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: 1,
        nodata: None,
    })
    .unwrap();
    if reuse {
        // A complete empty frame exercises DecodeBuffer::reset on the next header.
        decoder
            .push_bytes(&[0x28, 0xb5, 0x2f, 0xfd, 0x20, 0, 1, 0, 0])
            .unwrap();
    }
    decoder
}

#[test]
fn large_streaming_window_reserves_only_for_the_tile() {
    let header = [0x28, 0xb5, 0x2f, 0xfd, 0, 0x88];
    for reuse in [false, true] {
        let mut truncated = decoder(reuse);
        assert_eq!(truncated.push_bytes(&header).unwrap(), 0);
        assert!(truncated.finish().is_err());

        let mut complete = decoder(reuse);
        complete.push_bytes(&header).unwrap();
        complete.push_bytes(&[9, 0, 0, 42]).unwrap();
        let block = complete.finish().unwrap();
        assert_eq!(block.height, 1);
        assert_eq!(block.row_bytes(0), &[42]);
    }
    assert!(LARGEST.load(Ordering::Relaxed) < 1024 * 1024);
}

#[test]
fn single_segment_128_mib_content_size_fails_on_the_header() {
    let header = [0x28, 0xb5, 0x2f, 0xfd, 0xa0, 0, 0, 0, 8];
    for reuse in [false, true] {
        let mut dec = decoder(reuse);
        assert!(dec.push_bytes(&header).is_err());
        assert_eq!(dec.watermark(), 0);
        assert!(dec.finish().is_err());
    }
    assert!(LARGEST.load(Ordering::Relaxed) < 1024 * 1024);
}
