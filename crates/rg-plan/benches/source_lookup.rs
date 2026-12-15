//! Run with cargo bench -p rg-plan --bench source_lookup.
use rg_core::{Rect, SourceId};
use rg_format::{
    PlanarConfig, SourceIndex, ZarrIndex,
    fixture::{CogIndexBuilder, IfdMetaBuilder},
};
use rg_plan::{InputBinding, Plan, ReprojTarget, ResolvedBinding};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    collections::BTreeMap,
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

struct Count;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static GLOBAL: Count = Count;
// SAFETY: every allocation is delegated unchanged to the same system allocator.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
}
fn measure(name: &str, n: u32, mut run: impl FnMut(u32)) -> usize {
    run(0);
    let now = Instant::now();
    let start = ALLOCS.load(Relaxed);
    for i in 0..n {
        run(i)
    }
    let allocations = ALLOCS.load(Relaxed) - start;
    println!(
        "{name}: {:?}/op, {:.2} allocations/op",
        now.elapsed() / n,
        allocations as f64 / n as f64
    );
    allocations
}
fn lookup(name: &str, index: &SourceIndex) {
    let count = measure(name, 100_000, |i| {
        black_box(index.locate(0, i % 4, i / 4 % 4, (i % 3) as u16).unwrap());
    });
    assert_eq!(count, 0);
}
// Hash the complete graph outside the measured section, including the reverse
// index, storage reservations, dependencies, use positions and warp metadata.
fn fingerprint(plan: &Plan) {
    use std::hash::{DefaultHasher, Hasher};
    let mut hash = DefaultHasher::new();
    hash.write(format!("{plan:?}").as_bytes());
    println!("plan fingerprint {:016x}", hash.finish());
}
fn main() {
    let id = SourceId(1);
    let inputs = [0, 1, 2].map(|band| ResolvedBinding {
        source: id,
        ifd: 0,
        band,
    });
    for layout in [PlanarConfig::Chunky, PlanarConfig::Planar] {
        let d = IfdMetaBuilder::new(1024, 1024)
            .tile_size(256, 256)
            .bands(3)
            .planar(layout)
            .bbox([0., 0., 1024., 1024.])
            .build();
        let target = ReprojTarget {
            dst_crs: pure_proj::CrsModel::WEB_MERCATOR,
            dst_pixel_to_crs: d.pixel_to_crs,
            width: 1024,
            height: 1024,
            patch_size: 128,
            resample_halo: 0,
        };
        let index = SourceIndex::Tiff(CogIndexBuilder::from_ifd(d).epsg(3857).build());
        lookup(&format!("{layout:?}"), &index);
        let sources = BTreeMap::from([(id, index)]);
        fingerprint(
            &Plan::build(
                &sources,
                &inputs,
                Rect::new(0, 0, 1024, 1024),
                128,
                64 << 20,
            )
            .unwrap(),
        );
        measure("aligned", 500, |_| {
            black_box(
                Plan::build(
                    &sources,
                    &inputs,
                    Rect::new(0, 0, 1024, 1024),
                    128,
                    64 << 20,
                )
                .unwrap(),
            );
        });
        let bindings = inputs.map(|b| InputBinding::fixed(id, 0, b.band));
        fingerprint(&Plan::build_reprojected(&sources, &bindings, &target, 64 << 20).unwrap());
        measure("warped", 50, |_| {
            black_box(Plan::build_reprojected(&sources, &bindings, &target, 64 << 20).unwrap());
        });
    }
    let index=SourceIndex::Zarr(ZarrIndex::parse(br#"{"zarr_format":3,"node_type":"array","data_type":"uint16","shape":[3,131072,131072],"dimension_names":["band","y","x"],"fill_value":0,"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[3,4,4]}},"chunk_key_encoding":{"name":"v2"},"codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}"#).unwrap());
    lookup("shared Zarr", &index);
    let sources = BTreeMap::from([(id, index)]);
    measure("16 of 2^30 chunks", 500, |_| {
        let plan = Plan::build(
            &sources,
            &inputs,
            Rect::new(131056, 131056, 131072, 131072),
            4,
            1 << 20,
        )
        .unwrap();
        assert_eq!(plan.blocks.len(), 16);
        black_box(plan);
    });
}
