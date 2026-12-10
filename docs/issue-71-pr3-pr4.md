# Issue 71 · Sharded Zarr and STAC GeoParquet

Base revision `5c9a29f`.

## Architecture and files

| Area | Implementation |
| --- | --- |
| Array discovery | `rg-format/src/source.rs` and `zarr/{meta,shard,codec}.rs` describe regular arrays, multiscale levels, spatial transforms, plane selections and absolute chunk ranges. Object keys and chunk indices are computed on demand. |
| Decoding and evaluation | `rg-format/src/codec/zarr.rs` streams raw, gzip and Zstandard data. CRC32C holds the publication watermark until verification. Plane-major samples retain their native byte order and layout. `rg-exec` and `rg-kernel` bind contiguous or strided band views for evaluation, inspection and GPU packing. |
| Planning and HTTP | `rg-exec/src/zarr.rs`, `rg-plan`, `rg-transport`, `rg-session` and the JS host resolve visible shard indices, deduplicate physical chunks, and coalesce only within a source and object. Unknown end-index sizes use HEAD. Absent shards supply fill and increment `missing_shards`. TIFF keeps the root object and its existing row layout. |
| Offline metadata | `rg-format/src/pack.rs` and native `rg-index` read and write RGPK metadata and index entries. `rg-index pack --out array.rgpack --base-url https://example.test/array.zarr array.zarr` indexes a local store for its published URL. `rg-index geoparquet manifest --out manifest.json items.parquet` reads the Parquet footer for partition size and bounds. |
| Catalog | `js/stac/geoparquet.js` and its declarations provide an injected reader and optional lazy hyparquet adapter. Searches prune partitions, row groups, indexed pages and rows, reuse the catalog matcher, and pass embedded asset headers to the installer. Package exports and the Pages build include the backend. The WASM dependency tree excludes `rg-index`. |

## Verification

| Gate | Result |
| --- | ---: |
| `cargo test --workspace --locked` | 524 passed |
| Requested JS integration suites, including `geoparquet.test.mjs` | 331 passed |
| `node --test js/host/*.test.mjs` | 30 passed |
| `./scripts/build-pages.sh` and `python3 scripts/verify_simd.py dist/wasm/rg_wasm.wasm` | Passed |

All 885 tests ran without failures or skips. The JS gate used hyparquet 1.35.0 and TypeScript from external test tooling. The shipped package adds no required runtime dependency.

The simulation compares every R32UI pixel with both a numeric oracle and an equivalent TIFF in 12 combinations of axis order, index location and compression. Fixtures include absent chunks, a missing shard, corrupt checksums and multiscale pack replay. A separate WASM ABI smoke test rendered grayscale values 0, 85, 170 and 255 from a four-pixel shard. Live discovery fetched metadata, size, index and data. With an unverified local pack installed, the same render issued one four-byte data GET. Verified pack tests also exercise stale validators and deleted objects.

## WASM size

Both revisions used the repository release script and `wasm-opt -O3`. Gzip sizes use `gzip -9nc`.

| Artifact | Base | Submission | Delta |
| --- | ---: | ---: | ---: |
| Optimized WASM | 2,563,506 B | 2,767,192 B | +203,686 B |
| Gzip-9 | 981,108 B | 1,059,560 B | +78,452 B |
