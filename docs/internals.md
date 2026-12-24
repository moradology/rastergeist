# Internals

How the engine is put together, for people working on Rastergeist itself. The original design is in
[architecture.md](architecture.md), GPU storage in [page-pool.md](page-pool.md) and scheduling in
[responsiveness.md](responsiveness.md).

## Design

- **Push-incremental sub-block streaming:** Monotone row-watermark decoders (`Uncompressed`, streaming `DEFLATE` + TIFF Predictors 2 & 3, `Zstd`) start computing and emitting fragments *before* compressed tiles or HTTP responses finish downloading.
- **Primitive SSA DAG + CSE + 256-lane SIMD128 VM:** Compose expressions from primitives (`+`, `-`, `*`, `/`, `>`, `<`, `where`, `clamp`, `abs`, `sqrt`, `log10`, `coalesce`); CSE deduplicates band loads and repeated subexpressions automatically with an explicit 3-state validity algebra (never `NaN`-as-nodata).
- **Exact liveness & Belady's MIN arena:** Static bipartite graph (`source blocks ↔ output units`) with atomic consumer-side admission, engine-wide warm LRU cache, reusable block/fragment buffer pools, and streaming HTTP range coalescing ($O(1)$ gap discard).
- **Zero `wasm-bindgen`, zero frameworks:** Thin raw `extern "C"` WASM boundary (`+simd128,+bulk-memory`, `wasm-opt -O3`) driven by a Web Worker with a single 64 KiB ingest slab and dual-texture zero-copy WebGL2 `texSubImage2D` compositing.
- **Pure-Rust CRS reprojection & TMS/XYZ:** Built on `pure-proj` (scanline `Warp` + `Transformer::points_soa`), `pure-proj-core` (affine and tile math), and `cog-header` (zero-unsafe sans-IO COG parser with wave-closure driver & `max_rounds = 64`).

## Workspace layout

- `crates/rg-core`: Core IDs, `Rect`, `WorkBudget`, 256-lane aligned `F32Reg` / `Mask` / 3-state `Summary`.
- `crates/rg-format`: Sans-IO sparse COG metadata + push-incremental `StreamBlockDecoder` with monotone row watermarks.
- `crates/rg-decode`: Sans-IO remote block decoding for the decoder workers. Rows leave in transfer slabs.
- `crates/rg-index`: Native generation of derived TIFF metadata.
- `crates/rg-georef`: Pixel-edge grids, overview selection, view footprints and `EPSG:3857` source bounds.
- `crates/rg-expr`: Arena-indexed SSA DAG, CSE, constant folding, liveness regalloc, and compact binary IR decoder.
- `crates/rg-kernel`: 256-lane SIMD128 bytecode VM, specialized LE loaders, validity algebra, colormaps, and `SourceWindow` resampler.
- `crates/rg-plan`: Static bipartite planner, Jacobian $\sigma_{\min}$ cross-CRS auto-overview selection, and offline Belady MIN simulator.
- `crates/rg-mosaic`: Mosaic planning above `rg-plan`: scene fit, masks, coverage and occlusion.
- `crates/rg-mesh`: Projection meshes and native image selection in Web Mercator.
- `crates/rg-transport`: Sans-IO byte-range coalescing, network cost model, and per-origin RTT/throughput estimation.
- `crates/rg-exec`: Sans-IO `Engine`, fixed byte-budgeted arena, warm LRU cache, buffer pools, and deterministic `poll(budget)`.
- `crates/rg-session`: Typed command/poll session over `rg-exec`, shared by the WASM shim, native drivers and tests.
- `crates/rg-wasm`: Thin `cdylib` over `rg-session` with a raw C ABI (`rg_command`, `rg_poll`, `rg_ingest_bytes` and the `rg_dec_*` decoder calls).
- `crates/rg-sim`: Deterministic simulation harness (`SimNet`) testing chunking, reordering, coalescing, warm cache, cancellation, and reprojection.
- `crates/rg-testkit`: Test-only GeoTIFF fixtures and an independent block decode oracle.
- `js/rastergeist.js`: Zero-dependency embeddable ES module (`RastergeistClient`, Web Mercator/camera/URL-hash helpers) with TypeScript declarations (`rastergeist.d.ts`).
- `js/host`: Raw-WASM Web Worker (`worker.js`), its frame-slice scheduler / pace gate / fetch deadlines (`scheduler.js`), host-owned GL relay (`relay.js`), quality governor (`quality.js`), display clock (`frame_clock.js`), Screen Patches compositor state (`patches.js`), host submission and replay state (`submission.js`), and the fluent expression builder & formula parser (`expr.js`).
- `js/maplibre`: MapLibre GL JS custom layer (`rastergeist-layer.js` + `.d.ts`), exported as `rastergeist/maplibre`.
- `js/demo`: Interactive `EPSG:3857` slippy map (`map.html`), MapLibre custom-layer demo (`maplibre.html`), STAC mosaic demo (`stac-mosaic.html`), single-viewport telemetry HUD (`index.html`), and local HTTP `206` dev server (`server.mjs`).
