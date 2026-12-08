# Rastergeist ("Massless")

A browser-first, sans-IO streaming raster processing engine in Rust/WASM that treats raster computation as a **static bipartite dataflow graph with exact liveness** — streaming pixels through push-incremental codecs and a 256-lane SIMD128 bytecode VM inside a bounded memory arena, with zero backend server required.

**Live Interactive Demo (GitHub Pages):** https://moradology.github.io/rastergeist/
The map opens on a 10 m ArcticDEM crop from Svalbard. Select **Net 0.2 Mbps**, or select **Step** and press `.`, to watch a tilted TIFF tile arrive in 16-row strips. Press `G` for the projected mesh and row frontier, or `M` to switch between native WebGL2 meshes and CPU screen patches. The scene menu also includes the live Sentinel-2 NDVI, ArcticDEM and REMA sources.

## Highlights

- **Push-incremental sub-block streaming:** Monotone row-watermark decoders (`Uncompressed`, streaming `DEFLATE` + TIFF Predictors 2 & 3, `Zstd`) start computing and emitting fragments *before* compressed tiles or HTTP responses finish downloading.
- **Primitive SSA DAG + CSE + 256-lane SIMD128 VM:** Compose expressions from primitives (`+`, `-`, `*`, `/`, `>`, `<`, `where`, `clamp`, `abs`, `sqrt`, `log10`, `coalesce`); CSE deduplicates band loads and repeated subexpressions automatically with an explicit 3-state validity algebra (never `NaN`-as-nodata).
- **Exact liveness & Belady's MIN arena:** Static bipartite graph (`source blocks ↔ output units`) with atomic consumer-side admission, engine-wide warm LRU cache, reusable block/fragment buffer pools, and streaming HTTP range coalescing ($O(1)$ gap discard).
- **Zero `wasm-bindgen`, zero frameworks:** Thin raw `extern "C"` WASM boundary (`+simd128,+bulk-memory`, `wasm-opt -O3`) driven by a Web Worker with a single 64 KiB ingest slab and dual-texture zero-copy WebGL2 `texSubImage2D` compositing.
- **Pure-Rust CRS reprojection & TMS/XYZ:** Built on `cogzilla-raster`, `cogzilla-proj` (`fill_adaptive_grid`), `cogzilla-tiff` (sans-IO sparse COG parser), and `cogzilla-codec`.

## Workspace Layout

- `crates/rg-core`: Core IDs, `Rect`, `WorkBudget`, 256-lane aligned `F32Reg` / `Mask` / 3-state `Summary`.
- `crates/rg-format`: Sans-IO sparse COG metadata + push-incremental `StreamBlockDecoder` with monotone row watermarks.
- `crates/rg-expr`: Arena-indexed SSA DAG, CSE, constant folding, liveness regalloc, and compact binary IR decoder.
- `crates/rg-kernel`: 256-lane SIMD128 bytecode VM, specialized LE loaders, validity algebra, colormaps, and `SourceWindow` resampler.
- `crates/rg-plan`: Static bipartite planner, Jacobian $\sigma_{\min}$ cross-CRS auto-overview selection, range coalescing, and offline Belady MIN simulator.
- `crates/rg-exec`: Sans-IO `Engine`, fixed byte-budgeted arena, warm LRU cache, buffer pools, and deterministic `poll(budget)`.
- `crates/rg-wasm`: Thin `cdylib` (`rg_submit_ir`, `rg_submit_native_3857`, `rg_submit_viewport_3857`, `rg_submit_xyz_tile`, raw C-ABI).
- `crates/rg-sim`: Deterministic simulation harness (`SimNet`) testing chunking, reordering, coalescing, warm cache, cancellation, and reprojection.
- `js/host`: Raw-WASM Web Worker (`worker.js`) + fluent expression builder & formula parser (`expr.js`).
- `js/demo`: Interactive `EPSG:3857` slippy map (`map.html`), single-viewport telemetry HUD (`index.html`), and local HTTP `206` dev server (`server.mjs`).

## Native mosaics

Send the worker a `nativeMosaic3857` query with the same camera, expression and style fields as `nativeTiles3857`. Supply `scenes` in bottom-to-top painter order. Each record takes a `url`, a zero-based `band` (default 0), an optional source `revision`, and an optional `bounds3857` envelope in `[west, south, east, north]` order. The expression reads each scene through slot zero. A conservative catalog envelope lets the scheduler reject an offscreen scene before any HTTP request. Without an envelope, the planner uses the TIFF metadata.

Run `cargo run --release -p rg-sim --example mosaic_bench` to compare sequential and mosaic execution on the same HTTP/1.1 link. The WebGL2 readback instructions are in [native_mosaic.mjs](js/tests/native_mosaic.mjs).

## Local Development

```bash
# Run all unit & deterministic simulation tests
cargo test --workspace

# Build optimized WASM + static GitHub Pages bundle (dist/)
./scripts/build-pages.sh

# Run local HTTP 206 dev server (interactive map at /map, telemetry HUD at /)
node js/demo/server.mjs
```
