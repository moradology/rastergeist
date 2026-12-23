# Native mosaics

To build a mosaic from a STAC search with the public API, start with the
[developer guide](developer-guide.md#3-stac-search--build--render). This page covers the worker query underneath it,
how scenes are composited and how to benchmark them.

## Worker query

Send the worker a `nativeMosaic3857` query with the same camera, expression and style fields as `nativeTiles3857`. Supply `scenes` in bottom-to-top painter order. For a single input, give the scene a `url` and optional zero-based `band` (default 0) and `revision`. For an expression with multiple inputs, give each scene an ordered `inputs` array. For example, `{ inputs: [{ url: redUrl }, { url: nirUrl }] }` binds red to `b0` and NIR to `b1`. Inputs within a scene must share a compatible affine grid at the chosen overview. Each scene can also supply a `bounds3857` envelope in `[west, south, east, north]` order. A conservative catalog envelope lets the scheduler reject an offscreen scene before any HTTP request. Without an envelope, the planner uses the TIFF metadata.

## Compositing

The Manifest v4 page pool retains pages across pans and scene reordering. The renderer visits the submitted scenes from top to bottom. A valid fragment claims the pixel in stencil. Nodata leaves it available to the next scene. Rust can omit a lower page when completed opaque upper pages cover its entire filter footprint at the funded levels. By default, viewport analytics retain their exact native pixel-center masks. The STAC demo opts into [sampled analytics after paint](responsiveness.md#5-incremental-pans-and-resident-coverage-track-16) for its stats card and Auto P2–P98.

## Responsiveness

Mosaics with viewport analytics stay responsive at high scene counts. Planning is staged across bounded polls: scene layouts are fitted one step at a time and published as geometry only (`NativeView`), then exact occlusion masks are built a few tiles per poll, at a cost that grows with footprint edge length rather than overlap area. No single poll grows with the scene count. The worker bounds every synchronous stretch to one frame slice, upload backpressure always has a release path, and network waits have deadlines. The client deduplicates (`requestRender`) and coalesces (`scheduleRender`) render submissions. [docs/responsiveness.md](responsiveness.md) describes these invariants and how a new integration inherits them. `node js/tests/bench_mosaic_first_paint.mjs` measures first paint against the audit scenarios.

## Benchmarks

Use `scripts/bench-mosaic.sh --runs 3 --max-ratio 1` to check the Tahoe demo
against the [pre-PR #74 browser performance oracle](responsiveness.md#browser-performance-oracle).
It runs the zoomed-out 64-scene stress test first, followed by the original
eight-scene demo. Use `--scenario wide64` to isolate cold load, pan and return at 64 scenes.

The STAC demo defaults to **Auto · fill viewport**. Open
`/stac-mosaic?preset=wide` to try wide Tahoe, or `?preset=wide64` to keep the
64-scene cap. Run `node js/tests/bench_mosaic_coverage.mjs` after building
to [measure elapsed time and visible gaps](responsiveness.md#viewport-coverage-trace).

Run `cargo run --release -p rg-sim --example mosaic_bench` to compare sequential and mosaic execution on the same HTTP/1.1 link. The WebGL2 readback instructions are in [native_mosaic.mjs](../js/tests/native_mosaic.mjs).
