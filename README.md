# Rastergeist ("Massless")

A browser-first, sans-IO streaming raster processing engine in Rust/WASM that treats raster computation as a **static bipartite dataflow graph with exact liveness** — streaming pixels through push-incremental codecs and a 256-lane SIMD128 bytecode VM inside a bounded memory arena, with zero backend server required.

**Live Interactive Demo (GitHub Pages):** https://moradology.github.io/rastergeist/
The map opens on a 10 m ArcticDEM crop from Svalbard. Select **Net 0.2 Mbps**, or select **Step** and press `.`, to watch a tilted TIFF tile arrive in 16-row strips. Press `G` for the projected mesh and row frontier, or `M` to switch between native WebGL2 meshes and CPU screen patches. The scene menu also includes the live Sentinel-2 NDVI, ArcticDEM and REMA sources. Paste any CORS- and Range-enabled COG into **Custom COG URL** (comma-separate one URL per band) to probe its header, fly to its footprint and stream it; hover or tap the map for an exact `lon, lat · value` readout.

## Highlights

- **Push-incremental sub-block streaming:** Monotone row-watermark decoders (`Uncompressed`, streaming `DEFLATE` + TIFF Predictors 2 & 3, `Zstd`) start computing and emitting fragments *before* compressed tiles or HTTP responses finish downloading.
- **Early-stop inflate:** each block is decoded only to the last row any output reads, then its HTTP range is cancelled. A 64-row window in a 1024-row tile inflates 6% of the rows and downloads 7% of the bytes ([benchmark](#early-stop-streaming-inflate)).
- **Primitive SSA DAG + CSE + 256-lane SIMD128 VM:** Compose expressions from primitives (`+`, `-`, `*`, `/`, `>`, `<`, `where`, `clamp`, `abs`, `sqrt`, `log10`, `coalesce`); CSE deduplicates band loads and repeated subexpressions automatically with an explicit 3-state validity algebra (never `NaN`-as-nodata).
- **Exact liveness & Belady's MIN arena:** Static bipartite graph (`source blocks ↔ output units`) with atomic consumer-side admission, engine-wide warm LRU cache, reusable block/fragment buffer pools, and streaming HTTP range coalescing ($O(1)$ gap discard).
- **Zero `wasm-bindgen`, zero frameworks:** Thin raw `extern "C"` WASM boundary (`+simd128,+bulk-memory`, `wasm-opt -O3`) driven by a Web Worker with a single 64 KiB ingest slab and dual-texture zero-copy WebGL2 `texSubImage2D` compositing.
- **Pure-Rust CRS reprojection & TMS/XYZ:** Built on `cogzilla-raster`, `cogzilla-proj` (`fill_adaptive_grid`), `cogzilla-tiff` (sans-IO sparse COG parser), and `cogzilla-codec`.

## Quick Embed

`js/rastergeist.js` is a zero-dependency ES module (types in `rastergeist.d.ts`). Serve it next to `host/` and `wasm/rg_wasm.wasm` (e.g. the `dist/` bundle):

```html
<canvas id="map" style="width:800px;height:600px"></canvas>
<script type="module">
  import { RastergeistClient, lonLatTo3857, viewportBounds } from "./rastergeist.js";

  const canvas = document.getElementById("map");
  const client = new RastergeistClient();
  client.on("progress", (m) => console.log(`${m.fragsEmitted} strips, ${m.bytesIn} B`));
  client.on("done", (m) => console.log(`${m.stats.httpBlockFetches} GETs in ${m.elapsedMs.toFixed(0)} ms`));
  client.on("error", (m) => console.error(m.message));
  await client.init(canvas);

  const [cx, cy] = lonLatTo3857(13.22, 78.62);
  client.render({
    sources: ["https://example.com/dem.tif"],
    formula: "clamp(elev, 0, 1200)", env: { elev: 0 },
    bounds: viewportBounds(cx, cy, 95, 800, 600), width: 800, height: 600,
    ramp: "viridis", vmin: 0, vmax: 1200,
  });

  // Live restyle: in native mode this is a zero-GET GPU update.
  client.setStyle({ ramp: "magma", vmin: 100, vmax: 900 });
</script>
```

Pan/zoom with `panCamera` / `zoomCameraAt`, push the instant camera via `setCamera(...)`, and debounce refetches with `scheduleRender(() => opts)`.

## MapLibre GL JS Custom Layer

`rastergeist/maplibre` (`js/maplibre/rastergeist-layer.js`, types in `rastergeist-layer.d.ts`) is a MapLibre GL JS
`CustomLayerInterface` that draws the native curved tile meshes **inside MapLibre's own WebGL2 context**: no overlay
canvas, no readback, and true z-order with the vector basemap (`map.addLayer(layer, firstLabelLayerId)` keeps roads
and labels on top). It works with MapLibre v4 (`render(gl, matrix)`) and v5 (`render(gl, { defaultProjectionData })`).

```html
<script src="https://unpkg.com/maplibre-gl@5/dist/maplibre-gl.js"></script>
<script type="module">
  import { RastergeistLayer } from "./maplibre/rastergeist-layer.js";

  const map = new maplibregl.Map({ container: "map", style: "https://tiles.openfreemap.org/styles/positron" });
  const layer = new RastergeistLayer({
    id: "dem", url: "https://example.com/dem.tif", colormap: "magma", range: "auto",
    hillshade: { azimuth: 315, altitude: 45, exaggeration: 1.5 },
    onTelemetry: (t) => console.log(t.state, t.bytesFetched, t.stateHygiene.leaks),
  });
  map.on("load", () => map.addLayer(layer, map.getStyle().layers.find((l) => l.type === "symbol")?.id));

  layer.setOpacity(0.8).setFilter("nearest").setRange(0, 1200).setColormap(["#0b3d2e", "#e8d9a8", "#ffffff"]);
  map.on("click", async (e) => console.log(await layer.inspect(e.lngLat))); // drawn R32UI texel + engine readout
</script>
```

How it fits together:

- **Worker relay.** `host/worker.js` keeps planning, Range-fetching and decoding exactly as in standalone mode, but in
  relay mode its `NativeRenderer` runs over an inert GL (`host/relay.js`). That mirror owns the budget decisions,
  residency and `have()` lists, and forwards every cache mutation (manifest, strip, LUT, trim) as an ordered op. The
  main thread replays the ops through the same `NativeRenderer` code on MapLibre's `gl` (R32UI/RGBA8 strips, one-texel
  gutters, LUT). A per-manifest fingerprint detects drift; epochs plus `relayResync` rebuild the cache after an error or
  context loss.
- **Bounded uploads, no spin.** Replay is limited per `render()` call (default 4 MiB / 4 ms, `uploadBudget`). The layer
  calls `map.triggerRepaint()` only while ops remain queued, when tiles arrive or when a setting changes. Acked bytes
  are the worker's backpressure (`relayWindow`, default 8 MiB), so decoding never outruns the GPU. An idle map schedules
  zero repaints.
- **State hygiene.** Every GL section runs inside `GLStateGuard`. It saves and restores program, VAO, array/element
  buffers, `PIXEL_UNPACK_BUFFER`, active texture, the 2D texture and sampler bindings of each touched unit, every
  `UNPACK_*` pixel-store value, BLEND/DEPTH/CULL/SCISSOR/STENCIL/RASTERIZER_DISCARD, blend func/equation, depth and
  color masks. For the GLSL self-test (run at add and again after every context restore) it also covers the
  framebuffers, transform feedback, viewport, `PIXEL_PACK_BUFFER` and every `PACK_*` value. Restores are
  re-verified (sampled by default), and `getTelemetry().stateHygiene` reports any leak.
- **Precision.** Tile origins are made camera-relative in doubles. The camera ground point is solved from the matrix
  itself, so this holds under pitch and bearing. MapLibre's Mercator matrix is composed with the EPSG:3857 → [0,1]
  Y-flip in float64, and the GPU only sees the df64 `(hi, lo)` offsets via the existing TwoSum vertex path. z18–z22
  scenes are sub-millimetre exact (see the tests), world copies (`k·WORLD`) wrap across the antimeridian, and the
  Mercator cap is clipped per fragment.
- **Planner bounds** come from unprojecting the screen corners and edges onto the ground (horizon-clamped for steep
  pitch). The center ground resolution picks the overview level, and steep pitch is capped to 2.5× the drawing buffer.
- **Context loss.** On MapLibre v4 the layer rebuilds programs and LUT in place and resyncs the worker. On v5, which
  removes custom layers on loss, it re-adds itself at the same position once the restored style is loaded.
- **Range defaults.** Scalar sources default to `range: "auto"` (viewport P2–P98). `rgb: true` without a range
  defaults to `[0, 255]`. `setSource` keeps an explicit scalar stretch, resets to `[0, 255]` when switching into RGB,
  and returns to auto when leaving RGB.

The package entry `rastergeist/maplibre` exports only the public API (`RastergeistLayer`, `createRastergeistLayer`,
`COLORMAPS`, `DEFAULT_HILLSHADE`, `DEFAULT_UPLOAD_BUDGET`). The GL state guard, projection math and shared renderer
live in `rastergeist/maplibre/internals` for tests and advanced integrations. They carry no stability guarantee.

Demo: `node js/demo/server.mjs` then open <http://127.0.0.1:8787/maplibre>. It opens on NLCD land cover in the
Columbia Gorge at 85% opacity, with the basemap's roads and labels drawn over the raster. Svalbard ArcticDEM with
hillshade is the next preset. Query options: `?maplibre=4` loads MapLibre 4.7.1, `?basemap=offline` uses the bundled
GeoJSON roads and places (also the automatic fallback when the remote style fails), and `?debug=1` exposes
`globalThis.rg`.
Tests: `node --test js/tests/maplibre_layer.test.mjs`. It covers a strict WebGL2 state-machine mock, end-to-end runs
of the real relay worker and WASM engine (including `relayResync` after a context restore), and a headless-Chrome
SwiftShader pixel oracle, which is skipped when Chrome is absent.

## Workspace Layout

- `crates/rg-core`: Core IDs, `Rect`, `WorkBudget`, 256-lane aligned `F32Reg` / `Mask` / 3-state `Summary`.
- `crates/rg-format`: Sans-IO sparse COG metadata + push-incremental `StreamBlockDecoder` with monotone row watermarks.
- `crates/rg-expr`: Arena-indexed SSA DAG, CSE, constant folding, liveness regalloc, and compact binary IR decoder.
- `crates/rg-kernel`: 256-lane SIMD128 bytecode VM, specialized LE loaders, validity algebra, colormaps, and `SourceWindow` resampler.
- `crates/rg-plan`: Static bipartite planner, Jacobian $\sigma_{\min}$ cross-CRS auto-overview selection, range coalescing, and offline Belady MIN simulator.
- `crates/rg-exec`: Sans-IO `Engine`, fixed byte-budgeted arena, warm LRU cache, buffer pools, and deterministic `poll(budget)`.
- `crates/rg-wasm`: Thin `cdylib` (`rg_submit_ir`, `rg_submit_native_3857`, `rg_submit_viewport_3857`, `rg_submit_xyz_tile`, header-only `rg_submit_probe` + `rg_source_bounds_3857`, `rg_inspect_3857`, raw C-ABI).
- `crates/rg-sim`: Deterministic simulation harness (`SimNet`) testing chunking, reordering, coalescing, warm cache, cancellation, and reprojection.
- `js/rastergeist.js`: Zero-dependency embeddable ES module (`RastergeistClient`, Web Mercator/camera/URL-hash helpers) with TypeScript declarations (`rastergeist.d.ts`).
- `js/host`: Raw-WASM Web Worker (`worker.js`), its frame-slice scheduler / pace gate / fetch deadlines (`scheduler.js`), host-owned GL relay (`relay.js`), and the fluent expression builder & formula parser (`expr.js`).
- `js/maplibre`: MapLibre GL JS custom layer (`rastergeist-layer.js` + `.d.ts`), exported as `rastergeist/maplibre`.
- `js/demo`: Interactive `EPSG:3857` slippy map (`map.html`), MapLibre custom-layer demo (`maplibre.html`), STAC mosaic demo (`stac-mosaic.html`), single-viewport telemetry HUD (`index.html`), and local HTTP `206` dev server (`server.mjs`).

## Native mosaics

Send the worker a `nativeMosaic3857` query with the same camera, expression and style fields as `nativeTiles3857`. Supply `scenes` in bottom-to-top painter order. For a single input, give the scene a `url` and optional zero-based `band` (default 0) and `revision`. For an expression with multiple inputs, give each scene an ordered `inputs` array. For example, `{ inputs: [{ url: redUrl }, { url: nirUrl }] }` binds red to `b0` and NIR to `b1`. Inputs within a scene must share a compatible affine grid at the chosen overview. Each scene can also supply a `bounds3857` envelope in `[west, south, east, north]` order. A conservative catalog envelope lets the scheduler reject an offscreen scene before any HTTP request. Without an envelope, the planner uses the TIFF metadata.

Texture residency follows ordered source IDs, bands and expression bytes across pans and scene reordering. The worker uses the v2 mosaic manifest with an eight-word header and 84-byte tile records. The first two words are the magic `0x52474d32` and version `2`. Each record stores the level at byte 72 (fine `0`, underlay `1`) and painter index at byte 80. Single-scene callers and the original mosaic WASM export retain their original layouts.

Run `cargo run --release -p rg-sim --example mosaic_bench` to compare sequential and mosaic execution on the same HTTP/1.1 link. The WebGL2 readback instructions are in [native_mosaic.mjs](js/tests/native_mosaic.mjs).

Mosaics with viewport analytics stay responsive at high scene counts. Planning is staged across bounded polls: scene layouts are fitted one step at a time and published as geometry only (`NativeView`), then exact occlusion masks are built a few tiles per poll, at a cost that grows with footprint edge length rather than overlap area. No single poll grows with the scene count. The worker bounds every synchronous stretch to one frame slice, upload backpressure always has a release path, and network waits have deadlines. The client deduplicates (`requestRender`) and coalesces (`scheduleRender`) render submissions. [docs/responsiveness.md](docs/responsiveness.md) describes these invariants and how a new integration inherits them. `node js/tests/bench_mosaic_first_paint.mjs` measures first paint against the audit scenarios.

## Early-stop streaming inflate

A screen patch near the top of a 1024×1024 tile needs only that tile's first rows. Whole-tile decoders inflate all 1,024 rows before the first pixel. Rastergeist stops at the last row the query reads:

- **Row horizon.** The planner records `needed_rows = max(dep.row_end)` for every block over all units that read it. That includes resampling halos, which are already part of each unit's source rectangle. Native GPU tiles, their gutters and `HistogramOnly` analytics always use the full block height, because a tile becomes resident on the GPU only after its block is physically complete and validated.
- **Decoder.** `StreamBlockDecoder::with_stop_row(Some(n))` stops DEFLATE, LZW, Zstd and uncompressed decoding once `watermark() >= n`. It does not reverse the predictor past row `n`, and it ignores further input, including the stream trailer. `Some(n >= height)` behaves exactly like `None`. `extend_stop_row` only raises the horizon, so a query that adopts an in-flight block decodes up to `max(existing, new)`.
- **Network.** When a block reaches its horizon it is marked done in every range that carries it. A range is cancelled (`Action::Cancel`) only when every block in it is done. A coalesced range keeps streaming while any of its blocks still needs rows, and skips the stopped block's bytes.
- **Cache safety.** A stopped block is cached with its decoded row count, and rows past that count are never readable. A later view that needs deeper rows fetches and decodes the block again from its first byte. A shallower view is served from the cache. `completed_native_tiles` never reports a tile whose block is short of its rows.
- **Telemetry.** `QueryStats::early_stop` reports `early_stop_blocks`, `rows_saved`, `rows_decoded`, `fetches_cancelled`, `bytes_cancelled` and `partial_refetches`. The worker's `done` stats expose them through `rg_last_early_stop`. `QueryStats::timeline` gives `first_emit_ms`, `coarse_coverage_ms` and `complete_ms` on the host clock (`Engine::set_clock_ms`). Set `Config::early_stop = false` to decode whole tiles.

Run `cargo run --release -p rg-sim --example ttfc_bench` to reproduce the measurements below. The test data is synthetic Sentinel-2-like uint16 reflectance (terrain, field parcels, texture and ±6 DN noise), written by cogzilla-tiff as a tiled GeoTIFF with DEFLATE and horizontal differencing (Predictor=2), giving a 2.1:1 compression ratio. Each scenario runs the same engine with early stop on and off. In the "warm memory" runs every byte is local and arrives in the worker's 64 KiB ingest slabs. The HTTP/1.1 runs model a 60 ms time to first byte, 40 Mbit/s shared by the active responses, and 6 connections. Bytes keep arriving while the engine works, and engine CPU time is measured and added to the same clock. TIFF metadata is preloaded. Times are medians, and every pixel is checked against cogzilla's whole-tile decode. The figures below were measured on an Apple M5 and will vary by machine. The whole-tile decoder row is a model: it downloads the whole tile, then runs cogzilla's whole-block decode.

**64×64 window, rows 0–64, in a 1024×1024 DEFLATE+P2 tile (967 KiB compressed)**

| Link | Decoder | First strip | Complete | Engine CPU | Rows inflated | Bytes downloaded |
|---|---|---:|---:|---:|---:|---:|
| Warm memory | Early stop | **0.30 ms** | **0.30 ms** | **0.30 ms** | **64** | local |
| Warm memory | Full-tile streaming | 0.31 ms | 4.61 ms | 4.61 ms | 1024 | local |
| Warm memory | Whole-tile decoder (model) | 3.02 ms | 3.02 ms | 3.01 ms | 1024 | local |
| HTTP/1.1, 40 Mbit/s, 60 ms | Early stop | **73.4 ms** | **73.4 ms** | **0.29 ms** | **64** | **65 KiB** |
| HTTP/1.1, 40 Mbit/s, 60 ms | Full-tile streaming | 73.4 ms | 258.2 ms | 4.62 ms | 1024 | 967 KiB |
| HTTP/1.1, 40 Mbit/s, 60 ms | Whole-tile decoder (model) | 261.2 ms | 261.2 ms | 3.01 ms | 1024 | 967 KiB |

With early stop, the window inflates 6.25% of the rows (16× fewer) and uses 15.5× less CPU. Over HTTP/1.1 it finishes 3.5× sooner, downloads 93% fewer bytes, and shows its first strip 3.6× sooner than the whole-tile decoder.

**Same tile, 64×64 windows at different depths (HTTP/1.1)**

| Window rows | Rows inflated (early stop / full) | Rows saved | Complete (early stop / full) | Bytes downloaded (early stop / full) |
|---|---:|---:|---:|---:|
| 0–64 (top) | 64 / 1024 | 93.8% | 73.4 / 258.2 ms | 65 / 967 KiB |
| 512–576 (middle) | 576 / 1024 | 43.8% | 178.1 / 258.2 ms | 577 / 967 KiB |
| 960–1024 (bottom) | 1024 / 1024 | 0% | 258.2 / 258.2 ms | 967 / 967 KiB |

At the bottom of the tile nothing is saved, and the time and bytes match the full decode.

**Coarse-to-fine polar viewport (EPSG:3413 to EPSG:3857, bilinear, HTTP/1.1)**

The source is 4096×4096 pixels at 10 m with 1024×1024 tiles and overviews. The coarse pass draws a 192×128 view from an overview. The fine pass then draws a 768×512 view at full resolution, centred where four tiles meet near 79°N.

| Decoder | First strip | Coarse view complete | Fine view complete | Rows inflated | Bytes downloaded |
|---|---:|---:|---:|---:|---:|
| Early stop | 205.2 ms | **231.2 ms** | **958.6 ms** | **3315** | **4048 KiB** |
| Full-tile streaming | 205.2 ms | 329.2 ms | 1190.3 ms | 5120 | 5180 KiB |

Early stop completes the coarse view 1.42× sooner and the fine view 1.24× sooner. It inflates 35% fewer rows and downloads 22% fewer bytes. Both passes give pixels identical to the full decode.

**Panning down after an early stop (one engine, warm cache)**

| Step | Window | Rows inflated | Re-fetches of partial blocks | Corrupt or missing rows |
|---|---|---:|---:|---:|
| 1 | rows 0–64 | 64 | 0 | 0 |
| 2 | rows 0–256 | 256 | 1 | 0 |
| 3 | full tile | 1024 | 1 | 0 |
| 4 | rows 0–64 again | 0 (warm cache) | 0 | 0 |

Every row matches the whole-tile decode exactly.

## Local Development

```bash
# Run all unit & deterministic simulation tests
cargo test --workspace

# Build optimized WASM + static GitHub Pages bundle (dist/)
./scripts/build-pages.sh

# Run local HTTP 206 dev server (interactive map at /map, MapLibre layer at /maplibre, telemetry HUD at /)
node js/demo/server.mjs
```
