# Rastergeist ("Massless")

A browser-first, sans-IO streaming raster processing engine in Rust/WASM that treats raster computation as a **static bipartite dataflow graph with exact liveness** — streaming pixels through push-incremental codecs and a 256-lane SIMD128 bytecode VM inside a bounded memory arena, with zero backend server required.

**Live Interactive Demo (GitHub Pages):** https://moradology.github.io/rastergeist/
The map opens on a 10 m ArcticDEM crop from Svalbard. Select **Net 0.2 Mbps**, or select **Step** and press `.`, to watch a tilted TIFF tile arrive in 16-row strips. Press `G` for the projected mesh and row frontier, or `M` to switch between native WebGL2 meshes and CPU screen patches. The scene menu also includes the live Sentinel-2 NDVI, ArcticDEM and REMA sources. Paste any CORS- and Range-enabled COG into **Custom COG URL** (comma-separate one URL per band) to probe its header, fly to its footprint and stream it; hover or tap the map for an exact `lon, lat · value` readout.

Cross-origin COG servers must expose `Content-Range` to JavaScript on every 206 response, including the full object size (`bytes start-end/total`). To enable conditional reads and one automatic resume after a disconnect, expose a strong `ETag` and allow `If-Match` in the CORS preflight. When only `Last-Modified` is available, the worker checks it on subsequent responses and stops on disconnect.

See the [CORS deployment checklist](docs/cors.md) for S3, GCS, Azure/Planetary Computer and STAC gateways, the bounded `429`/`503` retry policy of a route (`http`) and the redacted `requestError` diagnostics.

## Highlights

- **Push-incremental sub-block streaming:** Monotone row-watermark decoders (`Uncompressed`, streaming `DEFLATE` + TIFF Predictors 2 & 3, `Zstd`) start computing and emitting fragments *before* compressed tiles or HTTP responses finish downloading.
- **Primitive SSA DAG + CSE + 256-lane SIMD128 VM:** Compose expressions from primitives (`+`, `-`, `*`, `/`, `>`, `<`, `where`, `clamp`, `abs`, `sqrt`, `log10`, `coalesce`); CSE deduplicates band loads and repeated subexpressions automatically with an explicit 3-state validity algebra (never `NaN`-as-nodata).
- **Exact liveness & Belady's MIN arena:** Static bipartite graph (`source blocks ↔ output units`) with atomic consumer-side admission, engine-wide warm LRU cache, reusable block/fragment buffer pools, and streaming HTTP range coalescing ($O(1)$ gap discard).
- **Zero `wasm-bindgen`, zero frameworks:** Thin raw `extern "C"` WASM boundary (`+simd128,+bulk-memory`, `wasm-opt -O3`) driven by a Web Worker with a single 64 KiB ingest slab and dual-texture zero-copy WebGL2 `texSubImage2D` compositing.
- **Pure-Rust CRS reprojection & TMS/XYZ:** Built on `pure-proj` (scanline `Warp` + `Transformer::points_soa`), `pure-proj-core` (affine and tile math), and `cog-header` (zero-unsafe sans-IO COG parser with wave-closure driver & `max_rounds = 64`).

> **Building an app on Rastergeist?** Start with the [developer guide](docs/developer-guide.md): lifecycle, MapLibre, STAC mosaics, analysis, PixelGrid2D, virtual Zarr, API reference and troubleshooting.

## Quick Embed

`js/rastergeist.js` is a zero-dependency ES module (types in `rastergeist.d.ts`). Without a bundler, serve it next to its
whole runtime tree, keeping the relative layout (the `dist/` bundle from `./scripts/build-pages.sh` already does):

```text
rastergeist.js
host/            planner worker, decoder worker and their modules (incl. host/gl/)
geo/             shared Mercator math imported by host/
stac/            stac/admission.js is imported by host/gl/overview.js
wasm/            rg_wasm.wasm, plus rg_analysis.wasm for init(canvas, { analysis: true })
maplibre/        only for the MapLibre layer
```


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

### Bundlers

The default planner and decoder workers are spawned with literal
`new Worker(new URL("…", import.meta.url), { type: "module" })` expressions, and each WASM variant has its own literal
`new URL("../wasm/….wasm", import.meta.url)`. Bundlers that follow that syntax emit the workers and both WASM files
with no configuration:

- **Vite:** works in `vite build`. For `vite dev`, keep the package out of dependency pre-bundling, which rewrites
  `import.meta.url`: `optimizeDeps: { exclude: ["rastergeist"] }`.
- **Webpack 5:** works as is (`new Worker(new URL(…))` and `asset/resource` for `.wasm` are built in).
- **Next.js (Turbopack or Webpack):** works as is. Create the client or layer in a `"use client"` component, after
  mount (it needs `Worker` and a canvas).
- **esbuild** (and other bundlers that do not follow `new Worker(new URL(…))`): copy the runtime tree to a
  same-origin, versioned folder and pass its URLs. The package ships a zero-dependency helper:

  ```sh
  npx rastergeist-copy-assets --out public --base /
  # copies host/, geo/, stac/ and wasm/ to public/rastergeist/<version>/ and prints the URLs
  ```

  ```js
  const client = new RastergeistClient({
    workerUrl: "/rastergeist/0.1.0/host/worker.js",
    decodeWorkerUrl: "/rastergeist/0.1.0/host/decode_worker.js",
  });
  ```

  The same helper is importable as `copyRastergeistAssets({ out, base, prefix, version })` from
  `rastergeist/copy-assets` for build scripts. The worker resolves the WASM next to itself, so no other
  option is needed. Bump the folder with the package version so caches never mix releases.

`workerUrl` / `workerFactory` (and `decodeWorkerUrl` / `decodeWorkerFactory`) override the defaults in every setup;
a factory receives `workerUrl`, or the unbundled default URL next to the module.

## Polygon statistics

Run `./scripts/build-pages.sh` and serve `dist/` on a server that supports
HTTP ranges. Open `analysis.html` to select a polygon on the bundled raster.
For a custom deployment, serve every `wasm/*.wasm` profile beside the default
module. Select features once when initializing the client: `init()` loads the
smallest profile that provides them (`display`, `analysis` or `full`; see
[docs/wasm-size.md](docs/wasm-size.md)), verifies its capability masks, and
reports `client.profile` and `client.features`. `{ analysis: true }` is an alias
for `{ features: ["zonal-stats", "contours", "stencils"] }`; add
`"format-virtual-zarr"` or `"pixel-grid"` for Kerchunk/Icechunk sources or
PixelGrid2D rendering.

```js
const client = new RastergeistClient();
await client.init(canvas, { analysis: true });
const stats = await client.zonalStats({
  inputs: [{ url: redUrl }, { url: nirUrl }],
  formula: "(b1 - b0) / (b1 + b0)",
  geometry: drawnPolygon.geometry,
  quantiles: [0.1, 0.5, 0.9],
  signal: controller.signal,
});
console.log(stats.mean, stats.areaM2);
```

Check `client.supportsZonalStats` after initialization. The default display
module rejects analysis before interrupting the active render. An accepted
request supersedes the current query, keeps the display and its inspection
state, and shares the worker's block cache. A newer query supersedes it.
The default timeout is 20 seconds. Set `timeoutMs: 0` to disable it.

- Supply a Polygon or MultiPolygon with closed XY rings. Coordinates default
  to longitude and latitude in degrees. Set `geometryCrs` to `"EPSG:3857"`
  or `"source"` for projected inputs. Vertices are transformed once and
  connected by straight segments in the source grid.
- Inputs must share the same pixel-edge grid at the selected `ifd` (default
  0). Bands are zero-based. The default formula is `b0`. Additional inputs
  bind to `b1`, `b2`, and so on. Per-input scale and offset apply to raw values.
- `sum` and `count` weight valid samples by fractional pixel coverage.
  `mean` and population `std` default to area weighting. Set
  `weighting: "coverage"` for pixel fractions. `areaM2` measures valid covered
  area using WGS84 authalic areas on geographic grids and squared map units
  converted to square metres on projected grids. Web Mercator distorts ground area.
- `validPixels`, `maskedPixels` and `validPercent` use the touched pixel set.
  Quantiles are approximate DDSketch estimates over valid pixel samples in
  request order. Empty results have zero count and sum, with null extrema,
  mean, standard deviation and quantile estimates.

See [WASM size measurements](docs/wasm-size.md#optional-zonal-statistics-82)
for the download cost. To measure the strip fold and engine arena locally, run

```sh
cargo test --release -p rg-exec --features zonal-stats --test zonal_bench -- --ignored --nocapture
```

The benchmark times warm coverage and accumulation over a 4096 × 4096 grid.
It checks that the moments-only fold allocates nothing after warmup and
reports sketch allocations separately. The arena peak comes from a separate
engine run with uncompressed tiles and the same polygon.

## Contours, isobands and classes

The same client initialized with `{analysis: true}` can extract GeoJSON
overlays or MVT 2.1 bytes. Check `client.supportsContours` after initialization.
The Pages build includes both analysis features. Open `analysis.html` for
the MapLibre preview, interval controls and MVT download.

```js
const grid = {
  inputs: [{url: demUrl}],
  bounds, // [minX, minY, maxX, maxY] in EPSG:3857 metres
  width: 512, height: 512, signal: controller.signal,
};
const lines = await client.contours({...grid, levels: [100, 200, 300]});
map.getSource("analysis").setData(lines);

const tile = await client.isobands({
  ...grid, breaks: [0, 100, 200, 300], output: "mvt", layer: "elevation",
});
const classes = await client.polygonize({
  ...grid, formula: "where(b0 < 200, 0, 1)",
});
```

- All three methods accept the same calibrated inputs, expression, cancellation,
  revision and timeout options as `zonalStats`. Each query selects source
  overviews automatically. The default resampling is nearest. Lines and
  isobands also support `resample: "bilinear"`.
- Pixel centers define the lines and half-open bands. Supply 1–256 levels or
  2–256 breaks in strictly increasing order, all finite. Polygonization uses
  cell edges, four-connected integer classes and nearest sampling. Invalid
  samples leave gaps. Class values are evaluated as F32 before conversion to
  signed 64-bit integers. GeoJSON rejects unsafe JavaScript integers.
- The default result is a longitude/latitude FeatureCollection with one
  MultiLineString per nonempty level or one MultiPolygon per nonempty
  interval or class. Properties are `level`, `lower` and `upper`, or `class`.
- `output: "mvt"` returns a transferable Uint8Array. The default layer is
  `contours`, `isobands` or `classes`, with extent 4096 and buffer 64.
  Supply `tileBounds` to clip to a tile inside a larger sampling grid.
  For adjacent tiles, include a shared sampling halo on the same pixel grid.
- Maximum side length is 4096 pixels. The minimum is 2 for lines and bands
  and 1 for classes. The executor admits one 16-row band at a time, with
  at most four additional F32 rows and three validity rows. These buffers
  use 83 bytes per column. Each warped input uses at most 1,024 source
  samples per patch, switching to a reusable 3×3 window for larger
  footprints, including downsampling without overviews. The patch plan,
  decoded block cache and topology are separate. Each extraction caps
  intermediate edges at 500,000 and output vertices at 250,000. MVT output
  is limited to 16 MiB. Reduce the grid or threshold count on limit errors.

See [build sizes and verification](docs/wasm-size.md#optional-vector-analysis-197).
Row streaming uses [moradology/isoline at `d7580c2`](https://github.com/moradology/isoline/tree/d7580c2).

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
    hillshade: { enabled: true, azimuth: 315, altitude: 45, exaggeration: 1.5 },
    onTelemetry: (t) => console.log(t.state, t.bytesFetched, t.stateHygiene.leaks),
  });
  map.on("load", () => map.addLayer(layer, map.getStyle().layers.find((l) => l.type === "symbol")?.id));

  layer.setOpacity(0.8).setFilter("nearest").setRange(0, 1200).setColormap(["#0b3d2e", "#e8d9a8", "#ffffff"]);
  map.on("click", async (e) => console.log(await layer.inspect(e.lngLat))); // drawn R32UI texel + engine readout
</script>
```

How it fits together:

- **Worker relay.** Rust plans the view, requests ranges and assigns GPU pages. The worker sends ordered
  Manifest v4 commands, strips and LUT updates. MapLibre executes them on its WebGL2 context. Sequence
  numbers detect out-of-order commands and a new relay epoch starts with a fresh pool after context loss.
- **Bounded uploads, no spin.** Replay is limited per `render()` call (default 4 MiB / 4 ms, `uploadBudget`). The layer
  calls `map.triggerRepaint()` only while ops remain queued, when tiles arrive or when a setting changes. Acked bytes
  are the worker's backpressure (`relayWindow`, default 8 MiB), so decoding never outruns the GPU. An idle map schedules
  zero repaints.
- **State hygiene.** Every GL section runs inside `GLStateGuard`. It saves and restores program, VAO, array/element
  buffers, `PIXEL_UNPACK_BUFFER`, active texture, the 2D, 2D-array and sampler bindings of each touched unit (0–2), every
  `UNPACK_*` pixel-store value, BLEND/DEPTH/CULL/SCISSOR/STENCIL/RASTERIZER_DISCARD, blend func/equation, depth and
  color masks. For the GLSL self-test (run at add and again after every context restore) it also covers the
  framebuffers, transform feedback, viewport, `PIXEL_PACK_BUFFER` and every `PACK_*` value. Restores are
  re-verified (sampled by default), and `getTelemetry().stateHygiene` reports any leak.
- **Precision.** Tile origins are made camera-relative in doubles. The camera ground point is solved from the matrix
  itself, so this holds under pitch and bearing. MapLibre's Mercator matrix is composed with the EPSG:3857 → [0,1]
  Y-flip in float64, and the GPU only sees the df64 `(hi, lo)` offsets via the existing TwoSum vertex path. z18–z22
  scenes are sub-millimetre exact (see the tests), world copies (`k·WORLD`) wrap across the antimeridian as
  instances of one data draw per visible scene (`getTelemetry()` reports `drawCalls` and `instances`), and the Mercator cap
  is clipped per fragment.
- **Page pool.** Single views and mosaics share one page array, one page table and one LUT. Each
  scene has its own mesh and page-table windows. MapLibre mosaics claim a private RGBA8/D24S8 target
  front-to-back and composite the result once. Telemetry reports `claimTarget: "budget-exceeded"`
  when the target exceeds the GPU budget. [Page pool architecture](docs/page-pool.md)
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
- `crates/rg-plan`: Static bipartite planner, Jacobian $\sigma_{\min}$ cross-CRS auto-overview selection, and offline Belady MIN simulator.
- `crates/rg-transport`: Sans-IO byte-range coalescing, network cost model, and per-origin RTT/throughput estimation.
- `crates/rg-exec`: Sans-IO `Engine`, fixed byte-budgeted arena, warm LRU cache, buffer pools, and deterministic `poll(budget)`.
- `crates/rg-wasm`: Thin `cdylib` (`rg_submit_ir`, `rg_submit_native_3857`, `rg_submit_viewport_3857`, `rg_submit_xyz_tile`, header-only `rg_submit_probe` + `rg_source_bounds_3857`, `rg_inspect_3857`, raw C-ABI).
- `crates/rg-sim`: Deterministic simulation harness (`SimNet`) testing chunking, reordering, coalescing, warm cache, cancellation, and reprojection.
- `js/rastergeist.js`: Zero-dependency embeddable ES module (`RastergeistClient`, Web Mercator/camera/URL-hash helpers) with TypeScript declarations (`rastergeist.d.ts`).
- `js/host`: Raw-WASM Web Worker (`worker.js`), its frame-slice scheduler / pace gate / fetch deadlines (`scheduler.js`), host-owned GL relay (`relay.js`), quality governor (`quality.js`), display clock (`frame_clock.js`), Screen Patches compositor state (`patches.js`), host submission and replay state (`submission.js`), and the fluent expression builder & formula parser (`expr.js`).
- `js/maplibre`: MapLibre GL JS custom layer (`rastergeist-layer.js` + `.d.ts`), exported as `rastergeist/maplibre`.
- `js/demo`: Interactive `EPSG:3857` slippy map (`map.html`), MapLibre custom-layer demo (`maplibre.html`), STAC mosaic demo (`stac-mosaic.html`), single-viewport telemetry HUD (`index.html`), and local HTTP `206` dev server (`server.mjs`).

## Native mosaics

Use `scripts/bench-mosaic.sh --runs 3 --max-ratio 1` to check the Tahoe demo
against the [pre-PR #74 browser performance oracle](docs/responsiveness.md#browser-performance-oracle).
It runs the zoomed-out 64-scene stress test first, followed by the original
eight-scene demo. Use `--scenario wide64` to isolate cold load, pan and return at 64 scenes.

The STAC demo now defaults to **Auto · fill viewport**. Open
`/stac-mosaic?preset=wide` to try wide Tahoe, or `?preset=wide64` to keep the
64-scene cap. Run `node js/tests/bench_mosaic_coverage.mjs` after building
to [measure elapsed time and visible gaps](docs/responsiveness.md#viewport-coverage-trace).

Send the worker a `nativeMosaic3857` query with the same camera, expression and style fields as `nativeTiles3857`. Supply `scenes` in bottom-to-top painter order. For a single input, give the scene a `url` and optional zero-based `band` (default 0) and `revision`. For an expression with multiple inputs, give each scene an ordered `inputs` array. For example, `{ inputs: [{ url: redUrl }, { url: nirUrl }] }` binds red to `b0` and NIR to `b1`. Inputs within a scene must share a compatible affine grid at the chosen overview. Each scene can also supply a `bounds3857` envelope in `[west, south, east, north]` order. A conservative catalog envelope lets the scheduler reject an offscreen scene before any HTTP request. Without an envelope, the planner uses the TIFF metadata.

The Manifest v4 page pool retains pages across pans and scene reordering. The renderer visits the submitted scenes from top to bottom. A valid fragment claims the pixel in stencil. Nodata leaves it available to the next scene. Rust can omit a lower page when completed opaque upper pages cover its entire filter footprint at the funded levels. By default, viewport analytics retain their exact native pixel-center masks. The STAC demo opts into [sampled analytics after paint](docs/responsiveness.md#5-incremental-pans-and-resident-coverage-track-16) for its stats card and Auto P2–P98.

Run `cargo run --release -p rg-sim --example mosaic_bench` to compare sequential and mosaic execution on the same HTTP/1.1 link. The WebGL2 readback instructions are in [native_mosaic.mjs](js/tests/native_mosaic.mjs).

Mosaics with viewport analytics stay responsive at high scene counts. Planning is staged across bounded polls: scene layouts are fitted one step at a time and published as geometry only (`NativeView`), then exact occlusion masks are built a few tiles per poll, at a cost that grows with footprint edge length rather than overlap area. No single poll grows with the scene count. The worker bounds every synchronous stretch to one frame slice, upload backpressure always has a release path, and network waits have deadlines. The client deduplicates (`requestRender`) and coalesces (`scheduleRender`) render submissions. [docs/responsiveness.md](docs/responsiveness.md) describes these invariants and how a new integration inherits them. `node js/tests/bench_mosaic_first_paint.mjs` measures first paint against the audit scenarios.

## Local Development

```bash
# Run all unit & deterministic simulation tests
cargo test --workspace

# Build optimized WASM + static GitHub Pages bundle (dist/)
./scripts/build-pages.sh

# Run local HTTP 206 dev server (interactive map at /map, MapLibre layer at /maplibre, telemetry HUD at /)
node js/demo/server.mjs
```
