# Rastergeist ("Massless")

A browser-first, sans-IO streaming raster processing engine in Rust/WASM that treats raster computation as a **static bipartite dataflow graph with exact liveness** — streaming pixels through push-incremental codecs and a 256-lane SIMD128 bytecode VM inside a bounded memory arena, with zero backend server required.

**Live Interactive Demo (GitHub Pages):** https://moradology.github.io/rastergeist/
The map opens on a 10 m ArcticDEM crop from Svalbard. Select **Net 0.2 Mbps**, or select **Step** and press `.`, to watch a tilted TIFF tile arrive in 16-row strips. Press `G` for the projected mesh and row frontier, or `M` to switch between native WebGL2 meshes and CPU screen patches. The scene menu also includes the live Sentinel-2 NDVI, ArcticDEM and REMA sources. Paste any CORS- and Range-enabled COG into **Custom COG URL** (comma-separate one URL per band) to probe its header, fly to its footprint and stream it; hover or tap the map for an exact `lon, lat · value` readout.

## Highlights

- **Push-incremental sub-block streaming:** Monotone row-watermark decoders (`Uncompressed`, streaming `DEFLATE` + TIFF Predictors 2 & 3, `Zstd`) start computing and emitting fragments *before* compressed tiles or HTTP responses finish downloading.
- **Early-stop inflate:** each block is decoded only to the last row any output reads, then its HTTP range is cancelled. A 64-row window in a 1024-row tile inflates 6.25% of the rows (14.8× faster warm completion) and stops engine ingestion after 7% of the compressed stream ([benchmark](#early-stop-streaming-inflate)).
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
- `crates/rg-plan`: Geo-free (`cogzilla-proj`-free) static bipartite planner (source blocks ↔ output units), exact liveness, streaming range coalescing, GPU view types, and offline Belady MIN simulator. Geo logic lives in `rg-geo`.
- `crates/rg-geo`: GeoTIFF/CRS projection, Web Mercator adaptive warp-mesh planning, cross-CRS overview selection and reprojected patch planning, and multi-COG mosaic occlusion/overlap DAGs (extracted from `rg-plan` so `rg-plan` stays `cogzilla-proj`-free).
- `crates/rg-codec-blosc`: Pure-Rust, panic-free, `forbid(unsafe_code)` Blosc1 decoder (shuffle/bitshuffle, BloscLZ, LZ4/LZ4HC, optional Zlib/Zstd) for Zarr v2 chunks.
- `crates/rg-codec-blosc-wasm`: `blosc.wasm`, the stateless five-export lazy-codec ABI (v1) over `rg-codec-blosc`.
- `crates/rg-exec`: Sans-IO `Engine`, fixed byte-budgeted arena, warm LRU cache, buffer pools, and deterministic `poll(budget)`.
- `crates/rg-wasm`: Thin `cdylib` (`rg_submit_ir`, `rg_submit_native_3857`, `rg_submit_viewport_3857`, `rg_submit_xyz_tile`, header-only `rg_submit_probe` + `rg_source_bounds_3857`, `rg_inspect_3857`, raw C-ABI).
- `crates/rg-sim`: Deterministic simulation harness (`SimNet`) testing chunking, reordering, coalescing, warm cache, cancellation, and reprojection.
- `js/rastergeist.js`: Zero-dependency embeddable ES module (`RastergeistClient`, Web Mercator/camera/URL-hash helpers) with TypeScript declarations (`rastergeist.d.ts`).
- `js/host`: Raw-WASM Web Worker (`worker.js`), its frame-slice scheduler / pace gate / fetch deadlines (`scheduler.js`), host-owned GL relay (`relay.js`), the fluent expression builder & formula parser (`expr.js` + `.d.ts`), and the lazy codec loader (`codecs.js` + `.d.ts`).
- `js/maplibre`: MapLibre GL JS custom layer (`rastergeist-layer.js` + `.d.ts`), exported as `rastergeist/maplibre`.
- `js/demo`: Interactive `EPSG:3857` slippy map (`map.html`), MapLibre custom-layer demo (`maplibre.html`), STAC mosaic demo (`stac-mosaic.html`), single-viewport telemetry HUD (`index.html`), and local HTTP `206` dev server (`server.mjs`).

## Native mosaics

Send the worker a `nativeMosaic3857` query with the same camera, expression and style fields as `nativeTiles3857`. Supply `scenes` in bottom-to-top painter order. For a single input, give the scene a `url` and optional zero-based `band` (default 0) and `revision`. For an expression with multiple inputs, give each scene an ordered `inputs` array. For example, `{ inputs: [{ url: redUrl }, { url: nirUrl }] }` binds red to `b0` and NIR to `b1`. Inputs within a scene must share a compatible affine grid at the chosen overview. Each scene can also supply a `bounds3857` envelope in `[west, south, east, north]` order. A conservative catalog envelope lets the scheduler reject an offscreen scene before any HTTP request. Without an envelope, the planner uses the TIFF metadata.

Texture residency follows ordered source IDs, bands and expression bytes across pans and scene reordering. The worker uses the v3 mosaic manifest with an eight-word header and 88-byte tile records. The first two words are the magic `0x52474d32` and version `3`. Each record stores the level at byte 72 (fine `0`, underlay `1`), painter index at byte 80 and gutter owner band at byte 84 (`x | y << 16`; `0` leaves an axis uncapped). The scalar sampler lets a fragment read a gutter texel only while its owning texel lies within that band of the gutter's edge, so dynamic overlap cancellation certifies only those neighbour strips. Single-scene callers and the original mosaic WASM export retain their original layouts.

Run `cargo run --release -p rg-sim --example mosaic_bench` to compare sequential and mosaic execution on the same HTTP/1.1 link. The WebGL2 readback instructions are in [native_mosaic.mjs](js/tests/native_mosaic.mjs).

Mosaics with viewport analytics stay responsive at high scene counts. Planning is staged across bounded polls: scene layouts are fitted one step at a time and published as geometry only (`NativeView`), then exact occlusion masks are built a few tiles per poll, at a cost that grows with footprint edge length rather than overlap area. No single poll grows with the scene count. The worker bounds every synchronous stretch to one frame slice, upload backpressure always has a release path, and network waits have deadlines. The client deduplicates (`requestRender`) and coalesces (`scheduleRender`) render submissions. [docs/responsiveness.md](docs/responsiveness.md) describes these invariants and how a new integration inherits them. `node js/tests/bench_mosaic_first_paint.mjs` measures first paint against the audit scenarios.

## Early-stop streaming inflate

**TTFC** (time to first useful coverage) is the time until the whole view is covered, at
coarse resolution when the view has a coarse pass. **First strip** is the time to the first
output row band. Streaming decoders already make the first strip early. Early stop shortens
completion: each block is decoded only to the last row any output reads.

- **Row horizon.** For every block the planner records `needed_rows`, the largest `row_end`
  of any unit that reads it. Resampling halos are part of each unit's source rectangle, so
  bilinear taps are counted. A displayed native GPU tile (which also sources the gutters)
  uses the whole block, because a tile becomes resident only once its block is physically
  complete and validated. A `HistogramOnly` unit of an already-resident tile reads its valid
  rows only.
- **Decoder.** `StreamBlockDecoder::with_stop_row(Some(n))` stops DEFLATE, LZW, Zstd and
  uncompressed decoding at row `n`. Nothing past `n × stride` is written or un-predicted.
  DEFLATE's output window ends at `n`, an LZW phrase that crosses `n` is cut there, and Zstd
  stops inside a block: the vendored ruzstd's `BlockDecodingStrategy::BlockPrefix` ends RLE
  fills, raw copies and sequence execution at the limit. `Some(n ≥ height)` behaves exactly
  like `None`, including trailer validation. `extend_stop_row` only raises the horizon.
- **Network.** A block that reaches its horizon is marked done in every range carrying it.
  A range is cancelled (`Action::Cancel`) only when all of its blocks are done, so a
  coalesced range keeps streaming while any block needs rows. Over HTTP/2 the first-paint
  split never adds a suffix GET for a block that will stop early.
- **Cache safety.** A stopped block is cached with its decoded row count, and rows past it
  cannot be read. A deeper view decodes the block again from byte 0 once admission is
  feasible. A shallower view reuses it. A native tile is reported complete only for a
  full-height block.
- **Telemetry.** `QueryStats::early_stop` reports `early_stop_blocks`, `rows_saved`,
  `rows_decoded`, `fetches_cancelled`, `bytes_cancelled` and `partial_refetches`.
  `QueryStats::timeline` reports `first_emit_ms`, `coarse_coverage_ms` and `complete_ms`. The
  worker feeds `performance.now()` through `rg_set_clock_ms` and reports both in its `done`
  stats (`rg_last_early_stop`, `rg_last_timeline`). `Config::early_stop = false` decodes
  whole tiles.

### Benchmark

`cargo run --release -p rg-sim --example ttfc_bench` prints its methodology, every table
below, and 24 pass/fail gates.

- **Data.** Synthetic Sentinel-2-like uint16 reflectance, written by cogzilla-tiff with
  DEFLATE and Predictor 2 (2.12:1).
- **warm.** Every byte is local and fed in 64 KiB slabs. Times are engine CPU, shown as
  median ±half-IQR of 61 interleaved runs (21 for polar) on an Apple M5. They vary by
  machine and load.
- **HTTP/1.1.** 60 ms to first byte, 40 Mbit/s shared, 6 connections, 16 KiB reads. Times
  are network-only and deterministic, so they reproduce to the digit; engine CPU is listed
  separately.
- **Modes.** Each scenario compares early stop with full-tile streaming on the same engine.
  The whole-tile decoder row models a reader that downloads the whole tile and inflates it
  with cogzilla before emitting anything.
- **Wire bytes.** These count what crossed the link. On a real link the read in flight when
  a range is cancelled still arrives; this model cancels on a read boundary.

**64×64 window, rows 0–64, in a 1024×1024 tile (967 KiB compressed)**

| Link | Decoder | First strip | Complete | Engine CPU | Rows inflated | Wire |
|---|---|--:|--:|--:|--:|--:|
| warm | early stop | 0.35 ±0.02 ms | **0.35 ±0.02 ms** | **0.35 ms** | **64** | local |
| warm | full-tile streaming | 0.34 ±0.00 ms | 5.17 ±0.08 ms | 5.17 ms | 1024 | local |
| warm | whole-tile decoder | 3.37 ±0.04 ms | 3.37 ±0.04 ms | 3.37 ms | 1024 | local |
| HTTP/1.1 | early stop | 66.6 ms | **73.1 ms** | 0.39 ms | **64** | **64.0 KiB** |
| HTTP/1.1 | full-tile streaming | 66.6 ms | 258.1 ms | 5.56 ms | 1024 | 967.4 KiB |
| HTTP/1.1 | whole-tile decoder | 258.1 ms + inflate | 258.1 ms + inflate | 3.37 ms | 1024 | 967.4 KiB |

- **From streaming (either mode):** the first strip arrives 3.9× sooner than the whole-tile
  decoder over HTTP/1.1 and about 9.6× sooner warm.
- **From early stop:** completion is 3.5× sooner over simulated HTTP/1.1 and 14.8× sooner warm, with
  16× fewer rows inflated and 93.4% fewer engine-received bytes (ideal cancel; real HTTP/1.1 links
  also carry up to ~1 BDP of bytes already in flight when an abort fires, and incur a TCP+TLS reset
  on the cancelled connection).

**Same tile, 64×64 windows at different depths (early stop / full-tile)**

| Rows | Rows inflated | Saved | Warm complete (ms) | HTTP complete (ms) | Wire (KiB) | Exact |
|---|--:|--:|--:|--:|--:|:-:|
| 0–64 | 64 / 1024 | 93.8% | 0.35 ±0.02 / 5.24 ±0.10 | 73.1 / 258.1 | 64.0 / 967.4 | yes |
| 512–576 | 576 / 1024 | 43.8% | 2.93 ±0.05 / 5.22 ±0.09 | 174.7 / 258.1 | 560.0 / 967.4 | yes |
| 960–1024 | 1024 / 1024 | 0% | 5.19 ±0.09 / 5.20 ±0.07 | 258.1 / 258.1 | 967.4 / 967.4 | yes |

At the bottom of the tile nothing is saved. The bytes and HTTP time are identical to the
full decode, and the warm times are equal within noise. Every output pixel matches the
whole-tile decode.

**Polar coarse-to-fine view (EPSG:3413 → EPSG:3857, 4096² at 10 m, 1024² tiles + overviews)**

Screen patches draw a 192×128 coarse pass from an overview, then a 768×512 full-resolution
pass centred where four tiles meet near 79°N.

| Link | Path / decoder | First strip | Coarse done | Fine complete | Rows | Engine-received |
|---|---|--:|--:|--:|--:|--:|
| warm | patches, early stop | 4.83 ±0.10 ms | **5.87 ±0.13 ms** | **40.6 ±0.32 ms** | **3315** | local |
| warm | patches, full-tile | 4.82 ±0.05 ms | 8.96 ±0.08 ms | 51.1 ±0.37 ms | 5120 | local |
| HTTP/1.1 | patches, early stop | 194.3 ms | **220.6 ms** | **932.4 ms** | **3315** | **3967 KiB** |
| HTTP/1.1 | patches, full-tile | 194.3 ms | 328.5 ms | 1180.8 ms | 5120 | 5180 KiB |
| HTTP/1.1 | native tiles, early stop on or off † | 86.2 ms | 975.7 ms | 1828.0 ms | 8192 | 8340 KiB |

- Early stop finishes the coarse query 1.49× sooner over simulated HTTP/1.1 (1.53× warm) and
  finishes the fine view 1.27× sooner, with 35% fewer rows and 23% fewer engine-received bytes
  (ideal cancel). The first strip is unchanged.
- The early-stop patches are bit-identical to the full-tile patches.
- † Native GPU tiles are exempt from early stop, so on and off are identical. Their times
  come from the engine's own `timeline`; their coarse milestone is `coarse_coverage_ms`.

**Panning down after an early stop (one engine, warm cache, HTTP/1.1)**

| Step | Window | Rows inflated | Re-fetches | Wire | Time | Corrupt or missing rows |
|---|---|--:|--:|--:|--:|--:|
| 1 | rows 0–64 | 64 | 0 | 64.0 KiB | 73.1 ms | 0 |
| 2 | rows 0–256 | 256 | 1 | 256.0 KiB | 112.4 ms | 0 |
| 3 | full tile | 1024 | 1 | 967.4 KiB | 258.1 ms | 0 |
| 4 | rows 0–64 again | 0 | 0 | 0 | 0 ms (cache) | 0 |

Each deeper view re-fetches the block from byte 0. The three views move 1287 KiB in total,
against 967 KiB for a single full-tile view. Every row matches the whole-tile decode.

## GPU pan cache

Standalone native rendering keeps the last view in an `RGBA8` ring-buffer FBO. A pure pan at the same zoom moves the ring by whole pixels. Only the newly exposed edge strips are shaded, under `SCISSOR_TEST`, and one full-screen quad presents the result. Shifts are measured from an f64 anchor every frame and snapped to whole pixels while the camera moves, so pixels are never resampled and the offset stays under half a pixel. One exact frame re-anchors the view 100 ms after motion stops. The ring is accounted in `GpuLedger`, gives way to tiles under budget pressure, and is reported in `proof` (`panBlits`, `fullDraws`, `panSavedRatio`, `panCacheBytes`, `panInvalidations`, `panBudgetEvictions`, `panSubpixelSnaps`). See [docs/pan-cache.md](docs/pan-cache.md).

## Lazy Codecs (`blosc.wasm`)

Optional decoders ship as separate tiny `.wasm` modules so `rg_wasm.wasm` never pays for them. Each module exports the same stateless ABI v1 (`codec_abi_version`, `codec_alloc`, `codec_free`, `codec_decoded_len`, `codec_decode`) and needs zero imports: there are no handles or module-owned outputs, so an instance can be dropped and recreated at any time.

```bash
# Build target/codecs/blosc.wasm (all inner codecs; wasm-opt is used when available)
./scripts/build-codec-wasm.sh
# BloscLZ + LZ4/LZ4HC only (smaller)
CODEC_FEATURES=none ./scripts/build-codec-wasm.sh
```

`build-pages.sh` copies it to `dist/wasm/blosc.wasm`. On the JS side, `js/host/codecs.js` (exported as `rastergeist/codecs`) fetches and instantiates a module on first use, then shares it:

```js
import { createCodecRegistry } from "rastergeist/codecs";
const codecs = createCodecRegistry();          // defaults to ../wasm/blosc.wasm
const bytes = await codecs.decode("blosc", chunk, { maxBytes: 64 << 20 });
```

Decode and ABI errors throw `CodecError` (`code`/`reason` mirror `rg_codec_blosc::Error::code()`), while fetch, compilation, or runtime trap errors propagate their native `Error`/`WebAssembly.*Error`; an instance that traps is retired and reloaded on the next decode.

## Local Development

```bash
# Run all unit & deterministic simulation tests
cargo test --workspace

# Build optimized WASM + static GitHub Pages bundle (dist/)
./scripts/build-pages.sh

# Run local HTTP 206 dev server (interactive map at /map, MapLibre layer at /maplibre, telemetry HUD at /)
node js/demo/server.mjs
```
