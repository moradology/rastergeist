# Rastergeist developer guide

A task-based guide for applications that embed Rastergeist through its **public package entry points** only:
`rastergeist`, `rastergeist/maplibre`, `rastergeist/stac`, and `rastergeist/expr`. It never touches the worker message
protocol or `rastergeist/maplibre/internals`. Every snippet family here is type-checked in CI by
[`js/tests/guide_examples.ts`](../js/tests/guide_examples.ts) (`tsc -p js/tests/tsconfig.guide.json`).

Not repeated here: bundler recipes and CORS/Range requirements (see the npm package README), release notes
(CHANGELOG) and the licence, and WASM size budgets ([wasm-size.md](wasm-size.md)).

## 1. Lifecycle: install → init → first paint → inspect → restyle → cancel → dispose

**Install/build.** Build the WASM bundle with `./scripts/build-pages.sh` (output in `dist/`), or install the npm package
and serve its `host/` and `wasm/` files next to `rastergeist.js`. The server must support HTTP range requests.

```ts
import { RastergeistClient, lonLatTo3857, viewportBounds, type RenderOptions } from "rastergeist";

const client = new RastergeistClient({ prefetch: "off" });   // options go to the constructor...
client.on("firstPaint", (m) => console.log("first pixels", m.firstPaintMs, "ms"));
client.on("done", (m) => console.log(m.httpGets, "GETs"));
client.on("error", (m) => console.error(m.message));
await client.init(canvas, { features: ["pixel-grid", "format-virtual-zarr"] }); // ...the canvas goes to init()

const [cx, cy] = lonLatTo3857(13.22, 78.62);
const opts: RenderOptions = {
  sources: ["https://example.com/dem.tif"],
  formula: "clamp(elev, 0, 1200)", env: { elev: 0 },
  bounds: viewportBounds(cx, cy, 95, 800, 600), width: 800, height: 600,
  ramp: "viridis", vmin: 0, vmax: 1200,
};
client.render(opts);                         // or scheduleRender(() => opts) while panning

const hit = await client.inspect(cx, cy);    // resident data only: never fetches; null if nothing is loaded
client.setStyle({ ramp: "magma", vmin: 100, vmax: 900 });   // zero-GET GPU restyle in native mode
client.cancel({ clear: true });              // abort the active query; clear blanks the display
client.dispose();                            // idempotent; terminates the worker, rejects pending promises
```

`new RastergeistClient(canvas)` is **not** valid: the constructor takes options, `init` takes the canvas.
`init` resolves on the worker's `ready`; renders submitted earlier are queued. `render` throws synchronously on formula
compile errors or invalid options. `requestRender` dedupes identical requests (`status: "deduped"`).

## 2. MapLibre GL JS layer

```ts
import { RastergeistLayer } from "rastergeist/maplibre";

const layer = new RastergeistLayer({
  id: "dem", url: "https://example.com/dem.tif", colormap: "magma", range: "auto",
  hillshade: { enabled: true, azimuth: 315, altitude: 45, exaggeration: 1.5 },   // enabled: true is required
});
layer.on("view", (m) => console.log(m.type /* "nativeView" */, m.viewportId));
layer.on("error", (e) => { if (e.fatal) showBanner(e.message); });
map.on("load", () => map.addLayer(layer, firstSymbolLayerId));          // add

layer.setOpacity(0.8).setFilter("nearest").setRange(0, 1200).setHillshade({ enabled: true, strength: 0.5 }); // update
const v = await layer.inspect(map.getCenter());                          // inspect
map.removeLayer("dem");                                                  // remove (disposes the worker, as map.remove() does)
```

`hillshade: { azimuth: 315 }` without `enabled: true` leaves hillshade **off**. Event payloads: `view` is
`{ type: "nativeView", viewportId?, rowStreaming, proof }`; `error` always has a boolean `fatal`: `false` for
recoverable problems (worker errors, a cache resync in progress), `true` once the layer has stopped (no WebGL2, failed
self-test, repeated unrecoverable cache drift).

## 3. STAC search → build → render

```ts
import { searchStac, filterAndOrderStacItems, buildRastergeistMosaic } from "rastergeist/stac";

const fc = await searchStac("https://earth-search.aws.element84.com/v1/search",
  { collections: ["sentinel-2-l2a"], bbox: [-120.3, 38.8, -119.8, 39.3], datetime: "2024-06-01/2024-09-01", limit: 100 });
const items = filterAndOrderStacItems(fc.features, { maxCloudCover: 20, sortBy: "cloud" });
const built = buildRastergeistMosaic(items, { assets: ["red", "nir"] });
if (built.mosaic.length > 0) {                     // empty results: nothing to render
  client.render({
    mosaic: built.mosaic, formula: "(nir - red) / (nir + red)", env: built.formulaEnv,
    bounds: built.bounds3857, width: 800, height: 600, ramp: "viridis", vmin: -1, vmax: 1,
  });
}
```

- **Painter order.** `mosaic`/`scenes` are bottom first and index-aligned; the last scene is on top. A scene's nodata
  reveals the scene beneath, and so does a pixel that its TIFF alpha band makes fully transparent. `sortBy: "cloud"` puts the clearest scene on top; `"newest"` the most recent.
- **Per-scene calibration.** Scenes may carry their own `scale` and `addOffset` on an input. Each scene evaluates the formula
  with its own values, for display, readouts and statistics alike.
- **Composite reductions ignore source alpha.** `"mean"`, `"median"`, `"count"` and the other reductions exclude nodata and
  internally masked samples only. A pixel hidden by a TIFF alpha band still contributes its stored value, so give such
  scenes a nodata value or an internal mask.
- **Exclusions.** `built.excluded` lists `{ id, reason }` with reason `missing-asset`, `band-scaling` or `scene-cap`.
  Scenes whose `raster:bands` scale/offset differ from the reference are dropped because one `env` serves every scene.
- **Limits.** At most `MAX_MOSAIC_SCENES` (1024) scenes (bottom-most dropped) and `MAX_SCENE_INPUTS` (16) inputs per scene.
- **Calibration.** A band decodes as `(raw + addOffset) * scale`. STAC gives `scale` and `offset`; the builder sets
  `addOffset = offset / scale`. Example: raw 2000, scale 0.0001, STAC offset −0.1 → `addOffset = -1000`, value
  `(2000 − 1000) × 0.0001 = 0.1`. `built.formulaEnv` already carries these; hand-written `env` entries
  `{ idx, scale, addOffset }` and `ExprBuilder.band(idx, scale, addOffset)` use the same formula.
- `built.scenes` is richer than `built.mosaic`: STAC id, collection, EPSG, cloud cover, datetime, grid code, painter
  index, `raster:bands`, and per-input `assetKey/scale/offset/addOffset/nodata`, for UIs. Rendering needs only `built.mosaic`.

## 4. Analysis

Pass `{ analysis: true }` to `init()` to load the analysis WASM (check `client.supportsZonalStats`, `supportsContours`,
`supportsStencils`, or `ready.capabilities`).

```ts
const inputs = [{ url: "https://example.com/dem.tif" }];
const stats = await client.zonalStats({ inputs, geometryCrs: "EPSG:4326",
  geometry: { type: "Polygon", coordinates: [[[13, 78], [14, 78], [14, 79], [13, 78]]] } });
const lines = await client.contours({ inputs, levels: [100, 200], bounds: [0, 0, 1000, 1000], width: 256, height: 256 });            // GeoJSON
const tile  = await client.contours({ inputs, levels: [100], bounds: [0, 0, 1000, 1000], width: 256, height: 256, output: "mvt" }); // Uint8Array
```

Focal/terrain stencils (`focalMean`, `slope`, …) are formula functions or `ExprBuilder` methods and need a
stencil-enabled WASM (`capabilities.stencils`). Supersession: a fetching `inspectSeries` drill or `probe` supersedes the
active render, and `probe` rejects with a `SupersededError` when replaced; `inspect` and cache-only drills never
supersede. Analysis calls accept `signal` and `timeoutMs`.

## 5. Feature builds

**PixelGrid2D** (`init(canvas, { features: ["pixel-grid"] })`; check `client.supportsPixelGrid`). Bounds are `[left, top, right, bottom]`
in **Y-down source pixel-edge** coordinates (not EPSG:3857). Restrictions: scalar only (no `rgb`), no `mosaic`, native mode,
positive integer `width`/`height`, `left < right` and `top < bottom`.

```ts
client.render({ type: "pixelGrid2D", targetGrid: "pixel", bounds: [0, 0, 512, 512], width: 512, height: 512,
  inputs: [{ url: "https://example.com/scan.tif" }], formula: "b0", env: { b0: 0 } });
const px = await client.inspectPixelPoint(10.5, 20.5);   // (u, v) pixel-edge coordinates, resident data only
```

**Virtual Zarr** (`init(canvas, { features: ["format-virtual-zarr"] })`; check `client.supportsKerchunk` / `supportsIcechunk`). Set `sourceKind` on an input. `selection` names the array path
(default: root). For Icechunk choose **one** of `branch` (default `"main"`), `tag` or `snapshot`.

```ts
inputs: [{ url: "https://example.com/store", sourceKind: "icechunk", selection: "temperature", tag: "v1" }]
// Kerchunk: { url: "https://example.com/refs.json", sourceKind: "kerchunk", selection: "temperature" }
```

## 6. API reference (essentials)

| Item | Defaults / shape | Returns / emits |
| --- | --- | --- |
| `new RastergeistClient(opts)` | `prefetch: "off"`, `diskCache: "off"`, `diskCacheBytes` 256 MiB, `pagedNative: true` | client |
| `client.init(canvas, { analysis, features, diskCache, pagedNative, gpuExpr, testHooks })` | canvas is `HTMLCanvasElement \| OffscreenCanvas` | `Promise<{ renderer }>` |
| `render / requestRender / scheduleRender` | `RenderOptions`; `scheduleRender` takes options or a factory + delay | `boolean / RenderResult / Promise<RenderResult>` |
| `setStyle / autoStretch / setMeshOverlay` | `StyleOptions` | merged style / `NormalizedStyle \| null` / `boolean` |
| `inspect(x, y)` / `inspectPixelPoint(u, v)` / `inspectSeries` | EPSG:3857 / pixel-edge / series | `Promise<InspectResult \| null>` / `SeriesResult` |
| `zonalStats / contours / isobands / polygonize` | `output: "geojson"` default, `"mvt"` optional | `ZonalStats` / collections or `Uint8Array` |
| `cancel({ clear })`, `dispose()` | | `boolean`, `void` |
| Client events | `ready restored quality context progress firstPaint done analysisResult fallback error renderError labels replayStarted styled view cancelled sketch statsError packInstalled packError provisionalStretch requestError` | `on()` returns an unsubscribe function |
| `new RastergeistLayer(opts)` | `id: "rastergeist"`, `opacity: 1`, `range: "auto"` (scalar), hillshade off, `selfTest: true`, `arenaBytes` 32 MiB | layer; setters chain |
| Layer events | `ready view progress firstPaint done styled error requestError telemetry context packInstalled packError statsError` | `error.fatal: boolean`, `view.type: "nativeView"` |
| `buildRastergeistMosaic(items, { assets, bandNames, filter })` | assets default `["red", "nir"]` | `{ mosaic, scenes, excluded, bounds3857, epsgCodes, formulaEnv, … }` |

## 7. Troubleshooting

| Symptom | Check | Remedy |
| --- | --- | --- |
| `init()` rejects or nothing draws | `client.failed`, the `error` event, `capabilities.reason` | Serve `host/` and `wasm/` next to the module; WebGL2 is required for native rendering |
| Constructor or `init` throws about the canvas | Did you call `new RastergeistClient(canvas)`? | `new RastergeistClient(opts)` then `await client.init(canvas)` |
| Hillshade never appears | `layer.getStyle().hillshade.enabled` | Pass `enabled: true` or `setHillshade(true)` |
| NDVI/reflectance is off by a constant | Formula applied to `value * scale + addOffset`? | Decode is `(raw + addOffset) * scale`; use `built.formulaEnv` (`addOffset = offset / scale`) |
| Mosaic has fewer scenes than search items | `built.excluded` reasons | `band-scaling`: processing baselines differ; `scene-cap`: exceeds 1024; `missing-asset`: wrong asset keys |
| `built.mosaic` is empty | `fc.features.length`, `maxCloudCover`, `requiredAssets` | Widen bbox/date range or loosen the filter before rendering |
| Analysis methods reject as unsupported | `supportsZonalStats` / `supportsContours` / `supportsStencils` | `init(canvas, { analysis: true })` and a WASM build with the feature |
| `inspect` resolves `null` | Is the point drawn yet? | Wait for `firstPaint`/`done`; `inspect` never fetches |
| PixelGrid2D throws | `supportsPixelGrid`; bounds order | Use the pixel-grid build, Y-down `[left, top, right, bottom]`, scalar, no mosaic |
| Layer stops responding | `error` event with `fatal: true`, `getTelemetry().state` | Remove and re-add the layer; check WebGL2 and the self-test message |
| `packError` / `statsError` events | `m.message` | Non-fatal: the header pack or block stats were rejected; rendering continues |

See also the [page pool architecture](page-pool.md), [responsiveness invariants](responsiveness.md) and
[source readers](source-readers.md).
