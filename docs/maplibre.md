# MapLibre GL JS custom layer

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
  when the target exceeds the GPU budget. [Page pool architecture](page-pool.md)
- **Planner bounds** come from unprojecting the screen corners and edges onto the ground (horizon-clamped for steep
  pitch). The center ground resolution picks the overview level, and steep pitch is capped to 2.5× the drawing buffer.
- **Context loss.** On MapLibre v4 the layer rebuilds programs and LUT in place and resyncs the worker. On v5, which
  removes custom layers on loss, it re-adds itself once the restored style is loaded, below the nearest layer formerly
  above it that is back, so adjacent Rastergeist layers keep their order. It stays removed if another layer has taken
  its id, or after `map.remove()`, `layer.onRemove(map, gl)` or closing its request context.
- **Teardown.** `map.removeLayer()`, `map.remove()` and a `setStyle(…, { diff: false })` whose style loads without the
  layer, or meets a map `error` event before it has loaded, all terminate its worker and release its GPU memory. Adding
  the same instance back from a `style.load` listener keeps its worker and resident tiles. MapLibre fires no event for
  `setStyle(null)`, so an added layer looks for it once a second and removes itself when the map has had no style for
  two looks in a row: one to two seconds after the call, later where the browser slows timers down (a background tab).
  A style set within one second of the call always prevents that: the worker then runs on until that style has loaded,
  however slowly. A style that never finishes loading is not detected: call `map.removeLayer(id)` before setting it, or
  `layer.onRemove(map, map.getCanvas().getContext("webgl2"))` afterwards. A removed layer can be added again.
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
