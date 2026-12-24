# rastergeist

Browser-first streaming COG raster engine (Rust/WASM) with a zero-dependency, embeddable ES module
client. Cloud Optimized GeoTIFFs are fetched, decoded and rendered with WebGL2; no tile server needed.

## Install

```sh
npm install rastergeist
```

The package ships ES modules, TypeScript declarations and three WASM binaries: `wasm/rg_wasm.wasm` (display only),
`wasm/rg_analysis.wasm` (adds analysis) and `wasm/rg_full.wasm` (adds virtual Zarr and PixelGrid2D). The client loads
the smallest one with the features you ask for. It has no runtime dependencies. A browser with WebGL2 and WASM SIMD is required.

## Quick start

Given a `<canvas id="map">` sized 800 × 600:

```js
import { RastergeistClient, lonLatTo3857, viewportBounds } from "rastergeist";

const client = new RastergeistClient();
client.on("error", (e) => console.error(e.message));
await client.init(document.getElementById("map"));

const [x, y] = lonLatTo3857(13.22, 78.62);
client.render({
  sources: ["https://example.com/dem.tif"],
  formula: "clamp(elev, 0, 1200)",
  env: { elev: 0 }, // name the first band "elev"
  bounds: viewportBounds(x, y, 95, 800, 600), // center, metres per pixel, size
  width: 800,
  height: 600,
  ramp: "viridis",
  vmin: 0,
  vmax: 1200,
});

// Restyle without fetching anything again
client.setStyle({ ramp: "magma", vmin: 100, vmax: 900 });
```

The [developer guide](https://github.com/moradology/rastergeist/blob/main/docs/developer-guide.md) covers the full client, and `rastergeist.d.ts` has every option.
Cross-origin COG servers must support range requests and expose `Content-Range`; see the
[CORS checklist](https://github.com/moradology/rastergeist/blob/main/docs/cors.md).

## Bundlers

The default planner and decoder workers are spawned with literal
`new Worker(new URL("…", import.meta.url), { type: "module" })` expressions, and each WASM variant has its own literal
`new URL("../wasm/….wasm", import.meta.url)`. Bundlers that follow that syntax emit the workers and all three WASM
files:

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

Without a bundler, serve `rastergeist.js` next to its whole runtime tree and keep the relative layout:

```text
rastergeist.js
host/            planner worker, decoder worker and their modules (incl. host/gl/)
geo/             shared Mercator math imported by host/
stac/            stac/admission.js is imported by host/gl/overview.js
wasm/            all three WASM binaries
maplibre/        only for the MapLibre layer
```

## MapLibre

```js
import { RastergeistLayer } from "rastergeist/maplibre";
```

`rastergeist/maplibre` provides a MapLibre GL custom layer; its declarations are structural and do not
import `maplibre-gl`. See the [MapLibre docs](https://github.com/moradology/rastergeist/blob/main/docs/maplibre.md).

## STAC

```js
import * as stac from "rastergeist/stac";
```

`rastergeist/stac` plans mosaics over STAC items; `rastergeist/stac/geoparquet`,
`rastergeist/stac/header-pack` and `rastergeist/stac/viewport-controller` are available as subpaths.

## License

MIT, see [`LICENSE`](./LICENSE). Third-party notices (embedded colormap data, vendored `ruzstd`) are in
[`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) and [`RUZSTD_LICENSE`](./RUZSTD_LICENSE).
Source: <https://github.com/moradology/rastergeist>.
