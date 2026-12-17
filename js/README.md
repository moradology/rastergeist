# rastergeist

Browser-first streaming COG raster engine (Rust/WASM) with a zero-dependency, embeddable ES module
client. Cloud Optimized GeoTIFFs are fetched, decoded and rendered with WebGL2; no tile server needed.

## Install

```sh
npm install rastergeist
```

The package ships ES modules, TypeScript declarations and two WASM binaries (`wasm/rg_wasm.wasm`,
`wasm/rg_analysis.wasm`). It has no runtime dependencies. A browser with WebGL2 and WASM SIMD is required.

## Quick embed

```js
import * as rg from "rastergeist";
import { compileFormula } from "rastergeist/expr";

// Compile an expression to Rastergeist's binary IR (e.g. NDVI from two bands).
const ir = compileFormula("(nir - red) / (nir + red)", { nir: 0, red: 1 });
```

See the exported API in `rastergeist.d.ts` for the client, cameras, ramps and composite options.

## MapLibre

```js
import { RastergeistLayer } from "rastergeist/maplibre";
```

`rastergeist/maplibre` provides a MapLibre GL custom layer; its declarations are structural and do not
import `maplibre-gl`.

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
