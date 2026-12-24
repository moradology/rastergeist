# Rastergeist

Rastergeist renders Cloud Optimized GeoTIFFs in the browser. It fetches byte ranges straight from object storage, decodes them in Rust/WASM and draws them with WebGL2, so you don't need a tile server. Pixels show up while tiles are still downloading.

**[Try the live demo](https://moradology.github.io/rastergeist/)**. It opens on a 10 m ArcticDEM crop from Svalbard, and you can paste in any public COG URL (as long as its server allows CORS and range requests). Pick **Net 0.2 Mbps** to watch a tile stream in row by row.

## Install

```sh
npm install rastergeist
```

The package is ES modules with TypeScript types and no runtime dependencies. Vite, webpack 5 and Next.js can bundle its workers and WASM. Vite's dev server needs one extra setting and esbuild needs a copy step, both covered in [bundler setup](js/README.md#bundlers).

## Quick start

```html
<canvas id="map" style="width: 800px; height: 600px"></canvas>
```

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

The [developer guide](docs/developer-guide.md) covers the rest of the client: panning, inspecting pixels, cancelling and cleaning up.

## MapLibre

There's also a MapLibre GL JS layer (v4 and v5). It draws inside MapLibre's own WebGL2 context, so your roads and labels can sit on top of the raster.

```js
import maplibregl from "maplibre-gl";
import { RastergeistLayer } from "rastergeist/maplibre";

const map = new maplibregl.Map({
  container: "map",
  style: "https://tiles.openfreemap.org/styles/positron",
});

const layer = new RastergeistLayer({
  id: "dem",
  url: "https://example.com/dem.tif",
  colormap: "magma",
  range: "auto",
  hillshade: { enabled: true },
});

map.on("load", () => {
  const firstLabel = map.getStyle().layers.find((l) => l.type === "symbol")?.id;
  map.addLayer(layer, firstLabel);
});
```

See [the MapLibre docs](docs/maplibre.md) for options, precision and context loss.

## What it does

- **Streams partial tiles.** Uncompressed, DEFLATE, LZW and Zstd blocks decode row by row as bytes arrive. JPEG works too.
- **Evaluates band math.** Write formulas like `(nir - red) / (nir + red)` across bands or files, with nodata tracked separately from the values.
- **Reprojects.** Sources in UTM, polar stereographic, Albers and other projections are drawn in Web Mercator.
- **Builds mosaics.** Search a STAC API and render the matching scenes as [one mosaic](docs/mosaics.md).
- **Runs analysis in the browser.** [Polygon statistics, contours, isobands and class polygons](docs/analysis.md), plus terrain functions like slope.
- **Reads virtual Zarr.** Kerchunk and Icechunk sources are supported through an [optional WASM build](docs/developer-guide.md#5-feature-builds).

## Requirements

- A browser with WebAssembly SIMD and WebGL2.
- COGs on a server that supports HTTP range requests. If it's on another origin, it also has to allow CORS and expose `Content-Range`.

CORS is the most common thing to go wrong. The [CORS checklist](docs/cors.md) has settings for S3, GCS and Azure.

## Documentation

| | |
| --- | --- |
| [Developer guide](docs/developer-guide.md) | Client lifecycle, STAC, analysis, API reference and troubleshooting |
| [MapLibre layer](docs/maplibre.md) | Options, upload budgets, GL state and precision |
| [Analysis](docs/analysis.md) | Polygon statistics, contours, isobands and vector tiles |
| [Mosaics](docs/mosaics.md) | Scene ordering, compositing and benchmarks |
| [CORS](docs/cors.md) | Server setup, retries and request errors |
| [WASM size](docs/wasm-size.md) | The three WASM builds and what each one costs |
| [Internals](docs/internals.md) | How the engine works and what each crate does |

## Development

You'll need Rust (the version is pinned in `rust-toolchain.toml`), Node, Python 3 and, for optimized builds, Binaryen's `wasm-opt`.

```sh
# Rust tests, including the deterministic network simulations
cargo test --workspace

# Build the WASM and the static demo site into dist/
./scripts/build-pages.sh

# Serve the demos at http://127.0.0.1:8787 (try /map, /maplibre and /stac-mosaic)
node js/demo/server.mjs
```

## License

[MIT](LICENSE). Bundled colormaps and other third-party code are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
