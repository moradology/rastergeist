# Raster analysis

Polygon statistics, contours, isobands and class polygons, computed in the browser from the same
COG inputs and formulas as rendering. The [developer guide](developer-guide.md#4-analysis) has the short version.

## Polygon statistics

Run `./scripts/build-pages.sh` and serve `dist/` on a server that supports
HTTP ranges. Open `analysis.html` to select a polygon on the bundled raster.
For a custom deployment, serve every `wasm/*.wasm` profile beside the default
module. Select features once when initializing the client: `init()` loads the
smallest profile that provides them (`display`, `analysis` or `full`; see
[docs/wasm-size.md](wasm-size.md)), verifies its capability masks, and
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

See [WASM size measurements](wasm-size.md#optional-zonal-statistics-82-at-8d18128)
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

See [build sizes and verification](wasm-size.md#optional-vector-analysis-197-pr-1-at-616358f).
Row streaming uses the [`isoline`](https://github.com/moradology/isoline) crate.
