// Strict type-check of every snippet family in docs/developer-guide.md, against the public
// package entry points only. Never executed; CI runs:
//   tsc -p js/tests/tsconfig.guide.json
import {
  RastergeistClient, compileFormula, lonLatTo3857, viewportBounds,
  type RenderOptions, type RenderResult, type ZonalStats, type ContourCollection,
  type InspectResult, type Capabilities,
} from "rastergeist";
import { RastergeistLayer, type LayerErrorEvent } from "rastergeist/maplibre";
import { searchStac, filterAndOrderStacItems, buildRastergeistMosaic } from "rastergeist/stac";
import { ExprBuilder } from "rastergeist/expr";

// --- Lifecycle: init -> first paint -> inspect -> restyle -> cancel -> dispose ----------------
export async function lifecycle(canvas: HTMLCanvasElement): Promise<void> {
  const client = new RastergeistClient({ prefetch: "off" });
  client.on("firstPaint", (m) => { const ms: number = m.firstPaintMs; void ms; });
  client.on("done", (m) => { void m.elapsedMs; });
  client.on("error", (m) => { const msg: string = m.message; void msg; });
  client.on("packError", (m) => { const t: "packError" = m.type; const msg: string = m.message; void t; void msg; });
  const { renderer } = await client.init(canvas, { features: ["pixel-grid", "format-virtual-zarr"] });
  const caps: Capabilities | undefined = undefined as Capabilities | undefined;
  const stencils: boolean | undefined = caps?.stencils;
  void renderer; void stencils;

  const [cx, cy] = lonLatTo3857(13.22, 78.62);
  const opts: RenderOptions = {
    sources: ["https://example.com/dem.tif"],
    formula: "clamp(elev, 0, 1200)", env: { elev: 0 },
    bounds: viewportBounds(cx, cy, 95, 800, 600), width: 800, height: 600,
    ramp: "viridis", vmin: 0, vmax: 1200,
  };
  const posted: boolean = client.render(opts);
  const result: RenderResult = await client.scheduleRender(() => opts, 80);
  const hit: InspectResult | null = await client.inspect(cx, cy);
  void posted; void result; void hit;
  client.setStyle({ ramp: "magma", vmin: 100, vmax: 900 });
  client.cancel({ clear: true });
  client.dispose();
}

// --- Analysis -------------------------------------------------------------------------------
export async function analysis(client: RastergeistClient): Promise<void> {
  const inputs = [{ url: "https://example.com/dem.tif" }];
  const stats: ZonalStats = await client.zonalStats({
    inputs, geometryCrs: "EPSG:4326",
    geometry: { type: "Polygon", coordinates: [[[13, 78], [14, 78], [14, 79], [13, 78]]] },
  });
  const lines: ContourCollection = await client.contours({
    inputs, levels: [100, 200], bounds: [0, 0, 1000, 1000], width: 256, height: 256,
  });
  const mvt: Uint8Array = await client.contours({
    inputs, levels: [100], bounds: [0, 0, 1000, 1000], width: 256, height: 256, output: "mvt",
  });
  const ir: Uint8Array = compileFormula("focalMean(b0, 3)", { b0: 0 });
  void stats; void lines; void mvt; void ir;
}

// --- PixelGrid2D and virtual Zarr -----------------------------------------------------------
export async function featureBuilds(client: RastergeistClient): Promise<void> {
  if (client.supportsPixelGrid) {
    client.render({
      type: "pixelGrid2D", targetGrid: "pixel", bounds: [0, 0, 512, 512], width: 512, height: 512,
      inputs: [{ url: "https://example.com/scan.tif" }], formula: "b0", env: { b0: 0 },
    });
    await client.inspectPixelPoint(10.5, 20.5);
  }
  if (client.supportsIcechunk) client.render({
    inputs: [{ url: "https://example.com/store", sourceKind: "icechunk", selection: "temperature", branch: "main" }],
    bounds: [0, 0, 1000, 1000], width: 256, height: 256, formula: "b0", env: { b0: 0 },
  });
}

// --- MapLibre -------------------------------------------------------------------------------
export function maplibre(map: Parameters<RastergeistLayer["onAdd"]>[0]): void {
  const layer = new RastergeistLayer({
    id: "dem", url: "https://example.com/dem.tif", colormap: "magma", range: "auto",
    hillshade: { enabled: true, azimuth: 315, altitude: 45, exaggeration: 1.5 },
  });
  layer.on("view", (m) => { const t: "nativeView" = m.type; void t; });
  layer.on("error", (e: LayerErrorEvent) => { const fatal: boolean = e.fatal; void fatal; });
  layer.setOpacity(0.8).setFilter("nearest").setRange(0, 1200).setHillshade({ enabled: true });
  void layer.inspect({ lng: 13.2, lat: 78.6 });
  void map;
}

// --- STAC -> mosaic -> render ---------------------------------------------------------------
export async function stac(client: RastergeistClient): Promise<void> {
  const fc = await searchStac("https://earth-search.aws.element84.com/v1/search", {
    collections: ["sentinel-2-l2a"], bbox: [-120.3, 38.8, -119.8, 39.3],
    datetime: "2024-06-01/2024-09-01", limit: 100,
  });
  const items = filterAndOrderStacItems(fc.features, { maxCloudCover: 20, sortBy: "cloud" });
  const built = buildRastergeistMosaic(items, { assets: ["red", "nir"] });
  if (built.mosaic.length === 0) return; // empty results: nothing to paint
  for (const ex of built.excluded) console.warn(ex.id, ex.reason);
  client.render({
    mosaic: built.mosaic, formula: "(nir - red) / (nir + red)", env: built.formulaEnv,
    bounds: built.bounds3857, width: 800, height: 600, ramp: "viridis", vmin: -1, vmax: 1,
  });
}

// --- Expression builder (calibration: (raw + addOffset) * scale) ------------------------------
export function expr(): Uint8Array {
  const b = new ExprBuilder();
  const red = b.band(0, 0.0001, -1000);
  b.sub(red, 0.1);
  return b.encode();
}
